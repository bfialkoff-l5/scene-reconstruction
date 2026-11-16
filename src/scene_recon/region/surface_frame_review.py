"""Bounded source-frame/actual-mesh review at frozen fitted camera poses."""
import argparse,json,hashlib,gc
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
from osgeo import gdal
from .render import Renderer
from .schema import atomic_json

def choose(sample):
    counts=Counter()
    for point in sample['points']:
        counts[point['reference']['shot']]+=1
        for target in point['targets']:counts[target['shot']]+=1
    flights=defaultdict(list)
    for name,count in counts.items():flights[name.split('__')[0]].append((name,count))
    return [min(values,key=lambda p:(-p[1],hashlib.sha256(p[0].encode()).hexdigest()))[0] for flight,values in sorted(flights.items())]

def read_photo(path,width,height):
    ds=gdal.Open(str(path))
    if ds is None:raise ValueError('Missing source photograph')
    return np.stack([np.frombuffer(ds.GetRasterBand(i).ReadRaster(0,0,ds.RasterXSize,ds.RasterYSize,buf_xsize=width,buf_ysize=height),dtype=np.uint8).reshape(height,width) for i in range(1,4)],axis=-1)

def run(cfg,root):
    heldout=json.loads(Path(cfg['heldout_poses']).read_text()) if cfg.get('heldout_poses') else None
    poses={r['name']:r for r in heldout['frames'] if r['valid']} if heldout else {}
    plan=dict(shots=list(poses),heldout_pose_source=cfg['heldout_poses'],attempts=heldout['frames'],method=heldout['method']) if heldout else json.loads((root/'frame-plan.json').read_text())
    names=plan['shots'];out=root/cfg.get('frame_output','frame-review');out.mkdir(exist_ok=True);w,h=512,288;latest=Path(cfg['source_dense']);accepted=Path(cfg['accepted_dense']);products=[('previous','Previous expanded mesh',latest),('accepted','Accepted terrain-prior mesh',accepted),('candidate','Graph-cut + photo refinement',root/'render/odm_input')];products=[(key,label,Path(folder)) for key,label,folder in cfg.get('frame_products',products)];(root/'frame-render-cache').mkdir(exist_ok=True);pictures={};metadata={};crop=None
    if cfg.get('native_detail_crop'):
        if not heldout:raise ValueError('Native detail review requires the frozen heldout pose/source manifest')
        from opensfm import io,pygeometry
        from .surface_reconstruction import identity
        raw=io.reconstructions_from_json(json.loads((latest/'opensfm/reconstruction.json').read_text()))[0];rect=json.loads((latest/'opensfm/undistorted/reconstruction.json').read_text())[0];cam=next(iter(rect['cameras'].values()));rw,rh=cam['width'],cam['height'];w=h=512
        if rw<w or rh<h:raise ValueError('Native detail crop exceeds source image dimensions')
        crop=((rw-w)//2,rh-h,w,h);rawcam=raw.shots[poses[names[0]]['anchor']].camera;rectcam=pygeometry.Camera.create_perspective(cam['focal'],0,0);rectcam.width=rw;rectcam.height=rh
        mx,my=pygeometry.compute_camera_mapping(rawcam,rectcam,rw,rh);x,y,_,_=crop;mx=mx[y:y+h,x:x+w];my=my[y:y+h,x:x+w]
        plan.update(native_crop_xywh=list(crop),native_source_size=[rw,rh],native_crop_rule='Fixed512x512 bottom-center native pixel crop in every frozen heldout frame; no appearance/region-based crop selection')
    for name in names:
        if crop:
            if identity(poses[name]['raw_image']['path'])!=poses[name]['raw_image']:raise ValueError('Heldout raw frame changed')
            if raw.shots[poses[name]['anchor']].camera.id!=rawcam.id:raise ValueError('Detail review requires the same shared camera')
            rgb=cv2.remap(np.array(Image.open(poses[name]['raw_image']['path']).convert('RGB')),mx,my,cv2.INTER_LINEAR)
        else:rgb=read_photo(Path(poses[name]['image']) if heldout else latest/'opensfm/undistorted/images'/(name+'.tif'),w,h)
        pictures[(name,'source')]=rgb;Image.fromarray(rgb).save(out/(name+'-source.png'))
    for key,label,folder in products:
        rec=json.loads((folder/'opensfm/undistorted/reconstruction.json').read_text())[0];renderer=Renderer(folder/'odm_texturing/odm_textured_model_geo.obj',root/'frame-render-cache'/key);metadata[key]=renderer.info
        for name in names:
            shot=rec['shots'].get(name+'.tif');cam=rec['cameras'][shot['camera']] if shot else next(iter(rec['cameras'].values()))
            if cam['projection_type']!='perspective':raise ValueError('Native rectified perspective camera required')
            if heldout:
                if abs(cam['focal']-poses[name]['focal'])>1e-8:raise ValueError('Heldout camera differs from surface camera')
                rotation=np.array(poses[name]['R']);center=np.array(poses[name]['C'])
            else:rotation=cv2.Rodrigues(np.array(shot['rotation']))[0];center=-rotation.T@np.array(shot['translation'])
            f=cam['focal']*w
            # Existing renderer uses physical OpenGL pixel-center coordinates;
            # +0.5 converts native integer pixel centers to viewport coordinates.
            K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
            if crop:
                if [cam['width'],cam['height']]!=[rw,rh]:raise ValueError('Native crop camera dimensions differ')
                f=cam['focal']*max(rw,rh);K=np.array([[f,0,rw/2-crop[0]],[0,f,rh/2-crop[1]],[0,0,1.]])
            bgr,mask=renderer.render(rotation,center,K,w,h);rgb=bgr[:,:,::-1];pictures[(name,key)]=rgb;Image.fromarray(rgb).save(out/(name+'-'+key+'.png'));Image.fromarray((mask*255).astype(np.uint8)).save(out/(name+'-'+key+'-mask.png'));metadata.setdefault('coverage',{}).setdefault(name,{})[key]=float(mask.mean())
        for texture,vao,vbo in renderer.draws:texture.release();vao.release();vbo.release()
        if renderer.fbo:renderer.fbo.release()
        renderer.program.release();renderer.ctx.release();del renderer;gc.collect()
    columns=[('source','Source rectified photograph')]+[(k,label) for k,label,p in products];contacts=[]
    for index,name in enumerate(names):
        contact=Image.new('RGB',(w*len(columns),h+60),'#142030');draw=ImageDraw.Draw(contact)
        for col,(key,label) in enumerate(columns):draw.text((col*w+8,8),label,fill='white');contact.paste(Image.fromarray(pictures[(name,key)]),(col*w,30))
        draw.text((8,h+38),name,fill='white');filename=f'contact-{index}.png';contact.save(out/filename);contacts.append(filename)
    atomic_json(out/'manifest.json',dict(plan=plan,products=metadata,contacts=contacts,method=plan['method'] if heldout else 'Same source-frame identity; each surface rendered at its own fitted native camera. No telemetry pose substitution, fitted image alignment or warp. Previous/candidate cameras identical; accepted pose differences remain part of contextual comparison. Full-resolution baked textures; bounded512x288 output. Black areas mark absent mesh. Reused training imagery, not independent survey accuracy.'))
    page='<meta charset="utf-8"><title>Dvira source versus reconstructed frames</title><style>body{background:#142030;color:white;font:16px system-ui;margin:20px}img{max-width:100%;display:block;margin-bottom:25px}a{color:#b8e0ff}</style><h1>Source photographs and actual reconstructed views</h1><p>Five camera frames selected before final results by maximum frozen-sample support within each flight, with stable hash tie-breaks.512×288pixels per panel. Previous and candidate share the same fitted cameras. Accepted is contextual, using its own solved pose. Full-resolution baked textures; no alignment or image warp.</p>'
    page+=''.join('<img src="'+name+'">' for name in contacts)+'<p><a href="manifest.json">Source identities and render metadata</a></p>'
    if heldout:page=page.replace('Five camera frames selected before final results by maximum frozen-sample support within each flight, with stable hash tie-breaks.','Previously unused video frames localized against frozen SfM tracks; no camera/surface optimization. Failed pose attempts are retained in the manifest.').replace('Accepted is contextual, using its own solved pose.','Every surface uses the same independently localized frame pose and shared calibration.')
    if crop:page=page.replace('512×288pixels per panel.','Fixed512×512 bottom-center crops at native source pixel resolution; no overview downsampling. The same crop rule applies to every frame.')
    (out/'index.html').write_text(page)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

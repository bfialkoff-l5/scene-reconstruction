"""Actual GeoTIFF texture fidelity at exact source-pixel mesh intersections."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from PIL import Image
from osgeo import gdal
from .surface_check import Surface,load_triangles
from .surface_reconstruction import identity
from .schema import atomic_json

def run(cfg,root):
    root=Path(root);root.mkdir(exist_ok=True,parents=True);frames=Path(cfg['frames']);manifest=json.loads((frames/'manifest.json').read_text());poses={r['name']:r for r in json.loads(Path(cfg['poses']).read_text())['frames'] if r['valid']};plan=manifest['plan'];rw,rh=plan['native_source_size'];cx,cy,w,h=plan['native_crop_xywh'];names=plan['shots'];origin=np.asarray(json.loads(Path(cfg['transform']).read_text())['mesh_to_global_utm_translation'])[:2]
    inputs=dict(config=cfg,mesh=identity(cfg['mesh']),poses=identity(cfg['poses']),frame_manifest=identity(frames/'manifest.json'),sources={name:identity(frames/(name+'-source.png')) for name in names},orthos={p['id']:identity(p['path']) for p in cfg['products']});atomic_json(root/'inputs.json',inputs)
    gdal.SetCacheMax(64<<20);surface=Surface(load_triangles(cfg['mesh']));datasets={p['id']:gdal.Open(p['path']) for p in cfg['products']};rows=[];missing=Counter();closure=[];started=time.time();attempts=0;eligible=0
    def gray(a):return cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_RGB2GRAY).astype(float)
    def zncc(a,b):
        a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b);return float(a@b/den) if den>1e-8 else 0.
    def chip(ds,xy,mask):
        gt=ds.GetGeoTransform()
        if gt[2] or gt[4]:raise ValueError('Rotated raster requires explicit support')
        uv=np.column_stack([(xy[:,0]-gt[0])/gt[1]-.5,(xy[:,1]-gt[3])/gt[5]-.5]);valid=mask&np.isfinite(uv).all(1)&(uv[:,0]>=1)&(uv[:,1]>=1)&(uv[:,0]<ds.RasterXSize-1)&(uv[:,1]<ds.RasterYSize-1)
        if not valid.any():return None,None,'outside_raster_or_geometry'
        lo=np.floor(uv[valid].min(0)).astype(int)-1;hi=np.ceil(uv[valid].max(0)).astype(int)+2;lo=np.maximum(lo,0);hi=np.minimum(hi,[ds.RasterXSize,ds.RasterYSize]);size=hi-lo
        if max(size)>512:return None,None,'patch_exceeds512pixel_bounded_read'
        q=np.where(valid[:,None],uv-lo,0).astype(np.float32).reshape(17,17,2);bands=[]
        for b in range(1,min(4,ds.RasterCount)+1):
            a=np.frombuffer(ds.GetRasterBand(b).ReadRaster(int(lo[0]),int(lo[1]),int(size[0]),int(size[1]),buf_type=gdal.GDT_Byte),np.uint8).reshape(size[1],size[0]);bands.append(cv2.remap(a,q[:,:,0],q[:,:,1],cv2.INTER_LINEAR))
        rgb=np.stack(bands[:3],-1);good=valid.reshape(17,17)&(rgb.max(2)>0)
        if len(bands)==4:good&=bands[3]>0
        return gray(rgb),good,None
    for name in names:
        pose=poses[name];R=np.asarray(pose['R']);C=np.asarray(pose['C']);f=pose['focal']*max(rw,rh);pp=np.array([rw/2-cx,rh/2-cy]);source=gray(np.array(Image.open(frames/(name+'-source.png')).convert('RGB')));source_valid=cv2.erode((source>8).astype(np.uint8),np.ones((5,5),np.uint8))>0
        for y in [round(h*v) for v in [.15,.5,.85]]:
            for x in [round(w*v) for v in [.1,.3,.5,.7,.9]]:
                attempts+=1;p=np.s_[y-8:y+9,x-8:x+9];reference=source[p];source_mask=source_valid[p]
                if source_mask.mean()<.9 or reference[source_mask].std()<3:continue
                eligible+=1;u,v=np.meshgrid(np.arange(x-8,x+9),np.arange(y-8,y+9));pixels=np.column_stack([u.ravel()+.5,v.ravel()+.5]);rays=np.column_stack([(pixels[:,0]-pp[0])/f,(pixels[:,1]-pp[1])/f,np.ones(289)])@R;hits=[surface.intersect(C,ray) for ray in rays];hitmask=np.array([hit is not None for hit in hits]);points=np.array([hit if hit is not None else [np.nan]*3 for hit in hits]);world=points[:,:2]+origin
                if hitmask.any():
                    camera=(points[hitmask]-C)@R.T;projected=camera[:,:2]/camera[:,2,None]*f+pp;closure.append(float(np.max(np.abs(projected-pixels[hitmask]))))
                row=dict(name=name,x=x,y=y,geometry_coverage=float(hitmask.mean()),products={},comparisons={});patches={}
                for key,ds in datasets.items():
                    value,mask,error=chip(ds,world,hitmask)
                    if error:row['products'][key]=dict(missing=error,coverage=0.);missing[key+':'+error]+=1;continue
                    coverage=float((mask&source_mask).mean());row['products'][key]=dict(coverage=coverage,covered=coverage>=.9);patches[key]=(value,mask)
                for a,b in cfg['comparisons']:
                    if a not in patches or b not in patches or not all(row['products'][k].get('covered',False) for k in [a,b]):continue
                    common=source_mask&patches[a][1]&patches[b][1];scores={k:zncc(reference[common],patches[k][0][common]) for k in [a,b]};row['comparisons'][a+':'+b]=dict(scores=scores,gain=scores[b]-scores[a])
                rows.append(row)
                atomic_json(root/'progress.json',dict(attempted=attempts,total=len(names)*15,source_eligible=eligible,elapsed_seconds=time.time()-started))
    comparisons={}
    for a,b in cfg['comparisons']:
        key=a+':'+b;paired=[r['comparisons'][key]['gain'] for r in rows if key in r['comparisons']];comparisons[key]=dict(common_patches=len(paired),median_gain=float(np.median(paired)) if paired else None,mean_gain=float(np.mean(paired)) if paired else None,improve_over_point02=sum(v>.02 for v in paired),worsen_over_point02=sum(v<-.02 for v in paired))
    result=dict(inputs=inputs,attempted_patches=attempts,source_eligible_patches=eligible,covered_patches={key:sum(r['products'][key].get('covered',False) for r in rows) for key in datasets},comparisons=comparisons,rows=rows,missing=dict(missing),maximum_reprojection_closure_px=max(closure,default=0),elapsed_seconds=time.time()-started,method='Fixed15sourcepatchesperheldoutframe; native512pixelcrop; 289exactmeshintersectionsper17pixelpatch; actualexportedGeoTIFFsamplesbounded512pixelread. Sharedgeometry/camera/pose; pairwisecommonmasks, explicitmissingcoverage. No fittedimagealignment, planeapproximation or manualregionselection.',limitations='Unusedimagepixels but PnPposes depend on the same frozenSfMlandmarks. Sourcephoto agreement is not independent survey/map accuracy. Texture-only study uses one fixed surface for all rasters.')
    if result['maximum_reprojection_closure_px']>1e-5:raise ValueError('Sourcepixel/mesh-ray convention failed closure')
    atomic_json(root/'results.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

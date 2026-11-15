"""Bounded diagnostic of immutable SCAN identities and surface intersections.

This audit never chooses production observations or changes reconstruction.
Massive raster inputs are metadata-read then cropped to <=384 pixels per side.
"""
import argparse,csv,gzip,json,time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
from .scan_controls import sha,main_component
from .scan_bundle import freeze_graph
from .surface_check import Surface,load_triangles
from .schema import atomic_json


def intersections(surface,origin,direction):
    """All positive ray/triangle intersections, merged at shared triangle edges."""
    origin=np.asarray(origin);direction=np.asarray(direction);stack=[0];hits=[]
    while stack:
        lo,hi,left,right,ids=surface.nodes[stack.pop()];t0,t1=0.,np.inf;valid=True
        for axis in range(3):
            if abs(direction[axis])<1e-12:
                if not lo[axis]<=origin[axis]<=hi[axis]:valid=False;break
            else:
                a,b=sorted(((lo[axis]-origin[axis])/direction[axis],(hi[axis]-origin[axis])/direction[axis]))
                t0=max(t0,a);t1=min(t1,b)
                if t1<t0:valid=False;break
        if not valid:continue
        if ids is None:stack.extend((left,right));continue
        tri=surface.triangles[ids];e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
        h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h);ok=np.abs(det)>1e-10
        inv=np.divide(1.,det,out=np.zeros_like(det),where=ok);s=origin-tri[:,0]
        u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,e1);v=inv*(q@direction);t=inv*np.einsum('ij,ij->i',e2,q)
        ok&=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>1e-6)
        hits.extend((float(t[i]),int(ids[i])) for i in np.flatnonzero(ok))
    unique=[]
    for h in sorted(hits):
        if not unique or h[0]-unique[-1][0]>.01:unique.append(h)
    return unique


def raw_pixel(actual,k,d):
    q=np.asarray(actual)*2
    ray=np.array([[(q[0]-k[0,2])/k[0,0],(q[1]-k[1,2])/k[1,1],1.]])
    return cv2.projectPoints(ray,np.zeros(3),np.zeros(3),k,d)[0].reshape(2)


def map_chip(ds,xy,span=64,size=384):
    from osgeo import gdal
    x,y=xy;b=[x-span/2,y-span/2,x+span/2,y+span/2]
    out=gdal.Warp('',ds,format='MEM',dstSRS='EPSG:32636',outputBounds=b,width=size,height=size,
        resampleAlg='bilinear',overviewLevel='NONE',warpMemoryLimit=32<<20,dstAlpha=True)
    if out is None:raise ValueError('Bounded crop failed')
    rgb=np.stack([np.frombuffer(out.GetRasterBand(i).ReadRaster(buf_type=gdal.GDT_Byte),np.uint8).reshape(size,size) for i in (1,2,3)],axis=-1)
    return Image.fromarray(rgb),b


def mark(im,p,color='red'):
    d=ImageDraw.Draw(im);x,y=p;d.line((x-8,y,x+8,y),fill=color,width=2);d.line((x,y-8,x,y+8),fill=color,width=2)


def build(args):
    from opensfm import dataset
    from osgeo import gdal
    started=time.time();out=args.output;out.mkdir(parents=True,exist_ok=True)
    spec=json.load(open(args.sample));rows={r['name']:r for r in json.load(open(args.baseline/'rows.json'))}
    data=dataset.DataSet(str(args.baseline/'sparse/odm_input/opensfm'));rec=data.load_reconstruction()[0]
    graph,ids,_=freeze_graph(rec,data.load_tracks_manager(),main_component(args.baseline,set(rec.shots)),data.config)
    xyz=np.array([rec.points[p].coordinates for p in ids]);tree=cKDTree(xyz[:,:2])
    origin=np.array(json.load(open(args.baseline/'deliverables/transform.json'))['mesh_to_global_utm_translation'])
    products={p['id']:p for p in json.load(open(args.surface_inputs))['products'] if p['id'] in ('oldfast','dense')}
    surfaces={k:Surface(load_triangles(p['mesh'])) for k,p in products.items()}
    reference=gdal.Open(str(args.reference));gdal.SetCacheMax(128<<20);cv2.setNumThreads(1)
    raw_cache={};video_cache={};csv_cache={};pose_cache={};source_hashes={};video_hashes={}
    corpus_manifest={str(args.corpus/r['path']):r for r in json.load(open(args.corpus/'manifest.json'))}
    def verify(p):
        p=Path(p);h=sha(p);expected=corpus_manifest[str(p)]
        if h!=expected['sha256'] or p.stat().st_size!=expected['bytes']:raise ValueError('SCAN source changed')
        source_hashes[str(p)]=h
    def frame(name):
        if name in raw_cache:return raw_cache[name]
        r=rows[name];p=Path(r['image_path']);assert sha(p)==r['image_sha256']
        im=cv2.imread(str(p));assert im.shape[:2]==(1080,1920)
        if r['video_path'] not in video_cache:
            h=sha(Path(r['video_path']));assert h==r['source_video_sha256'];video_hashes[r['video_path']]=h
            cap=cv2.VideoCapture(r['video_path']);assert cap.isOpened();video_cache[r['video_path']]=cap
        cap=video_cache[r['video_path']];assert cap.set(cv2.CAP_PROP_POS_FRAMES,r['frame'])
        ok,decoded=cap.read();assert ok
        mae=float(np.mean(np.abs(im.astype(float)-decoded.astype(float))));maximum=int(np.max(np.abs(im.astype(int)-decoded.astype(int))))
        result=(im,dict(image_sha256=sha(p),video_frame=r['frame'],video_decode_mae=mae,video_decode_maximum=maximum,
            video_next_frame_index=float(cap.get(cv2.CAP_PROP_POS_FRAMES)),video_fps=float(cap.get(cv2.CAP_PROP_FPS))))
        raw_cache[name]=result;return result
    def source_measurement(m):
        source=m['source'];index=m['source_frame_index'];name=m['shot']
        if source not in csv_cache:
            verify(source);csv_cache[source]={(int(v['sourceFrameIndex']),v['match_id']):v for v in csv.DictReader(gzip.open(source,'rt'))}
            posefile=Path(source).parents[3]/'poses.jsonl.gz';verify(posefile);pose_cache[source]=[json.loads(x) for x in gzip.open(posefile,'rt')]
        v=csv_cache[source][index,str(m['match_id'])];pose=pose_cache[source][index]
        assert pose['frame_number']==rows[name]['frame'] and pose['utm_zone']==36 and pose['utm_north']
        assert v['lifted_ok']=='true' and v['final_inlier']=='true'
        actual=np.array([float(v[k]) for k in ('actual_u','actual_v')]);xy=np.array([float(v[k]) for k in ('world_x','world_y')])
        expected=m.get('world_xyz',m.get('xy'))[:2];assert np.max(np.abs(xy-expected))<1e-5
        r=rows[name];k=np.array(r['camera']['K']);d=np.array(r['camera']['D']);raw=raw_pixel(actual,k,d)
        normalized=(raw-[(1920-1)/2,(1080-1)/2])/1920
        if 'refined_normalized_uv' in m:assert np.linalg.norm(normalized-m['refined_normalized_uv'])*1920<.001
        im,proof=frame(name);ix,iy=np.rint(raw).astype(int);pad=96
        crop=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop((ix-pad,iy-pad,ix+pad,iy+pad)).resize((384,384))
        mark(crop,(192,192))
        if 'feature_normalized_uv' in m:
            native=np.array(m['feature_normalized_uv'])*1920+[(1920-1)/2,(1080-1)/2]
            mark(crop,((native[0]-ix+pad)*2,(native[1]-iy+pad)*2),'lime')
        return crop,dict(shot=name,source=source,source_frame_index=index,match_id=str(m['match_id']),actual_uv=actual.tolist(),
            raw_uv=raw.tolist(),world_xyz=[float(v[k]) for k in ('world_x','world_y','world_z')],
            source_frame_identity_passed=True,coordinate_roundtrip_px=float(np.linalg.norm(cv2.undistortPoints(raw.reshape(1,1,2),k,d,P=k).reshape(2)/2-actual)),**proof)
    records=[]
    for row in spec['records']:
        rid=row['id'];proofs=[];chips=[];surface_info={}
        if row['kind']=='heldout':measurements=[row['control']];xy=np.array(row['control']['world_xyz'][:2])
        else:
            a=row['anchor'];ref=next(m for m in a['measurements'] if m['shot']==a['reference_shot'])
            others=[m for m in a['measurements'] if m['shot']!=ref['shot']]
            second=sorted(others,key=lambda m:(m['source']==ref['source'],m['flight']==ref['flight'],m['shot']))[0]
            measurements=[ref,second];xy=np.array(a['xy'])
        for m in measurements:
            chip,proof=source_measurement(m);proofs.append(proof);chips.append((chip,f"raw frame {rows[m['shot']]['frame']} (red SCAN, green native)"))
        for span in (64,16):
            chip,bounds=map_chip(reference,xy,span);mark(chip,(192,192))
            chips.append((chip,f'reference {span}m, red = SCAN XY'))
        if row['kind']=='heldout':
            m=row['control'];shot=rec.shots[m['shot']];o=shot.pose.get_origin();direction=shot.pose.get_rotation_matrix().T@shot.camera.pixel_bearing(m['refined_normalized_uv'])
            for label,surface in surfaces.items():
                hits=intersections(surface,o,direction);assert hits
                t,tid=hits[0];hit=o+t*direction;tri=surface.triangles[tid]
                np.testing.assert_allclose(hit+origin,row[label+'_hit'],atol=.005)
                edge=np.roll(tri,-1,axis=0)-tri;normal=np.cross(edge[0],-edge[2]);normal/=np.linalg.norm(normal)
                distances,near=tree.query(hit[:2],k=20);near=near[distances<=10]
                vertical_origin=np.r_[xy-origin[:2],surface.nodes[0][1][2]+100]
                vertical=intersections(surface,vertical_origin,np.array([0.,0.,-1.]))
                target=None;occluded=None;target_residual=None
                if vertical:
                    target=vertical_origin+np.array([0.,0.,-vertical[0][0]])
                    ray=target-o;length=np.linalg.norm(ray);occlusion=intersections(surface,o,ray/length)
                    occluded=bool(occlusion and occlusion[0][0]<length-.1)
                    target_residual=float(np.linalg.norm(shot.project(target)-m['refined_normalized_uv'])*1920)
                surface_info[label]=dict(first_triangle=tid,positive_surface_intersections=len(hits),ray_distances_m=[h[0] for h in hits[:10]],
                    hit_utm=(hit+origin).tolist(),triangle_vertices_local=tri.tolist(),maximum_triangle_edge_m=float(np.linalg.norm(edge,axis=1).max()),
                    surface_slope_deg=float(np.degrees(np.arccos(abs(normal[2])))),nearby_active_landmarks_within_10m=len(near),
                    nearest_active_landmark_xy_m=float(distances[0]),nearby_landmark_median_z=float(np.median(xyz[near,2])) if len(near) else None,
                    hit_height_minus_nearby_landmark_median_m=float(hit[2]-np.median(xyz[near,2])) if len(near) else None,
                    surface_at_reference_xy_local=None if target is None else target.tolist(),reference_xy_surface_occluded=occluded,
                    reference_xy_surface_projection_error_raw_px=target_residual)
            # Identical map windows from the actual FAST/DENSE ortho products.
            for label in ('oldfast','dense'):
                mesh=Path(products[label]['mesh']);ortho=mesh.parent.parent/'odm_orthophoto/odm_orthophoto.tif'
                ds=gdal.Open(str(ortho));chip,_=map_chip(ds,xy,64);mark(chip,(192,192));chips.append((chip,label+' ortho, same 64m window'))
        canvas=Image.new('RGB',(384*len(chips),434),'#17212b');draw=ImageDraw.Draw(canvas)
        for j,(chip,label) in enumerate(chips):canvas.paste(chip,(384*j,50));draw.text((384*j+5,28),label,fill='white')
        draw.text((5,5),f"{rid}: {row['kind']} / {row['stratum']} / {measurements[0]['flight']}",fill='white')
        canvas.save(out/(rid+'.png'))
        records.append(dict(id=rid,kind=row['kind'],stratum=row['stratum'],proofs=proofs,surfaces=surface_info,image=rid+'.png',visual_verdict='pending'))
        print('Audited record',rid,flush=True)
    # Independent archived query-domain checks, one first-frame JPEG per used source.
    contracts=[]
    for source in sorted(csv_cache):
        metas=sorted(Path(source).parent.glob('*_meta.json'))
        meta=next(json.load(open(p)) for p in metas if json.load(open(p))['sourceFrameIndex']==0)
        pose=pose_cache[source][0];frame_number=pose['frame_number'];flight=Path(source).parts[-9]
        matches=[r for r in rows.values() if r['frame']==frame_number and r['flight'] in source]
        assert len(matches)==1;r=matches[0];im,proof=frame(r['name']);k=np.array(r['camera']['K']);d=np.array(r['camera']['D'])
        predicted=cv2.resize(cv2.undistort(im,k,d),(960,540),interpolation=cv2.INTER_CUBIC)
        jpg=Path(source).parent/meta['actual_image']['path'];verify(jpg);actual=cv2.imread(str(jpg));assert actual.shape==predicted.shape
        mae=float(np.mean(np.abs(actual.astype(float)-predicted.astype(float))))
        contracts.append(dict(source=source,archived_frame=frame_number,actual_jpeg_sha256=sha(jpg),recreated_undistorted_resized_mae=mae,
            pixel_domain_match=mae<5.,**proof))
    for cap in video_cache.values():cap.release()
    report=dict(schema='scan-surface-audit-v1',sample_sha256=sha(args.sample),source_sha256=sha(Path(__file__)),
        source_hashes=source_hashes,video_hashes=video_hashes,records=records,archived_pixel_domain_checks=contracts,
        frame_and_coordinate_checks_passed=all(p['source_frame_identity_passed'] and p['video_decode_mae']<2. for r in records for p in r['proofs']),
        archived_pixel_domain_checks_passed=all(c['pixel_domain_match'] for c in contracts),elapsed_seconds=time.time()-started,
        limitation='Source identity and numeric conventions do not prove a correct physical match. Visual records remain pending until inspected. SCAN height is not used as truth; no production fitting selection changes.')
    atomic_json(out/'audit.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('sample','baseline','surface-inputs','reference','corpus','output'):p.add_argument('--'+name,type=Path,required=True)
    build(p.parse_args())
if __name__=='__main__':main()

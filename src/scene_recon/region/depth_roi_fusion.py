"""Fuse already-computed depth inside the generic whole-project XY domain.

Copies native maps to isolated scratch and zeros only samples whose native
XYZ projects outside the same project cloud envelope+40m used for delivery.
Every inside depth value, normal, confidence and camera remains unchanged.
"""
import argparse,json,shutil,subprocess,time
from pathlib import Path
import numpy as np
from .schema import atomic_json
from .surface_reconstruction import identity
from .surface_aoi import envelope
from .depth_consensus import header

def run(cfg,root):
    from opensfm import io
    root=Path(root);source=Path(cfg['source_dense']);original=Path(cfg['depth_source_cache'])/'opensfm/undistorted/openmvs/depthmaps';work=Path(cfg['cache']);mvs=work/'opensfm/undistorted/openmvs';depths=mvs/'depthmaps';depths.mkdir(parents=True,exist_ok=True)
    seed=source/'opensfm/undistorted/openmvs/scene.mvs';recfile=source/'opensfm/undistorted/reconstruction.json';cloud=source/'odm_filterpoints/point_cloud.ply';signature=dict(config=cfg,seed=identity(seed),rectified=identity(recfile),fusion_domain=identity(cloud),padding_m=40.,algorithm_sha256=identity(__file__)['sha256']);receipt=root/'depth-complete.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['inputs']!=signature or identity(saved['scene']['path'])!=saved['scene']:raise ValueError('Completed bounded depth scene changed')
        for path,expected in saved['depth_maps'].items():
            if identity(path)!=expected:raise ValueError('Bounded depth cache changed/lost')
        return saved
    if original.resolve()==depths.resolve():raise ValueError('Cannot modify original full-domain depth maps')
    cloud=source/'odm_filterpoints/point_cloud.ply';lo,hi=envelope(cloud);lo-=40;hi+=40;rec=io.reconstructions_from_json(json.loads(recfile.read_text()))[0];source_maps={};maps={};checks=[];counts=[]
    for p in sorted(original.glob('depth*.dmap')):
        h=header(p);shot=rec.shots[h['name']];w,v=h['w'],h['h'];expected=np.array([[shot.camera.focal*max(w,v),0,(w-1)/2],[0,shot.camera.focal*max(w,v),(v-1)/2],[0,0,1.]])
        check=dict(name=h['name'],width=w,height=v,K_error=float(np.max(np.abs(h['K']-expected))),R_error=float(np.max(np.abs(h['R']-shot.pose.get_rotation_matrix()))),C_error_m=float(np.linalg.norm(h['C']-shot.pose.get_origin())))
        if max(w,v)!=cfg['max_resolution'] or check['K_error']>1e-5 or check['R_error']>1e-6 or check['C_error_m']>1e-5:raise ValueError('Original native depth/camera check failed: '+str(check))
        checks.append(check);source_maps[str(p)]=identity(p);dest=depths/p.name
        stamp=root/(p.name+'.crop.json')
        if stamp.exists():
            old=json.loads(stamp.read_text())
            if old['source']!=source_maps[str(p)] or identity(dest)!=old['output']:raise ValueError('Bounded depth map changed')
            maps[str(dest)]=old['output'];counts.append(old['counts']);continue
        shutil.copyfile(p,dest);data=np.memmap(dest,mode='r+',dtype='<f4',offset=h['offset'],shape=(v,w));before=np.array(data);yy,xx=np.indices((v,w));x=(xx-h['K'][0,2])*before/h['K'][0,0];y=(yy-h['K'][1,2])*before/h['K'][1,1];R=h['R'];C=h['C'];east=R[0,0]*x+R[1,0]*y+R[2,0]*before+C[0];north=R[0,1]*x+R[1,1]*y+R[2,1]*before+C[1];keep=(before>0)&np.isfinite(before)&(east>=lo[0])&(east<=hi[0])&(north>=lo[1])&(north<=hi[1]);data[~keep]=0;data.flush()
        if not np.array_equal(data[keep],before[keep]):raise ValueError('Inside-project depth values changed')
        del data;count=dict(source_valid=int(np.sum(before>0)),retained=int(keep.sum()));counts.append(count);maps[str(dest)]=identity(dest);atomic_json(stamp,dict(source=source_maps[str(p)],output=maps[str(dest)],counts=count))
    if len(checks)<.95*len(rec.shots):raise ValueError('Insufficient verified native960 depth maps')
    images=mvs.parent/'images'
    if not images.exists():images.symlink_to((source/'opensfm/undistorted/images').resolve(),target_is_directory=True)
    copied=mvs/'scene.mvs'
    if not copied.exists():shutil.copyfile(seed,copied)
    args=json.loads((root/'attempt-01-depth-command.json').read_text());args[1]=str(copied)
    for flag,value in [('-w',str(depths)),('--dense-config-file',str(mvs/'Densify.ini'))]:args[args.index(flag)+1]=value
    (mvs/'Densify.ini').write_text('Optimize = 0\nEstimation Geometric Iters = 0\nMin Views Filter = 1\n')
    args+=['--geometric-iters','0','--postprocess-dmaps','0'];atomic_json(root/'roi-fusion-command.json',args)
    atomic_json(root/'roi-depth-audit.json',dict(source_maps=source_maps,derived_maps=maps,camera_checks=checks,bounds_xy=[*lo.tolist(),*hi.tolist()],padding_m=40,source_cloud=identity(cloud),source_valid=sum(c['source_valid'] for c in counts),retained=sum(c['retained'] for c in counts),method='Whole project XY cloud envelope+40m; no Z cutoff; copied depth maps masked ONLY outside domain, unchanged inside values/normals/confidence/cameras. All maps native960 geometric-consistency already computed.'))
    started=time.time()
    with (root/'roi-fusion.log').open('a') as stream:subprocess.run(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    # Native re-estimation would replace the projected-domain mask; reject it.
    for path,expected in maps.items():
        if identity(path)!=expected:raise ValueError('Fusion modified/re-estimated bounded depth maps')
    if identity(seed)!=signature['seed'] or identity(recfile)!=signature['rectified']:raise ValueError('Original camera/scene changed')
    for path,expected in source_maps.items():
        if identity(path)!=expected:raise ValueError('Original full-domain depth map changed')
    result=dict(inputs=signature,scene=identity(mvs/'scene_dense.mvs'),depth_maps=maps,camera_checks=checks,working_folder=str(depths),elapsed_seconds=time.time()-started,visibility_carving_applied=False,roi_audit=identity(root/'roi-depth-audit.json'),recovery='Original40GiB full-domain fusion failed; native960 depth preserved, full-project XY-domain fusion performed without lowering resolution or altering inside depth estimates')
    atomic_json(receipt,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

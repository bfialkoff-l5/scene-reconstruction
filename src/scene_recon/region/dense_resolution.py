"""Isolated native depth-resolution experiment with frozen camera verification.

Uses the exact recorded native densification command, changing only output
layout, worker count and maximum depth resolution. Never invokes visibility
carving or recomputes SfM. Regenerable caches may be on a separate scratch disk.
"""
import argparse, json, re, shlex, shutil, subprocess, time
from pathlib import Path
import numpy as np
from .schema import atomic_json
from .surface_reconstruction import identity
from .depth_consensus import header

def validate_initialization(cfg):
    if cfg.get('neighbors') and not cfg.get('initial_depths'):
        raise ValueError('Pinned native custom-neighbor path requires verified baseline depth initialization')

def run(cfg, root):
    validate_initialization(cfg)
    if cfg.get('fusion_roi'):
        from .depth_roi_fusion import run as bounded_fusion
        return bounded_fusion(cfg,root)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    source=Path(cfg['source_dense']);work=Path(cfg['cache']);cap=int(cfg['max_resolution'])
    if cap not in (640,960,1280):raise ValueError('Depth cap must be explicit:640,960 or1280')
    if work.resolve().is_relative_to(source.resolve()):raise ValueError('Depth cache must be isolated')
    seed=source/'opensfm/undistorted/openmvs/scene.mvs'
    recfile=source/'opensfm/undistorted/reconstruction.json'
    signature=dict(config=cfg,seed=identity(seed),rectified=identity(recfile))
    if cfg.get('initial_depths'):
        signature['initial_depths']={str(p):identity(p) for p in sorted(Path(cfg['initial_depths']).glob('depth*.dmap'))}
    if cfg.get('neighbors'):
        signature.update(neighbors=identity(cfg['neighbors']),algorithm=identity(__file__))
    receipt=root/'depth-complete.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['inputs']!=signature:raise ValueError('Completed depth inputs changed')
        if identity(saved['scene']['path'])!=saved['scene']:raise ValueError('Dense scene changed or scratch cache lost')
        for p,expected in saved['depth_maps'].items():
            if identity(p)!=expected:raise ValueError('Depth payload changed or scratch cache lost')
        return saved
    mvs=work/'opensfm/undistorted/openmvs';depths=mvs/'depthmaps';depths.mkdir(parents=True,exist_ok=True)
    images=mvs.parent/'images'
    if not images.exists():images.symlink_to((source/'opensfm/undistorted/images').resolve(),target_is_directory=True)
    if cfg.get('initial_depths'):
        from opensfm import io
        initial_rec=io.reconstructions_from_json(json.loads(recfile.read_text()))[0]
        for name,expected in signature['initial_depths'].items():
            p=Path(name);h=header(p);shot=initial_rec.shots[h['name']]
            if np.linalg.norm(h['C']-shot.pose.get_origin())>1e-5 or np.max(abs(h['R']-shot.pose.get_rotation_matrix()))>1e-6 or max(h['w'],h['h'])!=cap:raise ValueError('Warm depth pose/resolution mismatch')
            dest=depths/p.name
            if not dest.exists():shutil.copyfile(p,dest)
        if len(signature['initial_depths'])<.95*len(initial_rec.shots):raise ValueError('Insufficient valid warm depth maps')
    copied=mvs/'scene.mvs'
    if not copied.exists():shutil.copyfile(seed,copied)
    if identity(copied)['sha256']!=signature['seed']['sha256']:raise ValueError('Copied native scene differs')
    text=re.sub(r'\x1b\[[0-9;]*m','',(source.parent/'depth.log').read_text())
    original=next(shlex.split(line.split('running ',1)[1]) for line in text.splitlines() if '[INFO]' in line and 'running ' in line and 'DensifyPointCloud' in line)
    args=original.copy();args[1]=str(copied)
    for flag,value in [('--max-resolution',cap),('--max-threads',cfg.get('threads',4)),('-w',depths)]:args[args.index(flag)+1]=str(value)
    if cfg.get('neighbors'):
        args+=['--view-neighbors-file',str(cfg['neighbors'])]
        if '--number-views' in args:args[args.index('--number-views')+1]=str(cfg.get('number_views',12))
        else:args+=['--number-views',str(cfg.get('number_views',12))]
    ini=mvs/'Densify.ini';shutil.copyfile(original[original.index('--dense-config-file')+1],ini);args[args.index('--dense-config-file')+1]=str(ini)
    if shutil.disk_usage(work).free<30*2**30:raise RuntimeError('30GiB scratch reserve required')
    atomic_json(root/'depth-command.json',args);started=time.time()
    if cfg.get('neighbors'):
        smoke=args+['--output-view-neighbors-file',str(root/'native-neighbors.txt')]
        with (root/'neighbor-parse.log').open('w') as log:subprocess.run(smoke,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        expected=[list(map(int,line.split())) for line in Path(cfg['neighbors']).read_text().splitlines()]
        got=[list(map(int,line.split())) for line in (root/'native-neighbors.txt').read_text().splitlines()]
        expected_rows={r[0]:r[1:] for r in expected};got_rows={r[0]:r[1:] for r in got}
        if any(got_rows.get(i)!=v for i,v in expected_rows.items()) or any(v for i,v in got_rows.items() if i not in expected_rows):raise ValueError('Native parser changed requested neighbor lists')
    with (root/'depth.log').open('a') as log:subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    scene=mvs/'scene_dense.mvs'
    from opensfm import io
    rec=io.reconstructions_from_json(json.loads(recfile.read_text()))[0]
    rows=[];maps={}
    for p in sorted(depths.glob('depth*.dmap')):
        h=header(p);shot=rec.shots[h['name']];camera=shot.camera
        expected=np.array([[camera.focal*max(h['w'],h['h']),0,(h['w']-1)/2],[0,camera.focal*max(h['w'],h['h']),(h['h']-1)/2],[0,0,1.]])
        row=dict(name=h['name'],width=h['w'],height=h['h'],K_error=float(np.max(np.abs(h['K']-expected))),R_error=float(np.max(np.abs(h['R']-shot.pose.get_rotation_matrix()))),C_error_m=float(np.linalg.norm(h['C']-shot.pose.get_origin())))
        if max(h['w'],h['h'])!=cap or row['K_error']>1e-5 or row['R_error']>1e-6 or row['C_error_m']>1e-5:raise ValueError('Native depth calibration/pose/dimension mismatch: '+str(row))
        rows.append(row);maps[str(p)]=identity(p)
    if len(rows)<.95*len(rec.shots):raise ValueError('Too many missing depth maps')
    if identity(seed)!=signature['seed'] or identity(recfile)!=signature['rectified']:raise ValueError('Original camera/scene changed')
    result=dict(inputs=signature,scene=identity(scene),depth_maps=maps,camera_checks=rows,missing_depth_maps=sorted(set(rec.shots)-{r['name'] for r in rows}),elapsed_seconds=time.time()-started,working_folder=str(depths),visibility_carving_applied=False)
    if cfg.get('neighbors'):
        requested={int(v[0]):list(map(int,v[1:])) for line in Path(cfg['neighbors']).read_text().splitlines() if (v:=line.split())}
        actual=[]
        for p in sorted(depths.glob('depth*.dmap')):
            h=header(p);ids=h['ids'].tolist();expected=requested.get(ids[0])
            if expected is not None and ids[1:]!=expected[:cfg.get('number_views',12)]:raise ValueError('Native depth neighbors differ from requested list: '+h['name'])
            actual.append(dict(name=h['name'],ids=ids))
        result['actual_neighbors_verified']=actual
    if cfg.get('initial_depths'):
        for p,expected in signature['initial_depths'].items():
            if identity(p)!=expected:raise ValueError('Original initial depth map changed')
        result['valid_baseline_depth_initialization']=True
    atomic_json(receipt,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

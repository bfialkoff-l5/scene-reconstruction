"""Native observation-count subset of a complete MVS scene; no depth recompute."""
import argparse,json,subprocess,time
from pathlib import Path
import numpy as np
from .surface_reconstruction import ENGINE,identity
from .depth_consensus import cloud
from .schema import atomic_json

def run(cfg,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);cache=Path(cfg['cache']);cache.mkdir(parents=True,exist_ok=True);minimum=int(cfg['minimum_views'])
    if minimum<3:raise ValueError('This confidence test requires at least3supporting views')
    inputs=dict(config=cfg,parent=identity(cfg['parent_scene']),geometry=identity(cfg['geometry']));receipt=root/'subset-complete.json';stem=cache/'confident';scene=cache/(stem.name+'_'+str(minimum)+'views.mvs');ply=scene.with_suffix('.ply')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['inputs']!=inputs or identity(scene)!=old['scene'] or identity(ply)!=old['cloud']:raise ValueError('Completedconfidenceinput/outputchanged')
        return old
    args=[str(ENGINE/'DensifyPointCloud'),cfg['parent_scene'],'--output-file',str(stem.with_suffix('.mvs')),'--export-number-views',str(-minimum),'--archive-type','3','--max-threads','8','--resolution-level','0','--max-resolution','960','--min-resolution','320','--working-folder',cfg['working_folder'],'-v','0'];atomic_json(root/'subset-command.json',args);started=time.time()
    with (root/'subset.log').open('a') as stream:subprocess.run(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    text=(root/'subset.log').read_text()
    if 'Fused depth-maps' in text or 'Densifying point-cloud completed' in text:raise ValueError('Unexpecteddepthrecomputationduringnativeexport')
    points,_=cloud(ply);counts=np.zeros(256,np.int64)
    for start in range(0,len(points),1000000):
        b=points[start:start+1000000]
        if not np.isfinite(b['xyz']).all() or np.any(b['views']<minimum):raise ValueError('Invalidnativeconfidencesubset')
        counts+=np.bincount(b['views'],minlength=256)
    if len(points)!=cfg['expected_points']:raise ValueError('Nativepointcountdiffersfromparent-supportinventory')
    if identity(cfg['parent_scene'])!=inputs['parent'] or identity(cfg['geometry'])!=inputs['geometry']:raise ValueError('Originalscene/camerachanged')
    result=dict(inputs=inputs,scene=identity(scene),cloud=identity(ply),points=len(points),view_histogram={str(i):int(n) for i,n in enumerate(counts) if n},working_folder=cfg['working_folder'],elapsed_seconds=time.time()-started,method='PinnednativeDensifyPointCloud export-number-views negative: RemoveMinViews then Save/earlyreturn. Subsetonly; no newdepth/poses/calibration/region-specificedits. DurablysavedparentMVScontainsallretaineddataandallowsexactfilterreproduction.')
    atomic_json(receipt,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

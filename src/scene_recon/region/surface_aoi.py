"""Bound a surface to the existing project XY extent, with context padding.

Uses the input project's filtered cloud envelope, never selected review windows,
reference imagery or measured improvements. No height correction or smoothing.
"""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from .schema import atomic_json
from .surface_reconstruction import identity,ENGINE

def envelope(path):
    with Path(path).open('rb') as f:
        fields=[];n=None
        for _ in range(100):
            line=f.readline().decode().split()
            if line[:2]==['element','vertex']:n=int(line[2])
            if line[:1]==['property']:fields.append((line[2],{'float':'<f4','float32':'<f4','uchar':'u1','uint8':'u1'}[line[1]]))
            if line==['end_header']:break
        offset=f.tell()
    a=np.memmap(path,mode='r',offset=offset,dtype=np.dtype(fields),shape=(n,));lo=np.array([np.inf,np.inf]);hi=-lo
    for start in range(0,n,250000):
        b=a[start:start+250000]
        for j,key in enumerate(['x','y']):lo[j]=min(lo[j],float(b[key].min()));hi[j]=max(hi[j],float(b[key].max()))
    if not np.isfinite([lo,hi]).all() or np.any(hi<=lo):raise ValueError('Invalid project extent')
    return lo,hi

def run(cfg,root,stage="graphcut"):
    cloud=Path(cfg['source_dense'])/'odm_filterpoints/point_cloud.ply';original=root/(stage+'.ply');scene=root/(stage+'.mvs');receipt=root/('aoi-complete.json' if stage=='graphcut' else 'aoi-refined-complete.json');inputs=dict(cloud=identity(cloud),mesh=identity(original),scene=identity(scene),padding_m=40.)
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['inputs']!=inputs or identity(saved['mesh']['path'])!=saved['mesh'] or identity(saved['scene']['path'])!=saved['scene']:raise ValueError('Completed project surface extent changed')
        return saved
    lo,hi=envelope(cloud);lo-=40;hi+=40;center=(lo+hi)/2;half=(hi-lo)/2
    roi=root/'project-aoi.txt';roi.write_text('1 0 0\n0 1 0\n0 0 1\n'+f'{center[0]} {center[1]} 0\n'+f'{half[0]} {half[1]} 1000000\n')
    native_cfg=json.loads((root/'spec.json').read_text());out=root/(stage+'-aoi.mvs')
    args=[str(ENGINE/'ReconstructMesh'),str(scene),'--mesh-file',str(original),'--output-file',str(out),'--import-roi-file',str(roi),'--crop-to-roi','1','--decimate','1','--remove-spurious','0','--remove-spikes','0','--close-holes','0','--smooth','0','--archive-type','3','--max-threads','4','--cuda-device','-2','--working-folder',native_cfg['native_working_folder']]
    atomic_json(root/(stage+'-aoi-command.json'),args)
    with (root/(stage+'-aoi.log')).open('a') as log:subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    mesh=out.with_suffix('.ply')
    # Vertex XYZ must stay in the requested project envelope; no fitted offset.
    with mesh.open('rb') as f:
        header=[]
        while True:
            l=f.readline().decode().strip();header.append(l)
            if l=='end_header':break
        n=int(next(l.split()[-1] for l in header if l.startswith('element vertex ')));xyz=np.fromfile(f,dtype='<f4',count=n*3).reshape(n,3)
    if n<100 or np.any(xyz[:,:2].min(axis=0)<lo-.1) or np.any(xyz[:,:2].max(axis=0)>hi+.1):raise ValueError('Native AOI crop does not match requested extent')
    result=dict(inputs=inputs,mesh=identity(mesh),scene=identity(out),bounds_xy=[*lo.tolist(),*hi.tolist()],height_constraint=False,method='Existing input project cloud envelope plus40m XY context; no selected review-region corrections')
    atomic_json(receipt,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['graphcut','refined'],default='graphcut');a=p.parse_args();run(json.loads(a.spec.read_text()),a.output,a.stage)
if __name__=='__main__':main()

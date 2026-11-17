"""Whole-project mesh topology and vertical-crossing diagnostics, never cleanup.

Multiple crossings can be real trees/buildings/undersides. These measurements
are comparable diagnostics and do not classify faces as erroneous.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .schema import atomic_json
from .surface_reconstruction import identity

def mesh_arrays(path):
    with Path(path).open('rb') as stream:
        lines=[]
        for _ in range(100):
            line=stream.readline().decode('ascii').strip();lines.append(line)
            if line=='end_header':break
        else:raise ValueError('Missing mesh header')
        if lines[:2]!=['ply','format binary_little_endian 1.0'] or [x for x in lines if x.startswith('property ')]!=['property float32 x','property float32 y','property float32 z','property list uint8 uint32 vertex_indices']:raise ValueError('Unsupported mesh layout')
        nv=int(next(x.split()[-1] for x in lines if x.startswith('element vertex ')));nf=int(next(x.split()[-1] for x in lines if x.startswith('element face ')))
        v=np.fromfile(stream,dtype='<f4',count=nv*3).reshape(-1,3);payload=np.fromfile(stream,dtype=np.dtype([('n','u1'),('i','<u4',(3,))]),count=nf)
        if len(v)!=nv or len(payload)!=nf or np.any(payload['n']!=3) or np.any(payload['i']>=nv) or not np.isfinite(v).all() or stream.read(1):raise ValueError('Invalid triangular mesh')
    return v,payload['i']

def crossings(v,f,origin,step):
    origin=np.asarray(origin,float)
    if origin.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(step) or step<=0:raise ValueError('Invalid lattice')
    lo=np.floor((v.min(0)[:2]+origin[:2])/step).astype(np.int64);hi=np.ceil((v.max(0)[:2]+origin[:2])/step).astype(np.int64);nx,ny=hi-lo+1
    if nx*ny>5_000_000:raise ValueError('Lattice budget exceeded; use a bounded project mesh')
    hits=[]
    for begin in range(0,len(f),10000):
        ids=np.arange(begin,min(begin+10000,len(f)));t=v[f[ids]].astype(float)
        low=np.ceil((t[:,:,:2].min(1)+origin[:2])/step).astype(np.int64);high=np.floor((t[:,:,:2].max(1)+origin[:2])/step).astype(np.int64)
        size=np.maximum(high-low+1,0);n=size[:,0]*size[:,1]
        if n.sum()>10_000_000:raise ValueError('Projected triangle budget exceeded')
        ii=np.repeat(np.arange(len(ids)),n)
        if not len(ii):continue
        offset=np.arange(len(ii))-np.repeat(np.cumsum(n)-n,n);ix=low[ii,0]+offset%size[ii,0];iy=low[ii,1]+offset//size[ii,0]
        xy=np.stack([ix,iy],1)*step-origin[:2];a=t[ii,0];b=t[ii,1]-a;c=t[ii,2]-a;p=xy-a[:,:2]
        det=b[:,0]*c[:,1]-b[:,1]*c[:,0];ok=abs(det)>1e-10;inv=np.divide(1.,det,out=np.zeros_like(det),where=ok)
        u=(p[:,0]*c[:,1]-p[:,1]*c[:,0])*inv;w=(b[:,0]*p[:,1]-b[:,1]*p[:,0])*inv
        ok&=(u>=-1e-9)&(w>=-1e-9)&(u+w<=1+1e-9);z=a[:,2]+u*b[:,2]+w*c[:,2]+origin[2]
        hits.append(np.rec.fromarrays([ix[ok],iy[ok],z[ok],ids[ii[ok]]],names='x,y,z,face'))
    if not hits:raise ValueError('No lattice intersections')
    h=np.concatenate(hits);h=h[np.lexsort((h['z'],h['y'],h['x']))]
    boundary=(np.diff(h['x'])!=0)|(np.diff(h['y'])!=0)
    h=h[np.r_[True,boundary|(np.diff(h['z'])>.1)]]
    boundary=(np.diff(h['x'])!=0)|(np.diff(h['y'])!=0);starts=np.flatnonzero(np.r_[True,boundary]);ends=np.r_[starts[1:],len(h)]
    gaps=np.r_[0,np.where(boundary,0,np.diff(h['z']))];largest=np.maximum.reduceat(gaps,starts)
    return h,starts,ends,largest

def run(mesh,transform,output,step=5.):
    start=time.time();output=Path(output);output.mkdir(parents=True,exist_ok=True);v,f=mesh_arrays(mesh);origin=np.array(json.loads(Path(transform).read_text())['mesh_to_global_utm_translation'])
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);g=coo_matrix((np.ones(len(edges),dtype='u1'),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr();nc,labels=connected_components(g,directed=False);fl=labels[f[:,0]];counts=np.bincount(fl,minlength=nc);del edges,g
    h,starts,ends,largest=crossings(v,f,origin,step);n=ends-starts
    np.savez_compressed(output/'crossings.npz',x=h['x'],y=h['y'],z=h['z'],face=h['face'],component=fl[h['face']],starts=starts,ends=ends,largest_gap=largest,step=step)
    components=[]
    for i in np.argsort(counts)[-15:][::-1]:
        vv=v[np.unique(f[fl==i])];components.append(dict(id=int(i),faces=int(counts[i]),bounds_global=(np.array([vv.min(0),vv.max(0)])+origin).tolist()))
    result=dict(mesh=identity(mesh),transform=identity(transform),algorithm=identity(__file__),vertices=len(v),faces=len(f),components=nc,largest_components=components,lattice_m=step,covered_samples=len(starts),multiple_crossings=int((n>1).sum()),gap_over_m={str(t):int((largest>t).sum()) for t in [.5,1.,3.,10.]},elapsed_seconds=time.time()-start,limits='Vertical overlap includes real objects; fixed lattice can miss small features. Not an error classifier or deletion policy.')
    atomic_json(output/'layers.json',result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mesh',type=Path,required=True);p.add_argument('--transform',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--spacing',type=float,default=5.);a=p.parse_args();run(a.mesh,a.transform,a.output,a.spacing)
if __name__=='__main__':main()

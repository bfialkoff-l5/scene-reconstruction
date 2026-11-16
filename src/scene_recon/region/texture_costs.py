"""Reweight native eligible face/view costs by resolution and image sharpness.

Consumes the pinned texrecon SPT0.2 interface (uint32 face,uint16 view,float32
cost). Keeps every native entry and its visibility/angular preference. It does
not add observations, move pixels or vertices, or classify terrain by hand.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import cv2
from osgeo import gdal
from scipy.spatial.transform import Rotation
from .schema import atomic_json
from .surface_reconstruction import identity
from .surface_check import load_triangles

DTYPE=np.dtype([('face','<u4'),('view','<u2'),('cost','<f4')])

def run(cfg,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);source=Path(cfg['costs']);mesh=Path(cfg['mesh']);nvm=Path(cfg['nvm'])
    inputs={k:identity(p) for k,p in [('costs',source),('mesh',mesh),('nvm',nvm),('rectified',cfg['rectified'])]}
    receipt=root/'costs-complete.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['inputs']!=inputs or saved['algorithm_sha256']!=identity(__file__)['sha256'] or identity(saved['output']['path'])!=saved['output']:raise ValueError('Completed texture-cost inputs/source/output changed')
        for path,expected in saved['source_images'].items():
            if identity(path)!=expected:raise ValueError('Texture source photograph changed')
        return saved
    with source.open('rb') as stream:
        header_line=stream.readline();tokens=header_line.decode().split();offset=stream.tell()
    if tokens[:2]!=['SPT','0.2'] or len(tokens)!=5:raise ValueError('Unsupported native cost header')
    nf,nv,nnz=map(int,tokens[2:])
    if source.stat().st_size!=offset+nnz*DTYPE.itemsize:raise ValueError('Native SPT0.2 payload layout differs from pinned uint32/uint16/float32 ABI')
    costs=np.memmap(source,mode='r',dtype=DTYPE,offset=offset,shape=(nnz,))
    triangles=load_triangles(mesh)
    if len(triangles)!=nf:raise ValueError('Native mesh preparation changed face order/population; cannot reassign costs')
    centers=triangles.mean(axis=1);normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20);del triangles
    lines=[v.strip() for v in nvm.read_text().splitlines() if v.strip()]
    if lines[0]!='NVM_V3' or int(lines[1])!=nv:raise ValueError('NVM view population mismatch')
    rect=json.loads(Path(cfg['rectified']).read_text())[0];rotations=[];origins=[];focals=[];maps=[];images={};checks=[]
    gdal.SetCacheMax(64<<20);cv2.setNumThreads(1)
    for i,line in enumerate(lines[2:2+nv]):
        fields=line.split();path=(nvm.parent/fields[0]).resolve();focal=float(fields[1]);qw,qx,qy,qz=map(float,fields[2:6]);C=np.array(list(map(float,fields[6:9])));R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix()
        if any(float(v)!=0 for v in fields[9:]):raise ValueError('Expected native already rectified zero-distortion NVM')
        shot=rect['shots'][path.name];camera=rect['cameras'][shot['camera']];expectedR=cv2.Rodrigues(np.array(shot['rotation']))[0];expectedC=-expectedR.T@shot['translation'];w,h=camera['width'],camera['height']
        check=dict(name=path.name,center_m=float(np.linalg.norm(C-expectedC)),rotation=float(np.max(np.abs(R-expectedR))),focal_px=abs(focal-camera['focal']*max(w,h)))
        if check['center_m']>1e-5 or check['rotation']>1e-6 or check['focal_px']>1e-5:raise ValueError('NVM calibration/pose ordering mismatch: '+str(check))
        checks.append(check);ds=gdal.Open(str(path));rgb=np.stack([np.frombuffer(ds.GetRasterBand(b).ReadRaster(0,0,w,h,buf_xsize=640,buf_ysize=360),np.uint8).reshape(360,640) for b in [1,2,3]],axis=-1)
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32);gray=cv2.GaussianBlur(gray,(0,0),.5)
        lap=cv2.Laplacian(gray,cv2.CV_32F);gx=cv2.Sobel(gray,cv2.CV_32F,1,0);gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
        sharp=cv2.boxFilter(lap*lap,-1,(15,15))/(cv2.boxFilter(gx*gx+gy*gy,-1,(15,15))+1.)
        maps.append(cv2.resize(sharp,(160,90),interpolation=cv2.INTER_AREA));rotations.append(R);origins.append(C);focals.append(focal);images[str(path)]=identity(path)
    maps=np.asarray(maps);rotations=np.asarray(rotations);origins=np.asarray(origins);focals=np.asarray(focals)
    if len({(c['width'],c['height']) for c in rect['cameras'].values()})!=1:raise ValueError('Mixed image modes need explicit projection support')
    cache=Path(cfg.get('scratch',root));cache.mkdir(parents=True,exist_ok=True);metrics=np.memmap(cache/'pair-quality.f32',mode='w+',dtype='<f4',shape=(nnz,2));best_res=np.zeros(nf,np.float32);best_sharp=np.zeros(nf,np.float32);started=time.time()
    for start in range(0,nnz,250000):
        end=min(nnz,start+250000);batch=costs[start:end];fi=batch['face'];vi=batch['view']
        if np.any(fi>=nf) or np.any(vi>=nv) or not np.isfinite(batch['cost']).all() or np.any((batch['cost']<0)|(batch['cost']>1)):raise ValueError('Invalid sparse native costs')
        delta=centers[fi]-origins[vi];p=np.einsum('nij,nj->ni',rotations[vi],delta);z=p[:,2]
        if np.any(z<=0):raise ValueError('Native eligible projection behind camera')
        u=(focals[vi]*p[:,0]/z+(w-1)/2)/w*160;v=(focals[vi]*p[:,1]/z+(h-1)/2)/h*90
        if np.any((u<0)|(u>=160)|(v<0)|(v>=90)):raise ValueError('Native eligible face center outside source image')
        sharp=maps[vi,np.clip(v.astype(int),0,89),np.clip(u.astype(int),0,159)]
        resolution=focals[vi]*np.sqrt(np.abs(np.einsum('ij,ij->i',normals[fi],delta))/z**3)
        metrics[start:end,0]=resolution;metrics[start:end,1]=sharp;np.maximum.at(best_res,fi,resolution);np.maximum.at(best_sharp,fi,sharp)
    output=root/'quality-costs.spt';changed=0;before_sum=0.;after_sum=0.
    with output.open('wb') as stream:
        stream.write(header_line)
        for start in range(0,nnz,250000):
            end=min(nnz,start+250000);batch=np.array(costs[start:end]);fi=batch['face'];values=metrics[start:end]
            relative_resolution=np.divide(values[:,0],best_res[fi],out=np.ones(len(batch)),where=best_res[fi]>1e-10);relative_sharp=np.divide(values[:,1],best_sharp[fi],out=np.ones(len(batch)),where=best_sharp[fi]>1e-10)
            weight=(.25+.75*np.sqrt(np.clip(relative_resolution,0,1)))*(.25+.75*np.sqrt(np.clip(relative_sharp,0,1)))
            old=batch['cost'].copy();batch['cost']=1-(1-old)*weight;changed+=int(np.sum(np.abs(batch['cost']-old)>1e-6));before_sum+=float(old.sum());after_sum+=float(batch['cost'].sum());stream.write(batch.tobytes())
    if output.stat().st_size!=offset+nnz*DTYPE.itemsize:raise ValueError('Reweighted cost output size differs')
    if inputs!={k:identity(p) for k,p in [('costs',source),('mesh',mesh),('nvm',nvm),('rectified',cfg['rectified'])]}:raise ValueError('Source geometry/costs changed')
    result=dict(inputs=inputs,output=identity(output),faces=nf,views=nv,eligible_entries=nnz,changed_costs=changed,mean_cost_before=before_sum/nnz,mean_cost_after=after_sum/nnz,camera_checks=checks,source_images=images,elapsed_seconds=time.time()-started,policy='Native visibility/angular score multiplied by per-face relative projected area resolution and bounded contrast-normalized source sharpness; weights [.0625,1]; entries/face order unchanged. No region-specific thresholds or geometric corrections.',limitations='Source-photo sharpness can respond to noise and aliasing; test actual renders, coverage and seams rather than treating this score as ground truth.')
    result['algorithm_sha256']=identity(__file__)['sha256'];atomic_json(receipt,result);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

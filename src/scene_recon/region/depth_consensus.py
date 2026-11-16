"""Experimental, flight-balanced recovery of missing dense geometry.

One policy applies to the full cloud. Existing native geometry is the fallback;
this module never consumes review-window IDs, SCAN holdouts or image residuals.
"""
import argparse,json,os,struct,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .schema import atomic_json
from .scan_controls import sha

RULE=dict(xy_cell_m=2.,z_cell_m=.5,minimum_raw_points=5,missing_support_m=1.,
 relative_depth_tolerance=.02,smooth_range_fraction=.01,minimum_maps_per_flight=3,
 minimum_agreeing_flights=3,minimum_direction_span_deg=1.,minimum_agreement_margin=.20,
 maximum_free_space_fraction=.5,minimum_coherent_neighbors=3,neighbor_height_tolerance_m=2.)

def cloud(path):
 with Path(path).open('rb') as f:
  lines=[]
  for _ in range(60):
   s=f.readline().decode('ascii').strip();lines.append(s)
   if s=='end_header':break
  else:raise ValueError('Invalid PLY header')
  offset=f.tell()
 props=[x for x in lines if x.startswith('property')]
 # Native FPCFilter keeps the same binary fields with equivalent PLY spelling.
 normalized=[x.replace('float32','float').replace('uint8','uchar') for x in props]
 fields={};offsets={};size=0
 for prop in normalized:
  _,kind,name=prop.split();fields[name]=kind;offsets[name]=size;size+=dict(float=4,uchar=1)[kind]
 expected={**{k:'float' for k in ['x','y','z','nx','ny','nz']},**{k:'uchar' for k in ['red','green','blue','views']}}
 if lines[1]!='format binary_little_endian 1.0' or fields!=expected or size!=28:raise ValueError('Unsupported cloud layout')
 if offsets['y']!=offsets['x']+4 or offsets['z']!=offsets['x']+8 or offsets['ny']!=offsets['nx']+4 or offsets['nz']!=offsets['nx']+8:raise ValueError('Noncontiguous vector fields')
 n=int(next(x.split()[-1] for x in lines if x.startswith('element vertex')))
 dtype=np.dtype(dict(names=['xyz','normal','red','green','blue','views'],formats=[('<f4',3),('<f4',3),'u1','u1','u1','u1'],
  offsets=[offsets['x'],offsets['nx'],offsets['red'],offsets['green'],offsets['blue'],offsets['views']],itemsize=size))
 if Path(path).stat().st_size!=offset+n*dtype.itemsize:raise ValueError('Cloud payload size mismatch')
 return np.memmap(path,mode='r',offset=offset,dtype=dtype,shape=(n,)),lines

def header(path):
 with Path(path).open('rb') as f:
  magic,flags,pad,iw,ih,w,h,near,far=struct.unpack('<2sBBIIIIff',f.read(28))
  if magic!=b'DR' or not flags&1:raise ValueError('Missing depth payload')
  length=struct.unpack('<H',f.read(2))[0];name=f.read(length).decode()
  n=struct.unpack('<I',f.read(4))[0];ids=np.frombuffer(f.read(4*n),dtype='<u4').copy()
  K=np.frombuffer(f.read(72),dtype='<f8').reshape(3,3).copy()
  rot=np.frombuffer(f.read(72),dtype='<f8').reshape(3,3).copy();center=np.frombuffer(f.read(24),dtype='<f8').copy()
  offset=f.tell()
 expected=offset+w*h*(4+(12 if flags&2 else 0)+(4 if flags&4 else 0)+(4 if flags&8 else 0))
 if Path(path).stat().st_size!=expected or not n:raise ValueError('Depth payload identity mismatch')
 return dict(path=Path(path),name=Path(name).name,w=w,h=h,K=K,R=rot,C=center,offset=offset,ids=ids)

def sample_depth(h,points):
 cam=(points-h['C'])@h['R'].T;z=cam[:,2]
 uv=np.divide(cam@h['K'].T,z[:,None],out=np.full_like(cam,np.nan),where=z[:,None]>0)[:,:2]
 ij=np.floor(np.nan_to_num(uv,nan=-999,posinf=-999,neginf=-999)).astype(np.int64)
 x,y=ij.T;inside=(z>0)&(x>=0)&(y>=0)&(x<h['w']-1)&(y<h['h']-1)
 residual=np.full(len(points),np.nan);valid=np.zeros(len(points),bool)
 ids=np.flatnonzero(inside)
 if len(ids):
  dep=np.memmap(h['path'],mode='r',dtype='<f4',offset=h['offset'],shape=(h['h'],h['w']))
  xx,yy=x[ids],y[ids];v=np.array([dep[yy,xx],dep[yy,xx+1],dep[yy+1,xx],dep[yy+1,xx+1]]).T
  dx,dy=(uv[ids]-ij[ids]).T;d=(v*np.stack([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy],1)).sum(1)
  ok=(v>0).all(1)&np.isfinite(v).all(1)&(np.ptp(v,axis=1)<=RULE['smooth_range_fraction']*d)
  valid[ids[ok]]=True;residual[ids[ok]]=(d[ok]-z[ids[ok]])/z[ids[ok]]
 return residual,valid

def decision(count,agree,base_agree,free,span,agree_span):
 eligible=(count>=RULE['minimum_maps_per_flight'])&(span>=RULE['minimum_direction_span_deg'])
 fraction=np.divide(agree,count,out=np.zeros_like(agree,dtype=float),where=count>0)
 base=np.divide(base_agree,count,out=np.zeros_like(agree,dtype=float),where=count>0)
 endorses=eligible&(fraction>.5)&(agree_span>=RULE['minimum_direction_span_deg'])
 nf=eligible.sum(1);margin=np.divide(((fraction-base)*eligible).sum(1),nf,out=np.zeros(len(nf)),where=nf>0)
 conflict=eligible&(np.divide(free,count,out=np.zeros_like(agree,dtype=float),where=count>0)>.5)
 accepted=(endorses.sum(1)>=RULE['minimum_agreeing_flights'])&(margin>=RULE['minimum_agreement_margin'])&~conflict.any(1)
 return accepted,margin,eligible.sum(1),endorses.sum(1),conflict.any(1)

def surface_heights(triangles,points):
 """Exact barycentric Z on located triangles; unresolved locations stay missing.

 Centroid lookup is conservative: long triangles can be missed. It never fills
 a hole or interpolates an unsupported triangulation across missing geometry.
 """
 tree=cKDTree(triangles[:,:,:2].mean(1));out=np.full(len(points),np.nan)
 for start in range(0,len(points),20000):
  p=points[start:start+20000,:2];_,ids=tree.query(p,k=min(16,len(triangles)),workers=4)
  if ids.ndim==1:ids=ids[:,None]
  t=triangles[ids];a=t[:,:,0,:2];b=t[:,:,1,:2];c=t[:,:,2,:2]
  u=b-a;v=c-a;q=p[:,None]-a;den=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
  x=np.divide(q[:,:,0]*v[:,:,1]-q[:,:,1]*v[:,:,0],den,out=np.full_like(den,np.nan),where=abs(den)>1e-12)
  y=np.divide(u[:,:,0]*q[:,:,1]-u[:,:,1]*q[:,:,0],den,out=np.full_like(den,np.nan),where=abs(den)>1e-12)
  valid=(x>=-1e-8)&(y>=-1e-8)&(x+y<=1+1e-8)
  z=t[:,:,0,2]+x*(t[:,:,1,2]-t[:,:,0,2])+y*(t[:,:,2,2]-t[:,:,0,2]);z[~valid]=-np.inf
  best=z.max(1);best[~np.isfinite(best)]=np.nan;out[start:start+len(p)]=best
 return out

def prepare(args):
 from .surface_check import load_triangles
 raw,_=cloud(args.raw);native,_=cloud(args.native)
 xyz=raw['xyz'];bins=np.floor(xyz/np.array([2.,2.,.5])).astype(np.int32)
 lo=bins.min(0).astype(np.int64);shape=(bins.max(0)-lo+1).astype(np.int64)
 shifted=bins-lo;keys=(shifted[:,0]*shape[1]+shifted[:,1])*shape[2]+shifted[:,2];del shifted,bins
 unique,first,inverse,count=np.unique(keys,return_index=True,return_inverse=True,return_counts=True)
 selected=count>=RULE['minimum_raw_points'];group=np.flatnonzero(selected)
 means=np.stack([np.bincount(inverse,weights=xyz[:,j],minlength=len(unique))/count for j in range(3)],1)[selected]
 del inverse,unique
 tree=cKDTree(np.array(native['xyz'],dtype=np.float64));distance,_=tree.query(means,k=1,workers=4,distance_upper_bound=RULE['missing_support_m']);missing=~np.isfinite(distance)
 del tree
 zz=np.full(len(means),np.nan);zz[missing]=surface_heights(load_triangles(args.mesh),means[missing])
 valid=np.isfinite(zz)&(abs(zz-means[:,2])>=1.)&missing
 group=group[valid];points=means[valid];baseline=points.copy();baseline[:,2]=zz[valid]
 np.savez(args.output/'prepared.npz',points=points,baseline=baseline,groups=group,keys=keys,lo=lo,shape=shape,first=first,count=count)
 atomic_json(args.output/'prepare.json',dict(raw_points=len(raw),native_points=len(native),voxel_groups=len(count),supported_groups=int(selected.sum()),candidates=len(points),rule=RULE))

def consensus(args):
 data=np.load(args.output/'prepared.npz');points=data['points'];baseline=data['baseline']
 headers=list(map(header,sorted(args.depths.glob('depth*.dmap'))));flights=sorted({h['name'].split('__')[0] for h in headers});n=len(points);f=len(flights)
 count=np.zeros((n,f),np.uint16);agree=count.copy();base_agree=count.copy();free=count.copy();span=np.zeros((n,f),np.float32);aspan=span.copy()
 first=np.zeros((n,f,3),np.float32);afirst=first.copy()
 started=time.time()
 for mi,h in enumerate(headers):
  fi=flights.index(h['name'].split('__')[0])
  for start in range(0,n,50000):
   end=min(n,start+50000);p=points[start:end];b=baseline[start:end]
   r,v=sample_depth(h,p);br,bv=sample_depth(h,b);ids=np.flatnonzero(v&bv)+start
   if not len(ids):continue
   rr=r[ids-start];bb=br[ids-start];dirs=points[ids]-h['C'];dirs/=np.linalg.norm(dirs,axis=1)[:,None]
   empty=count[ids,fi]==0;first[ids[empty],fi]=dirs[empty]
   ang=np.degrees(np.arccos(np.clip((first[ids,fi]*dirs).sum(1),-1,1)));span[ids,fi]=np.maximum(span[ids,fi],ang)
   good=abs(rr)<=.02;gi=ids[good];gd=dirs[good];empty=agree[gi,fi]==0;afirst[gi[empty],fi]=gd[empty]
   aa=np.degrees(np.arccos(np.clip((afirst[gi,fi]*gd).sum(1),-1,1)));aspan[gi,fi]=np.maximum(aspan[gi,fi],aa)
   count[ids,fi]+=1;agree[gi,fi]+=1;base_agree[ids[abs(bb)<=.02],fi]+=1;free[ids[rr>.02],fi]+=1
  if mi%50==0:atomic_json(args.output/'progress.json',dict(stage='flight depth consensus',maps_done=mi+1,maps=len(headers),candidates=n,elapsed_seconds=time.time()-started))
 accepted,margin,eligible,endorsing,conflict=decision(count,agree,base_agree,free,span,aspan)
 np.savez(args.output/'votes.npz',accepted=accepted,margin=margin,eligible=eligible,endorsing=endorsing,conflict=conflict,count=count,agree=agree,base_agree=base_agree,free=free,span=span,agree_span=aspan)
 atomic_json(args.output/'consensus.json',dict(candidates=n,accepted=int(accepted.sum()),flights=flights,maps=len(headers),elapsed_seconds=time.time()-started,rule=RULE,
  limitations='Three acquisition flights required because raw PLY lacks source camera IDs. Shared calibration and depth neighbors may correlate errors. Direction span is a conservative first-direction witness, not exact maximum pairwise span.'))

def export(args):
 data=np.load(args.output/'prepared.npz');v=np.load(args.output/'votes.npz');points=data['points'];accepted=v['accepted'];margin=v['margin']
 # Resolve multiple layers by score; ambiguous margins remain unchanged.
 cells=np.floor(points[:,:2]/2).astype(int);choices={}
 for i in np.flatnonzero(accepted):choices.setdefault(tuple(cells[i]),[]).append(i)
 winners={}
 for key,ids in choices.items():
  ids=sorted(ids,key=lambda i:(-margin[i],points[i,2]))
  if len(ids)>1 and margin[ids[0]]-margin[ids[1]]<.05:continue
  winners[key]=ids[0]
 coherent={key:i for key,i in winners.items() if sum((key[0]+dx,key[1]+dy) in winners and abs(points[winners[(key[0]+dx,key[1]+dy)],2]-points[i,2])<=2 for dx in [-1,0,1] for dy in [-1,0,1] if dx or dy)>=3}
 groups=data['groups'][list(coherent.values())] if coherent else np.array([],int)
 # Map compact group IDs to exact packed voxel keys without a large object map.
 raw,_=cloud(args.raw);native,lines=cloud(args.native);selected_keys=data['keys'][data['first'][groups]]
 keepraw=np.isin(data['keys'],selected_keys);rescued=int(keepraw.sum())
 if rescued>10000000:raise ValueError('Rescue output exceeds predeclared ten-million-point cap')
 xyshape=data['shape'][:2];lo=data['lo'][:2]
 cells_native=np.floor(native['xyz'][:,:2]/2).astype(np.int64)
 code=(cells_native[:,0]-lo[0])*xyshape[1]+cells_native[:,1]-lo[1]
 selected_cell=np.array([(k[0]-lo[0])*xyshape[1]+k[1]-lo[1] for k in coherent],dtype=np.int64)
 heights=np.array([points[i,2] for i in coherent.values()]);order=np.argsort(selected_cell);selected_cell=selected_cell[order];heights=heights[order]
 remove=np.zeros(len(native),bool)
 if len(selected_cell):
  ix=np.searchsorted(selected_cell,code);valid=ix<len(selected_cell);ids=np.flatnonzero(valid);ids=ids[selected_cell[ix[ids]]==code[ids]]
  remove[ids]=abs(native['xyz'][ids,2]-heights[ix[ids]])>1.
 def write(name,mask):
  n=int(mask.sum())+rescued;head='\n'.join('element vertex '+str(n) if x.startswith('element vertex ') else x for x in lines)+'\n'
  with (args.output/name).open('wb') as f:
   f.write(head.encode())
   for start in range(0,len(native),1000000):f.write(native[start:start+1000000][mask[start:start+1000000]].tobytes())
   for start in range(0,len(raw),1000000):f.write(raw[start:start+1000000][keepraw[start:start+1000000]].astype(native.dtype).tobytes())
 write('rescue.ply',np.ones(len(native),bool));write('layer-selection.ply',~remove)
 atomic_json(args.output/'export.json',dict(endorsed_hypotheses=int(accepted.sum()),unambiguous_cells=len(winners),spatially_coherent_cells=len(coherent),rescued_points=rescued,
  replaced_native_points=int(remove.sum()),policy='Whole-site 2m XY / 0.5m Z support voxels; >=3 coherent adjacent cells; no review-window or holdout inputs. Native survivors retained in rescue arm; competing native layers removed only in independently endorsed cells in layer-selection arm.',
  outputs={name:sha(args.output/name) for name in ['rescue.ply','layer-selection.ply']}))

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['raw','native','mesh','depths','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--stage',choices=['prepare','consensus','export','all'],default='all');args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 identity=dict(rule=RULE,source_sha256=sha(Path(__file__)),native_image=os.environ.get('SCAN_NATIVE_IMAGE'),
  inputs={str(p.resolve()):sha(p) for p in [args.raw,args.native,args.mesh]},
  depth_payloads={str(p.resolve()):sha(p) for p in sorted(args.depths.glob('depth*.dmap'))})
 if not identity['depth_payloads']:raise ValueError('No depth maps')
 marker=args.output/'identity.json'
 if marker.exists():
  if json.load(open(marker))!=identity:raise ValueError('Consensus inputs, rules or source changed; use a new output')
 elif any((args.output/n).exists() for n in ['prepared.npz','votes.npz','export.json']):raise ValueError('Unidentified previous computation; use a new output')
 else:atomic_json(marker,identity)
 stages=[('prepare',prepare,['prepared.npz','prepare.json']),('consensus',consensus,['votes.npz','consensus.json']),('export',export,['rescue.ply','layer-selection.ply','export.json'])]
 for i,(name,fn,outputs) in enumerate(stages):
  if args.stage not in (name,'all'):continue
  for previous,_,files in stages[:i]:
   receipt=args.output/(previous+'-stage.json')
   if not receipt.exists() or any(sha(args.output/n)!=v for n,v in json.load(open(receipt)).items()):raise ValueError('Unverified prerequisite '+previous)
  receipt=args.output/(name+'-stage.json')
  if receipt.exists():
   if any(sha(args.output/n)!=v for n,v in json.load(open(receipt)).items()):raise ValueError('Completed consensus outputs changed')
  else:
   fn(args);atomic_json(receipt,{n:sha(args.output/n) for n in outputs})
if __name__=='__main__':main()

"""Lossless cold storage for completed matched-run depth caches on EBS.

Portable products, geometry, clouds and MVS archives are never removed. Each
depth file is independently compressed, reread and SHA256-verified before its
working copy is removed. Restore reproduces the exact original bytes.
"""
import argparse,gzip,hashlib,json,os,shutil,struct,time
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def atomic(path,data):
 tmp=path.with_suffix('.tmp')
 with tmp.open('w') as f:f.write(json.dumps(data,indent=2)+'\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path);sync_directory(path.parent)

def sync_directory(path):
 fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)

def pack(run):
 run=Path(run);result=run/'result.json';r=json.load(open(result))
 if not r.get('geometry_unchanged') or not r.get('identity',{}).get('arm_sha256'):raise ValueError('Require a completed matched dense derivative')
 directory=run/'dense/odm_input/opensfm/undistorted/openmvs/depthmaps';cache=run/'cache/depthmaps';cache.mkdir(parents=True,exist_ok=True)
 receipt=run/'cache/depth-cache.json';identity=sha(result)
 state=json.load(open(receipt)) if receipt.exists() else dict(schema='native-depth-cache-gzip-v1',run_result_sha256=identity,cache_adapter_sha256=sha(Path(__file__)),files={})
 if state['run_result_sha256']!=identity:raise ValueError('Completed run identity changed')
 for p in sorted(directory.glob('depth*.dmap')):
  if p.is_symlink():raise ValueError('Refuse to remove a linked source depth map')
  if shutil.disk_usage(run).free<max(2*p.stat().st_size,1024**3):raise RuntimeError('Need one GiB scratch reserve for safe compression')
  target=cache/(p.name+'.gz');original_sha=sha(p);entry=state['files'].get(p.name)
  if entry:
   if entry['source_sha256']!=original_sha or not target.exists() or sha(target)!=entry['gzip_sha256']:raise ValueError('Cache or source changed')
  else:
   with p.open('rb') as f:header=f.read(28)
   magic,flags,pad,iw,ih,w,h,near,far=struct.unpack('<2sBBIIIIff',header)
   if magic!=b'DR':raise ValueError('Invalid depth cache header')
   tmp=target.with_suffix('.partial')
   with p.open('rb') as source,tmp.open('wb') as raw:
    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=1,mtime=0) as out:shutil.copyfileobj(source,out,1024*1024)
    raw.flush();os.fsync(raw.fileno())
   digest=hashlib.sha256()
   with gzip.open(tmp,'rb') as f:
    for b in iter(lambda:f.read(1024*1024),b''):digest.update(b)
   if digest.hexdigest()!=original_sha:raise ValueError('Lossless cache verification failed; original retained')
   os.replace(tmp,target);sync_directory(cache)
   entry=dict(source_sha256=original_sha,gzip_sha256=sha(target),original_bytes=p.stat().st_size,compressed_bytes=target.stat().st_size,mtime_ns=p.stat().st_mtime_ns,near_m=near,far_m=far)
   state['files'][p.name]=entry;state['updated_unix']=time.time();atomic(receipt,state)
  # Receipt and verified compressed bytes exist before the only removal.
  p.unlink();sync_directory(directory)
 if not state['files']:raise ValueError('No depth files archived')
 for name,entry in state['files'].items():
  p=cache/(name+'.gz')
  if not p.exists() or sha(p)!=entry['gzip_sha256']:raise ValueError('Incomplete compressed cache')
 state['complete']=True;state['original_bytes']=sum(x['original_bytes'] for x in state['files'].values());state['compressed_bytes']=sum(x['compressed_bytes'] for x in state['files'].values())
 state['depth_bounds']=dict(maps=len(state['files']),maximum_far_m=max(x['far_m'] for x in state['files'].values()),far_over_10km=sum(x['far_m']>10000 for x in state['files'].values()),far_over_one_million_m=sum(x['far_m']>1e6 for x in state['files'].values()))
 atomic(receipt,state)
 return state

def restore(run):
 run=Path(run);receipt=run/'cache/depth-cache.json';state=json.load(open(receipt))
 if sha(run/'result.json')!=state['run_result_sha256']:raise ValueError('Completed run identity changed')
 directory=run/'dense/odm_input/opensfm/undistorted/openmvs/depthmaps';directory.mkdir(parents=True,exist_ok=True)
 for name,entry in state['files'].items():
  if Path(name).name!=name or not name.endswith('.dmap'):raise ValueError('Unsafe archive member name')
  p=directory/name;source=run/'cache/depthmaps'/(name+'.gz')
  if sha(source)!=entry['gzip_sha256']:raise ValueError('Compressed cache changed; working data not overwritten')
  if p.exists():
   if sha(p)!=entry['source_sha256']:raise ValueError('Existing working depth changed')
   continue
  if shutil.disk_usage(run).free<entry['original_bytes']+1024**3:raise RuntimeError('Insufficient restore scratch space')
  tmp=p.with_suffix('.partial')
  with gzip.open(source,'rb') as f,tmp.open('wb') as out:shutil.copyfileobj(f,out,1024*1024);out.flush();os.fsync(out.fileno())
  if sha(tmp)!=entry['source_sha256']:raise ValueError('Restored depth verification failed')
  os.replace(tmp,p);os.utime(p,ns=(entry['mtime_ns'],entry['mtime_ns']));sync_directory(directory)
 return len(state['files'])

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['pack','restore']);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
 result=pack(a.run) if a.mode=='pack' else restore(a.run)
 print(json.dumps(dict(mode=a.mode,run=str(a.run),result=result if isinstance(result,int) else {k:result[k] for k in ['original_bytes','compressed_bytes','depth_bounds']})),flush=True)
if __name__=='__main__':main()

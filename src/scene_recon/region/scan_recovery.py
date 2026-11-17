"""Recover unresolved registered frames using solved rectified camera seeds.

Offline reference provider only. VizNav owns original CSV height conversion;
reconstruction supplies same-UTM rotation and XY. Existing spatial holdout and
fresh-rematch verification is reused unchanged. Completed batches are immutable.
Run with the pinned offline runtime's Python (cv2/numpy/pandas/yaml), not ODM's.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import cv2
import numpy as np
import yaml


def identity(path):
    path=Path(path);h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return dict(bytes=path.stat().st_size,sha256=h.hexdigest())


def atomic(path,data):
    path=Path(path);temp=path.with_suffix('.partial');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def pending_frames(shots,corpus):
    results={};selected=[]
    for name in sorted(shots):
        flight,stream,number=name.split('__');frame=int(number.split('.')[0])
        if flight not in results:
            path=Path(corpus)/'flights'/flight/'results.json'
            results[flight]=json.loads(path.read_text()) if path.exists() else {}
        previous=results[flight].get(str(frame))
        if previous is None or previous['status']!='verified_candidate':
            selected.append(dict(shot=name,flight=flight,stream=stream,frame=frame,previous_status=previous['status'] if previous else 'absent'))
    return selected


def run(cfg,output):
    start=time.time();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    container=json.loads(subprocess.check_output(['docker','inspect',cfg['container']],text=True))[0]
    if container['Image']!=cfg['image']:raise ValueError('Recovery runtime image mismatch')
    sfm=Path(cfg['opensfm']);runtime=Path(cfg['runtime']);scratch=Path(cfg['scratch']);scratch.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(runtime/'scripts/scan_refine'))
    from run_corpus import verification
    verify_policy=runtime/'configs/v7_recovery.yaml';policy=yaml.safe_load(verify_policy.read_text())
    rectfile=sfm/'undistorted/reconstruction.json';rawfile=sfm/'reconstruction.json';rect=json.loads(rectfile.read_text())[0]
    transform=json.loads(Path(cfg['transform']).read_text());origin=np.array(transform['mesh_to_global_utm_translation']);crs=transform['crs']
    # Parse the explicit exported UTM CRS; no geodetic conversion happens here.
    epsg=int(crs.removeprefix('EPSG:'));north=32601<=epsg<=32660;south=32701<=epsg<=32760
    if not(north or south):raise ValueError('Require explicit WGS84 UTM grid CRS')
    zone=epsg-(32600 if north else 32700)
    flights={r['flight_id']:r for r in json.loads(Path(cfg['inventory']).read_text())['flights']}
    selected=pending_frames(rect['shots'],cfg['corpus']);geometry_inputs={str(p):identity(p) for p in [rawfile,rectfile,Path(cfg['transform']),Path(cfg['inventory']),verify_policy,runtime/'scripts/scan_refine/run_corpus.py',runtime/'scripts/scan_refine/audit_pilot.py',Path(__file__),Path(cfg['binary_host'])]}
    for r in selected:
        p=sfm/'undistorted/images'/r['shot'];geometry_inputs[str(p)]=identity(p)
    for p in sorted((runtime.parent/'weights').rglob('*.onnx')):geometry_inputs[str(p)]=identity(p)
    for flight in sorted({r['flight'] for r in selected}):
        for p in [Path(cfg['corpus'])/'flights'/flight/'results.json',Path(flights[flight]['video_gt_pairs'][0]['gt_csv'])]:geometry_inputs[str(p)]=identity(p)
    inputs=dict(config=cfg,files=geometry_inputs,frames=selected)
    marker=output/'inputs.json'
    if marker.exists() and json.loads(marker.read_text())!=inputs:raise ValueError('Recovery inputs changed; use a new output')
    atomic(marker,inputs);summary=[]
    for flight in sorted({r['flight'] for r in selected}):
        rows=[r for r in selected if r['flight']==flight];source=flights[flight]
        if len(source['video_gt_pairs'])!=1 or {r['stream'] for r in rows}!={Path(source['video_gt_pairs'][0]['video']).stem}:raise ValueError('Ambiguous flight stream')
        with open(source['video_gt_pairs'][0]['gt_csv']) as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;gt={int(r['FrameNumber']):r for r in reader}
        for offset in range(0,len(rows),cfg.get('batch_size',24)):
            batch=rows[offset:offset+cfg.get('batch_size',24)];key=flight+'_'+str(offset).zfill(4);receipt=output/(key+'.json');folder=scratch/key;folder.mkdir(exist_ok=True);inp=folder/'input';inp.mkdir(exist_ok=True);job=folder/'output'
            if receipt.exists():
                saved=json.loads(receipt.read_text())
                for file,value in saved['files'].items():
                    if identity(file)!=value:raise ValueError('Completed recovery evidence changed')
                summary.extend(saved['results']);continue
            if job.exists():raise ValueError('Partial native batch requires inspection: '+str(job))
            seeds=cv2.FileStorage(str(inp/'reconstruction-seeds.yml'),cv2.FILE_STORAGE_WRITE);seeds.write('convention','camera_to_utm_grid_metres');seeds.write('height_policy','retain_native_csv_ellipsoidal_z');seeds.write('utm_zone',zone);seeds.write('utm_north',int(north));K=None
            for r in batch:
                name=r['shot'];s=rect['shots'][name];cam=rect['cameras'][s['camera']]
                if cam['projection_type']!='perspective' or (cam['width'],cam['height'])!=(1920,1080) or cam.get('k1',0)!=0 or cam.get('k2',0)!=0:raise ValueError('Require verified rectified1920x1080 pinhole input')
                k=np.array([[cam['focal']*960,0,479.5],[0,cam['focal']*960,269.5],[0,0,1.]])
                if K is not None and not np.array_equal(K,k):raise ValueError('Multiple rectified calibrations in one batch')
                K=k;image=sfm/'undistorted/images'/name;im=cv2.imread(str(image))
                if im is None or im.shape[:2]!=(1080,1920):raise ValueError('Invalid rectified source image')
                if not cv2.imwrite(str(inp/f"{r['frame']:06d}.png"),cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)):raise ValueError('Image write failed')
                R=cv2.Rodrigues(np.array(s['rotation']))[0];C=-R.T@np.array(s['translation']);pose=np.eye(4);pose[:3,:3]=R.T;pose[:2,3]=(C+origin)[:2];pose[2,3]=0 # ignored by native adapter, never interpreted as a height
                seeds.write('frame_'+str(r['frame']),pose)
            seeds.release();np.savetxt(inp/'intrinsicK.csv',K,delimiter=',')
            with (inp/'gt.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=[*fields,'image_path'],lineterminator='\n');writer.writeheader()
                for r in batch:writer.writerow(dict(gt[r['frame']],image_path=f"{r['frame']:06d}.png"))
            def mapped(p):return '/scratch/'+str(Path(p).relative_to(scratch))
            cmd=['docker','exec','-e','BASH_ENV=/dev/null','-e','ENV=/dev/null','-e','OMP_NUM_THREADS=4','-w','/line5/services/landlock/viznav/code',cfg['container'],'timeout','--signal=TERM','--kill-after=10','1200',cfg['binary_container'],mapped(inp),source['terrain']['gpkg'],source['terrain']['dsm'],cfg['native_config_container'],mapped(job)]
            with (folder/'process.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            poses=[json.loads(s) for s in (job/'poses.jsonl').read_text().splitlines()];matches={}
            matchfile=job/'by_cfg/CSV_SEED/scan_debug/scan_matches.csv'
            with matchfile.open() as f:
                for m in csv.DictReader(f):matches.setdefault(int(m['sourceFrameIndex']),[]).append(m)
            if len(poses)!=len(batch):raise ValueError('Missing native pose rows')
            result=[]
            # Keep complete native match/pose evidence on EBS; images are regenerable scratch.
            import gzip
            evidence=output/'evidence'/key;evidence.mkdir(parents=True,exist_ok=True)
            for src in [job/'poses.jsonl',matchfile,folder/'process.log',inp/'reconstruction-seeds.yml',inp/'intrinsicK.csv']:
                dst=evidence/(src.name+'.gz')
                with src.open('rb') as f,gzip.open(dst,'wb') as g:shutil.copyfileobj(f,g)
            for i,(r,p) in enumerate(zip(batch,poses)):
                if p['frame_number']!=r['frame']:raise ValueError('Native frame identity changed')
                v=verification(p,matches.get(i,[]),K,policy)
                result.append(dict(**r,verification=v,pose=p,evidence=str(evidence),source_frame_index=i))
            atomic(receipt,dict(results=result,files={str(p):identity(p) for p in evidence.iterdir()},command=cmd));summary.extend(result)
            atomic(output/'progress.json',dict(stage='reference SCAN recovery',selected=len(selected),completed=len(summary),verified=sum(r['verification']['passed'] for r in summary),elapsed_seconds=time.time()-start));print(key,len(summary),sum(r['verification']['passed'] for r in summary),flush=True)
    atomic(output/'complete.json',dict(inputs=inputs,results=summary,selected=len(selected),verified=sum(r['verification']['passed'] for r in summary),elapsed_seconds=time.time()-start,limits='Reconstruction-guided reference matches are not independent survey truth. Original holdouts must remain excluded from BA. Original native CSV ellipsoidal Z retained; shared refined camera rectification used.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

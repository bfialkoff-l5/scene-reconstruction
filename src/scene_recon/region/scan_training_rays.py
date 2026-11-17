"""Expand verified SCAN matches for geometry checks, without pose-budget thinning.

Retains the existing capture/geographic holdouts and boundary guard. All native
verified, lifted final inliers are treated equally. Raw-pixel conversion is the
same nominal-undistortion -> raw -> refined-camera contract as scan_controls.
"""
import argparse,csv,gzip,json,math,time
from pathlib import Path
from collections import defaultdict,Counter
import cv2
import numpy as np
from opensfm import features
from .scan_controls import partition,sha
from .surface_reconstruction import identity
from .schema import atomic_json

def run(cfg,output):
    root=Path(output);root.mkdir(parents=True,exist_ok=True);dest=root/'training-rays.json.gz';audit=json.loads(Path(cfg['scan_audit']).read_text());policy=audit['policy'];corpus=Path(cfg['corpus']);old=json.load(gzip.open(cfg['controls'],'rt'));rows=json.loads(Path(cfg['rows']).read_text());rec=json.loads(Path(cfg['geometry']).read_text())[0]
    inputs=dict(config=cfg,controls=identity(cfg['controls']),audit=identity(cfg['scan_audit']),rows=identity(cfg['rows']),geometry=identity(cfg['geometry']),algorithm=identity(__file__))
    marker=root/'training-rays-complete.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['inputs']!=inputs or identity(dest)!=saved['output']:raise ValueError('Completed SCAN ray inputs/output changed')
        for key,value in saved['verified_assets'].items():
            if sha(corpus/key)!=value:raise ValueError('Cached SCAN evidence asset changed: '+key)
        return saved
    keyed={(r['flight'],r['frame']):r for r in rows}
    if len(keyed)!=len(rows):raise ValueError('Ambiguous flight/frame mapping')
    expected=audit['used_corpus_assets'];assets={}
    def verify(path):
        key=str(path.relative_to(corpus));value=sha(path)
        if expected.get(key)!=value:raise ValueError('Unverified or changed corpus asset: '+str(path))
        assets[key]=value
    sources=sorted({Path(r['source']) for r in old});oldtrain={(r['source'],r['source_frame_index'],r['match_id']):r for r in old if r['split']=='train' and r['shot'] in rec['shots']};checked=set();maximum_error=0.;counts=Counter();start=time.time();first=True
    with gzip.open(dest.with_suffix('.partial'),'wt') as out:
        out.write('[')
        for source in sources:
            verify(source);poses_path=source.parents[3]/'poses.jsonl.gz';results_path=source.parents[6]/'results.json';verify(poses_path);verify(results_path)
            poses=[json.loads(line) for line in gzip.open(poses_path,'rt') if line.strip()];results=json.loads(results_path.read_text());flight=source.parents[6].name;groups=defaultdict(list)
            with gzip.open(source,'rt') as stream:
                for match in csv.DictReader(stream):
                    counts['source_rows']+=1;si=int(match['sourceFrameIndex']);pose=poses[si];frame=pose['frame_number'];row=keyed.get((flight,frame));result=results[str(frame)]
                    if row is None or row['name'] not in rec['shots'] or result['status']!='verified_candidate' or result['selected_provider']!=policy['provider']:continue
                    if match['lifted_ok']!='true' or match['final_inlier']!='true':continue
                    u,v,x,y,z=[float(match[k]) for k in ['actual_u','actual_v','world_x','world_y','world_z']]
                    if not np.isfinite([u,v,x,y,z]).all() or not (0<=u<960 and 0<=v<540):continue
                    size=policy['geographic_holdout_cell_m'];edge=min(x%size,size-x%size,y%size,size-y%size)
                    if edge<policy['geographic_boundary_guard_m']:continue
                    split,_=partition(policy,audit['site'],flight,row['stream'],frame,[x,y])
                    if split!='train':counts['heldout_rows_excluded']+=1;continue
                    groups[si].append((match,u,v,x,y,z,row))
            for si,items in groups.items():
                row=items[0][-1];cam=rec['cameras'][rec['shots'][row['name']]['camera']]
                if (cam['width'],cam['height'])!=(1920,1080):raise ValueError('Unsupported SCAN960 -> raw1920 camera contract')
                K=np.array(row['camera']['K']);D=np.array(row['camera']['D']);actual=np.array([[i[1],i[2]] for i in items]);nominal=np.c_[(2*actual[:,0]-K[0,2])/K[0,0],(2*actual[:,1]-K[1,2])/K[1,1],np.ones(len(actual))]
                raw,_=cv2.projectPoints(nominal,np.zeros(3),np.zeros(3),K,D);raw=raw.reshape(-1,2);normalized=features.normalized_image_coordinates(raw,cam['width'],cam['height'])
                for item,pixel,norm in zip(items,raw,normalized):
                    match,u,v,x,y,z,row=item;key=(str(source),si,match['match_id'])
                    if key in oldtrain:
                        error=float(np.max(abs(norm-np.array(oldtrain[key]['refined_normalized_uv']))));maximum_error=max(maximum_error,error);checked.add(key)
                        if error>1e-8:raise ValueError('SCAN raw/refined pixel conversion differs from established controls')
                    record=dict(shot=row['name'],flight=flight,frame=row['frame'],stream=row['stream'],match_id=match['match_id'],refined_normalized_uv=norm.tolist(),raw_uv=pixel.tolist(),world_xyz=[x,y,z],split='train',sigma_xy_m=policy['sigma_xy_m'],sigma_z_m=policy['sigma_z_m'],source=str(source),source_frame_index=si,base_weight=1.)
                    if not first:out.write(',')
                    out.write(json.dumps(record,separators=(',',':')));first=False;counts['training_rays']+=1
            print(source.parent.parent.parent.parent.parent.name,dict(counts),flush=True)
        out.write(']')
    if set(oldtrain)-checked:raise ValueError('Missing established training-control coordinate checks')
    dest.with_suffix('.partial').replace(dest)
    receipt=dict(inputs=inputs,output=identity(dest),counts=dict(counts),established_training_controls_checked=len(checked),maximum_normalized_pixel_difference=maximum_error,verified_assets=assets,elapsed_seconds=time.time()-start,method='All verified lifted native final inliers in original training partitions, with original geographic boundary guard. No image-bin/map-density/pose-budget thinning. Same nominal->raw->refined normalized image mapping; no semantic or matcher-score weighting. Geometry consumers must ignore SCAN Z.')
    atomic_json(marker,receipt);return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()),a.output)
if __name__=='__main__':main()

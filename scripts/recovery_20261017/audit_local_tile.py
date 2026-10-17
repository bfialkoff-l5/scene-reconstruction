from pathlib import Path
import json
import numpy as np
from opensfm import dataset, io
from scene_recon.region.native_ba import observation_partition, summary
B=Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v2-20261016')
R=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017/calibrated-run')
cp=json.loads((B/'sparse/growth-1/checkpoint.json').read_text())
d=dataset.DataSet(cp['dataset_path']);base=d.load_reconstruction()[0]
cand=io.reconstruction_from_json(json.loads((R/'shared_full_brown-native.json').read_text())[0])
tm=d.load_tracks_manager('tracks-all.csv');extractor=cp['observation_graph']['extractor_hash']
T=cp['world_frame']['native_to_export'];A=np.array(T['rotation'])*T['scale'];t=np.array(T['translation'])+cp['world_frame']['origin_utm']
bounds=json.loads((B/'aoi.json').read_text())['bounds_utm']
ids=[tid for tid,p in base.points.items() if tid in cand.points and tuple(np.floor(np.asarray(p.coordinates)[:2]/20).astype(int))==(-32,-8)]
old,new=[],[];points=[]
for tid in ids:
    a=np.array(base.points[tid].coordinates);b=np.array(cand.points[tid].coordinates)
    ao=A@a+t;bo=A@b+t;count=0
    for name,obs in tm.get_track_observations(tid).items():
        if name not in base.shots or observation_partition(name,obs.id,extractor)!='screen':continue
        s=base.shots[name];q=cand.shots[name]
        ea=np.linalg.norm(s.project(a)-obs.point)*max(s.camera.width,s.camera.height)
        if s.pose.transform(a)[2]>0 and np.isfinite(ea) and ea<=5:
            eb=np.linalg.norm(q.project(b)-obs.point)*max(q.camera.width,q.camera.height)
            old.append(float(ea));new.append(float(eb));count+=1
    if count:points.append({'track':tid,'screen_count':count,'baseline_utm':ao.tolist(),'candidate_utm':bo.tolist(),
        'baseline_in_aoi':bool(bounds[0]<=ao[0]<=bounds[2] and bounds[1]<=ao[1]<=bounds[3]),
        'candidate_in_aoi':bool(bounds[0]<=bo[0]<=bounds[2] and bounds[1]<=bo[1]<=bounds[3])})
result={'native_tile':[-32,-8],'aoi_bounds':bounds,'screen_before':summary(old),'screen_after':summary(new),'points':points}
(R/'local-tile-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

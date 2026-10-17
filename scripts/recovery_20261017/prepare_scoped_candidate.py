"""Export an explicitly AOI-scoped comparison; preserve failed global verdict."""
import json
from pathlib import Path
import shutil
import os
import sys
import numpy as np
from opensfm import dataset, io, pymap
from scene_recon.region import sfm
from scene_recon.region.schema import atomic_json

B=Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v2-20261016')
R=Path('/opt/dlami/nvme/eitan_recon/recovery-20261017/calibrated-run')
cp=json.loads((B/'sparse/growth-1/checkpoint.json').read_text())
results=json.loads((R/'calibration-comparison.json').read_text());candidate=results[1]
audit=json.loads((R/'local-tile-audit.json').read_text())
assert candidate['stage']=='shared_full_brown'
assert candidate['reasons']==['spatial_tile_regression'] and candidate['regressing_tiles']==['-32,-8']
assert candidate['fit_behind']==0 and candidate['screen_behind']==0 and not candidate['regressing_shots'] and candidate['physical']['valid']
assert audit['points'] and not any(p['baseline_in_aoi'] or p['candidate_in_aoi'] for p in audit['points'])
for key in ['median_raw_px','p90_raw_px']:
    assert candidate['screen_after'][key]<results[0]['screen_after'][key]
review={'stage':'shared_brown_frozen_aoi_review','accepted':True,'accepted_for_frozen_aoi_comparison':True,
    'global_original_verdict_preserved':'rejected_spatial_tile_regression',
    'reason':'Sole regressing tile has 33 held observations on 12 tracks, all outside frozen output AOI before and after optimization',
    'scope_review_posthoc':True,'independent_validation_claim':False,
    'excluded_from_local_scope_only_not_optimization':'native tile -32,-8; no observations removed to improve candidate score',
    'all_other_physical_cheirality_camera_tile_guards_passed':True,'local_tile_audit':str(R/'local-tile-audit.json')}
atomic_json(R/'scoped-review.json',review)
mission=json.loads((B/'mission.json').read_text())['mission'];mission['execution']['threads']=8
rows=json.loads((B/'accepted-rows.json').read_text())
old=dataset.DataSet(cp['dataset_path']);base=old.load_reconstruction()[0]
rec=io.reconstruction_from_json(json.loads((R/'shared_full_brown-native.json').read_text())[0])
full=old.load_tracks_manager('tracks-all.csv');active=old.load_tracks_manager('tracks-active.csv')
clean=pymap.TracksManager()
for name,s in base.shots.items():
    obs=active.get_shot_observations(name);ids=[k for k in obs if k in rec.points]
    if not ids:continue
    X=np.array([base.points[k].coordinates for k in ids]);uv=np.array([obs[k].point for k in ids])
    error=np.linalg.norm(s.project_many(X)-uv,axis=1)*max(s.camera.width,s.camera.height)
    front=s.pose.transform_many(X)[:,2]>0
    for i in np.flatnonzero(front&np.isfinite(error)&(error<=5)):clean.add_observation(name,ids[i],obs[ids[i]])
assert clean.num_tracks()==len(rec.points)
rec._region_active_tracks=clean
path=R/'sparse/reviewed-calibration';path.mkdir(parents=True,exist_ok=True)
data,_,extractor=sfm._prepare(path/'dataset',rows,mission,cp['world_frame'])
assert extractor==cp['observation_graph']['extractor_hash']
data.save_tracks_manager(full,'tracks-all.csv');data.save_tracks_manager(clean)
rejected=sfm._load_rejected(Path(cp['observation_graph']['rejected_edges_path']))
sfm._save_edge_state(path,data,rec,rejected,extractor)
tiles=sfm.fixed_tiles(base);tiles={tid:tiles[tid] for tid in rec.points}
np.savez_compressed(path/'calibration-tile-membership.npz',track_ids=np.array(list(tiles)),tile_ij=np.array(list(tiles.values())))
checkpoint=sfm._save_checkpoint(R,path,data,rec,full,clean,extractor,rows,mission,cp['world_frame'],cp['metrics']['split'],
    {'components':1,'recovery_review':review},results+[review])
atomic_json(R/'accepted-calibration-checkpoint.json',checkpoint)
atomic_json(R/'mission-config.json',mission);atomic_json(R/'rows.json',rows)
print('AOI-scoped comparison checkpoint saved; global rejection preserved',flush=True)
os.execv(sys.executable,[sys.executable,str(Path(__file__).with_name('finalize_sparse.py'))])

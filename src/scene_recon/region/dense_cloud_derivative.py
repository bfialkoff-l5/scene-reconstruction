"""Build isolated native surfaces from a verified depth-consensus cloud policy."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from .odm import assert_frozen,clone_dataset,command,frozen
from .scan_controls import sha
from .schema import atomic_json

def run(args):
 root=args.output;root.mkdir(parents=True,exist_ok=True)
 source=args.checkpoint;parent=args.parent_dense/'dense/odm_input';expected=frozen(source)
 assert_frozen(parent,expected)
 report=json.load(open(args.consensus/'export.json'));cloud=args.consensus/(args.policy+'.ply')
 if report['outputs'][cloud.name]!=sha(cloud):raise ValueError('Consensus output receipt mismatch')
 if not report['rescued_points']:raise ValueError('No geometry rescue supported')
 provenance=args.consensus/'identity.json'
 if not provenance.exists():provenance=args.consensus/'provenance.json'
 binding=json.load(open(provenance));input_hashes=set(binding['inputs'].values())
 for p in [parent/'opensfm/undistorted/openmvs/scene_dense.ply',parent/'opensfm/undistorted/openmvs/scene_dense_dense_filtered.ply',parent/'odm_meshing/odm_25dmesh.ply']:
  if sha(p) not in input_hashes:raise ValueError('Consensus does not belong to parent geometry/cloud')
 actual={p.name:sha(p) for p in (parent/'opensfm/undistorted/openmvs/depthmaps').glob('depth*.dmap')}
 expected_depths={Path(p).name:value for p,value in binding['depth_payloads'].items()}
 if not actual or actual!=expected_depths:raise ValueError('Consensus parent depth maps differ')
 identity=dict(policy=args.policy,cloud_sha256=sha(cloud),export_receipt_sha256=sha(args.consensus/'export.json'),
  consensus_provenance_sha256=sha(provenance),
  consensus_sha256=sha(args.consensus/'consensus.json'),parent_result_sha256=sha(args.parent_dense/'result.json'),
  parent_mesh_sha256=sha(parent/'odm_meshing/odm_25dmesh.ply'),parent_transform_sha256=sha(args.parent_dense/'deliverables/transform.json'),
  geometry=expected,native_image=os.environ['SCAN_NATIVE_IMAGE'],source_sha256=sha(Path(__file__)))
 if (root/'identity.json').exists() and json.load(open(root/'identity.json'))!=identity:raise ValueError('Derivative identity changed')
 atomic_json(root/'identity.json',identity)
 target=root/'dense/odm_input';clone_dataset(source,target,expected)
 model=target/'opensfm/undistorted/openmvs/scene_dense_dense_filtered.ply';model.parent.mkdir(parents=True,exist_ok=True)
 if not model.exists():model.symlink_to(cloud)
 if not model.is_symlink() or model.resolve()!=cloud.resolve():raise ValueError('Derived cloud handoff changed')
 mission=json.load(open(args.baseline_run/'mission.json'))['mission'];mission['execution'].update(threads=12,dense_threads=12,memory_gib=40,min_free_gb=50)
 os.environ.update(REGION_ODM_DEPTH_CAP='640',SCENE_RECON_GPS_DOP='0.5',SCENE_RECON_ROTATION_PRIORS=str(target/'rotation_priors.json'))
 def status(stage):atomic_json(root/'status.json',dict(stage=stage,time=time.time()))
 def execute(cmd,name,timeout=5400):
  if shutil.disk_usage(root).free<50*2**30:raise RuntimeError('50GiB reserve required')
  atomic_json(root/(name+'-command.json'),cmd)
  with (root/(name+'.log')).open('w') as log:subprocess.run(cmd,cwd=target.parent,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
  assert_frozen(source,expected);assert_frozen(parent,expected);assert_frozen(target,expected)
  if sha(cloud)!=identity['cloud_sha256']:raise ValueError('Input cloud changed')
  if sha(parent/'odm_meshing/odm_25dmesh.ply')!=identity['parent_mesh_sha256'] or sha(args.parent_dense/'deliverables/transform.json')!=identity['parent_transform_sha256']:raise ValueError('Parent product changed')
 if not (root/'surface.json').exists():
  status('same statistical filtering and 2.5D mesh')
  execute(command(target,mission,'dense-products')+['--skip-3dmodel','--end-with','odm_meshing'],'surface')
  text=(root/'surface.log').read_text()
  if 'ERROR' in text:raise RuntimeError('Native surface reported errors')
  atomic_json(root/'surface.json',dict(mesh_sha256=sha(target/'odm_meshing/odm_25dmesh.ply')))
 (root/'deliverables').mkdir(exist_ok=True);shutil.copy2(args.parent_dense/'deliverables/transform.json',root/'deliverables/transform.json')
 control=dict(id='control',geometry=str(parent/'opensfm/reconstruction.json'),mesh=str(parent/'odm_meshing/odm_25dmesh.ply'),transform=str(args.parent_dense/'deliverables/transform.json'))
 candidate=dict(control,id='candidate',geometry=str(target/'opensfm/reconstruction.json'),mesh=str(target/'odm_meshing/odm_25dmesh.ply'),transform=str(root/'deliverables/transform.json'))
 atomic_json(root/'surface-inputs.json',dict(controls=str(args.controls),products=[control,candidate],comparisons=[['control','candidate']]))
 if not (root/'surface-check.json').exists():
  status('actual surface intersection checks')
  execute([sys.executable,'-m','scene_recon.region.surface_check','--manifest',str(root/'surface-inputs.json'),'--output',str(root/'surface-check.json')],'surface-check',900)
 track=[dict(p,geometry=str(args.diagnostic_geometry)) for p in [control,candidate]]
 atomic_json(root/'track-inputs.json',dict(products=track))
 if not (root/'track-check.json').exists():
  execute([sys.executable,'-m','scene_recon.region.surface_track_check','--baseline',str(args.track_baseline),'--products',str(root/'track-inputs.json'),'--windows',str(args.windows),'--output',str(root/'track-check.json')],'track-check',900)
 s=json.load(open(root/'surface-check.json'));t=json.load(open(root/'track-check.json'));pair=s['control_candidate_common_xy_error_m']
 windows=json.load(open(args.windows))['windows'][:6];regional={}
 for w in windows:
  lo=w['bounds_utm'][:2];hi=w['bounds_utm'][2:]
  rows=[r for r in s['observations'] if all(lo[j]<=r['reference_xy'][j]<=hi[j] for j in [0,1])]
  from .scan_controls import stats
  common=[r for r in rows if all(r['errors_m'][p] is not None for p in ['control','candidate'])]
  regional[w['name']]=dict(n=len(rows),lost=sum(r['errors_m']['control'] is not None and r['errors_m']['candidate'] is None for r in rows),gained=sum(r['errors_m']['control'] is None and r['errors_m']['candidate'] is not None for r in rows),paired={p:stats([r['errors_m'][p] for r in common]) for p in ['control','candidate']})
 atomic_json(root/'regional.json',regional)
 gate=dict(hits_nonworse=s['products']['candidate']['hits']>=s['products']['control']['hits'],
  paired_quantiles_nonworse=all(pair['candidate'][k]<=pair['control'][k] for k in ['median_m','p90_m','p95_m']),
  p90_improves_ten_percent=pair['candidate']['p90_m']<=.9*pair['control']['p90_m'],
  no_new_window_misses=all(v['lost']==0 for v in regional.values()),
  fork_p90_within_one_m=regional['grid-4']['paired']['candidate']['p90_m']<=regional['grid-4']['paired']['control']['p90_m']+1.)
 # Render a mixed candidate for visual assessment, but never promote by this screen.
 render=gate['no_new_window_misses'] and pair['candidate']['p90_m']<=1.10*pair['control']['p90_m'] and gate['fork_p90_within_one_m']
 atomic_json(root/'quality-gate.json',dict(checks=gate,passed=all(gate.values()),render_for_review=render,note='Development screen only; no automatic promotion. Photographic summaries retain missingness and must be paired for final claims.'))
 if render and not (root/'render.json').exists():
  status('native texture and ortho for bounded review')
  cmd=command(target,mission,'dense-products');cmd[cmd.index('--rerun-from')+1]='mvs_texturing'
  execute(cmd+['--skip-3dmodel','--end-with','odm_orthophoto'],'products',3600)
  ortho=target/'odm_orthophoto/odm_orthophoto.tif';dest=root/'deliverables/dense-ortho.tif'
  if not dest.exists():os.link(ortho,dest)
  atomic_json(root/'render.json',dict(ortho_sha256=sha(dest),geometry_unchanged=True))
 status('complete; review candidate' if render else 'complete; surface screen rejected candidate')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for n in ['checkpoint','parent-dense','consensus','baseline-run','controls','track-baseline','windows','diagnostic-geometry','output']:p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--policy',choices=['rescue','layer-selection'],required=True);run(p.parse_args())
if __name__=='__main__':main()

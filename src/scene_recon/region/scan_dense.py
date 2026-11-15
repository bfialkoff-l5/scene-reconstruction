"""Resume guarded dense derivatives of the frozen SCAN solutions, one at a time."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

from .odm import clone_dataset, frozen, assert_frozen, native
from .odm_delivery import package
from .scan_controls import sha
from .schema import atomic_json
from .scan_promotion import require_converged_pair


BASE = Path('/home/ubuntu/eitan-results/20261019-current-full/eitan_recon/region-runs')
TRIAL = Path('/home/ubuntu/scene-reconstruction-worktrees/scan-ba-20261019')


def verify_assets(receipt):
    for name, expected in receipt['assets'].items():
        p = Path(name)
        if not p.is_file() or p.stat().st_size != expected['bytes'] or sha(p) != expected['sha256']:
            raise ValueError(f'Completed dense asset changed: {p}')


def run_site(site, root, *, baseline=None, previous=None, source=None):
    baseline = baseline or BASE/f'{site}-integrated-five-20261018-v1'
    previous = previous or TRIAL/site
    # Gate before staging products or allocating a dense dataset. Legacy reports
    # are parsed too; an old numerical-screen pass cannot bypass convergence.
    require_converged_pair(previous)
    run = root/site
    run.mkdir(parents=True, exist_ok=True)
    source = source or previous/('fast-scan-xy-v3' if site=='eitan' else 'fast-scan-xy')/'odm_input'
    source_receipt = json.loads((source.parent/'result.json').read_text())
    candidate = previous/'scan-xy/reconstruction.json'
    hashes = frozen(source)
    if hashes['reconstruction.json'] != sha(candidate) or source_receipt['candidate_sha256'] != sha(candidate):
        raise ValueError('Fast checkpoint does not match the reviewed SCAN solution')
    mission = json.loads((baseline/'mission.json').read_text())['mission']
    mission['execution'].update(threads=12, dense_threads=12, memory_gib=40, min_free_gb=50)
    identity = dict(site=site, candidate_sha256=sha(candidate), geometry=hashes,
        native_image=os.environ['SCAN_NATIVE_IMAGE'], source_sha256=sha(Path(__file__)),
        dense_recipe=dict(depth_max_dimension=640,pc_quality='medium',threads=12,
                          memory_gib=40,mesh_depth=11,mesh_size=1000000,refine_mesh=False))
    identity_path = run/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Dense run identity changed; use a new output directory')
    atomic_json(identity_path, identity)
    completed = run/'result.json'
    if completed.exists():
        verify_assets(json.loads(completed.read_text()))
        print('Verified completed dense site', site, flush=True)
        return
    dataset = run/'dense/odm_input'
    def status(stage):
        atomic_json(root/'status.json',dict(site=site,stage=stage,updated_unix=time.time()))
        print(site, stage, flush=True)
    status('clone frozen SCAN camera checkpoint')
    clone_dataset(source, dataset, hashes)
    assert_frozen(dataset,hashes)
    status('dense depth and fusion')
    if not (run/'depth.json').exists():
        native(dataset,mission,'depth')
        maps=sorted((dataset/'opensfm/undistorted/openmvs/depthmaps').glob('depth*.dmap'))
        shapes=set()
        for p in maps:
            with p.open('rb') as f: header=f.read(20)
            if header[:2]!=b'DR': raise ValueError(f'Invalid depth map {p}')
            shapes.add(struct.unpack_from('<II',header,12))
        if not maps or any(min(s)<=0 or max(s)>640 for s in shapes):
            raise ValueError(f'Incorrect actual depth dimensions: {shapes}')
        ply=dataset/'opensfm/undistorted/openmvs/model.ply'
        if not ply.exists(): ply=ply.with_name('scene_dense.ply')
        if not ply.is_file() or ply.stat().st_size==0: raise ValueError('Missing fused dense cloud')
        assert_frozen(dataset,hashes); assert_frozen(source,hashes)
        atomic_json(run/'depth.json',dict(maps=len(maps),dimensions=sorted(shapes),
            ply=str(ply),ply_bytes=ply.stat().st_size,geometry_unchanged=True))
    if not (run/'products.json').exists():
        status('dense mesh, textures and ortho')
        native(dataset,mission,'dense-products')
        assert_frozen(dataset,hashes); assert_frozen(source,hashes)
        atomic_json(run/'products.json',dict(geometry_unchanged=True))
    status('portable cloud and mesh packaging')
    (run/'inputs').mkdir(exist_ok=True)
    for name in ('frames.json','camera-seed.json'):
        shutil.copy2(baseline/'inputs'/name,run/'inputs'/name)
    ba=json.loads((previous/'scan-xy/result.json').read_text())
    metrics=dict(
        kind='Fixed-camera SCAN XY derivative',registered_images=ba['registered_cameras'],
        frozen_graph_image_residuals=ba['after_image'],scan_heldout=ba['after_scan'],
        trial_receipt=str(previous/'scan-xy/result.json'))
    sparse=run/'sparse'
    sparse.mkdir(exist_ok=True)
    if not (sparse/'odm_input').exists():
        (sparse/'odm_input').symlink_to(source,target_is_directory=True)
    atomic_json(sparse/'sparse-review.json',metrics)
    solved=dict(dataset=str(sparse/'odm_input'),frozen_sha256=hashes,metrics=metrics)
    package(run,dict(dataset=str(source)),dict(dataset=str(dataset)),solved,mission)
    ortho=dataset/'odm_orthophoto/odm_orthophoto.tif'
    atomic_json(dataset.parent/'result.json',dict(candidate_sha256=sha(candidate),
        ortho=str(ortho),ortho_sha256=sha(ortho),geometry_unchanged_during_products=True))
    status('fixed baseline dense AOI export')
    clip=Path(__file__).resolve().parents[3]/'scripts/clip-scan-comparison.py'
    subprocess.run([sys.executable,str(clip),'--baseline-run',str(baseline),
        '--product-run',str(dataset.parent),'--baseline-mode','dense',
        '--output',str(run/'deliverables/dense-ortho-fixed-aoi.tif')],check=True)
    (run/'deliverables/SCAN-README.txt').write_text(
        'SCAN XY candidate, fixed shared refined calibration. No SCAN Z prior. '
        'New 640-pixel depth maps; native-size rectified textures; no RefineMesh. '
        'dense-ortho-fixed-aoi.tif uses the accepted dense boundary/grid for comparison. '
        'dense-ortho.tif retains native automatic cropping. cloud.laz is global UTM; '
        'mesh.zip uses local coordinates with transform.json. '
        'Height remains unverified; accepted baselines are unchanged.\n')
    assets={str(p):dict(bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted((run/'deliverables').iterdir()) if p.is_file()}
    assert_frozen(dataset,hashes); assert_frozen(source,hashes)
    atomic_json(completed,dict(identity=identity,assets=assets,
        depth=json.loads((run/'depth.json').read_text()),geometry_unchanged=True))
    status('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sites',nargs='+',default=['eitan','bislah'])
    p.add_argument('--baseline-run',type=Path,
                   help='Explicit completed baseline for a single site')
    p.add_argument('--trial-root',type=Path,
                   help='Single-site directory containing scan-xy and fast-scan-xy')
    p.add_argument('--fast-checkpoint',type=Path,
                   help='Optional explicit fast checkpoint directory containing odm_input')
    args=p.parse_args()
    explicit = args.baseline_run is not None or args.trial_root is not None or args.fast_checkpoint is not None
    if explicit and (len(args.sites)!=1 or args.baseline_run is None or args.trial_root is None):
        p.error('Explicit paths require one site, --baseline-run and --trial-root')
    if not explicit and any(s not in ('eitan','bislah') for s in args.sites):
        p.error('New sites require explicit --baseline-run and --trial-root')
    if any(not s or Path(s).name != s or s in ('.','..') for s in args.sites):
        p.error('Site identifiers must be directory names')
    try:
        for site in args.sites:
            run_site(site,args.output,baseline=args.baseline_run,previous=args.trial_root,
                     source=(args.fast_checkpoint/'odm_input') if args.fast_checkpoint else None)
    except Exception as error:
        atomic_json(args.output/'status.json',dict(stage='failed',error=str(error),updated_unix=time.time()))
        raise
    atomic_json(args.output/'status.json',dict(stage='complete',sites=args.sites,updated_unix=time.time()))


if __name__=='__main__': main()

"""Supported raw-flight → regional selection → native ODM products procedure.

Each native stage owns a dataset. Solved camera files are copied, never shared
writable between sparse, fast and dense stages. No historical solve is an input.
"""
from __future__ import annotations
from collections import Counter
import errno
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

from .schema import atomic_json, load_mission, fingerprint
from .state import RunState
from .preflight import inventory, check_resources, sha256
from .runtime import IMAGE

FROZEN = ('reconstruction.json', 'reconstruction.topocentric.json',
          'undistorted/reconstruction.json', 'undistorted/reconstruction.nvm')


def camera_seed(camera):
    """OpenSfM normalized Brown coordinates: centre is (width/2,height/2)."""
    w, h = camera['width'], camera['height']
    k, d = camera['K'], camera['D']
    scale = max(w, h)
    return {f'v2   {w} {h} brown 0.85': dict(
        projection_type='brown', width=w, height=h,
        focal_x=k[0][0]/scale, focal_y=k[1][1]/scale,
        c_x=(k[0][2]-w/2)/scale, c_y=(k[1][2]-h/2)/scale,
        **dict(zip(('k1', 'k2', 'p1', 'p2', 'k3'), d)))}


def utm_header(crs):
    code = int(crs.split(':')[1])
    return f'WGS84 UTM {code % 100}{"N" if code // 100 == 326 else "S"}'


def frozen(dataset):
    return {name: sha256(dataset/'opensfm'/name) for name in FROZEN}


def assert_frozen(dataset, expected):
    if frozen(dataset) != expected:
        raise RuntimeError(f'Camera/geometry files changed in {dataset}; refusing continuation')


def link_immutable_image(source, target):
    """Share input pixels across volumes/read-only bind mounts without copying."""
    source, target = Path(source), Path(target)
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        target.symlink_to(source.resolve())


def prepare(run, rows, mission):
    import cv2
    import numpy as np
    if not rows or len({r['name'] for r in rows}) != len(rows):
        raise ValueError('Empty selection or duplicate frame identities')
    camera = rows[0]['camera']
    if any(r['camera'] != camera for r in rows):
        raise ValueError('All flights must share the same physical camera and capture mode')
    dataset = run/'sparse/odm_input'
    if (dataset/'opensfm').exists():
        raise ValueError('Incomplete preparation contains a solve; inspect before retrying')
    images = dataset/'images'
    images.mkdir(parents=True, exist_ok=True)
    geo, priors, manifest = [utm_header(mission['projected_crs'])], {}, []
    for row in sorted(rows, key=lambda r:r['name']):
        name, source = row['name'], Path(row['image_path'])
        if Path(name).name != name or sha256(source) != row['image_sha256']:
            raise ValueError(f'Invalid or changed selected image: {name}')
        target = images/name
        if target.exists():
            if sha256(target) != row['image_sha256']:
                raise ValueError(f'Changed prepared image: {name}')
        else:
            # ODM reads immutable inputs; bind mounts may forbid hard links.
            link_immutable_image(source, target)
        geo.append(name+' '+' '.join(map(str, row['center_utm'])))
        c2w = cv2.Rodrigues(np.asarray(row['rotation_prior']))[0].T
        r = c2w @ np.diag([1., -1., -1.])
        angles = (math.atan2(-r[1,2], r[2,2]), math.asin(float(np.clip(r[0,2], -1, 1))), math.atan2(-r[0,1], r[0,0]))
        priors[name] = dict(zip(('omega','phi','kappa'), map(math.degrees, angles)))
        manifest.append({k:row[k] for k in ('name','flight','stream','frame','image_sha256','source_video_sha256')})
    (dataset/'geo.txt').write_text('\n'.join(geo)+'\n')
    atomic_json(dataset/'rotation_priors.json', priors)
    seed = camera_seed(camera)
    # Keep an immutable seed separate from ODM's mutable cameras.json output.
    atomic_json(run/'inputs/camera-seed.json', seed)
    atomic_json(dataset/'cameras.json', seed)
    atomic_json(run/'inputs/frames.json', manifest)
    result = dict(dataset=str(dataset), selected_images=len(rows),
                  counts_by_flight=dict(sorted(Counter(r['flight'] for r in rows).items())),
                  camera_seed=seed, camera_seed_sha256=sha256(run/'inputs/camera-seed.json'),
                  historical_geometry_imported=False, recipe=mission['recipe'],
                  pair_policy='Native 64 GPS neighbours; selection pairs are proposal diagnostics only')
    atomic_json(run/'inputs/manifest.json', result)
    result['required_outputs'] = [str(run/'inputs'/p) for p in ('camera-seed.json','frames.json','manifest.json')]+[str(dataset/p) for p in ('geo.txt','rotation_priors.json')]
    return result


def command(dataset, mission, mode, *, product_boundary_distance=None):
    dense = mode in ('depth','dense-products')
    threads = mission['execution']['dense_threads' if dense else 'threads']
    cmd = [sys.executable, '-m', 'scene_recon.region.odm_native',
           '--project-path', str(dataset.parent), dataset.name,
           '--cameras', str(dataset/'cameras.json'), '--feature-quality', 'high',
           '--feature-type','dspsift','--matcher-neighbors','64','--matcher-type','flann',
           '--gps-accuracy','0.5','--sfm-algorithm','incremental','--auto-boundary',
           '--max-concurrency', str(threads), '--orthophoto-resolution','5']
    if dense:
        cmd += ['--pc-quality','medium','--mesh-octree-depth','11','--mesh-size','1000000']
    else:
        cmd += ['--fast-orthophoto']
    cmd += {'sparse':['--end-with','opensfm'], 'fast':['--rerun-from','odm_filterpoints'],
            'depth':['--rerun-from','openmvs','--end-with','openmvs'],
            'dense-products':['--rerun-from','odm_filterpoints']}[mode]
    if product_boundary_distance is not None:
        if mode=='sparse':raise ValueError('Product boundary must not change sparse reconstruction')
        if not math.isfinite(product_boundary_distance) or product_boundary_distance<=0:
            raise ValueError('Product boundary distance must be positive and finite')
        cmd+=['--auto-boundary-distance',str(product_boundary_distance)]
    return cmd


def native(dataset, mission, mode, *, product_boundary_distance=None):
    """Use stock native libraries, with no experimental mask/BLAS overlay."""
    check_resources(dataset, mission)
    env = dict(os.environ)
    for key in ('LD_PRELOAD','REGION_NATIVE_MANIFEST','REGION_BLAS_MANIFEST'):
        env.pop(key, None)
    src = str(Path(__file__).resolve().parents[2])
    env.update(PYTHONPATH=src+':/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages',
               SCENE_RECON_GPS_DOP='0.5', SCENE_RECON_ROTATION_PRIORS=str(dataset/'rotation_priors.json'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS=str(mission['execution']['dense_threads' if mode in ('depth','dense-products') else 'threads']))
    env.pop('REGION_ODM_DEPTH_CAP', None)
    if mode in ('depth','dense-products'):
        env['REGION_ODM_DEPTH_CAP'] = '640'
    cmd = command(dataset, mission, mode, product_boundary_distance=product_boundary_distance)
    atomic_json(dataset.parent/(mode+'-command.json'), dict(command=cmd, depth_cap=env.get('REGION_ODM_DEPTH_CAP'), native_overlays=False))
    log = dataset.parent/(mode+'.log')
    with log.open('a') as stream:
        stream.write(f'\nAttempt {time.time()}\n'); stream.flush()
        result = subprocess.run(cmd, env=env, cwd=dataset.parent, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'ODM {mode} failed with exit {result.returncode}; inspect {log}')


def sparse_review(dataset, selected, mission):
    recs = json.loads((dataset/'opensfm/reconstruction.topocentric.json').read_text())
    if len(recs) != 1:
        raise RuntimeError('Multiple exported reconstructions require review')
    rec = recs[0]
    import yaml
    config=yaml.safe_load((dataset/'opensfm/config.yaml').read_text())
    required=dict(feature_type='DSPSIFT',feature_process_size=960,matching_gps_neighbors=64,
                  matcher_type='FLANN',optimize_camera_parameters=True,reconstruction_algorithm='incremental')
    if any(config.get(k)!=v for k,v in required.items()):
        raise RuntimeError('Native effective configuration differs from accepted recipe')
    expected_seed=json.loads((dataset.parent.parent/'inputs/camera-seed.json').read_text())
    raw_models=json.loads((dataset/'opensfm/camera_models.json').read_text())
    if raw_models!=expected_seed or set(rec['cameras'])!=set(expected_seed):
        raise RuntimeError('Lab seed did not bind to the single shared native camera ID')
    registered = set(rec['shots'])
    report = json.loads((dataset/'opensfm/reports/reconstruction.json').read_text())
    components = []
    for component in report['reconstructions']:
        if 'grow' not in component:
            continue
        names = set(component['bootstrap']['image_pair'])
        for step in component['grow']['steps']:
            names.update(step.get('images', []))
        names &= registered
        if names:
            components.append(len(names))
    stats = json.loads((dataset/'opensfm/stats/stats.json').read_text())['reconstruction_statistics']
    metrics = dict(selected_images=selected, registered_images=len(registered), landmarks=len(rec['points']),
                   registered_fraction=len(registered)/selected,
                   native_component_sizes=sorted(components, reverse=True),
                   largest_native_component_fraction=max(components,default=0)/max(1,len(registered)),
                   mean_reprojection_px=stats['reprojection_error_pixels'],
                   average_track_length=stats['average_track_length'], camera_models=rec['cameras'],
                   registered_by_flight=dict(sorted(Counter(n.split('__')[0] for n in registered).items())))
    v = mission['validation']
    metrics['checks'] = dict(one_shared_camera=len(rec['cameras'])==1,
                            registration=metrics['registered_fraction']>=v['minimum_registered_fraction'],
                            connectivity=metrics['largest_native_component_fraction']>=v['minimum_main_component_fraction'],
                            reprojection=math.isfinite(metrics['mean_reprojection_px']) and metrics['mean_reprojection_px']<=v['maximum_mean_reprojection_px'])
    metrics['passed'] = all(metrics['checks'].values())
    atomic_json(dataset.parent/'sparse-review.json', metrics)
    if not metrics['passed']:
        raise RuntimeError(f'Sparse screen failed; see {dataset.parent}/sparse-review.json')
    return metrics


def solve(run, prepared, mission):
    dataset = Path(prepared['dataset'])
    native(dataset, mission, 'sparse')
    metrics = sparse_review(dataset, prepared['selected_images'], mission)
    hashes = frozen(dataset)
    result = dict(dataset=str(dataset), metrics=metrics, frozen_sha256=hashes,
                  required_outputs=[str(dataset/'opensfm'/n) for n in FROZEN]+[str(dataset.parent/'sparse-review.json')])
    return result


def clone_dataset(source, target, expected):
    """Copy mutable metadata and share immutable bulk assets only within this run."""
    assert_frozen(source, expected)
    if (target.parent/'clone.json').is_file():
        saved = json.loads((target.parent/'clone.json').read_text())
        if saved != dict(source=str(source), frozen_sha256=expected):
            raise RuntimeError('Clone belongs to a different solve')
        assert_frozen(target, expected)
        return
    # A failed partial clone contains no independently useful computation.
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for name in ('cameras.json','geo.txt','rotation_priors.json','images.json','img_list.txt'):
        shutil.copy2(source/name, target/name)
    (target/'images').symlink_to(source/'images', target_is_directory=True)
    def copy(src, dst):
        dst.mkdir()
        for item in src.iterdir():
            dest = dst/item.name
            if item.is_dir() and item.name in ('features','matches','images'):
                dest.symlink_to(item.resolve(), target_is_directory=True)
            elif item.is_dir():
                copy(item, dest)
            else:
                shutil.copy2(item,dest)
    copy(source/'opensfm', target/'opensfm')
    (target/'odm_georeferencing').mkdir()
    for name in ('coords.txt','odm_georeferencing_model_geo.txt'):
        if (source/'odm_georeferencing'/name).exists():
            shutil.copy2(source/'odm_georeferencing'/name,target/'odm_georeferencing'/name)
    assert_frozen(target,expected)
    atomic_json(target.parent/'clone.json',dict(source=str(source),frozen_sha256=expected))


def products(run, solved, mission, mode):
    source = Path(solved['dataset'])
    dataset = run/('fast' if mode=='fast' else 'dense')/'odm_input'
    hashes = solved['frozen_sha256']
    clone_dataset(source, dataset, hashes)
    native(dataset,mission,mode)
    assert_frozen(source,hashes)
    assert_frozen(dataset,hashes)
    if mode == 'depth':
        maps = sorted((dataset/'opensfm/undistorted/openmvs/depthmaps').glob('depth*.dmap'))
        if not maps:
            raise RuntimeError('Native dense stage produced no depth maps')
        shapes = set()
        for path in maps:
            with path.open('rb') as stream:
                header = stream.read(20)
            if header[:2] != b'DR':
                raise RuntimeError(f'Invalid depth header: {path}')
            shapes.add(struct.unpack_from('<II',header,12))
        if any(min(s)<=0 or max(s)>640 for s in shapes):
            raise RuntimeError(f'Actual depth dimensions exceed policy: {shapes}')
        depth_report = dict(maps=len(maps),dimensions=sorted(shapes),max_dimension=640,texture_images_resized=False)
        atomic_json(dataset.parent/'depth-dimensions.json',depth_report)
        required = [dataset/'opensfm/undistorted/openmvs/scene_dense.ply',dataset.parent/'depth-dimensions.json']
        # ODM renames its fused PLY to model.ply; choose its actual declared output.
        if not required[0].exists():
            required[0] = dataset/'opensfm/undistorted/openmvs/model.ply'
    else:
        required = [dataset/'odm_orthophoto/odm_orthophoto.tif']
        if mode == 'dense-products':
            required += [dataset/'odm_georeferencing/odm_georeferenced_model.laz',dataset/'odm_texturing/odm_textured_model_geo.obj']
    return dict(dataset=str(dataset),frozen_sha256=hashes,required_outputs=list(map(str,required)))


def execute(mission_path, run, *, resume=False, smoke=False, stop_after=None, match_cache_run=None):
    from .selection import prepare_selection
    from .odm_delivery import package
    if match_cache_run is not None or stop_after in ('probe','refinement'):
        raise ValueError('Accepted profile does not include cached matches or experimental growth')
    mission = load_mission(mission_path,smoke=smoke)
    if os.environ.get('REGION_IMAGE_DIGEST') != IMAGE or not os.environ.get('REGION_SOURCE_DIGEST'):
        raise RuntimeError('Run this procedure through the pinned container launcher')
    if os.environ.get('LD_PRELOAD'):
        raise RuntimeError('Accepted procedure must run without experimental native overlays')
    raw = inventory(mission)
    run = Path(run).resolve()
    provenance = dict(image_digest=IMAGE,source_digest=os.environ['REGION_SOURCE_DIGEST'],raw_inventory=raw,native_overlays=False)
    state = RunState(run,mission,provenance,resume=resume)
    with state.locked():
        state.stage('preflight',{},lambda:dict(check_resources(run,mission),inventory=raw))
        def pause(stage):
            atomic_json(run/'status.json',dict(stage=stage,status='checkpoint',updated_unix=time.time()))
        if stop_after=='preflight':
            return pause('preflight')
        selection = state.stage('selection',{},lambda:prepare_selection(run,mission))
        # Public indexes are stage results, not independent mutable selection inputs.
        atomic_json(run/'rows.json',selection['rows'])
        if stop_after=='selection':
            return pause('selection')
        prepared=state.stage('prepare',{'selection':fingerprint(selection)},lambda:prepare(run,selection['rows'],mission))
        solved=state.stage('sparse',{'prepared':prepared},lambda:solve(run,prepared,mission))
        if stop_after=='sparse':
            return pause('sparse')
        fast=state.stage('fast-ortho',{'solved':solved},lambda:products(run,solved,mission,'fast'))
        if stop_after=='fast-ortho':
            return pause('fast-ortho')
        depth=state.stage('depth',{'solved':solved},lambda:products(run,solved,mission,'depth'))
        if stop_after=='depth':
            return pause('depth')
        dense=state.stage('dense-products',{'depth':depth},lambda:products(run,solved,mission,'dense-products'))
        delivery=state.stage('delivery',{'fast':fast,'dense':dense,'solved':solved},lambda:package(run,fast,dense,solved,mission))
        atomic_json(run/'status.json',dict(stage='complete',status='complete',deliverables=delivery,updated_unix=time.time(),visual_acceptance='pending_user_review'))
        return delivery

"""Isolated fixed-calibration BA: identical image-only and SCAN-XY problems.

Inputs are immutable. The active SfM observation membership is not serialized by
OpenSfM, so the native AUTO rule is reapplied to baseline projections and frozen
for both arms. This is explicitly an approximation, never a claim to replay the
original BA graph. SCAN points are never filtered using baseline residuals.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
import os
import struct
from pathlib import Path
import time

import numpy as np

from .scan_controls import main_component, perpendicular_residual, sha, stats
from .schema import atomic_json
from .solver_report import solver_status


def horizontal_seed(audit, origin):
    fit = audit['horizontal_transform']
    angle = math.radians(fit['yaw_deg'])
    c, s = math.cos(angle), math.sin(angle)
    q = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    pivot = np.r_[fit['pivot_utm_xy'], 0.] - origin
    offset = pivot - q @ pivot + [fit['translation_east_m'], fit['translation_north_m'], 0.]
    return q, offset


def error_stats(values):
    values = np.asarray(values)
    return dict(n=len(values), mean_px=float(np.mean(values)),
                median_px=float(np.median(values)), p90_px=float(np.percentile(values, 90)),
                p95_px=float(np.percentile(values, 95)))


def freeze_graph(rec, tracks, names, config):
    """Vectorized baseline errors, native AUTO threshold, fixed multi-view graph."""
    raw = []
    all_errors = []
    for name in sorted(names):
        shot = rec.shots[name]
        obs = tracks.get_shot_observations(name)
        ids = [p for p in obs if p in rec.points]
        if not ids:
            continue
        xyz = np.array([rec.points[p].coordinates for p in ids])
        uv = np.array([obs[p].point for p in ids])
        cam_xyz = shot.pose.transform_many(xyz)
        errors = shot.camera.project_many(cam_xyz) - uv
        finite = np.isfinite(errors).all(axis=1) & (cam_xyz[:, 2] > 0)
        all_errors.append(errors[finite])
        raw.append((name, np.array(ids), uv, errors, finite))
    e = np.concatenate(all_errors)
    mean = np.median(e, axis=0)
    std = 1.486 * np.median(np.linalg.norm(e - mean, axis=1))
    if config['bundle_outlier_filtering_type'] != 'AUTO':
        raise ValueError('Audited baseline requires AUTO outlier filtering')
    threshold = config['bundle_outlier_auto_ratio'] * np.linalg.norm(mean + std)
    if not 0 < threshold < .02:
        raise ValueError(f'Unexpected image observation threshold {threshold}')
    counts = {}
    filtered = []
    for name, ids, uv, errors, finite in raw:
        keep = finite & (np.linalg.norm(errors, axis=1) <= threshold)
        ids, uv = ids[keep], uv[keep]
        for p in ids:
            counts[p] = counts.get(p, 0) + 1
        filtered.append((name, ids, uv))
    graph = [(name, ids[[counts[p] >= 2 for p in ids]], uv[[counts[p] >= 2 for p in ids]])
             for name, ids, uv in filtered]
    point_ids = sorted(p for p, n in counts.items() if n >= 2)
    return graph, point_ids, dict(raw_front_finite_observations=len(e),
        retained_observations=sum(len(ids) for _, ids, _ in graph),
        shots_without_retained_observations=[name for name,ids,_ in graph if not len(ids)],
        landmarks=len(point_ids), native_auto_threshold_normalized=float(threshold),
        native_auto_threshold_raw_px=float(threshold * 1920),
        membership='Baseline projection errors with native AUTO formula; frozen identically for both arms; original rejected-observation membership was not serialized.')


def image_errors(rec, graph, flights=None):
    errors = []
    by_flight = {}
    for name, ids, uv in graph:
        if not len(ids):
            continue
        shot = rec.shots[name]
        xyz = np.array([rec.points[p].coordinates for p in ids])
        projection = shot.camera.project_many(shot.pose.transform_many(xyz))
        values=np.linalg.norm(projection - uv, axis=1) * max(shot.camera.width, shot.camera.height)
        errors.append(values)
        if flights is not None:
            by_flight.setdefault(flights[name],[]).append(values)
    if not errors:
        raise ValueError('No retained photographic observations to evaluate')
    result=error_stats(np.concatenate(errors))
    if flights is not None:
        result['by_flight']={name:error_stats(np.concatenate(values)) for name,values in by_flight.items()}
    return result


def photographic_uncertainties(graph, tracks, policy, uniform_sd):
    """Keep frozen membership/order; native BA uses Observation.scale as sigma.

    This applies only to original photographic tracks. SCAN projections and
    synthetic anchor projections retain their separately specified uncertainty.
    """
    if policy not in ('uniform', 'native-feature'):
        raise ValueError('Unknown photographic uncertainty policy')
    arrays = []
    digest = hashlib.sha256()
    for name, ids, _ in graph:
        observations = tracks.get_shot_observations(name) if policy == 'native-feature' else None
        values = np.array([observations[str(p)].scale if observations is not None else uniform_sd
                           for p in ids], dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('Photographic uncertainty must be positive and finite')
        for p, sigma in zip(ids, values):
            digest.update(json.dumps([name, str(p)], separators=(',', ':')).encode())
            digest.update(struct.pack('<d', float(sigma)))
        arrays.append(values)
    flat = np.concatenate(arrays)
    if not len(flat):
        raise ValueError('No photographic uncertainties')
    return arrays, dict(policy=policy, observations=len(flat), ordered_sha256=digest.hexdigest(),
        sd_normalized_quantiles=dict(zip(('minimum', 'p10', 'median', 'p90', 'maximum'),
                                       np.percentile(flat, [0, 10, 50, 90, 100]).tolist())),
        scope='Original frozen photographic observations only; SCAN and synthetic anchor uncertainties unchanged')


def scan_errors(rec, controls, origin):
    centers, directions = [], []
    forward = []
    for row in controls:
        shot = rec.shots[row['shot']]
        c = shot.pose.get_origin() + origin
        d = shot.pose.get_rotation_matrix().T @ shot.camera.pixel_bearing(row['refined_normalized_uv'])
        centers.append(c); directions.append(d)
        forward.append(np.dot(np.array(row['world_xyz'][:2])-c[:2], d[:2]) > 0)
    residual = perpendicular_residual(np.array([r['world_xyz'][:2] for r in controls]),
                                     np.array(centers), np.array(directions))
    groups = {}
    for split in sorted({r['split'] for r in controls}):
        mask = np.array([r['split'] == split for r in controls])
        groups[split] = stats(residual[mask])
    flights = {}
    for flight in sorted({r['flight'] for r in controls}):
        mask = np.array([r['flight'] == flight and r['split'] != 'train' for r in controls])
        flights[flight] = stats(residual[mask])
    return dict(splits=groups, heldout_by_flight=flights, forward_fraction=float(np.mean(forward)))


def verify_xy_only():
    """Native regression: an arbitrary map Z must have zero effect in XY mode."""
    from opensfm import pybundle, pygeometry
    outputs = []
    for prior_z in (-1000., 1000.):
        ba = pybundle.BundleAdjuster()
        camera = pygeometry.Camera.create_perspective(1., 0., 0.)
        pose = pygeometry.Pose()
        ba.add_camera('cam', camera, camera, True)
        ba.add_rig_camera('rig', pose, pose, True)
        ba.add_rig_instance('shot', pose, {'shot': 'cam'}, {'shot': 'rig'}, True)
        ba.add_point('p', np.array([1.1, 2.1, 11.]), False)
        ba.add_point_prior('p', np.array([1., 2., prior_z]), np.array([.1, .1, .0001]), False)
        ba.add_point_projection_observation('shot', 'p', np.array([.1, .2]), .001)
        ba.run()
        outputs.append(ba.get_point('p').p)
    np.testing.assert_allclose(outputs, [[1., 2., 10.]] * 2, atol=1e-5)


def run(args):
    from opensfm import dataset, io, pybundle, pygeometry
    started = time.time()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    run_path, audit_dir = args.run, args.audit
    geometry = run_path / 'sparse/odm_input/opensfm/reconstruction.json'
    baseline_hash = sha(geometry)
    inputs = dict(baseline_sha256=baseline_hash, controls_sha256=sha(audit_dir/'controls.json.gz'),
                  audit_sha256=sha(audit_dir/'audit.json'), mode=args.mode,
                  max_iterations=args.iterations, source_sha256=sha(Path(__file__)),
                  native_image=os.environ.get('SCAN_NATIVE_IMAGE'))
    weighting = getattr(args, 'photo_weighting', 'uniform')
    if weighting != 'uniform': inputs['photo_weighting'] = weighting
    terrain_path = getattr(args, 'terrain_gpkg', None)
    if terrain_path is not None:
        if args.mode != 'scan-xy':
            raise ValueError('Terrain experiment requires SCAN XY controls')
        inputs['terrain_height_prior'] = dict(gpkg_sha256=sha(terrain_path),
            sigma_z_m=args.terrain_sigma_z_m, height_offset_m=args.terrain_height_offset_m,
            adapter_sha256=sha(Path(__file__).with_name('terrain_height_prior.py')))
    if getattr(args, 'warm_start', False): inputs['warm_start']=True
    if getattr(args, 'landmark_anchors', None):
        inputs['landmark_anchors_sha256']=sha(args.landmark_anchors)
        inputs['anchor_representation']=args.anchor_representation
    if args.camera_policy:
        inputs['camera_policy_sha256']=sha(args.camera_policy)
    receipt = output/'result.json'
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior['inputs'] != inputs or prior['candidate_sha256'] != sha(output/'reconstruction.json'):
            raise ValueError('Completed result does not match requested inputs')
        print('Verified completed result', receipt, flush=True)
        return
    if (output/'RUNNING.json').exists():
        raise ValueError('Partial result exists; choose a new output or inspect before retrying')
    atomic_json(output/'RUNNING.json', inputs)
    verify_xy_only()
    data = dataset.DataSet(str(geometry.parent))
    rec = data.load_reconstruction()[0]
    original_cameras = json.loads(geometry.read_text())[0]['cameras']
    if len(rec.cameras) != 1:
        raise ValueError('Expected one shared fixed camera')
    names = main_component(run_path, set(rec.shots))
    origin = np.array(json.loads((run_path/'deliverables/transform.json').read_text())['mesh_to_global_utm_translation'])
    audit = json.loads((audit_dir/'audit.json').read_text())
    controls = json.load(gzip.open(audit_dir/'controls.json.gz', 'rt'))
    terrain = None
    if terrain_path is not None:
        from .terrain_height_prior import TerrainHeightPrior
        terrain = TerrainHeightPrior.from_gpkg(terrain_path,
            [r['world_xyz'][:2] for r in controls if r['split']=='train'],
            json.loads((run_path/'deliverables/transform.json').read_text())['crs'],
            args.terrain_sigma_z_m, args.terrain_height_offset_m)
    tracks = data.load_tracks_manager()
    graph, point_ids, graph_report = freeze_graph(rec, tracks, names, data.config)
    photo_sd, photo_sd_report = photographic_uncertainties(
        graph, tracks, weighting, data.config['reprojection_error_sd'])
    del tracks
    flights={r['name']:r['flight'] for r in json.loads((run_path/'rows.json').read_text())}
    before_image = image_errors(rec, graph, flights)
    before_scan = scan_errors(rec, controls, origin)
    q, offset = (np.eye(3), np.zeros(3)) if getattr(args,'warm_start',False) else horizontal_seed(audit, origin)
    for shot in rec.shots.values():
        center = q @ shot.pose.get_origin() + offset
        rotation = shot.pose.get_rotation_matrix() @ q.T
        shot.pose.set_rotation_matrix(rotation)
        shot.pose.set_origin(center)
    for point in rec.points.values():
        point.coordinates = q @ point.coordinates + offset
    seeded_centers = {n: np.array(rec.shots[n].pose.get_origin()) for n in names}
    seed_scan = scan_errors(rec, controls, origin)
    ba = pybundle.BundleAdjuster()
    camera_policy=None
    locked_camera={}
    for camera in rec.cameras.values():
        if args.camera_policy:
            from .scan_camera import prepare_camera
            camera_policy,locked_camera=prepare_camera(ba,camera,args.camera_policy)
        else:
            ba.add_camera(camera.id, camera, camera, True)
    initial_camera_image=image_errors(rec,graph,flights)
    identity = pygeometry.Pose()
    ba.add_rig_camera('identity', identity, identity, True)
    for name in sorted(names):
        shot = rec.shots[name]
        ba.add_rig_instance(name, shot.pose, {name: shot.camera.id}, {name: 'identity'}, False)
        # Weak shared gauge stabilization, not telemetry or terrain truth.
        ba.add_rig_instance_position_prior(name, seeded_centers[name], np.full(3, 100.), '')
    for point_id in point_ids:
        ba.add_point(point_id, rec.points[point_id].coordinates, False)
    for (name, ids, uv), sigmas in zip(graph, photo_sd):
        for point_id, pixel, sigma in zip(ids, uv, sigmas):
            ba.add_point_projection_observation(name, str(point_id), pixel, float(sigma))
    training = [r for r in controls if r['split'] == 'train']
    anchors=[]; replaced=set()
    if getattr(args,'landmark_anchors',None):
        if args.mode!='scan-xy': raise ValueError('Landmark anchors require scan-xy mode')
        payload=json.loads(args.landmark_anchors.read_text())
        if payload['inputs']['geometry_sha256']!=baseline_hash or payload['inputs']['controls_sha256']!=inputs['controls_sha256']:
            raise ValueError('Anchor input identities do not match BA')
        anchors=payload['anchors']
        if not anchors: raise ValueError('No verified anchors')
        for anchor in anchors:
            if anchor['point_id'] not in point_ids: raise ValueError('Anchor not in frozen graph')
            for index in anchor['replaced_control_indices']:
                if index in replaced or controls[index]['split']!='train': raise ValueError('Duplicate or held-out anchor control')
                replaced.add(index)
            xy=np.asarray(anchor['xy'])-origin[:2]
            target=anchor['point_id']
            if args.anchor_representation=='latent':
                target='SCAN_ANCHOR_'+target
                ba.add_point(target,rec.points[anchor['point_id']].coordinates,False)
                ba.add_point_projection_observation(anchor['reference_shot'],target,
                    np.asarray(anchor['feature_normalized_uv']),data.config['reprojection_error_sd'])
            if terrain is None:
                ba.add_point_prior(target,np.r_[xy,0.],np.array([anchor['sigma_xy_m']]*2+[10.]),False)
            else:
                ba.add_point_prior(target,*terrain.prior(np.asarray(anchor['xy']),origin,anchor['sigma_xy_m']))
    if args.mode == 'scan-xy':
        for i, row in enumerate(controls):
            if row['split']!='train' or i in replaced: continue
            shot = rec.shots[row['shot']]
            center = shot.pose.get_origin()
            direction = shot.pose.get_rotation_matrix().T @ shot.camera.pixel_bearing(row['refined_normalized_uv'])
            xy = np.array(row['world_xyz'][:2]) - origin[:2]
            distance = np.dot(xy-center[:2], direction[:2]) / np.dot(direction[:2], direction[:2])
            if distance <= 0:
                raise ValueError('SCAN latent point behind seeded camera')
            initial = center + distance*direction
            point_id = f'SCAN_{i:06d}'
            ba.add_point(point_id, initial, False)
            # The third prior coordinate is deliberately arbitrary and omitted.
            if terrain is None:
                ba.add_point_prior(point_id, np.r_[xy, 0.],
                                   np.array([row['sigma_xy_m'], row['sigma_xy_m'], row['sigma_z_m']]), False)
            else:
                ba.add_point_prior(point_id,*terrain.prior(np.asarray(row['world_xyz'][:2]),origin,row['sigma_xy_m']))
            ba.add_point_projection_observation(row['shot'], point_id,
                np.array(row['refined_normalized_uv']), 4./1920.)
    settings = dict(shared_camera_fixed=camera_policy is None, camera_policy=camera_policy,
        scan_altitude_prior=False,landmark_xy_anchors=len(anchors),
        anchor_representation=getattr(args,'anchor_representation','linked') if anchors else None,replaced_latent_controls=len(replaced),
        scan_sigma_xy_m=1., scan_sigma_z_m=10., scan_image_sd_raw_px=4.,
        image_sd_normalized=data.config['reprojection_error_sd'],
        photographic_uncertainty=photo_sd_report,
        camera_center_gauge_sd_m=100., raw_gps_or_rotation_priors=False,
        loss='SoftLOneLoss', loss_threshold=1., solver='SPARSE_SCHUR',
        threads=8, max_iterations=args.iterations,
        initialization=('Preserved geometry warm start; no extra alignment' if getattr(args,'warm_start',False) else 'Same training-only rigid XY fit for both arms; scale/tilt/height unchanged'),
        scan_training_controls=len(training) if args.mode == 'scan-xy' else 0)
    if terrain is not None:
        settings['terrain_height_prior'] = dict(**terrain.metadata,
            sigma_z_m=terrain.sigma_z_m, height_offset_m=terrain.height_offset_m,
            population='All training SCAN latent points and landmark anchors; no held-out priors',
            scan_altitude_used=False)
    atomic_json(output/'problem.json', dict(inputs=inputs, settings=settings, graph=graph_report,
        baseline_image=before_image, initial_camera_image=initial_camera_image,
        baseline_scan=before_scan, seed_scan=seed_scan))
    print('Prepared problem', json.dumps(graph_report), flush=True)
    ba.set_adjust_absolute_position_std(False)
    ba.set_point_projection_loss_function('SoftLOneLoss', 1.)
    ba.set_linear_solver_type('SPARSE_SCHUR')
    ba.set_max_num_iterations(args.iterations)
    ba.set_num_threads(8)
    ba.set_compute_covariances(False)
    ba.set_compute_reprojection_errors(False)
    print('Starting native bundle adjustment', args.mode, flush=True)
    ba.run()
    report = ba.full_report()
    convergence = solver_status(report)
    (output/'ceres-report.txt').write_text(report)
    print(ba.brief_report(), flush=True)
    camera_validation=None
    if camera_policy is not None:
        from .scan_camera import validate_camera
        for camera in rec.cameras.values():
            for kind,value in ba.get_camera(camera.id).get_parameters_map().items():
                if kind.name in locked_camera and value!=locked_camera[kind.name]:
                    raise ValueError('Held camera parameter changed')
                camera.set_parameter_value(kind,value)
            camera_validation=validate_camera(camera)
    for name in names:
        pose = ba.get_rig_instance_pose(name)
        rec.shots[name].pose.set_rotation_matrix(pose.get_rotation_matrix())
        rec.shots[name].pose.set_origin(pose.get_origin())
    for point_id in point_ids:
        rec.points[point_id].coordinates = ba.get_point(point_id).p
    candidate = io.reconstructions_to_json([rec])
    if camera_policy is None and candidate[0]['cameras'] != original_cameras:
        raise ValueError('Shared camera changed')
    atomic_json(output/'reconstruction.json', candidate)
    after_image = image_errors(rec, graph, flights)
    after_scan = scan_errors(rec, controls, origin)
    displacement = np.array([np.linalg.norm(rec.shots[n].pose.get_origin()-seeded_centers[n]) for n in names])
    result = dict(inputs=inputs, settings=settings, graph=graph_report,
        baseline_image=before_image, baseline_scan=before_scan, seed_scan=seed_scan,
        after_image=after_image, after_scan=after_scan,
        camera_displacement_from_seed_m=dict(median=float(np.median(displacement)),
            p90=float(np.percentile(displacement,90)), maximum=float(np.max(displacement))),
        registered_cameras=len(rec.shots), optimized_cameras=len(names),
        shared_camera_unchanged=candidate[0]['cameras']==original_cameras,
        shared_camera_count=len(rec.cameras),held_camera_parameters_unchanged=True,
        camera_validation=camera_validation,baseline_unchanged=sha(geometry)==baseline_hash,
        candidate_sha256=sha(output/'reconstruction.json'), elapsed_seconds=time.time()-started,
        solver_brief_report=ba.brief_report(),
        solver=convergence,
        eligible_for_quality_screen=convergence['converged'],
        metric_definition=audit['metric_definition'])
    if not result['baseline_unchanged']:
        raise ValueError('Baseline changed')
    atomic_json(receipt, result)
    (output/'RUNNING.json').unlink()
    print('Completed', receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('image-only','scan-xy'), required=True)
    parser.add_argument('--iterations', type=int, default=40)
    parser.add_argument('--photo-weighting', choices=('uniform', 'native-feature'), default='uniform',
                        help='Original track uncertainty only; uniform preserves legacy experiments')
    parser.add_argument('--camera-policy', type=Path)
    parser.add_argument('--warm-start',action='store_true')
    parser.add_argument('--terrain-gpkg',type=Path,help='Experimental weak terrain Z priors; SCAN XY weights unchanged')
    parser.add_argument('--terrain-sigma-z-m',type=float,default=10.)
    parser.add_argument('--terrain-height-offset-m',type=float,default=0.,help='One explicit common datum/gauge offset, metres; not per-flight calibration')
    parser.add_argument('--landmark-anchors',type=Path)
    parser.add_argument('--anchor-representation',choices=('latent','linked'),default='linked')
    run(parser.parse_args())


if __name__ == '__main__':
    main()

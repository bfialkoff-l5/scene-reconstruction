"""Deterministic SCAN control audit and non-mutating horizontal alignment fit.

No semantic classifications, hand-picked points, baseline-residual filtering,
height assumption, reconstruction writes, or image raster reads are used here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.optimize import least_squares


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def stable_hash(seed, *parts):
    return hashlib.sha256(json.dumps([seed, *parts], separators=(',', ':')).encode()).hexdigest()


def partition(policy, site, flight, stream, frame, xy):
    size = policy['geographic_holdout_cell_m']
    cell = tuple(math.floor(float(v) / size) for v in xy)
    mod = policy['holdout_modulus']
    geographic = int(stable_hash(policy['seed'], 'geo', site, *cell), 16) % mod == 0
    capture = int(stable_hash(policy['seed'], 'capture', flight, stream, frame), 16) % mod == 0
    return ('both_holdout' if geographic and capture else
            'geographic_holdout' if geographic else
            'capture_holdout' if capture else 'train'), cell


def perpendicular_residual(xy, centers, directions):
    """Distance in XY from a map point to the horizontal camera bearing line.

    Each point's Z is free. This is one horizontal bearing-line constraint,
    not a full 2D map-position error or an independent accuracy measurement.
    """
    d = directions[:, :2]
    norms = np.linalg.norm(d, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError('Undefined horizontal azimuth for an exactly vertical ray')
    normals = np.column_stack([-d[:, 1], d[:, 0]]) / norms[:, None]
    return np.sum((xy - centers[:, :2]) * normals, axis=1)


def transform_rays(parameters, centers, directions, pivot):
    tx, ty, yaw = parameters
    c, s = np.cos(yaw), np.sin(yaw)
    q = np.array([[c, -s], [s, c]])
    out_c, out_d = centers.copy(), directions.copy()
    out_c[:, :2] = (centers[:, :2] - pivot) @ q.T + pivot + [tx, ty]
    out_d[:, :2] = directions[:, :2] @ q.T
    return out_c, out_d


def fit_horizontal(xy, centers, directions, train, policy):
    settings = policy['global_trial']
    if int(train.sum()) < settings['minimum_training_observations']:
        raise ValueError('Insufficient training controls')
    pivot = np.median(centers[train, :2], axis=0)
    def fun(parameters):
        c, d = transform_rays(parameters, centers[train], directions[train], pivot)
        return perpendicular_residual(xy[train], c, d) / policy['sigma_xy_m']
    bounds = [settings['translation_bound_m']] * 2 + [math.radians(settings['yaw_bound_deg'])]
    result = least_squares(fun, np.zeros(3), bounds=(-np.array(bounds), bounds),
                           loss=settings['loss'], f_scale=1.,
                           x_scale=[10., 10., .01], max_nfev=500,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    c, d = transform_rays(result.x, centers, directions, pivot)
    return result, pivot, c, d


def stats(values):
    values = np.abs(np.asarray(values))
    if not len(values):
        return {'n': 0}
    return dict(n=len(values), median_m=float(np.median(values)),
                p90_m=float(np.percentile(values, 90)), p95_m=float(np.percentile(values, 95)))


def main_component(run, registered):
    report = json.loads((run / 'sparse/odm_input/opensfm/reports/reconstruction.json').read_text())
    components = []
    for rec in report['reconstructions']:
        if 'grow' not in rec:
            continue
        names = set(rec['bootstrap']['image_pair'])
        for step in rec['grow']['steps']:
            names.update(step.get('images', []))
        components.append(names & registered)
    if not components:
        raise ValueError('Cannot identify native reconstruction components')
    return max(components, key=lambda names: (len(names), sorted(names)))


def native_geometry(run):
    from opensfm import dataset
    data = dataset.DataSet(str(run / 'sparse/odm_input/opensfm'))
    recs = data.load_reconstruction()
    if len(recs) != 1:
        raise ValueError('Expected the accepted flattened reconstruction')
    rec = recs[0]
    transform = json.loads((run / 'deliverables/transform.json').read_text())
    if transform['crs'] != 'EPSG:32636' or len(rec.cameras) != 1:
        raise ValueError('Require the audited CRS and one shared camera')
    origin = np.array(transform['mesh_to_global_utm_translation'])
    # Validate the exact camera/world convention against actual native tracks.
    tracks = data.load_tracks_manager()
    errors = []
    for name in sorted(rec.shots)[::max(1, len(rec.shots) // 12)]:
        shot = rec.shots[name]
        for point_id, observation in list(tracks.get_shot_observations(name).items())[:200]:
            if point_id in rec.points:
                error = np.linalg.norm(shot.project(rec.points[point_id].coordinates) - observation.point)
                errors.append(float(error * max(shot.camera.width, shot.camera.height)))
    if len(errors) < 100 or np.median(errors) > 3:
        raise ValueError('Native projection sanity check failed')
    return rec, origin, {'observations': len(errors), 'median_px': float(np.median(errors)),
                         'p90_px': float(np.percentile(errors, 90)),
                         'fraction_within_3px': float(np.mean(np.array(errors) <= 3)),
                         'scope': 'Raw track-manager observations include measurements rejected during original SfM; this sanity check is not the baseline bundle-adjustment quality metric.'}


def build_controls(run, corpus, site, policy):
    from opensfm import features
    rows = json.loads((run / 'rows.json').read_text())
    keyed = {(r['flight'], r['frame']): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError('Ambiguous flight/frame identities; explicit stream join required')
    rec, origin, projection_check = native_geometry(run)
    main_names = main_component(run, set(rec.shots))
    counts = Counter()
    bins = {}
    nx, ny = policy['image_bins']
    manifest = {r['path']: r for r in json.loads((corpus/'manifest.json').read_text())}
    used_assets = {}
    def verify_asset(path):
        name = str(path.relative_to(corpus))
        expected = manifest[name]
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError(f'Corpus asset changed: {path}')
        used_assets[name] = expected['sha256']
    for directory in sorted((corpus / site / 'flights').iterdir()):
        verify_asset(directory/'results.json')
        results = json.loads((directory / 'results.json').read_text())
        for poses_path in sorted(directory.glob(f'evidence/*/{policy["provider"]}/poses.jsonl.gz')):
            verify_asset(poses_path)
            with gzip.open(poses_path, 'rt') as stream:
                poses = [json.loads(line) for line in stream if line.strip()]
            match_path = poses_path.parent / 'by_cfg' / policy['stage'] / 'scan_debug/scan_matches.csv.gz'
            verify_asset(match_path)
            with gzip.open(match_path, 'rt') as stream:
                for match in csv.DictReader(stream):
                    counts['source_match_rows'] += 1
                    native_pose = poses[int(match['sourceFrameIndex'])]
                    frame = native_pose['frame_number']
                    row = keyed.get((directory.name, frame))
                    result = results[str(frame)]
                    if result['status'] != 'verified_candidate' or result['selected_provider'] != policy['provider']:
                        counts['frame_not_verified_selected_reference'] += 1; continue
                    if row is None or row['name'] not in main_names:
                        counts['not_registered_in_main_component'] += 1; continue
                    if match['lifted_ok'] != 'true' or match['final_inlier'] != 'true':
                        counts['native_outlier_or_unlifted'] += 1; continue
                    values = [float(match[k]) for k in ('actual_u', 'actual_v', 'world_x', 'world_y', 'world_z')]
                    if not all(math.isfinite(v) for v in values):
                        counts['nonfinite'] += 1; continue
                    u, v, x, y, z = values
                    if not (0 <= u < 960 and 0 <= v < 540):
                        counts['outside_actual_image'] += 1; continue
                    if native_pose['utm_zone'] != 36 or not native_pose['utm_north'] or native_pose['height_reference'] != 'WGS84_ELLIPSOID':
                        raise ValueError('Unexpected SCAN coordinate contract')
                    size = policy['geographic_holdout_cell_m']
                    distance_to_edge = min(x % size, size - x % size, y % size, size - y % size)
                    if distance_to_edge < policy['geographic_boundary_guard_m']:
                        counts['geographic_boundary_guard'] += 1; continue
                    counts['geometrically_eligible'] += 1
                    key = (row['name'], min(nx-1, int(u * nx / 960)), min(ny-1, int(v * ny / 540)))
                    priority = stable_hash(policy['seed'], row['flight'], row['stream'], frame,
                                           policy['stage'], match['match_id'])
                    candidate = dict(shot=row['name'], flight=row['flight'], stream=row['stream'], frame=frame,
                                     match_id=match['match_id'], actual_uv=[u, v], world_xyz=[x, y, z],
                                     priority=priority, source=str(match_path), source_frame_index=int(match['sourceFrameIndex']))
                    if key not in bins or priority < bins[key]['priority']:
                        bins[key] = candidate
        print(site, directory.name, 'eligible', counts['geometrically_eligible'], flush=True)
    counts['image_bin_winners'] = len(bins)
    counts['image_bin_thinned'] = counts['geometrically_eligible'] - len(bins)
    cell_counts = Counter()
    chosen = []
    for candidate in sorted(bins.values(), key=lambda r: r['priority']):
        xy = candidate['world_xyz'][:2]
        cell = tuple(math.floor(v / policy['map_density_cell_m']) for v in xy)
        if cell_counts[cell] >= policy['max_per_map_density_cell']:
            counts['map_density_thinned'] += 1; continue
        if len(chosen) >= policy['max_controls']:
            counts['global_budget_thinned'] += 1; continue
        cell_counts[cell] += 1
        row = keyed[(candidate['flight'], candidate['frame'])]
        k, distortion = np.array(row['camera']['K']), np.array(row['camera']['D'])
        nominal_ray = np.array([[(2*candidate['actual_uv'][0]-k[0, 2])/k[0, 0],
                                 (2*candidate['actual_uv'][1]-k[1, 2])/k[1, 1], 1.]])
        raw, _ = cv2.projectPoints(nominal_ray, np.zeros(3), np.zeros(3), k, distortion)
        raw = raw.reshape(1, 2)
        shot = rec.shots[candidate['shot']]
        normalized = features.normalized_image_coordinates(raw, shot.camera.width, shot.camera.height)[0]
        bearing = shot.camera.pixel_bearing(normalized)
        roundtrip = np.linalg.norm(shot.camera.project(bearing) - normalized) * max(shot.camera.width, shot.camera.height)
        if not math.isfinite(roundtrip) or roundtrip > .01:
            raise ValueError(f'Native camera roundtrip failed: {roundtrip}')
        direction = shot.pose.get_rotation_matrix().T @ bearing
        if np.linalg.norm(direction[:2]) < 1e-8:
            counts['exactly_vertical_ray'] += 1; continue
        split, geo_cell = partition(policy, site, candidate['flight'], candidate['stream'], candidate['frame'], xy)
        candidate.update(raw_uv=raw[0].tolist(), refined_normalized_uv=normalized.tolist(),
                         center_utm=(shot.pose.get_origin() + origin).tolist(), direction_utm=direction.tolist(),
                         split=split, geographic_cell=list(geo_cell), base_weight=policy['base_observation_weight'],
                         sigma_xy_m=policy['sigma_xy_m'], sigma_z_m=policy['sigma_z_m'],
                         camera_roundtrip_px=float(roundtrip))
        chosen.append(candidate)
    counts['retained'] = len(chosen)
    if len(chosen) < 200:
        raise ValueError('Insufficient deterministic controls')
    return chosen, dict(counts), projection_check, len(main_names), used_assets


def audit(run, corpus, output, site, policy_path):
    policy = json.loads(policy_path.read_text())
    if output.resolve().is_relative_to(run.resolve()) or output.resolve().is_relative_to(corpus.resolve()):
        raise ValueError('Audit output must be separate from immutable inputs')
    if policy['semantic_filter'] is not None or policy['manual_overrides']:
        raise ValueError('Manual/semantic overrides are not allowed in this experiment')
    if policy['matcher_score_weighting'] or policy['sfm_residual_prefilter']:
        raise ValueError('This profile requires uniform base weights and no SfM-residual prefilter')
    if policy['sigma_xy_m'] <= 0 or policy['sigma_z_m'] <= 0 or policy['base_observation_weight'] != 1:
        raise ValueError('Require positive sigma_xy/sigma_z and identical unit base weights')
    if not all(policy[k] for k in ('require_verified_frame', 'require_native_final_inlier',
                                  'require_lifted_finite_point', 'require_main_sfm_component')):
        raise ValueError('Native validity checks cannot be disabled in this profile')
    if policy['max_per_image_bin'] != 1:
        raise ValueError('This version implements one deterministic winner per image bin')
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < policy['storage']['minimum_free_ebs_gib'] * 2**30:
        raise ValueError('Insufficient free EBS reserve')
    geometry = run / 'sparse/odm_input/opensfm/reconstruction.json'
    identities = dict(source_sha256=sha(__file__), native_image=os.environ['SCAN_NATIVE_IMAGE'],
                      policy_sha256=sha(policy_path), reconstruction_sha256=sha(geometry),
                      rows_sha256=sha(run/'rows.json'), corpus_manifest_sha256=sha(corpus/'manifest.json'),
                      transform_sha256=sha(run/'deliverables/transform.json'),
                      component_report_sha256=sha(run/'sparse/odm_input/opensfm/reports/reconstruction.json'),
                      tracks_sha256=sha(run/'sparse/odm_input/opensfm/tracks.csv'))
    report_path = output/'audit.json'
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous['inputs'] != identities:
            raise ValueError('Inputs changed; use a new output directory')
        if sha(output/'controls.json.gz') != previous['controls_sha256']:
            raise ValueError('Saved controls changed')
        for name, expected in previous['used_corpus_assets'].items():
            if sha(corpus/name) != expected:
                raise ValueError(f'Corpus asset changed: {name}')
        print('Verified completed audit', report_path); return
    controls, counts, projection_check, main_size, used_assets = build_controls(run, corpus, site, policy)
    xy = np.array([r['world_xyz'][:2] for r in controls])
    centers = np.array([r['center_utm'] for r in controls])
    directions = np.array([r['direction_utm'] for r in controls])
    split = np.array([r['split'] for r in controls])
    before = perpendicular_residual(xy, centers, directions)
    fit, pivot, c, d = fit_horizontal(xy, centers, directions, split == 'train', policy)
    after = perpendicular_residual(xy, c, d)
    metrics = {label: {'before': stats(before[split == label]), 'after': stats(after[split == label])}
               for label in ('train', 'geographic_holdout', 'capture_holdout', 'both_holdout')}
    # Check that the fitted operation preserves original geometry exactly.
    pair_before = np.linalg.norm(centers[:100] - centers[-100:], axis=1)
    pair_after = np.linalg.norm(c[:100] - c[-100:], axis=1)
    invariant = float(np.max(np.abs(pair_before-pair_after)))
    if invariant > 1e-7:
        raise ValueError('Rigid transform changed internal camera distances')
    with (output/'controls.json.gz').open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
            zipped.write(json.dumps(controls, sort_keys=True, separators=(',', ':')).encode())
    primary = metrics['both_holdout']
    supported = bool(fit.success and primary['before']['n'] >= policy['global_trial']['minimum_primary_holdout_observations']
                     and primary['after']['median_m'] < .9 * primary['before']['median_m']
                     and primary['after']['p90_m'] < .9 * primary['before']['p90_m'])
    transform = dict(translation_east_m=float(fit.x[0]), translation_north_m=float(fit.x[1]),
                     yaw_deg=float(np.degrees(fit.x[2])), pivot_utm_xy=pivot.tolist(), scale=1.,
                     geometry_applied=False, supported_by_primary_holdout=supported,
                     caution='Diagnostic horizontal bearing-line fit only; no corrected products or native bundle adjustment yet.')
    report = dict(site=site, inputs=identities, policy=policy, used_corpus_assets=used_assets,
                  exclusions_and_thinning=counts,
                  main_component_cameras=main_size, native_projection_check=projection_check,
                  retained_by_flight=dict(Counter(r['flight'] for r in controls)),
                  split_counts=dict(Counter(split)), metrics=metrics,
                  metric_definition='Absolute horizontal perpendicular distance from reference-map XY to the refined SfM camera ray. Each control height is free; not full XY position error or surveyed accuracy.',
                  horizontal_transform=transform, maximum_camera_pair_distance_change_m=invariant,
                  controls_sha256=sha(output/'controls.json.gz'), baseline_geometry_unchanged=sha(geometry)==identities['reconstruction_sha256'],
                  height_datum_assumed=False, vertical_constraints_applied=False,
                  next_stage='Review audit and held-out evidence before applying a transform or constrained bundle adjustment.')
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'site': site, 'counts': counts, 'metrics': metrics, 'transform': transform}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'corpus', 'output', 'policy'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--site', required=True,
                        help='Site directory name within the supplied corpus')
    args = parser.parse_args()
    audit(args.run, args.corpus, args.output, args.site, args.policy)

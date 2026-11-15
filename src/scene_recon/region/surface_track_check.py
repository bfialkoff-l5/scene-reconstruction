"""Bounded surface consistency against original photographic tracks, without SCAN.

This is an internal consistency diagnostic, not an independent accuracy test.
Sample identities are frozen from the baseline before reading product geometry.
No image pixels, fitting observations or products are modified.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .scan_bundle import freeze_graph
from .scan_controls import main_component, sha, stats
from .schema import atomic_json
from .surface_check import Surface, load_triangles


def rank(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def select_tracks(graph, coordinates, origin, windows, per_window=40, max_views=8):
    observations = {}
    for name, ids, uv in graph:
        for point, pixel in zip(ids, uv):
            observations.setdefault(str(point), []).append(dict(shot=name, uv=np.asarray(pixel).tolist()))
    selected = []
    used = set()
    for window in windows:
        x0, y0, x1, y1 = window['bounds_utm']
        eligible = []
        for point, views in observations.items():
            if point in used or len(views) < 3:
                continue
            x, y = np.asarray(coordinates[point])[:2] + np.asarray(origin)[:2]
            if x0 <= x <= x1 and y0 <= y <= y1:
                eligible.append(point)
        for point in sorted(eligible, key=rank)[:per_window]:
            views = sorted(observations[point], key=lambda v: rank(point+'|'+v['shot']))[:max_views]
            selected.append(dict(point=point, window=window['name'], views=views,
                                 baseline_xyz=np.asarray(coordinates[point]).tolist()))
            used.add(point)
    return selected


def residuals(shot, xyz, hit, observed_uv):
    if shot.pose.transform(hit)[2] <= 0 or shot.pose.transform(xyz)[2] <= 0:
        return None
    scale = max(shot.camera.width, shot.camera.height)
    projected_point = shot.project(xyz)
    projected_surface = shot.project(hit)
    return dict(track_error_px=float(np.linalg.norm(projected_point-observed_uv)*scale),
                surface_error_px=float(np.linalg.norm(projected_surface-observed_uv)*scale),
                surface_to_track_shift_px=float(np.linalg.norm(projected_surface-projected_point)*scale))


def run(args):
    from opensfm import dataset, io
    root = args.baseline
    data = dataset.DataSet(str(root/'sparse/odm_input/opensfm'))
    baseline = data.load_reconstruction()[0]
    graph, _, _ = freeze_graph(baseline, data.load_tracks_manager(),
                              main_component(root, set(baseline.shots)), data.config)
    transform = root/'deliverables/transform.json'
    origin = np.asarray(json.loads(transform.read_text())['mesh_to_global_utm_translation'])
    windows = json.loads(args.windows.read_text())['windows'][:6]
    sample_path = args.output.parent/'track-sample.json'
    sample = dict(baseline_geometry_sha256=sha(root/'sparse/odm_input/opensfm/reconstruction.json'),
                  windows_sha256=sha(args.windows), per_window=40, max_views=8,
                  selection='SHA256-ranked baseline tracks with >=3 frozen observations; first six fixed geographic windows; no product-dependent selection',
                  tracks=select_tracks(graph, {str(k):v.coordinates for k,v in baseline.points.items()}, origin, windows))
    if sample_path.exists() and json.loads(sample_path.read_text()) != sample:
        raise ValueError('Frozen diagnostic sample changed')
    atomic_json(sample_path, sample)
    spec = json.loads(args.products.read_text())
    results = {}
    for product in spec['products']:
        label = product['id']
        print('Photographic surface consistency', label, flush=True)
        rec = io.reconstructions_from_json(json.loads(Path(product['geometry']).read_text()))[0]
        product_origin = np.asarray(json.loads(Path(product['transform']).read_text())['mesh_to_global_utm_translation'])
        np.testing.assert_allclose(product_origin, origin, atol=1e-6, rtol=0)
        surface = Surface(load_triangles(product['mesh']))
        records = []
        for track in sample['tracks']:
            point = track['point']
            views = track['views']
            reference = rec.shots[views[0]['shot']]
            direction = reference.pose.get_rotation_matrix().T @ reference.camera.pixel_bearing(views[0]['uv'])
            hit = surface.intersect(reference.pose.get_origin(), direction)
            entry = dict(point=point, window=track['window'], reference_shot=views[0]['shot'], hit=hit.tolist() if hit is not None else None, projections=[])
            if hit is not None:
                xyz = rec.points[point].coordinates
                entry['surface_to_landmark_m'] = float(np.linalg.norm(hit-xyz))
                for view in views[1:]:
                    shot = rec.shots[view['shot']]
                    metrics = residuals(shot, xyz, hit, np.asarray(view['uv']))
                    if metrics is not None:
                        # Visibility is diagnostic only; never silently discard
                        # an occlusion or let it change the frozen sample.
                        toward = hit-shot.pose.get_origin()
                        first = surface.intersect(shot.pose.get_origin(), toward/np.linalg.norm(toward))
                        metrics['first_hit_distance_from_target_m'] = float(np.linalg.norm(first-hit)) if first is not None else None
                    entry['projections'].append(dict(shot=view['shot'], metrics=metrics))
            records.append(entry)
        def summarize(rows):
            metrics = [v['metrics'] for row in rows for v in row['projections'] if v['metrics'] is not None]
            def pixel_stats(key):
                return {k.replace('_m', '_px'):v for k,v in stats([v[key] for v in metrics]).items()}
            return dict(tracks=len(rows), missed_reference_rays=sum(row['hit'] is None for row in rows),
                        evaluated_other_views=len(metrics),
                        **{key:pixel_stats(key) for key in ('track_error_px','surface_error_px','surface_to_track_shift_px')})
        results[label] = dict(summary=summarize(records),
            by_window={w['name']:summarize([v for v in records if v['window']==w['name']]) for w in windows},
            geometry_sha256=sha(product['geometry']), mesh_sha256=sha(product['mesh']), records=records)
    atomic_json(args.output, dict(schema='surface-track-consistency-v1', sample_sha256=sha(sample_path),
        source_sha256=sha(Path(__file__)), products=results,
        limitations='Internal consistency of already-used photographic tracks, not held-out/survey accuracy. Ray misses, behind-camera views and visibility discrepancies remain recorded. Surface residuals couple camera poses and generated geometry; compare track residuals alongside them. No fitting or manual point selection.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'products', 'windows', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()

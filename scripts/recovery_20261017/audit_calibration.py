"""Audit saved shared-camera candidates on explicitly frozen baseline cohorts."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from opensfm import dataset, io
from scene_recon.region.native_ba import observation_partition, summary, screen_tile_regressions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cp = json.loads((args.source / 'checkpoint.json').read_text())
    data = dataset.DataSet(cp['dataset_path'])
    base = data.load_reconstruction()[0]
    full = data.load_tracks_manager('tracks-all.csv')
    active = data.load_tracks_manager('tracks-active.csv')
    extractor = json.loads((Path(data.data_path) / 'extractor.json').read_text())['hash']
    with np.load(args.source / 'calibration-tile-membership.npz') as z:
        tiles = {str(k): ','.join(map(str, ij)) for k, ij in zip(z['track_ids'], z['tile_ij'])}
    original = json.loads((args.source / 'calibration-stages.json').read_text())['stages']
    baseline_original = original[0]['evaluation']
    outputs = []
    for label in ['principal_point_and_k1_k2', 'p1_p2_k3_only_if_validated']:
        candidate = data.load_reconstruction(f'candidate-{label}.json')[0]
        old_groups = {'active_fit': [], 'screen_baseline_inliers': []}
        new_groups = {k: [] for k in old_groups}
        before_tiles, after_tiles = {}, {}
        new_behind = []
        shot_regressions, cohort_shot_regressions, uncertain_shots = [], [], []
        counts = {'active_links': 0, 'active_links_behind_after': 0,
                  'baseline_screen_inliers': 0, 'cohort_screen_behind_after': 0,
                  'baseline_screen_inliers_still_under_5px': 0}
        for number, (name, shot) in enumerate(base.shots.items()):
            observations = full.get_shot_observations(name)
            ids = [k for k in observations if k in base.points and k in candidate.points]
            if not ids:
                continue
            other = candidate.shots[name]
            before_xyz = np.array([base.points[k].coordinates for k in ids])
            after_xyz = np.array([candidate.points[k].coordinates for k in ids])
            uv = np.array([observations[k].point for k in ids])
            old_z = shot.pose.transform_many(before_xyz)[:, 2]
            new_z = other.pose.transform_many(after_xyz)[:, 2]
            scale = max(shot.camera.width, shot.camera.height)
            old_error = np.linalg.norm(shot.project_many(before_xyz) - uv, axis=1) * scale
            new_error = np.linalg.norm(other.project_many(after_xyz) - uv, axis=1) * scale
            new_error = np.where(np.isfinite(new_error), new_error, 1e12)
            partitions = [observation_partition(name, observations[k].id, extractor) for k in ids]
            is_screen = np.array([v == 'screen' for v in partitions])
            active_ids = active.get_shot_observations(name)
            is_active = np.array([k in active_ids for k in ids])
            cohort = is_screen & (old_z > 0) & np.isfinite(old_error) & (old_error <= 5.)
            counts['active_links'] += int(is_active.sum())
            counts['active_links_behind_after'] += int((is_active & (new_z <= 0)).sum())
            counts['baseline_screen_inliers'] += int(cohort.sum())
            counts['cohort_screen_behind_after'] += int((cohort & (new_z <= 0)).sum())
            counts['baseline_screen_inliers_still_under_5px'] += int((cohort & (new_z > 0) & (new_error <= 5.)).sum())
            for key, mask in [('active_fit', is_active), ('screen_baseline_inliers', cohort)]:
                old_groups[key].append(old_error[mask])
                new_groups[key].append(new_error[mask])
            old_screen, new_screen = summary(old_error[is_screen]), summary(new_error[is_screen])
            old_cohort, new_cohort = summary(old_error[cohort]), summary(new_error[cohort])
            def regressed(a, b):
                return a['count'] >= 30 and b['median_raw_px'] > max(a['median_raw_px'] * 1.1, a['median_raw_px'] + .25)
            if regressed(old_screen, new_screen):
                shot_regressions.append({'name': name, 'all_before': old_screen, 'all_after': new_screen,
                                         'cohort_before': old_cohort, 'cohort_after': new_cohort})
            if regressed(old_cohort, new_cohort):
                cohort_shot_regressions.append({'name': name, 'before': old_cohort, 'after': new_cohort})
            if old_cohort['count'] < 30:
                uncertain_shots.append({'name': name, 'baseline_cohort_count': old_cohort['count']})
            for i in np.flatnonzero(cohort):
                tile = tiles.get(ids[i])
                if tile is not None:
                    before_tiles.setdefault(tile, []).append(float(old_error[i]))
                    after_tiles.setdefault(tile, []).append(float(new_error[i]))
            for i in np.flatnonzero((new_z <= 0) & (old_z > 0)):
                new_behind.append({'name': name, 'track': ids[i], 'feature_id': observations[ids[i]].id,
                    'partition': partitions[i], 'native_active_fit_edge': bool(is_active[i]),
                    'baseline_screen_inlier': bool(cohort[i]), 'before_error_px': float(old_error[i]),
                    'after_error_px': float(new_error[i]), 'before_depth_m': float(old_z[i]),
                    'after_depth_m': float(new_z[i])})
            if number % 300 == 0:
                print(label, number, 'shots audited', flush=True)
        bt = {k: {'screen': summary(v)} for k, v in before_tiles.items()}
        at = {k: {'screen': summary(v)} for k, v in after_tiles.items()}
        tile_regressions = screen_tile_regressions(bt, at, 30)
        source_record = next(v for v in original if v['stage'] == label)
        result = {'candidate': label, 'original_reasons': source_record['reasons'],
            'physical': source_record['physical'], 'original_screen': source_record['evaluation']['partitions']['screen'],
            'original_baseline_screen': baseline_original['partitions']['screen'], 'counts': counts,
            'cohorts': {k: {'before': summary(np.concatenate(old_groups[k])),
                            'after': summary(np.concatenate(new_groups[k]))} for k in old_groups},
            'raw_shot_guard_regressions': shot_regressions,
            'frozen_inlier_shot_guard_regressions': cohort_shot_regressions,
            'frozen_inlier_tile_guard_regressions': tile_regressions,
            'shots_with_fewer_than_30_baseline_screen_inliers': uncertain_shots,
            'new_behind_edges': new_behind,
            'policy': 'Baseline-positive <=5 raw-pixel SCREEN cohort frozen before candidate comparison. Original full putative population retained as a separate diagnostic. AUDIT not used by this decision audit.',
            'time_unix': time.time(), 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        (args.output / f'{label}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        outputs.append({k: v for k, v in result.items() if k not in ['new_behind_edges', 'shots_with_fewer_than_30_baseline_screen_inliers']})
        del candidate
    (args.output / 'summary.json').write_text(json.dumps(outputs, indent=2, allow_nan=False) + '\n')
    print('Calibration candidate audit complete', flush=True)


if __name__ == '__main__':
    main()

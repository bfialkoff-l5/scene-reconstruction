"""FIT-only well-conditioned calibration trial; preserve original checkpoints."""
import json
from pathlib import Path
import shutil
import time

import numpy as np
from opensfm import dataset, pymap
from scene_recon.region import sfm
from scene_recon.region.native_ba import active_tracks, camera_valid, evaluate, global_bundle, observation_partition, screen_tile_regressions
from scene_recon.region.schema import atomic_json

SOURCE = Path('/opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v2-20261016')
RUN = Path('/opt/dlami/nvme/eitan_recon/recovery-20261017/calibrated-run')


def main():
    RUN.mkdir(exist_ok=True)
    cp = json.loads((SOURCE / 'sparse/growth-1/checkpoint.json').read_text())
    mission = json.loads((SOURCE / 'mission.json').read_text())['mission']
    mission['execution']['threads'] = 8
    rows = json.loads((SOURCE / 'accepted-rows.json').read_text())
    for name in ['aoi.json', 'world.json']:
        shutil.copy2(SOURCE / name, RUN / name)
    atomic_json(RUN / 'experiment.json', {'source_run': str(SOURCE), 'fit_only_calibration': True,
        'shared_camera': True, 'fit_landmark_policy': '>=2 positive <=5px native-active FIT observations; median <=3px; supported ray angle >=2deg',
        'gauge_policy': 'shot with most retained FIT links; independent of held-out observations',
        'validation': 'Frozen positive <=5px baseline SCREEN on retained FIT-conditioned landmarks; original putative population reported separately',
        'terrain_used_for_optimization_or_camera_choice': False, 'audit_used_for_camera_choice': False})
    old = dataset.DataSet(cp['dataset_path'])
    rec = old.load_reconstruction()[0]
    full = old.load_tracks_manager('tracks-all.csv')
    graph = old.load_tracks_manager('tracks-active.csv')
    extractor = json.loads((Path(old.data_path) / 'extractor.json').read_text())['hash']
    clean = pymap.TracksManager()
    centers = {n: s.pose.get_origin() for n, s in rec.shots.items()}
    filtered = {}
    # Build calibration eligibility from FIT only, before examining SCREEN.
    for number, name in enumerate(graph.get_shot_ids()):
        shot = rec.shots[name]; obs = graph.get_shot_observations(name)
        ids = [k for k in obs if k in rec.points]
        X = np.array([rec.points[k].coordinates for k in ids]); uv = np.array([obs[k].point for k in ids])
        err = np.linalg.norm(shot.project_many(X)-uv, axis=1) * max(shot.camera.width, shot.camera.height)
        front = shot.pose.transform_many(X)[:, 2] > 0
        for i in np.flatnonzero(front & np.isfinite(err) & (err <= 5)):
            filtered.setdefault(ids[i], []).append((name, obs[ids[i]], float(err[i])))
    retained = []
    for tid, values in filtered.items():
        if len(values) < 2 or np.median([v[2] for v in values]) > 3:
            continue
        X = np.asarray(rec.points[tid].coordinates)
        rays = np.array([X-centers[v[0]] for v in values]); rays /= np.linalg.norm(rays, axis=1)[:, None]
        far = np.argmin(rays @ rays[0]); far2 = np.argmin(rays @ rays[far])
        angle = np.degrees(np.arccos(np.clip(rays[far] @ rays[far2], -1, 1)))
        if angle < 2:
            continue
        retained.append(tid)
        for name, obs, error in values:
            clean.add_observation(name, tid, obs)
    retained_set = set(retained)
    for tid in list(rec.points):
        if tid not in retained_set:
            rec.remove_point(tid)
    del filtered
    rec._region_active_tracks = clean
    counts = {n: len(clean.get_shot_observations(n)) for n in rec.shots}
    assert min(counts.values()) >= 35, 'Calibration pooling leaves an unsupported shot'
    origin = max(counts, key=counts.get)
    atomic_json(RUN / 'fit-conditioning.json', {'retained_points': len(retained),
        'source_points': cp['metrics']['points'], 'min_links_per_shot': min(counts.values()),
        'gauge_origin': origin, 'gauge_origin_fit_links': counts[origin], 'registered_cameras': len(rec.shots)})
    print('FIT pool', len(retained), 'points; minimum', min(counts.values()), 'links per shot', flush=True)
    # Freeze independent validation observations now, without candidate-dependent pruning.
    validation = pymap.TracksManager()
    for name, shot in rec.shots.items():
        obs = full.get_shot_observations(name)
        ids = [k for k in obs if k in rec.points and observation_partition(name, obs[k].id, extractor) == 'screen']
        if not ids:
            continue
        X = np.array([rec.points[k].coordinates for k in ids]); uv = np.array([obs[k].point for k in ids])
        err = np.linalg.norm(shot.project_many(X)-uv, axis=1) * max(shot.camera.width, shot.camera.height)
        front = shot.pose.transform_many(X)[:, 2] > 0
        for i in np.flatnonzero(front & np.isfinite(err) & (err <= 5)):
            validation.add_observation(name, ids[i], obs[ids[i]])
    tiles = sfm.fixed_tiles(rec)
    baseline = evaluate(rec, validation, extractor, tiles=tiles)
    transform = sfm._native_to_export(old.load_reference(), cp['world_frame'], rec)
    priors = sfm._priors(rows, old, cp['world_frame'], transform, mission)
    seed = sfm._camera(rows[0])
    results = []
    selected = None
    for label, names in [('fixed_camera_control', []), ('shared_full_brown', ['focal','cx','cy','k1','k2','p1','p2','k3'])]:
        candidate = sfm._clone(rec)
        print('Optimizing', label, flush=True)
        report = global_bundle(candidate, clean, seed, names, threads=8, priors=priors,
                               iterations=80, gauge_origin=origin)
        after = evaluate(candidate, validation, extractor, tiles=tiles)
        physical = camera_valid(next(iter(candidate.cameras.values())), seed, mission)
        fit_after = evaluate(candidate, clean, extractor, tiles=tiles)
        regressing_tiles = screen_tile_regressions(baseline['by_tile'], after['by_tile'], 30)
        regressing_shots = []
        for n, old_values in baseline['by_shot'].items():
            a, b = old_values['screen'], after['by_shot'][n]['screen']
            if a['count'] >= 30 and b['median_raw_px'] > max(a['median_raw_px']*1.1, a['median_raw_px']+.25):
                regressing_shots.append(n)
        a, b = baseline['partitions']['screen'], after['partitions']['screen']
        reasons = list(physical['reasons'])
        if fit_after['behind_camera_observations'] or after['behind_camera_observations']:
            reasons.append('positive_depth_failure_on_conditioned_fit_or_screen')
        if regressing_tiles: reasons.append('spatial_tile_regression')
        if regressing_shots: reasons.append('shot_regression')
        if b['count'] != a['count']: reasons.append('frozen_population_changed')
        if b['median_raw_px'] >= a['median_raw_px'] or b['p90_raw_px'] >= a['p90_raw_px']:
            reasons.append('no_joint_median_and_p90_gain')
        result = {'stage': label, 'accepted': not reasons, 'reasons': reasons, 'bundle': report,
            'physical': physical, 'screen_before': a, 'screen_after': b,
            'fit_after': fit_after['partitions']['fit'], 'fit_behind': fit_after['behind_camera_observations'],
            'screen_behind': after['behind_camera_observations'], 'regressing_tiles': regressing_tiles,
            'regressing_shots': regressing_shots, 'audit_used_for_selection': False}
        atomic_json(RUN / f'{label}-review.json', result)
        old_obj = sfm.io.reconstruction_to_json(candidate)
        atomic_json(RUN / f'{label}-native.json', [old_obj])
        results.append(result)
        print(label, 'accepted', result['accepted'], reasons, 'screen', b, flush=True)
        if label == 'shared_full_brown' and result['accepted']:
            selected = candidate
    atomic_json(RUN / 'calibration-comparison.json', results)
    if selected is None:
        raise RuntimeError('Conditioned calibration did not pass; baseline render remains available')
    path = RUN / 'sparse' / 'reviewed-calibration'; path.mkdir(parents=True, exist_ok=True)
    data, _, _ = sfm._prepare(path/'dataset', rows, mission, cp['world_frame'])
    data.save_tracks_manager(full, 'tracks-all.csv'); data.save_tracks_manager(clean)
    rejected = sfm._load_rejected(Path(cp['observation_graph']['rejected_edges_path']))
    sfm._save_edge_state(path, data, selected, rejected, extractor)
    np.savez_compressed(path/'calibration-tile-membership.npz', track_ids=np.array(list(tiles)), tile_ij=np.array(list(tiles.values())))
    checkpoint = sfm._save_checkpoint(RUN, path, data, selected, full, clean, extractor, rows, mission,
        cp['world_frame'], cp['metrics']['split'], {'components':1,'source_checkpoint':str(cp['checkpoint_dir']),
        'recovery_review':True}, results)
    atomic_json(RUN/'accepted-calibration-checkpoint.json', checkpoint)
    atomic_json(RUN/'mission-config.json', mission)
    atomic_json(RUN/'rows.json', rows)
    print('Reviewed calibration checkpoint saved', flush=True)
    final = sfm.final_refit(RUN, checkpoint, rows, mission)
    atomic_json(RUN/'final-checkpoint.json', final)
    print('Calibrated all-observation refit complete', flush=True)


if __name__ == '__main__':
    main()

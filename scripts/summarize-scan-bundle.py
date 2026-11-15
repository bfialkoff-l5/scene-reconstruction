#!/usr/bin/env python3
"""Summarize paired experimental arms without changing their results."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scene_recon.region.solver_report import solver_status


def geometry(baseline, candidate):
    original, trial = (json.loads(p.read_text())[0] for p in (baseline, candidate))
    names = sorted(original['shots'])
    if set(names) != set(trial['shots']) or original['cameras'] != trial['cameras']:
        raise ValueError('Registered images or calibration changed')
    def centers(rec):
        return np.array([-cv2.Rodrigues(np.array(rec['shots'][n]['rotation']))[0].T
                         @ np.array(rec['shots'][n]['translation']) for n in names])
    x, y = centers(original), centers(trial)
    xc, yc = x-x.mean(0), y-y.mean(0)
    u, singular, vt = np.linalg.svd(yc.T @ xc)
    rotation = u @ vt
    scale = singular.sum() / np.sum(xc*xc)
    if np.linalg.det(rotation) <= 0:
        raise ValueError('Reflection in geometry comparison')
    residual = np.linalg.norm(yc-scale*xc @ rotation.T, axis=1)
    dz = y[:,2]-x[:,2]
    return dict(scale=float(scale), tilt_deg=float(np.degrees(np.arccos(np.clip(rotation[2,2],-1,1)))),
                z_shift_median_m=float(np.median(dz)), z_shift_p10_m=float(np.percentile(dz,10)),
                z_shift_p90_m=float(np.percentile(dz,90)),
                camera_residual_after_similarity_p90_m=float(np.percentile(residual,90)),
                registered_images_unchanged=True, camera_parameters_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('site_directory',type=Path)
    parser.add_argument('baseline_run',type=Path)
    args = parser.parse_args()
    results = {mode:json.loads((args.site_directory/mode/'result.json').read_text())
               for mode in ('image-only','scan-xy')}
    control, scan = results['image-only'], results['scan-xy']
    if control['graph'] != scan['graph'] or control['inputs']['baseline_sha256'] != scan['inputs']['baseline_sha256']:
        raise ValueError('Arms have different inputs or observation populations')
    comparisons = {}
    for mode,result in results.items():
        comparisons[mode] = dict(image=result['after_image'], scan=result['after_scan'],
            geometry=geometry(args.baseline_run/'sparse/odm_input/opensfm/reconstruction.json',
                              args.site_directory/mode/'reconstruction.json'))
    heldout_improves = {}
    for flight, metric in scan['after_scan']['heldout_by_flight'].items():
        old = control['after_scan']['heldout_by_flight'][flight]
        heldout_improves[flight] = metric['median_m'] < old['median_m'] and metric['p90_m'] < old['p90_m']
    b = control['after_scan']['splits']['both_holdout']
    a = scan['after_scan']['splits']['both_holdout']
    convergence = {mode: solver_status((args.site_directory/mode/'ceres-report.txt').read_text())
                   for mode in results}
    checks = dict(both_arms_converged=all(s['converged'] for s in convergence.values()),
        both_holdout_median_improves=a['median_m'] < b['median_m'],
        both_holdout_p90_improves=a['p90_m'] < b['p90_m'],
        all_flight_heldout_median_and_p90_improve=all(heldout_improves.values()),
        image_mean_within_5_percent_of_control=scan['after_image']['mean_px'] <= 1.05*control['after_image']['mean_px'],
        image_p90_within_5_percent_of_control=scan['after_image']['p90_px'] <= 1.05*control['after_image']['p90_px'],
        all_scan_rays_forward=scan['after_scan']['forward_fraction']==1.,
        scale_change_below_2_percent=abs(comparisons['scan-xy']['geometry']['scale']-1) < .02,
        baselines_unchanged=control['baseline_unchanged'] and scan['baseline_unchanged'])
    output = dict(schema='scan-bundle-comparison-v2', arms=comparisons, solver=convergence,
        original_baseline=dict(image=scan['baseline_image'],scan=scan['baseline_scan']),
        rigid_xy_seed=scan['seed_scan'], screening_checks=checks,
        per_flight_checks=heldout_improves, numerical_screen_passed=all(checks.values()),
        screening_status='Exploratory diagnostics, not preregistered acceptance criteria; visual and height review required before promotion.',
        vertical='No SCAN altitude observations. BA can change camera/point heights and global tilt through image geometry and horizontal constraints. Absolute heights remain unverified.',
        metric_definition=scan['metric_definition'],
        observation_graph_note=scan['graph']['membership'],
        production_baseline_promoted=False)
    path=args.site_directory/'comparison.json'
    path.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()

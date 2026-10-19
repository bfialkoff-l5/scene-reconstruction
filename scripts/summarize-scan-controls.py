"""Read-only physical-ray and per-flight checks of completed control audits."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scene_recon.region.scan_controls import perpendicular_residual, stats, transform_rays


def summarize(root):
    report = json.loads((root/'audit.json').read_text())
    with gzip.open(root/'controls.json.gz', 'rt') as stream:
        controls = json.load(stream)
    centers = np.array([r['center_utm'] for r in controls])
    directions = np.array([r['direction_utm'] for r in controls])
    xy = np.array([r['world_xyz'][:2] for r in controls])
    transform = report['horizontal_transform']
    corrected_c, corrected_d = transform_rays(
        [transform['translation_east_m'], transform['translation_north_m'],
         np.radians(transform['yaw_deg'])], centers, directions, np.array(transform['pivot_utm_xy']))
    before = perpendicular_residual(xy, centers, directions)
    after = perpendicular_residual(xy, corrected_c, corrected_d)
    def forward(c, d):
        return np.sum((xy-c[:, :2])*d[:, :2], axis=1) > 0
    flight_metrics = {}
    for flight in sorted({r['flight'] for r in controls}):
        mask = np.array([r['flight'] == flight and r['split'] == 'both_holdout' for r in controls])
        flight_metrics[flight] = {'before': stats(before[mask]), 'after': stats(after[mask])}
    return dict(site=report['site'], native_projection_check=report['native_projection_check'],
                selected_controls=len(controls), main_component_cameras=report['main_component_cameras'],
                forward_ray_fraction_before=float(forward(centers, directions).mean()),
                forward_ray_fraction_after=float(forward(corrected_c, corrected_d).mean()),
                holdout_geographic_cells={split: len({tuple(r['geographic_cell']) for r in controls if r['split'] == split})
                                         for split in ('train', 'geographic_holdout', 'capture_holdout', 'both_holdout')},
                primary_holdout_by_flight=flight_metrics,
                control_prior_covariance_m2=np.diag([report['policy']['sigma_xy_m']**2,
                                                     report['policy']['sigma_xy_m']**2,
                                                     report['policy']['sigma_z_m']**2]).tolist(),
                vertical_prior_enabled=report['policy']['vertical_prior_enabled'],
                caveat='This audit uses no Z constraint. Covariance is the declared trial setting, not measured accuracy.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps({site: summarize(args.root/site) for site in ('eitan', 'bislah')}, indent=2))

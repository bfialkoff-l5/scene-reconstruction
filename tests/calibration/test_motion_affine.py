from __future__ import annotations

import numpy as np

from scene_recon.calibration.motion_timeline import MotionTimelineParams, fit_affine_flow_metrics
from scene_recon.calibration.motion_windows import _affine_diversity
from scene_recon.calibration.motion_timeline import MotionInterval


def _synthetic_flow(
    width: int,
    height: int,
    *,
    tx: float,
    ty: float,
    rotation_deg: float = 0.0,
) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width]
    xn = (xs.astype(np.float64) - (width - 1) * 0.5) / max(width * 0.5, 1.0)
    yn = (ys.astype(np.float64) - (height - 1) * 0.5) / max(height * 0.5, 1.0)
    theta = np.deg2rad(rotation_deg)
    a = np.cos(theta)
    b = -np.sin(theta)
    c = np.sin(theta)
    d = np.cos(theta)
    u = a * xn + b * yn + tx / max(width * 0.5, 1.0)
    v = c * xn + d * yn + ty / max(height * 0.5, 1.0)
    return np.stack([u, v], axis=-1)


def test_irls_resists_flow_outliers() -> None:
    params = MotionTimelineParams(flow_grid_stride=4, irls_iterations=6)
    clean_flow = _synthetic_flow(96, 72, tx=3.0, ty=-2.0, rotation_deg=4.0)
    flow = clean_flow.copy()
    flow[10:14, 10:14, 0] += 40.0
    flow[10:14, 10:14, 1] -= 35.0
    robust = fit_affine_flow_metrics(flow, params=params)
    clean = fit_affine_flow_metrics(clean_flow, params=params)
    naive = fit_affine_flow_metrics(flow, params=MotionTimelineParams(flow_grid_stride=4, irls_iterations=1))
    assert abs(robust[1] - clean[1]) < abs(naive[1] - clean[1])
    assert abs(robust[2] - clean[2]) < abs(naive[2] - clean[2])


def test_affine_diversity_not_saturated_for_small_variation() -> None:
    intervals = [
        MotionInterval(
            interval_index=index,
            start_frame=index,
            end_frame=index + 1,
            start_time_s=float(index),
            end_time_s=float(index + 1),
            flow_rms=1.0,
            affine_tx=1.0 + index * 0.02,
            affine_ty=0.5 + index * 0.01,
            rotation_deg=0.2 + index * 0.05,
            divergence=0.1 + index * 0.01,
            shear=0.0,
            residual_flow_rms=0.1,
            spatial_coverage_frac=0.8,
            flow_reliability=0.7,
        )
        for index in range(8)
    ]
    diversity = _affine_diversity(intervals)
    assert 0.01 < diversity < 1.0

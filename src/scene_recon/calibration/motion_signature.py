from __future__ import annotations

from typing import Sequence

import numpy as np

# Shared scales for tx/ty (px), rotation (deg), divergence (dimensionless).
MOTION_SIGNATURE_SCALE = np.array([5.0, 5.0, 3.0, 0.5], dtype=np.float64)


def scaled_signature_distance(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    diffs = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    return float(np.linalg.norm(diffs / MOTION_SIGNATURE_SCALE))


def mean_min_signature_separation(
    signatures: Sequence[tuple[float, float, float, float]],
) -> float:
    if len(signatures) < 2:
        return 0.0
    mins: list[float] = []
    for index, signature in enumerate(signatures):
        others = [
            scaled_signature_distance(signature, other)
            for other_index, other in enumerate(signatures)
            if other_index != index
        ]
        mins.append(min(others))
    return float(np.mean(mins))


def temporal_spread_diagnostics(
    midpoints_s: Sequence[float],
    *,
    video_duration_s: float,
) -> dict[str, float]:
    if not midpoints_s:
        return {
            "temporal_span_s": 0.0,
            "temporal_span_frac": 0.0,
            "largest_gap_frac": 0.0,
            "late_cluster_fraction": 0.0,
        }
    sorted_midpoints = sorted(midpoints_s)
    span = sorted_midpoints[-1] - sorted_midpoints[0]
    duration = max(video_duration_s, 1e-6)
    gaps = [
        sorted_midpoints[index + 1] - sorted_midpoints[index]
        for index in range(len(sorted_midpoints) - 1)
    ]
    largest_gap = max(gaps) if gaps else 0.0
    late_threshold = sorted_midpoints[0] + 0.8 * span if span > 0 else sorted_midpoints[0]
    late_count = sum(1 for midpoint in sorted_midpoints if midpoint >= late_threshold)
    return {
        "temporal_span_s": float(span),
        "temporal_span_frac": float(span / duration),
        "largest_gap_frac": float(largest_gap / max(span, 1e-6)),
        "late_cluster_fraction": float(late_count / len(sorted_midpoints)),
    }

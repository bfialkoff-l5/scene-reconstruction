from __future__ import annotations

import random

import pytest

from scene_recon.calibration.pair_geometry import (
    PairEdge,
    direction_diversity_deg,
    rotation_axis_diversity_deg,
    selected_pair_motion_diversity,
    translation_direction_diversity_deg,
)


def _synthetic_edge(
    *,
    frame_a: int = 0,
    frame_b: int = 1,
    trans: tuple[float, float, float],
    rotvec: tuple[float, float, float],
    confidence: float = 0.9,
) -> PairEdge:
    return PairEdge(
        frame_a=frame_a,
        frame_b=frame_b,
        time_delta_s=0.1,
        raw_match_count=50,
        symmetric_match_count=40,
        spatial_bins_covered=8,
        f_inliers=30,
        f_median_error=0.1,
        h_inliers=28,
        h_median_error=0.2,
        median_normalized_displacement=0.01,
        parallax_proxy=0.02,
        rotation_deg=1.0,
        approx_rotvec_x=rotvec[0],
        approx_rotvec_y=rotvec[1],
        approx_rotvec_z=rotvec[2],
        approx_trans_dir_x=trans[0],
        approx_trans_dir_y=trans[1],
        approx_trans_dir_z=trans[2],
        approx_motion_confidence=confidence,
        inlier_edge_coverage_frac=0.4,
        inlier_corner_coverage_frac=0.2,
        inlier_radial_coverage_frac=0.6,
        motion_degenerate=False,
        homography_ratio=0.9,
        pair_weight=1.0,
        accepted=True,
        near_duplicate=False,
        homography_dominant=False,
        ambiguous_texture=False,
    )


def _collinear_edges(
    count: int,
    *,
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0),
    confidence: float = 0.9,
) -> tuple[PairEdge, ...]:
    return tuple(
        _synthetic_edge(
            frame_a=index,
            frame_b=index + 1000,
            trans=direction,
            rotvec=(0.1, 0.0, 0.0),
            confidence=confidence,
        )
        for index in range(count)
    )


def _selected_frames(*edges: PairEdge) -> set[int]:
    frames: set[int] = set()
    for edge in edges:
        frames.add(edge.frame_a)
        frames.add(edge.frame_b)
    return frames


def test_all_collinear_population_is_near_zero() -> None:
    edges = _collinear_edges(12)
    selected = _selected_frames(*edges)
    assert translation_direction_diversity_deg(edges, selected) == pytest.approx(0.0, abs=0.5)
    assert rotation_axis_diversity_deg(edges, selected) == pytest.approx(0.0, abs=0.5)


def test_two_balanced_orthogonal_direction_groups_are_high() -> None:
    x_group = _collinear_edges(4, direction=(1.0, 0.0, 0.0))
    y_group = tuple(
        _synthetic_edge(
            frame_a=100 + index,
            frame_b=200 + index,
            trans=(0.0, 1.0, 0.0),
            rotvec=(0.0, 0.5, 0.0),
        )
        for index in range(4)
    )
    edges = x_group + y_group
    selected = _selected_frames(*edges)
    translation = translation_direction_diversity_deg(edges, selected)
    rotation = rotation_axis_diversity_deg(edges, selected)
    assert translation > 45.0
    assert rotation > 45.0


def test_mostly_collinear_plus_one_orthogonal_outlier_stays_low() -> None:
    collinear = _collinear_edges(12)
    outlier = _synthetic_edge(
        frame_a=5000,
        frame_b=5001,
        trans=(0.0, 1.0, 0.0),
        rotvec=(0.0, 0.5, 0.0),
        confidence=0.95,
    )
    edges = collinear + (outlier,)
    selected = _selected_frames(*edges)
    translation = translation_direction_diversity_deg(edges, selected)
    rotation = rotation_axis_diversity_deg(edges, selected)
    assert translation < 10.0
    assert rotation < 10.0


def test_low_confidence_outliers_are_excluded() -> None:
    collinear = _collinear_edges(6)
    low_conf_outlier = _synthetic_edge(
        frame_a=9000,
        frame_b=9001,
        trans=(0.0, 1.0, 0.0),
        rotvec=(0.0, 0.5, 0.0),
        confidence=0.1,
    )
    edges = collinear + (low_conf_outlier,)
    selected = _selected_frames(*edges)
    assert translation_direction_diversity_deg(edges, selected) == pytest.approx(0.0, abs=0.5)
    assert rotation_axis_diversity_deg(edges, selected) == pytest.approx(0.0, abs=0.5)


def test_direction_diversity_is_permutation_invariant() -> None:
    collinear = _collinear_edges(4, direction=(1.0, 0.0, 0.0))
    spread = tuple(
        _synthetic_edge(
            frame_a=200 + index,
            frame_b=300 + index,
            trans=(0.0, 0.0, 1.0),
            rotvec=(0.0, 0.0, 0.5),
        )
        for index in range(4)
    )
    edges = list(collinear + spread)
    selected = _selected_frames(*edges)
    baseline = translation_direction_diversity_deg(tuple(edges), selected)
    shuffled = list(edges)
    random.Random(0).shuffle(shuffled)
    assert translation_direction_diversity_deg(tuple(shuffled), selected) == pytest.approx(
        baseline,
        abs=1e-9,
    )


def test_two_orthogonal_directions_reach_ninety_degrees() -> None:
    edges = (
        _synthetic_edge(trans=(1.0, 0.0, 0.0), rotvec=(0.5, 0.0, 0.0)),
        _synthetic_edge(frame_a=2, frame_b=3, trans=(0.0, 1.0, 0.0), rotvec=(0.0, 0.5, 0.0)),
    )
    selected = _selected_frames(*edges)
    assert translation_direction_diversity_deg(edges, selected) == pytest.approx(90.0, abs=1.0)
    assert rotation_axis_diversity_deg(edges, selected) == pytest.approx(90.0, abs=1.0)


def test_collinear_and_antipodal_translation_directions_are_low() -> None:
    collinear = (
        _synthetic_edge(trans=(1.0, 0.0, 0.0), rotvec=(0.1, 0.0, 0.0)),
        _synthetic_edge(trans=(1.0, 0.0, 0.0), rotvec=(0.1, 0.0, 0.0)),
    )
    antipodal = (
        _synthetic_edge(trans=(1.0, 0.0, 0.0), rotvec=(0.1, 0.0, 0.0)),
        _synthetic_edge(trans=(-1.0, 0.0, 0.0), rotvec=(0.1, 0.0, 0.0)),
    )
    selected = {0, 1}
    assert translation_direction_diversity_deg(collinear, selected) == pytest.approx(0.0, abs=0.1)
    assert translation_direction_diversity_deg(antipodal, selected) == pytest.approx(0.0, abs=0.1)


def test_motion_diversity_returns_zero_with_insufficient_confident_vectors() -> None:
    edges = (
        _synthetic_edge(trans=(1.0, 0.0, 0.0), rotvec=(0.5, 0.0, 0.0), confidence=0.1),
        _synthetic_edge(trans=(0.0, 1.0, 0.0), rotvec=(0.0, 0.5, 0.0), confidence=0.1),
    )
    metrics = selected_pair_motion_diversity(edges, {0, 1})
    assert metrics.rotation_axis_diversity_deg == 0.0
    assert metrics.translation_direction_diversity_deg == 0.0


def test_insufficient_samples_return_zero() -> None:
    import numpy as np

    assert direction_diversity_deg([]) == 0.0
    assert direction_diversity_deg([(np.array([1.0, 0.0, 0.0]), 0.9)]) == 0.0

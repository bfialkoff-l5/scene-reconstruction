from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scene_recon.calibration.geometry_candidates import graph_largest_component_fraction
from scene_recon.calibration.health import HealthThresholds
from scene_recon.calibration.pair_geometry import PairEdge
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.selector import SelectionParams, select_keyframes
from tests.calibration.test_pair_geometry import (
    SYNTHETIC_HEALTH_THRESHOLDS,
    SYNTHETIC_SELECTION_PARAMS,
    run_scan_and_pairs,
)


def test_deterministic_selection_under_fixed_configuration(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=640, height=480, frame_count=50)
    scan, pairs = run_scan_and_pairs(video)
    first = select_keyframes(
        scan.frames,
        pairs,
        params=SYNTHETIC_SELECTION_PARAMS,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    second = select_keyframes(
        scan.frames,
        pairs,
        params=SYNTHETIC_SELECTION_PARAMS,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    assert first.selected_frames == second.selected_frames
    assert first.selection_order == second.selection_order
    assert first.selected_variant == second.selected_variant


def test_selection_picks_connected_variant(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=640, height=480, frame_count=60)
    scan, pairs = run_scan_and_pairs(video)
    params = SelectionParams(frame_variants=(12, 18, 24), fallback_variant=24)
    result = select_keyframes(
        scan.frames,
        pairs,
        params=params,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    selected_set = set(result.selected_frames)
    fraction = graph_largest_component_fraction(selected_set, pairs.edges)
    assert fraction == 1.0
    assert result.selected_variant in params.frame_variants + (params.fallback_variant,)
    assert len(result.selected_frames) == result.selected_variant


def test_selection_gracefully_smaller_for_short_clips(tmp_path: Path) -> None:
    video = tmp_path / "short.mp4"
    write_translation_video(video, width=640, height=480, frame_count=12)
    scan, pairs = run_scan_and_pairs(video)
    params = SelectionParams(frame_variants=(20, 30, 55), fallback_variant=55)
    result = select_keyframes(
        scan.frames,
        pairs,
        params=params,
        health_thresholds=HealthThresholds(
            min_accepted_scan_frames=8,
            min_accepted_edges=4,
            min_graph_component_fraction=0.6,
            min_median_parallax=0.001,
            min_selected_frames=5,
        ),
        enforce_health=True,
        variant_min_selected=5,
    )
    assert len(result.selected_frames) <= len([frame for frame in scan.frames if frame.accepted])


def test_near_duplicate_frames_are_suppressed(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=640, height=480, frame_count=50)
    scan, pairs = run_scan_and_pairs(video)
    params = SelectionParams(frame_variants=(15, 20, 25), fallback_variant=25)
    result = select_keyframes(
        scan.frames,
        pairs,
        params=params,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
        variant_min_selected=8,
    )
    selected = set(result.selected_frames)
    near_dup_pairs = 0
    pair_count = 0
    for edge in pairs.edges:
        if not edge.accepted:
            continue
        if edge.frame_a in selected and edge.frame_b in selected:
            pair_count += 1
            if edge.near_duplicate:
                near_dup_pairs += 1
    if pair_count:
        assert near_dup_pairs / pair_count <= 0.35


def test_variant_pick_evaluates_all_configured_variants(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=640, height=480, frame_count=60)
    scan, pairs = run_scan_and_pairs(video)
    params = SelectionParams(frame_variants=(20, 30, 55), fallback_variant=55)
    result = select_keyframes(
        scan.frames,
        pairs,
        params=params,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    assert len(result.variant_candidates) == 3
    assert {candidate.variant for candidate in result.variant_candidates} == {20, 30, 55}
    assert all(
        candidate.median_temporal_gap_s >= 0.0
        and 0.0 <= candidate.fraction_temporal_gaps_under_0_2s <= 1.0
        for candidate in result.variant_candidates
    )
    if result.selected_variant == 20:
        assert result.selection_tier == "compact"
    assert len(result.baseline_order) >= len(result.selected_frames)
    assert result.selected_frames == result.baseline_order[: result.selected_variant]


def test_variant_fallback_records_tier(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=640, height=480, frame_count=50)
    scan, pairs = run_scan_and_pairs(video)
    result = select_keyframes(
        scan.frames,
        pairs,
        params=SelectionParams(frame_variants=(20, 30, 55)),
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    assert result.selection_tier
    assert len(result.variant_candidates) == 3
    assert {candidate.variant for candidate in result.variant_candidates} == {20, 30, 55}
    assert result.selected_variant in {candidate.variant for candidate in result.variant_candidates} or result.selected_variant == 55


def test_temporal_gap_metrics_use_chronological_order() -> None:
    from scene_recon.calibration.selector import _temporal_gap_metrics

    frame_times = {
        100: 0.0,
        200: 1.0,
        150: 2.0,
        250: 3.0,
        120: 4.0,
    }
    greedy_order = [100, 250, 150, 200, 120]

    median_gap, _ = _temporal_gap_metrics(greedy_order, frame_times)
    assert median_gap == pytest.approx(1.0, abs=0.01)

    greedy_gaps = [
        abs(frame_times[greedy_order[index]] - frame_times[greedy_order[index - 1]])
        for index in range(1, len(greedy_order))
    ]
    assert float(np.median(greedy_gaps)) >= 2.0
    assert median_gap < float(np.median(greedy_gaps))

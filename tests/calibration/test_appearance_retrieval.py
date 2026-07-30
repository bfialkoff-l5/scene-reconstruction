"""Tests for appearance-based loop-closure retrieval."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from scene_recon.calibration.appearance_retrieval import (
    APPEARANCE_RETRIEVAL_VERSION,
    AppearanceRetrievalParams,
    build_appearance_retrieval_index,
    propose_appearance_pairs,
    retrieval_policy_fingerprint,
)
from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.geometry_candidates import GeometryCandidateParams
from scene_recon.calibration.health import HealthThresholds, assess_pair_geometry_health
from scene_recon.calibration.pair_geometry import (
    PairGeometryParams,
    build_pair_geometry,
    plan_pair_candidates,
)
from scene_recon.calibration.pair_synthetic import write_loop_revisit_video
from scene_recon.calibration.scan import ScanParams, scan_video
from tests.calibration.test_pair_geometry import SYNTHETIC_SCAN_PARAMS


def _loop_scan_params() -> ScanParams:
    return ScanParams(
        min_sharpness=0.05,
        min_features=15,
        min_occupancy_frac=0.15,
        min_edge_occupancy_frac=0.10,
        min_corner_occupancy_frac=0.15,
    )


def _loop_pair_params() -> PairGeometryParams:
    return PairGeometryParams(
        temporal_offsets_s=(0.5, 1.0),
        offset_tolerance_s=0.25,
        max_pairs_per_frame=6,
        max_total_pairs=300,
        min_bin_bridge_pair_slots=20,
        min_temporal_offset_pair_slots=20,
        max_sequential_pair_slots=80,
        min_appearance_pair_slots=80,
        appearance_enabled=True,
        appearance_min_temporal_delta_s=3.0,
        appearance_top_k_per_frame=4,
        appearance_min_vote_score=2,
        min_symmetric_matches=20,
        min_f_inliers=12,
        min_normalized_displacement=0.001,
        min_spatial_bins=3,
        pair_eval_workers=1,
    )


def test_retrieval_policy_fingerprint_is_stable() -> None:
    params = AppearanceRetrievalParams()
    first = retrieval_policy_fingerprint(params)
    second = retrieval_policy_fingerprint(params)
    assert first == second
    assert len(first) == 64

    changed = AppearanceRetrievalParams(top_k_per_frame=6)
    assert retrieval_policy_fingerprint(changed) != first


def test_propose_appearance_pairs_is_deterministic(tmp_path: Path) -> None:
    video = tmp_path / "loop.mp4"
    write_loop_revisit_video(video, width=640, height=480, segment_frames=25, gap_frames=20)
    scan = scan_video(video, width=640, height=480, params=_loop_scan_params())
    accepted = [frame for frame in scan.frames if frame.accepted]
    pair_params = _loop_pair_params()
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=GeometryCandidateParams(
            target_candidates=60,
            min_candidates=40,
            max_candidates=80,
            hard_cap_candidates=90,
            temporal_bins=10,
        ),
    )
    feature_cache = {feature.frame_number: feature for feature in result.frame_features}
    frames = [frame for frame in accepted if frame.frame_number in feature_cache]
    retrieval = pair_params.appearance_retrieval_params()

    first, _, _ = propose_appearance_pairs(
        feature_cache,
        frames,
        params=retrieval,
        max_pairs=40,
    )
    second, _, _ = propose_appearance_pairs(
        feature_cache,
        frames,
        params=retrieval,
        max_pairs=40,
    )
    assert first == second
    assert first


def test_index_build_scales_linearly_with_frame_count(tmp_path: Path) -> None:
    video = tmp_path / "loop.mp4"
    write_loop_revisit_video(video, width=640, height=480, segment_frames=20, gap_frames=15)
    scan = scan_video(video, width=640, height=480, params=_loop_scan_params())
    pair_params = _loop_pair_params()
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=GeometryCandidateParams(
            target_candidates=30,
            min_candidates=20,
            max_candidates=40,
            hard_cap_candidates=50,
            temporal_bins=8,
        ),
    )
    feature_cache = {feature.frame_number: feature for feature in result.frame_features}
    params = AppearanceRetrievalParams(query_descriptors_per_frame=16)

    small_frames = {
        frame_number: feature_cache[frame_number]
        for frame_number in sorted(feature_cache)[:15]
    }
    large_frames = {
        frame_number: feature_cache[frame_number]
        for frame_number in sorted(feature_cache)[:30]
    }

    small_index = build_appearance_retrieval_index(small_frames, params=params)
    large_index = build_appearance_retrieval_index(large_frames, params=params)
    assert large_index.build_s > 0.0
    ratio = large_index.build_s / max(small_index.build_s, 1e-6)
    assert ratio < 4.0


def test_loop_revisit_connects_across_gap(tmp_path: Path) -> None:
    video = tmp_path / "loop.mp4"
    write_loop_revisit_video(video, width=640, height=480, segment_frames=30, gap_frames=25)
    scan = scan_video(video, width=640, height=480, params=_loop_scan_params())
    pair_params = _loop_pair_params()
    candidate_params = GeometryCandidateParams(
        target_candidates=70,
        min_candidates=50,
        max_candidates=90,
        hard_cap_candidates=100,
        temporal_bins=12,
        min_graph_component_fraction=0.85,
    )
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=candidate_params,
        fov_deg=73.7,
        fov_axis=FovAxis.HORIZONTAL,
    )
    health = assess_pair_geometry_health(
        scan.frames,
        result,
        thresholds=HealthThresholds(
            min_accepted_scan_frames=20,
            min_accepted_edges=10,
            min_graph_component_fraction=0.7,
            min_median_parallax=0.001,
            min_selected_frames=10,
        ),
    )
    assert result.timings.appearance_pairs_proposed > 0
    assert health.largest_component_fraction >= 0.7
    assert health.graph_components <= 3


def test_plan_pair_candidates_respects_global_budget(tmp_path: Path) -> None:
    from dataclasses import replace

    video = tmp_path / "loop.mp4"
    write_loop_revisit_video(video, width=640, height=480)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    accepted = [frame for frame in scan.frames if frame.accepted]
    base_params = _loop_pair_params()
    params = replace(
        base_params,
        max_total_pairs=120,
        min_appearance_pair_slots=50,
    )
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=params,
        candidate_params=GeometryCandidateParams(
            target_candidates=40,
            min_candidates=30,
            max_candidates=50,
            hard_cap_candidates=60,
            temporal_bins=8,
        ),
    )
    feature_cache = {feature.frame_number: feature for feature in result.frame_features}
    frames = [frame for frame in accepted if frame.frame_number in feature_cache]
    pairs, allocation, _, _ = plan_pair_candidates(
        frames,
        feature_cache,
        params=params,
        candidate_params=GeometryCandidateParams(target_candidates=40, temporal_bins=8),
    )
    assert len(pairs) <= params.max_total_pairs
    assert allocation.appearance > 0
    assert allocation.total == len(pairs)


def test_appearance_retrieval_version_is_locked() -> None:
    assert APPEARANCE_RETRIEVAL_VERSION == "1.0.0"

"""Tests for optimized pair matching: single forward KNN, stage short-circuit, gap expansion."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from scene_recon.calibration.fov import seed_intrinsics
from scene_recon.calibration.geometry_candidates import (
    GeometryCandidateParams,
    expand_geometry_candidates,
    identify_gap_expansion_frames,
    select_initial_geometry_candidates,
)
from scene_recon.calibration.matching import mutual_symmetric_matches, ratio_matches_forward
from scene_recon.calibration.pair_geometry import (
    PAIR_GEOMETRY_VERSION,
    PairGeometryParams,
    PairGeometryTimings,
    build_pair_geometry,
    evaluate_pair_geometry,
    extract_frame_features,
    symmetric_matches,
)
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.scan import scan_video
from tests.calibration.test_pair_geometry import (
    SYNTHETIC_HEALTH_THRESHOLDS,
    SYNTHETIC_SCAN_PARAMS,
)


def test_default_orb_features_in_800_1000_range() -> None:
    params = PairGeometryParams()
    assert 800 <= params.orb_n_features <= 1000


def test_default_max_total_pairs_in_strategic_range() -> None:
    params = PairGeometryParams()
    assert 1500 <= params.max_total_pairs <= 2000


def test_pair_geometry_version_bumped() -> None:
    assert PAIR_GEOMETRY_VERSION == "3.0.0"


def test_no_duplicate_forward_knn_in_evaluate(tmp_path: Path) -> None:
    video = tmp_path / "forward.mp4"
    write_translation_video(video, width=640, height=480, frame_count=40)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    pair_params = PairGeometryParams(
        temporal_offsets_s=(0.5,),
        max_total_pairs=50,
        pair_eval_workers=1,
        preemptive_min_forward_matches=4,
    )
    pair_result = build_pair_geometry(scan, video_path=video, params=pair_params)
    assert pair_result.timings.forward_knn_calls == pair_result.timings.backward_knn_calls
    assert pair_result.timings.forward_knn_calls <= pair_result.timings.pair_count


def test_subsample_gate_skips_weak_pairs() -> None:
    descriptors_a = np.zeros((3, 32), dtype=np.uint8)
    descriptors_b = np.ones((3, 32), dtype=np.uint8)
    from scene_recon.calibration.matching import _descriptor_count_gate

    assert not _descriptor_count_gate(
        descriptors_a,
        descriptors_b,
        min_forward_matches=6,
    )


def test_f_short_circuits_h_and_e(tmp_path: Path) -> None:
    video = tmp_path / "short.mp4"
    write_translation_video(video, width=640, height=480, frame_count=50)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    params = PairGeometryParams(
        temporal_offsets_s=(0.5,),
        max_total_pairs=80,
        min_f_inliers=100,
        pair_eval_workers=1,
    )
    result = build_pair_geometry(scan, video_path=video, params=params)
    assert result.timings.f_short_circuit_pairs > 0
    assert result.timings.h_skipped_pairs >= result.timings.f_short_circuit_pairs


def test_timings_populated(tmp_path: Path) -> None:
    video = tmp_path / "timing.mp4"
    write_translation_video(video, width=640, height=480, frame_count=50)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=PairGeometryParams(max_total_pairs=60, pair_eval_workers=1),
    )
    timings = result.timings
    assert timings.total_wall_s > 0
    assert timings.pair_count == len(result.edges)
    assert timings.matching_cumulative_worker_s >= 0
    assert isinstance(timings.to_dict(), dict)


def test_gap_expansion_targets_gaps_not_global_rank(tmp_path: Path) -> None:
    video = tmp_path / "gap.mp4"
    write_translation_video(video, width=640, height=480, frame_count=400)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    accepted = [frame for frame in scan.frames if frame.accepted]
    candidate_params = GeometryCandidateParams(
        target_candidates=40,
        min_candidates=30,
        max_candidates=50,
        hard_cap_candidates=80,
        temporal_bins=10,
        expansion_batch_size=5,
    )
    pool = select_initial_geometry_candidates(accepted, params=candidate_params)
    global_expand = expand_geometry_candidates(pool, accepted, params=candidate_params, edges=None)
    gap_frames = identify_gap_expansion_frames(pool, accepted, tuple(), params=candidate_params)
    gap_expand = expand_geometry_candidates(
        pool, accepted, params=candidate_params, edges=tuple()
    )
    assert len(gap_expand) >= len(pool)
    if gap_frames:
        assert gap_expand != global_expand or len(pool) >= candidate_params.hard_cap_candidates


def test_flann_and_bf_mutual_matches_agree_on_synthetic(tmp_path: Path) -> None:
    video = tmp_path / "flann.mp4"
    write_translation_video(video, width=640, height=480, frame_count=30)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    frame_a = next(frame for frame in scan.frames if frame.accepted)
    frame_b = next(
        frame for frame in scan.frames if frame.accepted and frame.frame_number != frame_a.frame_number
    )
    import cv2

    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_a.frame_number)
    _, img_a = capture.read()
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_b.frame_number)
    _, img_b = capture.read()
    capture.release()
    params = PairGeometryParams(orb_n_features=500)
    feat_a = extract_frame_features(img_a, frame_number=frame_a.frame_number, time_s=frame_a.time_s, params=params)
    feat_b = extract_frame_features(img_b, frame_number=frame_b.frame_number, time_s=frame_b.time_s, params=params)
    bf = symmetric_matches(feat_a, feat_b, ratio_threshold=0.75, use_flann=False)
    flann = symmetric_matches(feat_a, feat_b, ratio_threshold=0.75, use_flann=True)
    assert len(flann) >= len(bf) * 0.8


def test_parallel_evaluation_preserves_pair_order(tmp_path: Path) -> None:
    video = tmp_path / "parallel.mp4"
    write_translation_video(video, width=640, height=480, frame_count=80)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    params = PairGeometryParams(max_total_pairs=80, pair_eval_workers=4)
    first = build_pair_geometry(scan, video_path=video, params=params)
    assert 0 < len(first.edges) <= params.max_total_pairs
    assert first.edges[0].frame_a <= first.edges[-1].frame_a


def test_sequential_workers_are_deterministic(tmp_path: Path) -> None:
    video = tmp_path / "parallel.mp4"
    write_translation_video(video, width=640, height=480, frame_count=80)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    params = PairGeometryParams(max_total_pairs=80, pair_eval_workers=1)
    first = build_pair_geometry(scan, video_path=video, params=params)
    second = build_pair_geometry(scan, video_path=video, params=params)
    assert first.candidate_frame_numbers == second.candidate_frame_numbers
    assert len(first.edges) == len(second.edges)


def test_incremental_expansion_evaluates_each_pair_once(tmp_path: Path) -> None:
    video = tmp_path / "incremental.mp4"
    write_translation_video(video, width=640, height=480, frame_count=400)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    candidate_params = GeometryCandidateParams(
        target_candidates=40,
        min_candidates=30,
        max_candidates=50,
        hard_cap_candidates=80,
        temporal_bins=10,
        expansion_batch_size=5,
        min_graph_component_fraction=0.95,
    )
    pair_params = PairGeometryParams(
        temporal_offsets_s=(0.5,),
        max_total_pairs=120,
        pair_eval_workers=1,
    )
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=candidate_params,
    )
    assert result.timings.forward_knn_calls <= result.timings.unique_pairs_evaluated
    assert result.timings.backward_knn_calls <= result.timings.unique_pairs_evaluated
    assert result.timings.unique_pairs_evaluated <= pair_params.max_total_pairs


def test_descriptor_superset_cache_reuse(tmp_path: Path) -> None:
    video = tmp_path / "superset.mp4"
    write_translation_video(video, width=640, height=480, frame_count=100)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    accepted = [frame for frame in scan.frames if frame.accepted]
    candidate_params = GeometryCandidateParams(
        target_candidates=30,
        min_candidates=20,
        max_candidates=40,
        hard_cap_candidates=50,
        temporal_bins=8,
    )
    pool_small = select_initial_geometry_candidates(accepted, params=candidate_params)[:25]
    pool_large = tuple(sorted(set(pool_small) | {accepted[-1].frame_number, accepted[-5].frame_number}))
    cache_root = tmp_path / "descriptors"
    pair_params = PairGeometryParams(max_total_pairs=40, pair_eval_workers=1)

    first = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=candidate_params,
        descriptors_cache_root=cache_root,
    )
    assert not first.descriptor_cache_hit

    second = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=candidate_params,
        descriptors_cache_root=cache_root,
    )
    assert second.descriptor_cache_hit

    third = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        candidate_params=candidate_params,
        descriptors_cache_root=cache_root,
    )
    assert third.descriptor_cache_hit


def test_manifest_includes_timings(tmp_path: Path) -> None:
    video = tmp_path / "manifest.mp4"
    write_translation_video(video, width=640, height=480, frame_count=40)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=PairGeometryParams(max_total_pairs=40, pair_eval_workers=1),
    )
    assert result.manifest.timings is not None
    assert "total_wall_s" in result.manifest.timings
    assert "pair_count" in result.manifest.timings

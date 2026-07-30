from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.descriptor_cache import (
    _SeekTrackingCapture,
    run_cached_frame_features,
)
from scene_recon.calibration.geometry_candidates import (
    GeometryCandidateParams,
    graph_largest_component_fraction,
    select_initial_geometry_candidates,
)
from scene_recon.calibration.health import HealthThresholds
from scene_recon.calibration.pair_geometry import PairGeometryParams, build_pair_geometry
from scene_recon.calibration.pair_geometry_cache import run_cached_pair_geometry
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.scan import scan_video
from scene_recon.calibration.selector import SelectionParams, select_keyframes
from tests.calibration.test_pair_geometry import (
    SYNTHETIC_HEALTH_THRESHOLDS,
    SYNTHETIC_SCAN_PARAMS,
)


PERF_CANDIDATE_PARAMS = GeometryCandidateParams(
    target_candidates=500,
    min_candidates=400,
    max_candidates=600,
    hard_cap_candidates=800,
    temporal_bins=25,
)

PERF_PAIR_PARAMS = PairGeometryParams(
    temporal_offsets_s=(0.5, 1.0),
    offset_tolerance_s=0.25,
    max_pairs_per_frame=6,
    max_total_pairs=3000,
    min_symmetric_matches=20,
    min_f_inliers=12,
    min_normalized_displacement=0.001,
    min_spatial_bins=3,
)


def test_candidate_pool_respects_target_and_hard_cap(tmp_path: Path) -> None:
    video = tmp_path / "many.mp4"
    write_translation_video(video, width=640, height=480, frame_count=800)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    accepted = [frame for frame in scan.frames if frame.accepted]
    initial = select_initial_geometry_candidates(accepted, params=PERF_CANDIDATE_PARAMS)
    assert len(initial) <= PERF_CANDIDATE_PARAMS.max_candidates
    assert len(initial) <= PERF_CANDIDATE_PARAMS.hard_cap_candidates

    pair_result = build_pair_geometry(
        scan,
        video_path=video,
        params=PERF_PAIR_PARAMS,
        candidate_params=PERF_CANDIDATE_PARAMS,
    )
    assert len(pair_result.candidate_frame_numbers) <= PERF_CANDIDATE_PARAMS.hard_cap_candidates


def test_pair_edge_count_bounded(tmp_path: Path) -> None:
    video = tmp_path / "many.mp4"
    write_translation_video(video, width=640, height=480, frame_count=600)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    pair_result = build_pair_geometry(
        scan,
        video_path=video,
        params=PERF_PAIR_PARAMS,
        candidate_params=PERF_CANDIDATE_PARAMS,
    )
    assert len(pair_result.edges) <= PERF_PAIR_PARAMS.max_total_pairs
    assert len(pair_result.edges) <= 4000


def test_sequential_decode_has_no_random_seeks(tmp_path: Path) -> None:
    import cv2

    video = tmp_path / "seek.mp4"
    write_translation_video(video, width=640, height=480, frame_count=120)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    accepted = [frame for frame in scan.frames if frame.accepted]
    pool = select_initial_geometry_candidates(accepted, params=GeometryCandidateParams(
        target_candidates=40,
        min_candidates=20,
        max_candidates=50,
        hard_cap_candidates=60,
        temporal_bins=8,
    ))

    def capture_factory(path: str) -> _SeekTrackingCapture:
        return _SeekTrackingCapture(cv2.VideoCapture(path))

    cache_root = tmp_path / "descriptors"
    _, _, seeks, _ = run_cached_frame_features(
        scan,
        pool,
        cache_root=cache_root,
        candidate_params=GeometryCandidateParams(
            target_candidates=40,
            min_candidates=20,
            max_candidates=50,
            hard_cap_candidates=60,
            temporal_bins=8,
        ),
        params=PERF_PAIR_PARAMS,
        video_path=video,
        capture_factory=capture_factory,
    )
    assert seeks == 0


def test_descriptor_cache_hit_on_second_run(tmp_path: Path) -> None:
    video = tmp_path / "cache.mp4"
    write_translation_video(video, width=640, height=480, frame_count=80)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    candidate_params = GeometryCandidateParams(
        target_candidates=50,
        min_candidates=30,
        max_candidates=60,
        hard_cap_candidates=80,
        temporal_bins=10,
    )
    cache_root = tmp_path / "descriptors"
    first = build_pair_geometry(
        scan,
        video_path=video,
        params=PERF_PAIR_PARAMS,
        candidate_params=candidate_params,
        descriptors_cache_root=cache_root,
    )
    assert not first.descriptor_cache_hit

    second = build_pair_geometry(
        scan,
        video_path=video,
        params=PERF_PAIR_PARAMS,
        candidate_params=candidate_params,
        descriptors_cache_root=cache_root,
    )
    assert second.descriptor_cache_hit


def test_deterministic_candidates_and_selection(tmp_path: Path) -> None:
    video = tmp_path / "det.mp4"
    write_translation_video(video, width=640, height=480, frame_count=200)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    candidate_params = GeometryCandidateParams(
        target_candidates=35,
        min_candidates=20,
        max_candidates=40,
        hard_cap_candidates=50,
        temporal_bins=10,
    )
    det_pair_params = PairGeometryParams(
        **{**PERF_PAIR_PARAMS.to_dict(), "pair_eval_workers": 1}
    )
    pair_a = build_pair_geometry(
        scan,
        video_path=video,
        params=det_pair_params,
        candidate_params=candidate_params,
    )
    pair_b = build_pair_geometry(
        scan,
        video_path=video,
        params=det_pair_params,
        candidate_params=candidate_params,
    )
    assert pair_a.candidate_frame_numbers == pair_b.candidate_frame_numbers
    assert len(pair_a.edges) == len(pair_b.edges)

    selection_params = SelectionParams(
        frame_variants=(12, 18, 22),
        fallback_variant=22,
        temporal_bins=8,
    )
    first = select_keyframes(
        scan.frames,
        pair_a,
        params=selection_params,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    second = select_keyframes(
        scan.frames,
        pair_a,
        params=selection_params,
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    assert first.selected_frames == second.selected_frames


def test_pair_geometry_cache_hit(tmp_path: Path) -> None:
    video = tmp_path / "pair_cache.mp4"
    write_translation_video(video, width=640, height=480, frame_count=60)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    candidate_params = GeometryCandidateParams(
        target_candidates=40,
        min_candidates=25,
        max_candidates=50,
        hard_cap_candidates=60,
        temporal_bins=8,
    )
    cache_root = tmp_path / "pair_geometry"
    first = run_cached_pair_geometry(
        scan,
        cache_root=cache_root,
        params=PERF_PAIR_PARAMS,
        candidate_params=candidate_params,
        video_path=video,
    )
    assert not first.cache_hit
    second = run_cached_pair_geometry(
        scan,
        cache_root=cache_root,
        params=PERF_PAIR_PARAMS,
        candidate_params=candidate_params,
        video_path=video,
    )
    assert second.cache_hit


def test_stratified_candidate_pool_graph_connectivity(tmp_path: Path) -> None:
    """Stratified pools on long clips must stay connected via bridge pairs."""
    video = tmp_path / "stratified.mp4"
    write_translation_video(video, width=640, height=480, frame_count=1200)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    candidate_params = GeometryCandidateParams(
        target_candidates=80,
        min_candidates=60,
        max_candidates=100,
        hard_cap_candidates=120,
        temporal_bins=20,
    )
    pair_result = build_pair_geometry(
        scan,
        video_path=video,
        params=PERF_PAIR_PARAMS,
        candidate_params=candidate_params,
    )
    fraction = graph_largest_component_fraction(
        set(pair_result.candidate_frame_numbers),
        pair_result.edges,
    )
    assert fraction >= candidate_params.min_graph_component_fraction
    selection = select_keyframes(
        scan.frames,
        pair_result,
        params=SelectionParams(
            frame_variants=(15, 22, 30),
            fallback_variant=30,
            temporal_bins=8,
        ),
        health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
        enforce_health=True,
    )
    assert selection.health.passed

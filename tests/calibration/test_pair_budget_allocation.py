"""Regression tests for pair-budget allocation, expansion connectivity, and edge retention."""

from __future__ import annotations

from pathlib import Path

from scene_recon.calibration.geometry_candidates import (
    GeometryCandidateParams,
    identify_gap_expansion_plan,
)
from scene_recon.calibration.pair_geometry import (
    PairGeometryParams,
    build_pair_geometry,
    plan_temporal_pair_candidates,
)
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.scan import scan_video
from tests.calibration.test_pair_geometry import SYNTHETIC_SCAN_PARAMS


def _synthetic_pair_edge(frame_a: int, frame_b: int) -> "PairEdge":
    from scene_recon.calibration.pair_geometry import PairEdge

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
        approx_rotvec_x=0.01,
        approx_rotvec_y=0.02,
        approx_rotvec_z=0.0,
        approx_trans_dir_x=0.7,
        approx_trans_dir_y=0.1,
        approx_trans_dir_z=0.7,
        approx_motion_confidence=0.8,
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


def test_pair_budget_reserves_bridge_and_offset_slots(tmp_path: Path) -> None:
    video = tmp_path / "budget.mp4"
    write_translation_video(video, width=640, height=480, frame_count=400)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    accepted = [frame for frame in scan.frames if frame.accepted]
    candidate_params = GeometryCandidateParams(
        target_candidates=80,
        min_candidates=60,
        max_candidates=100,
        hard_cap_candidates=120,
        temporal_bins=20,
    )
    params = PairGeometryParams(
        max_total_pairs=1800,
        min_bin_bridge_pair_slots=200,
        min_temporal_offset_pair_slots=200,
        max_sequential_pair_slots=900,
        pair_eval_workers=1,
    )
    frames = [frame for frame in accepted if frame.frame_number in set(
        __import__(
            "scene_recon.calibration.geometry_candidates",
            fromlist=["select_initial_geometry_candidates"],
        ).select_initial_geometry_candidates(accepted, params=candidate_params)
    )]
    _, allocation = plan_temporal_pair_candidates(
        frames,
        params=params,
        candidate_params=candidate_params,
    )
    # Quotas are capped by available bridge candidates (76 for this pool), not forced past supply.
    assert allocation.bin_bridge > 0
    assert allocation.temporal_offset >= params.min_temporal_offset_pair_slots
    assert allocation.sequential <= params.max_sequential_pair_slots
    assert allocation.total <= params.max_total_pairs
    # Sequential backbone must not dominate the whole budget when bridge/offset quotas exist.
    assert allocation.sequential < allocation.total * 0.85
    assert allocation.bin_bridge + allocation.temporal_offset >= 250


def test_expansion_plan_uses_active_components_only() -> None:
    from scene_recon.calibration.scan import FrameMetrics, OccupancyGrid, OCCUPANCY_BINS

    full_grid = tuple(tuple([True] * OCCUPANCY_BINS) for _ in range(OCCUPANCY_BINS))
    occupancy = OccupancyGrid(bins=OCCUPANCY_BINS, occupied=full_grid)

    def _frame(frame_number: int, time_s: float) -> FrameMetrics:
        return FrameMetrics(
            frame_number=frame_number,
            time_s=time_s,
            sharpness=1.0,
            motion_blur=0.1,
            feature_count=100,
            occupancy=occupancy,
            brightness=0.5,
            underexposure=0.0,
            saturation=0.1,
            quality_score=0.9,
            accepted=True,
            reject_reason="",
        )

    frames = [_frame(0, 0.0), _frame(1, 0.1), _frame(100, 10.0), _frame(101, 10.1), _frame(500, 50.0)]
    pool = tuple(range(500))
    edges = (
        _synthetic_pair_edge(0, 1),
        _synthetic_pair_edge(100, 101),
    )
    plan = identify_gap_expansion_plan(
        pool,
        frames,
        edges,
        params=GeometryCandidateParams(expansion_batch_size=5),
    )
    assert plan is not None
    assert plan.active_component_count_before == 2
    assert plan.candidate_pool_size == len(pool)
    assert plan.candidate_coverage_fraction_before < plan.active_component_fraction_before


def test_build_retains_all_evaluated_edges(tmp_path: Path) -> None:
    video = tmp_path / "retain.mp4"
    write_translation_video(video, width=640, height=480, frame_count=200)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    candidate_params = GeometryCandidateParams(
        target_candidates=40,
        min_candidates=30,
        max_candidates=50,
        hard_cap_candidates=70,
        temporal_bins=10,
        expansion_batch_size=5,
        min_graph_component_fraction=0.99,
    )
    params = PairGeometryParams(
        max_total_pairs=120,
        pair_eval_workers=1,
        min_bin_bridge_pair_slots=20,
        min_temporal_offset_pair_slots=20,
        max_sequential_pair_slots=60,
    )
    result = build_pair_geometry(
        scan,
        video_path=video,
        params=params,
        candidate_params=candidate_params,
    )
    assert result.timings.unique_pairs_evaluated == len(result.edges)
    assert result.timings.pair_count == len(result.edges)
    assert len(result.edges) >= params.max_total_pairs or result.timings.candidate_expansion_rounds > 0

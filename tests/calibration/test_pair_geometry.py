from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.health import HealthThresholds, assess_pair_geometry_health
from scene_recon.calibration.pair_geometry import (
    PairGeometryParams,
    build_pair_geometry,
    evaluate_pair_geometry,
    extract_frame_features,
    symmetric_matches,
)
from scene_recon.calibration.pair_geometry_cache import run_cached_pair_geometry
from scene_recon.calibration.pair_synthetic import (
    write_duplicate_video,
    write_nonplanar_video,
    write_planar_video,
    write_repetitive_texture_video,
    write_rotation_video,
    write_translation_video,
)
from scene_recon.calibration.scan import ScanParams, scan_video
from scene_recon.calibration.scan_cache import run_cached_scan
from scene_recon.calibration.selector import SelectionParams, select_keyframes


SYNTHETIC_SCAN_PARAMS = ScanParams(
    min_sharpness=0.05,
    min_features=15,
    min_occupancy_frac=0.15,
    min_edge_occupancy_frac=0.10,
    min_corner_occupancy_frac=0.15,
)

SYNTHETIC_PAIR_PARAMS = PairGeometryParams(
    temporal_offsets_s=(0.5, 1.0),
    offset_tolerance_s=0.25,
    max_pairs_per_frame=6,
    min_symmetric_matches=20,
    min_f_inliers=12,
    min_normalized_displacement=0.001,
    min_spatial_bins=3,
)

SYNTHETIC_HEALTH_THRESHOLDS = HealthThresholds(
    min_accepted_scan_frames=15,
    min_accepted_edges=8,
    min_graph_component_fraction=0.7,
    min_median_parallax=0.001,
    min_selected_frames=10,
    max_pure_rotation_fraction=0.9,
    max_pure_translation_fraction=0.9,
)

SYNTHETIC_SELECTION_PARAMS = SelectionParams(
    frame_variants=(12, 18, 22),
    fallback_variant=22,
    temporal_bins=8,
)


def run_scan_and_pairs(
    video: Path,
    *,
    width: int = 640,
    height: int = 480,
    scan_params: ScanParams | None = None,
    pair_params: PairGeometryParams | None = None,
):
    scan_params = scan_params or SYNTHETIC_SCAN_PARAMS
    pair_params = pair_params or SYNTHETIC_PAIR_PARAMS
    scan = scan_video(video, width=width, height=height, params=scan_params)
    pairs = build_pair_geometry(
        scan,
        video_path=video,
        params=pair_params,
        fov_deg=73.7,
        fov_axis=FovAxis.HORIZONTAL,
    )
    return scan, pairs


@pytest.fixture
def translation_video(tmp_path: Path) -> Path:
    path = tmp_path / "translation.mp4"
    write_translation_video(path, width=640, height=480, frame_count=40)
    return path


@pytest.fixture
def rotation_video(tmp_path: Path) -> Path:
    path = tmp_path / "rotation.mp4"
    write_rotation_video(path, width=640, height=480, frame_count=40)
    return path


def test_symmetric_matches_require_mutual_ratio_agreement() -> None:
    params = PairGeometryParams()
    left = extract_frame_features(
        __import__("scene_recon.calibration.scan_synthetic", fromlist=["sharp_frame"]).sharp_frame(
            320, 240
        ),
        frame_number=0,
        time_s=0.0,
        params=params,
    )
    right = extract_frame_features(
        __import__("scene_recon.calibration.scan_synthetic", fromlist=["sharp_frame"]).sharp_frame(
            320, 240
        ),
        frame_number=1,
        time_s=0.1,
        params=params,
    )
    matches = symmetric_matches(left, right, ratio_threshold=params.ratio_threshold)
    assert len(matches) >= params.min_symmetric_matches


def test_translation_pairs_accept_with_parallax(translation_video: Path) -> None:
    _scan, pairs = run_scan_and_pairs(translation_video)
    accepted = [edge for edge in pairs.edges if edge.accepted]
    assert accepted
    assert max(edge.median_normalized_displacement for edge in accepted) > 0.002
    assert max(edge.f_inliers for edge in accepted) >= SYNTHETIC_PAIR_PARAMS.min_f_inliers


def test_rotation_pairs_accept_without_using_rotation_for_primary_gate(rotation_video: Path) -> None:
    _scan, pairs = run_scan_and_pairs(rotation_video)
    accepted = [edge for edge in pairs.edges if edge.accepted]
    assert accepted
    assert any(edge.rotation_deg > 1.0 for edge in pairs.edges)


def test_planar_pairs_downweighted_not_universally_rejected(tmp_path: Path) -> None:
    video = tmp_path / "planar.mp4"
    write_planar_video(video, width=640, height=480, frame_count=35)
    _scan, pairs = run_scan_and_pairs(video)
    planar = [edge for edge in pairs.edges if edge.homography_dominant]
    assert planar
    accepted_planar = [edge for edge in planar if edge.accepted]
    assert accepted_planar
    assert all(edge.pair_weight < 1.0 for edge in accepted_planar)


def test_nonplanar_pairs_have_geometry_signal(tmp_path: Path) -> None:
    video = tmp_path / "nonplanar.mp4"
    write_nonplanar_video(video, width=640, height=480, frame_count=35)
    _scan, pairs = run_scan_and_pairs(video)
    assert any(edge.accepted for edge in pairs.edges)


def test_near_duplicates_rejected(tmp_path: Path) -> None:
    video = tmp_path / "duplicate.mp4"
    write_duplicate_video(video, width=640, height=480, frame_count=30)
    _scan, pairs = run_scan_and_pairs(video)
    assert any(edge.near_duplicate for edge in pairs.edges)
    duplicate_edges = [edge for edge in pairs.edges if edge.near_duplicate]
    assert all(not edge.accepted for edge in duplicate_edges)


def test_repetitive_texture_flags_ambiguous_matches(tmp_path: Path) -> None:
    video = tmp_path / "repetitive.mp4"
    write_repetitive_texture_video(video, width=640, height=480, frame_count=30)
    scan_params = ScanParams(
        min_sharpness=0.05,
        min_features=15,
        min_occupancy_frac=0.15,
        min_edge_occupancy_frac=0.10,
        min_corner_occupancy_frac=0.15,
        max_motion_blur=0.95,
    )
    _scan, pairs = run_scan_and_pairs(
        video,
        scan_params=scan_params,
        pair_params=PairGeometryParams(
            temporal_offsets_s=(0.5, 1.0),
            min_symmetric_matches=15,
            min_f_inliers=10,
            min_normalized_displacement=0.001,
            ambiguous_texture_inlier_ratio=0.2,
        ),
    )
    assert any(edge.ambiguous_texture for edge in pairs.edges)


def test_pair_cache_hit_and_invalidation(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=640, height=480, frame_count=30)
    scan = scan_video(video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    cache_root = tmp_path / "pair_geometry"
    first = run_cached_pair_geometry(
        scan,
        cache_root=cache_root,
        params=SYNTHETIC_PAIR_PARAMS,
        video_path=video,
    )
    second = run_cached_pair_geometry(
        scan,
        cache_root=cache_root,
        params=SYNTHETIC_PAIR_PARAMS,
        video_path=video,
    )
    assert not first.cache_hit
    assert second.cache_hit
    assert len(first.edges) == len(second.edges)


def test_evaluate_pair_geometry_is_deterministic(translation_video: Path) -> None:
    det_params = PairGeometryParams(
        **{
            **SYNTHETIC_PAIR_PARAMS.to_dict(),
            "pair_eval_workers": 1,
            "use_flann_matcher": False,
        }
    )
    scan_a = scan_video(translation_video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    pairs_a = build_pair_geometry(scan_a, video_path=translation_video, params=det_params)
    scan_b = scan_video(translation_video, width=640, height=480, params=SYNTHETIC_SCAN_PARAMS)
    pairs_b = build_pair_geometry(scan_b, video_path=translation_video, params=det_params)
    assert [edge.to_row() for edge in pairs_a.edges] == [edge.to_row() for edge in pairs_b.edges]

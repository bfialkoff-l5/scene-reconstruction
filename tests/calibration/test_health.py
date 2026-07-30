from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.health import HealthThresholds, assess_pair_geometry_health, assert_calibration_footage_health
from scene_recon.calibration.pair_synthetic import (
    write_pure_rotation_video,
    write_scene_cut_video,
    write_weak_parallax_video,
)
from scene_recon.calibration.selector import SelectionParams, select_keyframes
from tests.calibration.test_pair_geometry import (
    SYNTHETIC_HEALTH_THRESHOLDS,
    SYNTHETIC_PAIR_PARAMS,
    SYNTHETIC_SCAN_PARAMS,
    SYNTHETIC_SELECTION_PARAMS,
    run_scan_and_pairs,
)


def test_healthy_translation_footage_passes(tmp_path: Path) -> None:
    from scene_recon.calibration.pair_synthetic import write_translation_video

    video = tmp_path / "healthy.mp4"
    write_translation_video(video, width=640, height=480, frame_count=40)
    scan, pairs = run_scan_and_pairs(video)
    report = assess_pair_geometry_health(scan.frames, pairs, thresholds=SYNTHETIC_HEALTH_THRESHOLDS)
    assert report.passed
    assert_calibration_footage_health(report)


def test_scene_cut_fails_disconnected_graph(tmp_path: Path) -> None:
    video = tmp_path / "cut.mp4"
    write_scene_cut_video(video, width=640, height=480, frame_count=40)
    scan, pairs = run_scan_and_pairs(video)
    report = assess_pair_geometry_health(scan.frames, pairs, thresholds=SYNTHETIC_HEALTH_THRESHOLDS)
    assert not report.passed
    assert "disconnected_graph" in report.failure_reasons
    with pytest.raises(RuntimeError, match="disconnected_graph"):
        assert_calibration_footage_health(report)


def test_pure_rotation_fails_health(tmp_path: Path) -> None:
    video = tmp_path / "pure_rotation.mp4"
    write_pure_rotation_video(video, width=640, height=480, frame_count=30)
    scan, pairs = run_scan_and_pairs(
        video,
        pair_params=PairGeometryParams(
            temporal_offsets_s=(0.5, 1.0),
            min_symmetric_matches=15,
            min_f_inliers=8,
            min_normalized_displacement=0.0005,
            pure_rotation_deg_threshold=0.4,
            pure_translation_displacement_threshold=0.012,
        ),
    )
    report = assess_pair_geometry_health(
        scan.frames,
        pairs,
        thresholds=HealthThresholds(
            min_accepted_scan_frames=10,
            min_accepted_edges=5,
            min_graph_component_fraction=0.6,
            min_median_parallax=0.001,
            max_pure_rotation_fraction=0.5,
        ),
    )
    assert not report.passed
    assert "pure_rotation" in report.failure_reasons


def test_weak_parallax_fails_health(tmp_path: Path) -> None:
    video = tmp_path / "weak.mp4"
    write_weak_parallax_video(video, width=640, height=480, frame_count=30)
    scan, pairs = run_scan_and_pairs(video)
    report = assess_pair_geometry_health(
        scan.frames,
        pairs,
        thresholds=HealthThresholds(
            min_accepted_scan_frames=10,
            min_accepted_edges=5,
            min_graph_component_fraction=0.6,
            min_median_parallax=0.01,
        ),
    )
    assert not report.passed
    assert "insufficient_parallax" in report.failure_reasons


def test_pure_translation_fails_health(tmp_path: Path) -> None:
    from scene_recon.calibration.pair_synthetic import write_weak_parallax_video

    video = tmp_path / "pure_translation.mp4"
    write_weak_parallax_video(video, width=640, height=480, frame_count=30)
    scan, pairs = run_scan_and_pairs(
        video,
        pair_params=PairGeometryParams(
            temporal_offsets_s=(0.5, 1.0),
            min_symmetric_matches=15,
            min_f_inliers=8,
            min_normalized_displacement=0.0005,
            pure_rotation_deg_threshold=1.0,
            pure_translation_displacement_threshold=0.02,
        ),
    )
    report = assess_pair_geometry_health(
        scan.frames,
        pairs,
        thresholds=HealthThresholds(
            min_accepted_scan_frames=10,
            min_accepted_edges=5,
            min_graph_component_fraction=0.6,
            min_median_parallax=0.001,
            max_pure_translation_fraction=0.5,
        ),
    )
    assert not report.passed
    assert "pure_translation" in report.failure_reasons


def test_selection_raises_on_failed_health(tmp_path: Path) -> None:
    video = tmp_path / "cut.mp4"
    write_scene_cut_video(video, width=640, height=480, frame_count=40)
    scan, pairs = run_scan_and_pairs(video)
    with pytest.raises(RuntimeError, match="calibration footage failed"):
        select_keyframes(
            scan.frames,
            pairs,
            params=SYNTHETIC_SELECTION_PARAMS,
            health_thresholds=SYNTHETIC_HEALTH_THRESHOLDS,
            enforce_health=True,
        )


from scene_recon.calibration.pair_geometry import PairGeometryParams  # noqa: E402

from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.fov import FovAxis, seed_intrinsics
from scene_recon.calibration.intrinsics_io import BrownIntrinsics
from scene_recon.calibration.opensfm_config import (
    assert_no_forbidden_priors,
    build_pose_free_config,
    calibration_camera_id,
    frames_for_tier,
    opensfm_brown_mapping_report,
    tiers_to_try,
    write_camera_models_overrides,
)


def test_calibration_camera_id_matches_metadata_free_png_key() -> None:
    assert (
        calibration_camera_id(width=1920, height=1080)
        == "v2 unknown unknown 1920 1080 brown 0.0"
    )


def test_pose_free_config_disables_gps_and_fixes_intrinsics() -> None:
    camera_id = calibration_camera_id(width=640, height=480)
    config = build_pose_free_config(
        matching_order_neighbors=19,
        width=640,
        height=480,
        camera_id=camera_id,
    )
    assert config["matching_gps_distance"] == 0
    assert config["matching_gps_neighbors"] == 0
    assert config["matching_order_neighbors"] == 19
    assert config["bundle_use_gps"] is False
    assert config["bundle_use_rotation_prior"] is False
    assert config["bundle_use_gcp"] is False
    assert config["optimize_camera_parameters"] is False
    assert config["brown_camera_parameter_optimize_masks"][camera_id] == []


def test_frames_for_tier_slices_baseline_order() -> None:
    baseline = tuple(range(100, 160))
    assert frames_for_tier(baseline, "compact") == tuple(range(100, 120))
    assert frames_for_tier(baseline, "medium") == tuple(range(100, 130))
    assert frames_for_tier(baseline, "baseline") == tuple(range(100, 155))
    short = tuple(range(100, 115))
    assert frames_for_tier(short, "medium") == short
    assert tiers_to_try(short) == ("compact",)


def test_assert_no_forbidden_priors_rejects_geo_and_production_intrinsics(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "geo.txt").write_text("forbidden\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        assert_no_forbidden_priors(project)

    (project / "geo.txt").unlink()
    (project / "intrinsicK.csv").write_text("fx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        assert_no_forbidden_priors(project)


def test_assert_no_forbidden_priors_allows_only_generated_zero_reference(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    reference = project / "reference_lla.json"
    reference.write_text(
        '{"latitude": 0.0, "longitude": 0.0, "altitude": 0}\n',
        encoding="utf-8",
    )
    assert_no_forbidden_priors(project, allow_generated_zero_reference=True)
    with pytest.raises(ValueError, match="forbidden"):
        assert_no_forbidden_priors(project)

    reference.write_text(
        '{"latitude": 32.0, "longitude": 34.0, "altitude": 80}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden"):
        assert_no_forbidden_priors(project, allow_generated_zero_reference=True)


def test_opensfm_brown_mapping_round_trip() -> None:
    intrinsics = seed_intrinsics(width=1920, height=1080, fov_deg=73.7, axis=FovAxis.HORIZONTAL)
    report = opensfm_brown_mapping_report(intrinsics)
    assert report["pixel"]["fx"] == pytest.approx(intrinsics.fx)
    assert report["opensfm"]["focal"] == pytest.approx(intrinsics.fx / 1920)


def test_write_camera_models_overrides_binds_camera_id(tmp_path: Path) -> None:
    intrinsics = BrownIntrinsics(
        fx=1000.0,
        fy=1001.0,
        cx=960.0,
        cy=540.0,
        k1=-0.01,
        k2=0.02,
        p1=0.001,
        p2=-0.0005,
        k3=0.1,
        width=1920,
        height=1080,
    )
    camera_id = calibration_camera_id(width=1920, height=1080)
    write_camera_models_overrides(
        tmp_path / "camera_models_overrides.json",
        camera_id=camera_id,
        intrinsics=intrinsics,
    )
    payload = (tmp_path / "camera_models_overrides.json").read_text(encoding="utf-8")
    assert camera_id in payload

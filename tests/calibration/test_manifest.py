from __future__ import annotations

from datetime import datetime, timezone

import pytest

from scene_recon.calibration.fov import FovAxis
from scene_recon.calibration.manifest import (
    CONTRACT_VERSIONS,
    ReportManifest,
    RunManifest,
    ScanManifest,
    SelectionManifest,
    TrialManifest,
    ValidationManifest,
)


def test_contract_versions_cover_manifest_kinds() -> None:
    assert set(CONTRACT_VERSIONS) >= {
        "scan_manifest",
        "selection_manifest",
        "run_manifest",
        "trial_manifest",
        "validation_manifest",
        "report_manifest",
        "intrinsic_k_csv",
        "opensfm_brown",
    }


def test_scan_manifest_round_trip() -> None:
    manifest = ScanManifest(
        version=ScanManifest.current_version(),
        scanner_version="1.1.0",
        scanner_schema_version="1",
        video_sha256="abc",
        width=1920,
        height=1080,
        frame_count=100,
        scanned_at=datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc),
        parameters={"scan_max_side": 960},
    )
    restored = ScanManifest.from_dict(manifest.to_dict())
    assert restored == manifest


def test_selection_manifest_round_trip() -> None:
    manifest = SelectionManifest(
        version=SelectionManifest.current_version(),
        selected_count=220,
        candidate_count=5000,
        selected_at=datetime(2026, 7, 29, 12, 5, tzinfo=timezone.utc),
        parameters={"target_count": 225},
    )
    restored = SelectionManifest.from_dict(manifest.to_dict())
    assert restored == manifest


def test_run_manifest_round_trip() -> None:
    manifest = RunManifest(
        version=RunManifest.current_version(),
        slug="0088_test",
        run_ts="20260729120000",
        video_path="/data/raw/0088_test/clip.mp4",
        video_sha256="abc",
        fov_deg=73.7,
        fov_axis=FovAxis.HORIZONTAL,
        width=1920,
        height=1080,
        created_at=datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc),
        contract_versions=dict(CONTRACT_VERSIONS),
    )
    payload = manifest.to_dict()
    assert payload["fov_axis"] == "horizontal"
    restored = RunManifest.from_dict(payload)
    assert restored.fov_axis is FovAxis.HORIZONTAL
    assert restored.slug == "0088_test"


def test_trial_manifest_round_trip() -> None:
    manifest = TrialManifest(
        version=TrialManifest.current_version(),
        trial_id="trial-0",
        run_ts="20260729120000",
        seed=42,
        created_at=datetime(2026, 7, 29, 12, 10, tzinfo=timezone.utc),
        parameters={"fold": 0},
    )
    restored = TrialManifest.from_dict(manifest.to_dict())
    assert restored == manifest


def test_validation_manifest_round_trip() -> None:
    manifest = ValidationManifest(
        version=ValidationManifest.current_version(),
        run_ts="20260729120000",
        trial_id="trial-0",
        validated_at=datetime(2026, 7, 29, 12, 20, tzinfo=timezone.utc),
        passed=False,
        gate_results={"heldout_median_reproj_px": 2.5},
        failure_reasons=["held-out median reprojection above threshold"],
    )
    restored = ValidationManifest.from_dict(manifest.to_dict())
    assert restored == manifest


def test_report_manifest_round_trip() -> None:
    manifest = ReportManifest(
        version=ReportManifest.current_version(),
        run_ts="20260729120000",
        generated_at=datetime(2026, 7, 29, 12, 30, tzinfo=timezone.utc),
        accepted=False,
        contract_versions=dict(CONTRACT_VERSIONS),
        artifact_paths={"contracts": "calibration_report/contracts.json"},
    )
    restored = ReportManifest.from_dict(manifest.to_dict())
    assert restored == manifest


def test_manifest_rejects_wrong_version() -> None:
    manifest = ScanManifest(
        version="999",
        scanner_version="1.1.0",
        scanner_schema_version="1",
        video_sha256="abc",
        width=640,
        height=480,
        frame_count=1,
        scanned_at=datetime(2026, 7, 29, tzinfo=timezone.utc),
        parameters={},
    )
    with pytest.raises(ValueError, match="version"):
        manifest.validate_version()


def test_manifest_rejects_wrong_kind() -> None:
    payload = ScanManifest(
        version=ScanManifest.current_version(),
        scanner_version="1.1.0",
        scanner_schema_version="1",
        video_sha256="abc",
        width=640,
        height=480,
        frame_count=1,
        scanned_at=datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc),
        parameters={},
    ).to_dict()
    payload["manifest_kind"] = "run_manifest"

    with pytest.raises(ValueError, match="manifest_kind"):
        ScanManifest.from_dict(payload)


def test_manifest_rejects_missing_kind() -> None:
    payload = ScanManifest(
        version=ScanManifest.current_version(),
        scanner_version="1.1.0",
        scanner_schema_version="1",
        video_sha256="abc",
        width=640,
        height=480,
        frame_count=1,
        scanned_at=datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc),
        parameters={},
    ).to_dict()
    del payload["manifest_kind"]

    with pytest.raises(ValueError, match="manifest_kind"):
        ScanManifest.from_dict(payload)

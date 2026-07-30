from __future__ import annotations

import json
from pathlib import Path

from scene_recon.calibration.paths import (
    PHASE2_EVIDENCE_SLUG,
    calibration_report_dir,
    feature_occupancy_examples_png,
    phase2_evidence_run_dir,
    scan_csv,
    scan_reject_reasons_png,
    video_scan_timeline_png,
)
from scene_recon.calibration.scan import SCANNER_SCHEMA_VERSION, SCANNER_VERSION, ScanParams
from scene_recon.calibration.scan_evidence import generate_phase2_scan_evidence


def test_generate_phase2_evidence_writes_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "calibration_report"
    artifacts = generate_phase2_scan_evidence(report_dir)

    assert video_scan_timeline_png(report_dir).is_file()
    assert scan_reject_reasons_png(report_dir).is_file()
    assert feature_occupancy_examples_png(report_dir).is_file()
    assert artifacts["phase2_evidence_manifest_json"].is_file()
    assert scan_csv(report_dir.parent).is_file()

    manifest = json.loads(artifacts["phase2_evidence_manifest_json"].read_text())
    assert manifest["schema"] == "phase2_scan_evidence"
    assert manifest["scanner_version"] == SCANNER_VERSION
    assert manifest["scanner_schema_version"] == SCANNER_SCHEMA_VERSION
    assert manifest["scan_params"] == ScanParams().to_dict()
    assert manifest["frame_count"] > 0
    assert manifest["accepted_count"] > 0
    assert manifest["accepted_count"] < manifest["frame_count"]


def test_phase2_evidence_under_calibration_results_tree(tmp_path: Path) -> None:
    run_dir = phase2_evidence_run_dir(tmp_path, run_ts="20260729143000")
    report_dir = calibration_report_dir(run_dir)
    generate_phase2_scan_evidence(report_dir)

    expected_root = tmp_path / "calibration-results" / PHASE2_EVIDENCE_SLUG
    assert report_dir.is_relative_to(expected_root)
    assert video_scan_timeline_png(report_dir).exists()

    manifest = json.loads((report_dir / "phase2_evidence_manifest.json").read_text())
    assert manifest["schema"] == "phase2_scan_evidence"
    assert manifest["accepted_count"] > 0

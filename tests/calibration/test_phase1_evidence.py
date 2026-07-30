from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("opensfm")

from scene_recon.calibration.opensfm_evidence import (  # noqa: E402
    generate_phase1_opensfm_evidence,
    load_opensfm_regression_checks,
)
from scene_recon.calibration.paths import (
    PHASE1_EVIDENCE_SLUG,
    calibration_report_dir,
    covariance_correlation_png,
    opensfm_regression_json,
    parameter_lock_matrix_png,
    phase1_evidence_run_dir,
)


def test_generate_phase1_evidence_writes_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "calibration_report"
    artifacts = generate_phase1_opensfm_evidence(report_dir)

    assert parameter_lock_matrix_png(report_dir).is_file()
    assert covariance_correlation_png(report_dir).is_file()
    assert opensfm_regression_json(report_dir).is_file()
    assert artifacts["phase1_evidence_manifest_json"].is_file()

    checks = load_opensfm_regression_checks(opensfm_regression_json(report_dir))
    assert checks["stock_locks_aspect_ratio"] is True
    assert checks["stock_moves_focal"] is True
    assert checks["explicit_focal_locks_aspect_ratio"] is True
    assert checks["explicit_focal_moves_focal"] is True


def test_phase1_evidence_under_calibration_results_tree(tmp_path: Path) -> None:
    run_dir = phase1_evidence_run_dir(tmp_path, run_ts="20260729120000")
    report_dir = calibration_report_dir(run_dir)
    generate_phase1_opensfm_evidence(report_dir)

    expected_root = tmp_path / "calibration-results" / PHASE1_EVIDENCE_SLUG
    assert report_dir.is_relative_to(expected_root)
    assert parameter_lock_matrix_png(report_dir).exists()

    manifest = json.loads((report_dir / "phase1_evidence_manifest.json").read_text())
    assert manifest["schema"] == "phase1_opensfm_evidence"

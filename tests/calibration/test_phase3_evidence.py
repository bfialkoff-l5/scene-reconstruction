from __future__ import annotations

import json
from pathlib import Path

from scene_recon.calibration.pair_evidence import generate_phase3_motion_banks_evidence
from scene_recon.calibration.paths import (
    PHASE3_EVIDENCE_SLUG,
    cache_dir,
    calibration_banks_json,
    frames_csv,
    internal_dir,
    phase3_evidence_run_dir,
    previews_dir,
    summary_json,
)


def test_generate_phase3_evidence_writes_artifacts(tmp_path: Path) -> None:
    report_dir = tmp_path / "calibration_report"
    artifacts = generate_phase3_motion_banks_evidence(
        report_dir, width=320, height=240, synthetic=True
    )

    assert artifacts["flow_motion_timeline_png"].is_file()
    assert artifacts["selected_motion_windows_png"].is_file()
    assert artifacts["affine_residual_motion_map_png"].is_file()
    assert artifacts["bank_match_graphs_png"].is_file()
    assert artifacts["bank_feature_heatmaps_png"].is_file()
    assert artifacts["bank_motion_diversity_png"].is_file()
    assert artifacts["summary_json"].is_file()
    assert artifacts["frames_csv"].is_file()
    assert artifacts["selected_frames_video"].is_file()

    manifest = json.loads(artifacts["summary_json"].read_text())
    assert manifest["schema"] == "calibration_phase3_summary"
    assert manifest["bank_count"] > 0
    assert manifest["viable_bank_count"] >= 1
    assert len(manifest["outputs"]["contact_sheets"]) == manifest["viable_bank_count"]
    assert "active_bank_count" not in manifest


def test_phase3_evidence_under_calibration_results_tree(tmp_path: Path) -> None:
    run_dir = phase3_evidence_run_dir(tmp_path, run_ts="20260729160000")
    generate_phase3_motion_banks_evidence(
        data_root=tmp_path,
        run_ts="20260729160000",
        width=320,
        height=240,
        synthetic=True,
    )

    expected_root = tmp_path / "calibration-results" / PHASE3_EVIDENCE_SLUG
    assert run_dir.is_relative_to(expected_root)
    assert cache_dir(expected_root).is_dir()
    assert summary_json(run_dir).exists()
    assert frames_csv(run_dir).exists()
    assert previews_dir(run_dir).is_dir()
    assert calibration_banks_json(internal_dir(run_dir)).exists()
    assert {path.name for path in run_dir.iterdir() if not path.name.startswith(".")} == {
        "frames.csv",
        "previews",
        "summary.json",
    }

    manifest = json.loads(summary_json(run_dir).read_text())
    assert manifest["phase_health_passed"] or manifest["viable_bank_count"] >= 1

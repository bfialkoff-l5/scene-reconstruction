from __future__ import annotations

import json
from pathlib import Path

import pytest

from scene_recon.calibration.opensfm_dataset import BRANCH_BLIND, BRANCH_LAB_BASELINE, prepare_bank_project
from scene_recon.calibration.opensfm_metrics import Phase4GateThresholds, metrics_from_project
from scene_recon.calibration.phase4 import Phase4Params, run_phase4
from scene_recon.calibration.paths import (
    internal_dir,
    phase4_comparison_csv,
    phase4_summary_json,
    summary_json,
)


def _write_intrinsic_k(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "2274.31688,0,945.863866,,",
                "0,2276.21216,493.567277,,",
                "0,0,1,,",
                "-0.01915783,0.12972421,-0.01080202,-0.00100774,0.59895634",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _minimal_phase3_run(tmp_path: Path) -> tuple[Path, str]:
    from scene_recon.calibration.pair_evidence import generate_phase3_motion_banks_evidence
    from scene_recon.calibration.paths import PHASE3_EVIDENCE_SLUG

    run_ts = "20260730120000"
    generate_phase3_motion_banks_evidence(
        data_root=tmp_path,
        run_ts=run_ts,
        width=320,
        height=240,
        synthetic=True,
    )
    run_dir = tmp_path / "calibration-results" / PHASE3_EVIDENCE_SLUG / "runs" / run_ts
    return run_dir, PHASE3_EVIDENCE_SLUG


def test_prepare_bank_project_hardlinks_and_branch_isolation(tmp_path: Path) -> None:
    from scene_recon.calibration.fov import FovAxis, seed_intrinsics
    from scene_recon.calibration.frame_extract import extract_frames_cached

    video = tmp_path / "video.mp4"
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48))
    for index in range(6):
        writer.write(np.full((48, 64, 3), index, dtype=np.uint8))
    writer.release()

    extract = extract_frames_cached(
        video_path=video,
        video_sha256="deadbeef",
        width=64,
        height=48,
        frame_numbers=(1, 2, 3),
        cache_root=tmp_path / "cache",
    )
    blind = seed_intrinsics(width=64, height=48, fov_deg=70.0, axis=FovAxis.HORIZONTAL)
    lab = seed_intrinsics(width=64, height=48, fov_deg=72.0, axis=FovAxis.HORIZONTAL)
    identity = {"opensfm_commit": "test"}

    blind_layout, blind_manifest = prepare_bank_project(
        projects_root=tmp_path / "projects",
        bank_id="bank_01",
        branch=BRANCH_BLIND,
        tier="compact",
        frame_numbers=(1, 2, 3),
        extract_result=extract,
        intrinsics=blind,
        opensfm_identity=identity,
        shared_extract_fingerprint=extract.cache_key,
    )
    lab_layout, lab_manifest = prepare_bank_project(
        projects_root=tmp_path / "projects",
        bank_id="bank_01",
        branch=BRANCH_LAB_BASELINE,
        tier="compact",
        frame_numbers=(1, 2, 3),
        extract_result=extract,
        intrinsics=lab,
        opensfm_identity=identity,
        shared_extract_fingerprint=extract.cache_key,
    )

    blind_override = json.loads(
        (blind_layout.project_dir / "camera_models_overrides.json").read_text(encoding="utf-8")
    )
    lab_override = json.loads(
        (lab_layout.project_dir / "camera_models_overrides.json").read_text(encoding="utf-8")
    )
    assert blind_override != lab_override
    assert blind_manifest.parameters["branch_isolation"]["influences_blind"] is False
    assert lab_manifest.parameters["branch_isolation"]["uses_lab_intrinsics"] is True
    assert (blind_layout.project_dir / "image_list.txt").read_text(encoding="utf-8").splitlines() == [
        "images/000001.png",
        "images/000002.png",
        "images/000003.png",
    ]
    for image_name in ("000001.png", "000002.png", "000003.png"):
        blind_inode = (blind_layout.images_dir / image_name).stat().st_ino
        source_inode = (extract.images_dir / image_name).stat().st_ino
        assert blind_inode == source_inode


def test_run_phase4_dry_run_writes_compact_outputs(tmp_path: Path) -> None:
    run_dir, slug = _minimal_phase3_run(tmp_path)
    raw_dir = tmp_path / "raw" / slug
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_intrinsic_k(raw_dir / "intrinsicK.csv")

    result = run_phase4(
        data_root=tmp_path,
        slug=slug,
        phase3_run_dir=run_dir,
        params=Phase4Params(resume=False, lab_intrinsics_path=raw_dir / "intrinsicK.csv"),
        opensfm_available=False,
    )

    assert phase4_summary_json(run_dir).is_file()
    assert phase4_comparison_csv(run_dir).is_file()
    assert result.summary_path.is_file()
    summary = json.loads(phase4_summary_json(run_dir).read_text(encoding="utf-8"))
    assert summary["schema"] == "calibration_phase4_summary"
    assert summary["bank_activation_deferred"] is True
    assert summary["branch_isolation_verified"] is True
    merged = json.loads(summary_json(run_dir).read_text(encoding="utf-8"))
    assert "phase4" in merged
    visible = {path.name for path in run_dir.iterdir() if not path.name.startswith(".")}
    assert "phase4_summary.json" in visible
    assert "phase4_comparison.csv" in visible
    assert len(list(internal_dir(run_dir).glob("phase4/projects/*/*/*"))) > 0


def test_metrics_gate_detects_low_reconstruction(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "stats.json").write_text(
        json.dumps(
            {
                "reconstruction_statistics": [
                    {
                        "components": 2,
                        "reconstructed_shots_count": 2,
                        "reconstructed_points_count": 10,
                        "observations_count": 20,
                        "average_track_length": 2.0,
                        "histogram_track_length": {"2": 5},
                        "reprojection_error_pixels": 1.5,
                        "reprojection_histogram_pixels": [[5, 5], [0.0, 1.0, 2.0]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    metrics = metrics_from_project(
        project_dir=tmp_path,
        bank_id="bank_01",
        branch="blind",
        tier="compact",
        selected_frame_count=20,
        thresholds=Phase4GateThresholds(),
    )
    assert metrics.passed_local_gate is False
    assert "low_reconstructed_fraction" in metrics.failure_reasons

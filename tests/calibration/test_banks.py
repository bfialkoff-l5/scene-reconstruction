from __future__ import annotations

import json
from pathlib import Path

import pytest

from scene_recon.calibration.bank_evidence import run_phase3_motion_banks
from scene_recon.calibration.bank_health import BankHealthThresholds, Phase3HealthThresholds
from scene_recon.calibration.banks import BankCandidateParams, BankSelectionParams
from scene_recon.calibration.motion_synthetic import write_mixed_motion_video, write_static_video
from scene_recon.calibration.motion_timeline import MotionTimelineParams
from scene_recon.calibration.motion_windows import MotionWindowParams
from scene_recon.calibration.pair_geometry import PairGeometryParams
from scene_recon.calibration.pair_synthetic import write_translation_video
from scene_recon.calibration.paths import banks_dir, calibration_banks_json, internal_dir
from scene_recon.calibration.scan import ScanParams


SYNTH_SCAN = ScanParams(
    min_sharpness=0.05,
    min_features=15,
    min_occupancy_frac=0.15,
    min_edge_occupancy_frac=0.10,
    min_corner_occupancy_frac=0.15,
)


def _run_synthetic_pipeline(tmp_path: Path, video: Path, *, width: int = 320, height: int = 240):
    run_dir = tmp_path / "run"
    return run_phase3_motion_banks(
        video_path=video,
        width=width,
        height=height,
        run_dir=run_dir,
        scan_params=SYNTH_SCAN,
        motion_params=MotionTimelineParams(sample_hz=10.0, max_side=320),
        window_params=MotionWindowParams(window_s=3.0, hop_s=1.5, min_windows=2, max_windows=4),
        pair_params=PairGeometryParams(
            temporal_offsets_s=(0.5, 1.0),
            min_symmetric_matches=15,
            min_f_inliers=8,
            min_normalized_displacement=0.001,
        ),
        bank_candidate_params=BankCandidateParams(min_candidates=15, max_candidates=30, target_candidates=20),
        bank_selection_params=BankSelectionParams(frame_variants=(10, 15, 20), fallback_variant=20),
        phase_health_thresholds=Phase3HealthThresholds(min_viable_banks=1, target_viable_banks=2),
        slug_cache_dir=tmp_path / "slug",
        synthetic=True,
    )


def test_mixed_motion_produces_viable_banks(tmp_path: Path) -> None:
    video = tmp_path / "mixed.mp4"
    write_mixed_motion_video(video, width=320, height=240, fps=30.0)
    result = _run_synthetic_pipeline(tmp_path, video)
    banks = result["banks_result"].banks
    assert banks
    assert result["banks_result"].phase_health.viable_bank_count >= 1
    internal_root = internal_dir(result["artifacts"]["run_dir"])
    assert calibration_banks_json(internal_root).is_file()
    payload = json.loads(calibration_banks_json(internal_root).read_text())
    assert payload["schema"] == "calibration_banks"
    assert payload["version"] == "3"
    assert payload["viable_bank_count"] >= 1
    assert "active_bank_count" not in payload
    viable = [bank for bank in payload["banks"] if bank["status"] == "viable"]
    if viable:
        bank = viable[0]
        assert len(bank["variant_candidates"]) == 3
        assert {candidate["variant"] for candidate in bank["variant_candidates"]} == {10, 15, 20}
        assert "median_temporal_gap_s" in bank["variant_candidates"][0]


def test_static_video_fails_phase_health(tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    write_static_video(video, width=320, height=240, frame_count=90, fps=30.0)
    result = _run_synthetic_pipeline(tmp_path, video)
    assert result["banks_result"].phase_health.viable_bank_count == 0
    assert not result["banks_result"].phase_health.passed


def test_bank_outputs_include_per_bank_artifacts(tmp_path: Path) -> None:
    video = tmp_path / "translation.mp4"
    write_translation_video(video, width=320, height=240, frame_count=120, fps=30.0)
    result = _run_synthetic_pipeline(tmp_path, video)
    run_dir = result["artifacts"]["run_dir"]
    bank_root = banks_dir(internal_dir(run_dir))
    if not result["banks_result"].banks:
        pytest.skip("no banks selected for short translation clip")
    bank_dir = bank_root / result["banks_result"].banks[0].bank_id
    assert (bank_dir / "pair_edges.parquet").is_file()
    assert (bank_dir / "selection.csv").is_file()
    assert (bank_dir / "health.json").is_file()


def test_pipeline_is_deterministic(tmp_path: Path) -> None:
    video = tmp_path / "mixed.mp4"
    write_mixed_motion_video(video, width=320, height=240, fps=30.0)
    first = _run_synthetic_pipeline(tmp_path / "a", video)
    second = _run_synthetic_pipeline(tmp_path / "b", video)
    first_ids = [bank.bank_id for bank in first["banks_result"].banks if bank.health.passed]
    second_ids = [bank.bank_id for bank in second["banks_result"].banks if bank.health.passed]
    assert first_ids == second_ids

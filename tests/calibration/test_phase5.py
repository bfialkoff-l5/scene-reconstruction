from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scene_recon.calibration.opensfm_mask import brown_mask_for, validate_brown_mask
from scene_recon.calibration.phase5_guards import (
    GuardLimits,
    check_radial_foldover,
    check_validation_improvement,
)
from scene_recon.calibration.phase5_stages import (
    DEFAULT_SUPPORTED_PARAMETERS,
    PARAMETER_STATUS_UNSUPPORTED,
    initial_parameter_status,
    stage_attempt_mask,
    stage_solve_config,
    update_parameter_status,
)


def test_stage_masks_are_cumulative() -> None:
    accepted: list[int] = []
    for stage, expected_cumulative in (
        ("focal", brown_mask_for("focal")),
        ("aspect_ratio", brown_mask_for("focal", "aspect_ratio")),
        ("k1", brown_mask_for("focal", "aspect_ratio", "k1")),
        ("k2", brown_mask_for("focal", "aspect_ratio", "k1", "k2")),
    ):
        mask = stage_attempt_mask(accepted, stage)
        assert mask == expected_cumulative
        accepted = validate_brown_mask(mask)
    assert accepted == brown_mask_for("focal", "aspect_ratio", "k1", "k2")


def test_unsupported_stage_returns_none() -> None:
    supported = frozenset({"focal", "aspect_ratio", "k1", "k2", "c_x", "c_y"})
    assert stage_attempt_mask([], "k3", supported_parameters=supported) is None
    assert stage_attempt_mask([], "tangential", supported_parameters=supported) is None


def test_initial_parameter_status_marks_unsupported() -> None:
    supported = frozenset({"focal", "aspect_ratio", "k1", "k2", "c_x", "c_y"})
    status = initial_parameter_status(supported)
    assert status["k3"] == PARAMETER_STATUS_UNSUPPORTED
    assert status["p1"] == PARAMETER_STATUS_UNSUPPORTED


def test_update_parameter_status_rejects_failed_stage() -> None:
    status = initial_parameter_status(DEFAULT_SUPPORTED_PARAMETERS)
    updated = update_parameter_status(
        status,
        accepted_mask=brown_mask_for("focal"),
        stage="k1",
        accepted=False,
    )
    assert updated["k1"] == "rejected"


def test_validation_improvement_guard() -> None:
    ok = check_validation_improvement(
        train_median_before=1.0,
        train_median_after=1.05,
        held_out_median_before=1.1,
        held_out_median_after=1.05,
        limits=GuardLimits(max_train_reproj_increase_px=0.1),
    )
    assert ok.passed
    bad = check_validation_improvement(
        train_median_before=1.0,
        train_median_after=1.5,
        held_out_median_before=1.1,
        held_out_median_after=1.05,
        limits=GuardLimits(max_train_reproj_increase_px=0.1),
    )
    assert not bad.passed


def test_stage_solve_config_iterations_bounded() -> None:
    config = stage_solve_config("focal", [])
    assert config is not None
    assert 0 < config.max_iterations <= 60


def test_foldover_guard_detects_extreme_distortion() -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.opensfm_synthetic import make_brown_camera

    camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-1.2, 0.8, 0.0, 0.0, 0.0),
    )
    result = check_radial_foldover(camera, width=1600, height=1200)
    assert not result.passed


@pytest.mark.parametrize(
    ("scene_factory", "focal_tolerance"),
    [
        ("known_brown_recovery_scene", 0.08),
        ("wrong_fov_seed_scene", 0.25),
        ("focal_distortion_compensation_scene", 0.12),
    ],
)
def test_joint_staged_solver_recovers_intrinsics(
    scene_factory: str, focal_tolerance: float, tmp_path: Path
) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5_joint_ba import run_staged_solver
    from scene_recon.calibration.phase5_synthetic import parameter_error
    import scene_recon.calibration.phase5_synthetic as synthetic

    true_camera, _initial, state = getattr(synthetic, scene_factory)()
    solved = run_staged_solver(state, checkpoint_dir=tmp_path / "checkpoints")
    errors = parameter_error(solved.camera, true_camera)
    assert errors["focal"] < focal_tolerance
    assert errors["k1"] < 0.13


def test_foldover_stage_rolls_back(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5_joint_ba import solve_stage
    from scene_recon.calibration.phase5_synthetic import foldover_seed_scene

    _true, _initial, state = foldover_seed_scene()
    solved, result = solve_stage(state, stage="k1", checkpoint_dir=tmp_path)
    assert result.rolled_back or not result.accepted
    assert "radial" in " ".join(result.failure_reasons) or result.rolled_back


def test_unsupported_parameters_remain_zero(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5_joint_ba import run_staged_solver
    from scene_recon.calibration.phase5_synthetic import unsupported_parameters_scene

    _true, _initial, state = unsupported_parameters_scene()
    solved = run_staged_solver(
        state,
        checkpoint_dir=tmp_path,
        supported_parameters=frozenset({"focal", "aspect_ratio", "k1", "k2", "c_x", "c_y"}),
    )
    assert solved.parameter_status["k3"] == PARAMETER_STATUS_UNSUPPORTED
    assert abs(float(solved.camera.k3)) < 1e-12
    assert abs(float(solved.camera.p1)) < 1e-12
    assert abs(float(solved.camera.p2)) < 1e-12


def test_stage_checkpoints_are_written(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5_joint_ba import load_checkpoint, run_staged_solver
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene

    _true, _initial, state = known_brown_recovery_scene()
    checkpoint_dir = tmp_path / "checkpoints"
    run_staged_solver(state, checkpoint_dir=checkpoint_dir)
    bootstrap = load_checkpoint(checkpoint_dir / "bootstrap" / "checkpoint.json")
    assert bootstrap["schema"] == "phase5_checkpoint"
    assert bootstrap["stage"] == "bootstrap"


def test_phase5_summary_written(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5 import run_phase5
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene
    from scene_recon.calibration.paths import phase5_summary_json

    _true, _initial, state = known_brown_recovery_scene()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "phase4_summary.json").write_text(
        '{"schema":"calibration_phase4_summary","banks":[]}',
        encoding="utf-8",
    )
    result = run_phase5(run_dir=run_dir, initial_state=state)
    payload = phase5_summary_json(run_dir).read_text(encoding="utf-8")
    assert "calibration_phase5_summary" in payload
    assert result.succeeded
    assert result.candidate_intrinsics_path is not None
    assert result.candidate_intrinsics_path.is_file()


def test_multi_bank_multi_component_joint_solve(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.opensfm_covariance import read_camera_covariance_from_ba
    from scene_recon.calibration.opensfm_mask import brown_mask_for
    from scene_recon.calibration.phase5_joint_ba import (
        SHARED_CAMERA_ID,
        build_joint_ba,
        iter_components,
        run_staged_solver,
    )
    from scene_recon.calibration.phase5_stages import stage_solve_config
    from scene_recon.calibration.phase5_synthetic import (
        multi_bank_multi_component_scene,
        parameter_error,
    )

    true_camera, _initial, state = multi_bank_multi_component_scene()
    assert sum(len(bank.components) for bank in state.banks) == 4

    polish_config = stage_solve_config("polish", brown_mask_for("focal", "aspect_ratio", "k1", "k2"))
    assert polish_config is not None
    ba = build_joint_ba(state, polish_config)
    assert ba.get_gauge_fix_shots_count() == 4

    solved = run_staged_solver(state, checkpoint_dir=tmp_path / "checkpoints")
    errors = parameter_error(solved.camera, true_camera)
    assert errors["focal"] < 0.11
    assert errors["k1"] < 0.11

    polish_config = stage_solve_config("polish", brown_mask_for("focal", "aspect_ratio"))
    assert polish_config is not None
    polish_ba = build_joint_ba(solved, polish_config)
    polish_ba.run()
    assert polish_ba.has_camera_covariance(SHARED_CAMERA_ID)
    payload = read_camera_covariance_from_ba(polish_ba, SHARED_CAMERA_ID)
    assert payload["finite"]
    assert payload["valid"]
    assert len(iter_components(solved)) == 4
    if solved.covariance_validated:
        assert solved.validated_mask is not None


def test_bootstrap_updates_geometry_and_seeds_next_stage(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5_joint_ba import (
        apply_ba_result,
        build_joint_ba,
        iter_components,
        snapshot_geometry,
        solve_stage,
    )
    from scene_recon.calibration.phase5_stages import stage_solve_config
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene

    _true, _initial, state = known_brown_recovery_scene()
    before_geometry = snapshot_geometry(state)
    bootstrap_config = stage_solve_config("bootstrap", [])
    assert bootstrap_config is not None
    ba = build_joint_ba(state, bootstrap_config)
    ba.run()
    bootstrapped = apply_ba_result(state, ba)
    after_geometry = snapshot_geometry(bootstrapped)
    assert after_geometry.components != before_geometry.components

    focal_state, focal_result = solve_stage(
        bootstrapped,
        stage="focal",
        checkpoint_dir=tmp_path / "bootstrap_seed",
    )
    assert focal_result.accepted
    # Focal stage must start from bootstrap-adjusted geometry, not the initial seed.
    boot_component = iter_components(bootstrapped)[0]
    focal_component = iter_components(focal_state)[0]
    seed_component = iter_components(state)[0]
    first_id = next(iter(boot_component.points))
    assert np.allclose(focal_component.points[first_id], boot_component.points[first_id])
    assert not np.allclose(boot_component.points[first_id], seed_component.points[first_id])


def test_intrinsic_stages_jointly_move_geometry(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5_joint_ba import (
        run_staged_solver,
        snapshot_geometry,
        solve_stage,
    )
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene

    _true, _initial, state = known_brown_recovery_scene()
    bootstrapped, _ = solve_stage(state, stage="bootstrap", checkpoint_dir=tmp_path / "boot")
    geometry_after_bootstrap = snapshot_geometry(bootstrapped)
    solved = run_staged_solver(
        bootstrapped,
        checkpoint_dir=tmp_path / "intrinsic",
        stages=("focal", "aspect_ratio", "k1"),
    )
    geometry_after_intrinsic = snapshot_geometry(solved)
    assert geometry_after_intrinsic.components != geometry_after_bootstrap.components
    assert solved.accepted_mask == brown_mask_for("focal", "aspect_ratio", "k1")


def test_full_mask_covariance_rejects_and_rolls_back(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from unittest.mock import patch
    from scene_recon.calibration.phase5_joint_ba import solve_stage
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene
    from scene_recon.calibration.opensfm_mask import brown_mask_for

    _true, _initial, state = known_brown_recovery_scene()
    state.accepted_mask = brown_mask_for(
        "focal", "aspect_ratio", "k1", "k2", "k3", "p1", "p2", "c_x", "c_y"
    )

    with patch(
        "scene_recon.calibration.phase5_joint_ba.ba_has_camera_covariance",
        return_value=False,
    ):
        solved, result = solve_stage(state, stage="polish", checkpoint_dir=tmp_path)
    assert result.rolled_back or not result.accepted
    assert "missing_covariance" in result.failure_reasons
    assert not solved.covariance_validated


def test_invalid_final_polish_writes_no_candidate(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.paths import intrinsic_k_candidate
    from scene_recon.calibration.phase5 import Phase5Params, run_phase5
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene

    _true, _initial, state = known_brown_recovery_scene()
    state.covariance_validated = False
    run_dir = tmp_path / "failed_run"
    run_dir.mkdir()
    (run_dir / "phase4_summary.json").write_text(
        '{"schema":"calibration_phase4_summary","banks":[]}',
        encoding="utf-8",
    )
    with patch("scene_recon.calibration.phase5.run_staged_solver", return_value=state):
        result = run_phase5(
            run_dir=run_dir,
            params=Phase5Params(resume=False),
            initial_state=state,
        )
    assert not result.succeeded
    assert result.candidate_intrinsics_path is None
    assert not intrinsic_k_candidate(run_dir).is_file()


def test_resume_hit_and_fingerprint_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.phase5 import Phase5Params
    from scene_recon.calibration.phase5_joint_ba import run_staged_solver
    from scene_recon.calibration.phase5_resume import (
        build_resume_fingerprint,
        read_resume_fingerprint,
        resolve_resume_start,
    )
    from scene_recon.calibration.phase5_stages import PHASE5_STAGE_ORDER
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene

    _true, _initial, state = known_brown_recovery_scene()
    checkpoint_dir = tmp_path / "checkpoints"
    partial = run_staged_solver(
        state,
        checkpoint_dir=checkpoint_dir,
        stages=("bootstrap", "focal"),
    )
    phase4_summary = {"schema": "calibration_phase4_summary", "banks": []}
    fingerprint = build_resume_fingerprint(
        phase4_summary=phase4_summary,
        state=state,
        parameters=Phase5Params(resume=True).to_dict(),
        stage_schedule=PHASE5_STAGE_ORDER,
    )
    restored, start_index, _ = resolve_resume_start(
        checkpoint_dir=checkpoint_dir,
        fingerprint=fingerprint,
        state=state,
        resume=True,
        stage_schedule=PHASE5_STAGE_ORDER,
    )
    assert start_index == PHASE5_STAGE_ORDER.index("aspect_ratio")
    assert restored.accepted_mask == partial.accepted_mask

    mismatched = build_resume_fingerprint(
        phase4_summary=phase4_summary,
        state=state,
        parameters={**Phase5Params(resume=True).to_dict(), "held_out_seed": 99},
        stage_schedule=PHASE5_STAGE_ORDER,
    )
    _, mismatch_index, _ = resolve_resume_start(
        checkpoint_dir=checkpoint_dir,
        fingerprint=mismatched,
        state=state,
        resume=True,
        stage_schedule=PHASE5_STAGE_ORDER,
    )
    assert mismatch_index == 0
    stored = read_resume_fingerprint(checkpoint_dir / "resume_fingerprint.json")
    assert stored == mismatched.to_dict()


def test_conditioned_synthetic_produces_candidate(tmp_path: Path) -> None:
    pytest.importorskip("opensfm")
    from scene_recon.calibration.paths import intrinsic_k_candidate
    from scene_recon.calibration.phase5 import Phase5Params, run_phase5
    from scene_recon.calibration.phase5_synthetic import known_brown_recovery_scene

    _true, _initial, state = known_brown_recovery_scene()
    run_dir = tmp_path / "good_run"
    run_dir.mkdir()
    (run_dir / "phase4_summary.json").write_text(
        '{"schema":"calibration_phase4_summary","banks":[]}',
        encoding="utf-8",
    )
    result = run_phase5(
        run_dir=run_dir,
        params=Phase5Params(resume=False),
        initial_state=state,
    )
    assert result.succeeded
    assert result.candidate_intrinsics_path is not None
    assert intrinsic_k_candidate(run_dir).is_file()


def test_multi_bank_pruned_export_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opensfm")
    import json

    from scene_recon.calibration.intrinsics_io import (
        OpenSfMBrownParams,
        load_intrinsic_k_strict,
    )
    from scene_recon.calibration.opensfm_mask import BROWN_PARAM_INDEX
    from scene_recon.calibration.paths import phase5_summary_json
    from scene_recon.calibration.phase5 import Phase5Params, run_phase5
    from scene_recon.calibration import phase5_joint_ba
    from scene_recon.calibration.phase5_stages import (
        DISTORTION_ZERO_WHEN_EXCLUDED,
        PARAMETER_STATUS_ACCEPTED,
        PARAMETER_STATUS_REJECTED,
        fixed_parameter_value,
    )
    from scene_recon.calibration.phase5_synthetic import multi_bank_multi_component_scene

    _true, _initial, state = multi_bank_multi_component_scene()
    original_has_covariance = phase5_joint_ba.ba_has_camera_covariance
    full_mask_checks = 0

    def force_full_polish_prune(ba, camera_id: str) -> bool:
        nonlocal full_mask_checks
        mask = ba.get_camera_brown_parameter_optimize_mask(camera_id)
        if len(mask) == 6:
            full_mask_checks += 1
            if full_mask_checks > 1:
                return False
        return original_has_covariance(ba, camera_id)

    monkeypatch.setattr(
        phase5_joint_ba,
        "ba_has_camera_covariance",
        force_full_polish_prune,
    )
    run_dir = tmp_path / "pruned_export"
    run_dir.mkdir()
    (run_dir / "phase4_summary.json").write_text(
        '{"schema":"calibration_phase4_summary","banks":[]}',
        encoding="utf-8",
    )
    result = run_phase5(
        run_dir=run_dir,
        params=Phase5Params(resume=False),
        initial_state=state,
    )
    assert result.succeeded
    assert result.candidate_intrinsics_path is not None
    summary = json.loads(phase5_summary_json(run_dir).read_text(encoding="utf-8"))
    validated_mask = summary["validated_mask"]
    pruned_from_mask = summary["pruned_from_mask"]
    prune_attempts = summary["prune_attempts"]
    assert validated_mask
    assert pruned_from_mask
    assert prune_attempts
    assert set(validated_mask) < set(pruned_from_mask)

    successful = [attempt for attempt in prune_attempts if attempt["covariance_validated"]]
    assert successful
    last_success = successful[-1]
    assert last_success["candidate_mask"] == validated_mask

    final_camera = summary["final_camera"]
    assert final_camera == last_success["camera_params"]

    validated = set(validated_mask)
    bank = state.banks[0]
    csv_intrinsics = load_intrinsic_k_strict(
        result.candidate_intrinsics_path,
        width=bank.width,
        height=bank.height,
    )
    csv_normalized = OpenSfMBrownParams.from_pixel(csv_intrinsics)

    for name in ("k1", "k2", "k3", "p1", "p2", "focal", "aspect_ratio", "c_x", "c_y"):
        index = BROWN_PARAM_INDEX[name]
        if index in validated:
            assert summary["parameter_status"][name] == PARAMETER_STATUS_ACCEPTED
            assert abs(final_camera[name] - getattr(csv_normalized, name)) < 1e-5
            continue
        expected = summary["exported_fixed_values"][name]
        assert abs(final_camera[name] - expected) < 1e-9
        assert abs(getattr(csv_normalized, name) - expected) < 1e-5
        if index in pruned_from_mask:
            assert summary["parameter_status"][name] == PARAMETER_STATUS_REJECTED
        if name in DISTORTION_ZERO_WHEN_EXCLUDED:
            assert abs(expected) < 1e-12
            assert abs(final_camera[name]) < 1e-9
            if name == "k1":
                assert abs(csv_intrinsics.k1) < 1e-9

    assert len(prune_attempts) > 1
    assert any(not attempt["covariance_validated"] for attempt in prune_attempts)

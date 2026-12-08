from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scene_recon.calibration.intrinsics_io import OpenSfMBrownParams
from scene_recon.calibration.manifest import Phase5Manifest
from scene_recon.calibration.opensfm_dataset import BRANCH_BLIND
from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES
from scene_recon.calibration.opensfm_runner import opensfm_identity
from scene_recon.calibration.opensfm_synthetic import brown_params
from scene_recon.calibration.paths import (
    calibration_report_dir,
    intrinsic_k_candidate,
    phase5_internal_dir,
    phase5_report_dir,
    phase5_summary_json,
    write_json_atomic,
)
from scene_recon.calibration.phase5_guards import GuardLimits
from scene_recon.calibration.phase5_joint_ba import (
    JointSolveState,
    load_bank_from_project,
    run_staged_solver,
)
from scene_recon.calibration.phase5_previews import generate_phase5_report
from scene_recon.calibration.phase5_resume import build_resume_fingerprint, resolve_resume_start
from scene_recon.calibration.phase5_stages import (
    DEFAULT_SUPPORTED_PARAMETERS,
    PHASE5_STAGE_ORDER,
    PARAMETER_STATUS_UNSUPPORTED,
    initial_parameter_status,
)

PHASE5_VERSION = "1.0.0"


@dataclass(frozen=True)
class Phase5Params:
    supported_parameters: frozenset[str] = DEFAULT_SUPPORTED_PARAMETERS
    held_out_fraction: float = 0.1
    held_out_seed: int = 17
    guard_limits: GuardLimits = GuardLimits()
    resume: bool = True
    max_banks: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported_parameters": sorted(self.supported_parameters),
            "held_out_fraction": self.held_out_fraction,
            "held_out_seed": self.held_out_seed,
            "guard_limits": asdict(self.guard_limits),
            "resume": self.resume,
            "max_banks": self.max_banks,
            "phase5_version": PHASE5_VERSION,
        }


@dataclass(frozen=True)
class Phase5Result:
    run_dir: Path
    summary_path: Path
    manifest_path: Path
    candidate_intrinsics_path: Path | None
    report_dir: Path
    elapsed_s: float
    succeeded: bool


def load_phase4_summary(run_dir: Path) -> dict[str, Any]:
    path = phase5_summary_json(run_dir).parent / "phase4_summary.json"
    if not path.is_file():
        path = run_dir / "phase4_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Phase 4 summary not found near {run_dir}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "calibration_phase4_summary":
        raise ValueError(f"unexpected summary schema in {path}")
    return payload


def _stage_history_payload(state: JointSolveState) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for result in state.stage_history:
        history.append(
            {
                "stage": result.stage,
                "accepted": result.accepted,
                "rolled_back": result.rolled_back,
                "attempt_mask": result.attempt_mask,
                "accepted_mask": result.accepted_mask,
                "parameter_status": dict(result.parameter_status),
                "failure_reasons": list(result.failure_reasons),
                "train_median_px": result.train_median_px,
                "held_out_median_px": result.held_out_median_px,
                "objective_before": result.objective_before,
                "objective_after": result.objective_after,
                "checkpoint_path": result.checkpoint_path,
                "camera": dict(result.camera_params),
            }
        )
    return history


def _write_candidate_intrinsics(path: Path, state: JointSolveState) -> Path:
    bank = state.banks[0]
    params = OpenSfMBrownParams(
        k1=float(state.camera.k1),
        k2=float(state.camera.k2),
        k3=float(state.camera.k3),
        p1=float(state.camera.p1),
        p2=float(state.camera.p2),
        focal=float(state.camera.focal),
        aspect_ratio=float(state.camera.aspect_ratio),
        c_x=float(state.camera.principal_point[0]),
        c_y=float(state.camera.principal_point[1]),
    )
    pixel = params.to_pixel(width=bank.width, height=bank.height)
    from scene_recon.calibration.intrinsics_io import write_intrinsic_k

    write_intrinsic_k(path, pixel)
    return path


def build_initial_state_from_phase4(
    phase4_summary: dict[str, Any],
    *,
    params: Phase5Params,
) -> JointSolveState:
    from scene_recon.calibration.phase5_joint_ba import assign_held_out_observations

    banks: list[Any] = []
    seed_camera = None
    for bank_result in phase4_summary["banks"]:
        branch = bank_result["branches"][BRANCH_BLIND]
        if not branch["metrics"]["passed_local_gate"]:
            continue
        project_dir = Path(branch["project_dir"])
        bank_state = load_bank_from_project(project_dir, bank_id=bank_result["bank_id"])
        banks.append(bank_state)
        bank_seed_camera = _load_verified_blind_seed(project_dir)
        if seed_camera is None:
            seed_camera = bank_seed_camera
        elif not np.allclose(
            brown_params(seed_camera),
            brown_params(bank_seed_camera),
            rtol=0.0,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Phase 4 blind camera seed differs across banks: {project_dir}"
            )
        if params.max_banks is not None and len(banks) >= params.max_banks:
            break
    if not banks:
        raise RuntimeError("no passing Phase 4 blind banks available for Phase 5")
    if seed_camera is None:
        raise RuntimeError("unable to determine seed camera from Phase 4 banks")

    camera = deepcopy(seed_camera)
    banks_tuple = assign_held_out_observations(
        tuple(banks),
        held_out_fraction=params.held_out_fraction,
        seed=params.held_out_seed,
    )
    return JointSolveState(
        banks=banks_tuple,
        camera=camera,
        camera_prior=deepcopy(seed_camera),
        seed_camera=deepcopy(seed_camera),
        accepted_mask=[],
        parameter_status=initial_parameter_status(params.supported_parameters),
        stage_history=[],
    )


def _load_verified_blind_seed(project_dir: Path):
    from opensfm.dataset import DataSet

    data = DataSet(str(project_dir))
    reconstructions = data.load_reconstruction()
    used_cameras = {
        shot.camera.id: shot.camera
        for reconstruction in reconstructions
        for shot in reconstruction.shots.values()
    }
    if len(used_cameras) != 1:
        raise RuntimeError(
            f"expected exactly one camera used by Phase 4 blind shots in {project_dir}, "
            f"got {sorted(used_cameras)}"
        )

    manifest = json.loads(
        (project_dir / "project_manifest.json").read_text(encoding="utf-8")
    )
    expected_camera_id = str(manifest["camera_id"])
    if set(used_cameras) != {expected_camera_id}:
        raise RuntimeError(
            f"Phase 4 blind shots use {sorted(used_cameras)}, expected {expected_camera_id!r}"
        )

    expected = manifest["parameters"]["brown_mapping"]["opensfm"]
    expected_params = np.asarray(
        [
            expected["k1"],
            expected["k2"],
            expected["k3"],
            expected["p1"],
            expected["p2"],
            expected["focal"],
            expected["aspect_ratio"],
            expected["c_x"],
            expected["c_y"],
        ],
        dtype=float,
    )
    camera = used_cameras[expected_camera_id]
    if not np.allclose(
        brown_params(camera),
        expected_params,
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            f"Phase 4 blind camera differs from declared FOV seed in {project_dir}"
        )
    return deepcopy(camera)


def run_phase5(
    *,
    run_dir: Path,
    params: Phase5Params | None = None,
    initial_state: JointSolveState | None = None,
) -> Phase5Result:
    params = params or Phase5Params()
    phase4_summary = load_phase4_summary(run_dir)
    start = time.perf_counter()

    internal_dir = phase5_internal_dir(run_dir)
    checkpoint_dir = internal_dir / "checkpoints"
    report_dir = phase5_report_dir(run_dir)
    public_report_dir = calibration_report_dir(run_dir)
    internal_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    public_report_dir.mkdir(parents=True, exist_ok=True)
    archived_candidate = _archive_existing_candidate(run_dir, internal_dir)

    state = initial_state or build_initial_state_from_phase4(phase4_summary, params=params)
    fingerprint = build_resume_fingerprint(
        phase4_summary=phase4_summary,
        state=state,
        parameters=params.to_dict(),
        stage_schedule=PHASE5_STAGE_ORDER,
    )
    state, start_stage_index, fingerprint_payload = resolve_resume_start(
        checkpoint_dir=checkpoint_dir,
        fingerprint=fingerprint,
        state=state,
        resume=params.resume,
        stage_schedule=PHASE5_STAGE_ORDER,
    )
    state = run_staged_solver(
        state,
        checkpoint_dir=checkpoint_dir,
        supported_parameters=params.supported_parameters,
        guard_limits=params.guard_limits,
        stages=PHASE5_STAGE_ORDER,
        resume_fingerprint=fingerprint_payload,
        start_stage_index=start_stage_index,
    )

    stage_history = _stage_history_payload(state)
    report_artifacts = generate_phase5_report(public_report_dir, state=state, stage_history=stage_history)
    candidate_path: Path | None = None
    if state.covariance_validated:
        candidate_path = _write_candidate_intrinsics(intrinsic_k_candidate(run_dir), state)

    elapsed_s = time.perf_counter() - start
    succeeded = bool(state.covariance_validated)
    summary_payload = {
        "schema": "calibration_phase5_summary",
        "phase5_version": PHASE5_VERSION,
        "phase4_run_dir": str(run_dir),
        "phase4_run_ts": run_dir.name,
        "slug": phase4_summary.get("slug"),
        "bank_count": len(state.banks),
        "accepted_mask": list(state.accepted_mask),
        "validated_mask": list(state.validated_mask) if state.validated_mask is not None else None,
        "pruned_from_mask": list(state.pruned_from_mask) if state.pruned_from_mask is not None else None,
        "prune_attempts": list(state.prune_attempts) if state.prune_attempts is not None else None,
        "exported_fixed_values": (
            dict(state.exported_fixed_values) if state.exported_fixed_values is not None else None
        ),
        "covariance_validated": state.covariance_validated,
        "succeeded": succeeded,
        "parameter_status": dict(state.parameter_status),
        "unsupported_fixed_at_zero": [
            name
            for name, status in state.parameter_status.items()
            if status == PARAMETER_STATUS_UNSUPPORTED
        ],
        "stage_history": [
            {key: value for key, value in entry.items() if key != "camera_object"}
            for entry in stage_history
        ],
        "final_camera": {
            name: float(brown_params(state.camera)[index])
            for index, name in enumerate(BROWN_PARAM_NAMES)
        },
        "candidate_intrinsics_path": str(candidate_path) if candidate_path is not None else None,
        "archived_previous_candidate": (
            str(archived_candidate) if archived_candidate is not None else None
        ),
        "report_artifacts": report_artifacts,
        "opensfm_identity": opensfm_identity(),
        "elapsed_s": elapsed_s,
        "parameters": params.to_dict(),
        "joint_solve": True,
    }
    summary_path = phase5_summary_json(run_dir)
    write_json_atomic(summary_path, summary_payload)

    manifest = Phase5Manifest(
        version=Phase5Manifest.current_version(),
        phase4_run_dir=str(run_dir),
        phase4_run_ts=run_dir.name,
        created_at=datetime.now(timezone.utc),
        opensfm_identity=opensfm_identity(),
        bank_ids=[bank.bank_id for bank in state.banks],
        stage_history=summary_payload["stage_history"],
        accepted_mask=list(state.accepted_mask),
        parameter_status=dict(state.parameter_status),
        parameters=params.to_dict(),
    )
    manifest_path = internal_dir / "phase5_manifest.json"
    write_json_atomic(manifest_path, manifest.to_dict())

    phase4_summary_path = run_dir / "phase4_summary.json"
    if phase4_summary_path.is_file() and succeeded:
        merged = json.loads(phase4_summary_path.read_text(encoding="utf-8"))
        merged["phase5"] = {
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary_path": str(summary_path),
            "candidate_intrinsics_path": str(candidate_path),
            "bank_count": len(state.banks),
            "accepted_mask": list(state.accepted_mask),
            "validated_mask": list(state.validated_mask) if state.validated_mask is not None else None,
            "covariance_validated": state.covariance_validated,
        }
        write_json_atomic(phase4_summary_path, merged)

    return Phase5Result(
        run_dir=run_dir,
        summary_path=summary_path,
        manifest_path=manifest_path,
        candidate_intrinsics_path=candidate_path,
        report_dir=public_report_dir,
        elapsed_s=elapsed_s,
        succeeded=succeeded,
    )


def _archive_existing_candidate(run_dir: Path, internal_dir: Path) -> Path | None:
    candidate = intrinsic_k_candidate(run_dir)
    if not candidate.is_file():
        return None
    archive_dir = internal_dir / "archived_candidates"
    archive_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archived = archive_dir / f"intrinsicK.candidate.{timestamp}.csv"
    candidate.replace(archived)
    return archived

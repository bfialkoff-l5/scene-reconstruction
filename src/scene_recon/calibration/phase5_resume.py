from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES
from scene_recon.calibration.opensfm_runner import opensfm_identity
from scene_recon.calibration.opensfm_synthetic import brown_params
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.phase5_joint_ba import (
    JointSolveState,
    iter_components,
    load_checkpoint,
    restore_state_from_checkpoint,
)
from scene_recon.calibration.phase5_stages import PHASE5_STAGE_ORDER


@dataclass(frozen=True)
class Phase5ResumeFingerprint:
    phase4_summary_sha256: str
    bank_project_identities: tuple[tuple[str, str], ...]
    stage_schedule: tuple[str, ...]
    held_out_fraction: float
    held_out_seed: int
    supported_parameters: tuple[str, ...]
    opensfm_identity: dict[str, Any]
    parameters_sha256: str
    seed_camera_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase4_summary_sha256": self.phase4_summary_sha256,
            "bank_project_identities": list(self.bank_project_identities),
            "stage_schedule": list(self.stage_schedule),
            "held_out_fraction": self.held_out_fraction,
            "held_out_seed": self.held_out_seed,
            "supported_parameters": list(self.supported_parameters),
            "opensfm_identity": self.opensfm_identity,
            "parameters_sha256": self.parameters_sha256,
            "seed_camera_sha256": self.seed_camera_sha256,
        }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(encoded)


def geometry_identity(state: JointSolveState) -> str:
    parts: list[str] = []
    for component in iter_components(state):
        parts.append(component.component_id)
        for shot_id in sorted(component.shots):
            origin = component.shots[shot_id].get_origin()
            parts.append(f"{shot_id}:{origin.tolist()}")
        for point_id in sorted(component.points):
            parts.append(f"{point_id}:{component.points[point_id].tolist()}")
    camera = brown_params(state.camera).tolist()
    parts.append(f"camera:{camera}")
    return _sha256_bytes("\n".join(parts).encode("utf-8"))


def build_resume_fingerprint(
    *,
    phase4_summary: dict[str, Any],
    state: JointSolveState,
    parameters: dict[str, Any],
    stage_schedule: tuple[str, ...] = PHASE5_STAGE_ORDER,
) -> Phase5ResumeFingerprint:
    bank_identities: list[tuple[str, str]] = []
    for bank_result in phase4_summary.get("banks", []):
        branch = bank_result["branches"]["blind"]
        if not branch["metrics"]["passed_local_gate"]:
            continue
        bank_identities.append((bank_result["bank_id"], str(branch["project_dir"])))
    bank_identities.sort()
    seed_camera = brown_params(state.seed_camera).tolist()
    return Phase5ResumeFingerprint(
        phase4_summary_sha256=_sha256_json(phase4_summary),
        bank_project_identities=tuple(bank_identities),
        stage_schedule=stage_schedule,
        held_out_fraction=float(parameters["held_out_fraction"]),
        held_out_seed=int(parameters["held_out_seed"]),
        supported_parameters=tuple(sorted(parameters["supported_parameters"])),
        opensfm_identity=opensfm_identity(),
        parameters_sha256=_sha256_json(parameters),
        seed_camera_sha256=_sha256_json(seed_camera),
    )


def write_resume_fingerprint(path: Path, fingerprint: Phase5ResumeFingerprint) -> Path:
    write_json_atomic(path, fingerprint.to_dict())
    return path


def read_resume_fingerprint(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_last_accepted_checkpoint(
    checkpoint_dir: Path,
    *,
    stage_schedule: tuple[str, ...],
) -> tuple[str, Path] | None:
    for stage in reversed(stage_schedule):
        path = checkpoint_dir / stage / "checkpoint.json"
        if not path.is_file():
            continue
        payload = load_checkpoint(path)
        if payload.get("accepted"):
            return stage, path
    return None


def stage_index(stage: str, stage_schedule: tuple[str, ...]) -> int:
    try:
        return stage_schedule.index(stage)
    except ValueError as exc:
        raise ValueError(f"unknown stage {stage!r}") from exc


def resolve_resume_start(
    *,
    checkpoint_dir: Path,
    fingerprint: Phase5ResumeFingerprint,
    state: JointSolveState,
    resume: bool,
    stage_schedule: tuple[str, ...] = PHASE5_STAGE_ORDER,
) -> tuple[JointSolveState, int, dict[str, Any]]:
    fingerprint_payload = fingerprint.to_dict()
    fingerprint_path = checkpoint_dir / "resume_fingerprint.json"
    stored = read_resume_fingerprint(fingerprint_path) if fingerprint_path.is_file() else None

    if not resume:
        write_resume_fingerprint(fingerprint_path, fingerprint)
        return state, 0, fingerprint_payload

    if stored is not None and stored != fingerprint_payload:
        write_resume_fingerprint(fingerprint_path, fingerprint)
        return state, 0, fingerprint_payload

    if stored is None:
        write_resume_fingerprint(fingerprint_path, fingerprint)

    last = find_last_accepted_checkpoint(checkpoint_dir, stage_schedule=stage_schedule)
    if last is None:
        return state, 0, fingerprint_payload

    last_stage, checkpoint_path = last
    payload = load_checkpoint(checkpoint_path)
    if payload.get("resume_fingerprint") not in (None, fingerprint_payload):
        if payload.get("resume_fingerprint") != fingerprint_payload:
            return state, 0, fingerprint_payload
    if payload.get("geometry_snapshot") is None:
        return state, 0, fingerprint_payload

    restored = restore_state_from_checkpoint(state, payload)
    start_index = stage_index(last_stage, stage_schedule) + 1
    if start_index >= len(stage_schedule):
        return restored, start_index, fingerprint_payload
    return restored, start_index, fingerprint_payload

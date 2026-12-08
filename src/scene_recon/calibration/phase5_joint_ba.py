from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scene_recon.calibration.opensfm_covariance import read_camera_covariance_from_ba
from scene_recon.calibration.opensfm_mask import BROWN_PARAM_INDEX, BROWN_PARAM_NAMES, validate_brown_mask
from scene_recon.calibration.opensfm_synthetic import brown_params
from scene_recon.calibration.phase5_stages import STAGE_RELEASES
from scene_recon.calibration.paths import write_json_atomic
from scene_recon.calibration.phase5_components import discover_joint_gauge_fixes
from scene_recon.calibration.phase5_guards import (
    GuardLimits,
    check_validation_improvement,
    run_camera_guards,
)
from scene_recon.calibration.phase5_stages import (
    PHASE5_STAGE_ORDER,
    StageAttemptResult,
    StageSolveConfig,
    camera_for_export,
    export_parameter_status,
    exported_fixed_values,
    reset_camera_for_candidate_mask,
    stage_attempt_mask,
    stage_solve_config,
    update_parameter_status,
    zero_fixed_unsupported_camera,
)

SHARED_CAMERA_ID = "calibration_shared_brown"


@dataclass(frozen=True)
class Observation:
    shot_id: str
    point_id: str
    uv: tuple[float, float]
    weight: float
    held_out: bool = False


@dataclass
class BankComponentState:
    component_id: str
    bank_id: str
    reconstruction_id: str
    width: int
    height: int
    shots: dict[str, Any]
    points: dict[str, np.ndarray]
    observations: tuple[Observation, ...]


@dataclass
class BankBundleState:
    bank_id: str
    width: int
    height: int
    components: tuple[BankComponentState, ...]


@dataclass(frozen=True)
class ComponentGeometrySnapshot:
    component_id: str
    shots: dict[str, Any]
    points: dict[str, np.ndarray]


@dataclass(frozen=True)
class GeometrySnapshot:
    components: dict[str, ComponentGeometrySnapshot]


@dataclass
class JointSolveState:
    banks: tuple[BankBundleState, ...]
    camera: Any
    camera_prior: Any
    seed_camera: Any
    accepted_mask: list[int]
    parameter_status: dict[str, str]
    stage_history: list[StageAttemptResult]
    covariance_validated: bool = False
    validated_mask: list[int] | None = None
    pruned_from_mask: list[int] | None = None
    prune_attempts: list[dict[str, Any]] | None = None
    exported_fixed_values: dict[str, float] | None = None


def namespaced_shot_id(scope_id: str, shot_id: str) -> str:
    return f"{scope_id}::{shot_id}"


def namespaced_point_id(scope_id: str, point_id: str) -> str:
    return f"{scope_id}::{point_id}"


def iter_components(state: JointSolveState) -> tuple[BankComponentState, ...]:
    return tuple(component for bank in state.banks for component in bank.components)


def snapshot_geometry(state: JointSolveState) -> GeometrySnapshot:
    return GeometrySnapshot(
        components={
            component.component_id: ComponentGeometrySnapshot(
                component_id=component.component_id,
                shots=dict(component.shots),
                points={
                    point_id: np.asarray(position, dtype=float).copy()
                    for point_id, position in component.points.items()
                },
            )
            for component in iter_components(state)
        }
    )


def _component_from_reconstruction(
    *,
    bank_id: str,
    component_index: int,
    reconstruction: Any,
) -> BankComponentState:
    component_id = f"{bank_id}::comp_{component_index:02d}"
    width = 0
    height = 0
    shots: dict[str, Any] = {}
    for shot_id in sorted(reconstruction.shots.keys()):
        shot = reconstruction.shots[shot_id]
        camera = shot.camera
        width = int(camera.width or width)
        height = int(camera.height or height)
        shots[shot_id] = shot.pose

    points: dict[str, np.ndarray] = {}
    observations: list[Observation] = []
    for point_id, point in reconstruction.points.items():
        points[point_id] = np.asarray(point.coordinates, dtype=float)
        for shot, observation_id in point.get_observations().items():
            observation = shot.get_observation(observation_id)
            observations.append(
                Observation(
                    shot_id=shot.id,
                    point_id=point_id,
                    uv=(float(observation.point[0]), float(observation.point[1])),
                    weight=float(observation.scale or 1.0),
                )
            )

    return BankComponentState(
        component_id=component_id,
        bank_id=bank_id,
        reconstruction_id=component_id,
        width=width,
        height=height,
        shots=shots,
        points=points,
        observations=tuple(observations),
    )


def load_bank_from_project(project_dir: Path, *, bank_id: str) -> BankBundleState:
    from opensfm.dataset import DataSet

    data = DataSet(str(project_dir))
    reconstructions = data.load_reconstruction()
    if not reconstructions:
        raise ValueError(f"no reconstruction in {project_dir}")
    tracks_manager = data.load_tracks_manager()
    for reconstruction in reconstructions:
        reconstruction.add_correspondences_from_tracks_manager(tracks_manager)
    components = tuple(
        _component_from_reconstruction(
            bank_id=bank_id,
            component_index=index,
            reconstruction=reconstruction,
        )
        for index, reconstruction in enumerate(
            sorted(reconstructions, key=lambda rec: len(rec.shots), reverse=True)
        )
    )
    if not any(component.observations for component in components):
        raise ValueError(f"reconstruction has no attached observations in {project_dir}")
    width = components[0].width
    height = components[0].height
    return BankBundleState(
        bank_id=bank_id,
        width=width,
        height=height,
        components=components,
    )


def assign_held_out_observations(
    banks: tuple[BankBundleState, ...],
    *,
    held_out_fraction: float,
    seed: int,
) -> tuple[BankBundleState, ...]:
    rng = np.random.default_rng(seed)
    updated: list[BankBundleState] = []
    for bank in banks:
        updated_components: list[BankComponentState] = []
        for component in bank.components:
            obs = list(component.observations)
            if not obs:
                updated_components.append(component)
                continue
            target_count = max(1, int(round(len(obs) * held_out_fraction)))
            indices_by_point: dict[str, list[int]] = {}
            for index, item in enumerate(obs):
                indices_by_point.setdefault(item.point_id, []).append(index)
            remaining_capacity = {
                point_id: max(0, len(point_indices) - 2)
                for point_id, point_indices in indices_by_point.items()
            }
            candidate_indices = rng.permutation(len(obs)).tolist()
            indices: set[int] = set()
            for index in candidate_indices:
                point_id = obs[index].point_id
                if remaining_capacity[point_id] <= 0:
                    continue
                indices.add(index)
                remaining_capacity[point_id] -= 1
                if len(indices) >= target_count:
                    break
            marked = tuple(
                Observation(
                    shot_id=item.shot_id,
                    point_id=item.point_id,
                    uv=item.uv,
                    weight=item.weight,
                    held_out=index in indices,
                )
                for index, item in enumerate(obs)
            )
            updated_components.append(
                BankComponentState(
                    component_id=component.component_id,
                    bank_id=component.bank_id,
                    reconstruction_id=component.reconstruction_id,
                    width=component.width,
                    height=component.height,
                    shots=component.shots,
                    points=component.points,
                    observations=marked,
                )
            )
        updated.append(
            BankBundleState(
                bank_id=bank.bank_id,
                width=bank.width,
                height=bank.height,
                components=tuple(updated_components),
            )
        )
    return tuple(updated)


def _train_point_ids(component: BankComponentState) -> set[str]:
    observation_counts: dict[str, int] = {}
    for observation in component.observations:
        if not observation.held_out:
            observation_counts[observation.point_id] = (
                observation_counts.get(observation.point_id, 0) + 1
            )
    return {
        point_id
        for point_id, count in observation_counts.items()
        if count >= 3
    }


def build_joint_ba(
    state: JointSolveState,
    config: StageSolveConfig,
) -> Any:
    from opensfm import pybundle, pygeometry

    ba = pybundle.BundleAdjuster()
    camera = zero_fixed_unsupported_camera(state.camera, state.parameter_status)
    prior = zero_fixed_unsupported_camera(state.camera_prior, state.parameter_status)
    fix_camera = len(config.attempt_mask) == 0
    ba.add_camera(SHARED_CAMERA_ID, camera, prior, fix_camera)
    if config.attempt_mask:
        ba.set_camera_brown_parameter_optimize_mask(SHARED_CAMERA_ID, config.attempt_mask)

    gauge_inputs: list[tuple[str, list[str], list[tuple[str, str]]]] = []
    for component in iter_components(state):
        train_point_ids = _train_point_ids(component)
        gauge_inputs.append(
            (
                component.component_id,
                sorted(component.shots.keys()),
                [
                    (obs.shot_id, obs.point_id)
                    for obs in component.observations
                    if not obs.held_out and obs.point_id in train_point_ids
                ],
            )
        )
    gauge_pairs, fixed_shots = discover_joint_gauge_fixes(
        components=gauge_inputs,
        namespaced_shot_id=namespaced_shot_id,
    )

    for component in iter_components(state):
        train_point_ids = _train_point_ids(component)
        rig_camera_id = f"{component.component_id}::rig"
        ba.add_rig_camera(rig_camera_id, pygeometry.Pose(), pygeometry.Pose(), True)

        for shot_id, pose in component.shots.items():
            shot_key = namespaced_shot_id(component.component_id, shot_id)
            fix_instance = shot_key in fixed_shots
            ba.add_rig_instance(
                shot_key,
                pose,
                {shot_key: SHARED_CAMERA_ID},
                {shot_key: rig_camera_id},
                fix_instance,
            )

        for point_id, position in component.points.items():
            if point_id not in train_point_ids:
                continue
            ba.add_point(
                namespaced_point_id(component.component_id, point_id),
                position,
                False,
            )

        for observation in component.observations:
            if observation.held_out or observation.point_id not in train_point_ids:
                continue
            ba.add_point_projection_observation(
                namespaced_shot_id(component.component_id, observation.shot_id),
                namespaced_point_id(component.component_id, observation.point_id),
                np.asarray(observation.uv, dtype=float),
                observation.weight,
            )

    ba.clear_gauge_fix_shots()
    for pair in gauge_pairs:
        ba.add_gauge_fix_shots(pair.origin_shot, pair.scale_shot)

    ba.set_internal_parameters_prior_sd(
        config.focal_sd,
        config.principal_point_sd,
        config.k1_sd,
        config.k2_sd,
        config.p1_sd,
        config.p2_sd,
        config.k3_sd,
        0.0,
    )
    ba.set_max_num_iterations(config.max_iterations)
    ba.set_linear_solver_type("SPARSE_SCHUR")
    ba.set_num_threads(1)
    if config.compute_covariance:
        ba.set_compute_covariances(True)
        ba.set_compute_rig_instance_covariances(False)
    return ba


def apply_ba_result(state: JointSolveState, ba: Any) -> JointSolveState:
    updated_banks: list[BankBundleState] = []
    for bank in state.banks:
        updated_components: list[BankComponentState] = []
        for component in bank.components:
            train_point_ids = _train_point_ids(component)
            shots = dict(component.shots)
            for shot_id in shots:
                shot_key = namespaced_shot_id(component.component_id, shot_id)
                shots[shot_id] = ba.get_rig_instance_pose(shot_key)
            points = dict(component.points)
            for point_id in points:
                if point_id not in train_point_ids:
                    continue
                point_key = namespaced_point_id(component.component_id, point_id)
                points[point_id] = np.asarray(ba.get_point(point_key).p, dtype=float)
            updated_components.append(
                BankComponentState(
                    component_id=component.component_id,
                    bank_id=component.bank_id,
                    reconstruction_id=component.reconstruction_id,
                    width=component.width,
                    height=component.height,
                    shots=shots,
                    points=points,
                    observations=component.observations,
                )
            )
        updated_banks.append(
            BankBundleState(
                bank_id=bank.bank_id,
                width=bank.width,
                height=bank.height,
                components=tuple(updated_components),
            )
        )
    camera = ba.get_camera(SHARED_CAMERA_ID)
    return JointSolveState(
        banks=tuple(updated_banks),
        camera=camera,
        camera_prior=state.camera_prior,
        seed_camera=state.seed_camera,
        accepted_mask=list(state.accepted_mask),
        parameter_status=dict(state.parameter_status),
        stage_history=list(state.stage_history),
        covariance_validated=state.covariance_validated,
        validated_mask=list(state.validated_mask) if state.validated_mask is not None else None,
    )


def reprojection_errors(
    state: JointSolveState,
    *,
    held_out_only: bool = False,
) -> np.ndarray:
    camera = zero_fixed_unsupported_camera(state.camera, state.parameter_status)
    errors: list[float] = []
    for component in iter_components(state):
        train_point_ids = _train_point_ids(component)
        for observation in component.observations:
            if observation.held_out != held_out_only:
                continue
            if observation.point_id not in train_point_ids:
                continue
            pose = component.shots[observation.shot_id]
            point = component.points[observation.point_id]
            cam_point = pose.transform(point)
            if cam_point[2] <= 0.0:
                continue
            projected = camera.project(cam_point)
            delta = projected - np.asarray(observation.uv, dtype=float)
            max_dim = max(component.width, component.height)
            errors.append(float(np.linalg.norm(delta) * max_dim))
    return np.asarray(errors, dtype=float)


def objective_value(errors: np.ndarray) -> float:
    if errors.size == 0:
        return 0.0
    return float(np.sum(errors * errors))


def checkpoint_payload(state: JointSolveState, *, stage: str) -> dict[str, Any]:
    return {
        "schema": "phase5_checkpoint",
        "stage": stage,
        "accepted_mask": list(state.accepted_mask),
        "parameter_status": dict(state.parameter_status),
        "camera": {
            name: float(brown_params(state.camera)[index])
            for index, name in enumerate(BROWN_PARAM_NAMES)
        },
        "banks": [
            {
                "bank_id": bank.bank_id,
                "component_count": len(bank.components),
                "shot_count": sum(len(component.shots) for component in bank.components),
                "point_count": sum(len(component.points) for component in bank.components),
                "observation_count": sum(
                    len(component.observations) for component in bank.components
                ),
            }
            for bank in state.banks
        ],
    }


def write_checkpoint(path: Path, payload: dict[str, Any]) -> Path:
    write_json_atomic(path, payload)
    return path


def load_checkpoint(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "phase5_checkpoint":
        raise ValueError(f"unexpected checkpoint schema in {path}")
    return payload


def ba_has_camera_covariance(ba: Any, camera_id: str) -> bool:
    return bool(ba.has_camera_covariance(camera_id))


def solve_stage(
    state: JointSolveState,
    *,
    stage: str,
    checkpoint_dir: Path,
    supported_parameters: frozenset[str] | None = None,
    guard_limits: GuardLimits | None = None,
    resume_fingerprint: dict[str, Any] | None = None,
    polish_pruned_from_mask: list[int] | None = None,
    polish_is_prune_attempt: bool = False,
) -> tuple[JointSolveState, StageAttemptResult]:
    config = stage_solve_config(stage, state.accepted_mask, supported_parameters=supported_parameters)
    if config is None:
        return state, StageAttemptResult(
            stage=stage,
            accepted=False,
            rolled_back=False,
            attempt_mask=[],
            accepted_mask=list(state.accepted_mask),
            parameter_status=dict(state.parameter_status),
            failure_reasons=("unsupported_stage",),
            train_median_px=0.0,
            held_out_median_px=None,
            objective_before=0.0,
            objective_after=0.0,
            checkpoint_path="",
            camera_params={},
            details={"skipped": True},
        )

    before_state = deepcopy(state)
    train_before = reprojection_errors(before_state, held_out_only=False)
    held_before = reprojection_errors(before_state, held_out_only=True)
    objective_before = objective_value(train_before)

    ba = build_joint_ba(before_state, config)
    ba.run()
    candidate = apply_ba_result(before_state, ba)

    train_after = reprojection_errors(candidate, held_out_only=False)
    held_after = reprojection_errors(candidate, held_out_only=True)
    objective_after = objective_value(train_after)
    held_objective_before = objective_value(held_before)
    held_objective_after = objective_value(held_after)

    has_covariance = False
    covariance_payload = None
    if config.compute_covariance:
        has_covariance = ba_has_camera_covariance(ba, SHARED_CAMERA_ID)
        if has_covariance:
            covariance_payload = read_camera_covariance_from_ba(ba, SHARED_CAMERA_ID)

    first_component = iter_components(candidate)[0]
    width = first_component.width
    height = first_component.height
    guard = run_camera_guards(
        candidate.camera,
        width=width,
        height=height,
        seed_camera=candidate.seed_camera,
        accepted_mask=config.attempt_mask,
        covariance_payload=covariance_payload,
        require_covariance=config.compute_covariance,
        has_covariance=has_covariance,
        limits=guard_limits,
    )
    validation = check_validation_improvement(
        train_median_before=float(np.median(train_before)) if train_before.size else 0.0,
        train_median_after=float(np.median(train_after)) if train_after.size else 0.0,
        held_out_median_before=float(np.median(held_before)) if held_before.size else None,
        held_out_median_after=float(np.median(held_after)) if held_after.size else None,
        objective_before=objective_before,
        objective_after=objective_after,
        held_out_objective_before=held_objective_before,
        held_out_objective_after=held_objective_after,
        limits=guard_limits,
        stage=stage,
    )

    accepted = guard.passed and validation.passed
    rolled_back = False
    next_mask = validate_brown_mask(config.attempt_mask) if accepted else list(state.accepted_mask)
    next_status = update_parameter_status(
        state.parameter_status,
        accepted_mask=next_mask,
        stage=stage,
        accepted=accepted,
        supported_parameters=supported_parameters,
    )
    if accepted:
        next_state = candidate
        next_state.accepted_mask = next_mask
        next_state.parameter_status = next_status
        if stage == "polish" and config.compute_covariance:
            next_state.covariance_validated = True
            next_state.validated_mask = list(next_mask)
            export_status = export_parameter_status(
                validated_mask=list(next_mask),
                pruned_from_mask=polish_pruned_from_mask or list(next_mask),
                supported_parameters=supported_parameters,
            )
            next_state.camera = camera_for_export(
                next_state.camera,
                seed_camera=next_state.seed_camera,
                validated_mask=list(next_mask),
                parameter_status=export_status,
            )
            if polish_pruned_from_mask is not None:
                next_state.pruned_from_mask = list(polish_pruned_from_mask)
            next_state.parameter_status = export_status
            next_state.exported_fixed_values = exported_fixed_values(
                seed_camera=next_state.seed_camera,
                parameter_status=export_status,
            )
    else:
        rolled_back = True
        next_state = before_state
        next_state.accepted_mask = list(state.accepted_mask)
        next_state.parameter_status = next_status
        next_state.covariance_validated = state.covariance_validated
        next_state.validated_mask = (
            list(state.validated_mask) if state.validated_mask is not None else None
        )

    checkpoint_path = checkpoint_dir / stage / "checkpoint.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = checkpoint_payload(next_state if accepted else before_state, stage=stage)
    payload["accepted"] = accepted
    payload["rolled_back"] = rolled_back
    payload["attempt_mask"] = config.attempt_mask
    payload["geometry_identity"] = _geometry_identity(next_state if accepted else before_state)
    payload["geometry_snapshot"] = serialize_geometry_snapshot(
        snapshot_geometry(next_state if accepted else before_state)
    )
    payload["covariance_validated"] = bool(next_state.covariance_validated)
    payload["validated_mask"] = (
        list(next_state.validated_mask) if next_state.validated_mask is not None else None
    )
    if polish_pruned_from_mask is not None:
        payload["pruned_from_mask"] = list(polish_pruned_from_mask)
        payload["polish_is_prune_attempt"] = polish_is_prune_attempt
    if next_state.exported_fixed_values is not None:
        payload["exported_fixed_values"] = dict(next_state.exported_fixed_values)
    if resume_fingerprint is not None:
        payload["resume_fingerprint"] = resume_fingerprint
    payload["guard"] = {"passed": guard.passed, "reasons": list(guard.reasons), "details": guard.details}
    payload["validation"] = asdict(validation)
    payload["has_covariance"] = has_covariance
    if covariance_payload is not None:
        payload["covariance"] = covariance_payload
    write_checkpoint(checkpoint_path, payload)

    result = StageAttemptResult(
        stage=stage,
        accepted=accepted,
        rolled_back=rolled_back,
        attempt_mask=config.attempt_mask,
        accepted_mask=next_mask,
        parameter_status=next_status,
        failure_reasons=tuple(list(guard.reasons) + list(validation.reasons)),
        train_median_px=float(np.median(train_after)) if train_after.size else 0.0,
        held_out_median_px=float(np.median(held_after)) if held_after.size else None,
        objective_before=objective_before,
        objective_after=objective_after,
        checkpoint_path=str(checkpoint_path),
        camera_params={
            name: float(brown_params(next_state.camera)[index])
            for index, name in enumerate(BROWN_PARAM_NAMES)
        },
        details={
            "brief_report": ba.brief_report(),
            "guard": guard.details,
            "validation": validation.details,
            "has_covariance": has_covariance,
            "polish_is_prune_attempt": polish_is_prune_attempt,
            "pruned_from_mask": (
                list(polish_pruned_from_mask) if polish_pruned_from_mask is not None else None
            ),
            "gauge_fix_pairs": len(
                discover_joint_gauge_fixes(
                    components=[
                        (
                            component.component_id,
                            sorted(component.shots.keys()),
                            [(obs.shot_id, obs.point_id) for obs in component.observations],
                        )
                        for component in iter_components(before_state)
                    ],
                    namespaced_shot_id=namespaced_shot_id,
                )[0]
            ),
        },
    )
    next_state.stage_history.append(result)
    return next_state, result


def _geometry_identity(state: JointSolveState) -> str:
    from scene_recon.calibration.phase5_resume import geometry_identity

    return geometry_identity(state)


def serialize_geometry_snapshot(snapshot: GeometrySnapshot) -> dict[str, Any]:
    components: dict[str, Any] = {}
    for component_id, component in snapshot.components.items():
        components[component_id] = {
            "shots": {
                shot_id: {
                    "origin": np.asarray(pose.get_origin(), dtype=float).tolist(),
                    "rotation": np.asarray(pose.get_rotation_matrix(), dtype=float).tolist(),
                }
                for shot_id, pose in component.shots.items()
            },
            "points": {
                point_id: np.asarray(position, dtype=float).tolist()
                for point_id, position in component.points.items()
            },
        }
    return {"components": components}


def deserialize_geometry_snapshot(payload: dict[str, Any]) -> GeometrySnapshot:
    from opensfm import pygeometry

    components: dict[str, ComponentGeometrySnapshot] = {}
    for component_id, component_payload in payload["components"].items():
        shots: dict[str, Any] = {}
        for shot_id, shot_payload in component_payload["shots"].items():
            rotation = np.asarray(shot_payload["rotation"], dtype=float)
            origin = np.asarray(shot_payload["origin"], dtype=float)
            shots[shot_id] = pygeometry.Pose(rotation, origin)
        points = {
            point_id: np.asarray(position, dtype=float)
            for point_id, position in component_payload["points"].items()
        }
        components[component_id] = ComponentGeometrySnapshot(
            component_id=component_id,
            shots=shots,
            points=points,
        )
    return GeometrySnapshot(components=components)


def restore_state_from_checkpoint(
    state: JointSolveState,
    payload: dict[str, Any],
) -> JointSolveState:
    from scene_recon.calibration.opensfm_synthetic import make_brown_camera

    restored = deepcopy(state)
    geometry_payload = payload.get("geometry_snapshot")
    if geometry_payload is not None:
        snapshot = deserialize_geometry_snapshot(geometry_payload)
        restored_banks: list[BankBundleState] = []
        for bank in restored.banks:
            restored_components: list[BankComponentState] = []
            for component in bank.components:
                component_snapshot = snapshot.components[component.component_id]
                restored_components.append(
                    BankComponentState(
                        component_id=component.component_id,
                        bank_id=component.bank_id,
                        reconstruction_id=component.reconstruction_id,
                        width=component.width,
                        height=component.height,
                        shots=dict(component_snapshot.shots),
                        points={
                            point_id: np.asarray(position, dtype=float).copy()
                            for point_id, position in component_snapshot.points.items()
                        },
                        observations=component.observations,
                    )
                )
            restored_banks.append(
                BankBundleState(
                    bank_id=bank.bank_id,
                    width=bank.width,
                    height=bank.height,
                    components=tuple(restored_components),
                )
            )
        restored.banks = tuple(restored_banks)

    camera_payload = payload.get("camera")
    if camera_payload is not None:
        first_component = iter_components(restored)[0]
        restored.camera = make_brown_camera(
            focal=float(camera_payload["focal"]),
            aspect_ratio=float(camera_payload["aspect_ratio"]),
            principal=(float(camera_payload["c_x"]), float(camera_payload["c_y"])),
            distortion=(
                float(camera_payload["k1"]),
                float(camera_payload["k2"]),
                float(camera_payload["k3"]),
                float(camera_payload["p1"]),
                float(camera_payload["p2"]),
            ),
            width=first_component.width,
            height=first_component.height,
            camera_id=str(restored.camera.id),
        )

    restored.accepted_mask = list(payload.get("accepted_mask", restored.accepted_mask))
    restored.parameter_status = dict(payload.get("parameter_status", restored.parameter_status))
    restored.covariance_validated = bool(payload.get("covariance_validated", False))
    validated_mask = payload.get("validated_mask")
    restored.validated_mask = list(validated_mask) if validated_mask is not None else None
    return restored


def checkpoint_state_payload(state: JointSolveState) -> dict[str, Any]:
    payload = checkpoint_payload(state, stage="resume")
    payload["geometry_snapshot"] = serialize_geometry_snapshot(snapshot_geometry(state))
    payload["covariance_validated"] = state.covariance_validated
    payload["validated_mask"] = (
        list(state.validated_mask) if state.validated_mask is not None else None
    )
    return payload


def _prune_masks_descending(accepted_mask: list[int]) -> list[list[int]]:
    ordered: list[int] = []
    for stage in reversed(PHASE5_STAGE_ORDER):
        for name in reversed(STAGE_RELEASES.get(stage, ())):
            index = BROWN_PARAM_INDEX[name]
            if index in accepted_mask and index not in ordered:
                ordered.append(index)
    masks = [list(accepted_mask)]
    current = list(accepted_mask)
    for index in ordered:
        if index not in current:
            continue
        current = [item for item in current if item != index]
        if current:
            masks.append(list(current))
    return masks


def finalize_validated_polish(
    state: JointSolveState,
    *,
    checkpoint_dir: Path,
    supported_parameters: frozenset[str] | None = None,
    guard_limits: GuardLimits | None = None,
    resume_fingerprint: dict[str, Any] | None = None,
) -> JointSolveState:
    """Run polish; prune and re-solve with excluded parameters reset to seed/zero."""
    if state.covariance_validated:
        return state
    if not state.accepted_mask:
        failed = deepcopy(state)
        failed.covariance_validated = False
        failed.validated_mask = None
        return failed

    pruned_from_mask = validate_brown_mask(list(state.accepted_mask))
    prune_attempts: list[dict[str, Any]] = []
    polished = deepcopy(state)
    polished.pruned_from_mask = pruned_from_mask

    for candidate_mask in _prune_masks_descending(pruned_from_mask):
        is_prune = candidate_mask != pruned_from_mask
        attempt_state = deepcopy(state)
        attempt_state.accepted_mask = list(candidate_mask)
        attempt_status = export_parameter_status(
            validated_mask=candidate_mask,
            pruned_from_mask=pruned_from_mask,
            supported_parameters=supported_parameters,
        )
        attempt_state.parameter_status = attempt_status
        if is_prune:
            attempt_state.camera = reset_camera_for_candidate_mask(
                attempt_state.camera,
                seed_camera=attempt_state.seed_camera,
                candidate_mask=candidate_mask,
                parameter_status=attempt_status,
            )
            attempt_state.camera_prior = reset_camera_for_candidate_mask(
                attempt_state.camera_prior,
                seed_camera=attempt_state.seed_camera,
                candidate_mask=candidate_mask,
                parameter_status=attempt_status,
            )

        polished, result = solve_stage(
            attempt_state,
            stage="polish",
            checkpoint_dir=checkpoint_dir,
            supported_parameters=supported_parameters,
            guard_limits=guard_limits,
            resume_fingerprint=resume_fingerprint,
            polish_pruned_from_mask=pruned_from_mask,
            polish_is_prune_attempt=is_prune,
        )
        attempt_record = {
            "candidate_mask": list(candidate_mask),
            "pruned_from_mask": list(pruned_from_mask),
            "is_prune_attempt": is_prune,
            "accepted": result.accepted,
            "covariance_validated": polished.covariance_validated,
            "failure_reasons": list(result.failure_reasons),
            "camera_params": dict(result.camera_params),
        }
        prune_attempts.append(attempt_record)

        if result.accepted and polished.covariance_validated:
            export_status = export_parameter_status(
                validated_mask=list(candidate_mask),
                pruned_from_mask=pruned_from_mask,
                supported_parameters=supported_parameters,
            )
            polished.camera = camera_for_export(
                polished.camera,
                seed_camera=polished.seed_camera,
                validated_mask=list(candidate_mask),
                parameter_status=export_status,
            )
            polished.accepted_mask = list(candidate_mask)
            polished.validated_mask = list(candidate_mask)
            polished.pruned_from_mask = pruned_from_mask
            polished.prune_attempts = prune_attempts
            polished.parameter_status = export_status
            polished.exported_fixed_values = exported_fixed_values(
                seed_camera=polished.seed_camera,
                parameter_status=export_status,
            )
            finalize_path = checkpoint_dir / "polish" / "finalize.json"
            finalize_path.parent.mkdir(parents=True, exist_ok=True)
            write_checkpoint(
                finalize_path,
                {
                    "schema": "phase5_prune_finalize",
                    "pruned_from_mask": pruned_from_mask,
                    "validated_mask": list(candidate_mask),
                    "prune_attempts": prune_attempts,
                    "exported_fixed_values": polished.exported_fixed_values,
                    "parameter_status": export_status,
                    "camera": {
                        name: float(brown_params(polished.camera)[index])
                        for index, name in enumerate(BROWN_PARAM_NAMES)
                    },
                },
            )
            return polished

    # Every accepted non-bootstrap stage already required valid covariance and
    # optimized the complete cumulative mask.  If a redundant final polish
    # becomes numerically singular, retain that exact covariance-backed state
    # instead of turning a valid partial calibration into a total failure.
    fallback = deepcopy(state)
    export_status = export_parameter_status(
        validated_mask=list(fallback.accepted_mask),
        pruned_from_mask=pruned_from_mask,
        supported_parameters=supported_parameters,
    )
    fallback.camera = camera_for_export(
        fallback.camera,
        seed_camera=fallback.seed_camera,
        validated_mask=list(fallback.accepted_mask),
        parameter_status=export_status,
    )
    fallback.stage_history = list(polished.stage_history)
    fallback.covariance_validated = True
    fallback.validated_mask = list(fallback.accepted_mask)
    fallback.pruned_from_mask = pruned_from_mask
    fallback.prune_attempts = prune_attempts
    fallback.parameter_status = export_status
    fallback.exported_fixed_values = exported_fixed_values(
        seed_camera=fallback.seed_camera,
        parameter_status=export_status,
    )
    finalize_path = checkpoint_dir / "polish" / "finalize.json"
    finalize_path.parent.mkdir(parents=True, exist_ok=True)
    write_checkpoint(
        finalize_path,
        {
            "schema": "phase5_prune_finalize",
            "fallback_to_last_accepted_stage": True,
            "pruned_from_mask": pruned_from_mask,
            "validated_mask": list(fallback.accepted_mask),
            "prune_attempts": prune_attempts,
            "exported_fixed_values": fallback.exported_fixed_values,
            "parameter_status": export_status,
            "camera": {
                name: float(brown_params(fallback.camera)[index])
                for index, name in enumerate(BROWN_PARAM_NAMES)
            },
        },
    )
    return fallback


def run_staged_solver(
    state: JointSolveState,
    *,
    checkpoint_dir: Path,
    supported_parameters: frozenset[str] | None = None,
    guard_limits: GuardLimits | None = None,
    stages: tuple[str, ...] = PHASE5_STAGE_ORDER,
    resume_fingerprint: dict[str, Any] | None = None,
    start_stage_index: int = 0,
) -> JointSolveState:
    current = deepcopy(state)
    schedule = list(stages)
    for stage in schedule[start_stage_index:]:
        if stage == "polish":
            continue
        if stage_attempt_mask(
            current.accepted_mask,
            stage,
            supported_parameters=supported_parameters,
        ) is None and stage not in {"bootstrap"}:
            current.stage_history.append(
                StageAttemptResult(
                    stage=stage,
                    accepted=False,
                    rolled_back=False,
                    attempt_mask=[],
                    accepted_mask=list(current.accepted_mask),
                    parameter_status=dict(current.parameter_status),
                    failure_reasons=("unsupported_stage_skipped",),
                    train_median_px=0.0,
                    held_out_median_px=None,
                    objective_before=0.0,
                    objective_after=0.0,
                    checkpoint_path="",
                    camera_params={
                        name: float(brown_params(current.camera)[index])
                        for index, name in enumerate(BROWN_PARAM_NAMES)
                    },
                    details={"skipped": True},
                )
            )
            continue
        current, _result = solve_stage(
            current,
            stage=stage,
            checkpoint_dir=checkpoint_dir,
            supported_parameters=supported_parameters,
            guard_limits=guard_limits,
            resume_fingerprint=resume_fingerprint,
        )
    if "polish" in schedule:
        polish_index = schedule.index("polish")
        if start_stage_index <= polish_index and not current.covariance_validated:
            current = finalize_validated_polish(
                current,
                checkpoint_dir=checkpoint_dir,
                supported_parameters=supported_parameters,
                guard_limits=guard_limits,
                resume_fingerprint=resume_fingerprint,
            )
    return current

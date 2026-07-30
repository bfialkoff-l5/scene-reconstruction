from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scene_recon.calibration.opensfm_synthetic import brown_params, make_brown_camera
from scene_recon.calibration.phase5_joint_ba import (
    BankBundleState,
    BankComponentState,
    JointSolveState,
    Observation,
    assign_held_out_observations,
)
from scene_recon.calibration.phase5_stages import DEFAULT_SUPPORTED_PARAMETERS, initial_parameter_status


@dataclass(frozen=True)
class SyntheticComponentSpec:
    component_id: str
    origins: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class SyntheticBankSpec:
    bank_id: str
    components: tuple[SyntheticComponentSpec, ...]


def _build_component(
    *,
    true_camera: Any,
    bank_id: str,
    spec: SyntheticComponentSpec,
    width: int,
    height: int,
    rng: np.random.Generator,
    point_count: int = 14,
) -> BankComponentState:
    from opensfm import pygeometry

    points: dict[str, np.ndarray] = {}
    for point_idx in range(point_count):
        points[f"p{point_idx}"] = np.array(
            [
                rng.uniform(-1.2, 1.2),
                rng.uniform(-0.8, 0.8),
                rng.uniform(0.2, 1.0),
            ],
            dtype=float,
        )

    shots: dict[str, Any] = {}
    observations: list[Observation] = []
    for shot_idx, origin in enumerate(spec.origins, start=1):
        shot_id = str(shot_idx)
        pose = pygeometry.Pose()
        pose.set_origin(origin)
        shots[shot_id] = pose
        for point_id, point in points.items():
            cam_point = pose.transform(point)
            if cam_point[2] <= 0.1:
                continue
            projected = true_camera.project(cam_point)
            observations.append(
                Observation(
                    shot_id=shot_id,
                    point_id=point_id,
                    uv=(float(projected[0]), float(projected[1])),
                    weight=1.0,
                )
            )

    component_id = f"{bank_id}::{spec.component_id}"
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


def build_synthetic_joint_state(
    *,
    true_camera: Any,
    initial_camera: Any,
    bank_specs: tuple[SyntheticBankSpec, ...],
    width: int = 1600,
    height: int = 1200,
    held_out_fraction: float = 0.1,
    seed: int = 11,
    supported_parameters: frozenset[str] | None = None,
) -> JointSolveState:
    rng = np.random.default_rng(seed)
    banks: list[BankBundleState] = []
    for bank_spec in bank_specs:
        components = tuple(
            _build_component(
                true_camera=true_camera,
                bank_id=bank_spec.bank_id,
                spec=component_spec,
                width=width,
                height=height,
                rng=rng,
            )
            for component_spec in bank_spec.components
        )
        banks.append(
            BankBundleState(
                bank_id=bank_spec.bank_id,
                width=width,
                height=height,
                components=components,
            )
        )
    banks = assign_held_out_observations(
        tuple(banks),
        held_out_fraction=held_out_fraction,
        seed=seed,
    )
    return JointSolveState(
        banks=banks,
        camera=initial_camera,
        camera_prior=initial_camera,
        seed_camera=initial_camera,
        accepted_mask=[],
        parameter_status=initial_parameter_status(supported_parameters),
        stage_history=[],
    )


def _single_component_bank(
    bank_id: str,
    origins: tuple[np.ndarray, ...],
) -> SyntheticBankSpec:
    return SyntheticBankSpec(
        bank_id=bank_id,
        components=(SyntheticComponentSpec(f"comp_00", origins),),
    )


def known_brown_recovery_scene() -> tuple[Any, Any, JointSolveState]:
    true_camera = make_brown_camera(
        focal=0.92,
        aspect_ratio=1.01,
        principal=(0.01, -0.02),
        distortion=(-0.08, 0.02, 0.001, 0.0005, -0.0002),
    )
    initial_camera = make_brown_camera(
        focal=0.86,
        aspect_ratio=0.97,
        principal=(0.05, -0.04),
        distortion=(-0.02, 0.0, 0.0, 0.0, 0.0),
    )
    state = build_synthetic_joint_state(
        true_camera=true_camera,
        initial_camera=initial_camera,
        bank_specs=(
            _single_component_bank(
                "bank_a",
                (
                    np.array([0.0, 0.0, -4.0]),
                    np.array([1.5, 0.2, -4.0]),
                    np.array([3.0, -0.1, -4.0]),
                ),
            ),
            _single_component_bank(
                "bank_b",
                (
                    np.array([0.5, -0.3, -4.2]),
                    np.array([2.0, 0.4, -4.1]),
                    np.array([3.5, -0.2, -4.3]),
                ),
            ),
        ),
        supported_parameters=DEFAULT_SUPPORTED_PARAMETERS,
    )
    return true_camera, initial_camera, state


def wrong_fov_seed_scene() -> tuple[Any, Any, JointSolveState]:
    true_camera = make_brown_camera(
        focal=0.95,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.05, 0.01, 0.0, 0.0, 0.0),
    )
    initial_camera = make_brown_camera(
        focal=0.72,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    state = build_synthetic_joint_state(
        true_camera=true_camera,
        initial_camera=initial_camera,
        bank_specs=(
            _single_component_bank(
                "bank_a",
                (
                    np.array([0.0, 0.0, -4.0]),
                    np.array([1.2, 0.1, -4.0]),
                    np.array([2.4, -0.1, -4.0]),
                ),
            ),
            _single_component_bank(
                "bank_b",
                (
                    np.array([0.3, 0.2, -4.0]),
                    np.array([1.6, -0.2, -4.0]),
                    np.array([2.8, 0.1, -4.0]),
                ),
            ),
        ),
    )
    return true_camera, initial_camera, state


def focal_distortion_compensation_scene() -> tuple[Any, Any, JointSolveState]:
    true_camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.12, 0.03, 0.0, 0.0, 0.0),
    )
    initial_camera = make_brown_camera(
        focal=1.0,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    state = build_synthetic_joint_state(
        true_camera=true_camera,
        initial_camera=initial_camera,
        bank_specs=(
            _single_component_bank(
                "bank_a",
                (
                    np.array([0.0, 0.0, -4.0]),
                    np.array([1.5, 0.0, -4.0]),
                    np.array([3.0, 0.0, -4.0]),
                ),
            ),
            _single_component_bank(
                "bank_b",
                (
                    np.array([0.5, 0.0, -4.0]),
                    np.array([2.0, 0.0, -4.0]),
                    np.array([3.5, 0.0, -4.0]),
                ),
            ),
        ),
    )
    return true_camera, initial_camera, state


def foldover_seed_scene() -> tuple[Any, Any, JointSolveState]:
    true_camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.05, 0.01, 0.0, 0.0, 0.0),
    )
    initial_camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-1.2, 0.8, 0.0, 0.0, 0.0),
    )
    state = build_synthetic_joint_state(
        true_camera=true_camera,
        initial_camera=initial_camera,
        bank_specs=(
            _single_component_bank(
                "bank_a",
                (np.array([0.0, 0.0, -4.0]), np.array([1.5, 0.0, -4.0])),
            ),
        ),
    )
    return true_camera, initial_camera, state


def unsupported_parameters_scene() -> tuple[Any, Any, JointSolveState]:
    true_camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.05, 0.01, 0.002, 0.0004, -0.0002),
    )
    initial_camera = make_brown_camera(
        focal=0.86,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    state = build_synthetic_joint_state(
        true_camera=true_camera,
        initial_camera=initial_camera,
        bank_specs=(
            _single_component_bank(
                "bank_a",
                (np.array([0.0, 0.0, -4.0]), np.array([1.5, 0.0, -4.0])),
            ),
            _single_component_bank(
                "bank_b",
                (np.array([0.5, 0.0, -4.0]), np.array([2.0, 0.0, -4.0])),
            ),
        ),
        supported_parameters=frozenset({"focal", "aspect_ratio", "k1", "k2", "c_x", "c_y"}),
    )
    return true_camera, initial_camera, state


def multi_bank_multi_component_scene() -> tuple[Any, Any, JointSolveState]:
    """Two banks, each with two disconnected observation components."""
    true_camera = make_brown_camera(
        focal=0.91,
        aspect_ratio=1.0,
        principal=(0.01, -0.01),
        distortion=(-0.07, 0.015, 0.0, 0.0, 0.0),
    )
    initial_camera = make_brown_camera(
        focal=0.84,
        aspect_ratio=0.98,
        principal=(0.03, -0.02),
        distortion=(-0.02, 0.0, 0.0, 0.0, 0.0),
    )
    state = build_synthetic_joint_state(
        true_camera=true_camera,
        initial_camera=initial_camera,
        bank_specs=(
            SyntheticBankSpec(
                bank_id="bank_a",
                components=(
                    SyntheticComponentSpec(
                        "comp_00",
                        (
                            np.array([0.0, 0.0, -4.0]),
                            np.array([1.4, 0.0, -4.0]),
                            np.array([2.8, 0.1, -4.0]),
                        ),
                    ),
                    SyntheticComponentSpec(
                        "comp_01",
                        (
                            np.array([8.0, 0.0, -4.0]),
                            np.array([9.4, 0.0, -4.0]),
                            np.array([10.8, -0.1, -4.0]),
                        ),
                    ),
                ),
            ),
            SyntheticBankSpec(
                bank_id="bank_b",
                components=(
                    SyntheticComponentSpec(
                        "comp_00",
                        (
                            np.array([0.5, 0.2, -4.0]),
                            np.array([1.8, 0.1, -4.0]),
                            np.array([3.1, 0.0, -4.0]),
                        ),
                    ),
                    SyntheticComponentSpec(
                        "comp_01",
                        (
                            np.array([7.5, -0.2, -4.0]),
                            np.array([8.8, 0.3, -4.0]),
                            np.array([10.1, 0.1, -4.0]),
                        ),
                    ),
                ),
            ),
        ),
    )
    return true_camera, initial_camera, state


def parameter_error(camera: Any, true_camera: Any) -> dict[str, float]:
    current = brown_params(camera)
    truth = brown_params(true_camera)
    return {
        name: float(abs(current[index] - truth[index]))
        for index, name in enumerate(
            ["k1", "k2", "k3", "p1", "p2", "focal", "aspect_ratio", "c_x", "c_y"]
        )
    }

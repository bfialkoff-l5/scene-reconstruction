from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scene_recon.calibration.opensfm_mask import BROWN_PARAM_INDEX, BROWN_PARAM_NAMES, brown_mask_for, validate_brown_mask
from scene_recon.calibration.opensfm_synthetic import brown_params


PHASE5_STAGE_ORDER: tuple[str, ...] = (
    "bootstrap",
    "focal",
    "aspect_ratio",
    "k1",
    "k2",
    "k3",
    "principal_point",
    "tangential",
    "polish",
)

STAGE_RELEASES: dict[str, tuple[str, ...]] = {
    "bootstrap": (),
    "focal": ("focal",),
    "aspect_ratio": ("aspect_ratio",),
    "k1": ("k1",),
    "k2": ("k2",),
    "k3": ("k3",),
    "principal_point": ("c_x", "c_y"),
    "tangential": ("p1", "p2"),
    "polish": (),
}

DEFAULT_SUPPORTED_PARAMETERS: frozenset[str] = frozenset(
    {"focal", "aspect_ratio", "k1", "k2", "c_x", "c_y"}
)

PARAMETER_STATUS_ACCEPTED = "accepted"
PARAMETER_STATUS_FIXED = "fixed"
PARAMETER_STATUS_REJECTED = "rejected"
PARAMETER_STATUS_UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class StageSolveConfig:
    stage: str
    attempt_mask: list[int]
    accepted_mask: list[int]
    max_iterations: int
    focal_sd: float
    principal_point_sd: float
    k1_sd: float
    k2_sd: float
    k3_sd: float
    p1_sd: float
    p2_sd: float
    compute_covariance: bool


@dataclass(frozen=True)
class StageAttemptResult:
    stage: str
    accepted: bool
    rolled_back: bool
    attempt_mask: list[int]
    accepted_mask: list[int]
    parameter_status: dict[str, str]
    failure_reasons: tuple[str, ...]
    train_median_px: float
    held_out_median_px: float | None
    objective_before: float
    objective_after: float
    checkpoint_path: str
    camera_params: dict[str, float]
    details: dict[str, Any]


def initial_parameter_status(
  supported_parameters: frozenset[str] | None = None,
) -> dict[str, str]:
    supported = supported_parameters or DEFAULT_SUPPORTED_PARAMETERS
    status: dict[str, str] = {}
    for name in BROWN_PARAM_NAMES:
        if name not in supported:
            status[name] = PARAMETER_STATUS_UNSUPPORTED
        else:
            status[name] = PARAMETER_STATUS_FIXED
    return status


def cumulative_mask(accepted_mask: list[int], stage: str) -> list[int]:
    if stage == "bootstrap":
        return []
    if stage == "polish":
        return validate_brown_mask(list(accepted_mask))
    releases = STAGE_RELEASES.get(stage, ())
    additions = [BROWN_PARAM_INDEX[name] for name in releases]
    return validate_brown_mask(list(accepted_mask) + additions)


def stage_release_mask(
    accepted_mask: list[int],
    stage: str,
    *,
    supported_parameters: frozenset[str] | None = None,
) -> list[int] | None:
    """Newly released Brown indices for a stage (diagnostics only)."""
    supported = supported_parameters or DEFAULT_SUPPORTED_PARAMETERS
    if stage in {"bootstrap", "polish"}:
        return cumulative_mask(accepted_mask, stage)
    releases = STAGE_RELEASES.get(stage, ())
    if not releases:
        return []
    for name in releases:
        if name not in supported:
            return None
    additions = [BROWN_PARAM_INDEX[name] for name in releases]
    return validate_brown_mask(additions)


def stage_attempt_mask(
    accepted_mask: list[int],
    stage: str,
    *,
    supported_parameters: frozenset[str] | None = None,
) -> list[int] | None:
    """Cumulative optimize mask: prior accepted indices plus this stage's release."""
    supported = supported_parameters or DEFAULT_SUPPORTED_PARAMETERS
    if stage == "bootstrap":
        return []
    if stage == "polish":
        return validate_brown_mask(list(accepted_mask))
    releases = STAGE_RELEASES.get(stage, ())
    if not releases:
        return cumulative_mask(accepted_mask, stage)
    for name in releases:
        if name not in supported:
            return None
    return cumulative_mask(accepted_mask, stage)


def stage_requests_covariance(stage: str) -> bool:
    return stage not in {"bootstrap"}


def update_parameter_status(
    status: dict[str, str],
    *,
    accepted_mask: list[int],
    stage: str,
    accepted: bool,
    supported_parameters: frozenset[str] | None = None,
) -> dict[str, str]:
    supported = supported_parameters or DEFAULT_SUPPORTED_PARAMETERS
    updated = dict(status)
    if stage == "polish":
        for name in BROWN_PARAM_NAMES:
            index = BROWN_PARAM_INDEX[name]
            if name not in supported:
                updated[name] = PARAMETER_STATUS_UNSUPPORTED
            elif index in accepted_mask:
                updated[name] = PARAMETER_STATUS_ACCEPTED
            else:
                updated[name] = PARAMETER_STATUS_FIXED
        return updated

    releases = STAGE_RELEASES.get(stage, ())
    if accepted:
        for name in releases:
            if name in supported:
                updated[name] = PARAMETER_STATUS_ACCEPTED
        for name in BROWN_PARAM_NAMES:
            index = BROWN_PARAM_INDEX[name]
            if updated[name] == PARAMETER_STATUS_UNSUPPORTED:
                continue
            if index in accepted_mask:
                updated[name] = PARAMETER_STATUS_ACCEPTED
            elif updated[name] != PARAMETER_STATUS_REJECTED:
                updated[name] = PARAMETER_STATUS_FIXED
        return updated

    for name in releases:
        if name in supported:
            updated[name] = PARAMETER_STATUS_REJECTED
    return updated


def stage_solve_config(
    stage: str,
    accepted_mask: list[int],
    *,
    supported_parameters: frozenset[str] | None = None,
) -> StageSolveConfig | None:
    attempt_mask = stage_attempt_mask(
        accepted_mask,
        stage,
        supported_parameters=supported_parameters,
    )
    if attempt_mask is None:
        return None
    iterations = {
        "bootstrap": 40,
        "focal": 60,
        "aspect_ratio": 60,
        "k1": 80,
        "k2": 80,
        "k3": 80,
        "principal_point": 60,
        "tangential": 60,
        "polish": 100,
    }[stage]
    focal_sd = 1.0 if stage in {"focal", "aspect_ratio"} else 0.1
    k1_sd = 1.0 if stage in {"k1", "k2", "k3"} else 0.05
    if stage == "polish":
        focal_sd = 0.15
        k1_sd = 0.75
    return StageSolveConfig(
        stage=stage,
        attempt_mask=attempt_mask,
        accepted_mask=list(accepted_mask),
        max_iterations=iterations,
        focal_sd=focal_sd,
        principal_point_sd=0.05 if stage == "principal_point" else 0.01,
        k1_sd=k1_sd,
        k2_sd=k1_sd,
        k3_sd=k1_sd,
        p1_sd=0.01 if stage == "tangential" else 0.001,
        p2_sd=0.01 if stage == "tangential" else 0.001,
        compute_covariance=stage_requests_covariance(stage),
    )


DISTORTION_ZERO_WHEN_EXCLUDED: frozenset[str] = frozenset({"k1", "k2", "k3", "p1", "p2"})
SEED_ALIGNED_WHEN_EXCLUDED: frozenset[str] = frozenset(
    {"focal", "aspect_ratio", "c_x", "c_y"}
)


def fixed_parameter_value(name: str, seed_camera: Any) -> float:
    if name in DISTORTION_ZERO_WHEN_EXCLUDED:
        return 0.0
    return float(brown_params(seed_camera)[BROWN_PARAM_INDEX[name]])


def exported_fixed_values(
    *,
    seed_camera: Any,
    parameter_status: dict[str, str],
) -> dict[str, float]:
    values: dict[str, float] = {}
    for name in BROWN_PARAM_NAMES:
        status = parameter_status.get(name)
        if status == PARAMETER_STATUS_ACCEPTED:
            continue
        if status == PARAMETER_STATUS_UNSUPPORTED:
            values[name] = 0.0
        else:
            values[name] = fixed_parameter_value(name, seed_camera)
    return values


def export_parameter_status(
    *,
    validated_mask: list[int],
    pruned_from_mask: list[int],
    supported_parameters: frozenset[str] | None = None,
) -> dict[str, str]:
    supported = supported_parameters or DEFAULT_SUPPORTED_PARAMETERS
    validated = set(validated_mask)
    pruned_from = set(pruned_from_mask)
    status: dict[str, str] = {}
    for name in BROWN_PARAM_NAMES:
        index = BROWN_PARAM_INDEX[name]
        if name not in supported:
            status[name] = PARAMETER_STATUS_UNSUPPORTED
        elif index in validated:
            status[name] = PARAMETER_STATUS_ACCEPTED
        elif index in pruned_from:
            status[name] = PARAMETER_STATUS_REJECTED
        else:
            status[name] = PARAMETER_STATUS_FIXED
    return status


def reset_camera_for_candidate_mask(
    camera: Any,
    *,
    seed_camera: Any,
    candidate_mask: list[int],
    parameter_status: dict[str, str],
) -> Any:
    """Build a camera with out-of-mask parameters fixed at seed/zero before re-solve."""
    from scene_recon.calibration.opensfm_synthetic import make_brown_camera

    mask_set = set(candidate_mask)
    values: dict[str, float] = {}
    for name in BROWN_PARAM_NAMES:
        index = BROWN_PARAM_INDEX[name]
        if parameter_status.get(name) == PARAMETER_STATUS_UNSUPPORTED:
            values[name] = 0.0
        elif index in mask_set:
            values[name] = float(brown_params(camera)[index])
        else:
            values[name] = fixed_parameter_value(name, seed_camera)
    return make_brown_camera(
        focal=values["focal"],
        aspect_ratio=values["aspect_ratio"],
        principal=(values["c_x"], values["c_y"]),
        distortion=(values["k1"], values["k2"], values["k3"], values["p1"], values["p2"]),
        width=int(camera.width),
        height=int(camera.height),
        camera_id=str(camera.id),
    )


def camera_for_export(
    camera: Any,
    *,
    seed_camera: Any,
    validated_mask: list[int],
    parameter_status: dict[str, str],
) -> Any:
    """Merge optimized validated parameters with fixed seed/zero values for export."""
    return reset_camera_for_candidate_mask(
        camera,
        seed_camera=seed_camera,
        candidate_mask=validated_mask,
        parameter_status=parameter_status,
    )


def zero_fixed_unsupported_camera(camera: Any, parameter_status: dict[str, str]) -> Any:
    """Force unsupported radial/tangential terms to remain at zero."""
    from scene_recon.calibration.opensfm_synthetic import make_brown_camera

    k1 = float(camera.k1)
    k2 = float(camera.k2)
    k3 = float(camera.k3)
    p1 = float(camera.p1)
    p2 = float(camera.p2)
    if parameter_status.get("k3") == PARAMETER_STATUS_UNSUPPORTED:
        k3 = 0.0
    if parameter_status.get("p1") == PARAMETER_STATUS_UNSUPPORTED:
        p1 = 0.0
    if parameter_status.get("p2") == PARAMETER_STATUS_UNSUPPORTED:
        p2 = 0.0
    return make_brown_camera(
        focal=float(camera.focal),
        aspect_ratio=float(camera.aspect_ratio),
        principal=(float(camera.principal_point[0]), float(camera.principal_point[1])),
        distortion=(k1, k2, k3, p1, p2),
        width=int(camera.width),
        height=int(camera.height),
        camera_id=str(camera.id),
    )

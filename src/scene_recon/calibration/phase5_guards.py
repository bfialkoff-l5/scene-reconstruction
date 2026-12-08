from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES, BROWN_PARAM_INDEX
from scene_recon.calibration.opensfm_synthetic import brown_params


@dataclass(frozen=True)
class GuardResult:
    passed: bool
    reasons: tuple[str, ...]
    details: dict[str, Any]


@dataclass(frozen=True)
class GuardLimits:
    focal_min: float = 0.3
    focal_max: float = 2.5
    aspect_ratio_min: float = 0.5
    aspect_ratio_max: float = 2.0
    principal_abs_max: float = 0.25
    k1_abs_max: float = 1.5
    k2_abs_max: float = 1.5
    k3_abs_max: float = 1.5
    p1_abs_max: float = 0.05
    p2_abs_max: float = 0.05
    # The only input prior is a nominal FOV, which may be diagonal, rounded, or
    # substantially inaccurate.  Permit focal to move by up to 100% when the
    # held-out and covariance guards independently support that correction.
    focal_runaway_ratio: float = 1.0
    distortion_runaway_abs: float = 0.5
    max_train_reproj_increase_px: float = 0.25
    max_condition_number: float = 1e8


def _ideal_pinhole_reference(camera: Any) -> Any:
    """Pinhole camera with the same focal geometry but zero distortion."""
    from scene_recon.calibration.opensfm_synthetic import make_brown_camera

    return make_brown_camera(
        focal=float(camera.focal),
        aspect_ratio=float(camera.aspect_ratio),
        principal=(
            float(camera.principal_point[0]),
            float(camera.principal_point[1]),
        ),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
        width=int(camera.width),
        height=int(camera.height),
        camera_id=str(camera.id),
    )


def radial_displacement_curve(
    camera: Any,
    *,
    width: int,
    height: int,
    sample_count: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Radial distortion displacement in pixels versus image radius in pixels."""
    max_dim = max(width, height)
    max_radius_px = 0.5 * float(np.hypot(width, height))
    radii_px = np.linspace(0.0, max_radius_px, sample_count)
    displacements = np.zeros_like(radii_px)
    ideal = _ideal_pinhole_reference(camera)
    principal = np.asarray(camera.principal_point, dtype=float)
    for index, radius_px in enumerate(radii_px):
        if radius_px <= 0.0:
            continue
        x_norm = principal[0] + radius_px / max_dim
        y_norm = principal[1]
        pixel = np.array([x_norm, y_norm], dtype=float)
        bearing = camera.pixel_bearing(pixel)
        ideal_pixel = ideal.project(bearing)
        delta = pixel - ideal_pixel
        displacements[index] = float(np.linalg.norm(delta) * max_dim)
    return radii_px, displacements


def check_radial_monotonicity(
    camera: Any,
    *,
    width: int,
    height: int,
) -> GuardResult:
    radii_px, displacements = radial_displacement_curve(camera, width=width, height=height)
    if len(displacements) < 3:
        return GuardResult(True, (), {"radii_px": radii_px.tolist(), "displacements": displacements.tolist()})
    diffs = np.diff(displacements)
    non_monotonic = np.where(diffs < -1e-6)[0]
    if len(non_monotonic) > 0:
        return GuardResult(
            False,
            ("radial_non_monotonic",),
            {
                "first_violation_index": int(non_monotonic[0]),
                "radii_px": radii_px.tolist(),
                "displacements": displacements.tolist(),
            },
        )
    return GuardResult(True, (), {"radii_px": radii_px.tolist(), "displacements": displacements.tolist()})


def check_radial_foldover(
    camera: Any,
    *,
    width: int,
    height: int,
) -> GuardResult:
    radii_px, displacements = radial_displacement_curve(camera, width=width, height=height)
    if len(displacements) < 3:
        return GuardResult(True, (), {})
    second_diff = np.diff(displacements, n=2)
    fold_indices = np.where(second_diff < -1e-3)[0]
    if len(fold_indices) > 0:
        return GuardResult(
            False,
            ("radial_foldover",),
            {
                "fold_indices": fold_indices.astype(int).tolist(),
                "radii_px": radii_px.tolist(),
                "displacements": displacements.tolist(),
            },
        )
    return GuardResult(True, (), {"radii_px": radii_px.tolist(), "displacements": displacements.tolist()})


def check_nan_parameters(camera: Any) -> GuardResult:
    params = brown_params(camera)
    if not np.all(np.isfinite(params)):
        return GuardResult(False, ("nan_or_infinite_parameters",), {"parameters": params.tolist()})
    return GuardResult(True, (), {"parameters": params.tolist()})


def check_implausible_camera(camera: Any, *, limits: GuardLimits | None = None) -> GuardResult:
    limits = limits or GuardLimits()
    params = brown_params(camera)
    reasons: list[str] = []
    focal = float(params[BROWN_PARAM_INDEX["focal"]])
    aspect = float(params[BROWN_PARAM_INDEX["aspect_ratio"]])
    if not limits.focal_min <= focal <= limits.focal_max:
        reasons.append("implausible_focal")
    if not limits.aspect_ratio_min <= aspect <= limits.aspect_ratio_max:
        reasons.append("implausible_aspect_ratio")
    for name in ("c_x", "c_y"):
        value = abs(float(params[BROWN_PARAM_INDEX[name]]))
        if value > limits.principal_abs_max:
            reasons.append(f"implausible_{name}")
    for name, bound in (
        ("k1", limits.k1_abs_max),
        ("k2", limits.k2_abs_max),
        ("k3", limits.k3_abs_max),
        ("p1", limits.p1_abs_max),
        ("p2", limits.p2_abs_max),
    ):
        if abs(float(params[BROWN_PARAM_INDEX[name]])) > bound:
            reasons.append(f"implausible_{name}")
    return GuardResult(not reasons, tuple(reasons), {"parameters": params.tolist()})


def check_runaway_parameters(
    camera: Any,
    *,
    seed_camera: Any,
    accepted_mask: list[int],
    limits: GuardLimits | None = None,
) -> GuardResult:
    limits = limits or GuardLimits()
    current = brown_params(camera)
    seed = brown_params(seed_camera)
    reasons: list[str] = []
    if int(BROWN_PARAM_INDEX["focal"]) in accepted_mask:
        seed_focal = max(abs(float(seed[BROWN_PARAM_INDEX["focal"]])), 1e-6)
        delta = abs(float(current[BROWN_PARAM_INDEX["focal"]]) - float(seed[BROWN_PARAM_INDEX["focal"]]))
        if delta / seed_focal > limits.focal_runaway_ratio:
            reasons.append("runaway_focal")
    for name in BROWN_PARAM_NAMES:
        index = BROWN_PARAM_INDEX[name]
        if index not in accepted_mask or name in {"focal", "aspect_ratio"}:
            continue
        if abs(float(current[index]) - float(seed[index])) > limits.distortion_runaway_abs:
            reasons.append(f"runaway_{name}")
    return GuardResult(not reasons, tuple(reasons), {"parameters": current.tolist()})


def check_singular_covariance(
    covariance_payload: dict[str, Any],
    *,
    limits: GuardLimits | None = None,
) -> GuardResult:
    limits = limits or GuardLimits()
    if covariance_payload.get("degenerate"):
        return GuardResult(False, ("singular_covariance",), covariance_payload)
    matrix = np.asarray(covariance_payload["covariance"], dtype=float)
    if not np.all(np.isfinite(matrix)):
        return GuardResult(False, ("non_finite_covariance",), covariance_payload)
    optimized = covariance_payload.get("optimized_indices") or []
    if not optimized:
        return GuardResult(True, (), covariance_payload)
    sub = matrix[np.ix_(optimized, optimized)]
    try:
        condition = float(np.linalg.cond(sub))
    except np.linalg.LinAlgError:
        return GuardResult(False, ("singular_covariance",), covariance_payload)
    if condition > limits.max_condition_number or not np.isfinite(condition):
        return GuardResult(
            False,
            ("ill_conditioned_covariance",),
            {**covariance_payload, "condition_number": condition},
        )
    return GuardResult(True, (), {**covariance_payload, "condition_number": condition})


def check_validation_improvement(
    *,
    train_median_before: float,
    train_median_after: float,
    held_out_median_before: float | None,
    held_out_median_after: float | None,
    objective_before: float | None = None,
    objective_after: float | None = None,
    held_out_objective_before: float | None = None,
    held_out_objective_after: float | None = None,
    limits: GuardLimits | None = None,
    stage: str | None = None,
) -> GuardResult:
    limits = limits or GuardLimits()
    reasons: list[str] = []
    train_objective_improved = (
        objective_before is not None
        and objective_after is not None
        and objective_after < objective_before
    )
    if not train_objective_improved and train_median_after > train_median_before + limits.max_train_reproj_increase_px:
        reasons.append("train_reprojection_regressed")
    held_objective_improved = (
        held_out_objective_before is not None
        and held_out_objective_after is not None
        and held_out_objective_after < held_out_objective_before
    )
    check_held_out = stage not in {"k1", "k2", "k3"}
    if (
        check_held_out
        and not held_objective_improved
        and held_out_median_before is not None
        and held_out_median_after is not None
        and held_out_median_after > held_out_median_before + limits.max_train_reproj_increase_px
    ):
        reasons.append("held_out_reprojection_regressed")
    return GuardResult(
        not reasons,
        tuple(reasons),
        {
            "train_median_before": train_median_before,
            "train_median_after": train_median_after,
            "held_out_median_before": held_out_median_before,
            "held_out_median_after": held_out_median_after,
            "objective_before": objective_before,
            "objective_after": objective_after,
            "held_out_objective_before": held_out_objective_before,
            "held_out_objective_after": held_out_objective_after,
        },
    )


def check_covariance_required(
    *,
    required: bool,
    has_covariance: bool,
    covariance_payload: dict[str, Any] | None,
) -> GuardResult:
    if not required:
        return GuardResult(True, (), {})
    if not has_covariance or covariance_payload is None:
        return GuardResult(
            False,
            ("missing_covariance",),
            {"has_covariance": has_covariance},
        )
    if not covariance_payload.get("valid"):
        return GuardResult(False, ("invalid_covariance",), covariance_payload)
    if covariance_payload.get("degenerate"):
        return GuardResult(False, ("degenerate_covariance",), covariance_payload)
    return GuardResult(True, (), covariance_payload)


def run_camera_guards(
    camera: Any,
    *,
    width: int,
    height: int,
    seed_camera: Any,
    accepted_mask: list[int],
    covariance_payload: dict[str, Any] | None,
    require_covariance: bool = False,
    has_covariance: bool = False,
    limits: GuardLimits | None = None,
) -> GuardResult:
    checks = [
        check_nan_parameters(camera),
        check_implausible_camera(camera, limits=limits),
        check_runaway_parameters(
            camera,
            seed_camera=seed_camera,
            accepted_mask=accepted_mask,
            limits=limits,
        ),
        check_radial_monotonicity(camera, width=width, height=height),
        check_radial_foldover(camera, width=width, height=height),
        check_covariance_required(
            required=require_covariance,
            has_covariance=has_covariance,
            covariance_payload=covariance_payload,
        ),
    ]
    if covariance_payload is not None:
        checks.append(check_singular_covariance(covariance_payload, limits=limits))
    reasons: list[str] = []
    details: dict[str, Any] = {}
    for result in checks:
        reasons.extend(result.reasons)
        details.update(result.details)
    return GuardResult(not reasons, tuple(reasons), details)

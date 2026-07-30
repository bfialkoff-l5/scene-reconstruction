from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES
from scene_recon.calibration.opensfm_synthetic import brown_params
from scene_recon.calibration.phase5_guards import radial_displacement_curve
from scene_recon.calibration.phase5_joint_ba import JointSolveState, iter_components, reprojection_errors
from scene_recon.calibration.paths import (
    distortion_curve_by_stage_png,
    reprojection_by_stage_png,
    residual_vectors_by_stage_png,
    stage_convergence_png,
)


def write_stage_convergence_png(
    path: Path,
    *,
    stage_history: list[dict[str, Any]],
    parameter_status: dict[str, str],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    stages = [entry["stage"] for entry in stage_history]
    if not stages:
        path.write_bytes(b"")
        return path

    values = np.zeros((len(stages), len(BROWN_PARAM_NAMES)), dtype=float)
    active = np.zeros_like(values, dtype=bool)
    for row, entry in enumerate(stage_history):
        camera = entry.get("camera", {})
        mask = set(entry.get("accepted_mask", []))
        for col, name in enumerate(BROWN_PARAM_NAMES):
            values[row, col] = float(camera.get(name, 0.0))
            active[row, col] = col in mask or parameter_status.get(name) == "accepted"
    figure, axis = plt.subplots(figsize=(12, 6))
    for col, name in enumerate(BROWN_PARAM_NAMES):
        axis.plot(stages, values[:, col], marker="o", label=name)
        for row, stage in enumerate(stages):
            if active[row, col]:
                axis.scatter(stage, values[row, col], s=80, facecolors="none", edgecolors="black")
    axis.set_title("Shared Brown parameters by stage")
    axis.set_xlabel("Stage")
    axis.set_ylabel("Parameter value")
    axis.tick_params(axis="x", rotation=45)
    axis.legend(loc="best", ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_reprojection_by_stage_png(path: Path, *, stage_history: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    stages = [entry["stage"] for entry in stage_history]
    train = [float(entry.get("train_median_px", 0.0)) for entry in stage_history]
    held = [entry.get("held_out_median_px") for entry in stage_history]
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(stages, train, marker="o", label="train median")
    held_values = [value if value is not None else np.nan for value in held]
    axis.plot(stages, held_values, marker="s", label="held-out median")
    axis.set_title("Reprojection by stage")
    axis.set_xlabel("Stage")
    axis.set_ylabel("pixels")
    axis.tick_params(axis="x", rotation=45)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_distortion_curve_by_stage_png(
    path: Path,
    *,
    stage_history: list[dict[str, Any]],
    width: int,
    height: int,
) -> Path:
    from scene_recon.calibration.opensfm_synthetic import make_brown_camera

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    for entry in stage_history:
        camera_payload = entry.get("camera")
        if not camera_payload:
            continue
        camera = make_brown_camera(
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
            width=width,
            height=height,
        )
        radii_px, displacements = radial_displacement_curve(
            camera,
            width=width,
            height=height,
        )
        axis.plot(radii_px, displacements, label=str(entry["stage"]))
    axis.set_title("Radial displacement by stage")
    axis.set_xlabel("image radius (px)")
    axis.set_ylabel("radial displacement (px)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_residual_vectors_by_stage_png(
    path: Path,
    *,
    state: JointSolveState,
    stage: str,
    sample_count: int = 250,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    errors_x: list[float] = []
    errors_y: list[float] = []
    count = 0
    for component in iter_components(state):
        max_dim = max(component.width, component.height)
        for observation in component.observations:
            if observation.held_out:
                continue
            pose = component.shots[observation.shot_id]
            point = component.points[observation.point_id]
            cam_point = pose.transform(point)
            if cam_point[2] <= 0.0:
                continue
            projected = state.camera.project(cam_point)
            delta = (projected - np.asarray(observation.uv, dtype=float)) * max_dim
            errors_x.append(float(delta[0]))
            errors_y.append(float(delta[1]))
            count += 1
            if count >= sample_count:
                break
        if count >= sample_count:
            break
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.quiver(
        np.zeros(len(errors_x)),
        np.zeros(len(errors_y)),
        errors_x,
        errors_y,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.003,
    )
    axis.set_title(f"Residual vectors ({stage})")
    axis.set_xlabel("dx (px)")
    axis.set_ylabel("dy (px)")
    axis.axhline(0.0, color="black", linewidth=0.5)
    axis.axvline(0.0, color="black", linewidth=0.5)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def generate_phase5_report(
    report_dir: Path,
    *,
    state: JointSolveState,
    stage_history: list[dict[str, Any]],
) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)
    width = iter_components(state)[0].width
    height = iter_components(state)[0].height
    artifacts = {
        "stage_convergence_png": str(
            write_stage_convergence_png(
                stage_convergence_png(report_dir),
                stage_history=stage_history,
                parameter_status=state.parameter_status,
            )
        ),
        "reprojection_by_stage_png": str(
            write_reprojection_by_stage_png(
                reprojection_by_stage_png(report_dir),
                stage_history=stage_history,
            )
        ),
        "distortion_curve_by_stage_png": str(
            write_distortion_curve_by_stage_png(
                distortion_curve_by_stage_png(report_dir),
                stage_history=stage_history,
                width=width,
                height=height,
            )
        ),
    }
    final_stage = stage_history[-1]["stage"] if stage_history else "final"
    artifacts["residual_vectors_by_stage_png"] = str(
        write_residual_vectors_by_stage_png(
            residual_vectors_by_stage_png(report_dir),
            state=state,
            stage=final_stage,
        )
    )
    _ = reprojection_errors(state, held_out_only=False)
    return artifacts

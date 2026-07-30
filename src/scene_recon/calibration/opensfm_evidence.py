from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from scene_recon.calibration.manifest import CONTRACT_VERSIONS
from scene_recon.calibration.opensfm_covariance import (
    camera_intrinsic_covariance_payload,
    read_camera_covariance_from_ba,
    write_camera_intrinsic_covariance_json,
)
from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES, brown_mask_for
from scene_recon.calibration.opensfm_synthetic import (
    CAMERA_ID,
    brown_params,
    conditioned_brown_scene,
    mask_sweep_cases,
    run_brown_ba,
    setup_conditioned_brown_ba,
)
from scene_recon.calibration.paths import (
    calibration_report_dir,
    covariance_correlation_png,
    opensfm_regression_json,
    parameter_lock_matrix_png,
    phase1_evidence_run_dir,
    write_json_atomic,
)


def _normalized_movement_matrix(
    cases: list[tuple[str, list[int], set[int]]],
) -> tuple[np.ndarray, list[str], list[str]]:
    labels = [name for name, _, _ in cases]
    movement = np.zeros((len(cases), len(BROWN_PARAM_NAMES)), dtype=float)
    for row, (_, mask, _) in enumerate(cases):
        scene = conditioned_brown_scene()
        start = brown_params(scene.initial_camera)
        ba = setup_conditioned_brown_ba(scene, mask=mask)
        run_brown_ba(ba)
        end = brown_params(ba.get_camera(CAMERA_ID))
        delta = np.abs(end - start)
        scale = np.maximum(np.abs(start), 1e-6)
        movement[row] = delta / scale
    return movement, labels, list(BROWN_PARAM_NAMES)


def write_parameter_lock_matrix_png(
    path: Path,
    movement: np.ndarray,
    row_labels: list[str],
    column_labels: list[str],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(movement, aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(column_labels)))
    axis.set_xticklabels(column_labels, rotation=45, ha="right")
    axis.set_yticks(range(len(row_labels)))
    axis.set_yticklabels(row_labels)
    axis.set_title("Requested mask vs observed normalized parameter movement")
    axis.set_xlabel("Brown parameter")
    axis.set_ylabel("Mask case")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def write_covariance_correlation_png(path: Path, covariance: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    diagonal = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = covariance / np.outer(diagonal, diagonal)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(correlation, 1.0)

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axis.set_xticks(range(len(BROWN_PARAM_NAMES)))
    axis.set_xticklabels(BROWN_PARAM_NAMES, rotation=45, ha="right")
    axis.set_yticks(range(len(BROWN_PARAM_NAMES)))
    axis.set_yticklabels(BROWN_PARAM_NAMES)
    axis.set_title("Brown intrinsic correlation (conditioned synthetic solve)")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _regression_metrics(scene, *, mask: list[int] | None) -> dict[str, Any]:
    before = brown_params(scene.initial_camera)
    ba = setup_conditioned_brown_ba(scene, mask=mask)
    run_brown_ba(ba)
    after = brown_params(ba.get_camera(CAMERA_ID))
    delta = np.abs(after - before)
    return {
        "mask": mask,
        "parameter_delta": {
            name: float(delta[index]) for index, name in enumerate(BROWN_PARAM_NAMES)
        },
        "aspect_ratio_delta": float(delta[6]),
        "focal_delta": float(delta[5]),
        "brief_report": ba.brief_report(),
    }


def write_opensfm_regression_json(path: Path) -> Path:
    scene = conditioned_brown_scene()
    stock = _regression_metrics(scene, mask=None)
    explicit_focal = _regression_metrics(scene, mask=brown_mask_for("focal"))
    payload = {
        "schema": "opensfm_regression",
        "version": CONTRACT_VERSIONS.get("opensfm_regression", "1"),
        "stock_mask_absent": stock,
        "explicit_focal_mask": explicit_focal,
        "checks": {
            "stock_locks_aspect_ratio": stock["aspect_ratio_delta"] < 1e-8,
            "stock_moves_focal": stock["focal_delta"] > 1e-5,
            "explicit_focal_locks_aspect_ratio": explicit_focal["aspect_ratio_delta"]
            < 1e-8,
            "explicit_focal_moves_focal": explicit_focal["focal_delta"] > 1e-5,
        },
    }
    write_json_atomic(path, payload)
    return path


def generate_phase1_opensfm_evidence(
    report_dir: Path | None = None,
    *,
    data_root: Path | None = None,
    run_ts: str | None = None,
) -> dict[str, Path]:
    """Generate Phase 1 confidence artifacts for a conditioned synthetic Brown scene."""
    if report_dir is None:
        if data_root is None:
            raise ValueError("report_dir or data_root is required")
        report_dir = calibration_report_dir(phase1_evidence_run_dir(data_root, run_ts))
    else:
        report_dir = Path(report_dir)

    report_dir.mkdir(parents=True, exist_ok=True)

    movement, row_labels, column_labels = _normalized_movement_matrix(mask_sweep_cases())
    lock_png = write_parameter_lock_matrix_png(
        parameter_lock_matrix_png(report_dir),
        movement,
        row_labels,
        column_labels,
    )

    scene = conditioned_brown_scene()
    ba = setup_conditioned_brown_ba(scene, mask=brown_mask_for("focal"))
    ba.set_compute_covariances(True)
    run_brown_ba(ba)
    payload = read_camera_covariance_from_ba(ba, CAMERA_ID)
    covariance_json = write_camera_intrinsic_covariance_json(
        report_dir / "camera_intrinsic_covariance.json",
        camera_id=CAMERA_ID,
        covariance=np.asarray(payload["covariance"]),
        valid=payload["valid"],
        optimized_indices=payload["optimized_indices"],
    )
    corr_png = write_covariance_correlation_png(
        covariance_correlation_png(report_dir),
        np.asarray(payload["covariance"]),
    )
    regression_json = write_opensfm_regression_json(opensfm_regression_json(report_dir))

    manifest_path = report_dir / "phase1_evidence_manifest.json"
    manifest = {
        "schema": "phase1_opensfm_evidence",
        "artifacts": {
            "parameter_lock_matrix_png": str(lock_png),
            "covariance_correlation_png": str(corr_png),
            "opensfm_regression_json": str(regression_json),
            "camera_intrinsic_covariance_json": str(covariance_json),
        },
    }
    write_json_atomic(manifest_path, manifest)

    return {
        "parameter_lock_matrix_png": lock_png,
        "covariance_correlation_png": corr_png,
        "opensfm_regression_json": regression_json,
        "camera_intrinsic_covariance_json": covariance_json,
        "phase1_evidence_manifest_json": manifest_path,
    }


def load_opensfm_regression_checks(path: Path) -> dict[str, bool]:
    payload = json.loads(path.read_text())
    return dict(payload["checks"])

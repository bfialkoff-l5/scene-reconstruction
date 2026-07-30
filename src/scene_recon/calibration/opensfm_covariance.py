from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from scene_recon.calibration.manifest import CONTRACT_VERSIONS
from scene_recon.calibration.opensfm_mask import BROWN_PARAM_COUNT, BROWN_PARAM_NAMES


def camera_intrinsic_covariance_payload(
    *,
    camera_id: str,
    covariance: np.ndarray,
    valid: bool,
    optimized_indices: list[int],
) -> dict[str, Any]:
    matrix = np.asarray(covariance, dtype=float)
    if matrix.shape != (BROWN_PARAM_COUNT, BROWN_PARAM_COUNT):
        raise ValueError(
            f"expected covariance shape {(BROWN_PARAM_COUNT, BROWN_PARAM_COUNT)}, "
            f"got {matrix.shape}"
        )

    diagonal = matrix.diagonal().tolist()
    std_dev = np.sqrt(np.clip(np.diag(matrix), 0.0, None)).tolist()
    finite = bool(np.all(np.isfinite(matrix)))
    degenerate = not valid or not finite

    return {
        "schema": "camera_intrinsic_covariance",
        "version": CONTRACT_VERSIONS["camera_intrinsic_covariance"],
        "camera_id": camera_id,
        "parameter_names": list(BROWN_PARAM_NAMES),
        "parameter_count": BROWN_PARAM_COUNT,
        "optimized_indices": optimized_indices,
        "optimized_parameter_names": [
            BROWN_PARAM_NAMES[index] for index in optimized_indices
        ],
        "valid": valid,
        "finite": finite,
        "degenerate": degenerate,
        "covariance": matrix.tolist(),
        "std_dev": std_dev,
        "variance": diagonal,
    }


def write_camera_intrinsic_covariance_json(
    path: Path,
    *,
    camera_id: str,
    covariance: np.ndarray,
    valid: bool,
    optimized_indices: list[int],
) -> Path:
    payload = camera_intrinsic_covariance_payload(
        camera_id=camera_id,
        covariance=covariance,
        valid=valid,
        optimized_indices=optimized_indices,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def read_camera_covariance_from_ba(ba: Any, camera_id: str) -> dict[str, Any]:
    """Extract camera intrinsic covariance from a pybundle.BundleAdjuster.

    Ceres covariance estimation requires a gauge-fixed problem (e.g.
    ``ba.set_gauge_fix_shots(...)``) and enough constraints; otherwise
    ``valid`` is false and ``degenerate`` is true.
    """
    if not ba.has_camera_covariance(camera_id):
        raise ValueError(f"camera {camera_id!r} has no estimated covariance")
    covariance = np.asarray(ba.get_camera_covariance(camera_id), dtype=float)
    valid = bool(ba.get_camera_covariance_estimation_valid(camera_id))
    if ba.has_explicit_brown_parameter_optimize_mask(camera_id):
        optimized_indices = list(ba.get_camera_brown_parameter_optimize_mask(camera_id))
    else:
        optimized_indices = [index for index in range(BROWN_PARAM_COUNT) if index != 6]
    return camera_intrinsic_covariance_payload(
        camera_id=camera_id,
        covariance=covariance,
        valid=valid,
        optimized_indices=optimized_indices,
    )

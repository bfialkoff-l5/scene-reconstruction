from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scene_recon.calibration.opensfm_covariance import (
    camera_intrinsic_covariance_payload,
    write_camera_intrinsic_covariance_json,
)
from scene_recon.calibration.opensfm_mask import BROWN_PARAM_COUNT


def test_camera_intrinsic_covariance_payload_marks_degenerate_when_invalid() -> None:
    covariance = np.eye(BROWN_PARAM_COUNT)
    payload = camera_intrinsic_covariance_payload(
        camera_id="cam",
        covariance=covariance,
        valid=False,
        optimized_indices=[5],
    )
    assert payload["valid"] is False
    assert payload["finite"] is True
    assert payload["degenerate"] is True
    assert payload["optimized_indices"] == [5]


def test_write_camera_intrinsic_covariance_json_round_trip(tmp_path: Path) -> None:
    covariance = np.diag(np.linspace(1e-6, 9e-6, BROWN_PARAM_COUNT))
    path = write_camera_intrinsic_covariance_json(
        tmp_path / "camera_covariance.json",
        camera_id="cam",
        covariance=covariance,
        valid=True,
        optimized_indices=[5, 7, 8],
    )
    payload = json.loads(path.read_text())
    assert payload["schema"] == "camera_intrinsic_covariance"
    assert payload["camera_id"] == "cam"
    assert len(payload["covariance"]) == BROWN_PARAM_COUNT


def test_camera_intrinsic_covariance_payload_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="expected covariance shape"):
        camera_intrinsic_covariance_payload(
            camera_id="cam",
            covariance=np.eye(3),
            valid=True,
            optimized_indices=[0],
        )

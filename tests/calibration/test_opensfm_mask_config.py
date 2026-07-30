from __future__ import annotations

import pytest

from scene_recon.calibration.opensfm_mask import (
    BROWN_PARAM_COUNT,
    BROWN_PARAM_INDEX,
    apply_brown_mask_for_camera,
    apply_brown_mask_to_config,
    brown_mask_for,
    validate_brown_mask,
)


def test_brown_mask_for_known_names() -> None:
    assert brown_mask_for("focal") == [5]
    assert brown_mask_for("aspect_ratio") == [6]
    assert brown_mask_for("k1", "k2", "k3") == [0, 1, 2]
    assert brown_mask_for("p1", "p2") == [3, 4]
    assert brown_mask_for("c_x", "c_y") == [7, 8]


def test_validate_brown_mask_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range"):
        validate_brown_mask([9])


def test_apply_brown_mask_to_config_copies() -> None:
    base = {"optimize_camera_parameters": True, "brown_camera_parameter_optimize_mask": None}
    updated = apply_brown_mask_to_config(base, [5])
    assert updated["brown_camera_parameter_optimize_mask"] == [5]
    assert base["brown_camera_parameter_optimize_mask"] is None


def test_apply_brown_mask_for_camera() -> None:
    base: dict = {}
    updated = apply_brown_mask_for_camera(base, "cam-a", [6])
    assert updated["brown_camera_parameter_optimize_masks"] == {"cam-a": [6]}


def test_brown_param_index_covers_all_indices() -> None:
    assert len(BROWN_PARAM_INDEX) == BROWN_PARAM_COUNT
    assert sorted(BROWN_PARAM_INDEX.values()) == list(range(BROWN_PARAM_COUNT))

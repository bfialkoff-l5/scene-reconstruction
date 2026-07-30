from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("opensfm")

from opensfm import pysfm  # noqa: E402

from scene_recon.calibration.opensfm_mask import brown_mask_for  # noqa: E402
from scene_recon.calibration.opensfm_synthetic import (  # noqa: E402
    brown_params,
    build_brown_reconstruction_map,
    conditioned_brown_scene,
)


def test_ba_helpers_bundle_honors_brown_mask_config() -> None:
    scene = conditioned_brown_scene()
    rec, base_config = build_brown_reconstruction_map(scene)
    camera_priors = {scene.camera_id: copy.deepcopy(scene.true_camera)}
    rig_priors = dict(rec.rig_cameras.items())

    before = brown_params(rec.get_camera(scene.camera_id))

    stock_config = dict(base_config)
    stock_config["bundle_use_gps"] = False
    stock_config["bundle_use_rotation_prior"] = False
    stock_config["optimize_camera_parameters"] = True
    stock_config["brown_camera_parameter_optimize_mask"] = None
    pysfm.BAHelpers.bundle(rec.map, camera_priors, rig_priors, [], stock_config)
    stock_after = brown_params(rec.get_camera(scene.camera_id))
    stock_delta = np.abs(stock_after - before)

    rec, base_config = build_brown_reconstruction_map(scene)
    focal_config = dict(base_config)
    focal_config["bundle_use_gps"] = False
    focal_config["bundle_use_rotation_prior"] = False
    focal_config["optimize_camera_parameters"] = True
    focal_config["brown_camera_parameter_optimize_mask"] = brown_mask_for("focal")
    pysfm.BAHelpers.bundle(rec.map, camera_priors, rig_priors, [], focal_config)
    focal_after = brown_params(rec.get_camera(scene.camera_id))
    focal_delta = np.abs(focal_after - before)

    assert stock_delta[6] < 1e-8
    assert stock_delta[5] > 1e-5
    assert focal_delta[6] < 1e-8
    assert focal_delta[5] > 1e-5
    for index in (0, 1, 2, 3, 4, 7, 8):
        assert focal_delta[index] < 1e-8

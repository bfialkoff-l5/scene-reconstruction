from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("opensfm")

from opensfm import pybundle, pygeometry  # noqa: E402

from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES, brown_mask_for  # noqa: E402
from scene_recon.calibration.opensfm_synthetic import brown_params, make_brown_camera  # noqa: E402


def _brown_params(camera) -> np.ndarray:
    return brown_params(camera)


def test_set_gauge_fix_shots_replaces_add_gauge_pairs() -> None:
    ba = pybundle.BundleAdjuster()
    camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    ba.add_camera("cam", camera, camera, True)
    ba.add_rig_camera("rig", pygeometry.Pose(), pygeometry.Pose(), True)
    ba.add_point("p0", np.array([0.0, 0.0, 0.0]), True)
    for shot_id in ("1", "2", "3"):
        ba.add_rig_instance(
            shot_id,
            pygeometry.Pose(),
            {shot_id: "cam"},
            {shot_id: "rig"},
            False,
        )
        ba.add_point_projection_observation(shot_id, "p0", np.array([0.0, 0.0]), 1.0)

    ba.add_gauge_fix_shots("1", "2")
    assert ba.get_gauge_fix_shots_count() == 1
    ba.set_gauge_fix_shots("2", "3")
    assert ba.get_gauge_fix_shots_count() == 1


def test_add_gauge_fix_shots_supports_multiple_components() -> None:
    ba = pybundle.BundleAdjuster()
    true_camera = make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    initial_camera = make_brown_camera(
        focal=0.84,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    ba.add_camera("cam", initial_camera, true_camera, False)
    ba.set_camera_brown_parameter_optimize_mask("cam", brown_mask_for("focal"))
    ba.add_rig_camera("rig", pygeometry.Pose(), pygeometry.Pose(), True)

    points = {
        "a0": np.array([-0.5, 0.1, 0.0]),
        "a1": np.array([0.4, -0.2, 0.0]),
        "b0": np.array([1.0, 0.3, 0.0]),
        "b1": np.array([1.5, -0.1, 0.0]),
    }
    for point_id, position in points.items():
        ba.add_point(point_id, position, False)

    origins = {
        "1": np.array([0.0, 0.0, -4.0]),
        "2": np.array([1.0, 0.0, -4.0]),
        "3": np.array([10.0, 0.0, -4.0]),
        "4": np.array([11.0, 0.0, -4.0]),
    }
    point_sets = {
        "1": ("a0", "a1"),
        "2": ("a0", "a1"),
        "3": ("b0", "b1"),
        "4": ("b0", "b1"),
    }
    for shot_id, origin in origins.items():
        pose = pygeometry.Pose()
        pose.set_origin(origin)
        ba.add_rig_instance(
            shot_id,
            pose,
            {shot_id: "cam"},
            {shot_id: "rig"},
            False,
        )
        for point_id in point_sets[shot_id]:
            cam_point = pose.transform(points[point_id])
            obs = true_camera.project(cam_point)
            ba.add_point_projection_observation(shot_id, point_id, obs, 1.0)

    before = _brown_params(ba.get_camera("cam"))
    ba.clear_gauge_fix_shots()
    ba.add_gauge_fix_shots("1", "2")
    ba.add_gauge_fix_shots("3", "4")
    assert ba.get_gauge_fix_shots_count() == 2
    ba.set_max_num_iterations(40)
    ba.set_linear_solver_type("DENSE_SCHUR")
    ba.set_num_threads(1)
    ba.run()
    after = _brown_params(ba.get_camera("cam"))
    assert abs(after[5] - before[5]) > 1e-5
    for index in (0, 1, 2, 3, 4, 6, 7, 8):
        assert abs(after[index] - before[index]) < 1e-8

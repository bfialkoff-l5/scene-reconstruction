from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("opensfm")

from opensfm import pybundle, pygeometry  # noqa: E402

from scene_recon.calibration.opensfm_covariance import (  # noqa: E402
    read_camera_covariance_from_ba,
    write_camera_intrinsic_covariance_json,
)
from scene_recon.calibration.opensfm_mask import brown_mask_for  # noqa: E402

CAMERA_ID = "brown_cam"
RIG_CAMERA_ID = "rig_cam"


def _brown_params(camera: pygeometry.Camera) -> np.ndarray:
    return np.array(
        [
            camera.k1,
            camera.k2,
            camera.k3,
            camera.p1,
            camera.p2,
            camera.focal,
            camera.aspect_ratio,
            camera.principal_point[0],
            camera.principal_point[1],
        ],
        dtype=float,
    )


def _make_brown_camera(
    *,
    focal: float,
    aspect_ratio: float,
    principal: tuple[float, float],
    distortion: tuple[float, float, float, float, float],
) -> pygeometry.Camera:
    camera = pygeometry.Camera.create_brown(
        focal,
        aspect_ratio,
        np.array(principal, dtype=float),
        np.array(distortion, dtype=float),
    )
    camera.width = 1600
    camera.height = 1200
    camera.id = CAMERA_ID
    return camera


def _setup_conditioned_brown_ba(
    true_camera: pygeometry.Camera,
    initial_camera: pygeometry.Camera,
    *,
    mask: list[int] | None,
) -> pybundle.BundleAdjuster:
    ba = pybundle.BundleAdjuster()
    ba.add_camera(CAMERA_ID, initial_camera, true_camera, False)
    ba.add_rig_camera(RIG_CAMERA_ID, pygeometry.Pose(), pygeometry.Pose(), True)

    rng = np.random.default_rng(7)
    points: dict[str, np.ndarray] = {}
    for point_idx in range(12):
        points[f"p{point_idx}"] = np.array(
            [
                rng.uniform(-1.5, 1.5),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-0.5, 0.5),
            ],
            dtype=float,
        )
        ba.add_point(f"p{point_idx}", points[f"p{point_idx}"], False)

    shot_origins = [
        np.array([0.0, 0.0, -4.0]),
        np.array([1.5, 0.2, -4.0]),
        np.array([3.0, -0.1, -4.0]),
        np.array([4.5, 0.3, -4.0]),
    ]
    for shot_idx, origin in enumerate(shot_origins, start=1):
        shot_id = str(shot_idx)
        pose = pygeometry.Pose()
        pose.set_origin(origin)
        ba.add_rig_instance(
            shot_id,
            pose,
            {shot_id: CAMERA_ID},
            {shot_id: RIG_CAMERA_ID},
            False,
        )

        for point_id, point in points.items():
            cam_point = pose.transform(point)
            if cam_point[2] <= 0.1:
                continue
            observation = true_camera.project(cam_point)
            ba.add_point_projection_observation(shot_id, point_id, observation, 1.0)

    ba.set_gauge_fix_shots("1", "2")

    if mask is not None:
        ba.set_camera_brown_parameter_optimize_mask(CAMERA_ID, mask)

    ba.set_max_num_iterations(50)
    ba.set_linear_solver_type("DENSE_SCHUR")
    ba.set_num_threads(1)
    return ba


def _run_brown_mask_ba(ba: pybundle.BundleAdjuster) -> pybundle.BundleAdjuster:
    ba.run()
    return ba


def _parameter_deltas(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.abs(after - before)


@pytest.mark.parametrize(
    ("mask", "expected_free"),
    [
        ([5], {5}),
        ([6], {6}),
        ([0, 1, 2], {0, 1, 2}),
        ([7, 8], {7, 8}),
        ([3, 4], {3, 4}),
    ],
)
def test_brown_mask_only_changes_requested_parameters(
    mask: list[int], expected_free: set[int]
) -> None:
    true_camera = _make_brown_camera(
        focal=0.92,
        aspect_ratio=1.01,
        principal=(0.01, -0.02),
        distortion=(-0.08, 0.02, 0.001, 0.0005, -0.0002),
    )
    initial_camera = _make_brown_camera(
        focal=0.86,
        aspect_ratio=0.97,
        principal=(0.05, -0.04),
        distortion=(-0.02, 0.0, 0.001, 0.0005, -0.0002),
    )

    before = _brown_params(initial_camera)
    ba = _run_brown_mask_ba(
        _setup_conditioned_brown_ba(true_camera, initial_camera, mask=mask)
    )
    after = _brown_params(ba.get_camera(CAMERA_ID))
    deltas = _parameter_deltas(before, after)

    fixed_indices = {index for index in range(9) if index not in expected_free}
    assert np.all(deltas[list(fixed_indices)] < 1e-8)
    assert np.any(deltas[list(expected_free)] > 1e-5)


def test_empty_mask_fixes_all_brown_parameters() -> None:
    true_camera = _make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    initial_camera = _make_brown_camera(
        focal=0.8,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )

    before = _brown_params(initial_camera)
    ba = _run_brown_mask_ba(
        _setup_conditioned_brown_ba(true_camera, initial_camera, mask=[])
    )
    after = _brown_params(ba.get_camera(CAMERA_ID))
    assert np.allclose(before, after, atol=1e-8)


def test_absent_mask_preserves_stock_aspect_ratio_lock() -> None:
    true_camera = _make_brown_camera(
        focal=0.9,
        aspect_ratio=1.02,
        principal=(0.0, 0.0),
        distortion=(-0.05, 0.01, 0.0, 0.0, 0.0),
    )
    initial_camera = _make_brown_camera(
        focal=0.84,
        aspect_ratio=0.95,
        principal=(0.0, 0.0),
        distortion=(-0.05, 0.01, 0.0, 0.0, 0.0),
    )

    before = _brown_params(initial_camera)
    ba = _run_brown_mask_ba(
        _setup_conditioned_brown_ba(true_camera, initial_camera, mask=None)
    )
    after = _brown_params(ba.get_camera(CAMERA_ID))
    deltas = _parameter_deltas(before, after)

    assert deltas[6] < 1e-8
    assert deltas[5] > 1e-5


def test_camera_covariance_finite_for_conditioned_scene(tmp_path) -> None:
    true_camera = _make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.04, 0.01, 0.0, 0.0, 0.0),
    )
    initial_camera = _make_brown_camera(
        focal=0.85,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.04, 0.01, 0.0, 0.0, 0.0),
    )

    ba = _setup_conditioned_brown_ba(
        true_camera, initial_camera, mask=brown_mask_for("focal")
    )
    ba.set_compute_covariances(True)
    ba.run()

    payload = read_camera_covariance_from_ba(ba, CAMERA_ID)
    assert payload["valid"] is True
    assert payload["finite"] is True
    assert payload["degenerate"] is False
    assert np.all(np.isfinite(payload["covariance"]))

    path = write_camera_intrinsic_covariance_json(
        tmp_path / "camera_covariance.json",
        camera_id=CAMERA_ID,
        covariance=np.asarray(payload["covariance"]),
        valid=payload["valid"],
        optimized_indices=payload["optimized_indices"],
    )
    assert path.exists()


def test_camera_covariance_degenerate_for_weak_scene() -> None:
    true_camera = _make_brown_camera(
        focal=0.9,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
    )
    initial_camera = _make_brown_camera(
        focal=0.85,
        aspect_ratio=1.0,
        principal=(0.0, 0.0),
        distortion=(-0.04, 0.01, 0.0, 0.0, 0.0),
    )

    ba = pybundle.BundleAdjuster()
    ba.add_camera(CAMERA_ID, initial_camera, true_camera, False)
    ba.add_rig_camera(RIG_CAMERA_ID, pygeometry.Pose(), pygeometry.Pose(), True)
    ba.add_rig_instance(
        "1",
        pygeometry.Pose(np.zeros(3), np.array([0.0, 0.0, -4.0])),
        {"1": CAMERA_ID},
        {"1": RIG_CAMERA_ID},
        False,
    )
    ba.add_point("p0", np.array([0.0, 0.0, 0.0]), False)
    ba.add_point_projection_observation("1", "p0", np.array([0.0, 0.0]), 1.0)
    ba.set_camera_brown_parameter_optimize_mask(CAMERA_ID, brown_mask_for("focal"))
    ba.set_compute_covariances(True)
    ba.set_max_num_iterations(10)
    ba.set_linear_solver_type("DENSE_QR")
    ba.run()

    assert ba.get_camera_covariance_estimation_valid(CAMERA_ID) is False

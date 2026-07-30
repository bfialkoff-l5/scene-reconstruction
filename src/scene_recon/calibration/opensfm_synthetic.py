from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scene_recon.calibration.opensfm_mask import BROWN_PARAM_COUNT, brown_mask_for

CAMERA_ID = "brown_cam"
RIG_CAMERA_ID = "rig_cam"


@dataclass(frozen=True)
class BrownSyntheticScene:
    true_camera: Any
    initial_camera: Any
    camera_id: str = CAMERA_ID
    rig_camera_id: str = RIG_CAMERA_ID


def brown_params(camera: Any) -> np.ndarray:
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


def make_brown_camera(
    *,
    focal: float,
    aspect_ratio: float,
    principal: tuple[float, float],
    distortion: tuple[float, float, float, float, float],
    camera_id: str = CAMERA_ID,
    width: int = 1600,
    height: int = 1200,
) -> Any:
    from opensfm import pygeometry

    camera = pygeometry.Camera.create_brown(
        focal,
        aspect_ratio,
        np.array(principal, dtype=float),
        np.array(distortion, dtype=float),
    )
    camera.width = width
    camera.height = height
    camera.id = camera_id
    return camera


def conditioned_brown_scene() -> BrownSyntheticScene:
    true_camera = make_brown_camera(
        focal=0.92,
        aspect_ratio=1.01,
        principal=(0.01, -0.02),
        distortion=(-0.08, 0.02, 0.001, 0.0005, -0.0002),
    )
    initial_camera = make_brown_camera(
        focal=0.86,
        aspect_ratio=0.97,
        principal=(0.05, -0.04),
        distortion=(-0.02, 0.0, 0.001, 0.0005, -0.0002),
    )
    return BrownSyntheticScene(true_camera=true_camera, initial_camera=initial_camera)


def setup_conditioned_brown_ba(
    scene: BrownSyntheticScene,
    *,
    mask: list[int] | None,
) -> Any:
    from opensfm import pybundle, pygeometry

    ba = pybundle.BundleAdjuster()
    ba.add_camera(scene.camera_id, scene.initial_camera, scene.true_camera, False)
    ba.add_rig_camera(
        scene.rig_camera_id,
        pygeometry.Pose(),
        pygeometry.Pose(),
        True,
    )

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
            {shot_id: scene.camera_id},
            {shot_id: scene.rig_camera_id},
            False,
        )
        for point_id, point in points.items():
            cam_point = pose.transform(point)
            if cam_point[2] <= 0.1:
                continue
            observation = scene.true_camera.project(cam_point)
            ba.add_point_projection_observation(
                shot_id,
                point_id,
                observation,
                1.0,
            )

    ba.set_gauge_fix_shots("1", "2")
    if mask is not None:
        ba.set_camera_brown_parameter_optimize_mask(scene.camera_id, mask)

    ba.set_max_num_iterations(50)
    ba.set_linear_solver_type("DENSE_SCHUR")
    ba.set_num_threads(1)
    return ba


def run_brown_ba(ba: Any) -> Any:
    ba.run()
    return ba


def parameter_deltas(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.abs(after - before)


def build_brown_reconstruction_map(scene: BrownSyntheticScene) -> Any:
    """Build a types.Reconstruction map for BAHelpers.bundle()."""
    from opensfm import config, pymap, types

    rec = types.Reconstruction()
    rec.add_camera(scene.initial_camera)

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
        rec.create_point(f"p{point_idx}", points[f"p{point_idx}"])

    shot_origins = [
        np.array([0.0, 0.0, -4.0]),
        np.array([1.5, 0.2, -4.0]),
        np.array([3.0, -0.1, -4.0]),
        np.array([4.5, 0.3, -4.0]),
    ]
    for shot_idx, origin in enumerate(shot_origins, start=1):
        shot_id = str(shot_idx)
        from opensfm import pygeometry

        shot_pose = pygeometry.Pose()
        shot_pose.set_origin(origin)
        rec.create_shot(shot_id, scene.camera_id, shot_pose)
        for point_id, point in points.items():
            cam_point = shot_pose.transform(point)
            if cam_point[2] <= 0.1:
                continue
            projected = scene.true_camera.project(cam_point)
            rec.add_observation(
                shot_id,
                point_id,
                pymap.Observation(
                    float(projected[0]),
                    float(projected[1]),
                    1.0,
                    255,
                    0,
                    0,
                    point_idx,
                    0,
                    0,
                ),
            )

    return rec, config.default_config()


def mask_sweep_cases() -> list[tuple[str, list[int], set[int]]]:
    return [
        ("focal", brown_mask_for("focal"), {5}),
        ("aspect", brown_mask_for("aspect_ratio"), {6}),
        ("radial", brown_mask_for("k1", "k2", "k3"), {0, 1, 2}),
        ("principal", brown_mask_for("c_x", "c_y"), {7, 8}),
        ("tangential", brown_mask_for("p1", "p2"), {3, 4}),
    ]


def empty_parameter_mask() -> list[int]:
    return []


def stock_parameter_mask() -> None:
    return None


def all_brown_parameter_names() -> tuple[str, ...]:
    from scene_recon.calibration.opensfm_mask import BROWN_PARAM_NAMES

    return BROWN_PARAM_NAMES


def brown_parameter_count() -> int:
    return BROWN_PARAM_COUNT

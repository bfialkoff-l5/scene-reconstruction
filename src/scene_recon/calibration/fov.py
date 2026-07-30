from __future__ import annotations

import math
from enum import Enum

from scene_recon.calibration.intrinsics_io import BrownIntrinsics


class FovAxis(str, Enum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    DIAGONAL = "diagonal"


def focal_from_fov(
    *,
    width: int,
    height: int,
    fov_deg: float,
    axis: FovAxis,
) -> float:
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    if fov_deg <= 0.0 or fov_deg >= 180.0:
        raise ValueError(f"FOV must be in (0, 180) degrees, got {fov_deg}")

    half_fov_rad = math.radians(fov_deg / 2.0)
    tan_half = math.tan(half_fov_rad)

    if axis is FovAxis.HORIZONTAL:
        return (width / 2.0) / tan_half
    if axis is FovAxis.VERTICAL:
        return (height / 2.0) / tan_half
    if axis is FovAxis.DIAGONAL:
        half_diagonal = math.hypot(width, height) / 2.0
        return half_diagonal / tan_half
    raise ValueError(f"unsupported FOV axis: {axis!r}")


def seed_intrinsics(
    *,
    width: int,
    height: int,
    fov_deg: float,
    axis: FovAxis,
) -> BrownIntrinsics:
    focal = focal_from_fov(width=width, height=height, fov_deg=fov_deg, axis=axis)
    return BrownIntrinsics(
        fx=focal,
        fy=focal,
        cx=width / 2.0,
        cy=height / 2.0,
        k1=0.0,
        k2=0.0,
        p1=0.0,
        p2=0.0,
        k3=0.0,
        width=width,
        height=height,
    )

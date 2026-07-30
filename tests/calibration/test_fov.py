from __future__ import annotations

import pytest

from scene_recon.calibration.fov import FovAxis, focal_from_fov, seed_intrinsics


GOLDEN_FOV_CASES = [
    pytest.param(1920, 1080, 73.7, FovAxis.HORIZONTAL, 1280.9265075355927, id="0088-horizontal"),
    pytest.param(1920, 1080, 45.0, FovAxis.VERTICAL, 1303.6753236814714, id="vertical-45"),
    pytest.param(640, 480, 60.0, FovAxis.DIAGONAL, 692.820323027551, id="vga-diagonal-60"),
]


@pytest.mark.parametrize(
    ("width", "height", "fov_deg", "axis", "expected_focal"),
    GOLDEN_FOV_CASES,
)
def test_focal_from_fov_golden(
    width: int,
    height: int,
    fov_deg: float,
    axis: FovAxis,
    expected_focal: float,
) -> None:
    focal = focal_from_fov(width=width, height=height, fov_deg=fov_deg, axis=axis)
    assert focal == pytest.approx(expected_focal, rel=1e-12)


def test_seed_intrinsics_zeros_distortion() -> None:
    intrinsics = seed_intrinsics(
        width=1920,
        height=1080,
        fov_deg=73.7,
        axis=FovAxis.HORIZONTAL,
    )
    assert intrinsics.fx == intrinsics.fy
    assert intrinsics.cx == pytest.approx(960.0)
    assert intrinsics.cy == pytest.approx(540.0)
    assert intrinsics.k1 == intrinsics.k2 == intrinsics.p1 == intrinsics.p2 == intrinsics.k3 == 0.0


@pytest.mark.parametrize("fov_deg", [0.0, 180.0, -10.0])
def test_focal_from_fov_rejects_invalid_angle(fov_deg: float) -> None:
    with pytest.raises(ValueError, match="FOV must be"):
        focal_from_fov(width=1920, height=1080, fov_deg=fov_deg, axis=FovAxis.HORIZONTAL)


def test_focal_from_fov_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions must be positive"):
        focal_from_fov(width=0, height=1080, fov_deg=73.7, axis=FovAxis.HORIZONTAL)

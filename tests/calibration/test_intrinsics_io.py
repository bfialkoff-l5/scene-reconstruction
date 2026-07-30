from __future__ import annotations

from pathlib import Path

import pytest

from scene_recon.calibration.intrinsics_io import (
    BrownIntrinsics,
    OpenSfMBrownParams,
    intrinsic_roundtrip_report,
    load_intrinsic_k_strict,
    validate_intrinsic_k_csv,
    write_intrinsic_k,
)
from scene_recon.camera import load_intrinsic_k


EXAMPLE_INTRINSICS = BrownIntrinsics(
    fx=2274.31688,
    fy=2276.21216,
    cx=945.863866,
    cy=493.567277,
    k1=-0.01915783,
    k2=0.12972421,
    p1=-0.01080202,
    p2=-0.00100774,
    k3=0.59895634,
    width=1920,
    height=1080,
)


def test_write_intrinsic_k_exact_shape(tmp_path: Path) -> None:
    path = tmp_path / "intrinsicK.csv"
    write_intrinsic_k(path, EXAMPLE_INTRINSICS)

    lines = path.read_text().splitlines()
    assert len(lines) == 4
    for line in lines:
        assert line.count(",") == 4

    assert lines[0].endswith(",,")
    assert lines[1].endswith(",,")
    assert lines[2].endswith(",,")
    loaded = validate_intrinsic_k_csv(path)
    assert loaded.k1 == pytest.approx(EXAMPLE_INTRINSICS.k1)
    assert loaded.k3 == pytest.approx(EXAMPLE_INTRINSICS.k3)


def test_intrinsic_k_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "intrinsicK.csv"
    write_intrinsic_k(path, EXAMPLE_INTRINSICS)
    loaded = load_intrinsic_k_strict(path, width=1920, height=1080)

    for name in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"):
        assert getattr(loaded, name) == pytest.approx(getattr(EXAMPLE_INTRINSICS, name))


def test_load_intrinsic_k_lenient_behavior_preserved(tmp_path: Path) -> None:
    path = tmp_path / "intrinsicK.csv"
    write_intrinsic_k(path, EXAMPLE_INTRINSICS)
    path.write_text(path.read_text() + "\n\n")

    fx, fy, cx, cy, k1, k2, p1, p2, k3 = load_intrinsic_k(path)
    assert fx == pytest.approx(EXAMPLE_INTRINSICS.fx)
    assert fy == pytest.approx(EXAMPLE_INTRINSICS.fy)
    assert cx == pytest.approx(EXAMPLE_INTRINSICS.cx)
    assert cy == pytest.approx(EXAMPLE_INTRINSICS.cy)
    assert k3 == pytest.approx(EXAMPLE_INTRINSICS.k3)


def test_opensfm_pixel_round_trip() -> None:
    normalized = EXAMPLE_INTRINSICS.to_opensfm()
    reconstructed = normalized.to_pixel(width=1920, height=1080)

    assert normalized.focal == pytest.approx(EXAMPLE_INTRINSICS.fx / 1920)
    assert normalized.aspect_ratio == pytest.approx(EXAMPLE_INTRINSICS.fy / EXAMPLE_INTRINSICS.fx)
    assert normalized.c_x == pytest.approx((EXAMPLE_INTRINSICS.cx - 960) / 1920)
    assert normalized.c_y == pytest.approx((EXAMPLE_INTRINSICS.cy - 540) / 1920)

    for name in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"):
        assert getattr(reconstructed, name) == pytest.approx(
            getattr(EXAMPLE_INTRINSICS, name), rel=0, abs=1e-9
        )


def test_opensfm_from_pixel_matches_camera_normalization() -> None:
    from scene_recon.camera import Camera

    cam = Camera(
        fx=EXAMPLE_INTRINSICS.fx,
        fy=EXAMPLE_INTRINSICS.fy,
        cx=EXAMPLE_INTRINSICS.cx,
        cy=EXAMPLE_INTRINSICS.cy,
        k1=EXAMPLE_INTRINSICS.k1,
        k2=EXAMPLE_INTRINSICS.k2,
        p1=EXAMPLE_INTRINSICS.p1,
        p2=EXAMPLE_INTRINSICS.p2,
        k3=EXAMPLE_INTRINSICS.k3,
        width=1920,
        height=1080,
    )
    normalized = OpenSfMBrownParams.from_pixel(EXAMPLE_INTRINSICS)
    assert normalized.focal == pytest.approx(cam.focal_x)
    assert normalized.focal * normalized.aspect_ratio == pytest.approx(cam.focal_y)
    assert normalized.c_x == pytest.approx(cam.c_x)
    assert normalized.c_y == pytest.approx(cam.c_y)


def test_intrinsic_roundtrip_report() -> None:
    report = intrinsic_roundtrip_report(EXAMPLE_INTRINSICS)
    assert report["max_absolute_error"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "contents",
    [
        "1,0,0,,\n0,1,0,,\n0,0,1,,\n0,0,0,0,0\n0,0,0,0,0\n",
        "1,0,0\n0,1,0\n0,0,1\n0,0,0,0,0\n",
        "1,0,0,,\n0,1,0,,\n0,0,1,extra,,\n0,0,0,0,0\n",
        "1,0,0,1,\n0,1,0,,\n0,0,1,,\n0,0,0,0,0\n",
    ],
    ids=["too-many-rows", "too-few-columns", "too-many-columns", "non-empty-trailing"],
)
def test_validate_intrinsic_k_rejects_malformed(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "intrinsicK.csv"
    path.write_text(contents)
    with pytest.raises(ValueError):
        validate_intrinsic_k_csv(path)

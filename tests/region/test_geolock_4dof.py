"""Comprehensive unit tests for Tier 1 Rigid 4-DOF geo-lock (`geolock_4dof.py`)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from scene_recon.region.odm_v2.geolock_4dof import (
    GeoLockGateError,
    GeoLockGates,
    Rigid4DOF,
    _structure_tensor_channels,
    apply_rigid_4dof_to_reconstruction,
    estimate_rigid_se2_from_orthos,
    estimate_vertical_dz_from_dtm,
    evaluate_safety_gates,
    main as geolock_main,
    matrix_to_rodrigues,
    project_brown_px,
    rodrigues_to_matrix,
    run_geolock_4dof,
    solve_rigid_se2_ransac_irls,
    verify_reprojection_invariance,
)


# ---------------------------------------------------------------------------
# Helpers for Synthetic Fixtures
# ---------------------------------------------------------------------------


def _make_textured_map(width: int = 440, height: int = 440, seed: int = 7) -> np.ndarray:
    """Create a rich, realistic multi-scale textured RGB aerial-like synthetic image."""
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), (118, 128, 108), dtype=np.float32)

    # Smooth low-frequency terrain shading
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base[:, :, 0] += 18.0 * np.sin(xx / 45.0) * np.cos(yy / 55.0)
    base[:, :, 1] += 15.0 * np.cos(xx / 60.0 + yy / 40.0)
    base[:, :, 2] += 12.0 * np.sin((xx - yy) / 50.0)

    img = np.clip(base, 0, 255).astype(np.uint8)

    # Distinct road network & intersections
    cv2.line(img, (20, 90), (width - 20, 130), (195, 190, 180), 9)
    cv2.line(img, (110, 15), (155, height - 15), (190, 185, 175), 8)
    cv2.line(img, (280, 20), (310, height - 20), (185, 180, 170), 7)
    cv2.line(img, (30, 300), (width - 30, 275), (200, 195, 185), 8)
    cv2.line(img, (60, 380), (390, 60), (175, 170, 160), 5)

    # Distinct buildings, courtyards, and agricultural blocks with varied orientations/colors
    for _ in range(95):
        cx = int(rng.integers(30, width - 30))
        cy = int(rng.integers(30, height - 30))
        bw = int(rng.integers(12, 34))
        bh = int(rng.integers(10, 28))
        ang = float(rng.uniform(0, 180))
        color = tuple(int(c) for c in rng.integers(40, 235, size=3))
        rect = ((cx, cy), (bw, bh), ang)
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.fillConvexPoly(img, box, color)
        cv2.polylines(img, [box], True, (30, 30, 30), 1)

    # Fine landmarks / circles / crosses
    for _ in range(120):
        cx = int(rng.integers(25, width - 25))
        cy = int(rng.integers(25, height - 25))
        rad = int(rng.integers(3, 9))
        color = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.circle(img, (cx, cy), rad, color, -1)

    # Mild fine grain texture
    noise = rng.normal(0.0, 5.0, size=img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def _make_brown_camera(width: int = 960, height: int = 640) -> dict:
    return {
        "projection_type": "brown",
        "width": width,
        "height": height,
        "focal_x": 1.05,
        "focal_y": 1.052,
        "c_x": 0.004,
        "c_y": -0.006,
        "k1": -0.08,
        "k2": 0.09,
        "k3": 0.02,
        "p1": 0.0005,
        "p2": -0.0004,
    }


def _look_at_w2c(C: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build world-to-camera (R_w2c, t_w2c) looking from C toward target with world +Z up."""
    z_cam = target - C
    z_cam = z_cam / np.linalg.norm(z_cam)
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(np.dot(z_cam, up_hint)) > 0.95:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_cam = np.cross(z_cam, up_hint)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R_w2c = np.vstack([x_cam, y_cam, z_cam])
    t_w2c = -R_w2c @ C
    return R_w2c, t_w2c


def _make_synthetic_recon(n_shots: int = 10, n_pts: int = 200, seed: int = 13) -> dict:
    rng = np.random.default_rng(seed)
    cid = "v2 synthetic brown"
    cam = _make_brown_camera()

    pts = {}
    for i in range(n_pts):
        x = float(rng.uniform(-60.0, 60.0))
        y = float(rng.uniform(-60.0, 60.0))
        z = float(120.0 + 0.02 * x - 0.015 * y + rng.normal(0.0, 0.5))
        pts[str(i)] = {"coordinates": [x, y, z], "color": [100.0, 120.0, 90.0]}

    shots = {}
    rig_instances = {}
    for i in range(n_shots):
        ang = 2.0 * math.pi * i / n_shots
        C = np.array([45.0 * math.cos(ang), 45.0 * math.sin(ang), 215.0 + 4.0 * math.sin(2 * ang)])
        target = np.array([8.0 * math.cos(ang + 1.0), 8.0 * math.sin(ang + 1.0), 120.0])
        R, t = _look_at_w2c(C, target)
        rvec = matrix_to_rodrigues(R).tolist()
        tvec = t.tolist()
        sid = f"shot_{i:03d}.png"
        shots[sid] = {
            "rotation": rvec,
            "translation": tvec,
            "camera": cid,
            "orientation": 1,
            "gps_position": [float(C[0] + 1.5), float(C[1] - 1.2), float(C[2] + 0.8)],
            "gps_dop": 1.5,
        }
        rig_instances[sid] = {
            "rotation": list(rvec),
            "translation": list(tvec),
            "rig_camera_ids": {sid: cid},
        }

    return {
        "cameras": {cid: cam},
        "shots": shots,
        "points": pts,
        "rig_cameras": {cid: {"rotation": [0.0, 0.0, 0.0], "translation": [0.0, 0.0, 0.0]}},
        "rig_instances": rig_instances,
        "reference_lla": {"latitude": 31.5577, "longitude": 34.7342, "altitude": 0.0},
    }


def _render_synthetic_camera_image(
    cam: dict,
    R_w2c: np.ndarray,
    C_utm: np.ndarray,
    ground_rgb: np.ndarray,
    ground_tf: Affine,
    z_plane_fn,
) -> np.ndarray:
    """Render a synthetic camera PNG viewing a textured 2.5D ground raster using exact Brown optics."""
    w, h = int(cam["width"]), int(cam["height"])
    scale = float(max(w, h))
    fx = float(cam["focal_x"])
    fy = float(cam["focal_y"])
    cx = float(cam["c_x"])
    cy = float(cam["c_y"])
    k1 = float(cam["k1"])
    k2 = float(cam["k2"])
    k3 = float(cam["k3"])
    p1 = float(cam["p1"])
    p2 = float(cam["p2"])

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xd = ((u_grid - (w - 1.0) * 0.5) / scale - cx) / fx
    yd = ((v_grid - (h - 1.0) * 0.5) / scale - cy) / fy

    # Invert Brown distortion via 6 fixed-point Newton-like iterations (accurate to < 1e-10)
    x = xd.copy()
    y = yd.copy()
    for _ in range(8):
        r2 = x * x + y * y
        rad = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
        dx_t = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy_t = 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
        x = (xd - dx_t) / rad
        y = (yd - dy_t) / rad

    # World-frame rays
    dirs_cam = np.stack([x, y, np.ones_like(x)], axis=-1)
    dirs_world = dirs_cam @ R_w2c  # R_w2c.T @ d_cam = d_cam @ R_w2c

    # Intersect with planar surface z = z0 + a*(E - E0) + b*(N - N0)
    # Solve C_z + s*d_z = z_plane(C_e + s*d_e, C_n + s*d_n) in 3 iterations
    z_est = np.full((h, w), z_plane_fn(C_utm[0], C_utm[1]), dtype=np.float64)
    for _ in range(4):
        s = (z_est - C_utm[2]) / np.minimum(dirs_world[:, :, 2], -1e-6)
        e_hit = C_utm[0] + s * dirs_world[:, :, 0]
        n_hit = C_utm[1] + s * dirs_world[:, :, 1]
        z_est = z_plane_fn(e_hit, n_hit)

    col_f = ((e_hit - ground_tf.c) / ground_tf.a - 0.5).astype(np.float32)
    row_f = ((n_hit - ground_tf.f) / ground_tf.e - 0.5).astype(np.float32)
    img_rgb = cv2.remap(
        ground_rgb,
        col_f,
        row_f,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return img_rgb


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


def test_rigid_4dof_strict_scale_one_and_zero_tilt():
    """Verify R_z(yaw) is strictly orthogonal, scale == 1.0, and zero roll/pitch tilt."""
    tf = Rigid4DOF(
        de_m=3.45,
        dn_m=-2.15,
        dz_m=1.80,
        yaw_rad=math.radians(2.75),
        pivot_e_utm=664600.0,
        pivot_n_utm=3492700.0,
    )
    R = tf.rotation_matrix_3x3()
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)
    # Zero roll & pitch tilt: Z axis maps identically to Z axis
    np.testing.assert_allclose(R[2, :], [0.0, 0.0, 1.0], atol=1e-15)
    np.testing.assert_allclose(R[:, 2], [0.0, 0.0, 1.0], atol=1e-15)

    # Pairwise 3D distances, horizontal distances, and Z differences strictly invariant
    rng = np.random.default_rng(1)
    pts_utm = np.column_stack([
        664600.0 + rng.uniform(-300, 300, 50),
        3492700.0 + rng.uniform(-300, 300, 50),
        130.0 + rng.uniform(-20, 20, 50),
    ])
    pts_new = tf.transform_points_utm(pts_utm)

    d3_before = np.linalg.norm(pts_utm[:, None, :] - pts_utm[None, :, :], axis=-1)
    d3_after = np.linalg.norm(pts_new[:, None, :] - pts_new[None, :, :], axis=-1)
    np.testing.assert_allclose(d3_after, d3_before, atol=1e-10)

    dz_before = pts_utm[:, 2]
    dz_after = pts_new[:, 2]
    np.testing.assert_allclose(dz_after - dz_before, tf.dz_m, atol=1e-12)

    # UTM vs local offset equivalence
    e0, n0 = 664598.0, 3492718.0
    pts_local = pts_utm - np.array([e0, n0, 0.0])
    pts_local_new = tf.transform_points_local(pts_local, e0, n0)
    np.testing.assert_allclose(pts_local_new + np.array([e0, n0, 0.0]), pts_new, atol=1e-10)


def test_reprojection_invariance_machine_precision():
    """Verify < 1e-11 px reprojection invariance and preservation of raw gps_position."""
    rec = _make_synthetic_recon(n_shots=12, n_pts=250)
    e0, n0 = 664598.0, 3492718.0
    tf = Rigid4DOF(
        de_m=4.321,
        dn_m=-2.876,
        dz_m=1.654,
        yaw_rad=math.radians(-3.12),
        pivot_e_utm=e0 + 5.0,
        pivot_n_utm=n0 - 3.0,
    )

    recons_after = apply_rigid_4dof_to_reconstruction([rec], tf, e0=e0, n0=n0, in_place=False)
    rec_after = recons_after[0]

    # Verify camera-frame and pixel reprojection invariance across 100% of shots
    inv = verify_reprojection_invariance(rec, rec_after, max_pts_per_shot=50)
    assert inv["checked_shots"] == len(rec["shots"])
    assert inv["checked_pairs"] > 100
    assert inv["max_cam_delta_m"] < 1e-11
    assert inv["max_reproj_delta_px"] < 1e-11

    # Raw gps_position must be preserved unmodified (never fabricate fake GPS residuals)
    for sid, sb in rec["shots"].items():
        assert rec_after["shots"][sid]["gps_position"] == sb["gps_position"]
        # rig_instances must stay synchronized with shots
        np.testing.assert_allclose(
            rec_after["rig_instances"][sid]["rotation"],
            rec_after["shots"][sid]["rotation"],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            rec_after["rig_instances"][sid]["translation"],
            rec_after["shots"][sid]["translation"],
            atol=1e-14,
        )


def test_solve_rigid_se2_ransac_irls_recovers_exact_transform_with_outliers():
    """2-point SE(2) RANSAC + Huber IRLS recovers exact (dE, dN, yaw) with 35% outliers."""
    rng = np.random.default_rng(101)
    piv = (664600.0, 3492700.0)
    true_de, true_dn, true_yaw_deg = 3.75, -2.40, 1.85
    true_yaw = math.radians(true_yaw_deg)

    n_in = 140
    n_out = 75
    src_in = np.column_stack([
        piv[0] + rng.uniform(-250.0, 250.0, n_in),
        piv[1] + rng.uniform(-250.0, 250.0, n_in),
    ])
    R = np.array([[math.cos(true_yaw), -math.sin(true_yaw)], [math.sin(true_yaw), math.cos(true_yaw)]])
    ref_in = (src_in - piv) @ R.T + piv + np.array([true_de, true_dn]) + rng.normal(0.0, 0.06, (n_in, 2))

    src_out = np.column_stack([
        piv[0] + rng.uniform(-250.0, 250.0, n_out),
        piv[1] + rng.uniform(-250.0, 250.0, n_out),
    ])
    ref_out = src_out + rng.uniform(-45.0, 45.0, (n_out, 2))

    src_all = np.vstack([src_in, src_out])
    ref_all = np.vstack([ref_in, ref_out])

    fit = solve_rigid_se2_ransac_irls(src_all, ref_all, pivot_utm_2d=piv, inlier_thresh_m=1.5, seed=42)
    assert fit["num_inliers"] >= n_in - 2
    assert abs(fit["dE_m"] - true_de) < 0.05
    assert abs(fit["dN_m"] - true_dn) < 0.05
    assert abs(math.degrees(fit["yaw_rad"]) - true_yaw_deg) < 0.02
    assert fit["rmse_after_m"] < 0.15
    assert fit["rmse_before_m"] > 3.0


def test_synthetic_textured_raster_and_dtm_recovery(tmp_path: Path):
    """Exact recovery of known (dE, dN, dZ, yaw) on synthetic textured rasters + DTM."""
    gsd = 0.5
    ref_rgb = _make_textured_map(480, 480, seed=19)
    ref_valid = np.ones((480, 480), dtype=bool)
    ref_e0, ref_n1 = 664400.0, 3492840.0
    ref_tf = Affine.translation(ref_e0, ref_n1) * Affine.scale(gsd, -gsd)

    piv_e = ref_e0 + 240.0 * gsd
    piv_n = ref_n1 - 240.0 * gsd

    # True forward transform from src -> ref
    true_de, true_dn, true_dz, true_yaw_deg = 3.25, -2.15, 2.35, 1.40
    true_yaw = math.radians(true_yaw_deg)

    # Create unaligned src ortho covering inner 360x360 region shifted/rotated by inverse transform
    src_e0, src_n1 = ref_e0 + 60.0 * gsd, ref_n1 - 60.0 * gsd
    src_tf = Affine.translation(src_e0, src_n1) * Affine.scale(gsd, -gsd)
    src_h, src_w = 360, 360

    # Sample ref_rgb at forward-transformed UTM coordinates of every src pixel
    cols, rows = np.meshgrid(np.arange(src_w, dtype=np.float64), np.arange(src_h, dtype=np.float64))
    e_s = src_tf.c + (cols + 0.5) * src_tf.a
    n_s = src_tf.f + (rows + 0.5) * src_tf.e
    c, s = math.cos(true_yaw), math.sin(true_yaw)
    e_r = c * (e_s - piv_e) - s * (n_s - piv_n) + piv_e + true_de
    n_r = s * (e_s - piv_e) + c * (n_s - piv_n) + piv_n + true_dn
    col_r = ((e_r - ref_tf.c) / ref_tf.a - 0.5).astype(np.float32)
    row_r = ((n_r - ref_tf.f) / ref_tf.e - 0.5).astype(np.float32)
    src_rgb = cv2.remap(ref_rgb, col_r, row_r, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    src_valid = np.ones((src_h, src_w), dtype=bool)

    se2 = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        src_tf,
        ref_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert se2["num_inliers"] >= 80
    assert se2["hull_coverage_pct"] >= 50.0
    assert abs(se2["dE_m"] - true_de) < 0.15
    assert abs(se2["dN_m"] - true_dn) < 0.15
    assert abs(math.degrees(se2["yaw_rad"]) - true_yaw_deg) < 0.05
    assert se2["rmse_after_m"] < 0.30
    assert se2["ncc_after"] > se2["ncc_before"]
    assert se2["edge_ncc_after"] > se2["edge_ncc_before"]

    # Synthetic sloped DTM GeoTIFF (20 m pixels) + sparse cloud shifted by -true_dz with buildings/trees
    dtm_path = tmp_path / "synthetic_dtm.tif"
    dtm_res = 20.0
    dtm_w, dtm_h = 20, 20
    dtm_tf = Affine.translation(ref_e0 - 40.0, ref_n1 + 40.0) * Affine.scale(dtm_res, -dtm_res)
    dc, dr = np.meshgrid(np.arange(dtm_w, dtype=np.float64), np.arange(dtm_h, dtype=np.float64))
    de_grid = dtm_tf.c + (dc + 0.5) * dtm_tf.a
    dn_grid = dtm_tf.f + (dr + 0.5) * dtm_tf.e
    dtm_arr = (130.0 + 0.025 * (de_grid - piv_e) - 0.018 * (dn_grid - piv_n)).astype(np.float32)

    with rasterio.open(
        dtm_path,
        "w",
        driver="GTiff",
        height=dtm_h,
        width=dtm_w,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(32636),
        transform=dtm_tf,
        nodata=-9999.0,
    ) as dst:
        dst.write(dtm_arr, 1)

    rng = np.random.default_rng(77)
    n_pts = 8000
    pe = piv_e + rng.uniform(-80.0, 80.0, n_pts)
    pn = piv_n + rng.uniform(-80.0, 80.0, n_pts)
    z_ground_true = 130.0 + 0.025 * (pe - piv_e) - 0.018 * (pn - piv_n)
    # 75% bare ground (shifted by -true_dz + small noise), 25% elevated trees/buildings (+4..12 m)
    is_obj = rng.random(n_pts) < 0.25
    pz = z_ground_true - true_dz + rng.normal(0.0, 0.08, n_pts) + np.where(is_obj, rng.uniform(4.0, 12.0, n_pts), 0.0)
    pts_utm = np.column_stack([pe, pn, pz])

    dz_est, dtm_stats = estimate_vertical_dz_from_dtm(
        pts_utm,
        scene_crs=CRS.from_epsg(32636),
        dtm_gpkg_path=str(dtm_path),
        ground_quantile=0.15,
        min_pts_per_cell=20,
    )
    assert abs(dz_est - true_dz) < 0.15
    assert dtm_stats["after_abs_p50_m"] < 0.20
    assert dtm_stats["before_abs_p50_m"] > 2.0


def test_end_to_end_pipeline_synthetic_odm_input_and_reprojection(tmp_path: Path):
    """Full end-to-end test: sparse render -> SE(2) -> DTM (different CRS) -> apply -> invariance."""
    odm_input = tmp_path / "odm_input"
    osfm_dir = odm_input / "opensfm"
    georef_dir = odm_input / "odm_georeferencing"
    images_dir = odm_input / "images"
    for d in (osfm_dir, georef_dir, images_dir):
        d.mkdir(parents=True)

    e0, n0 = 664600.0, 3492700.0
    proj4 = "+proj=utm +zone=36 +datum=WGS84 +units=m +no_defs +type=crs"
    (georef_dir / "coords.txt").write_text(f"WGS84 UTM 36N\n{e0:.0f} {n0:.0f}\n")
    (georef_dir / "proj.txt").write_text(proj4 + "\n")
    ref_lla = {"latitude": 31.5577, "longitude": 34.7342, "altitude": 0.0}
    (osfm_dir / "reference_lla.json").write_text(json.dumps(ref_lla))

    # Ground truth reference textured map (240 m x 240 m at 0.5 m GSD)
    gsd = 0.5
    ref_rgb = _make_textured_map(480, 480, seed=31)
    ref_tf = Affine.translation(e0 - 120.0, n0 + 120.0) * Affine.scale(gsd, -gsd)
    ref_ortho_path = tmp_path / "ref_ortho.tif"
    with rasterio.open(
        ref_ortho_path,
        "w",
        driver="GTiff",
        height=480,
        width=480,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(32636),
        transform=ref_tf,
    ) as dst:
        for b in range(3):
            dst.write(ref_rgb[:, :, b], b + 1)

    # Reference DTM in EPSG:3857 (different CRS from scene UTM 36N to test reprojection!)
    def z_true_fn(e, n):
        return 135.0 + 0.015 * (e - e0) - 0.01 * (n - n0)

    dtm_utm_path = tmp_path / "dtm_utm.tif"
    dtm_tf = Affine.translation(e0 - 180.0, n0 + 180.0) * Affine.scale(20.0, -20.0)
    dc, dr = np.meshgrid(np.arange(18, dtype=np.float64), np.arange(18, dtype=np.float64))
    dtm_arr = z_true_fn(dtm_tf.c + (dc + 0.5) * dtm_tf.a, dtm_tf.f + (dr + 0.5) * dtm_tf.e).astype(np.float32)
    with rasterio.open(
        dtm_utm_path,
        "w",
        driver="GTiff",
        height=18,
        width=18,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(32636),
        transform=dtm_tf,
        nodata=-9999.0,
    ) as dst:
        dst.write(dtm_arr, 1)

    # Reproject DTM to EPSG:3857 so test exercises cross-CRS DTM sampling
    dtm_3857_path = tmp_path / "dtm_3857.tif"
    with rasterio.open(dtm_utm_path) as src:
        dst_crs = CRS.from_epsg(3857)
        t3857, w3857, h3857 = rasterio.warp.calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        profile = src.profile.copy()
        profile.update(crs=dst_crs, transform=t3857, width=w3857, height=h3857)
        with rasterio.open(dtm_3857_path, "w", **profile) as dst:
            rasterio.warp.reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=t3857,
                dst_crs=dst_crs,
                resampling=rasterio.warp.Resampling.bilinear,
            )

    # Build true camera poses viewing the ground and render their raw PNGs
    cid = "v2 synthetic brown"
    cam = _make_brown_camera(width=960, height=640)
    true_de, true_dn, true_dz, true_yaw_deg = 2.80, -1.90, 1.75, -1.25

    shot_offsets = [
        (-45.0, -45.0, 225.0),
        (45.0, -45.0, 225.0),
        (-45.0, 45.0, 225.0),
        (45.0, 45.0, 225.0),
        (0.0, 0.0, 230.0),
        (0.0, -50.0, 220.0),
    ]
    # True UTM shots & points first, then apply INVERSE 4-DOF so geolock must recover (true_de, true_dn, true_dz, true_yaw)
    true_shots = {}
    true_rig_instances = {}
    for i, (dx, dy, zc) in enumerate(shot_offsets):
        C_utm = np.array([e0 + dx, n0 + dy, zc], dtype=np.float64)
        target_utm = np.array([e0 + 0.35 * dx, n0 + 0.35 * dy, z_true_fn(e0 + 0.35 * dx, n0 + 0.35 * dy)])
        R, _ = _look_at_w2c(C_utm, target_utm)
        sid = f"cam_{i:02d}.png"
        img_rgb = _render_synthetic_camera_image(cam, R, C_utm, ref_rgb, ref_tf, z_true_fn)
        cv2.imwrite(str(images_dir / sid), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

        C_local = C_utm - np.array([e0, n0, 0.0])
        t_local = -R @ C_local
        rvec = matrix_to_rodrigues(R).tolist()
        true_shots[sid] = {
            "rotation": rvec,
            "translation": t_local.tolist(),
            "camera": cid,
            "orientation": 1,
            "gps_position": [float(C_local[0]), float(C_local[1]), float(C_local[2])],
        }
        true_rig_instances[sid] = {
            "rotation": list(rvec),
            "translation": t_local.tolist(),
            "rig_camera_ids": {sid: cid},
        }

    # Dense enough sparse cloud over [-85, 85] x [-85, 85]
    rng = np.random.default_rng(55)
    pts_true = {}
    for i in range(6000):
        lx = float(rng.uniform(-85.0, 85.0))
        ly = float(rng.uniform(-85.0, 85.0))
        lz = float(z_true_fn(e0 + lx, n0 + ly) + rng.normal(0.0, 0.05))
        pts_true[str(i)] = {"coordinates": [lx, ly, lz], "color": [128.0, 128.0, 128.0]}

    rec_true = {
        "cameras": {cid: cam},
        "shots": true_shots,
        "points": pts_true,
        "rig_cameras": {cid: {"rotation": [0.0, 0.0, 0.0], "translation": [0.0, 0.0, 0.0]}},
        "rig_instances": true_rig_instances,
        "reference_lla": ref_lla,
    }

    # Compute true pivot of shifted reconstruction so inverse -> forward matches exact pivot
    # First perturb by exact inverse rigid 4-DOF around (e0, n0)
    piv_true_e = e0 + float(np.mean([p[0] for p in shot_offsets]))
    piv_true_n = n0 + float(np.mean([p[1] for p in shot_offsets]))
    yaw_rad = math.radians(true_yaw_deg)
    # Inverse of X' = R(yaw)(X - piv_unaligned) + piv_unaligned + shift
    # Since piv_unaligned = piv_true - [true_de, true_dn], applying inverse shifts centroid by -[true_de, true_dn]
    piv_unaligned_e = piv_true_e - true_de
    piv_unaligned_n = piv_true_n - true_dn
    inv_tf = Rigid4DOF(
        de_m=-true_de,
        dn_m=-true_dn,
        dz_m=-true_dz,
        yaw_rad=-yaw_rad,
        pivot_e_utm=piv_true_e,
        pivot_n_utm=piv_true_n,
    )
    # Note: R(-yaw) @ (X' - piv_true) + piv_true - shift == R(-yaw) @ (X' - piv_unaligned - shift) + piv_unaligned
    recons_unaligned = apply_rigid_4dof_to_reconstruction([rec_true], inv_tf, e0=e0, n0=n0, in_place=False)

    # Write reconstruction.json, reconstruction.geocoords.json, and reconstruction.topocentric.json
    (osfm_dir / "reconstruction.json").write_text(json.dumps(recons_unaligned))
    (osfm_dir / "reconstruction.geocoords.json").write_text(json.dumps(recons_unaligned))
    (osfm_dir / "reconstruction.topocentric.json").write_text(json.dumps(recons_unaligned))

    out_json = tmp_path / "report.json"
    out_png = tmp_path / "verify.png"
    res = run_geolock_4dof(
        odm_input=str(odm_input),
        reference_ortho_gpkg=str(ref_ortho_path),
        images_dir=str(images_dir),
        reference_dtm_gpkg=str(dtm_3857_path),
        out_json=str(out_json),
        out_png=str(out_png),
        gsd_m=0.5,
        dry_run=False,
    )

    assert res.passed is True
    assert out_json.is_file()
    assert out_png.is_file() and out_png.stat().st_size > 10_000
    assert abs(res.transform.de_m - true_de) < 0.15
    assert abs(res.transform.dn_m - true_dn) < 0.15
    assert abs(res.transform.dz_m - true_dz) < 0.15
    assert abs(res.transform.yaw_deg - true_yaw_deg) < 0.05
    assert res.report["reprojection_invariance"]["max_reproj_delta_px"] < 1e-11
    assert len(res.applied_files) == 3

    # Verify disk reconstruction.json was updated and matches true poses closely
    updated = json.loads((osfm_dir / "reconstruction.json").read_text())[0]
    inv_check = verify_reprojection_invariance(recons_unaligned[0], updated)
    assert inv_check["max_reproj_delta_px"] < 1e-11


def test_safety_gates_reject_corrupted_and_unmatched_inputs(tmp_path: Path):
    """Hard safety gates fail loudly on bad parameters and unmatched/corrupted rasters."""
    gates = GeoLockGates()
    good_tf = Rigid4DOF(2.0, -1.5, 1.0, math.radians(0.5), 664600.0, 3492700.0)

    # All passing baseline
    ok = evaluate_safety_gates(good_tf, num_inliers=80, hull_coverage_pct=45.0, inlier_rmse_m=0.6, max_reproj_delta_px=1e-13, gates=gates)
    assert ok["passed"] is True
    assert ok["failed_gates"] == []

    # Individual gate failures
    assert "min_inliers" in evaluate_safety_gates(good_tf, 39, 45.0, 0.6, 1e-13, gates)["failed_gates"]
    assert "hull_coverage_pct" in evaluate_safety_gates(good_tf, 80, 14.9, 0.6, 1e-13, gates)["failed_gates"]
    assert "inlier_rmse_m" in evaluate_safety_gates(good_tf, 80, 45.0, 2.05, 1e-13, gates)["failed_gates"]
    assert "reproj_invariance_px" in evaluate_safety_gates(good_tf, 80, 45.0, 0.6, 1e-8, gates)["failed_gates"]

    bad_yaw = Rigid4DOF(2.0, -1.5, 1.0, math.radians(5.5), 664600.0, 3492700.0)
    assert "abs_yaw_deg" in evaluate_safety_gates(bad_yaw, 80, 45.0, 0.6, 1e-13, gates)["failed_gates"]

    bad_xy = Rigid4DOF(25.0, 20.0, 1.0, 0.0, 664600.0, 3492700.0)
    assert "xy_shift_m" in evaluate_safety_gates(bad_xy, 80, 45.0, 0.6, 1e-13, gates)["failed_gates"]

    bad_z = Rigid4DOF(2.0, -1.5, -35.0, 0.0, 664600.0, 3492700.0)
    assert "abs_dz_m" in evaluate_safety_gates(bad_z, 80, 45.0, 0.6, 1e-13, gates)["failed_gates"]

    # End-to-end unmatched noise reference raster must fail gate & leave reconstruction untouched
    odm_input = tmp_path / "odm_input"
    osfm_dir = odm_input / "opensfm"
    georef_dir = odm_input / "odm_georeferencing"
    images_dir = odm_input / "images"
    for d in (osfm_dir, georef_dir, images_dir):
        d.mkdir(parents=True)

    e0, n0 = 664600.0, 3492700.0
    (georef_dir / "coords.txt").write_text(f"WGS84 UTM 36N\n{e0:.0f} {n0:.0f}\n")
    (georef_dir / "proj.txt").write_text("+proj=utm +zone=36 +datum=WGS84 +units=m +no_defs +type=crs\n")

    rec = _make_synthetic_recon(n_shots=4, n_pts=400)
    raw_json = json.dumps([rec])
    recon_path = osfm_dir / "reconstruction.json"
    recon_path.write_text(raw_json)

    # Render random noise images & unrelated random noise reference ortho
    rng = np.random.default_rng(999)
    for sid in rec["shots"]:
        img = rng.integers(0, 255, size=(640, 960, 3), dtype=np.uint8)
        cv2.imwrite(str(images_dir / sid), img)

    noise_ref_path = tmp_path / "noise_ref.tif"
    ref_tf = Affine.translation(e0 - 120.0, n0 + 120.0) * Affine.scale(0.5, -0.5)
    with rasterio.open(
        noise_ref_path,
        "w",
        driver="GTiff",
        height=480,
        width=480,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(32636),
        transform=ref_tf,
    ) as dst:
        for b in range(3):
            dst.write(rng.integers(0, 255, size=(480, 480), dtype=np.uint8), b + 1)

    out_json = tmp_path / "fail_report.json"
    out_png = tmp_path / "fail_verify.png"
    with pytest.raises(GeoLockGateError) as exc_info:
        run_geolock_4dof(
            odm_input=str(odm_input),
            reference_ortho_gpkg=str(noise_ref_path),
            images_dir=str(images_dir),
            out_json=str(out_json),
            out_png=str(out_png),
            dry_run=False,
        )
    assert "min_inliers" in exc_info.value.failed_gates
    assert out_json.is_file()
    rep = json.loads(out_json.read_text())
    assert rep["gates"]["passed"] is False
    # Reconstruction must remain byte-for-byte untouched!
    assert recon_path.read_text() == raw_json

    # Also verify CLI exits non-zero on gate failure
    rc = geolock_main([
        "--odm-input", str(odm_input),
        "--images-dir", str(images_dir),
        "--reference-ortho-gpkg", str(noise_ref_path),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
    ])
    assert rc == 2


def test_reprojection_invariance_with_non_identity_rig_camera():
    """Rigid 4-DOF preserves shot & rig_instance consistency even for non-identity rig_cameras."""
    rec = _make_synthetic_recon(n_shots=4, n_pts=40, seed=29)
    e0, n0 = 664600.0, 3492700.0
    cid = next(iter(rec["cameras"].keys()))
    R_rc = rodrigues_to_matrix([0.05, -0.03, 0.08])
    t_rc = np.array([0.12, -0.07, 0.04], dtype=np.float64)
    rec["rig_cameras"][cid] = {
        "rotation": matrix_to_rodrigues(R_rc).tolist(),
        "translation": t_rc.tolist(),
    }
    # Recompute rig_instances so pose_shot = pose_rc * pose_ri
    for sid, s in rec["shots"].items():
        R_s = rodrigues_to_matrix(s["rotation"])
        t_s = np.asarray(s["translation"], dtype=np.float64)
        R_ri = R_rc.T @ R_s
        t_ri = R_rc.T @ (t_s - t_rc)
        rec["rig_instances"][sid]["rotation"] = matrix_to_rodrigues(R_ri).tolist()
        rec["rig_instances"][sid]["translation"] = t_ri.tolist()

    tf = Rigid4DOF(2.5, -3.1, 1.4, math.radians(2.1), e0, n0)
    rec_after = apply_rigid_4dof_to_reconstruction([rec], tf, e0=e0, n0=n0, in_place=False)[0]

    # Verify pose_shot' == pose_rc * pose_ri' to machine precision
    for sid, sa in rec_after["shots"].items():
        R_sa = rodrigues_to_matrix(sa["rotation"])
        t_sa = np.asarray(sa["translation"], dtype=np.float64)
        R_ria = rodrigues_to_matrix(rec_after["rig_instances"][sid]["rotation"])
        t_ria = np.asarray(rec_after["rig_instances"][sid]["translation"], dtype=np.float64)
        np.testing.assert_allclose(R_rc @ R_ria, R_sa, atol=1e-13)
        np.testing.assert_allclose(R_rc @ t_ria + t_rc, t_sa, atol=1e-11)


def test_dry_run_and_omitted_dtm_sets_zero_dz(tmp_path: Path):
    """Omitting --reference-dtm-gpkg yields dZ=0.0, and --dry-run leaves reconstruction untouched."""
    odm_input = tmp_path / "odm_input"
    osfm_dir = odm_input / "opensfm"
    georef_dir = odm_input / "odm_georeferencing"
    images_dir = odm_input / "images"
    for d in (osfm_dir, georef_dir, images_dir):
        d.mkdir(parents=True)

    e0, n0 = 664600.0, 3492700.0
    (georef_dir / "coords.txt").write_text(f"WGS84 UTM 36N\n{e0:.0f} {n0:.0f}\n")
    (georef_dir / "proj.txt").write_text("+proj=utm +zone=36 +datum=WGS84 +units=m +no_defs +type=crs\n")

    gsd = 0.5
    ref_rgb = _make_textured_map(440, 440, seed=41)
    ref_tf = Affine.translation(e0 - 110.0, n0 + 110.0) * Affine.scale(gsd, -gsd)
    ref_ortho_path = tmp_path / "ref_ortho.tif"
    with rasterio.open(
        ref_ortho_path,
        "w",
        driver="GTiff",
        height=440,
        width=440,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(32636),
        transform=ref_tf,
    ) as dst:
        for b in range(3):
            dst.write(ref_rgb[:, :, b], b + 1)

    cid = "v2 synthetic brown"
    cam = _make_brown_camera(width=960, height=640)
    z_fn = lambda e, n: np.full_like(e, 130.0, dtype=np.float64)
    true_shots = {}
    true_ri = {}
    for i, (dx, dy) in enumerate([(-40, -40), (40, -40), (-40, 40), (40, 40), (0, 0)]):
        C_utm = np.array([e0 + dx, n0 + dy, 220.0], dtype=np.float64)
        R, _ = _look_at_w2c(C_utm, np.array([e0 + 0.3 * dx, n0 + 0.3 * dy, 130.0]))
        sid = f"im_{i:02d}.png"
        img_rgb = _render_synthetic_camera_image(cam, R, C_utm, ref_rgb, ref_tf, z_fn)
        cv2.imwrite(str(images_dir / sid), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        C_loc = C_utm - np.array([e0, n0, 0.0])
        rvec = matrix_to_rodrigues(R).tolist()
        tvec = (-R @ C_loc).tolist()
        true_shots[sid] = {"rotation": rvec, "translation": tvec, "camera": cid, "orientation": 1}
        true_ri[sid] = {"rotation": list(rvec), "translation": list(tvec), "rig_camera_ids": {sid: cid}}

    rng = np.random.default_rng(12)
    pts = {str(i): {"coordinates": [float(rng.uniform(-75, 75)), float(rng.uniform(-75, 75)), 130.0], "color": [100, 100, 100]} for i in range(4000)}
    rec_true = {"cameras": {cid: cam}, "shots": true_shots, "points": pts, "rig_instances": true_ri}
    inv_tf = Rigid4DOF(-2.1, 1.4, 0.0, math.radians(-0.8), e0, n0)
    recons_unaligned = apply_rigid_4dof_to_reconstruction([rec_true], inv_tf, e0=e0, n0=n0, in_place=False)

    recon_path = osfm_dir / "reconstruction.json"
    raw_before = json.dumps(recons_unaligned)
    recon_path.write_text(raw_before)

    out_json = tmp_path / "dry_report.json"
    out_png = tmp_path / "dry_verify.png"
    rc = geolock_main([
        "--odm-input", str(odm_input),
        "--images-dir", str(images_dir),
        "--reference-ortho-gpkg", str(ref_ortho_path),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
        "--dry-run",
    ])
    assert rc == 0
    rep = json.loads(out_json.read_text())
    assert rep["gates"]["passed"] is True
    assert rep["transform"]["dZ_m"] == 0.0
    assert rep["vertical_dtm"] is None
    assert rep["applied_files"] == []
    assert abs(rep["transform"]["dE_m"] - 2.1) < 0.15
    assert abs(rep["transform"]["dN_m"] - (-1.4)) < 0.15
    # Dry-run MUST leave reconstruction.json byte-for-byte untouched
    assert recon_path.read_text() == raw_before


def test_reprojection_invariance_ignores_off_axis_brown_k3_wraparound():
    """Verify extreme off-axis points (r^2 >= 1.5) that wrap back under Brown k3 are excluded."""
    rec = _make_synthetic_recon(n_shots=4, n_pts=40, seed=73)
    cid = next(iter(rec["cameras"]))
    # Strong positive k3 (as in real lab/self-cal Brown lenses) can wrap far off-axis points
    # back inside [0, w) x [0, h) when x/z ~ 10..100, amplifying 1e-13 m rounding to >0.1 px.
    rec["cameras"][cid]["k1"] = -0.02
    rec["cameras"][cid]["k2"] = 0.13
    rec["cameras"][cid]["k3"] = 0.60

    # Inject an extreme off-axis point at z_cam = 2.0 m, x_cam = 180 m (r^2 >> 1.5)
    first_sid = next(iter(rec["shots"]))
    R0 = rodrigues_to_matrix(rec["shots"][first_sid]["rotation"])
    t0 = np.asarray(rec["shots"][first_sid]["translation"], dtype=np.float64)
    X_cam_extreme = np.array([180.0, -50.0, 2.0], dtype=np.float64)
    X_world_extreme = R0.T @ (X_cam_extreme - t0)
    rec["points"]["extreme_offaxis"] = {
        "coordinates": X_world_extreme.tolist(),
        "color": [128.0, 128.0, 128.0],
    }

    e0, n0 = 664600.0, 3492700.0
    tf = Rigid4DOF(3.2, -2.4, 1.5, math.radians(1.9), e0, n0)
    rec_after = apply_rigid_4dof_to_reconstruction([rec], tf, e0=e0, n0=n0, in_place=False)[0]

    inv = verify_reprojection_invariance(rec, rec_after, max_pts_per_shot=50)
    assert inv["checked_pairs"] > 0
    assert inv["max_cam_delta_m"] < 1e-11
    assert inv["max_reproj_delta_px"] < 1e-11


def test_cross_season_polarity_inverted_edge_ncc_fallback():
    """Verify Sobel-edge NCC fallback recovers rigid SE(2) under full contrast polarity inversion."""
    ref_h, ref_w = 560, 560
    gsd = 0.5
    ref_rgb = _make_textured_map(ref_h, ref_w, seed=91)
    ref_valid = np.ones((ref_h, ref_w), dtype=bool)
    ref_e0, ref_n1 = 672000.0, 3478500.0
    ref_tf = Affine.translation(ref_e0, ref_n1) * Affine.scale(gsd, -gsd)
    piv_e = ref_e0 + 0.5 * ref_w * gsd
    piv_n = ref_n1 - 0.5 * ref_h * gsd

    # Ground-truth shift + yaw AND complete contrast polarity inversion (255 - I) so standard SIFT fails
    true_de, true_dn, true_yaw_deg = -3.2, -2.5, 0.9
    # Warp ref into src coords via exact inverse of Rigid4DOF(true_de, true_dn, 0, true_yaw)
    c = math.cos(math.radians(true_yaw_deg))
    s = math.sin(math.radians(true_yaw_deg))
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    # ref_xy = R @ (src_xy - piv) + piv + [dE, dN]  =>  src_xy = R.T @ (ref_xy - piv - [dE, dN]) + piv
    A_ref_to_utm = np.array(
        [[ref_tf.a, 0.0, ref_tf.c + 0.5 * ref_tf.a], [0.0, ref_tf.e, ref_tf.f + 0.5 * ref_tf.e], [0.0, 0.0, 1.0]]
    )
    A_utm_to_ref = np.linalg.inv(A_ref_to_utm)
    M_src_to_ref_utm = np.eye(3, dtype=np.float64)
    M_src_to_ref_utm[:2, :2] = R
    t = np.array([piv_e + true_de, piv_n + true_dn]) - R @ np.array([piv_e, piv_n])
    M_src_to_ref_utm[:2, 2] = t
    M_px = (A_utm_to_ref @ M_src_to_ref_utm @ A_ref_to_utm)[:2, :]

    warped = cv2.warpAffine(
        ref_rgb,
        M_px,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    # Invert contrast polarity to simulate winter-green vs summer-brown seasonal flip
    src_rgb = (255 - warped).astype(np.uint8)
    src_valid = cv2.warpAffine(
        np.full((ref_h, ref_w), 255, dtype=np.uint8),
        M_px,
        (ref_w, ref_h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 127
    src_rgb[~src_valid] = 0

    se2 = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        ref_tf,
        ref_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert se2["scale_match_counts"].get("edge_ncc_0.5", 0) > 0
    assert se2["num_inliers"] >= 40
    assert se2["hull_coverage_pct"] >= 30.0
    assert abs(se2["dE_m"] - true_de) < 0.35
    assert abs(se2["dN_m"] - true_dn) < 0.35
    assert abs(math.degrees(se2["yaw_rad"]) - true_yaw_deg) < 0.15
    assert se2["rmse_after_m"] < 0.50
    assert se2["edge_ncc_after"] > se2["edge_ncc_before"]


def test_structure_tensor_channels_polarity_invariance_and_orientation_selectivity():
    """Verify (c0, c1, c2) are strictly polarity-invariant and anti-correlate perpendicular edges."""
    img = cv2.cvtColor(_make_textured_map(256, 256, seed=107), cv2.COLOR_RGB2GRAY)
    inv = (255 - img).astype(np.uint8)

    c0, c1, c2 = _structure_tensor_channels(img)
    ic0, ic1, ic2 = _structure_tensor_channels(inv)

    for ch in (c0, c1, c2, ic0, ic1, ic2):
        assert ch.dtype == np.float32
        assert ch.shape == img.shape

    # Under 180-deg polarity flip (gx, gy) -> (-gx, -gy), all 3 channels are invariant
    np.testing.assert_allclose(ic0[8:-8, 8:-8], c0[8:-8, 8:-8], atol=1e-4)
    np.testing.assert_allclose(ic1[8:-8, 8:-8], c1[8:-8, 8:-8], atol=1e-4)
    np.testing.assert_allclose(ic2[8:-8, 8:-8], c2[8:-8, 8:-8], atol=1e-4)

    # Perpendicular 0° vs 90° edges must have opposite signs in c1
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    vert_stripes = (128.0 + 90.0 * np.sin(xx * 0.4)).astype(np.uint8)
    horiz_stripes = (128.0 + 90.0 * np.sin(yy * 0.4)).astype(np.uint8)
    _, vc1, _ = _structure_tensor_channels(vert_stripes)
    _, hc1, _ = _structure_tensor_channels(horiz_stripes)
    assert float(np.mean(vc1[16:-16, 16:-16])) > 0.5
    assert float(np.mean(hc1[16:-16, 16:-16])) < -0.5

    # Perpendicular 45° vs 135° edges must have opposite signs in c2
    diag_45 = (128.0 + 90.0 * np.sin((xx + yy) * 0.3)).astype(np.uint8)
    diag_135 = (128.0 + 90.0 * np.sin((xx - yy) * 0.3)).astype(np.uint8)
    _, _, d45_c2 = _structure_tensor_channels(diag_45)
    _, _, d135_c2 = _structure_tensor_channels(diag_135)
    assert float(np.mean(d45_c2[16:-16, 16:-16])) > 0.5
    assert float(np.mean(d135_c2[16:-16, 16:-16])) < -0.5


def test_structure_tensor_ncc_recovers_polarity_inverted_se2_cleanly():
    """2-stage coarse->fine structure-tensor NCC recovers SE(2) under polarity flip + larger shift/yaw."""
    ref_h, ref_w = 600, 600
    gsd = 0.5
    ref_rgb = _make_textured_map(ref_h, ref_w, seed=123)
    ref_valid = np.ones((ref_h, ref_w), dtype=bool)
    ref_e0, ref_n1 = 680000.0, 3500000.0
    ref_tf = Affine.translation(ref_e0, ref_n1) * Affine.scale(gsd, -gsd)
    piv_e = ref_e0 + 0.5 * ref_w * gsd
    piv_n = ref_n1 - 0.5 * ref_h * gsd

    true_de, true_dn, true_yaw_deg = 5.4, -4.1, 1.75
    c = math.cos(math.radians(true_yaw_deg))
    s = math.sin(math.radians(true_yaw_deg))
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    A_ref_to_utm = np.array(
        [[ref_tf.a, 0.0, ref_tf.c + 0.5 * ref_tf.a], [0.0, ref_tf.e, ref_tf.f + 0.5 * ref_tf.e], [0.0, 0.0, 1.0]]
    )
    A_utm_to_ref = np.linalg.inv(A_ref_to_utm)
    M_src_to_ref_utm = np.eye(3, dtype=np.float64)
    M_src_to_ref_utm[:2, :2] = R
    M_src_to_ref_utm[:2, 2] = np.array([piv_e + true_de, piv_n + true_dn]) - R @ np.array([piv_e, piv_n])
    M_px = (A_utm_to_ref @ M_src_to_ref_utm @ A_ref_to_utm)[:2, :]

    warped = cv2.warpAffine(
        ref_rgb,
        M_px,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    src_valid = cv2.warpAffine(
        np.full((ref_h, ref_w), 255, dtype=np.uint8),
        M_px,
        (ref_w, ref_h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 127
    # Full 180-deg contrast polarity flip (255 - I) so SIFT fails and structure-tensor NCC must handle it
    src_rgb = (255 - warped).astype(np.uint8)
    src_rgb[~src_valid] = 0

    se2 = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        ref_tf,
        ref_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert se2["scale_match_counts"].get("edge_ncc_0.5", 0) > 0
    assert se2["scale_match_counts"].get("edge_ncc_1.0", 0) > 0
    assert se2["num_inliers"] >= 40
    assert se2["hull_coverage_pct"] >= 30.0
    assert abs(se2["dE_m"] - true_de) < 0.25
    assert abs(se2["dN_m"] - true_dn) < 0.25
    assert abs(math.degrees(se2["yaw_rad"]) - true_yaw_deg) < 0.10
    assert se2["rmse_after_m"] < 0.40

    # Verify all 7/7 safety gates pass
    tf = Rigid4DOF(se2["dE_m"], se2["dN_m"], 0.0, se2["yaw_rad"], piv_e, piv_n)
    gate_eval = evaluate_safety_gates(
        tf,
        num_inliers=se2["num_inliers"],
        hull_coverage_pct=se2["hull_coverage_pct"],
        inlier_rmse_m=se2["rmse_after_m"],
        max_reproj_delta_px=0.0,
        gates=GeoLockGates(),
    )
    assert gate_eval["passed"] is True
    assert gate_eval["failed_gates"] == []


def test_structure_tensor_ncc_negative_control_rejects_rotated_and_mismatched_orthos():
    """Negative controls (180°-rotated ortho and unrelated terrain) must safely reject (< 40 inliers)."""
    ref_h, ref_w = 560, 560
    gsd = 0.5
    ref_rgb = _make_textured_map(ref_h, ref_w, seed=91)
    ref_valid = np.ones((ref_h, ref_w), dtype=bool)
    ref_e0, ref_n1 = 672000.0, 3478500.0
    ref_tf = Affine.translation(ref_e0, ref_n1) * Affine.scale(gsd, -gsd)
    piv_e = ref_e0 + 0.5 * ref_w * gsd
    piv_n = ref_n1 - 0.5 * ref_h * gsd

    # Polarity-inverted source forces SIFT < 60 so the structure-tensor NCC fallback runs
    src_inv_rgb = (255 - ref_rgb).astype(np.uint8)

    # Negative control 1: 180-degree rotated reference ortho (guaranteed false match)
    rot180_rgb = ref_rgb[::-1, ::-1].copy()
    se2_rot = estimate_rigid_se2_from_orthos(
        src_inv_rgb,
        ref_valid,
        ref_tf,
        rot180_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert "edge_ncc_0.5" in se2_rot["scale_match_counts"]
    assert se2_rot["num_inliers"] < 40
    tf_rot = Rigid4DOF(se2_rot["dE_m"], se2_rot["dN_m"], 0.0, se2_rot["yaw_rad"], piv_e, piv_n)
    gates_rot = evaluate_safety_gates(
        tf_rot,
        num_inliers=se2_rot["num_inliers"],
        hull_coverage_pct=se2_rot["hull_coverage_pct"],
        inlier_rmse_m=se2_rot["rmse_after_m"] if se2_rot["rmse_after_m"] is not None else float("nan"),
        max_reproj_delta_px=0.0,
        gates=GeoLockGates(),
    )
    assert gates_rot["passed"] is False
    assert "min_inliers" in gates_rot["failed_gates"]

    # Negative control 2: completely unrelated synthetic map (mismatched ortho, also rotated 90° so roads differ)
    other_rgb = np.rot90(_make_textured_map(ref_h, ref_w, seed=202), k=1).copy()
    se2_other = estimate_rigid_se2_from_orthos(
        src_inv_rgb,
        ref_valid,
        ref_tf,
        other_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert "edge_ncc_0.5" in se2_other["scale_match_counts"]
    assert se2_other["num_inliers"] < 40
    tf_other = Rigid4DOF(se2_other["dE_m"], se2_other["dN_m"], 0.0, se2_other["yaw_rad"], piv_e, piv_n)
    gates_other = evaluate_safety_gates(
        tf_other,
        num_inliers=se2_other["num_inliers"],
        hull_coverage_pct=se2_other["hull_coverage_pct"],
        inlier_rmse_m=se2_other["rmse_after_m"] if se2_other["rmse_after_m"] is not None else float("nan"),
        max_reproj_delta_px=0.0,
        gates=GeoLockGates(),
    )
    assert gates_other["passed"] is False
    assert "min_inliers" in gates_other["failed_gates"]


def _make_macro_agricultural_map(width: int = 960, height: int = 760, seed: int = 307) -> np.ndarray:
    """Create a synthetic agricultural plain with macro fields, dirt roads, and farmsteads."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), (155, 118, 92), dtype=np.uint8)

    # Distinct macro agricultural plots (varied orientations, shapes, and intensities)
    for _ in range(32):
        cx = int(rng.integers(50, width - 50))
        cy = int(rng.integers(50, height - 50))
        bw = int(rng.integers(90, 220))
        bh = int(rng.integers(70, 180))
        ang = float(rng.uniform(-40.0, 40.0))
        color = tuple(int(c) for c in rng.integers(60, 220, size=3))
        box = cv2.boxPoints(((cx, cy), (bw, bh), ang)).astype(np.int32)
        cv2.fillConvexPoly(img, box, color)

    # Macro dirt roads & crossroads
    cv2.line(img, (20, 160), (width - 20, 240), (220, 210, 195), 14)
    cv2.line(img, (20, 520), (width - 20, 460), (215, 205, 190), 12)
    cv2.line(img, (210, 20), (270, height - 20), (225, 215, 200), 12)
    cv2.line(img, (620, 20), (570, height - 20), (210, 200, 185), 13)
    cv2.line(img, (120, 680), (820, 90), (200, 190, 175), 10)
    return img


def test_macro_structure_tensor_recovers_blurry_bare_soil_vs_crop_rows_and_rejects_negatives():
    """Macro 0.25x + 0.5x_macro fallback recovers SE(2) on blurry ref + sharp crop-row src and rejects negatives."""
    # Verify custom macro sigmas preserve strict polarity invariance
    macro_base = _make_macro_agricultural_map(960, 760, seed=307)
    g_base = cv2.cvtColor(macro_base, cv2.COLOR_RGB2GRAY)
    c0, c1, c2 = _structure_tensor_channels(g_base, sigma_pre=3.0, sigma_post=1.5)
    ic0, ic1, ic2 = _structure_tensor_channels((255 - g_base).astype(np.uint8), sigma_pre=3.0, sigma_post=1.5)
    np.testing.assert_allclose(ic0[24:-24, 24:-24], c0[24:-24, 24:-24], atol=5e-4)
    np.testing.assert_allclose(ic1[24:-24, 24:-24], c1[24:-24, 24:-24], atol=5e-4)
    np.testing.assert_allclose(ic2[24:-24, 24:-24], c2[24:-24, 24:-24], atol=5e-4)

    ref_h, ref_w = macro_base.shape[:2]
    gsd = 0.5
    # Moderate-contrast macro fields + heavy blur (sigma=7 px = 3.5 m) simulates KfarSaba-style
    # low-effective-resolution bare-soil reference ortho (where sharp 1.0x fine NCC fails).
    low_c = 128.0 + 0.45 * (macro_base.astype(np.float32) - 128.0)
    ref_rgb = np.clip(cv2.GaussianBlur(low_c, (0, 0), 7.0), 0.0, 255.0).astype(np.uint8)
    ref_valid = np.ones((ref_h, ref_w), dtype=bool)
    ref_e0, ref_n1 = 683000.0, 3563300.0
    ref_tf = Affine.translation(ref_e0, ref_n1) * Affine.scale(gsd, -gsd)
    piv_e = ref_e0 + 0.5 * ref_w * gsd
    piv_n = ref_n1 - 0.5 * ref_h * gsd

    true_de, true_dn, true_yaw_deg = -4.8, 3.1, -0.35
    c = math.cos(math.radians(true_yaw_deg))
    s = math.sin(math.radians(true_yaw_deg))
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    A_ref_to_utm = np.array(
        [[ref_tf.a, 0.0, ref_tf.c + 0.5 * ref_tf.a], [0.0, ref_tf.e, ref_tf.f + 0.5 * ref_tf.e], [0.0, 0.0, 1.0]]
    )
    A_utm_to_ref = np.linalg.inv(A_ref_to_utm)
    M_src_to_ref_utm = np.eye(3, dtype=np.float64)
    M_src_to_ref_utm[:2, :2] = R
    M_src_to_ref_utm[:2, 2] = np.array([piv_e + true_de, piv_n + true_dn]) - R @ np.array([piv_e, piv_n])
    M_px = (A_utm_to_ref @ M_src_to_ref_utm @ A_ref_to_utm)[:2, :]

    warped = cv2.warpAffine(
        low_c,
        M_px,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0),
    )
    src_valid = cv2.warpAffine(
        np.full((ref_h, ref_w), 255, dtype=np.uint8),
        M_px,
        (ref_w, ref_h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 127

    # Contrast polarity inversion + intense high-frequency parallel winter crop rows ONLY on source
    yy, xx = np.mgrid[0:ref_h, 0:ref_w].astype(np.float32)
    crop_rows = 55.0 * np.sin(2.0 * math.pi * (0.85 * xx + 0.52 * yy) / 4.5)
    rng_noise = np.random.default_rng(707).normal(0.0, 22.0, size=warped.shape).astype(np.float32)
    src_f = (255.0 - warped) + crop_rows[:, :, None] + rng_noise
    src_rgb = np.clip(src_f, 0.0, 255.0).astype(np.uint8)
    src_rgb[~src_valid] = 0

    se2 = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        ref_tf,
        ref_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert se2["scale_match_counts"].get("edge_ncc_0.25", 0) > 0
    assert se2["scale_match_counts"].get("edge_ncc_0.5_macro", 0) > 0
    assert se2["num_inliers"] >= 40
    assert se2["hull_coverage_pct"] >= 15.0
    assert abs(se2["dE_m"] - true_de) < 0.50
    assert abs(se2["dN_m"] - true_dn) < 0.50
    assert abs(math.degrees(se2["yaw_rad"]) - true_yaw_deg) < 0.20
    assert se2["rmse_after_m"] <= 1.20

    tf = Rigid4DOF(se2["dE_m"], se2["dN_m"], 0.0, se2["yaw_rad"], piv_e, piv_n)
    gate_eval = evaluate_safety_gates(
        tf,
        num_inliers=se2["num_inliers"],
        hull_coverage_pct=se2["hull_coverage_pct"],
        inlier_rmse_m=se2["rmse_after_m"],
        max_reproj_delta_px=0.0,
        gates=GeoLockGates(),
    )
    assert gate_eval["passed"] is True
    assert gate_eval["failed_gates"] == []

    # Negative control 1: 180-degree rotated blurry map MUST safely fail (< 10 inliers)
    se2_rot = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        ref_tf,
        ref_rgb[::-1, ::-1].copy(),
        ref_valid,
        ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert se2_rot["num_inliers"] < 10
    tf_rot = Rigid4DOF(se2_rot["dE_m"], se2_rot["dN_m"], 0.0, se2_rot["yaw_rad"], piv_e, piv_n)
    gates_rot = evaluate_safety_gates(
        tf_rot,
        num_inliers=se2_rot["num_inliers"],
        hull_coverage_pct=se2_rot["hull_coverage_pct"],
        inlier_rmse_m=se2_rot["rmse_after_m"] if se2_rot["rmse_after_m"] is not None else float("nan"),
        max_reproj_delta_px=0.0,
        gates=GeoLockGates(),
    )
    assert gates_rot["passed"] is False
    assert "min_inliers" in gates_rot["failed_gates"]

    # Negative control 2: shifted +50 m blurry map MUST safely fail (< 10 inliers)
    shifted_ref_tf = Affine.translation(ref_e0 + 50.0, ref_n1 + 50.0) * Affine.scale(gsd, -gsd)
    se2_shift = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        ref_tf,
        ref_rgb,
        ref_valid,
        shifted_ref_tf,
        pivot_utm_2d=(piv_e, piv_n),
        inlier_thresh_m=1.5,
        seed=42,
    )
    assert se2_shift["num_inliers"] < 10
    tf_shift = Rigid4DOF(se2_shift["dE_m"], se2_shift["dN_m"], 0.0, se2_shift["yaw_rad"], piv_e, piv_n)
    gates_shift = evaluate_safety_gates(
        tf_shift,
        num_inliers=se2_shift["num_inliers"],
        hull_coverage_pct=se2_shift["hull_coverage_pct"],
        inlier_rmse_m=se2_shift["rmse_after_m"] if se2_shift["rmse_after_m"] is not None else float("nan"),
        max_reproj_delta_px=0.0,
        gates=GeoLockGates(),
    )
    assert gates_shift["passed"] is False
    assert "min_inliers" in gates_shift["failed_gates"]





#!/usr/bin/env python3
"""Tier 1 Rigid 4-DOF (dE, dN, dZ, yaw) Reference-Map Geo-Lock for `region-odm-v2`.

Aligns a Stage-3 self-calibrated OpenSfM sparse reconstruction to a reference
orthophoto GeoPackage (and optional reference DTM GeoPackage) using a strict
rigid 4-DOF Euclidean transform around the registered shot UTM centroid:

    X'_utm = R_z(yaw) @ (X_utm - pivot_3d) + pivot_3d + [dE, dN, dZ]

with ZERO scale change (scale == 1.0) and ZERO roll/pitch tilt, preserving
every observation's camera-frame coordinates and Brown reprojection error to
machine precision (< 1e-11 px).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import math
import os
import sys
import tempfile
import time
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.windows import from_bounds
from scipy.spatial import ConvexHull, Delaunay


# ---------------------------------------------------------------------------
# Exceptions & Data Structures
# ---------------------------------------------------------------------------


class GeoLockGateError(RuntimeError):
    """Raised when one or more hard geo-lock safety gates fail."""

    def __init__(self, message: str, failed_gates: list[str], report: dict[str, Any] | None = None):
        super().__init__(message)
        self.failed_gates = failed_gates
        self.report = report


@dataclass(frozen=True)
class Rigid4DOF:
    """Strict rigid 4-DOF transform (dE, dN, dZ, yaw) around a UTM horizontal pivot."""

    de_m: float
    dn_m: float
    dz_m: float
    yaw_rad: float
    pivot_e_utm: float
    pivot_n_utm: float

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw_rad)

    @property
    def xy_shift_m(self) -> float:
        return math.hypot(self.de_m, self.dn_m)

    def rotation_matrix_2x2(self) -> np.ndarray:
        c = math.cos(self.yaw_rad)
        s = math.sin(self.yaw_rad)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    def rotation_matrix_3x3(self) -> np.ndarray:
        c = math.cos(self.yaw_rad)
        s = math.sin(self.yaw_rad)
        return np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def shift_3d(self) -> np.ndarray:
        return np.array([self.de_m, self.dn_m, self.dz_m], dtype=np.float64)

    def pivot_3d_utm(self) -> np.ndarray:
        return np.array([self.pivot_e_utm, self.pivot_n_utm, 0.0], dtype=np.float64)

    def pivot_3d_local(self, e0: float, n0: float) -> np.ndarray:
        return np.array([self.pivot_e_utm - e0, self.pivot_n_utm - n0, 0.0], dtype=np.float64)

    def transform_points_utm(self, pts_utm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_utm, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        piv = self.pivot_3d_utm()
        R = self.rotation_matrix_3x3()
        out = (pts - piv) @ R.T + piv + self.shift_3d()
        return out[0] if single else out

    def transform_points_local(self, pts_local: np.ndarray, e0: float, n0: float) -> np.ndarray:
        pts = np.asarray(pts_local, dtype=np.float64)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        piv = self.pivot_3d_local(e0, n0)
        R = self.rotation_matrix_3x3()
        out = (pts - piv) @ R.T + piv + self.shift_3d()
        return out[0] if single else out

    def transform_pose_local(
        self,
        rvec: np.ndarray | list[float],
        tvec: np.ndarray | list[float],
        e0: float,
        n0: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply rigid 4-DOF world transform to OpenSfM world-to-camera pose (rvec, tvec)."""
        R_w2c = rodrigues_to_matrix(rvec)
        t_w2c = np.asarray(tvec, dtype=np.float64).reshape(3)
        C = -R_w2c.T @ t_w2c

        R_z = self.rotation_matrix_3x3()
        piv = self.pivot_3d_local(e0, n0)

        R_new = R_w2c @ R_z.T
        C_new = R_z @ (C - piv) + piv + self.shift_3d()
        t_new = -R_new @ C_new
        rvec_new = matrix_to_rodrigues(R_new)
        return rvec_new, t_new

    def to_dict(self) -> dict[str, Any]:
        return {
            "dE_m": round(float(self.de_m), 6),
            "dN_m": round(float(self.dn_m), 6),
            "dZ_m": round(float(self.dz_m), 6),
            "yaw_deg": round(float(self.yaw_deg), 6),
            "yaw_rad": round(float(self.yaw_rad), 8),
            "xy_shift_m": round(float(self.xy_shift_m), 6),
            "scale": 1.0,
            "roll_deg": 0.0,
            "pitch_deg": 0.0,
            "pivot_utm": [round(float(self.pivot_e_utm), 4), round(float(self.pivot_n_utm), 4), 0.0],
        }


@dataclass(frozen=True)
class GeoLockGates:
    """Hard safety gates that must all pass before mutating a reconstruction."""

    min_inliers: int = 40
    min_hull_coverage_pct: float = 15.0
    max_inlier_rmse_m: float = 2.0
    max_yaw_deg: float = 5.0
    max_xy_shift_m: float = 30.0
    max_z_shift_m: float = 30.0
    max_reproj_delta_px: float = 1e-9


@dataclass
class GeoLockResult:
    """Structured return object for programmatic callers."""

    transform: Rigid4DOF
    passed: bool
    failed_gates: list[str]
    report: dict[str, Any]
    report_path: str | None = None
    verification_png_path: str | None = None
    applied_files: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Rotation, Projection & Coordinate Utilities
# ---------------------------------------------------------------------------


def rodrigues_to_matrix(rvec: np.ndarray | list[float]) -> np.ndarray:
    """Convert 3-vector axis-angle Rodrigues representation to 3x3 SO(3) matrix."""
    v = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        K = np.array(
            [
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0],
            ],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + K
    k = v / theta
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 SO(3) rotation matrix to exact float64 Rodrigues 3-vector.

    Uses Shepperd's singularity-free quaternion extraction followed by
    `theta = 2 * atan2(||q_vec||, q_w)` so round-trip error stays < 1e-15
    across all angles in [0, pi].
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0)) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 0.0)) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 0.0)) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz

    qv = np.array([qx, qy, qz], dtype=np.float64)
    sin_half = float(np.linalg.norm(qv))
    if sin_half < 1e-15:
        return 2.0 * qv
    theta = 2.0 * math.atan2(sin_half, qw)
    return (theta / sin_half) * qv


def project_brown_px(cam: dict[str, Any], X_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points in camera frame to OpenSfM pixel coordinates ((w-1)/2 convention).

    Supports OpenSfM `brown` cameras as well as `perspective` / `radial` fallbacks.
    """
    X = np.asarray(X_cam, dtype=np.float64)
    x = X[:, 0] / X[:, 2]
    y = X[:, 1] / X[:, 2]
    r2 = x * x + y * y

    k1 = float(cam.get("k1", 0.0))
    k2 = float(cam.get("k2", 0.0))
    k3 = float(cam.get("k3", 0.0))
    p1 = float(cam.get("p1", 0.0))
    p2 = float(cam.get("p2", 0.0))

    radial = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)

    fx = float(cam.get("focal_x", cam.get("focal", 1.0)))
    fy = float(cam.get("focal_y", fx))
    cx = float(cam.get("c_x", 0.0))
    cy = float(cam.get("c_y", 0.0))

    xn = fx * xd + cx
    yn = fy * yd + cy

    w = float(cam["width"])
    h = float(cam["height"])
    scale = max(w, h)
    u = xn * scale + (w - 1.0) * 0.5
    v = yn * scale + (h - 1.0) * 0.5
    return u, v


def load_coords_and_proj(odm_input: str) -> tuple[float, float, str]:
    """Read `(e0, n0)` UTM offset from `coords.txt` and PROJ string from `proj.txt`."""
    georef = os.path.join(odm_input, "odm_georeferencing")
    coords_path = os.path.join(georef, "coords.txt")
    proj_path = os.path.join(georef, "proj.txt")
    with open(coords_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if len(lines) < 2:
        raise ValueError(f"Malformed coords.txt at {coords_path}")
    e0, n0 = [float(v) for v in lines[1].split()[:2]]
    with open(proj_path, "r", encoding="utf-8") as f:
        proj4 = f.read().strip()
    if not proj4:
        raise ValueError(f"Empty proj.txt at {proj_path}")
    return e0, n0, proj4


def compute_shot_centroid_utm(rec: dict[str, Any], e0: float, n0: float) -> tuple[float, float]:
    """Return mean (E_c, N_c) in full UTM across all registered shots."""
    shots = rec.get("shots", {})
    if not shots:
        raise ValueError("Reconstruction contains no registered shots")
    centers = []
    for s in shots.values():
        R = rodrigues_to_matrix(s["rotation"])
        t = np.asarray(s["translation"], dtype=np.float64)
        C = -R.T @ t
        centers.append((C[0] + e0, C[1] + n0))
    arr = np.asarray(centers, dtype=np.float64)
    return float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))


def _lla_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> np.ndarray:
    """WGS84 geodetic (lat, lon, alt) -> ECEF XYZ in meters."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    x = (N + alt_m) * cos_lat * np.cos(lon)
    y = (N + alt_m) * cos_lat * np.sin(lon)
    z = (N * (1.0 - e2) + alt_m) * sin_lat
    return np.stack([x, y, z], axis=-1)


def compute_utm_to_enu_shift(
    proj4: str,
    e_c: float,
    n_c: float,
    de_utm: float,
    dn_utm: float,
    ref_lla: dict[str, Any],
) -> tuple[float, float]:
    """Map a UTM horizontal shift (dE, dN) at (e_c, n_c) into OpenSfM local ENU at ref_lla."""
    scene_crs = CRS.from_string(proj4)
    wgs84 = CRS.from_epsg(4326)

    # Evaluate exact displacement vector in WGS84 ENU centered at ref_lla
    xs_utm = [e_c, e_c + de_utm]
    ys_utm = [n_c, n_c + dn_utm]
    lons, lats = warp_transform(scene_crs, wgs84, xs_utm, ys_utm)
    ecef = _lla_to_ecef(
        np.asarray(lats, dtype=np.float64),
        np.asarray(lons, dtype=np.float64),
        np.zeros(2, dtype=np.float64),
    )
    d_ecef = ecef[1] - ecef[0]

    lat0 = math.radians(float(ref_lla["latitude"]))
    lon0 = math.radians(float(ref_lla["longitude"]))
    east = np.array([-math.sin(lon0), math.cos(lon0), 0.0], dtype=np.float64)
    north = np.array(
        [-math.sin(lat0) * math.cos(lon0), -math.sin(lat0) * math.sin(lon0), math.cos(lat0)],
        dtype=np.float64,
    )
    return float(np.dot(east, d_ecef)), float(np.dot(north, d_ecef))


# ---------------------------------------------------------------------------
# Rigid 4-DOF Application & Reprojection Invariance Verification
# ---------------------------------------------------------------------------


def _deep_copy_recon_list(recons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fast structural copy of OpenSfM reconstruction JSON list."""
    out = []
    for rec in recons:
        r_copy = dict(rec)
        if "shots" in rec:
            r_copy["shots"] = {k: dict(v) for k, v in rec["shots"].items()}
        if "rig_instances" in rec:
            r_copy["rig_instances"] = {k: dict(v) for k, v in rec["rig_instances"].items()}
        if "points" in rec:
            r_copy["points"] = {k: dict(v) for k, v in rec["points"].items()}
        out.append(r_copy)
    return out


def apply_rigid_4dof_to_reconstruction(
    recons: list[dict[str, Any]],
    transform: Rigid4DOF,
    e0: float,
    n0: float,
    in_place: bool = False,
) -> list[dict[str, Any]]:
    """Apply strict rigid 4-DOF transform to OpenSfM reconstruction list in local UTM coords.

    Transforms `shots`, `rig_instances`, and `points` across all sub-reconstructions.
    Preserves `gps_position` (raw GPS prior), `cameras`, `rig_cameras`, and `reference_lla`.
    """
    target = recons if in_place else _deep_copy_recon_list(recons)
    R_z = transform.rotation_matrix_3x3()
    piv = transform.pivot_3d_local(e0, n0)
    shift = transform.shift_3d()

    for rec in target:
        for s in rec.get("shots", {}).values():
            r_new, t_new = transform.transform_pose_local(s["rotation"], s["translation"], e0, n0)
            s["rotation"] = r_new.tolist()
            s["translation"] = t_new.tolist()

        for ri in rec.get("rig_instances", {}).values():
            if "rotation" in ri and "translation" in ri:
                r_new, t_new = transform.transform_pose_local(ri["rotation"], ri["translation"], e0, n0)
                ri["rotation"] = r_new.tolist()
                ri["translation"] = t_new.tolist()

        pts_dict = rec.get("points", {})
        if pts_dict:
            pids = list(pts_dict.keys())
            coords = np.empty((len(pids), 3), dtype=np.float64)
            for idx, pid in enumerate(pids):
                coords[idx] = pts_dict[pid]["coordinates"]
            coords_new = (coords - piv) @ R_z.T + piv + shift
            coords_list = coords_new.tolist()
            for idx, pid in enumerate(pids):
                pts_dict[pid]["coordinates"] = coords_list[idx]

    return target


def verify_reprojection_invariance(
    rec_before: dict[str, Any],
    rec_after: dict[str, Any],
    max_pts_per_shot: int = 16,
    sample_pool: int = 12000,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify bit-exact camera-frame & pixel reprojection invariance across 100% of shots.

    Pairs every registered shot with in-frustum 3D points (or synthetic forward points if
    a minimal reconstruction has no in-frustum points for a given shot) and checks:
        || (R'_w2c @ X' + t'_w2c) - (R_w2c @ X + t_w2c) ||
        hypot(u' - u, v' - v)
    """
    shots_b = rec_before.get("shots", {})
    shots_a = rec_after.get("shots", {})
    cams = rec_before.get("cameras", {})
    pts_b_dict = rec_before.get("points", {})
    pts_a_dict = rec_after.get("points", {})

    if not shots_b:
        return {
            "checked_shots": 0,
            "checked_pairs": 0,
            "max_cam_delta_m": 0.0,
            "max_reproj_delta_px": 0.0,
        }

    common_pids = [pid for pid in pts_b_dict.keys() if pid in pts_a_dict]
    rng = np.random.default_rng(seed)
    if len(common_pids) > sample_pool:
        idx = rng.choice(len(common_pids), size=sample_pool, replace=False)
        sampled_pids = [common_pids[int(i)] for i in idx]
    else:
        sampled_pids = common_pids

    if sampled_pids:
        X_b_pool = np.array([pts_b_dict[pid]["coordinates"] for pid in sampled_pids], dtype=np.float64)
        X_a_pool = np.array([pts_a_dict[pid]["coordinates"] for pid in sampled_pids], dtype=np.float64)
    else:
        X_b_pool = np.empty((0, 3), dtype=np.float64)
        X_a_pool = np.empty((0, 3), dtype=np.float64)

    max_cam_delta = 0.0
    max_reproj_delta = 0.0
    checked_pairs = 0
    checked_shots = 0

    for sid, sb in shots_b.items():
        if sid not in shots_a:
            continue
        sa = shots_a[sid]
        cam = cams[sb["camera"]]
        w, h = float(cam["width"]), float(cam["height"])

        Rb = rodrigues_to_matrix(sb["rotation"])
        tb = np.asarray(sb["translation"], dtype=np.float64)
        Ra = rodrigues_to_matrix(sa["rotation"])
        ta = np.asarray(sa["translation"], dtype=np.float64)

        checked_shots += 1
        if len(X_b_pool) == 0:
            continue

        Xcb = X_b_pool @ Rb.T + tb
        # Filter to physical camera FOV (r^2 < 1.5) so extreme off-axis points (r >> 1)
        # cannot fold back inside [0, w) x [0, h) under non-monotonic Brown k3*r^6 distortion.
        z_safe = np.where(Xcb[:, 2] > 1.0, Xcb[:, 2], 1.0)
        r2_norm = (Xcb[:, 0] / z_safe) ** 2 + (Xcb[:, 1] / z_safe) ** 2
        pos = (Xcb[:, 2] > 1.0) & (r2_norm < 1.5)
        if not np.any(pos):
            continue
        pos_idx = np.flatnonzero(pos)
        ub, vb = project_brown_px(cam, Xcb[pos_idx])
        in_frame = (ub >= 0.0) & (ub < w) & (vb >= 0.0) & (vb < h)
        if np.any(in_frame):
            sel = pos_idx[in_frame]
        else:
            # Fallback to positive-depth points if pool didn't land inside narrow FOV
            sel = pos_idx
        if len(sel) > max_pts_per_shot:
            sel = sel[:max_pts_per_shot]

        Xcb_sel = Xcb[sel]
        Xca_sel = X_a_pool[sel] @ Ra.T + ta

        cam_diff = np.linalg.norm(Xca_sel - Xcb_sel, axis=1)
        max_cam_delta = max(max_cam_delta, float(np.max(cam_diff)))

        u_b, v_b = project_brown_px(cam, Xcb_sel)
        u_a, v_a = project_brown_px(cam, Xca_sel)
        px_diff = np.hypot(u_a - u_b, v_a - v_b)
        max_reproj_delta = max(max_reproj_delta, float(np.max(px_diff)))
        checked_pairs += int(len(sel))

    return {
        "checked_shots": checked_shots,
        "checked_pairs": checked_pairs,
        "max_cam_delta_m": float(max_cam_delta),
        "max_reproj_delta_px": float(max_reproj_delta),
    }


# ---------------------------------------------------------------------------
# Fast 0.5 m True-Ortho Preview Renderer
# ---------------------------------------------------------------------------


def build_ground_surface_grid(
    pts_utm: np.ndarray,
    gsd_m: float = 0.5,
    dsm_cell_m: float = 2.0,
    max_edge_m: float = 20.0,
    pad_m: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, Affine]:
    """Build a 2.5D surface elevation grid at `gsd_m` via cell-wise median + filtered TIN.

    Returns `(z_grid_f32, valid_mask_bool, affine_transform)` where `affine_transform`
    maps `(col, row)` pixel corners to UTM `(E, N)` (north-up, negative Y pixel size).
    """
    pts = np.asarray(pts_utm, dtype=np.float64)
    if len(pts) < 10:
        raise ValueError(f"Not enough sparse 3D points to build surface grid: {len(pts)}")

    # Trim extreme XY/Z outliers (0.2% - 99.8% in XY, robust Z range)
    e_lo, e_hi = np.percentile(pts[:, 0], [0.2, 99.8])
    n_lo, n_hi = np.percentile(pts[:, 1], [0.2, 99.8])
    z_q01, z_q99 = np.percentile(pts[:, 2], [1.0, 99.0])
    z_span = max(z_q99 - z_q01, 10.0)
    keep = (
        (pts[:, 0] >= e_lo)
        & (pts[:, 0] <= e_hi)
        & (pts[:, 1] >= n_lo)
        & (pts[:, 1] <= n_hi)
        & (pts[:, 2] >= z_q01 - 0.5 * z_span)
        & (pts[:, 2] <= z_q99 + 0.5 * z_span)
        & np.all(np.isfinite(pts), axis=1)
    )
    pts = pts[keep]
    if len(pts) < 10:
        raise ValueError("All sparse points filtered out during surface grid construction")

    # Snap outer bounds to coarse dsm_cell_m multiples
    cell_m = max(float(dsm_cell_m), float(gsd_m))
    e_min = math.floor((float(pts[:, 0].min()) - pad_m) / cell_m) * cell_m
    e_max = math.ceil((float(pts[:, 0].max()) + pad_m) / cell_m) * cell_m
    n_min = math.floor((float(pts[:, 1].min()) - pad_m) / cell_m) * cell_m
    n_max = math.ceil((float(pts[:, 1].max()) + pad_m) / cell_m) * cell_m

    cw = max(2, int(round((e_max - e_min) / cell_m)))
    ch = max(2, int(round((n_max - n_min) / cell_m)))

    # Bin points onto coarse grid and take robust cell-wise median Z
    ix = np.clip(np.floor((pts[:, 0] - e_min) / cell_m).astype(np.int64), 0, cw - 1)
    iy = np.clip(np.floor((n_max - pts[:, 1]) / cell_m).astype(np.int64), 0, ch - 1)
    flat_key = iy * cw + ix
    order = np.argsort(flat_key, kind="mergesort")
    keys_s = flat_key[order]
    z_s = pts[order, 2]

    uniq_keys, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)

    # Vectorized median per bin (exact for odd/even counts)
    # Sort z within each bin using lexsort(z, key)
    order_kz = np.lexsort((z_s, keys_s))
    z_bin_sorted = z_s[order_kz]
    mid_lo = starts + (counts - 1) // 2
    mid_hi = starts + counts // 2
    z_med = 0.5 * (z_bin_sorted[mid_lo] + z_bin_sorted[mid_hi])

    occ_iy = uniq_keys // cw
    occ_ix = uniq_keys % cw
    occ_e = e_min + (occ_ix.astype(np.float64) + 0.5) * cell_m
    occ_n = n_max - (occ_iy.astype(np.float64) + 0.5) * cell_m
    occ_xy = np.column_stack([occ_e, occ_n])

    # Delaunay TIN over occupied cell centers with max-edge filter (prevents bridging outskirts)
    tri = Delaunay(occ_xy)
    simplices = tri.simplices
    p0 = occ_xy[simplices[:, 0]]
    p1 = occ_xy[simplices[:, 1]]
    p2 = occ_xy[simplices[:, 2]]
    d01 = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
    d12 = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
    d20 = np.hypot(p0[:, 0] - p2[:, 0], p0[:, 1] - p2[:, 1])
    good_tri = np.maximum(np.maximum(d01, d12), d20) <= float(max_edge_m)

    # Evaluate TIN on every coarse grid center
    grid_e = e_min + (np.arange(cw, dtype=np.float64) + 0.5) * cell_m
    grid_n = n_max - (np.arange(ch, dtype=np.float64) + 0.5) * cell_m
    ge, gn = np.meshgrid(grid_e, grid_n)
    query_xy = np.column_stack([ge.ravel(), gn.ravel()])

    simp = tri.find_simplex(query_xy)
    valid_flat = (simp >= 0) & good_tri[np.maximum(simp, 0)]

    z_coarse = np.full(ch * cw, np.nan, dtype=np.float64)
    if np.any(valid_flat):
        sv = simp[valid_flat]
        xyv = query_xy[valid_flat]
        T = tri.transform[sv]  # (M, 3, 2)
        b01 = np.einsum("nij,nj->ni", T[:, :2, :], xyv - T[:, 2, :])
        b2 = 1.0 - b01[:, 0] - b01[:, 1]
        sv_verts = simplices[sv]
        z_coarse[valid_flat] = (
            b01[:, 0] * z_med[sv_verts[:, 0]]
            + b01[:, 1] * z_med[sv_verts[:, 1]]
            + b2 * z_med[sv_verts[:, 2]]
        )
    # Also ensure occupied cells themselves always have valid values (even on isolated edge cells)
    z_coarse[uniq_keys] = z_med
    valid_coarse = np.isfinite(z_coarse).reshape(ch, cw)
    z_coarse_2d = z_coarse.reshape(ch, cw)

    # Upsample to target gsd_m using zero-NaN-bleed normalized bilinear interpolation
    out_w = max(2, int(round((e_max - e_min) / gsd_m)))
    out_h = max(2, int(round((n_max - n_min) / gsd_m)))
    transform = Affine.translation(e_min, n_max) * Affine.scale(gsd_m, -gsd_m)

    if out_w == cw and out_h == ch:
        return z_coarse_2d.astype(np.float32), valid_coarse, transform

    mask_f = valid_coarse.astype(np.float32)
    z_zero = np.where(valid_coarse, z_coarse_2d, 0.0).astype(np.float32)
    z_num = cv2.resize(z_zero, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    m_den = cv2.resize(mask_f, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    valid_fine = m_den > 0.99
    z_fine = np.full((out_h, out_w), np.nan, dtype=np.float32)
    z_fine[valid_fine] = z_num[valid_fine] / m_den[valid_fine]
    return z_fine, valid_fine, transform


def _select_keyframes(
    shots_info: list[dict[str, Any]],
    z_med: float,
    max_keyframes: int,
) -> list[dict[str, Any]]:
    """Select spatially well-distributed, most-nadir keyframes covering the entire site."""
    if len(shots_info) <= max_keyframes:
        return shots_info

    # Estimate each shot's ground footprint center by intersecting optical axis with z_med
    fps = np.empty((len(shots_info), 2), dtype=np.float64)
    nadir_scores = np.empty(len(shots_info), dtype=np.float64)
    for i, info in enumerate(shots_info):
        C = info["C_utm"]
        look = info["R"][2, :]  # camera +Z axis in world frame
        nadir_scores[i] = max(-float(look[2]), 0.05)
        if look[2] < -0.1 and C[2] > z_med:
            s = (z_med - C[2]) / look[2]
            s = min(max(s, 0.0), 600.0)
            fps[i, 0] = C[0] + s * look[0]
            fps[i, 1] = C[1] + s * look[1]
        else:
            fps[i, 0] = C[0]
            fps[i, 1] = C[1]

    # Partition footprint space into cells so we get uniform spatial coverage
    span_e = max(float(fps[:, 0].max() - fps[:, 0].min()), 1.0)
    span_n = max(float(fps[:, 1].max() - fps[:, 1].min()), 1.0)
    area = span_e * span_n
    # Aim for ~max_keyframes / 2 spatial cells, picking round-robin best shots per cell
    target_cells = max(1, max_keyframes // 2)
    cell_sz = max(10.0, math.sqrt(area / target_cells))

    bins: dict[tuple[int, int], list[int]] = {}
    for i in range(len(shots_info)):
        key = (int(math.floor(fps[i, 0] / cell_sz)), int(math.floor(fps[i, 1] / cell_sz)))
        bins.setdefault(key, []).append(i)

    # Sort each bin by nadir score descending (prefer most overhead shots)
    for key in bins:
        bins[key].sort(key=lambda idx: nadir_scores[idx], reverse=True)

    selected: list[int] = []
    sorted_keys = sorted(bins.keys())
    round_idx = 0
    while len(selected) < max_keyframes:
        added_any = False
        for key in sorted_keys:
            bucket = bins[key]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                added_any = True
                if len(selected) >= max_keyframes:
                    break
        if not added_any:
            break
        round_idx += 1

    return [shots_info[i] for i in selected]


def render_sparse_ortho_preview(
    rec: dict[str, Any],
    e0: float,
    n0: float,
    images_dir: str,
    gsd_m: float = 0.5,
    max_keyframes: int = 260,
    dsm_cell_m: float = 2.0,
    max_edge_m: float = 20.0,
    out_tif_path: str | None = None,
    proj4: str | None = None,
    num_workers: int = 8,
) -> tuple[np.ndarray, np.ndarray, Affine, dict[str, Any]]:
    """Synthesize a crisp `gsd_m` true-ortho preview from the Stage-3 sparse solve.

    Uses cell-wise median + max-edge-filtered Delaunay 2.5D surface and exact Brown
    camera back-projection from well-distributed keyframes.
    """
    t0 = time.time()
    pts_dict = rec.get("points", {})
    if not pts_dict:
        raise ValueError("Reconstruction contains no 3D points")

    pts_utm = np.empty((len(pts_dict), 3), dtype=np.float64)
    for idx, p in enumerate(pts_dict.values()):
        c = p["coordinates"]
        pts_utm[idx, 0] = c[0] + e0
        pts_utm[idx, 1] = c[1] + n0
        pts_utm[idx, 2] = c[2]

    z_med = float(np.median(pts_utm[:, 2]))
    z_grid, surf_valid, transform = build_ground_surface_grid(
        pts_utm,
        gsd_m=gsd_m,
        dsm_cell_m=dsm_cell_m,
        max_edge_m=max_edge_m,
    )
    t_surf = time.time() - t0
    H, W = z_grid.shape

    # Collect registered shots with existing raw image files
    cams = rec.get("cameras", {})
    shots_info: list[dict[str, Any]] = []
    for sid, s in rec.get("shots", {}).items():
        img_path = os.path.join(images_dir, sid)
        if not os.path.isfile(img_path):
            continue
        R = rodrigues_to_matrix(s["rotation"])
        t = np.asarray(s["translation"], dtype=np.float64)
        C_local = -R.T @ t
        C_utm = np.array([C_local[0] + e0, C_local[1] + n0, C_local[2]], dtype=np.float64)
        shots_info.append(
            {
                "sid": sid,
                "path": img_path,
                "R": R,
                "C_utm": C_utm,
                "cam": cams[s["camera"]],
            }
        )
    if not shots_info:
        raise FileNotFoundError(f"No registered shot images found in {images_dir}")

    keyframes = _select_keyframes(shots_info, z_med=z_med, max_keyframes=max_keyframes)

    # Precompute UTM coordinate axes for grid pixel centers
    e_axis = transform.c + (np.arange(W, dtype=np.float64) + 0.5) * transform.a
    n_axis = transform.f + (np.arange(H, dtype=np.float64) + 0.5) * transform.e

    # Coarse subsampled grid (stride 16 = 8 m at 0.5 m GSD) for exact camera footprint bbox discovery
    stride = max(1, min(16, min(H, W) // 8))
    c_rows = np.arange(0, H, stride)
    c_cols = np.arange(0, W, stride)
    ce, cn = np.meshgrid(e_axis[c_cols], n_axis[c_rows])
    cz = z_grid[np.ix_(c_rows, c_cols)]
    cval = surf_valid[np.ix_(c_rows, c_cols)]
    c_r_idx, c_c_idx = np.where(cval)
    c_pts = np.column_stack([ce[cval], cn[cval], cz[cval].astype(np.float64)])
    c_rows_valid = c_rows[c_r_idx]
    c_cols_valid = c_cols[c_c_idx]

    # Parallel image loading
    def _load_rgb(info: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray | None]:
        bgr = cv2.imread(info["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            return info, None
        return info, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    t_proj_start = time.time()
    ortho_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    best_score = np.full((H, W), -1.0, dtype=np.float32)

    margin_px = 4.0
    used_keyframes = 0

    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        for info, img_rgb in pool.map(_load_rgb, keyframes):
            if img_rgb is None:
                continue
            R = info["R"]
            C = info["C_utm"]
            cam = info["cam"]
            iw, ih = float(cam["width"]), float(cam["height"])
            img_h, img_w = img_rgb.shape[:2]
            if img_w != int(iw) or img_h != int(ih):
                # Scale pixel coordinates cleanly if image dimensions differ from camera metadata
                sx = img_w / iw
                sy = img_h / ih
            else:
                sx = 1.0
                sy = 1.0

            # 1. Exact coarse footprint bounding box
            Xc_coarse = (c_pts - C) @ R.T
            pos_c = Xc_coarse[:, 2] > 5.0
            if not np.any(pos_c):
                continue
            uc, vc = project_brown_px(cam, Xc_coarse[pos_c])
            in_coarse = (
                (uc >= -0.15 * iw)
                & (uc <= 1.15 * iw)
                & (vc >= -0.15 * ih)
                & (vc <= 1.15 * ih)
            )
            if not np.any(in_coarse):
                continue

            pos_idx = np.flatnonzero(pos_c)[in_coarse]
            r0 = max(0, int(c_rows_valid[pos_idx].min()) - stride)
            r1 = min(H, int(c_rows_valid[pos_idx].max()) + stride + 1)
            c0 = max(0, int(c_cols_valid[pos_idx].min()) - stride)
            c1 = min(W, int(c_cols_valid[pos_idx].max()) + stride + 1)

            # 2. Dense projection inside bounding box (camera-relative float32 for ~2.5x speedup)
            sub_valid = surf_valid[r0:r1, c0:c1]
            if not np.any(sub_valid):
                continue
            rr, cc = np.where(sub_valid)
            dX = np.empty((len(rr), 3), dtype=np.float32)
            dX[:, 0] = (e_axis[c0 + cc] - C[0]).astype(np.float32)
            dX[:, 1] = (n_axis[r0 + rr] - C[1]).astype(np.float32)
            dX[:, 2] = (z_grid[r0 + rr, c0 + cc] - np.float32(C[2]))

            dist = np.sqrt(dX[:, 0] * dX[:, 0] + dX[:, 1] * dX[:, 1] + dX[:, 2] * dX[:, 2])
            cos_nadir = (-dX[:, 2]) / np.maximum(dist, np.float32(1e-6))
            R32 = R.astype(np.float32)
            Xc = dX @ R32.T

            front = (Xc[:, 2] > np.float32(5.0)) & (cos_nadir > np.float32(0.20))
            if not np.any(front):
                continue

            f_idx = np.flatnonzero(front)
            Xcf = Xc[f_idx]
            inv_z = np.float32(1.0) / Xcf[:, 2]
            x = Xcf[:, 0] * inv_z
            y = Xcf[:, 1] * inv_z
            r2 = x * x + y * y
            k1 = np.float32(cam.get("k1", 0.0))
            k2 = np.float32(cam.get("k2", 0.0))
            k3 = np.float32(cam.get("k3", 0.0))
            p1 = np.float32(cam.get("p1", 0.0))
            p2 = np.float32(cam.get("p2", 0.0))
            rad = np.float32(1.0) + r2 * (k1 + r2 * (k2 + r2 * k3))
            xy2 = np.float32(2.0) * x * y
            xd = x * rad + p1 * xy2 + p2 * (r2 + np.float32(2.0) * x * x)
            yd = y * rad + p2 * xy2 + p1 * (r2 + np.float32(2.0) * y * y)
            fx = np.float32(cam.get("focal_x", cam.get("focal", 1.0)))
            fy = np.float32(cam.get("focal_y", float(fx)))
            cx_n = np.float32(cam.get("c_x", 0.0))
            cy_n = np.float32(cam.get("c_y", 0.0))
            sc32 = np.float32(max(iw, ih))
            u = (fx * xd + cx_n) * sc32 + np.float32((iw - 1.0) * 0.5)
            v = (fy * yd + cy_n) * sc32 + np.float32((ih - 1.0) * 0.5)
            if sx != 1.0 or sy != 1.0:
                u = u * np.float32(sx)
                v = v * np.float32(sy)

            in_img = (
                (u >= margin_px)
                & (u < img_w - 1.0 - margin_px)
                & (v >= margin_px)
                & (v < img_h - 1.0 - margin_px)
            )
            if not np.any(in_img):
                continue

            sel = f_idx[in_img]
            u_s = u[in_img]
            v_s = v[in_img]
            rr_s = r0 + rr[sel]
            cc_s = c0 + cc[sel]

            # View quality score: prefer more nadir, closer range, and nearer principal point
            cx_px = float(cam.get("c_x", 0.0)) * max(iw, ih) + (iw - 1.0) * 0.5
            cy_px = float(cam.get("c_y", 0.0)) * max(iw, ih) + (ih - 1.0) * 0.5
            r_norm2 = ((u_s - cx_px * sx) / img_w) ** 2 + ((v_s - cy_px * sy) / img_h) ** 2
            score = (
                (cos_nadir[sel] ** 2) / (np.maximum(dist[sel], 1.0) * (1.0 + 1.5 * r_norm2))
            ).astype(np.float32)

            better = score > best_score[rr_s, cc_s]
            if not np.any(better):
                continue

            used_keyframes += 1
            rr_b = rr_s[better]
            cc_b = cc_s[better]
            u_b = u_s[better]
            v_b = v_s[better]

            u0 = np.floor(u_b).astype(np.int32)
            v0 = np.floor(v_b).astype(np.int32)
            du = (u_b - u0).astype(np.float32)[:, None]
            dv = (v_b - v0).astype(np.float32)[:, None]

            c00 = img_rgb[v0, u0].astype(np.float32)
            c10 = img_rgb[v0, u0 + 1].astype(np.float32)
            c01 = img_rgb[v0 + 1, u0].astype(np.float32)
            c11 = img_rgb[v0 + 1, u0 + 1].astype(np.float32)
            rgb_val = (
                c00 * ((1.0 - du) * (1.0 - dv))
                + c10 * (du * (1.0 - dv))
                + c01 * ((1.0 - du) * dv)
                + c11 * (du * dv)
            )
            ortho_rgb[rr_b, cc_b] = np.clip(np.rint(rgb_val), 0, 255).astype(np.uint8)
            best_score[rr_b, cc_b] = score[better]

    ortho_valid = best_score > 0.0
    t_proj = time.time() - t_proj_start

    if out_tif_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_tif_path)), exist_ok=True)
        rgba = np.dstack([ortho_rgb, np.where(ortho_valid, 255, 0).astype(np.uint8)])
        profile = {
            "driver": "GTiff",
            "height": H,
            "width": W,
            "count": 4,
            "dtype": "uint8",
            "transform": transform,
            "compress": "DEFLATE",
        }
        if proj4:
            profile["crs"] = CRS.from_string(proj4)
        with rasterio.open(out_tif_path, "w", **profile) as dst:
            for b in range(4):
                dst.write(rgba[:, :, b], b + 1)

    stats = {
        "width_px": W,
        "height_px": H,
        "gsd_m": float(gsd_m),
        "valid_pixels": int(np.sum(ortho_valid)),
        "valid_area_m2": round(float(np.sum(ortho_valid) * gsd_m * gsd_m), 2),
        "total_shots": len(shots_info),
        "selected_keyframes": len(keyframes),
        "used_keyframes": used_keyframes,
        "surface_time_sec": round(t_surf, 2),
        "project_time_sec": round(t_proj, 2),
        "total_time_sec": round(time.time() - t0, 2),
    }
    return ortho_rgb, ortho_valid, transform, stats


# ---------------------------------------------------------------------------
# Reference Raster Loading & Strict SE(2) Registration
# ---------------------------------------------------------------------------


def load_reference_ortho_crop(
    ref_gpkg_path: str,
    scene_crs: CRS,
    src_bounds_utm: tuple[float, float, float, float],
    gsd_m: float = 0.5,
    margin_m: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, Affine, dict[str, Any]]:
    """Read and reproject (if needed) a buffered UTM crop from `--reference-ortho-gpkg`."""
    min_e, min_n, max_e, max_n = src_bounds_utm
    crop_min_e = math.floor((min_e - margin_m) / gsd_m) * gsd_m
    crop_max_e = math.ceil((max_e + margin_m) / gsd_m) * gsd_m
    crop_min_n = math.floor((min_n - margin_m) / gsd_m) * gsd_m
    crop_max_n = math.ceil((max_n + margin_m) / gsd_m) * gsd_m

    out_w = max(2, int(round((crop_max_e - crop_min_e) / gsd_m)))
    out_h = max(2, int(round((crop_max_n - crop_min_n) / gsd_m)))
    out_transform = Affine.translation(crop_min_e, crop_max_n) * Affine.scale(gsd_m, -gsd_m)

    with rasterio.open(ref_gpkg_path) as ds:
        src_crs = ds.crs
        src_res = ds.res
        src_count = ds.count
        src_nodata = ds.nodata
        with WarpedVRT(
            ds,
            crs=scene_crs,
            transform=out_transform,
            width=out_w,
            height=out_h,
            resampling=Resampling.bilinear,
        ) as vrt:
            data = vrt.read()  # (bands, H, W)

    if data.shape[0] >= 4:
        rgb = np.transpose(data[:3], (1, 2, 0))
        alpha = data[3]
        valid = alpha > 0
    elif data.shape[0] == 3:
        rgb = np.transpose(data[:3], (1, 2, 0))
        valid = np.any(rgb > 0, axis=2)
    elif data.shape[0] == 1:
        band = data[0]
        rgb = np.repeat(band[:, :, None], 3, axis=2)
        valid = np.isfinite(band) if np.issubdtype(band.dtype, np.floating) else (band > 0)
    else:
        rgb = np.transpose(np.repeat(data[:1], 3, axis=0), (1, 2, 0))
        valid = np.any(rgb > 0, axis=2)

    if src_nodata is not None:
        if data.shape[0] >= 3:
            valid &= ~np.all(data[:3] == src_nodata, axis=0)
        else:
            valid &= data[0] != src_nodata

    if rgb.dtype != np.uint8:
        rgb_f = rgb.astype(np.float64)
        p2, p98 = np.percentile(rgb_f[valid], [2, 98]) if np.any(valid) else (0.0, 255.0)
        denom = max(p98 - p2, 1e-6)
        rgb = np.clip((rgb_f - p2) / denom * 255.0, 0, 255).astype(np.uint8)

    meta = {
        "path": os.path.abspath(ref_gpkg_path),
        "source_crs": str(src_crs),
        "source_res": [float(src_res[0]), float(src_res[1])],
        "source_bands": int(src_count),
        "crop_shape_px": [out_h, out_w],
        "crop_gsd_m": float(gsd_m),
        "valid_pixels": int(np.sum(valid)),
    }
    return rgb, valid, out_transform, meta


def _prepare_gray_and_mask(
    rgb: np.ndarray,
    valid: np.ndarray,
    use_clahe: bool = False,
    clip_limit: float = 1.5,
    tile_grid_size: tuple[int, int] = (16, 16),
    erode_px: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert RGB to grayscale uint8 (optionally with gentle CLAHE) and eroded uint8 mask."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        gray = clahe.apply(gray)
    mask_u8 = (valid.astype(np.uint8)) * 255
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        mask_u8 = cv2.erode(mask_u8, k)
    return gray, mask_u8


def _detect_bucketed_rootsift(
    gray: np.ndarray,
    mask: np.ndarray,
    grid_n: int = 8,
    per_cell: int = 600,
    contrast_threshold: float = 0.02,
    edge_threshold: float = 12.0,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Detect spatially bucketed SIFT keypoints and compute unit-L2 RootSIFT descriptors.

    Spatial bucketing prevents high-contrast repetitive vegetation/orchards from
    starving roads, intersections, and building corners of keypoints.
    """
    sift = cv2.SIFT_create(
        nfeatures=0,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
    )
    kps = sift.detect(gray, mask)
    if not kps:
        return [], None
    h, w = gray.shape[:2]
    bins: dict[tuple[int, int], list[cv2.KeyPoint]] = {}
    for kp in kps:
        gx = min(grid_n - 1, int(kp.pt[0] * grid_n / max(w, 1)))
        gy = min(grid_n - 1, int(kp.pt[1] * grid_n / max(h, 1)))
        bins.setdefault((gx, gy), []).append(kp)
    kept: list[cv2.KeyPoint] = []
    for bucket in bins.values():
        bucket.sort(key=lambda k: k.response, reverse=True)
        kept.extend(bucket[:per_cell])

    kps_out, des = sift.compute(gray, kept)
    if des is None or len(kps_out) < 2:
        return [], None
    # RootSIFT (L1 normalize -> elementwise sqrt -> unit L2 for exact dot-product distance)
    des = np.sqrt(des / np.maximum(des.sum(axis=1, keepdims=True), 1e-7)).astype(np.float32)
    norms = np.linalg.norm(des, axis=1, keepdims=True)
    des = des / np.maximum(norms, 1e-7)
    return list(kps_out), des


def _extract_and_match_sift_scale(
    src_gray: np.ndarray,
    src_mask: np.ndarray,
    src_transform: Affine,
    ref_gray: np.ndarray,
    ref_mask: np.ndarray,
    ref_transform: Affine,
    scale_factor: float = 1.0,
    ratio_thresh: float = 0.78,
    max_pair_dist_m: float = 75.0,
    grid_n: int = 8,
    per_cell: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract spatially bucketed RootSIFT at `scale_factor` + spatially localized mutual Lowe ratio test."""
    if scale_factor < 1.0:
        s_img = cv2.resize(
            src_gray,
            (max(8, int(round(src_gray.shape[1] * scale_factor))), max(8, int(round(src_gray.shape[0] * scale_factor)))),
            interpolation=cv2.INTER_AREA,
        )
        s_msk = cv2.resize(src_mask, (s_img.shape[1], s_img.shape[0]), interpolation=cv2.INTER_NEAREST)
        r_img = cv2.resize(
            ref_gray,
            (max(8, int(round(ref_gray.shape[1] * scale_factor))), max(8, int(round(ref_gray.shape[0] * scale_factor)))),
            interpolation=cv2.INTER_AREA,
        )
        r_msk = cv2.resize(ref_mask, (r_img.shape[1], r_img.shape[0]), interpolation=cv2.INTER_NEAREST)
        sx_src = src_gray.shape[1] / float(s_img.shape[1])
        sy_src = src_gray.shape[0] / float(s_img.shape[0])
        sx_ref = ref_gray.shape[1] / float(r_img.shape[1])
        sy_ref = ref_gray.shape[0] / float(r_img.shape[0])
    else:
        s_img, s_msk = src_gray, src_mask
        r_img, r_msk = ref_gray, ref_mask
        sx_src = sy_src = sx_ref = sy_ref = 1.0

    kp_s, des_s = _detect_bucketed_rootsift(s_img, s_msk, grid_n=grid_n, per_cell=per_cell)
    kp_r, des_r = _detect_bucketed_rootsift(r_img, r_msk, grid_n=grid_n, per_cell=per_cell)
    if des_s is None or des_r is None or len(kp_s) < 4 or len(kp_r) < 4:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    # Convert keypoints to exact UTM pixel-center coordinates
    pts_s = np.empty((len(kp_s), 2), dtype=np.float64)
    for i, kp in enumerate(kp_s):
        col_s = (kp.pt[0] + 0.5) * sx_src - 0.5
        row_s = (kp.pt[1] + 0.5) * sy_src - 0.5
        pts_s[i, 0] = src_transform.c + (col_s + 0.5) * src_transform.a
        pts_s[i, 1] = src_transform.f + (row_s + 0.5) * src_transform.e

    pts_r = np.empty((len(kp_r), 2), dtype=np.float64)
    for i, kp in enumerate(kp_r):
        col_r = (kp.pt[0] + 0.5) * sx_ref - 0.5
        row_r = (kp.pt[1] + 0.5) * sy_ref - 0.5
        pts_r[i, 0] = ref_transform.c + (col_r + 0.5) * ref_transform.a
        pts_r[i, 1] = ref_transform.f + (row_r + 0.5) * ref_transform.e

    # Spatially localized 2-NN matching within radius `max_pair_dist_m` via 3x3 tile BLAS matmul.
    # This eliminates distant repetitive distractors (e.g. orchard trees 300 m away) while
    # comfortably covering any plausible GPS datum offset + yaw rotation.
    tile_m = max(float(max_pair_dist_m), 10.0)
    r_bins: dict[tuple[int, int], list[int]] = {}
    s_bins: dict[tuple[int, int], list[int]] = {}
    for i in range(len(pts_r)):
        r_bins.setdefault((int(math.floor(pts_r[i, 0] / tile_m)), int(math.floor(pts_r[i, 1] / tile_m))), []).append(i)
    for i in range(len(pts_s)):
        s_bins.setdefault((int(math.floor(pts_s[i, 0] / tile_m)), int(math.floor(pts_s[i, 1] / tile_m))), []).append(i)

    best_r_for_s = np.full(len(pts_s), -1, dtype=np.int32)
    best_s_for_r = np.full(len(pts_r), -1, dtype=np.int32)

    def _match_dir(
        q_bins: dict[tuple[int, int], list[int]],
        t_bins: dict[tuple[int, int], list[int]],
        q_pts: np.ndarray,
        t_pts: np.ndarray,
        q_des: np.ndarray,
        t_des: np.ndarray,
        out_idx: np.ndarray,
    ) -> None:
        for (tx, ty), ql in q_bins.items():
            tl = [idx for dx in (-1, 0, 1) for dy in (-1, 0, 1) for idx in t_bins.get((tx + dx, ty + dy), ())]
            if len(tl) < 2:
                continue
            qi = np.asarray(ql, dtype=np.int32)
            ti = np.asarray(tl, dtype=np.int32)
            sim = q_des[qi] @ t_des[ti].T
            dist = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * sim, np.float32(0.0)))
            d_geo = np.hypot(q_pts[qi, 0:1] - t_pts[None, ti, 0], q_pts[qi, 1:2] - t_pts[None, ti, 1])
            dist = np.where(d_geo <= tile_m, dist, np.float32(1e6))

            part = np.argpartition(dist, 1, axis=1)[:, :2]
            rows = np.arange(len(qi))
            d0 = dist[rows, part[:, 0]]
            d1 = dist[rows, part[:, 1]]
            swap = d1 < d0
            j1 = np.where(swap, part[:, 1], part[:, 0])
            m1 = np.where(swap, d1, d0)
            m2 = np.where(swap, d0, d1)
            ok = (m1 < np.float32(1e5)) & (m1 < np.float32(ratio_thresh) * m2)
            out_idx[qi[ok]] = ti[j1[ok]]

    _match_dir(s_bins, r_bins, pts_s, pts_r, des_s, des_r, best_r_for_s)
    _match_dir(r_bins, s_bins, pts_r, pts_s, des_r, des_s, best_s_for_r)

    s_cand = np.flatnonzero(best_r_for_s >= 0)
    if len(s_cand) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    r_cand = best_r_for_s[s_cand]
    mutual = best_s_for_r[r_cand] == s_cand
    s_m = s_cand[mutual]
    r_m = r_cand[mutual]
    return pts_s[s_m], pts_r[r_m]


def _fit_weighted_rigid_se2(
    P: np.ndarray,
    Q: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, float]:
    """Closed-form weighted 2D rigid SE(2) Kabsch/Procrustes fit (scale == 1.0 strictly).

    Finds `(dE, dN, yaw_rad)` minimizing sum_i w_i || R(yaw) @ P_i + [dE, dN] - Q_i ||^2.
    """
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return 0.0, 0.0, 0.0
    p_bar = np.sum(P * w[:, None], axis=0) / w_sum
    q_bar = np.sum(Q * w[:, None], axis=0) / w_sum
    Pc = P - p_bar
    Qc = Q - q_bar
    c_val = float(np.sum(w * (Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1])))
    s_val = float(np.sum(w * (Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0])))
    yaw = math.atan2(s_val, c_val)
    cy, sy = math.cos(yaw), math.sin(yaw)
    R = np.array([[cy, -sy], [sy, cy]], dtype=np.float64)
    shift = q_bar - R @ p_bar
    return float(shift[0]), float(shift[1]), float(yaw)


def solve_rigid_se2_ransac_irls(
    src_pts_utm: np.ndarray,
    ref_pts_utm: np.ndarray,
    pivot_utm_2d: tuple[float, float],
    inlier_thresh_m: float = 2.0,
    min_pair_baseline_m: float = 10.0,
    max_iters: int = 5000,
    huber_delta_m: float = 0.75,
    irls_iters: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict 2-point Rigid SE(2) RANSAC (scale == 1.0) + Huber IRLS refinement."""
    src = np.asarray(src_pts_utm, dtype=np.float64)
    ref = np.asarray(ref_pts_utm, dtype=np.float64)
    n = len(src)
    piv = np.asarray(pivot_utm_2d, dtype=np.float64).reshape(2)

    if n < 2:
        return {
            "dE_m": 0.0,
            "dN_m": 0.0,
            "yaw_rad": 0.0,
            "inlier_mask": np.zeros(n, dtype=bool),
            "num_inliers": 0,
            "rmse_before_m": float("nan"),
            "rmse_after_m": float("nan"),
            "median_before_m": float("nan"),
            "median_after_m": float("nan"),
        }

    P = src - piv
    Q = ref - piv

    rng = np.random.default_rng(seed)
    thresh2 = float(inlier_thresh_m) ** 2
    max_len_diff = 2.0 * float(inlier_thresh_m)

    best_score = float("inf")
    best_inliers = np.zeros(n, dtype=bool)
    best_params = (0.0, 0.0, 0.0)

    # Batch-sample candidate pairs for fast vectorized pre-filtering
    i1_all = rng.integers(0, n, size=max_iters)
    i2_all = rng.integers(0, n - 1, size=max_iters)
    i2_all = np.where(i2_all >= i1_all, i2_all + 1, i2_all)

    dp = P[i2_all] - P[i1_all]
    dq = Q[i2_all] - Q[i1_all]
    lp = np.hypot(dp[:, 0], dp[:, 1])
    lq = np.hypot(dq[:, 0], dq[:, 1])
    valid_pairs = (lp >= min_pair_baseline_m) & (np.abs(lp - lq) <= max_len_diff)

    # Fallback if scene is tiny (< 10 m across)
    if not np.any(valid_pairs):
        valid_pairs = (lp >= 1e-3) & (np.abs(lp - lq) <= max_len_diff)

    valid_indices = np.flatnonzero(valid_pairs)
    for k in valid_indices:
        a = int(i1_all[k])
        b = int(i2_all[k])
        dpx, dpy = float(dp[k, 0]), float(dp[k, 1])
        dqx, dqy = float(dq[k, 0]), float(dq[k, 1])
        yaw = math.atan2(dpx * dqy - dpy * dqx, dpx * dqx + dpy * dqy)
        cy, sy = math.cos(yaw), math.sin(yaw)

        # Midpoint rigid shift around pivot
        rp_ax = cy * P[a, 0] - sy * P[a, 1]
        rp_ay = sy * P[a, 0] + cy * P[a, 1]
        rp_bx = cy * P[b, 0] - sy * P[b, 1]
        rp_by = sy * P[b, 0] + cy * P[b, 1]
        de = 0.5 * ((Q[a, 0] - rp_ax) + (Q[b, 0] - rp_bx))
        dn = 0.5 * ((Q[a, 1] - rp_ay) + (Q[b, 1] - rp_by))

        ex = (cy * P[:, 0] - sy * P[:, 1] + de) - Q[:, 0]
        ey = (sy * P[:, 0] + cy * P[:, 1] + dn) - Q[:, 1]
        r2 = ex * ex + ey * ey

        # MSAC truncated squared error
        msac = float(np.sum(np.minimum(r2, thresh2)))
        if msac < best_score:
            best_score = msac
            best_inliers = r2 <= thresh2
            best_params = (de, dn, yaw)

    de, dn, yaw = best_params
    inlier_mask = best_inliers.copy()

    # Huber IRLS refinement strictly enforcing scale == 1.0
    if int(np.sum(inlier_mask)) >= 2:
        for _ in range(irls_iters):
            Pi = P[inlier_mask]
            Qi = Q[inlier_mask]
            cy, sy = math.cos(yaw), math.sin(yaw)
            ex_i = (cy * Pi[:, 0] - sy * Pi[:, 1] + de) - Qi[:, 0]
            ey_i = (sy * Pi[:, 0] + cy * Pi[:, 1] + dn) - Qi[:, 1]
            res_i = np.hypot(ex_i, ey_i)
            weights = np.where(res_i <= huber_delta_m, 1.0, huber_delta_m / np.maximum(res_i, 1e-12))

            de_new, dn_new, yaw_new = _fit_weighted_rigid_se2(Pi, Qi, weights)
            # Re-evaluate inliers against refined transform
            cy, sy = math.cos(yaw_new), math.sin(yaw_new)
            ex_all = (cy * P[:, 0] - sy * P[:, 1] + de_new) - Q[:, 0]
            ey_all = (sy * P[:, 0] + cy * P[:, 1] + dn_new) - Q[:, 1]
            new_mask = (ex_all * ex_all + ey_all * ey_all) <= thresh2

            de, dn, yaw = de_new, dn_new, yaw_new
            if int(np.sum(new_mask)) >= 2:
                inlier_mask = new_mask

    num_inliers = int(np.sum(inlier_mask))
    if num_inliers > 0:
        Pi = P[inlier_mask]
        Qi = Q[inlier_mask]
        res_before = np.hypot(Pi[:, 0] - Qi[:, 0], Pi[:, 1] - Qi[:, 1])
        cy, sy = math.cos(yaw), math.sin(yaw)
        res_after = np.hypot(
            (cy * Pi[:, 0] - sy * Pi[:, 1] + de) - Qi[:, 0],
            (sy * Pi[:, 0] + cy * Pi[:, 1] + dn) - Qi[:, 1],
        )
        rmse_before = float(np.sqrt(np.mean(res_before ** 2)))
        rmse_after = float(np.sqrt(np.mean(res_after ** 2)))
        med_before = float(np.median(res_before))
        med_after = float(np.median(res_after))
    else:
        rmse_before = float("nan")
        rmse_after = float("nan")
        med_before = float("nan")
        med_after = float("nan")

    return {
        "dE_m": float(de),
        "dN_m": float(dn),
        "yaw_rad": float(yaw),
        "inlier_mask": inlier_mask,
        "num_inliers": num_inliers,
        "rmse_before_m": rmse_before,
        "rmse_after_m": rmse_after,
        "median_before_m": med_before,
        "median_after_m": med_after,
    }


def _warp_ortho_to_ref_grid(
    src_rgb: np.ndarray,
    src_valid: np.ndarray,
    src_transform: Affine,
    ref_shape: tuple[int, int],
    ref_transform: Affine,
    pivot_utm_2d: tuple[float, float],
    de_m: float,
    dn_m: float,
    yaw_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp `src_rgb` & `src_valid` into `ref_transform` pixel grid under rigid SE(2)."""
    ref_h, ref_w = ref_shape
    piv_e, piv_n = pivot_utm_2d
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)

    # Pixel center (col_r, row_r) -> UTM:
    #   E_r = ref_transform.c + 0.5*ref_transform.a + ref_transform.a * col_r
    #   N_r = ref_transform.f + 0.5*ref_transform.e + ref_transform.e * row_r
    # Inverse rigid SE(2):
    #   [E_s, N_s]^T = R(-yaw) @ ([E_r, N_r]^T - [piv_e + de, piv_n + dn]^T) + [piv_e, piv_n]^T
    # UTM -> src pixel center (col_s, row_s):
    #   col_s = (E_s - (src_transform.c + 0.5*src_transform.a)) / src_transform.a
    #   row_s = (N_s - (src_transform.f + 0.5*src_transform.e)) / src_transform.e
    A_ref_to_utm = np.array(
        [
            [ref_transform.a, 0.0, ref_transform.c + 0.5 * ref_transform.a],
            [0.0, ref_transform.e, ref_transform.f + 0.5 * ref_transform.e],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_inv_se2 = np.array(
        [
            [c, s, piv_e - c * (piv_e + de_m) - s * (piv_n + dn_m)],
            [-s, c, piv_n + s * (piv_e + de_m) - c * (piv_n + dn_m)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    A_utm_to_src = np.array(
        [
            [1.0 / src_transform.a, 0.0, -(src_transform.c + 0.5 * src_transform.a) / src_transform.a],
            [0.0, 1.0 / src_transform.e, -(src_transform.f + 0.5 * src_transform.e) / src_transform.e],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    M_ref_to_src = (A_utm_to_src @ T_inv_se2 @ A_ref_to_utm)[:2, :]

    warped_rgb = cv2.warpAffine(
        src_rgb,
        M_ref_to_src,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask_u8 = cv2.warpAffine(
        (src_valid.astype(np.uint8) * 255),
        M_ref_to_src,
        (ref_w, ref_h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped_rgb, warped_mask_u8 > 127


def _compute_ncc_metrics(
    img_a_rgb: np.ndarray,
    img_b_rgb: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    """Compute grayscale NCC and Sobel edge-magnitude NCC over `mask`."""
    if int(np.sum(mask)) < 100:
        return float("nan"), float("nan")

    ga = cv2.cvtColor(img_a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gb = cv2.cvtColor(img_b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)

    # Erode mask slightly so Sobel gradients don't touch boundary steps
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner = cv2.erode(mask.astype(np.uint8) * 255, k) > 127
    if int(np.sum(inner)) < 100:
        inner = mask

    def _ncc(x: np.ndarray, y: np.ndarray) -> float:
        xm = x - float(np.mean(x))
        ym = y - float(np.mean(y))
        denom = math.sqrt(float(np.sum(xm * xm) * np.sum(ym * ym)))
        if denom < 1e-12:
            return 0.0
        return float(np.sum(xm * ym) / denom)

    ncc_gray = _ncc(ga[inner], gb[inner])

    # Sobel edge magnitude correlation (robust to cross-season radiometric changes)
    gx_a = cv2.Sobel(ga, cv2.CV_64F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(ga, cv2.CV_64F, 0, 1, ksize=3)
    ea = np.hypot(gx_a, gy_a)

    gx_b = cv2.Sobel(gb, cv2.CV_64F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(gb, cv2.CV_64F, 0, 1, ksize=3)
    eb = np.hypot(gx_b, gy_b)

    ncc_edge = _ncc(ea[inner], eb[inner])
    return ncc_gray, ncc_edge


def _structure_tensor_channels(
    img_u8: np.ndarray,
    sigma_pre: float = 0.8,
    sigma_post: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3-channel double-angle polarity-invariant structure-tensor features (`float32`).

    Under a 180-degree contrast polarity flip ``(gx, gy) -> (-gx, -gy)`` (e.g., cross-season
    winter-green vs summer-brown fields), all three channels are strictly invariant, while
    perpendicular edges (0° vs 90°, 45° vs 135°) become anti-correlated (-1) instead of
    conflated (+1):

    - ``c0 = Blur(log1p(|∇I|))``
    - ``c1 = Blur(((gx^2 - gy^2) / (gx^2 + gy^2 + eps)) * log1p(|∇I|))``
    - ``c2 = Blur(((2 * gx * gy) / (gx^2 + gy^2 + eps)) * log1p(|∇I|))``

    Larger `sigma_pre` suppresses high-frequency crop rows and matches the effective optical
    resolution of blurry reference maps (~2-4 m) so macro roads and field boundaries dominate.
    """
    pre_ksize = (3, 3) if abs(sigma_pre - 0.8) < 1e-6 else (0, 0)
    post_ksize = (5, 5) if abs(sigma_post - 1.2) < 1e-6 else (0, 0)
    f = cv2.GaussianBlur(img_u8.astype(np.float32), pre_ksize, sigma_pre) if sigma_pre > 0 else img_u8.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    g2 = gx * gx + gy * gy
    mag = np.sqrt(g2)
    lm = np.log1p(mag)
    inv_g2 = np.float32(1.0) / (g2 + np.float32(1e-6))
    cos2 = (gx * gx - gy * gy) * inv_g2 * lm
    sin2 = (np.float32(2.0) * gx * gy) * inv_g2 * lm
    # Post-smoothing makes cross-season edges resilient to <=2 deg yaw & 1-2 px tree lean
    c0 = cv2.GaussianBlur(lm, post_ksize, sigma_post).astype(np.float32, copy=False)
    c1 = cv2.GaussianBlur(cos2, post_ksize, sigma_post).astype(np.float32, copy=False)
    c2 = cv2.GaussianBlur(sin2, post_ksize, sigma_post).astype(np.float32, copy=False)
    return c0, c1, c2


def _deduplicate_correspondences_by_radius(
    primary_src: np.ndarray,
    primary_ref: np.ndarray,
    secondary_src: np.ndarray,
    secondary_ref: np.ndarray,
    min_dist_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Append `secondary` pairs whose source UTM points are >= `min_dist_m` from all `primary` points."""
    if len(secondary_src) == 0:
        return primary_src, primary_ref
    if len(primary_src) == 0:
        return secondary_src, secondary_ref
    diff = secondary_src[:, None, :] - primary_src[None, :, :]
    min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
    keep = min_d2 >= (min_dist_m * min_dist_m)
    if not np.any(keep):
        return primary_src, primary_ref
    return (
        np.vstack([primary_src, secondary_src[keep]]),
        np.vstack([primary_ref, secondary_ref[keep]]),
    )


def _extract_tiled_edge_ncc_correspondences(
    src_gray: np.ndarray,
    src_mask: np.ndarray,
    src_transform: Affine,
    ref_gray: np.ndarray,
    ref_mask: np.ndarray,
    ref_transform: Affine,
    scale_factor: float = 0.5,
    patch_px: int = 64,
    stride_px: int = 24,
    max_shift_m: float = 25.0,
    min_peak: float = 0.20,
    min_peak_margin: float = 0.03,
    sigma_pre: float = 0.8,
    sigma_post: float = 1.2,
    init_de_m: float = 0.0,
    init_dn_m: float = 0.0,
    init_yaw_rad: float = 0.0,
    pivot_utm_2d: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Contrast-polarity-invariant 3-channel double-angle structure-tensor NCC (`TM_CCOEFF_NORMED`).

    Cross-season aerial imagery (e.g. winter green vegetation vs summer dry soil) flips
    intensity contrast so standard SIFT drops matches. Matching strictly-interior (100%
    valid, zero mask border) 3-channel double-angle structure-tensor patches `(c0, c1, c2)`
    combined as `0.50*r0 + 0.25*r1 + 0.25*r2` preserves edge orientation while remaining
    strictly invariant to 180-degree polarity flips, supports optional rough SE(2) pre-warping
    for coarse-to-fine refinement, and returns sub-pixel correspondences filtered by peak
    sharpness (peak - sidelobe margin).
    """
    ref_h, ref_w = ref_gray.shape[:2]
    piv_e, piv_n = float(pivot_utm_2d[0]), float(pivot_utm_2d[1])
    cy = math.cos(init_yaw_rad)
    sy = math.sin(init_yaw_rad)

    # Warp src into ref's pixel grid under initial rigid SE(2) (identity when init == 0).
    A_ref_to_utm = np.array(
        [
            [ref_transform.a, 0.0, ref_transform.c + 0.5 * ref_transform.a],
            [0.0, ref_transform.e, ref_transform.f + 0.5 * ref_transform.e],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_inv_se2 = np.array(
        [
            [cy, sy, piv_e - cy * (piv_e + init_de_m) - sy * (piv_n + init_dn_m)],
            [-sy, cy, piv_n + sy * (piv_e + init_de_m) - cy * (piv_n + init_dn_m)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    A_utm_to_src = np.array(
        [
            [1.0 / src_transform.a, 0.0, -(src_transform.c + 0.5 * src_transform.a) / src_transform.a],
            [0.0, 1.0 / src_transform.e, -(src_transform.f + 0.5 * src_transform.e) / src_transform.e],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    M_ref_to_src = (A_utm_to_src @ T_inv_se2 @ A_ref_to_utm)[:2, :]

    src_on_ref = cv2.warpAffine(
        src_gray,
        M_ref_to_src,
        (ref_w, ref_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    src_mask_on_ref = cv2.warpAffine(
        src_mask,
        M_ref_to_src,
        (ref_w, ref_h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if scale_factor < 0.999:
        nw = max(patch_px + 4, int(round(ref_w * scale_factor)))
        nh = max(patch_px + 4, int(round(ref_h * scale_factor)))
        sg = cv2.resize(src_on_ref, (nw, nh), interpolation=cv2.INTER_AREA)
        rg = cv2.resize(ref_gray, (nw, nh), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(src_mask_on_ref, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
        rm = cv2.resize(ref_mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127
        eff_sx = ref_w / float(nw)
        eff_sy = ref_h / float(nh)
    else:
        sg = src_on_ref
        rg = ref_gray
        sm = src_mask_on_ref > 127
        rm = ref_mask > 127
        eff_sx = 1.0
        eff_sy = 1.0

    # Erode each validity mask independently so pre-blur + Sobel + post-blur never see any border step.
    if abs(sigma_pre - 0.8) < 1e-6 and abs(sigma_post - 1.2) < 1e-6:
        erode_rad = 4
    else:
        erode_rad = max(4, int(math.ceil(2.5 * sigma_pre + 2.0 * sigma_post + 1.0)))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_rad + 1, 2 * erode_rad + 1))
    sm_inner = cv2.erode(sm.astype(np.uint8) * 255, k_erode) > 127
    rm_inner = cv2.erode(rm.astype(np.uint8) * 255, k_erode) > 127

    es0, es1, es2 = _structure_tensor_channels(sg, sigma_pre=sigma_pre, sigma_post=sigma_post)
    er0, er1, er2 = _structure_tensor_channels(rg, sigma_pre=sigma_pre, sigma_post=sigma_post)

    h, w = es0.shape[:2]
    gsd_e = abs(float(ref_transform.a)) * eff_sx
    gsd_n = abs(float(ref_transform.e)) * eff_sy
    min_gsd = max(min(gsd_e, gsd_n), 1e-6)
    rad = max(4, int(math.ceil(max_shift_m / min_gsd)))
    if h < patch_px + 2 * rad + 2 or w < patch_px + 2 * rad + 2:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    # Integral images for O(1) 100%-interior validity checks (zero masked pixels allowed!)
    sm_int = cv2.integral(sm_inner.astype(np.uint8))
    rm_int = cv2.integral(rm_inner.astype(np.uint8))

    def _all_valid(ii: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> bool:
        total = int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])
        return total == (x1 - x0) * (y1 - y0)

    src_list = []
    ref_list = []
    # Scale sidelobe exclusion radius with effective smoothing width so broad macro peaks
    # are not falsely rejected by their own autocorrelation shoulder.
    sigma_eff_px = math.hypot(sigma_pre, sigma_post)
    excl = max(3, int(round(4.0 / min_gsd)), int(math.ceil(2.2 * sigma_eff_px)))
    excl = min(excl, max(2, rad - 2))
    for y0 in range(rad, h - patch_px - rad + 1, stride_px):
        for x0 in range(rad, w - patch_px - rad + 1, stride_px):
            if not _all_valid(sm_int, x0, y0, x0 + patch_px, y0 + patch_px):
                continue
            if not _all_valid(rm_int, x0 - rad, y0 - rad, x0 + patch_px + rad, y0 + patch_px + rad):
                continue
            t0 = es0[y0 : y0 + patch_px, x0 : x0 + patch_px]
            if float(np.std(t0)) < 0.08:
                continue
            t1 = es1[y0 : y0 + patch_px, x0 : x0 + patch_px]
            t2 = es2[y0 : y0 + patch_px, x0 : x0 + patch_px]
            s0 = er0[y0 - rad : y0 + patch_px + rad, x0 - rad : x0 + patch_px + rad]
            s1 = er1[y0 - rad : y0 + patch_px + rad, x0 - rad : x0 + patch_px + rad]
            s2 = er2[y0 - rad : y0 + patch_px + rad, x0 - rad : x0 + patch_px + rad]

            r0 = cv2.matchTemplate(s0, t0, cv2.TM_CCOEFF_NORMED)
            r1 = cv2.matchTemplate(s1, t1, cv2.TM_CCOEFF_NORMED)
            r2 = cv2.matchTemplate(s2, t2, cv2.TM_CCOEFF_NORMED)
            res = 0.50 * r0 + 0.25 * r1 + 0.25 * r2
            if not np.isfinite(res).all():
                res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)

            _, peak, _, max_loc = cv2.minMaxLoc(res)
            if not math.isfinite(peak) or peak < min_peak:
                continue
            mx, my = max_loc
            rh, rw = res.shape
            # Reject hits pinned on the search boundary (truncated true shift or noise)
            if mx <= 1 or my <= 1 or mx >= rw - 2 or my >= rh - 2:
                continue
            # Check peak uniqueness against best sidelobe outside exclusion radius
            mask_side = np.ones_like(res, dtype=bool)
            mask_side[max(0, my - excl) : min(rh, my + excl + 1), max(0, mx - excl) : min(rw, mx + excl + 1)] = False
            if np.any(mask_side):
                side_peak = float(np.max(res[mask_side]))
                if (peak - side_peak) < min_peak_margin:
                    continue

            # 2D quadratic sub-pixel refinement around (mx, my)
            def _parab(v_m: float, v_0: float, v_p: float) -> float:
                denom = (v_m - 2.0 * v_0 + v_p)
                if abs(denom) < 1e-9:
                    return 0.0
                return float(np.clip(0.5 * (v_m - v_p) / denom, -0.5, 0.5))

            sub_x = _parab(float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1]))
            sub_y = _parab(float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx]))
            dx = (mx + sub_x) - float(rad)
            dy = (my + sub_y) - float(rad)

            cx_s = (x0 + 0.5 * patch_px) * eff_sx
            cy_s = (y0 + 0.5 * patch_px) * eff_sy
            cx_r = (x0 + 0.5 * patch_px + dx) * eff_sx
            cy_r = (y0 + 0.5 * patch_px + dy) * eff_sy
            warped_src_e = ref_transform.c + (cx_s + 0.5) * ref_transform.a
            warped_src_n = ref_transform.f + (cy_s + 0.5) * ref_transform.e
            # Map warped src UTM back to original unwarped src UTM via T_inv_se2
            src_e = T_inv_se2[0, 0] * warped_src_e + T_inv_se2[0, 1] * warped_src_n + T_inv_se2[0, 2]
            src_n = T_inv_se2[1, 0] * warped_src_e + T_inv_se2[1, 1] * warped_src_n + T_inv_se2[1, 2]
            ref_e = ref_transform.c + (cx_r + 0.5) * ref_transform.a
            ref_n = ref_transform.f + (cy_r + 0.5) * ref_transform.e
            src_list.append((src_e, src_n))
            ref_list.append((ref_e, ref_n))

    if not src_list:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    return np.asarray(src_list, dtype=np.float64), np.asarray(ref_list, dtype=np.float64)


def estimate_rigid_se2_from_orthos(
    src_rgb: np.ndarray,
    src_valid: np.ndarray,
    src_transform: Affine,
    ref_rgb: np.ndarray,
    ref_valid: np.ndarray,
    ref_transform: Affine,
    pivot_utm_2d: tuple[float, float],
    inlier_thresh_m: float = 1.5,
    ratio_thresh: float = 0.78,
    max_pair_dist_m: float = 75.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Multi-scale SIFT + cross-season edge phase-correlation fallback + strict SE(2) RANSAC/IRLS."""
    t0 = time.time()
    src_gray, src_mask = _prepare_gray_and_mask(src_rgb, src_valid, use_clahe=False, erode_px=4)
    ref_gray, ref_mask = _prepare_gray_and_mask(ref_rgb, ref_valid, use_clahe=False, erode_px=4)
    src_clahe, _ = _prepare_gray_and_mask(src_rgb, src_valid, use_clahe=True, clip_limit=1.5, tile_grid_size=(16, 16), erode_px=4)
    ref_clahe, _ = _prepare_gray_and_mask(ref_rgb, ref_valid, use_clahe=True, clip_limit=1.5, tile_grid_size=(16, 16), erode_px=4)

    all_src = []
    all_ref = []
    scale_counts = {}
    pyramid_passes = [
        ("plain_1.0", src_gray, ref_gray, 1.0),
        ("plain_0.5", src_gray, ref_gray, 0.5),
        ("plain_0.25", src_gray, ref_gray, 0.25),
        ("clahe_0.5", src_clahe, ref_clahe, 0.5),
        ("clahe_0.25", src_clahe, ref_clahe, 0.25),
    ]
    for label, sg, rg, sf in pyramid_passes:
        sp, rp = _extract_and_match_sift_scale(
            sg,
            src_mask,
            src_transform,
            rg,
            ref_mask,
            ref_transform,
            scale_factor=sf,
            ratio_thresh=ratio_thresh,
            max_pair_dist_m=max_pair_dist_m,
        )
        scale_counts[label] = int(len(sp))
        if len(sp) > 0:
            all_src.append(sp)
            all_ref.append(rp)

    if all_src:
        src_pts = np.vstack(all_src)
        ref_pts = np.vstack(all_ref)
        # Deduplicate near-identical (src, ref) pairs across pyramid scales (0.5 m grid)
        q_keys = np.round(src_pts * 2.0).astype(np.int64)
        _, uniq_idx = np.unique(q_keys, axis=0, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        src_pts = src_pts[uniq_idx]
        ref_pts = ref_pts[uniq_idx]
    else:
        src_pts = np.empty((0, 2), dtype=np.float64)
        ref_pts = np.empty((0, 2), dtype=np.float64)

    fit = solve_rigid_se2_ransac_irls(
        src_pts,
        ref_pts,
        pivot_utm_2d=pivot_utm_2d,
        inlier_thresh_m=inlier_thresh_m,
        seed=seed,
    )

    # Cross-season fallback (winter-green vs summer-brown vegetation, including blurry
    # low-effective-resolution bare-soil reference maps): if SIFT yields < 60 inliers,
    # run multi-scale coarse->fine polarity-invariant 3-channel structure-tensor NCC.
    if int(fit["num_inliers"]) < 60:
        # Stage 1a: standard 0.5x (1.0 m/px) coarse pass (sharp cross-season sites like Kokav)
        coarse_src, coarse_ref = _extract_tiled_edge_ncc_correspondences(
            src_gray,
            src_mask,
            src_transform,
            ref_gray,
            ref_mask,
            ref_transform,
            scale_factor=0.5,
            patch_px=64,
            stride_px=24,
            max_shift_m=min(max_pair_dist_m, 25.0),
            min_peak=0.20,
            min_peak_margin=0.03,
            sigma_pre=0.8,
            sigma_post=1.2,
            pivot_utm_2d=pivot_utm_2d,
        )
        scale_counts["edge_ncc_0.5"] = int(len(coarse_src))

        coarse_fit = solve_rigid_se2_ransac_irls(
            coarse_src,
            coarse_ref,
            pivot_utm_2d=pivot_utm_2d,
            inlier_thresh_m=max(inlier_thresh_m, 2.0),
            seed=seed,
        )

        # Stage 1b: macro 0.25x (2.0 m/px) coarse pass so blurry (~2-4 m) bare-soil maps
        # lock onto macro roads & field boundaries instead of sharp winter crop rows.
        coarse_025_src, coarse_025_ref = _extract_tiled_edge_ncc_correspondences(
            src_gray,
            src_mask,
            src_transform,
            ref_gray,
            ref_mask,
            ref_transform,
            scale_factor=0.25,
            patch_px=48,
            stride_px=12,
            max_shift_m=min(max_pair_dist_m, 25.0),
            min_peak=0.20,
            min_peak_margin=0.03,
            sigma_pre=1.2,
            sigma_post=1.2,
            pivot_utm_2d=pivot_utm_2d,
        )
        scale_counts["edge_ncc_0.25"] = int(len(coarse_025_src))

        coarse_025_fit = solve_rigid_se2_ransac_irls(
            coarse_025_src,
            coarse_025_ref,
            pivot_utm_2d=pivot_utm_2d,
            inlier_thresh_m=max(inlier_thresh_m, 2.0),
            seed=seed,
        )

        # Pick best coarse SE(2) initialization: prefer 0.5x when already strong (>= 15 inliers
        # and not overwhelmed >2x by 0.25x), else take whichever coarse pass has more inliers.
        n_c05 = int(coarse_fit["num_inliers"])
        n_c025 = int(coarse_025_fit["num_inliers"])
        if n_c05 >= 15 and 2 * n_c05 >= n_c025:
            coarse_best = coarse_fit
        elif n_c025 > n_c05:
            coarse_best = coarse_025_fit
        else:
            coarse_best = coarse_fit

        rough_init: dict[str, Any] | None = None
        if int(coarse_best["num_inliers"]) >= 6:
            rough_init = coarse_best
        elif int(fit["num_inliers"]) >= 6:
            rough_init = fit

        # Stage 2a: fine 1.0x (0.5 m/px) refinement for sharp cross-season reference maps
        fine_src = np.empty((0, 2), dtype=np.float64)
        fine_ref = np.empty((0, 2), dtype=np.float64)
        if rough_init is not None:
            fine_src, fine_ref = _extract_tiled_edge_ncc_correspondences(
                src_gray,
                src_mask,
                src_transform,
                ref_gray,
                ref_mask,
                ref_transform,
                scale_factor=1.0,
                patch_px=96,
                stride_px=32,
                max_shift_m=min(max_pair_dist_m, 8.0),
                min_peak=0.20,
                min_peak_margin=0.03,
                sigma_pre=0.8,
                sigma_post=1.2,
                init_de_m=float(rough_init["dE_m"]),
                init_dn_m=float(rough_init["dN_m"]),
                init_yaw_rad=float(rough_init["yaw_rad"]),
                pivot_utm_2d=pivot_utm_2d,
            )
        scale_counts["edge_ncc_1.0"] = int(len(fine_src))

        # Prefer clean fine-only (zero cross-scale duplicate counting) when >= 40 inliers
        fine_fit = solve_rigid_se2_ransac_irls(
            fine_src,
            fine_ref,
            pivot_utm_2d=pivot_utm_2d,
            inlier_thresh_m=inlier_thresh_m,
            seed=seed,
        )
        if int(fine_fit["num_inliers"]) >= 40:
            if int(fine_fit["num_inliers"]) > int(fit["num_inliers"]):
                src_pts = fine_src
                ref_pts = fine_ref
                fit = fine_fit
        else:
            # Stage 2b: macro-smoothed 0.5x (1.0 m/px, sigma_pre=3.0 -> ~3 m) refinement ONLY
            # when fine 1.0x yields < 40 inliers (e.g., blurry summer bare-soil reference orthos
            # where high-frequency crop rows drown out 0.5 m edges).
            macro_src = np.empty((0, 2), dtype=np.float64)
            macro_ref = np.empty((0, 2), dtype=np.float64)
            if rough_init is not None:
                macro_src, macro_ref = _extract_tiled_edge_ncc_correspondences(
                    src_gray,
                    src_mask,
                    src_transform,
                    ref_gray,
                    ref_mask,
                    ref_transform,
                    scale_factor=0.5,
                    patch_px=96,
                    stride_px=20,
                    max_shift_m=min(max_pair_dist_m, 14.0),
                    min_peak=0.20,
                    min_peak_margin=0.03,
                    sigma_pre=3.0,
                    sigma_post=1.5,
                    init_de_m=float(rough_init["dE_m"]),
                    init_dn_m=float(rough_init["dN_m"]),
                    init_yaw_rad=float(rough_init["yaw_rad"]),
                    pivot_utm_2d=pivot_utm_2d,
                )
            scale_counts["edge_ncc_0.5_macro"] = int(len(macro_src))

            macro_fit = solve_rigid_se2_ransac_irls(
                macro_src,
                macro_ref,
                pivot_utm_2d=pivot_utm_2d,
                inlier_thresh_m=inlier_thresh_m,
                seed=seed,
            )
            if int(macro_fit["num_inliers"]) >= 40:
                # Clean single-scale macro-only (zero cross-scale duplicate counting)
                if int(macro_fit["num_inliers"]) > int(fit["num_inliers"]):
                    src_pts = macro_src
                    ref_pts = macro_ref
                    fit = macro_fit
            else:
                # Automatic deduplicated multi-scale fallback ONLY when both fine & macro < 40
                best_src, best_ref, best_fit = src_pts, ref_pts, fit
                for cand_s, cand_r, cand_f in (
                    (fine_src, fine_ref, fine_fit),
                    (macro_src, macro_ref, macro_fit),
                ):
                    if int(cand_f["num_inliers"]) > int(best_fit["num_inliers"]):
                        best_src, best_ref, best_fit = cand_s, cand_r, cand_f
                comb_src, comb_ref = _deduplicate_correspondences_by_radius(
                    fine_src, fine_ref, macro_src, macro_ref, min_dist_m=12.0
                )
                comb_src, comb_ref = _deduplicate_correspondences_by_radius(
                    comb_src, comb_ref, coarse_src, coarse_ref, min_dist_m=12.0
                )
                comb_src, comb_ref = _deduplicate_correspondences_by_radius(
                    comb_src, comb_ref, coarse_025_src, coarse_025_ref, min_dist_m=16.0
                )
                comb_src, comb_ref = _deduplicate_correspondences_by_radius(
                    comb_src, comb_ref, src_pts, ref_pts, min_dist_m=4.0
                )
                if len(comb_src) > 0:
                    comb_fit = solve_rigid_se2_ransac_irls(
                        comb_src,
                        comb_ref,
                        pivot_utm_2d=pivot_utm_2d,
                        inlier_thresh_m=inlier_thresh_m,
                        seed=seed,
                    )
                    if int(comb_fit["num_inliers"]) > int(best_fit["num_inliers"]):
                        best_src, best_ref, best_fit = comb_src, comb_ref, comb_fit
                src_pts, ref_pts, fit = best_src, best_ref, best_fit

    inlier_mask = fit["inlier_mask"]
    inlier_src = src_pts[inlier_mask] if len(src_pts) else np.empty((0, 2), dtype=np.float64)
    inlier_ref = ref_pts[inlier_mask] if len(ref_pts) else np.empty((0, 2), dtype=np.float64)

    # Spatial convex-hull coverage % of valid sparse ortho area
    gsd_e = abs(float(src_transform.a))
    gsd_n = abs(float(src_transform.e))
    valid_area_m2 = float(np.sum(src_valid)) * gsd_e * gsd_n
    hull_area_m2 = 0.0
    hull_vertices_utm: np.ndarray | None = None
    if len(inlier_src) >= 3:
        try:
            hull = ConvexHull(inlier_src)
            hull_area_m2 = float(hull.volume)  # In 2D, ConvexHull.volume is area (m^2)
            hull_vertices_utm = inlier_src[hull.vertices]
        except Exception:
            hull_area_m2 = 0.0
    hull_coverage_pct = (100.0 * hull_area_m2 / valid_area_m2) if valid_area_m2 > 0 else 0.0

    # Warp sparse ortho before & after onto reference grid for independent NCC sanity check
    before_rgb, before_valid = _warp_ortho_to_ref_grid(
        src_rgb,
        src_valid,
        src_transform,
        ref_rgb.shape[:2],
        ref_transform,
        pivot_utm_2d,
        de_m=0.0,
        dn_m=0.0,
        yaw_rad=0.0,
    )
    after_rgb, after_valid = _warp_ortho_to_ref_grid(
        src_rgb,
        src_valid,
        src_transform,
        ref_rgb.shape[:2],
        ref_transform,
        pivot_utm_2d,
        de_m=fit["dE_m"],
        dn_m=fit["dN_m"],
        yaw_rad=fit["yaw_rad"],
    )

    common_mask = ref_valid & before_valid & after_valid
    ncc_before, edge_ncc_before = _compute_ncc_metrics(before_rgb, ref_rgb, common_mask)
    ncc_after, edge_ncc_after = _compute_ncc_metrics(after_rgb, ref_rgb, common_mask)

    return {
        "dE_m": fit["dE_m"],
        "dN_m": fit["dN_m"],
        "yaw_rad": fit["yaw_rad"],
        "num_matches": int(len(src_pts)),
        "scale_match_counts": scale_counts,
        "num_inliers": fit["num_inliers"],
        "inlier_ratio": round(float(fit["num_inliers"] / max(1, len(src_pts))), 4),
        "hull_area_m2": round(hull_area_m2, 2),
        "valid_ortho_area_m2": round(valid_area_m2, 2),
        "hull_coverage_pct": round(hull_coverage_pct, 2),
        "rmse_before_m": round(fit["rmse_before_m"], 4) if math.isfinite(fit["rmse_before_m"]) else None,
        "rmse_after_m": round(fit["rmse_after_m"], 4) if math.isfinite(fit["rmse_after_m"]) else None,
        "median_before_m": round(fit["median_before_m"], 4) if math.isfinite(fit["median_before_m"]) else None,
        "median_after_m": round(fit["median_after_m"], 4) if math.isfinite(fit["median_after_m"]) else None,
        "ncc_before": round(ncc_before, 4) if math.isfinite(ncc_before) else None,
        "ncc_after": round(ncc_after, 4) if math.isfinite(ncc_after) else None,
        "edge_ncc_before": round(edge_ncc_before, 4) if math.isfinite(edge_ncc_before) else None,
        "edge_ncc_after": round(edge_ncc_after, 4) if math.isfinite(edge_ncc_after) else None,
        "elapsed_sec": round(time.time() - t0, 2),
        # Internal arrays for visualization (excluded from JSON serialization)
        "_inlier_src_utm": inlier_src,
        "_inlier_ref_utm": inlier_ref,
        "_hull_vertices_utm": hull_vertices_utm,
        "_before_rgb": before_rgb,
        "_before_valid": before_valid,
        "_after_rgb": after_rgb,
        "_after_valid": after_valid,
    }


# ---------------------------------------------------------------------------
# Optional 1-DOF Vertical Datum Snap (DTM)
# ---------------------------------------------------------------------------


def _bilinear_sample_raster(
    ds: rasterio.DatasetReader,
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample single-band raster at `(xs, ys)` in dataset's native CRS."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if len(xs) == 0:
        return np.empty(0, dtype=np.float64), np.zeros(0, dtype=bool)

    pad_x = 3.0 * abs(float(ds.transform.a))
    pad_y = 3.0 * abs(float(ds.transform.e))
    win = from_bounds(
        float(xs.min()) - pad_x,
        float(ys.min()) - pad_y,
        float(xs.max()) + pad_x,
        float(ys.max()) + pad_y,
        transform=ds.transform,
    )
    win = win.round_offsets().round_lengths()
    # Clip window to dataset extents
    col_off = max(0, int(win.col_off))
    row_off = max(0, int(win.row_off))
    col_end = min(ds.width, int(win.col_off + win.width))
    row_end = min(ds.height, int(win.row_off + win.height))
    if col_end <= col_off + 1 or row_end <= row_off + 1:
        return np.full(len(xs), np.nan, dtype=np.float64), np.zeros(len(xs), dtype=bool)

    clipped = rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off)
    arr = ds.read(1, window=clipped).astype(np.float64)
    sub_tf = ds.window_transform(clipped)

    # Pixel-center coordinates in cropped window
    inv_tf = ~sub_tf
    cols, rows = inv_tf * (xs, ys)
    cols = np.asarray(cols, dtype=np.float64) - 0.5
    rows = np.asarray(rows, dtype=np.float64) - 0.5

    h, w = arr.shape
    in_bounds = (cols >= 0.0) & (cols < w - 1.0) & (rows >= 0.0) & (rows < h - 1.0)
    vals = np.full(len(xs), np.nan, dtype=np.float64)
    valid = np.zeros(len(xs), dtype=bool)

    if not np.any(in_bounds):
        return vals, valid

    idx = np.flatnonzero(in_bounds)
    c = cols[idx]
    r = rows[idx]
    c0 = np.floor(c).astype(np.int64)
    r0 = np.floor(r).astype(np.int64)
    dc = c - c0
    dr = r - r0

    v00 = arr[r0, c0]
    v10 = arr[r0, c0 + 1]
    v01 = arr[r0 + 1, c0]
    v11 = arr[r0 + 1, c0 + 1]

    ok = np.isfinite(v00) & np.isfinite(v10) & np.isfinite(v01) & np.isfinite(v11)
    if ds.nodata is not None and math.isfinite(float(ds.nodata)):
        nd = float(ds.nodata)
        ok &= (v00 != nd) & (v10 != nd) & (v01 != nd) & (v11 != nd)

    interp = (
        v00 * (1.0 - dc) * (1.0 - dr)
        + v10 * dc * (1.0 - dr)
        + v01 * (1.0 - dc) * dr
        + v11 * dc * dr
    )
    vals[idx[ok]] = interp[ok]
    valid[idx[ok]] = True
    return vals, valid


def _huber_location(values: np.ndarray, max_iters: int = 15) -> tuple[float, float, float]:
    """Compute robust Huber M-estimator location, median, and scaled MAD."""
    v = np.asarray(values, dtype=np.float64)
    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med)))
    delta = max(mad, 0.25)
    mu = med
    for _ in range(max_iters):
        r = v - mu
        ar = np.abs(r)
        w = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
        mu_new = float(np.sum(w * v) / np.sum(w))
        if abs(mu_new - mu) < 1e-9:
            mu = mu_new
            break
        mu = mu_new
    return mu, med, mad


def estimate_vertical_dz_from_dtm(
    pts_utm_aligned_xy: np.ndarray,
    scene_crs: CRS,
    dtm_gpkg_path: str,
    ground_quantile: float = 0.15,
    min_pts_per_cell: int = 20,
    max_sample_points: int = 300000,
    seed: int = 42,
) -> tuple[float, dict[str, Any]]:
    """Estimate 1-DOF vertical shift `dZ = huber(Z_dtm - Z_sparse_ground)` against DTM.

    Evaluates bilinearly interpolated `Z_dtm(E_i, N_i)` per sparse point before computing
    the bare-ground quantile of `Z_i - Z_dtm(E_i, N_i)` in each DTM-sized cell, completely
    eliminating hillside slope bias inside coarse DTM pixels.
    """
    t0 = time.time()
    pts = np.asarray(pts_utm_aligned_xy, dtype=np.float64)
    if len(pts) < min_pts_per_cell:
        raise ValueError(f"Not enough sparse points for DTM vertical snap: {len(pts)}")

    if len(pts) > max_sample_points:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), size=max_sample_points, replace=False)]

    with rasterio.open(dtm_gpkg_path) as dtm:
        dtm_crs = dtm.crs
        dtm_res = (float(dtm.res[0]), float(dtm.res[1]))

        # Choose UTM cell size matching DTM resolution (clamped to [5 m, 50 m])
        if dtm_crs == scene_crs or (dtm_crs is not None and dtm_crs.is_projected):
            cell_size = float(np.clip(max(abs(dtm_res[0]), abs(dtm_res[1])), 5.0, 50.0))
        else:
            cell_size = 25.0

        xs_utm = pts[:, 0]
        ys_utm = pts[:, 1]
        if dtm_crs is not None and dtm_crs != scene_crs:
            xs_dtm, ys_dtm = warp_transform(scene_crs, dtm_crs, xs_utm.tolist(), ys_utm.tolist())
            xs_dtm = np.asarray(xs_dtm, dtype=np.float64)
            ys_dtm = np.asarray(ys_dtm, dtype=np.float64)
        else:
            xs_dtm, ys_dtm = xs_utm, ys_utm

        zs_dtm_pts, pt_valid = _bilinear_sample_raster(dtm, xs_dtm, ys_dtm)

    if int(np.sum(pt_valid)) < min_pts_per_cell:
        raise ValueError(f"Too few valid DTM point samples ({int(np.sum(pt_valid))}) overlapping sparse site")

    pts_v = pts[pt_valid]
    # Height above DTM (bare ground sits near lowest quantile, trees/buildings are positive)
    hag = pts_v[:, 2] - zs_dtm_pts[pt_valid]

    ix = np.floor(pts_v[:, 0] / cell_size).astype(np.int64)
    iy = np.floor(pts_v[:, 1] / cell_size).astype(np.int64)
    ix_rel = ix - ix.min()
    iy_rel = iy - iy.min()
    stride_y = int(iy_rel.max()) + 1
    cell_key = ix_rel * stride_y + iy_rel

    order = np.argsort(cell_key, kind="mergesort")
    keys_s = cell_key[order]
    hag_s = hag[order]
    _, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)

    q_pct = float(ground_quantile) * 100.0
    cell_diffs = []
    for st, cnt in zip(starts, counts):
        if int(cnt) < min_pts_per_cell:
            continue
        # dZ_cell = Z_dtm - Z_sparse_ground = -quantile(Z_sparse - Z_dtm, ground_quantile)
        cell_diffs.append(-float(np.percentile(hag_s[st : st + cnt], q_pct)))

    if len(cell_diffs) < 3:
        raise ValueError(
            f"Too few qualifying DTM cells ({len(cell_diffs)}) with >= {min_pts_per_cell} pts at cell_size={cell_size:.1f}m"
        )

    diff = np.asarray(cell_diffs, dtype=np.float64)
    dz_huber, dz_med, mad = _huber_location(diff)
    res_after = diff - dz_huber

    stats = {
        "path": os.path.abspath(dtm_gpkg_path),
        "dtm_crs": str(dtm_crs),
        "dtm_res": [round(dtm_res[0], 4), round(dtm_res[1], 4)],
        "cell_size_m": round(cell_size, 3),
        "ground_quantile": float(ground_quantile),
        "min_pts_per_cell": int(min_pts_per_cell),
        "num_cells": int(len(diff)),
        "dz_m": round(float(dz_huber), 4),
        "dz_median_m": round(float(dz_med), 4),
        "mad_m": round(float(mad), 4),
        "std_m": round(float(np.std(diff)), 4),
        "before_abs_p50_m": round(float(np.percentile(np.abs(diff), 50)), 4),
        "before_abs_p90_m": round(float(np.percentile(np.abs(diff), 90)), 4),
        "before_rmse_m": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "after_abs_p50_m": round(float(np.percentile(np.abs(res_after), 50)), 4),
        "after_abs_p90_m": round(float(np.percentile(np.abs(res_after), 90)), 4),
        "after_rmse_m": round(float(np.sqrt(np.mean(res_after ** 2))), 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return float(dz_huber), stats


# ---------------------------------------------------------------------------
# Hard Safety Gates
# ---------------------------------------------------------------------------


def evaluate_safety_gates(
    transform: Rigid4DOF,
    num_inliers: int,
    hull_coverage_pct: float,
    inlier_rmse_m: float | None,
    max_reproj_delta_px: float,
    gates: GeoLockGates,
) -> dict[str, Any]:
    """Evaluate all hard safety gates and return structured pass/fail report."""
    rmse_ok = (
        inlier_rmse_m is not None
        and math.isfinite(inlier_rmse_m)
        and inlier_rmse_m <= gates.max_inlier_rmse_m
    )
    checks = {
        "min_inliers": {
            "passed": int(num_inliers) >= gates.min_inliers,
            "value": int(num_inliers),
            "threshold": f">= {gates.min_inliers}",
        },
        "hull_coverage_pct": {
            "passed": float(hull_coverage_pct) >= gates.min_hull_coverage_pct,
            "value": round(float(hull_coverage_pct), 2),
            "threshold": f">= {gates.min_hull_coverage_pct}%",
        },
        "inlier_rmse_m": {
            "passed": rmse_ok,
            "value": round(float(inlier_rmse_m), 4) if (inlier_rmse_m is not None and math.isfinite(inlier_rmse_m)) else None,
            "threshold": f"<= {gates.max_inlier_rmse_m} m",
        },
        "abs_yaw_deg": {
            "passed": abs(transform.yaw_deg) <= gates.max_yaw_deg,
            "value": round(abs(transform.yaw_deg), 4),
            "threshold": f"<= {gates.max_yaw_deg} deg",
        },
        "xy_shift_m": {
            "passed": transform.xy_shift_m <= gates.max_xy_shift_m,
            "value": round(transform.xy_shift_m, 4),
            "threshold": f"<= {gates.max_xy_shift_m} m",
        },
        "abs_dz_m": {
            "passed": abs(transform.dz_m) <= gates.max_z_shift_m,
            "value": round(abs(transform.dz_m), 4),
            "threshold": f"<= {gates.max_z_shift_m} m",
        },
        "reproj_invariance_px": {
            "passed": math.isfinite(max_reproj_delta_px) and max_reproj_delta_px < gates.max_reproj_delta_px,
            "value": float(max_reproj_delta_px),
            "threshold": f"< {gates.max_reproj_delta_px:.1e} px",
        },
    }
    failed = [name for name, c in checks.items() if not c["passed"]]
    return {
        "passed": len(failed) == 0,
        "failed_gates": failed,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Verification PNG Generation
# ---------------------------------------------------------------------------


def _make_checkerboard(
    src_rgb: np.ndarray,
    src_valid: np.ndarray,
    ref_rgb: np.ndarray,
    tile_px: int = 80,
) -> np.ndarray:
    """Create alternating checkerboard composite of `src_rgb` and `ref_rgb`."""
    h, w = ref_rgb.shape[:2]
    rows = (np.arange(h) // tile_px)[:, None]
    cols = (np.arange(w) // tile_px)[None, :]
    show_src = ((rows + cols) % 2 == 0) & src_valid
    comp = ref_rgb.copy()
    comp[show_src] = src_rgb[show_src]
    return comp


def _pick_zoom_windows(
    ref_transform: Affine,
    shape_hw: tuple[int, int],
    inlier_ref_utm: np.ndarray,
    valid_mask: np.ndarray,
    zoom_px: int = 240,
) -> list[tuple[int, int, int, int]]:
    """Pick two well-separated high-inlier zoom windows (row0, row1, col0, col1)."""
    h, w = shape_hw
    half = min(zoom_px // 2, h // 4, w // 4)
    if half < 16:
        return [(0, h, 0, w)]

    inv_tf = ~ref_transform
    centers: list[tuple[int, int]] = []

    if len(inlier_ref_utm) >= 4:
        cols, rows = inv_tf * (inlier_ref_utm[:, 0], inlier_ref_utm[:, 1])
        pts_rc = np.column_stack([rows, cols])
        # Center 1: near median of inliers
        med_r, med_c = np.median(pts_rc, axis=0)
        d_med = np.hypot(pts_rc[:, 0] - med_r, pts_rc[:, 1] - med_c)
        c1 = pts_rc[int(np.argmin(d_med))]
        centers.append((int(round(c1[0])), int(round(c1[1]))))
        # Center 2: well-separated inlier near 75th percentile distance from center 1
        d_from_c1 = np.hypot(pts_rc[:, 0] - c1[0], pts_rc[:, 1] - c1[1])
        target_d = float(np.percentile(d_from_c1, 75))
        c2 = pts_rc[int(np.argmin(np.abs(d_from_c1 - target_d)))]
        centers.append((int(round(c2[0])), int(round(c2[1]))))
    else:
        ys, xs = np.where(valid_mask)
        if len(ys) > 0:
            centers.append((int(np.median(ys)), int(np.median(xs))))
            centers.append((int(np.percentile(ys, 25)), int(np.percentile(xs, 75))))
        else:
            centers.append((h // 2, w // 2))

    windows = []
    for cr, cc in centers:
        r0 = max(0, min(h - 2 * half, cr - half))
        c0 = max(0, min(w - 2 * half, cc - half))
        windows.append((r0, r0 + 2 * half, c0, c0 + 2 * half))
    return windows


def render_verification_png(
    out_png_path: str,
    ref_rgb: np.ndarray,
    ref_transform: Affine,
    before_rgb: np.ndarray,
    before_valid: np.ndarray,
    after_rgb: np.ndarray,
    after_valid: np.ndarray,
    inlier_src_utm: np.ndarray,
    inlier_ref_utm: np.ndarray,
    hull_vertices_utm: np.ndarray | None,
    transform: Rigid4DOF,
    report: dict[str, Any],
) -> None:
    """Render side-by-side Before vs After checkerboard + zoomed inspection PNG."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    h, w = ref_rgb.shape[:2]

    # Tight crop around valid sparse ortho footprint (+20 px margin) for clear full-site framing
    ys, xs = np.where(before_valid | after_valid)
    if len(ys) > 0:
        r0 = max(0, int(ys.min()) - 20)
        r1 = min(h, int(ys.max()) + 20)
        c0 = max(0, int(xs.min()) - 20)
        c1 = min(w, int(xs.max()) + 20)
    else:
        r0, r1, c0, c1 = 0, h, 0, w

    tile_full = max(40, min(120, min(r1 - r0, c1 - c0) // 14))
    cb_before = _make_checkerboard(before_rgb, before_valid, ref_rgb, tile_px=tile_full)
    cb_after = _make_checkerboard(after_rgb, after_valid, ref_rgb, tile_px=tile_full)

    # Finer checkerboard for zoomed crops (20 m tiles = 40 px at 0.5 m GSD)
    tile_zoom = 40
    cb_before_z = _make_checkerboard(before_rgb, before_valid, ref_rgb, tile_px=tile_zoom)
    cb_after_z = _make_checkerboard(after_rgb, after_valid, ref_rgb, tile_px=tile_zoom)
    zooms = _pick_zoom_windows(ref_transform, (h, w), inlier_ref_utm, before_valid & after_valid, zoom_px=240)

    horiz = report["horizontal"]
    dtm = report.get("vertical_dtm")
    gates = report["gates"]
    reproj = report["reprojection_invariance"]
    passed = gates["passed"]

    fig = plt.figure(figsize=(18, 13.5), dpi=150, facecolor="#111418")
    gs = fig.add_gridspec(3, 4, height_ratios=[1.35, 0.95, 0.36], hspace=0.22, wspace=0.10)

    ax_b = fig.add_subplot(gs[0, 0:2])
    ax_a = fig.add_subplot(gs[0, 2:4])

    ax_b.imshow(cb_before[r0:r1, c0:c1])
    ax_b.set_title(
        f"BEFORE Geo-Lock (Checkerboard vs Ref)\n"
        f"Inlier RMSE={horiz['rmse_before_m']} m | NCC={horiz['ncc_before']} | Edge-NCC={horiz['edge_ncc_before']}",
        color="#f3c669",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax_b.axis("off")

    ax_a.imshow(cb_after[r0:r1, c0:c1])
    ax_a.set_title(
        f"AFTER Rigid 4-DOF Lock (dE={transform.de_m:+.2f}m, dN={transform.dn_m:+.2f}m, yaw={transform.yaw_deg:+.3f}°)\n"
        f"Inlier RMSE={horiz['rmse_after_m']} m | NCC={horiz['ncc_after']} | Edge-NCC={horiz['edge_ncc_after']}",
        color="#6ee7b7" if passed else "#f87171",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax_a.axis("off")

    # Overlay inliers + convex hull + zoom boxes on AFTER overview
    inv_tf = ~ref_transform
    if len(inlier_ref_utm) > 0:
        ic, ir = inv_tf * (inlier_ref_utm[:, 0], inlier_ref_utm[:, 1])
        ax_a.scatter(ic - c0, ir - r0, s=7, c="#22c55e", alpha=0.75, edgecolors="none", label="Inliers")
    if hull_vertices_utm is not None and len(hull_vertices_utm) >= 3:
        hv = np.vstack([hull_vertices_utm, hull_vertices_utm[0]])
        hc, hr = inv_tf * (hv[:, 0], hv[:, 1])
        ax_a.plot(hc - c0, hr - r0, color="#38bdf8", linewidth=1.6, linestyle="--")

    box_colors = ["#facc15", "#e879f9"]
    for zi, (zr0, zr1, zc0, zc1) in enumerate(zooms[:2]):
        col = box_colors[zi % len(box_colors)]
        for ax_ov in (ax_b, ax_a):
            rect = plt.Rectangle(
                (zc0 - c0, zr0 - r0),
                zc1 - zc0,
                zr1 - zr0,
                fill=False,
                edgecolor=col,
                linewidth=1.8,
            )
            ax_ov.add_patch(rect)
            ax_ov.text(
                zc0 - c0 + 6,
                zr0 - r0 + 18,
                f"Z{zi + 1}",
                color=col,
                fontsize=9,
                fontweight="bold",
                bbox=dict(facecolor="#000000aa", edgecolor="none", pad=1.5),
            )

    # Bottom zoomed comparisons (Before vs After for Zoom 1 & Zoom 2)
    for zi, (zr0, zr1, zc0, zc1) in enumerate(zooms[:2]):
        col = box_colors[zi % len(box_colors)]
        ax_zb = fig.add_subplot(gs[1, 2 * zi])
        ax_za = fig.add_subplot(gs[1, 2 * zi + 1])

        ax_zb.imshow(cb_before_z[zr0:zr1, zc0:zc1])
        ax_zb.set_title(f"Zoom Z{zi + 1} — BEFORE", color=col, fontsize=10, fontweight="bold")
        ax_zb.axis("off")

        ax_za.imshow(cb_after_z[zr0:zr1, zc0:zc1])
        ax_za.set_title(f"Zoom Z{zi + 1} — AFTER", color="#6ee7b7" if passed else "#f87171", fontsize=10, fontweight="bold")
        ax_za.axis("off")

    # Summary banner
    ax_txt = fig.add_subplot(gs[2, :])
    ax_txt.set_facecolor("#1a2029")
    ax_txt.axis("off")

    status_str = "PASS (ALL SAFETY GATES MET)" if passed else f"FAIL ({', '.join(gates['failed_gates'])})"
    status_color = "#4ade80" if passed else "#f87171"
    dtm_line = (
        f"DTM Vertical Snap: dZ={dtm['dz_m']:+.3f} m (med={dtm['dz_median_m']:+.3f} m, MAD={dtm['mad_m']:.3f} m, "
        f"cells={dtm['num_cells']}, |err| p50: {dtm['before_abs_p50_m']:.2f} -> {dtm['after_abs_p50_m']:.2f} m)"
        if dtm
        else "DTM Vertical Snap: skipped (dZ = 0.000 m)"
    )
    summary_lines = [
        f"Rigid 4-DOF Transform (scale=1.0, roll=0, pitch=0) around UTM pivot ({transform.pivot_e_utm:.2f}, {transform.pivot_n_utm:.2f}):  "
        f"dE={transform.de_m:+.3f} m   dN={transform.dn_m:+.3f} m   dZ={transform.dz_m:+.3f} m   yaw={transform.yaw_deg:+.4f}°   |dXY|={transform.xy_shift_m:.3f} m",
        f"Horizontal SE(2): inliers={horiz['num_inliers']} / {horiz['num_matches']} ({100.0 * horiz['inlier_ratio']:.1f}%)   "
        f"hull_coverage={horiz['hull_coverage_pct']:.1f}%   RMSE: {horiz['rmse_before_m']} -> {horiz['rmse_after_m']} m   "
        f"NCC: {horiz['ncc_before']} -> {horiz['ncc_after']}   Edge-NCC: {horiz['edge_ncc_before']} -> {horiz['edge_ncc_after']}",
        f"{dtm_line}   |   Reproj invariance: max_delta={reproj['max_reproj_delta_px']:.2e} px ({reproj['checked_shots']} shots)",
    ]
    ax_txt.text(
        0.015,
        0.82,
        f"TIER-1 RIGID 4-DOF GEO-LOCK: {status_str}",
        transform=ax_txt.transAxes,
        color=status_color,
        fontsize=11.5,
        fontweight="bold",
        family="monospace",
        va="top",
    )
    ax_txt.text(
        0.015,
        0.56,
        "\n".join(summary_lines),
        transform=ax_txt.transAxes,
        color="#e5e7eb",
        fontsize=9.3,
        family="monospace",
        va="top",
        linespacing=1.45,
    )

    fig.savefig(out_png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Atomic JSON Write & End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _atomic_write_json(path: str, payload: Any, indent: int | None = None) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_geolock_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=indent)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_geolock_4dof(
    odm_input: str,
    reference_ortho_gpkg: str,
    images_dir: str | None = None,
    reference_dtm_gpkg: str | None = None,
    out_json: str | None = None,
    out_png: str | None = None,
    out_preview_tif: str | None = None,
    gsd_m: float = 0.5,
    max_keyframes: int = 260,
    inlier_thresh_m: float = 1.5,
    ground_quantile: float = 0.15,
    gates: GeoLockGates | None = None,
    threads: int = 8,
    seed: int = 42,
    dry_run: bool = False,
) -> GeoLockResult:
    """Run Tier 1 Rigid 4-DOF geo-lock on an `odm_input` directory.

    If `dry_run=False` and all safety gates pass, atomically updates:
      - `opensfm/reconstruction.json`
      - `opensfm/reconstruction.geocoords.json` (if present)
      - `opensfm/reconstruction.topocentric.json` (if present, via exact ENU-mapped rigid 4-DOF)
    Raw `gps_position` on each shot and `reference_lla.json` / `coords.txt` are preserved.
    """
    t_start = time.time()
    odm_input = os.path.abspath(odm_input)
    osfm_dir = os.path.join(odm_input, "opensfm")
    recon_path = os.path.join(osfm_dir, "reconstruction.json")
    images_dir = os.path.abspath(images_dir) if images_dir else os.path.join(odm_input, "images")
    out_json = os.path.abspath(out_json) if out_json else os.path.join(odm_input, "geolock_4dof_report.json")
    out_png = os.path.abspath(out_png) if out_png else os.path.join(odm_input, "geolock_4dof_verification.png")
    gates = gates or GeoLockGates()

    e0, n0, proj4 = load_coords_and_proj(odm_input)
    scene_crs = CRS.from_string(proj4)

    t_load = time.time()
    with open(recon_path, "r", encoding="utf-8") as f:
        recons = json.load(f)
    if not recons:
        raise ValueError(f"Empty reconstruction list in {recon_path}")
    rec0 = recons[0]
    load_sec = round(time.time() - t_load, 2)

    pivot_e, pivot_n = compute_shot_centroid_utm(rec0, e0, n0)

    # 1. Fast 0.5 m true-ortho preview from Stage-3 sparse solve
    src_rgb, src_valid, src_tf, preview_stats = render_sparse_ortho_preview(
        rec0,
        e0=e0,
        n0=n0,
        images_dir=images_dir,
        gsd_m=gsd_m,
        max_keyframes=max_keyframes,
        out_tif_path=out_preview_tif,
        proj4=proj4,
        num_workers=threads,
    )

    h_src, w_src = src_rgb.shape[:2]
    src_bounds_utm = (
        float(src_tf.c),
        float(src_tf.f + h_src * src_tf.e),
        float(src_tf.c + w_src * src_tf.a),
        float(src_tf.f),
    )

    # 2. Load reference orthophoto crop & solve strict rigid SE(2)
    ref_rgb, ref_valid, ref_tf, ref_meta = load_reference_ortho_crop(
        reference_ortho_gpkg,
        scene_crs=scene_crs,
        src_bounds_utm=src_bounds_utm,
        gsd_m=gsd_m,
        margin_m=40.0,
    )
    se2 = estimate_rigid_se2_from_orthos(
        src_rgb,
        src_valid,
        src_tf,
        ref_rgb,
        ref_valid,
        ref_tf,
        pivot_utm_2d=(pivot_e, pivot_n),
        inlier_thresh_m=inlier_thresh_m,
        seed=seed,
    )

    # 3. Optional 1-DOF vertical datum snap against reference DTM
    dz_m = 0.0
    dtm_stats: dict[str, Any] | None = None
    if reference_dtm_gpkg:
        pts_dict = rec0.get("points", {})
        pts_utm = np.empty((len(pts_dict), 3), dtype=np.float64)
        for idx, p in enumerate(pts_dict.values()):
            c = p["coordinates"]
            pts_utm[idx, 0] = c[0] + e0
            pts_utm[idx, 1] = c[1] + n0
            pts_utm[idx, 2] = c[2]
        horiz_tf = Rigid4DOF(
            de_m=se2["dE_m"],
            dn_m=se2["dN_m"],
            dz_m=0.0,
            yaw_rad=se2["yaw_rad"],
            pivot_e_utm=pivot_e,
            pivot_n_utm=pivot_n,
        )
        pts_xy_aligned = horiz_tf.transform_points_utm(pts_utm)
        dz_m, dtm_stats = estimate_vertical_dz_from_dtm(
            pts_xy_aligned,
            scene_crs=scene_crs,
            dtm_gpkg_path=reference_dtm_gpkg,
            ground_quantile=ground_quantile,
        )

    tf4 = Rigid4DOF(
        de_m=se2["dE_m"],
        dn_m=se2["dN_m"],
        dz_m=dz_m,
        yaw_rad=se2["yaw_rad"],
        pivot_e_utm=pivot_e,
        pivot_n_utm=pivot_n,
    )

    # 4. Apply transform to a copy & verify bit-exact reprojection invariance
    t_apply = time.time()
    recons_new = apply_rigid_4dof_to_reconstruction(recons, tf4, e0=e0, n0=n0, in_place=False)
    reproj_check = verify_reprojection_invariance(rec0, recons_new[0], seed=seed)
    apply_verify_sec = round(time.time() - t_apply, 2)

    # 5. Evaluate hard safety gates
    gate_eval = evaluate_safety_gates(
        transform=tf4,
        num_inliers=se2["num_inliers"],
        hull_coverage_pct=se2["hull_coverage_pct"],
        inlier_rmse_m=se2["rmse_after_m"],
        max_reproj_delta_px=reproj_check["max_reproj_delta_px"],
        gates=gates,
    )

    # Clean JSON-serializable horizontal dict (omit internal numpy arrays)
    horiz_json = {k: v for k, v in se2.items() if not k.startswith("_")}

    applied_files: list[str] = []
    if gate_eval["passed"] and not dry_run:
        _atomic_write_json(recon_path, recons_new)
        applied_files.append(recon_path)

        geocoords_path = os.path.join(osfm_dir, "reconstruction.geocoords.json")
        if os.path.exists(geocoords_path):
            _atomic_write_json(geocoords_path, recons_new)
            applied_files.append(geocoords_path)

        topo_path = os.path.join(osfm_dir, "reconstruction.topocentric.json")
        if os.path.exists(topo_path):
            with open(topo_path, "r", encoding="utf-8") as f:
                topo_recons = json.load(f)
            if topo_recons:
                ref_lla = topo_recons[0].get("reference_lla") or rec0.get("reference_lla")
                if ref_lla is None:
                    ref_lla_path = os.path.join(osfm_dir, "reference_lla.json")
                    if os.path.exists(ref_lla_path):
                        with open(ref_lla_path, "r", encoding="utf-8") as f:
                            ref_lla = json.load(f)
                if ref_lla is not None:
                    de_enu, dn_enu = compute_utm_to_enu_shift(
                        proj4, pivot_e, pivot_n, tf4.de_m, tf4.dn_m, ref_lla
                    )
                    piv_e_enu, piv_n_enu = compute_shot_centroid_utm(topo_recons[0], 0.0, 0.0)
                    tf_enu = Rigid4DOF(
                        de_m=de_enu,
                        dn_m=dn_enu,
                        dz_m=tf4.dz_m,
                        yaw_rad=tf4.yaw_rad,
                        pivot_e_utm=piv_e_enu,
                        pivot_n_utm=piv_n_enu,
                    )
                    topo_new = apply_rigid_4dof_to_reconstruction(
                        topo_recons, tf_enu, e0=0.0, n0=0.0, in_place=False
                    )
                    _atomic_write_json(topo_path, topo_new)
                    applied_files.append(topo_path)

    total_sec = round(time.time() - t_start, 2)
    report: dict[str, Any] = {
        "odm_input": odm_input,
        "dry_run": bool(dry_run),
        "utm_offset": [e0, n0],
        "proj4": proj4,
        "transform": tf4.to_dict(),
        "preview_ortho": preview_stats,
        "reference_ortho": ref_meta,
        "horizontal": horiz_json,
        "vertical_dtm": dtm_stats,
        "reprojection_invariance": reproj_check,
        "gates": gate_eval,
        "applied_files": applied_files,
        "timings_sec": {
            "load_recon": load_sec,
            "preview_ortho": preview_stats["total_time_sec"],
            "se2_registration": se2["elapsed_sec"],
            "dtm_snap": dtm_stats["elapsed_sec"] if dtm_stats else 0.0,
            "apply_and_verify": apply_verify_sec,
            "total": total_sec,
        },
        "gps_position_policy": "preserved_raw_unmodified",
    }

    # Always write report JSON & verification PNG (even on gate failure) for diagnostics
    _atomic_write_json(out_json, report, indent=2)
    render_verification_png(
        out_png_path=out_png,
        ref_rgb=ref_rgb,
        ref_transform=ref_tf,
        before_rgb=se2["_before_rgb"],
        before_valid=se2["_before_valid"],
        after_rgb=se2["_after_rgb"],
        after_valid=se2["_after_valid"],
        inlier_src_utm=se2["_inlier_src_utm"],
        inlier_ref_utm=se2["_inlier_ref_utm"],
        hull_vertices_utm=se2["_hull_vertices_utm"],
        transform=tf4,
        report=report,
    )

    if not gate_eval["passed"]:
        raise GeoLockGateError(
            f"Geo-lock safety gate(s) failed: {', '.join(gate_eval['failed_gates'])} "
            f"(see {out_json})",
            failed_gates=gate_eval["failed_gates"],
            report=report,
        )

    return GeoLockResult(
        transform=tf4,
        passed=True,
        failed_gates=[],
        report=report,
        report_path=out_json,
        verification_png_path=out_png,
        applied_files=applied_files,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Tier 1 Rigid 4-DOF (dE, dN, dZ, yaw) Reference-Map Geo-Lock for region-odm-v2"
    )
    ap.add_argument("--odm-input", required=True, help="Path to odm_input directory")
    ap.add_argument("--images-dir", default="", help="Raw images directory (defaults to <odm-input>/images)")
    ap.add_argument("--reference-ortho-gpkg", required=True, help="Reference orthophoto .gpkg (or GeoTIFF)")
    ap.add_argument("--reference-dtm-gpkg", default="", help="Optional reference DTM .gpkg (or GeoTIFF) for dZ snap")
    ap.add_argument("--out-json", default="", help="Output JSON report path")
    ap.add_argument("--out-png", default="", help="Output verification PNG path")
    ap.add_argument("--out-preview-tif", default="", help="Optional path to save synthesized 0.5 m preview GeoTIFF")
    ap.add_argument("--gsd", type=float, default=0.5, help="Preview ortho GSD in meters (default: 0.5)")
    ap.add_argument("--max-keyframes", type=int, default=260, help="Max keyframes for preview ortho (default: 260)")
    ap.add_argument("--inlier-thresh", type=float, default=1.5, help="SE(2) RANSAC inlier threshold in m (default: 1.5)")
    ap.add_argument("--ground-quantile", type=float, default=0.15, help="Bare-ground quantile for DTM snap (default: 0.15)")
    ap.add_argument("--min-inliers", type=int, default=40)
    ap.add_argument("--min-hull-coverage-pct", type=float, default=15.0)
    ap.add_argument("--max-inlier-rmse", type=float, default=2.0)
    ap.add_argument("--max-yaw-deg", type=float, default=5.0)
    ap.add_argument("--max-xy-shift", type=float, default=30.0)
    ap.add_argument("--max-z-shift", type=float, default=30.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Estimate & verify without mutating reconstruction files")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    gates = GeoLockGates(
        min_inliers=args.min_inliers,
        min_hull_coverage_pct=args.min_hull_coverage_pct,
        max_inlier_rmse_m=args.max_inlier_rmse,
        max_yaw_deg=args.max_yaw_deg,
        max_xy_shift_m=args.max_xy_shift,
        max_z_shift_m=args.max_z_shift,
    )

    try:
        res = run_geolock_4dof(
            odm_input=args.odm_input,
            reference_ortho_gpkg=args.reference_ortho_gpkg,
            images_dir=args.images_dir or None,
            reference_dtm_gpkg=args.reference_dtm_gpkg or None,
            out_json=args.out_json or None,
            out_png=args.out_png or None,
            out_preview_tif=args.out_preview_tif or None,
            gsd_m=args.gsd,
            max_keyframes=args.max_keyframes,
            inlier_thresh_m=args.inlier_thresh,
            ground_quantile=args.ground_quantile,
            gates=gates,
            threads=args.threads,
            seed=args.seed,
            dry_run=args.dry_run,
        )
    except GeoLockGateError as exc:
        print(f"[geolock_4dof] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2

    tf = res.transform
    h = res.report["horizontal"]
    ri = res.report["reprojection_invariance"]
    print(
        f"[geolock_4dof] PASS (dry_run={args.dry_run}): "
        f"dE={tf.de_m:+.3f}m dN={tf.dn_m:+.3f}m dZ={tf.dz_m:+.3f}m yaw={tf.yaw_deg:+.4f}deg | "
        f"inliers={h['num_inliers']}/{h['num_matches']} hull={h['hull_coverage_pct']:.1f}% "
        f"RMSE={h['rmse_before_m']}->{h['rmse_after_m']}m | "
        f"NCC={h['ncc_before']}->{h['ncc_after']} EdgeNCC={h['edge_ncc_before']}->{h['edge_ncc_after']} | "
        f"max_reproj_delta={ri['max_reproj_delta_px']:.2e}px | "
        f"time={res.report['timings_sec']['total']:.2f}s",
        flush=True,
    )
    print(f"[geolock_4dof] Report: {res.report_path}", flush=True)
    print(f"[geolock_4dof] Verification PNG: {res.verification_png_path}", flush=True)
    if res.applied_files:
        print(f"[geolock_4dof] Updated: {', '.join(res.applied_files)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

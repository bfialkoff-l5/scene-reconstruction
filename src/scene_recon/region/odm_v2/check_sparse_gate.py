#!/usr/bin/env python3
"""
Site-agnostic Stage-1 Sparse Gate Verification for Repaired ODM v2.
Evaluates:
  - Registered shots / total images & component count
  - Camera physical orientations (sky-pointing pitch < 0 deg, upside-down up_z < 0,
    and severe roll |roll| > 45 deg)
  - Unphysical sky 3D points above `local_cam_z - 5.0 m` (IDW of k=5 nearest cameras)
  - Reprojection error med/p90/p95 & negative depths
  - Cross-flight tracks & pairwise flight connectivity matrix
  - Converged Brown camera intrinsics vs lab seed (and optional baseline recon)
  - Per-flight Z vs raw GPS altitude (including per-flight `dZ_std` blowup check),
    inter-flight Z agreement (overlap & global), and radial dome.

Runs inside `opendronemap/odm:3.6.1-gpu` so binary OpenSfM tracks_manager loads natively.
Pure-Python evaluation helpers are importable outside Docker for unit testing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any, Mapping

import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:
    _cKDTree = None

try:
    from opensfm.dataset import DataSet
except ImportError:  # Allows importing pure-Python helpers outside Docker
    DataSet = None  # type: ignore[assignment]


def rodrigues(rvec):
    rvec = np.asarray(rvec, dtype=np.float64)
    theta = np.linalg.norm(rvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rvec / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def parse_flight(name: str) -> str:
    base = os.path.basename(name)
    m = re.search(r"([a-zA-Z]+)_(\d+)__", base)
    if m:
        return f"F{m.group(2)}"
    if "__" in base:
        return base.split("__")[0]
    parts = base.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else "F0"


def project_brown_px(cam, X_cam):
    x = X_cam[:, 0] / X_cam[:, 2]
    y = X_cam[:, 1] / X_cam[:, 2]
    r2 = x * x + y * y
    radial = 1.0 + cam["k1"] * r2 + cam["k2"] * (r2 ** 2) + cam["k3"] * (r2 ** 3)
    xd = x * radial + 2.0 * cam["p1"] * x * y + cam["p2"] * (r2 + 2.0 * x * x)
    yd = y * radial + cam["p1"] * (r2 + 2.0 * y * y) + cam["p2"] * x * y
    xn = cam["focal_x"] * xd + cam["c_x"]
    yn = cam["focal_y"] * yd + cam["c_y"]
    scale = max(cam["width"], cam["height"])
    u = xn * scale + (cam["width"] - 1.0) * 0.5
    v = yn * scale + (cam["height"] - 1.0) * 0.5
    return u, v


def cam_to_px_dict(cam: dict) -> dict:
    w, h = int(cam["width"]), int(cam["height"])
    scale = float(max(w, h))
    return {
        "width": w,
        "height": h,
        "fx_px": round(float(cam["focal_x"]) * scale, 3),
        "fy_px": round(float(cam["focal_y"]) * scale, 3),
        "cx_px": round(float(cam["c_x"]) * scale + (w - 1.0) * 0.5, 3),
        "cy_px": round(float(cam["c_y"]) * scale + (h - 1.0) * 0.5, 3),
        "focal_x": float(cam["focal_x"]),
        "focal_y": float(cam["focal_y"]),
        "c_x": float(cam["c_x"]),
        "c_y": float(cam["c_y"]),
        "k1": float(cam["k1"]),
        "k2": float(cam["k2"]),
        "k3": float(cam["k3"]),
        "p1": float(cam["p1"]),
        "p2": float(cam["p2"]),
    }


def load_geo_txt(geo_txt_path: str) -> dict:
    gps = {}
    with open(geo_txt_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) >= 4:
            gps[parts[0]] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
    return gps


def load_utm_offset(coords_txt_path: str):
    with open(coords_txt_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    e0, n0 = [float(x) for x in lines[1].split()[:2]]
    return e0, n0


def compute_local_cam_z(
    cam_xyz: np.ndarray,
    pts_xy: np.ndarray,
    *,
    k: int = 5,
) -> np.ndarray:
    """Estimate local camera Z at each 2D point via IDW over the `k` nearest cameras in XY."""
    cam_xyz = np.asarray(cam_xyz, dtype=np.float64)
    pts_xy = np.asarray(pts_xy, dtype=np.float64)
    n_pts = len(pts_xy)
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64)
    if len(cam_xyz) == 0:
        return np.full((n_pts,), np.inf, dtype=np.float64)
    k_eff = min(max(1, int(k)), len(cam_xyz))
    if k_eff == 1:
        if _cKDTree is not None:
            _, idx = _cKDTree(cam_xyz[:, :2]).query(pts_xy, k=1)
            return cam_xyz[idx, 2]
        out = np.empty((n_pts,), dtype=np.float64)
        cam_xy = cam_xyz[:, :2]
        for start in range(0, n_pts, 50000):
            chunk = pts_xy[start : start + 50000]
            d2 = np.sum((chunk[:, None, :] - cam_xy[None, :, :]) ** 2, axis=2)
            out[start : start + len(chunk)] = cam_xyz[np.argmin(d2, axis=1), 2]
        return out

    if _cKDTree is not None:
        dists, idxs = _cKDTree(cam_xyz[:, :2]).query(pts_xy, k=k_eff)
        w = 1.0 / np.maximum(dists, 1.0)
        return np.sum(w * cam_xyz[idxs, 2], axis=1) / np.sum(w, axis=1)

    out = np.empty((n_pts,), dtype=np.float64)
    cam_xy = cam_xyz[:, :2]
    for start in range(0, n_pts, 10000):
        chunk = pts_xy[start : start + 10000]
        d = np.sqrt(np.sum((chunk[:, None, :] - cam_xy[None, :, :]) ** 2, axis=2))
        part = np.argpartition(d, k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(len(chunk))[:, None]
        d_k = d[rows, part]
        z_k = cam_xyz[part, 2]
        w = 1.0 / np.maximum(d_k, 1.0)
        out[start : start + len(chunk)] = np.sum(w * z_k, axis=1) / np.sum(w, axis=1)
    return out


def evaluate_camera_orientations(
    shot_R: Mapping[str, np.ndarray],
    *,
    severe_roll_deg: float = 45.0,
) -> dict[str, Any]:
    """Evaluate camera pitch, upside-down orientation, and horizon roll across shots.

    OpenSfM convention (`X_cam = R @ X_world + t`, ENU world frame with +Z up):
      - Forward optical axis (+Z_cam) in world is `R[2, :]`; world Z is `R[2, 2]`.
        Pitch downward from horizon = `asin(-R[2, 2])`; sky-pointing iff `R[2, 2] > 0` (`pitch < 0`).
      - Image-up axis (-Y_cam) in world is `-R[1, :]`; world Z is `up_z = -R[1, 2]`.
        Inverted (upside-down) iff `up_z < 0` (`R[1, 2] > 0`).
      - Horizon roll = `atan2(R[0, 2], -R[1, 2])` (evaluated when not pure nadir).
    """
    n_shots = len(shot_R)
    if n_shots == 0:
        return {
            "n_shots": 0,
            "n_sky_pointing_shots": 0,
            "n_inverted_shots": 0,
            "n_severe_roll_shots": 0,
            "severe_roll_pct": 0.0,
            "pitch_deg_min": None,
            "pitch_deg_med": None,
            "pitch_deg_max": None,
            "roll_deg_abs_p95": None,
            "roll_deg_abs_max": None,
        }

    n_sky = 0
    n_inv = 0
    n_sev_roll = 0
    pitches: list[float] = []
    abs_rolls: list[float] = []
    for R in shot_R.values():
        r02 = float(R[0, 2])
        r12 = float(R[1, 2])
        r22 = float(R[2, 2])
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r22))))
        pitches.append(pitch)
        if r22 > 0.0:
            n_sky += 1
        up_z = -r12
        if up_z < 0.0:
            n_inv += 1
        horiz_norm = math.hypot(r02, up_z)
        if horiz_norm >= 0.15:
            roll = abs(math.degrees(math.atan2(r02, up_z)))
            abs_rolls.append(roll)
            if roll > severe_roll_deg:
                n_sev_roll += 1

    return {
        "n_shots": n_shots,
        "n_sky_pointing_shots": n_sky,
        "n_inverted_shots": n_inv,
        "n_severe_roll_shots": n_sev_roll,
        "severe_roll_pct": round(100.0 * n_sev_roll / max(1, n_shots), 4),
        "pitch_deg_min": round(float(min(pitches)), 2),
        "pitch_deg_med": round(float(np.median(pitches)), 2),
        "pitch_deg_max": round(float(max(pitches)), 2),
        "roll_deg_abs_p95": round(float(np.percentile(abs_rolls, 95)), 2) if abs_rolls else 0.0,
        "roll_deg_abs_max": round(float(max(abs_rolls)), 2) if abs_rolls else 0.0,
    }


def evaluate_sky_3d_points(
    cam_xyz: np.ndarray,
    pts_xyz: np.ndarray,
    *,
    margin_m: float = 5.0,
    k_nearest: int = 5,
) -> dict[str, Any]:
    """Count sparse 3D points lying above `local_cam_z - margin_m` (strictly unphysical sky points)."""
    pts_xyz = np.asarray(pts_xyz, dtype=np.float64)
    n_pts = len(pts_xyz)
    if n_pts == 0:
        return {
            "n_sky_3d_points": 0,
            "sky_3d_points_pct": 0.0,
            "margin_below_local_cam_z_m": float(margin_m),
            "k_nearest_cams": int(k_nearest),
        }
    finite = np.all(np.isfinite(pts_xyz), axis=1)
    local_cam_z = compute_local_cam_z(cam_xyz, pts_xyz[:, :2], k=k_nearest)
    sky_mask = (~finite) | (pts_xyz[:, 2] > (local_cam_z - margin_m))
    n_sky = int(np.sum(sky_mask))
    pct = 100.0 * n_sky / n_pts
    return {
        "n_sky_3d_points": n_sky,
        "sky_3d_points_pct": round(pct, 4),
        "margin_below_local_cam_z_m": float(margin_m),
        "k_nearest_cams": int(k_nearest),
    }


def evaluate_sparse_gate(
    *,
    registered_shots: int,
    orientations: Mapping[str, Any],
    sky_points: Mapping[str, Any],
    per_flight_gps: Mapping[str, Mapping[str, Any]],
    max_severe_roll_fraction: float = 0.005,
    max_sky_3d_points_pct: float = 0.1,
    max_flight_dz_std_m: float = 1.5,
    min_flight_shots_for_dz: int = 5,
    per_flight_dtm_z_spread_m: float | None = None,
    max_per_flight_dtm_z_spread_m: float = 1.5,
    intrinsics_pp_drift_px: float | None = None,
    max_intrinsics_pp_drift_px: float = 30.0,
    max_abs_tangential: float | None = None,
    max_allowed_tangential: float = 0.003,
) -> dict[str, Any]:
    """Evaluate hard Stage-1 sparse reconstruction safety gates."""
    failed: list[str] = []

    n_sky = int(orientations.get("n_sky_pointing_shots", 0))
    n_inv = int(orientations.get("n_inverted_shots", 0))
    n_sev_roll = int(orientations.get("n_severe_roll_shots", 0))
    roll_frac = n_sev_roll / max(1, int(registered_shots))

    if n_sky > 0:
        failed.append(f"n_sky_pointing_shots ({n_sky} > 0)")
    if n_inv > 0:
        failed.append(f"n_inverted_shots ({n_inv} > 0)")
    if roll_frac > max_severe_roll_fraction:
        failed.append(
            f"severe_roll_fraction ({n_sev_roll}/{registered_shots} = {100.0 * roll_frac:.3f}% "
            f"> {100.0 * max_severe_roll_fraction:.2f}%)"
        )

    sky_pct = float(sky_points.get("sky_3d_points_pct", 0.0))
    n_sky_pts = int(sky_points.get("n_sky_3d_points", 0))
    if sky_pct > max_sky_3d_points_pct:
        failed.append(
            f"sky_3d_points_pct ({n_sky_pts:,} pts = {sky_pct:.4f}% > {max_sky_3d_points_pct:.3f}%)"
        )

    eligible_flights = [
        (fl, float(st["dZ_std"]))
        for fl, st in sorted(per_flight_gps.items())
        if int(st.get("n", 0)) >= min_flight_shots_for_dz and "dZ_std" in st
    ]
    if not eligible_flights:
        eligible_flights = [
            (fl, float(st["dZ_std"]))
            for fl, st in sorted(per_flight_gps.items())
            if "dZ_std" in st
        ]

    max_fl_dz_std = round(max(v for _, v in eligible_flights), 3) if eligible_flights else 0.0
    med_fl_dz_std = (
        round(float(np.median([v for _, v in eligible_flights])), 3) if eligible_flights else 0.0
    )
    flagged_dz_flights = [fl for fl, v in eligible_flights if v > max_flight_dz_std_m]
    if max_fl_dz_std > max_flight_dz_std_m:
        failed.append(
            f"max_flight_dZ_std ({max_fl_dz_std:.3f}m > {max_flight_dz_std_m:.2f}m; "
            f"flights={flagged_dz_flights})"
        )

    if per_flight_dtm_z_spread_m is not None and float(per_flight_dtm_z_spread_m) > float(max_per_flight_dtm_z_spread_m):
        failed.append(
            f"per_flight_dtm_z_spread_m ({float(per_flight_dtm_z_spread_m):.3f}m > {max_per_flight_dtm_z_spread_m:.2f}m)"
        )
    if intrinsics_pp_drift_px is not None and float(intrinsics_pp_drift_px) > float(max_intrinsics_pp_drift_px):
        failed.append(
            f"intrinsics_pp_drift_px ({float(intrinsics_pp_drift_px):.2f}px > {max_intrinsics_pp_drift_px:.1f}px)"
        )
    if max_abs_tangential is not None and float(max_abs_tangential) > float(max_allowed_tangential):
        failed.append(
            f"max_abs_tangential ({float(max_abs_tangential):.5f} > {max_allowed_tangential:.4f})"
        )

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "metrics": {
            "n_sky_pointing_shots": n_sky,
            "n_inverted_shots": n_inv,
            "n_severe_roll_shots": n_sev_roll,
            "severe_roll_fraction": round(roll_frac, 6),
            "n_sky_3d_points": n_sky_pts,
            "sky_3d_points_pct": sky_pct,
            "max_flight_dZ_std": max_fl_dz_std,
            "median_flight_dZ_std": med_fl_dz_std,
            "flagged_dZ_std_flights": flagged_dz_flights,
            "per_flight_dtm_z_spread_m": round(float(per_flight_dtm_z_spread_m), 3) if per_flight_dtm_z_spread_m is not None else None,
            "intrinsics_pp_drift_px": round(float(intrinsics_pp_drift_px), 3) if intrinsics_pp_drift_px is not None else None,
            "max_abs_tangential": round(float(max_abs_tangential), 6) if max_abs_tangential is not None else None,
        },
        "thresholds": {
            "max_sky_pointing_shots": 0,
            "max_inverted_shots": 0,
            "max_severe_roll_fraction": float(max_severe_roll_fraction),
            "max_sky_3d_points_pct": float(max_sky_3d_points_pct),
            "max_flight_dZ_std_m": float(max_flight_dz_std_m),
            "max_per_flight_dtm_z_spread_m": float(max_per_flight_dtm_z_spread_m),
            "max_intrinsics_pp_drift_px": float(max_intrinsics_pp_drift_px),
            "max_allowed_tangential": float(max_allowed_tangential),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odm-input", default="/datasets/odm_input")
    ap.add_argument("--lab-cameras", default="/datasets/cameras.lab_seed.json")
    ap.add_argument("--out-json", default="/datasets/stage1_sparse_gate.json")
    ap.add_argument("--baseline-recon", default="", help="Optional baseline reconstruction.json for camera comparison")
    ap.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit non-zero if any hard sparse gate fails (default: True; use --no-strict for audit-only)",
    )
    ap.add_argument("--max-severe-roll-fraction", type=float, default=0.005)
    ap.add_argument("--max-sky-3d-points-pct", type=float, default=0.1)
    ap.add_argument("--max-flight-dz-std", type=float, default=1.5)
    args = ap.parse_args()

    odm_input = os.path.abspath(args.odm_input)
    osfm_dir = os.path.join(odm_input, "opensfm")
    recon_path = os.path.join(osfm_dir, "reconstruction.json")
    geo_path = os.path.join(odm_input, "geo.txt")
    coords_path = os.path.join(odm_input, "odm_georeferencing", "coords.txt")

    e0, n0 = load_utm_offset(coords_path)
    with open(os.path.join(odm_input, "images.json"), "r") as f:
        total_images = len(json.load(f))
    with open(recon_path, "r") as f:
        recons = json.load(f)

    if os.path.exists(geo_path):
        gps_map = load_geo_txt(geo_path)
    else:
        gps_map = {}
        for nm, s in recons[0].get("shots", {}).items():
            gp = s.get("gps_position")
            if gp is not None and len(gp) >= 3:
                gps_map[nm] = np.array([float(gp[0]) + e0, float(gp[1]) + n0, float(gp[2])], dtype=np.float64)
        print(f"Note: {geo_path} not found; loaded {len(gps_map)} GPS priors from reconstruction shot metadata.")

    print(f"Loaded {len(recons)} sub-reconstruction(s) from {recon_path} (UTM offset E0={e0}, N0={n0}):")
    for i, r in enumerate(recons):
        print(f"  sub-recon[{i}]: {len(r.get('shots', {}))} shots, {len(r.get('points', {})):,} points")

    rec = recons[0]
    shots = rec["shots"]
    points = rec["points"]
    cams = rec["cameras"]
    cid = next(iter(cams.keys()))
    cam = cams[cid]
    scale = float(max(cam["width"], cam["height"]))

    # Camera comparison vs lab seed (+ optional baseline)
    cam_conv_px = cam_to_px_dict(cam)
    cam_lab_px = None
    cam_delta_vs_lab = None
    if args.lab_cameras and os.path.exists(args.lab_cameras):
        lab_cams = json.load(open(args.lab_cameras))
        lab_c = lab_cams.get(cid, next(iter(lab_cams.values())))
        cam_lab_px = cam_to_px_dict(lab_c)
        cam_delta_vs_lab = {
            "dfx_px": round(cam_conv_px["fx_px"] - cam_lab_px["fx_px"], 3),
            "dfx_pct": round(100.0 * (cam_conv_px["fx_px"] - cam_lab_px["fx_px"]) / cam_lab_px["fx_px"], 3),
            "dfy_px": round(cam_conv_px["fy_px"] - cam_lab_px["fy_px"], 3),
            "dcx_px": round(cam_conv_px["cx_px"] - cam_lab_px["cx_px"], 3),
            "dcy_px": round(cam_conv_px["cy_px"] - cam_lab_px["cy_px"], 3),
        }

    cam_base_px = None
    if args.baseline_recon and os.path.exists(args.baseline_recon):
        brec = json.load(open(args.baseline_recon))[0]
        bc = next(iter(brec["cameras"].values()))
        cam_base_px = cam_to_px_dict(bc)

    print(f"\n[Gate 1] Camera Intrinsics ({cid}):")
    if cam_lab_px:
        print(f"  Lab seed  : fx={cam_lab_px['fx_px']:.2f} fy={cam_lab_px['fy_px']:.2f} cx={cam_lab_px['cx_px']:.2f} cy={cam_lab_px['cy_px']:.2f} k1={cam_lab_px['k1']:.5f} k2={cam_lab_px['k2']:.5f} k3={cam_lab_px['k3']:.5f} p1={cam_lab_px['p1']:.5f} p2={cam_lab_px['p2']:.5f}")
    if cam_base_px:
        print(f"  Baseline  : fx={cam_base_px['fx_px']:.2f} fy={cam_base_px['fy_px']:.2f} cx={cam_base_px['cx_px']:.2f} cy={cam_base_px['cy_px']:.2f} k1={cam_base_px['k1']:.5f} k2={cam_base_px['k2']:.5f} k3={cam_base_px['k3']:.5f} p1={cam_base_px['p1']:.5f} p2={cam_base_px['p2']:.5f}")
    print(f"  Repaired  : fx={cam_conv_px['fx_px']:.2f} fy={cam_conv_px['fy_px']:.2f} cx={cam_conv_px['cx_px']:.2f} cy={cam_conv_px['cy_px']:.2f} k1={cam_conv_px['k1']:.5f} k2={cam_conv_px['k2']:.5f} k3={cam_conv_px['k3']:.5f} p1={cam_conv_px['p1']:.5f} p2={cam_conv_px['p2']:.5f}")
    if cam_delta_vs_lab:
        print(f"  Delta vs Lab: dfx={cam_delta_vs_lab['dfx_px']:+.2f}px ({cam_delta_vs_lab['dfx_pct']:+.2f}%), dcx={cam_delta_vs_lab['dcx_px']:+.2f}px, dcy={cam_delta_vs_lab['dcy_px']:+.2f}px")

    # Shot poses in UTM (and local-offset frame matching `points` coordinates)
    shot_R, shot_t, shot_C, shot_C_local = {}, {}, {}, {}
    fl_counts = {}
    for name, s in shots.items():
        R = rodrigues(s["rotation"])
        t = np.asarray(s["translation"], dtype=np.float64)
        C = -R.T @ t
        shot_R[name] = R
        shot_t[name] = t
        shot_C_local[name] = C
        shot_C[name] = np.array([C[0] + e0, C[1] + n0, C[2]], dtype=np.float64)
        fl = parse_flight(name)
        fl_counts[fl] = fl_counts.get(fl, 0) + 1

    print(f"\n[Gate 2] Registration: {len(shots)} / {total_images} shots ({100.0 * len(shots) / max(1, total_images):.2f}%), {len(recons)} component(s), {len(points):,} 3D pts")
    print(f"         Per-flight: {dict(sorted(fl_counts.items()))}")

    # Physical camera orientation & sky 3D point gates
    orientations = evaluate_camera_orientations(shot_R)
    cam_xyz_local = (
        np.asarray(list(shot_C_local.values()), dtype=np.float64)
        if shot_C_local
        else np.zeros((0, 3), dtype=np.float64)
    )
    pts_xyz_local = (
        np.asarray([p["coordinates"] for p in points.values()], dtype=np.float64)
        if points
        else np.zeros((0, 3), dtype=np.float64)
    )
    sky_points = evaluate_sky_3d_points(cam_xyz_local, pts_xyz_local, margin_m=5.0, k_nearest=5)
    print(
        f"[Gate 2b] Orientations: sky_pointing={orientations['n_sky_pointing_shots']}, "
        f"inverted={orientations['n_inverted_shots']}, "
        f"severe_roll(|roll|>45deg)={orientations['n_severe_roll_shots']} ({orientations['severe_roll_pct']:.3f}%) | "
        f"pitch=[{orientations['pitch_deg_min']}, med={orientations['pitch_deg_med']}, {orientations['pitch_deg_max']}]deg | "
        f"sky_3d_pts(>local_cam_z-5m)={sky_points['n_sky_3d_points']:,} ({sky_points['sky_3d_points_pct']:.4f}%)"
    )

    # Load binary tracks & compute reprojection error + cross-flight connectivity
    data = DataSet(osfm_dir)
    tm = data.load_tracks_manager()
    pt_coords = {pid: np.asarray(p["coordinates"], dtype=np.float64) for pid, p in points.items()}

    track_flights = {}
    reproj_errs = []
    neg_depth = 0
    for im in shots:
        fl = parse_flight(im)
        try:
            obs_dict = tm.get_shot_observations(im)
        except RuntimeError:
            continue
        tids = []
        uv_obs = []
        for tid, obs in obs_dict.items():
            if tid not in pt_coords:
                continue
            s = track_flights.get(tid)
            if s is None:
                s = set()
                track_flights[tid] = s
            s.add(fl)
            tids.append(tid)
            pt2 = obs.point
            uv_obs.append((pt2[0] * scale + (cam["width"] - 1.0) * 0.5,
                           pt2[1] * scale + (cam["height"] - 1.0) * 0.5))
        if not tids:
            continue
        R, t = shot_R[im], shot_t[im]
        X_w = np.array([pt_coords[tid] for tid in tids], dtype=np.float64)
        X_c = (X_w @ R.T) + t
        pos = X_c[:, 2] > 1e-6
        neg_depth += int(np.sum(~pos))
        if np.any(pos):
            u_p, v_p = project_brown_px(cam, X_c[pos])
            uv = np.asarray(uv_obs, dtype=np.float64)[pos]
            reproj_errs.append(np.hypot(u_p - uv[:, 0], v_p - uv[:, 1]))

    reproj_errs = np.concatenate(reproj_errs) if reproj_errs else np.array([np.nan])
    reproj_med = float(np.median(reproj_errs))
    reproj_p90 = float(np.percentile(reproj_errs, 90))
    reproj_p95 = float(np.percentile(reproj_errs, 95))
    print(f"[Gate 3] Reprojection error (n={len(reproj_errs):,}, neg_depth={neg_depth}): med={reproj_med:.3f}px, p90={reproj_p90:.3f}px, p95={reproj_p95:.3f}px")

    flights = sorted(fl_counts.keys())
    total_xf = sum(1 for s in track_flights.values() if len(s) > 1)
    per_flight_xf = {fl: sum(1 for s in track_flights.values() if fl in s and len(s) > 1) for fl in flights}
    xf_matrix = {f1: {f2: 0 for f2 in flights} for f1 in flights}
    for s in track_flights.values():
        fls = sorted(s)
        for i in range(len(fls)):
            for j in range(i, len(fls)):
                xf_matrix[fls[i]][fls[j]] += 1
                if i != j:
                    xf_matrix[fls[j]][fls[i]] += 1

    print(f"[Gate 4] Cross-flight tracks: {total_xf:,} / {len(track_flights):,} ({100.0 * total_xf / max(1, len(track_flights)):.1f}%)")
    print(f"         Per-flight cross-flight tracks: {per_flight_xf}")
    print("         Pairwise shared tracks matrix:")
    for f1 in flights:
        print(f"           {f1}: {xf_matrix[f1]}")

    # Gate 5: Pose residuals vs raw GPS + inter-flight Z agreement + radial dome
    names_gps = [nm for nm in shots if nm in gps_map]
    C_rec = np.array([shot_C[nm] for nm in names_gps], dtype=np.float64)
    C_gps = np.array([gps_map[nm] for nm in names_gps], dtype=np.float64)
    fl_arr = np.array([parse_flight(nm) for nm in names_gps])
    d_gps = C_rec - C_gps  # (dE, dN, dZ)
    dxy = np.hypot(d_gps[:, 0], d_gps[:, 1])

    per_flight_gps = {}
    fl_dz_meds = []
    print("\n[Gate 5] Camera Centers vs Raw GPS (Recon - GPS):")
    for fl in flights:
        m = fl_arr == fl
        if not np.any(m):
            continue
        D = d_gps[m]
        xy = dxy[m]
        dz_med = float(np.median(D[:, 2]))
        fl_dz_meds.append(dz_med)
        st = {
            "n": int(m.sum()),
            "dE_med": round(float(np.median(D[:, 0])), 3),
            "dN_med": round(float(np.median(D[:, 1])), 3),
            "dXY_med": round(float(np.median(xy)), 3),
            "dXY_p90": round(float(np.percentile(xy, 90)), 3),
            "dZ_med": round(dz_med, 3),
            "dZ_iqr": round(float(np.percentile(D[:, 2], 75) - np.percentile(D[:, 2], 25)), 3),
            "dZ_std": round(float(np.std(D[:, 2])), 3),
        }
        per_flight_gps[fl] = st
        print(
            f"  {fl} (n={st['n']:3d}): dE={st['dE_med']:+6.2f}m dN={st['dN_med']:+6.2f}m "
            f"dXY_med={st['dXY_med']:5.2f}m (p90={st['dXY_p90']:5.2f}m) | "
            f"dZ_med={st['dZ_med']:+6.2f}m (iqr={st['dZ_iqr']:.2f}m, std={st['dZ_std']:.2f}m)"
        )

    inter_flight_dz_spread = round(float(max(fl_dz_meds) - min(fl_dz_meds)), 3) if fl_dz_meds else None

    # Radial dome across all shots relative to GPS
    ctr_xy = np.median(C_gps[:, :2], axis=0)
    rad = np.hypot(C_gps[:, 0] - ctr_xy[0], C_gps[:, 1] - ctr_xy[1])
    q25, q75 = np.percentile(rad, [25, 75])
    dome_vs_gps = float(np.median(d_gps[rad <= q25, 2]) - np.median(d_gps[rad >= q75, 2]))

    # Overall GPS residual stats
    overall_gps = {
        "n": len(names_gps),
        "dE_med": round(float(np.median(d_gps[:, 0])), 3),
        "dN_med": round(float(np.median(d_gps[:, 1])), 3),
        "dXY_med": round(float(np.median(dxy)), 3),
        "dXY_p90": round(float(np.percentile(dxy, 90)), 3),
        "dZ_med": round(float(np.median(d_gps[:, 2])), 3),
        "dZ_std": round(float(np.std(d_gps[:, 2])), 3),
        "inter_flight_dZ_med_range_m": inter_flight_dz_spread,
        "radial_dome_vs_gps_m": round(dome_vs_gps, 3),
        "radial_q25_m": round(float(q25), 1),
        "radial_q75_m": round(float(q75), 1),
    }
    print(
        f"  OVERALL (n={overall_gps['n']}): dXY_med={overall_gps['dXY_med']:.2f}m (p90={overall_gps['dXY_p90']:.2f}m), "
        f"dZ_med={overall_gps['dZ_med']:+.2f}m (std={overall_gps['dZ_std']:.2f}m) | "
        f"inter-flight dZ range={inter_flight_dz_spread:.3f}m | "
        f"radial dome (<=Q25[{q25:.0f}m] - >=Q75[{q75:.0f}m]) = {dome_vs_gps:+.3f}m"
    )

    # Compute intrinsics drift vs precal seed (preferred, since lab_seed can be offset 40-70 px from true sensor center)
    precal_cam_path = os.path.join(os.path.dirname(os.path.abspath(args.odm_input)), "cameras.precal.json")
    pp_drift_px = None
    pp_ref_source = None
    if os.path.isfile(precal_cam_path):
        try:
            with open(precal_cam_path, "r") as pf:
                precal_cams = json.load(pf)
            if cid in precal_cams:
                precal_px = cam_to_px_dict(precal_cams[cid])
                pp_drift_px = float(max(abs(cam_conv_px["cx_px"] - precal_px["cx_px"]), abs(cam_conv_px["cy_px"] - precal_px["cy_px"])))
                pp_ref_source = "precal"
        except Exception:
            pass
    if pp_drift_px is None:
        cx0 = (float(cam["width"]) - 1.0) * 0.5
        cy0 = (float(cam["height"]) - 1.0) * 0.5
        pp_drift_px = float(max(abs(cam_conv_px["cx_px"] - cx0), abs(cam_conv_px["cy_px"] - cy0)))
        pp_ref_source = "sensor_center"
    max_abs_p = float(max(abs(cam_conv_px.get("p1", 0.0)), abs(cam_conv_px.get("p2", 0.0))))

    gate_result = evaluate_sparse_gate(
        registered_shots=len(shots),
        orientations=orientations,
        sky_points=sky_points,
        per_flight_gps=per_flight_gps,
        max_severe_roll_fraction=args.max_severe_roll_fraction,
        max_sky_3d_points_pct=args.max_sky_3d_points_pct,
        max_flight_dz_std_m=args.max_flight_dz_std,
        per_flight_dtm_z_spread_m=inter_flight_dz_spread,
        intrinsics_pp_drift_px=pp_drift_px,
        max_abs_tangential=max_abs_p,
    )
    gate_result["metrics"]["intrinsics_pp_ref"] = pp_ref_source
    overall_gps["max_flight_dZ_std"] = gate_result["metrics"]["max_flight_dZ_std"]
    overall_gps["median_flight_dZ_std"] = gate_result["metrics"]["median_flight_dZ_std"]
    overall_gps["flagged_dZ_std_flights"] = gate_result["metrics"]["flagged_dZ_std_flights"]

    out = {
        "num_reconstructions": len(recons),
        "registered_shots": len(shots),
        "total_images": total_images,
        "registration_pct": round(100.0 * len(shots) / max(1, total_images), 3),
        "num_3d_points": len(points),
        "utm_offset": [e0, n0],
        "per_flight_registered": dict(sorted(fl_counts.items())),
        "camera_id": cid,
        "camera_converged": cam_conv_px,
        "camera_lab_seed": cam_lab_px,
        "camera_delta_vs_lab": cam_delta_vs_lab,
        "camera_baseline": cam_base_px,
        "camera_orientations": orientations,
        "sky_3d_points": sky_points,
        "reprojection_px": {
            "n_obs": int(len(reproj_errs)),
            "neg_depth": neg_depth,
            "median": round(reproj_med, 4),
            "p90": round(reproj_p90, 4),
            "p95": round(reproj_p95, 4),
        },
        "cross_flight_tracks": {
            "total_tracks": len(track_flights),
            "total_cross_flight": total_xf,
            "cross_flight_pct": round(100.0 * total_xf / max(1, len(track_flights)), 2),
            "per_flight_cross_flight": per_flight_xf,
            "pairwise_matrix": xf_matrix,
        },
        "gps_residuals": {
            "overall": overall_gps,
            "per_flight": per_flight_gps,
        },
        "gate": gate_result,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Stage-1 sparse gate JSON to {args.out_json}")
    if gate_result["passed"]:
        print("[Stage-1 Sparse Gate] PASS")
    else:
        print(f"[Stage-1 Sparse Gate] FAIL: {'; '.join(gate_result['failed_checks'])}", file=sys.stderr)
        if args.strict:
            sys.exit(1)


if __name__ == "__main__":
    main()

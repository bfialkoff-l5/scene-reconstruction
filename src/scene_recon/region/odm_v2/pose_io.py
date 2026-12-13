#!/usr/bin/env python3
"""Exact OpenSfM <-> CameraPose conversions and calibrated camera artifact exporters.

Provides:
  - Lossless (< 1e-12) conversion between OpenSfM `(rot_vec, trans_vec)` world-to-camera
    poses (with optional UTM offset `(e0, n0, z0)`) and `scene_recon.geometry.extrinsics.CameraPose`
    (`easting, northing, alt_m, roll_rad, pitch_rad, yaw_rad`), including exact handling
    of the near-nadir / near-zenith degeneracy in `CameraPose.R_cam_to_enu()`.
  - Exact `(omega, phi, kappa)` degrees conversion matching `scene_recon.export`.
  - Exact OpenSfM Brown `(w-1)/2` pixel-center conversion to/from 4-row `intrinsicK.csv`
    compatible with `scene_recon.camera.load_intrinsic_k()`.
  - `export_calibrated_camera_artifacts(...)` writing:
      * `cameras.refined.json`
      * `intrinsicK.refined.csv`
      * `refined_extrinsics.csv`
      * `camera_calibration_report.json`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from scene_recon.geometry.extrinsics import CameraPose


# ---------------------------------------------------------------------------
# Exact SO(3) Rodrigues helpers (pure float64, accurate to ~1e-15 everywhere)
# ---------------------------------------------------------------------------
def rodrigues_to_matrix(rot_vec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert an axis-angle Rodrigues vector `(3,)` to a `(3, 3)` rotation matrix."""
    v = np.asarray(rot_vec, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(v, v))
    K = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    if theta2 < 1e-12:
        # Exact Taylor expansion: sin(t)/t = 1 - t^2/6 + t^4/120, (1-cos(t))/t^2 = 1/2 - t^2/24
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
        return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)

    theta = math.sqrt(theta2)
    a = math.sin(theta) / theta
    b = (1.0 - math.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert a `(3, 3)` proper rotation matrix to an axis-angle Rodrigues vector `(3,)`."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    # Skew-symmetric part: (R - R^T) / 2 = sin(theta) * [u]_x
    skew = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    sin_theta = 0.5 * float(np.linalg.norm(skew))
    cos_theta = 0.5 * (float(np.trace(R)) - 1.0)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    theta = math.atan2(sin_theta, cos_theta)

    if theta < 1e-7:
        # sin(t)/t = 1 - t^2/6 => t / (2 sin(t)) = 0.5 * (1 + t^2/6)
        scale = 0.5 * (1.0 + (theta * theta) / 6.0 + (7.0 * (theta**4)) / 360.0)
        return skew * scale

    if math.pi - theta < 1e-5:
        # Near pi: extract unit axis from (R + I) / 2 = u u^T (up to sign)
        B = 0.5 * (R + R.T) + np.eye(3, dtype=np.float64)
        # Pick the column of B with largest norm for numerical stability
        col_norms = np.linalg.norm(B, axis=0)
        idx = int(np.argmax(col_norms))
        if col_norms[idx] > 1e-12:
            axis = B[:, idx] / col_norms[idx]
        else:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # Disambiguate sign against skew when sin(theta) > 0
        if sin_theta > 1e-12 and float(np.dot(axis, skew)) < 0.0:
            axis = -axis
        return axis * theta

    return skew * (theta / (2.0 * sin_theta))


# ---------------------------------------------------------------------------
# Exact omega / phi / kappa (degrees) matching scene_recon.export
# ---------------------------------------------------------------------------
_RC_OPK = np.diag([1.0, -1.0, -1.0])


def opk_degrees_from_cam_to_enu(R_cam_to_enu: np.ndarray) -> tuple[float, float, float]:
    """Compute OpenSfM `(omega, phi, kappa)` in degrees from `R_cam_to_enu`.

    Matches `scene_recon.export._opk_degrees_from_cam_to_enu` and OpenSfM's
    `geometry.opk_from_rotation(R_world_to_cam)` identically.
    """
    r = np.asarray(R_cam_to_enu, dtype=np.float64).reshape(3, 3) @ _RC_OPK
    omega = math.atan2(-r[1, 2], r[2, 2])
    phi = math.asin(max(-1.0, min(1.0, float(r[0, 2]))))
    kappa = math.atan2(-r[0, 1], r[0, 0])
    return math.degrees(omega), math.degrees(phi), math.degrees(kappa)


def cam_to_enu_from_opk_degrees(
    omega_deg: float, phi_deg: float, kappa_deg: float
) -> np.ndarray:
    """Inverse of `opk_degrees_from_cam_to_enu`: `(omega, phi, kappa)` deg -> `R_cam_to_enu`."""
    ow = math.radians(float(omega_deg))
    ph = math.radians(float(phi_deg))
    ka = math.radians(float(kappa_deg))
    co, so = math.cos(ow), math.sin(ow)
    cp, sp = math.cos(ph), math.sin(ph)
    ck, sk = math.cos(ka), math.sin(ka)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, co, -so], [0.0, so, co]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[ck, -sk, 0.0], [sk, ck, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (Rx @ Ry @ Rz) @ _RC_OPK


# ---------------------------------------------------------------------------
# Exact OpenSfM <-> CameraPose conversions
# ---------------------------------------------------------------------------
def cam_to_enu_to_rpy(R_cam_to_enu: np.ndarray) -> tuple[float, float, float]:
    """Extract exact `(roll_rad, pitch_rad, yaw_rad)` from `R_cam_to_enu`.

    Exact inverse of `CameraPose.R_cam_to_enu()` (and `render_worker.camera_rotations`),
    including the near-nadir / near-zenith `||f x up|| < 1e-8` branch so that
    `CameraPose(..., roll, pitch, yaw).R_cam_to_enu()` reproduces `R_cam_to_enu`
    to `< 1e-14` everywhere on `SO(3)`.
    """
    R = np.asarray(R_cam_to_enu, dtype=np.float64).reshape(3, 3)
    right = R[:, 0]
    f = R[:, 2]
    f_norm = float(np.linalg.norm(f))
    if f_norm > 0.0:
        f = f / f_norm

    horiz = math.hypot(float(f[0]), float(f[1]))
    # Using atan2(f_z, horiz) preserves full 53-bit precision even near |pitch| = pi/2.
    pitch_rad = math.atan2(float(f[2]), horiz)

    if horiz >= 1e-8:
        yaw_rad = math.atan2(float(f[0]), float(f[1]))
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right0 = np.cross(f, up)
        right0 = right0 / float(np.linalg.norm(right0))
        down0 = np.cross(f, right0)
        down0 = down0 / float(np.linalg.norm(down0))
        roll_rad = math.atan2(float(np.dot(right, down0)), float(np.dot(right, right0)))
        return roll_rad, pitch_rad, yaw_rad

    # Near-nadir / near-zenith regime (||f x up|| = horiz < 1e-8):
    # CameraPose.R_cam_to_enu() uses azimuth = [sin(yaw), cos(yaw), 0] and
    # right0 = normalize(cross(f, azimuth)).
    if horiz > 1e-15:
        # Tiny non-zero horizontal tilt of f pins yaw uniquely.
        yaw_rad = math.atan2(float(f[0]), float(f[1]))
        azimuth = np.array([math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=np.float64)
        right0 = np.cross(f, azimuth)
        right0 = right0 / float(np.linalg.norm(right0))
        down0 = np.cross(f, right0)
        down0 = down0 / float(np.linalg.norm(down0))
        roll_rad = math.atan2(float(np.dot(right, down0)), float(np.dot(right, right0)))
        return roll_rad, pitch_rad, yaw_rad

    # Exact nadir (f = [0, 0, -1]) or exact zenith (f = [0, 0, +1]):
    # roll and yaw are collinear around vertical; fix roll = 0 and encode heading in yaw.
    roll_rad = 0.0
    if f[2] < 0.0:
        # right0 = [0,0,-1] x [sin(yaw), cos(yaw), 0] = [cos(yaw), -sin(yaw), 0]
        yaw_rad = math.atan2(-float(right[1]), float(right[0]))
    else:
        # right0 = [0,0,+1] x [sin(yaw), cos(yaw), 0] = [-cos(yaw), sin(yaw), 0]
        yaw_rad = math.atan2(float(right[1]), -float(right[0]))
    return roll_rad, pitch_rad, yaw_rad


def opensfm_pose_to_camera_pose(
    rot_vec: Sequence[float] | np.ndarray,
    trans_vec: Sequence[float] | np.ndarray,
    utm_offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> CameraPose:
    """Convert an OpenSfM world-to-camera pose `(rot_vec, trans_vec)` to `CameraPose`.

    OpenSfM convention:
      `X_cam = R_w2c @ X_world_local + t_w2c`, with `R_w2c = Exp(rot_vec)`.
      `C_local = -R_w2c.T @ t_w2c`, `C_utm = C_local + utm_offset`.
      `R_cam_to_enu = R_w2c.T` maps camera `[right, down, forward]` to ENU `[E, N, U]`.
    """
    R_w2c = rodrigues_to_matrix(rot_vec)
    t_w2c = np.asarray(trans_vec, dtype=np.float64).reshape(3)
    offset = np.asarray(utm_offset, dtype=np.float64).reshape(3)

    R_c2w = R_w2c.T
    C_utm = -(R_c2w @ t_w2c) + offset
    roll_rad, pitch_rad, yaw_rad = cam_to_enu_to_rpy(R_c2w)
    return CameraPose(
        easting=float(C_utm[0]),
        northing=float(C_utm[1]),
        alt_m=float(C_utm[2]),
        roll_rad=float(roll_rad),
        pitch_rad=float(pitch_rad),
        yaw_rad=float(yaw_rad),
    )


def camera_pose_to_opensfm_pose(
    pose: CameraPose,
    utm_offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a `CameraPose` (UTM ENU) to OpenSfM world-to-camera `(rot_vec, trans_vec)`."""
    offset = np.asarray(utm_offset, dtype=np.float64).reshape(3)
    R_c2w = pose.R_cam_to_enu()
    R_w2c = R_c2w.T
    C_local = pose.origin_enu() - offset
    t_w2c = -(R_w2c @ C_local)
    rot_vec = matrix_to_rodrigues(R_w2c)
    return rot_vec, t_w2c


# ---------------------------------------------------------------------------
# Brown camera intrinsics <-> pixel K / intrinsicK.csv helpers
# ---------------------------------------------------------------------------
def brown_dict_to_pixel_params(cam: Mapping[str, Any]) -> dict[str, float]:
    """Convert an OpenSfM/ODM Brown camera dict (`(w-1)/2` convention) to pixel intrinsics."""
    w = int(cam["width"])
    h = int(cam["height"])
    scale = float(max(w, h))
    fx = float(cam["focal_x"]) * scale
    fy = float(cam["focal_y"]) * scale
    cx = float(cam["c_x"]) * scale + (w - 1.0) * 0.5
    cy = float(cam["c_y"]) * scale + (h - 1.0) * 0.5
    return {
        "width": w,
        "height": h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "k1": float(cam.get("k1", 0.0)),
        "k2": float(cam.get("k2", 0.0)),
        "p1": float(cam.get("p1", 0.0)),
        "p2": float(cam.get("p2", 0.0)),
        "k3": float(cam.get("k3", 0.0)),
    }


def pixel_params_to_brown_dict(
    *,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float = 0.0,
    k2: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
    k3: float = 0.0,
) -> dict[str, Any]:
    """Convert pixel intrinsics to OpenSfM/ODM Brown camera dict (`(w-1)/2` convention)."""
    w, h = int(width), int(height)
    scale = float(max(w, h))
    return {
        "projection_type": "brown",
        "width": w,
        "height": h,
        "focal_x": float(fx) / scale,
        "focal_y": float(fy) / scale,
        "c_x": (float(cx) - (w - 1.0) * 0.5) / scale,
        "c_y": (float(cy) - (h - 1.0) * 0.5) / scale,
        "k1": float(k1),
        "k2": float(k2),
        "p1": float(p1),
        "p2": float(p2),
        "k3": float(k3),
    }


def write_intrinsic_k_csv(cam: Mapping[str, Any], out_path: Path | str) -> Path:
    """Write an OpenSfM Brown camera dict in the exact 4-row `intrinsicK.csv` format.

    Readable directly by `scene_recon.camera.load_intrinsic_k()`:
      row 0: `fx,0,cx,,`
      row 1: `0,fy,cy,,`
      row 2: `0,0,1,,`
      row 3: `k1,k2,p1,p2,k3`
    """
    p = brown_dict_to_pixel_params(cam)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{p['fx']:.10f},0,{p['cx']:.10f},,",
        f"0,{p['fy']:.10f},{p['cy']:.10f},,",
        "0,0,1,,",
        f"{p['k1']:.12f},{p['k2']:.12f},{p['p1']:.12f},{p['p2']:.12f},{p['k3']:.12f}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def clean_brown_camera_entry(cam: Mapping[str, Any]) -> dict[str, Any]:
    """Strip OpenSfM `*_prior` keys and return canonical ODM/OpenSfM Brown dict."""
    return {
        "projection_type": str(cam.get("projection_type", "brown")),
        "width": int(cam["width"]),
        "height": int(cam["height"]),
        "focal_x": float(cam["focal_x"]),
        "focal_y": float(cam["focal_y"]),
        "c_x": float(cam["c_x"]),
        "c_y": float(cam["c_y"]),
        "k1": float(cam.get("k1", 0.0)),
        "k2": float(cam.get("k2", 0.0)),
        "p1": float(cam.get("p1", 0.0)),
        "p2": float(cam.get("p2", 0.0)),
        "k3": float(cam.get("k3", 0.0)),
    }


# ---------------------------------------------------------------------------
# ODM metadata loaders
# ---------------------------------------------------------------------------
def load_utm_offset_from_coords(coords_path: Path | str) -> tuple[float, float, str]:
    """Parse `odm_georeferencing/coords.txt` -> `(easting_offset, northing_offset, crs_line)`."""
    path = Path(coords_path)
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError(f"Expected >= 2 non-empty lines in {path}, got {len(lines)}")
    crs_line = lines[0]
    parts = lines[1].split()
    return float(parts[0]), float(parts[1]), crs_line


def load_geo_txt(geo_path: Path | str) -> dict[str, np.ndarray]:
    """Parse ODM `geo.txt` -> `{image_name: np.array([easting, northing, alt_m])}`."""
    path = Path(geo_path)
    out: dict[str, np.ndarray] = {}
    if not path.exists():
        return out
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) >= 4:
            out[parts[0]] = np.array(
                [float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64
            )
    return out


_FRAME_NUM_RE = re.compile(r"(\d+)$")


def parse_shot_filename(image_name: str) -> tuple[str, str, int]:
    """Parse a shot filename into `(flight, stream, frame_number)`.

    Handles standard `region-odm-v2` naming `<flight>__<stream>__<frame:06d>.<ext>`
    as well as fallback single-stream names like `frame_001234.png`.
    """
    stem = Path(image_name).stem
    if "__" in stem:
        parts = stem.split("__")
        if len(parts) >= 3:
            flight = parts[0]
            stream = parts[1]
            m = _FRAME_NUM_RE.search(parts[-1])
            frame_num = int(m.group(1)) if m else -1
            return flight, stream, frame_num
        if len(parts) == 2:
            m = _FRAME_NUM_RE.search(parts[1])
            frame_num = int(m.group(1)) if m else -1
            return parts[0], "", frame_num
    m = _FRAME_NUM_RE.search(stem)
    frame_num = int(m.group(1)) if m else -1
    return "", "", frame_num


def _load_refined_camera_map(
    odm_input: Path, recon: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Load the refined Brown camera map from `reconstruction.json`, `camera_models.json`, or `cameras.json`."""
    if recon.get("cameras"):
        return {
            cid: clean_brown_camera_entry(c) for cid, c in recon["cameras"].items()
        }
    for cand in (
        odm_input / "opensfm" / "camera_models.json",
        odm_input / "cameras.json",
    ):
        if cand.exists():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            return {cid: clean_brown_camera_entry(c) for cid, c in raw.items()}
    raise FileNotFoundError(
        f"No camera model found in reconstruction.json, opensfm/camera_models.json, or cameras.json under {odm_input}"
    )


# ---------------------------------------------------------------------------
# Calibrated Camera Artifact Exporter
# ---------------------------------------------------------------------------
def export_calibrated_camera_artifacts(
    odm_input: Path | str,
    out_dir: Optional[Path | str] = None,
    *,
    lab_seed_cameras: Optional[Path | str] = None,
    geolock_report: Optional[Path | str] = None,
    reconstruction: Optional[Mapping[str, Any]] = None,
    boresight_summary: Optional[Mapping[str, Any]] = None,
    per_flight_localization: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Export refined camera intrinsics, keyframe extrinsics, and calibration report.

    Writes into `out_dir` (default `<odm_input.parent>/calibrated_camera/`):
      - `cameras.refined.json`
      - `intrinsicK.refined.csv`
      - `refined_extrinsics.csv`
      - `camera_calibration_report.json`

    Returns the `camera_calibration_report` dict (augmented with output paths).
    """
    odm_dir = Path(odm_input).resolve()
    dest = Path(out_dir).resolve() if out_dir is not None else odm_dir.parent / "calibrated_camera"
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Load reconstruction (first/main sub-reconstruction)
    if reconstruction is None:
        recon_path = odm_dir / "opensfm" / "reconstruction.json"
        if not recon_path.exists():
            raise FileNotFoundError(f"Missing reconstruction.json: {recon_path}")
        raw_recons = json.loads(recon_path.read_text(encoding="utf-8"))
        if not raw_recons:
            raise ValueError(f"Empty reconstruction list in {recon_path}")
        rec = raw_recons[0]
    else:
        rec = reconstruction

    # 2. Load UTM offset from odm_georeferencing/coords.txt
    coords_path = odm_dir / "odm_georeferencing" / "coords.txt"
    if coords_path.exists():
        e0, n0, crs_line = load_utm_offset_from_coords(coords_path)
    else:
        e0, n0, crs_line = 0.0, 0.0, ""
    utm_offset = (e0, n0, 0.0)

    # 3. Load optional GPS priors from geo.txt
    geo_map = load_geo_txt(odm_dir / "geo.txt")

    # 4. Write cameras.refined.json and intrinsicK.refined.csv
    cameras_refined = _load_refined_camera_map(odm_dir, rec)
    primary_cid = next(iter(cameras_refined.keys()))
    primary_cam = cameras_refined[primary_cid]

    cameras_refined_path = dest / "cameras.refined.json"
    cameras_refined_path.write_text(
        json.dumps(cameras_refined, indent=2) + "\n", encoding="utf-8"
    )
    intrinsic_k_path = write_intrinsic_k_csv(primary_cam, dest / "intrinsicK.refined.csv")

    # 5. Export refined_extrinsics.csv for all registered SfM keyframes
    shots = rec.get("shots", {})
    rows: list[dict[str, Any]] = []
    gps_res_all: list[np.ndarray] = []
    gps_res_by_flight: dict[str, list[np.ndarray]] = {}
    counts_by_flight: dict[str, int] = {}

    for image_name, shot in shots.items():
        flight, stream, frame_num = parse_shot_filename(image_name)
        pose = opensfm_pose_to_camera_pose(
            shot["rotation"], shot["translation"], utm_offset=utm_offset
        )
        omega_deg, phi_deg, kappa_deg = opk_degrees_from_cam_to_enu(pose.R_cam_to_enu())

        counts_by_flight[flight] = counts_by_flight.get(flight, 0) + 1

        if image_name in geo_map:
            d_gps = pose.origin_enu() - geo_map[image_name]
            dE, dN, dZ = float(d_gps[0]), float(d_gps[1]), float(d_gps[2])
            gps_res_all.append(d_gps)
            gps_res_by_flight.setdefault(flight, []).append(d_gps)
        else:
            dE, dN, dZ = float("nan"), float("nan"), float("nan")

        rows.append(
            {
                "image": image_name,
                "flight": flight,
                "stream": stream,
                "frame_number": frame_num,
                "easting": pose.easting,
                "northing": pose.northing,
                "altamsl": pose.alt_m,
                "roll_rad": pose.roll_rad,
                "pitch_rad": pose.pitch_rad,
                "yaw_rad": pose.yaw_rad,
                "omega_deg": omega_deg,
                "phi_deg": phi_deg,
                "kappa_deg": kappa_deg,
                "gps_dE_m": dE,
                "gps_dN_m": dN,
                "gps_dZ_m": dZ,
            }
        )

    rows.sort(key=lambda r: (r["flight"], r["stream"], r["frame_number"], r["image"]))

    extrinsics_path = dest / "refined_extrinsics.csv"
    fieldnames = [
        "image",
        "flight",
        "stream",
        "frame_number",
        "easting",
        "northing",
        "altamsl",
        "roll_rad",
        "pitch_rad",
        "yaw_rad",
        "omega_deg",
        "phi_deg",
        "kappa_deg",
        "gps_dE_m",
        "gps_dN_m",
        "gps_dZ_m",
    ]
    with extrinsics_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # 6. Compare refined intrinsics against optional lab seed cameras.json
    seed_path: Optional[Path] = None
    if lab_seed_cameras is not None:
        cand = Path(lab_seed_cameras)
        if cand.exists():
            seed_path = cand
    else:
        for cand in (
            odm_dir.parent / "cameras.lab_seed.json",
            odm_dir / "cameras.lab_seed.json",
        ):
            if cand.exists():
                seed_path = cand
                break

    refined_px = brown_dict_to_pixel_params(primary_cam)
    seed_px: Optional[dict[str, float]] = None
    delta_vs_seed: Optional[dict[str, float]] = None
    if seed_path is not None:
        seed_raw = json.loads(seed_path.read_text(encoding="utf-8"))
        seed_entry = seed_raw.get(primary_cid, next(iter(seed_raw.values())))
        seed_px = brown_dict_to_pixel_params(seed_entry)
        delta_vs_seed = {
            "dfx_px": round(refined_px["fx"] - seed_px["fx"], 4),
            "dfx_pct": round(100.0 * (refined_px["fx"] - seed_px["fx"]) / max(1e-9, seed_px["fx"]), 4),
            "dfy_px": round(refined_px["fy"] - seed_px["fy"], 4),
            "dfy_pct": round(100.0 * (refined_px["fy"] - seed_px["fy"]) / max(1e-9, seed_px["fy"]), 4),
            "dcx_px": round(refined_px["cx"] - seed_px["cx"], 4),
            "dcy_px": round(refined_px["cy"] - seed_px["cy"], 4),
            "dk1": round(refined_px["k1"] - seed_px["k1"], 6),
            "dk2": round(refined_px["k2"] - seed_px["k2"], 6),
            "dk3": round(refined_px["k3"] - seed_px["k3"], 6),
            "dp1": round(refined_px["p1"] - seed_px["p1"], 6),
            "dp2": round(refined_px["p2"] - seed_px["p2"], 6),
        }

    # 7. Load optional geolock_4dof_report.json
    geolock_data: Optional[dict[str, Any]] = None
    geolock_path: Optional[Path] = None
    if geolock_report is not None:
        cand = Path(geolock_report)
        if cand.exists():
            geolock_path = cand
    else:
        for cand in (
            odm_dir.parent / "geolock_4dof_report.json",
            odm_dir / "geolock_4dof_report.json",
        ):
            if cand.exists():
                geolock_path = cand
                break
    if geolock_path is not None:
        geolock_data = json.loads(geolock_path.read_text(encoding="utf-8"))

    # 8. Summarize GPS residuals
    def _summarize_gps(arr_list: list[np.ndarray]) -> dict[str, Any]:
        if not arr_list:
            return {"n": 0}
        D = np.asarray(arr_list, dtype=np.float64)
        dxy = np.hypot(D[:, 0], D[:, 1])
        d3 = np.linalg.norm(D, axis=1)
        return {
            "n": int(len(D)),
            "dE_med_m": round(float(np.median(D[:, 0])), 4),
            "dN_med_m": round(float(np.median(D[:, 1])), 4),
            "dZ_med_m": round(float(np.median(D[:, 2])), 4),
            "dE_rms_m": round(float(np.sqrt(np.mean(D[:, 0] ** 2))), 4),
            "dN_rms_m": round(float(np.sqrt(np.mean(D[:, 1] ** 2))), 4),
            "dZ_rms_m": round(float(np.sqrt(np.mean(D[:, 2] ** 2))), 4),
            "dXY_med_m": round(float(np.median(dxy)), 4),
            "dXY_p90_m": round(float(np.percentile(dxy, 90)), 4),
            "d3D_med_m": round(float(np.median(d3)), 4),
            "d3D_p90_m": round(float(np.percentile(d3, 90)), 4),
        }

    gps_summary = {
        "overall": _summarize_gps(gps_res_all),
        "per_flight": {
            fl: _summarize_gps(vals) for fl, vals in sorted(gps_res_by_flight.items())
        },
    }

    report: dict[str, Any] = {
        "odm_input": str(odm_dir),
        "crs": crs_line,
        "utm_offset": [e0, n0, 0.0],
        "camera_id": primary_cid,
        "keyframe_count": len(rows),
        "per_flight_keyframe_counts": dict(sorted(counts_by_flight.items())),
        "num_3d_points": len(rec.get("points", {})),
        "intrinsics_refined_brown": primary_cam,
        "intrinsics_refined_px": refined_px,
        "intrinsics_seed_px": seed_px,
        "intrinsics_delta_vs_seed": delta_vs_seed,
        "gps_residuals": gps_summary,
        "geolock_4dof": geolock_data,
        "boresight": dict(boresight_summary) if boresight_summary else {},
        "per_flight_localization": (
            dict(per_flight_localization) if per_flight_localization else {}
        ),
        "artifacts": {
            "cameras_refined_json": str(cameras_refined_path),
            "intrinsic_k_refined_csv": str(intrinsic_k_path),
            "refined_extrinsics_csv": str(extrinsics_path),
        },
    }

    report_path = dest / "camera_calibration_report.json"
    report["artifacts"]["camera_calibration_report_json"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export refined Brown intrinsics, keyframe extrinsics, and calibration report."
    )
    ap.add_argument("--odm-input", required=True, help="Path to odm_input directory")
    ap.add_argument(
        "--out-dir",
        default="",
        help="Output directory (default: <odm_input>/../calibrated_camera)",
    )
    ap.add_argument("--lab-seed-cameras", default="", help="Optional cameras.lab_seed.json")
    ap.add_argument("--geolock-report", default="", help="Optional geolock_4dof_report.json")
    args = ap.parse_args(argv)

    rep = export_calibrated_camera_artifacts(
        odm_input=args.odm_input,
        out_dir=args.out_dir or None,
        lab_seed_cameras=args.lab_seed_cameras or None,
        geolock_report=args.geolock_report or None,
    )
    print(
        f"Exported calibrated camera artifacts ({rep['keyframe_count']} keyframes, "
        f"fx={rep['intrinsics_refined_px']['fx']:.2f}px, fy={rep['intrinsics_refined_px']['fy']:.2f}px) "
        f"-> {os.path.dirname(rep['artifacts']['camera_calibration_report_json'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

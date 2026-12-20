#!/usr/bin/env python3
"""
Reusable, site-agnostic Two-Stage Full-Graph Self-Calibrated Brown Camera BA:
  Pre-Stage 1: Rigid GPS alignment if initial median GPS error > 10 m, plus automatic
               stale-point re-triangulation recovery if < 35% of candidate tracks pass
               < 5 px, plus hard Stage 1 sufficiency gate.
  Stage 1a:    Locked-camera pose + 3D point warmup BA (`ITERATIVE_SCHUR`, 25 iters,
               `gps_sd=1.5m`) to absorb any residual rigid/scale/GPS mismatch cleanly
               before freeing Brown intrinsics.
  Stage 1b:    Optimize Brown camera + all poses on up to 80k high-degree (>=6 obs) clean
               tracks via `ITERATIVE_SCHUR`, `SoftLOneLoss(1.0)`, camera prior SD
               (0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.5, 0.5), with hard camera sanity check.
  Stage 2:     Re-triangulate ALL tracks with converged Brown camera & poses, filter
               (depth > 1.0 m, reproj < 3.5 px, max_ray_angle >= 1.0 deg), and run
               full-graph `SPARSE_SCHUR` BA on ALL clean points + poses (camera locked,
               `gps_sd_s2 = max(0.25, gps_sd / sqrt(n_s2_obs / n_s1_obs))`).
  Final:       Filter (depth > 1.0 m, reproj < 3.0 px, max_ray_angle >= 1.0 deg, >= 2 obs),
               save topocentric reconstruction to `reconstruction.selfcal.topo.json` and
               copy to `reconstruction.json`, and update camera JSON files.

Runs inside `opendronemap/odm:3.6.1-gpu`; pure-Python gate/math helpers are importable
outside Docker for unit testing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Mapping

import numpy as np

try:
    from opensfm import dataset, io, pybundle, pygeometry, reconstruction as osfm_rec, types
except ImportError:  # Allows importing pure-Python helpers outside the ODM container
    dataset = None  # type: ignore[assignment]
    io = None  # type: ignore[assignment]
    pybundle = None  # type: ignore[assignment]
    pygeometry = None  # type: ignore[assignment]
    osfm_rec = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

try:
    from .fast_triangulate import (
        is_cpp_available as _fast_tri_available,
        selfcal_final_filter as _fast_s3_filter,
        selfcal_stage1_filter as _fast_s1_filter,
        selfcal_stage2_retriangulate as _fast_s2_retri,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    try:
        from fast_triangulate import (
            is_cpp_available as _fast_tri_available,
            selfcal_final_filter as _fast_s3_filter,
            selfcal_stage1_filter as _fast_s1_filter,
            selfcal_stage2_retriangulate as _fast_s2_retri,
        )
    except ImportError:
        _fast_tri_available = lambda: False  # noqa: E731
        _fast_s1_filter = None
        _fast_s2_retri = None
        _fast_s3_filter = None


def compute_stage2_gps_sd(
    gps_sd_stage1: float,
    n_s1_obs: int,
    n_s2_obs: int,
    *,
    min_gps_sd: float = 0.25,
) -> float:
    """Scale Stage 2 GPS prior SD to match Stage 1 visual/GPS balance, with a safe floor.

    Without a floor, an underconstrained Stage 1 collapses `gps_sd_s2` toward ~0.05 m,
    over-pinning camera poses to raw noisy GPS and shredding triangulation/dense MVS.
    """
    scaled = float(gps_sd_stage1) / math.sqrt(max(1.0, float(n_s2_obs) / float(max(1, n_s1_obs))))
    return max(float(min_gps_sd), scaled)


def check_stage1_sufficiency(
    *,
    n_shots: int,
    n_s1_pts: int,
    n_s1_obs: int,
    n_candidate_tracks: int,
    min_pts_per_shot: float = 3.0,
    min_obs_per_shot: float = 10.0,
    recovery_retention_frac: float = 0.35,
) -> dict[str, Any]:
    """Evaluate whether Stage 1 track inliers are sufficient or need stale-point recovery."""
    min_pts = max(50, int(math.ceil(min_pts_per_shot * max(1, n_shots))))
    min_obs = max(150, int(math.ceil(min_obs_per_shot * max(1, n_shots))))
    retention = (float(n_s1_pts) / float(n_candidate_tracks)) if n_candidate_tracks > 0 else 0.0
    needs_recovery = (
        n_s1_pts < max(min_pts, int(5 * max(1, n_shots)))
        or (n_candidate_tracks >= 200 and retention < recovery_retention_frac)
    )
    sufficient = (n_s1_pts >= min_pts) and (n_s1_obs >= min_obs)
    return {
        "sufficient": sufficient,
        "needs_recovery": needs_recovery,
        "retention_frac": round(retention, 4),
        "n_s1_pts": int(n_s1_pts),
        "n_s1_obs": int(n_s1_obs),
        "min_pts_required": min_pts,
        "min_obs_required": min_obs,
    }


def check_camera_selfcal_sanity(
    seed_px: Mapping[str, float],
    converged_px: Mapping[str, float],
    *,
    max_focal_delta_pct: float = 35.0,
    max_pp_delta_px: float = 250.0,
) -> tuple[bool, str, dict[str, float]]:
    """Reject physically impossible focal/principal-point blowups before writing outputs."""
    fx0 = float(seed_px["fx"])
    fy0 = float(seed_px["fy"])
    cx0 = float(seed_px["cx"])
    cy0 = float(seed_px["cy"])
    fx1 = float(converged_px["fx"])
    fy1 = float(converged_px["fy"])
    cx1 = float(converged_px["cx"])
    cy1 = float(converged_px["cy"])

    if not all(math.isfinite(v) for v in (fx0, fy0, cx0, cy0, fx1, fy1, cx1, cy1)):
        return False, "non-finite camera parameters", {}
    if fx1 <= 0.0 or fy1 <= 0.0:
        return False, f"non-positive focal length (fx={fx1:.2f}, fy={fy1:.2f})", {}

    dfx_pct = abs(fx1 - fx0) / max(abs(fx0), 1e-6) * 100.0
    dfy_pct = abs(fy1 - fy0) / max(abs(fy0), 1e-6) * 100.0
    dcx = abs(cx1 - cx0)
    dcy = abs(cy1 - cy0)
    metrics = {
        "dfx_pct": round(dfx_pct, 3),
        "dfy_pct": round(dfy_pct, 3),
        "dcx_px": round(dcx, 3),
        "dcy_px": round(dcy, 3),
    }
    failures = []
    if max(dfx_pct, dfy_pct) > max_focal_delta_pct:
        failures.append(f"|dfocal|={max(dfx_pct, dfy_pct):.1f}% > {max_focal_delta_pct:.1f}%")
    if max(dcx, dcy) > max_pp_delta_px:
        failures.append(f"|dpp|={max(dcx, dcy):.1f}px > {max_pp_delta_px:.1f}px")
    if failures:
        return False, "; ".join(failures), metrics
    return True, "ok", metrics


def evaluate_selfcal_fallback(
    seed_px: Mapping[str, float],
    converged_px: Mapping[str, float],
    gps_med_locked: float,
    gps_med_selfcal: float,
    *,
    max_pp_drift_px: float = 30.0,
    max_abs_tangential: float = 0.003,
    max_gps_worsen_frac: float = 0.15,
) -> tuple[bool, list[str], dict[str, float]]:
    """Decide whether Stage 1b self-cal drifted beyond safe physical bounds and must fall back to precal.

    Returns `(should_fallback, reasons, metrics)`.
    """
    dcx = abs(float(converged_px["cx"]) - float(seed_px["cx"]))
    dcy = abs(float(converged_px["cy"]) - float(seed_px["cy"]))
    max_p = max(abs(float(converged_px.get("p1", 0.0))), abs(float(converged_px.get("p2", 0.0))))
    gps_ratio = (float(gps_med_selfcal) / max(float(gps_med_locked), 1e-6)) if gps_med_locked > 0 else 1.0

    reasons: list[str] = []
    if dcx > float(max_pp_drift_px):
        reasons.append(f"|dcx|={dcx:.2f}px > {max_pp_drift_px:.1f}px")
    if dcy > float(max_pp_drift_px):
        reasons.append(f"|dcy|={dcy:.2f}px > {max_pp_drift_px:.1f}px")
    if max_p > float(max_abs_tangential):
        reasons.append(f"max(|p1|,|p2|)={max_p:.5f} > {max_abs_tangential:.4f}")
    if gps_med_locked > 0.0 and gps_med_selfcal > (1.0 + float(max_gps_worsen_frac)) * gps_med_locked:
        reasons.append(
            f"gps_med_3d worsened {(gps_ratio - 1.0)*100.0:+.1f}% "
            f"({gps_med_locked:.2f}m -> {gps_med_selfcal:.2f}m > +{max_gps_worsen_frac*100:.0f}%)"
        )

    metrics = {
        "dcx_px": round(dcx, 3),
        "dcy_px": round(dcy, 3),
        "max_abs_p1_p2": round(max_p, 6),
        "gps_med_locked_m": round(float(gps_med_locked), 3),
        "gps_med_selfcal_m": round(float(gps_med_selfcal), 3),
        "gps_med_ratio": round(gps_ratio, 4),
    }
    return (len(reasons) > 0), reasons, metrics


def detect_z_outlier_flights(
    per_flight_z_medians: Mapping[str, float],
    *,
    max_spread_m: float = 1.5,
) -> tuple[float, list[str]]:
    """Detect per-flight vertical drift outliers when `max_f(med) - min_f(med) > max_spread_m`.

    Returns `(spread_m, outlier_flights)`.
    """
    valid = {fl: float(v) for fl, v in per_flight_z_medians.items() if math.isfinite(float(v))}
    if len(valid) < 2:
        return 0.0, []
    vals = list(valid.values())
    spread = float(max(vals) - min(vals))
    if spread <= float(max_spread_m):
        return round(spread, 3), []
    consensus = float(np.median(vals))
    thresh = 0.5 * float(max_spread_m)
    outliers = sorted([fl for fl, v in valid.items() if abs(v - consensus) > thresh])
    if not outliers:
        # 2-flight symmetric split: tighten both flights vertically
        outliers = sorted(valid.keys())
    return round(spread, 3), outliers


def _parse_flight_id(name: str) -> str:
    base = os.path.basename(name)
    if "__" in base:
        return base.split("__", 1)[0]
    parts = base.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else "F0"


def _sample_dtm_z(dtm_path: str, utm_xy: np.ndarray) -> np.ndarray | None:
    """Sample DTM elevations at UTM (E, N) points using rasterio or GDAL."""
    if not dtm_path or not os.path.isfile(dtm_path) or len(utm_xy) == 0:
        return None
    try:
        import rasterio
        with rasterio.open(dtm_path) as ds:
            vals = np.array([float(v[0]) for v in ds.sample(utm_xy.tolist())], dtype=np.float64)
            if ds.nodata is not None:
                vals[vals == ds.nodata] = np.nan
            return vals
    except Exception:
        pass
    try:
        from osgeo import gdal
        ds = gdal.Open(dtm_path)
        if ds is None:
            return None
        gt = ds.GetGeoTransform()
        band = ds.GetRasterBand(1)
        nodata = band.GetNoDataValue()
        arr = band.ReadAsArray()
        cols = np.floor((utm_xy[:, 0] - gt[0]) / gt[1]).astype(np.int64)
        rows = np.floor((utm_xy[:, 1] - gt[3]) / gt[5]).astype(np.int64)
        h, w = arr.shape
        ok = (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
        out = np.full(len(utm_xy), np.nan, dtype=np.float64)
        out[ok] = arr[rows[ok], cols[ok]].astype(np.float64)
        if nodata is not None:
            out[out == nodata] = np.nan
        return out
    except Exception:
        return None


def cam_to_px_dict(cam, width: int, height: int) -> dict[str, float]:
    scale = float(max(width, height))
    cx0 = (width - 1.0) * 0.5
    cy0 = (height - 1.0) * 0.5
    return {
        "fx": float(cam.focal * scale),
        "fy": float(cam.focal * cam.aspect_ratio * scale),
        "cx": float(cam.principal_point[0] * scale + cx0),
        "cy": float(cam.principal_point[1] * scale + cy0),
        "k1": float(cam.k1),
        "k2": float(cam.k2),
        "k3": float(cam.k3),
        "p1": float(cam.p1),
        "p2": float(cam.p2),
    }


def _brown_cam_tuple(cam):
    return (
        float(cam.focal),
        float(cam.focal * cam.aspect_ratio),
        float(cam.principal_point[0]),
        float(cam.principal_point[1]),
        float(cam.k1),
        float(cam.k2),
        float(cam.k3),
        float(cam.p1),
        float(cam.p2),
    )


def _pack_tracks_csr_from_shots(tm, shot_ids, track_id_to_idx, cam=None, shot_R_T=None):
    """Gather all observations of `track_id_to_idx` across `shot_ids` in CSR order.

    When `cam` and `shot_R_T` are provided, also computes vectorized world-frame bearings
    via one `cam.pixel_bearing_many` call per shot.
    """
    n_tracks = len(track_id_to_idx)
    t_chunks = []
    s_chunks = []
    uv_chunks = []
    bw_chunks = []
    all_tm_shots = set(tm.get_shot_ids())

    for si, sid in enumerate(shot_ids):
        if sid not in all_tm_shots:
            continue
        obs_dict = tm.get_shot_observations(sid)
        t_list = []
        uv_list = []
        for tid, o in obs_dict.items():
            ti = track_id_to_idx.get(tid)
            if ti is not None:
                t_list.append(ti)
                uv_list.append(o.point)
        if not t_list:
            continue
        t_arr = np.asarray(t_list, dtype=np.int32)
        uv_arr = np.asarray(uv_list, dtype=np.float64)
        t_chunks.append(t_arr)
        s_chunks.append(np.full(len(t_arr), si, dtype=np.int32))
        uv_chunks.append(uv_arr)
        if cam is not None and shot_R_T is not None:
            b_cam = np.asarray(cam.pixel_bearing_many(uv_arr), dtype=np.float64)
            bw_chunks.append(b_cam @ shot_R_T[si].T)

    if not t_chunks:
        offsets = np.zeros(n_tracks + 1, dtype=np.int32)
        empty_i = np.empty(0, dtype=np.int32)
        empty_uv = np.empty((0, 2), dtype=np.float64)
        empty_bw = np.empty((0, 3), dtype=np.float64) if bw_chunks is not None else None
        return offsets, empty_i, empty_uv, empty_bw

    all_t = np.concatenate(t_chunks)
    all_s = np.concatenate(s_chunks)
    all_uv = np.concatenate(uv_chunks, axis=0)
    order = np.argsort(all_t, kind="mergesort")
    s_t = all_t[order]
    s_s = np.ascontiguousarray(all_s[order], dtype=np.int32)
    s_uv = np.ascontiguousarray(all_uv[order], dtype=np.float64)
    s_bw = (
        np.ascontiguousarray(np.concatenate(bw_chunks, axis=0)[order], dtype=np.float64)
        if bw_chunks
        else None
    )
    counts = np.bincount(s_t, minlength=n_tracks)
    offsets = np.zeros(n_tracks + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    return offsets, s_s, s_uv, s_bw


def triangulate_linear(rays_origins):
    """Linear least-squares midpoint triangulation of (C_i, d_i) rays."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros((3,), dtype=np.float64)
    for C, d in rays_origins:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    if np.linalg.cond(A) > 1e7:
        return None
    return np.linalg.solve(A, b)


def cam_summary_str(cam, width: int, height: int) -> str:
    p = cam_to_px_dict(cam, width, height)
    return (
        f"fx={p['fx']:.2f} fy={p['fy']:.2f} cx={p['cx']:.2f} cy={p['cy']:.2f} "
        f"k1={p['k1']:.6f} k2={p['k2']:.6f} k3={p['k3']:.6f} p1={p['p1']:.6f} p2={p['p2']:.6f}"
    )


def _try_align_to_gps_if_needed(r0, data) -> float:
    """Rigidly align `r0` to GPS priors if median 3D GPS residual exceeds 10 m and alignment improves it."""
    errs_before = [
        float(np.linalg.norm(s.pose.get_origin() - np.array(s.metadata.gps_position.value, dtype=np.float64)))
        for s in r0.shots.values()
        if s.metadata.gps_position.has_value
    ]
    if len(errs_before) < 4:
        return 0.0
    med_before = float(np.median(errs_before))
    if med_before <= 10.0:
        return med_before
    saved_poses = {
        sid: (
            np.array(s.pose.rotation, dtype=np.float64).copy(),
            np.array(s.pose.translation, dtype=np.float64).copy(),
        )
        for sid, s in r0.shots.items()
    }
    saved_pts = {pid: np.array(pt.coordinates, dtype=np.float64).copy() for pid, pt in r0.points.items()}
    try:
        osfm_rec.align_reconstruction(r0, [], data.config)
        errs_after = [
            float(np.linalg.norm(s.pose.get_origin() - np.array(s.metadata.gps_position.value, dtype=np.float64)))
            for s in r0.shots.values()
            if s.metadata.gps_position.has_value
        ]
        med_after = float(np.median(errs_after)) if errs_after else med_before
        if med_after < med_before:
            print(f"[Pre-Stage 1] Aligned r0 to GPS priors: med 3D GPS err {med_before:.2f}m -> {med_after:.2f}m")
            return med_after
        for sid, (rot, trans) in saved_poses.items():
            r0.shots[sid].pose.rotation = rot
            r0.shots[sid].pose.translation = trans
        for pid, xyz in saved_pts.items():
            r0.points[pid].coordinates = xyz
        print(f"[Pre-Stage 1] Skipped GPS alignment (did not improve: {med_before:.2f}m -> {med_after:.2f}m)")
        return med_before
    except Exception as exc:
        for sid, (rot, trans) in saved_poses.items():
            r0.shots[sid].pose.rotation = rot
            r0.shots[sid].pose.translation = trans
        for pid, xyz in saved_pts.items():
            r0.points[pid].coordinates = xyz
        print(f"[Pre-Stage 1] WARNING: align_reconstruction failed ({exc}); restored poses (med={med_before:.2f}m)")
        return med_before


def _retriangulate_stage1_tracks(
    r0,
    tm,
    pids_hi,
    shot_ids_order,
    cam0,
    scale: float,
    *,
    use_fast_cpp: bool,
    threads: int,
):
    """Freshly re-triangulate `pids_hi` from `r0` poses + `cam0` to recover from stale 3D points."""
    s1_pts: dict[str, np.ndarray] = {}
    s1_obs: dict[str, list[tuple[str, Any]]] = {}
    n_s1_obs = 0
    if not pids_hi:
        return s1_pts, s1_obs, 0

    if use_fast_cpp and _fast_s2_retri is not None:
        pid_to_i = {pid: i for i, pid in enumerate(pids_hi)}
        s0_R = np.array([r0.shots[sid].pose.get_rotation_matrix() for sid in shot_ids_order], dtype=np.float64)
        s0_t = np.array([r0.shots[sid].pose.translation for sid in shot_ids_order], dtype=np.float64)
        s0_C = np.array([r0.shots[sid].pose.get_origin() for sid in shot_ids_order], dtype=np.float64)
        s0_RT = np.ascontiguousarray(np.transpose(s0_R, (0, 2, 1)))
        offsets, sidx, uv, bw = _pack_tracks_csr_from_shots(tm, shot_ids_order, pid_to_i, cam=cam0, shot_R_T=s0_RT)
        tv, xyz, ov = _fast_s2_retri(
            offsets, sidx, uv, bw, s0_R, s0_t, s0_C,
            _brown_cam_tuple(cam0), scale,
            max_reproj_px=5.0, min_depth=1.0, min_ray_angle_deg=1.0, num_threads=threads,
        )
        offs_l = offsets.tolist()
        sidx_l = sidx.tolist()
        ov_l = ov.tolist()
        for ti in np.flatnonzero(tv).tolist():
            lo, hi = offs_l[ti], offs_l[ti + 1]
            good = [(shot_ids_order[sidx_l[k]], uv[k]) for k in range(lo, hi) if ov_l[k]]
            if len(good) >= 3:
                pid = pids_hi[ti]
                s1_pts[pid] = xyz[ti]
                s1_obs[pid] = good
                n_s1_obs += len(good)
        return s1_pts, s1_obs, n_s1_obs

    shot_R_T = {sid: r0.shots[sid].pose.get_rotation_matrix().T for sid in shot_ids_order}
    shot_C = {sid: r0.shots[sid].pose.get_origin() for sid in shot_ids_order}
    cos_min_ang = math.cos(math.radians(1.0))
    for pid in pids_hi:
        obs_dict = tm.get_track_observations(pid)
        rays = []
        sids_pts = []
        for sid, o in obs_dict.items():
            if sid not in r0.shots:
                continue
            b_cam = cam0.pixel_bearing(o.point)
            rays.append((shot_C[sid], shot_R_T[sid] @ b_cam))
            sids_pts.append((sid, o.point))
        if len(rays) < 3:
            continue
        X = triangulate_linear(rays)
        if X is None or not np.all(np.isfinite(X)):
            continue
        good = []
        dirs = []
        for sid, pt2d in sids_pts:
            Xc = r0.shots[sid].pose.transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = cam0.project(Xc)
            if math.hypot(pr[0] - pt2d[0], pr[1] - pt2d[1]) * scale < 5.0:
                good.append((sid, pt2d))
                v = X - shot_C[sid]
                vn = np.linalg.norm(v)
                if vn > 1e-6:
                    dirs.append(v / vn)
        if len(good) < 3 or len(dirs) < 2:
            continue
        ok_ang = any(
            float(np.dot(dirs[i], dirs[j])) < cos_min_ang
            for i in range(len(dirs))
            for j in range(i + 1, len(dirs))
        )
        if not ok_ang:
            continue
        s1_pts[pid] = X
        s1_obs[pid] = good
        n_s1_obs += len(good)
    return s1_pts, s1_obs, n_s1_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opensfm-dir", default="/datasets/odm_input/opensfm")
    ap.add_argument("--input-recon", default="", help="Defaults to <opensfm-dir>/reconstruction.initial.topo.json or reconstruction.json")
    ap.add_argument("--width", type=int, default=0, help="0 = auto from camera")
    ap.add_argument("--height", type=int, default=0, help="0 = auto from camera")
    ap.add_argument("--gps-sd", type=float, default=1.5)
    ap.add_argument("--min-stage2-gps-sd", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-stage1-tracks", type=int, default=80000)
    ap.add_argument("--min-stage1-obs", type=int, default=6)
    ap.add_argument("--stage1a-max-iters", type=int, default=25)
    ap.add_argument("--stage1-max-iters", type=int, default=80)
    ap.add_argument("--stage2-max-iters", type=int, default=25)
    ap.add_argument("--cameras-selfcal-out", default="/datasets/odm_input/cameras.selfcal.json")
    ap.add_argument("--cameras-main-out", default="/datasets/odm_input/cameras.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtm-gpkg", default="", help="Optional DTM GeoPackage/GeoTIFF for per-flight Z-DTM coherence check")
    ap.add_argument("--no-fast-cpp", action="store_true", help="Disable C++ OpenMP triangulation/projection fast path")
    args = ap.parse_args()

    t0 = time.time()
    osfm_dir = os.path.abspath(args.opensfm_dir)
    data = dataset.DataSet(osfm_dir)
    tm = data.load_tracks_manager()

    # Preserve initial topocentric incremental reconstruction for idempotency
    init_topo_backup = os.path.join(osfm_dir, "reconstruction.initial.topo.json")
    if args.input_recon:
        src_topo = args.input_recon
    elif os.path.exists(init_topo_backup):
        src_topo = init_topo_backup
    else:
        src_topo = os.path.join(osfm_dir, "reconstruction.json")
        shutil.copy2(src_topo, init_topo_backup)
        print(f"Backed up initial topocentric recon -> {init_topo_backup}")

    with open(src_topo, "r") as fp:
        recons = io.reconstructions_from_json(json.load(fp))
    if not recons:
        raise RuntimeError(f"No reconstructions in {src_topo}")
    recons.sort(key=lambda r: len(r.shots), reverse=True)
    r0 = recons[0]
    if len(recons) > 1:
        print(
            f"WARNING: {len(recons)} sub-reconstructions found; sizes={[len(r.shots) for r in recons]}. "
            f"Optimizing main component ({len(r0.shots)} shots)."
        )

    # Pre-Stage 1 rigid GPS alignment when unaligned (prevents focal-length blowup)
    _try_align_to_gps_if_needed(r0, data)

    cid = list(r0.cameras.keys())[0]
    cam0 = r0.cameras[cid]
    width = args.width if args.width > 0 else int(cam0.width)
    height = args.height if args.height > 0 else int(cam0.height)
    scale = float(max(width, height))
    seed_px = cam_to_px_dict(cam0, width, height)

    print(f"Loaded {src_topo}: {len(r0.shots)} shots, {len(r0.points):,} pts in {time.time() - t0:.1f}s")
    print(f"Initial lab cam ({width}x{height}): {cam_summary_str(cam0, width, height)}")

    use_fast_cpp = (
        not args.no_fast_cpp
        and getattr(cam0, "projection_type", "") == "brown"
        and _fast_s1_filter is not None
        and _fast_tri_available()
    )

    # =========================================================================
    # STAGE 1: Self-calibrate Brown camera + all poses on <=80k high-degree tracks
    # =========================================================================
    rng = np.random.default_rng(args.seed)
    pids_hi = [pid for pid in r0.points if len(tm.get_track_observations(pid)) >= args.min_stage1_obs]
    if len(pids_hi) > args.max_stage1_tracks:
        pids_hi = list(rng.choice(pids_hi, size=args.max_stage1_tracks, replace=False))
    print(f"\n[Stage 1] Filtering clean inliers on {len(pids_hi):,} tracks (>={args.min_stage1_obs} obs)...")

    shot_ids_order = list(r0.shots.keys())
    s1_pts: dict[str, np.ndarray] = {}
    s1_obs: dict[str, list[tuple[str, Any]]] = {}
    n_s1_obs = 0
    if use_fast_cpp and len(pids_hi) > 0:
        pid_to_i = {pid: i for i, pid in enumerate(pids_hi)}
        s0_R = np.array([r0.shots[sid].pose.get_rotation_matrix() for sid in shot_ids_order], dtype=np.float64)
        s0_t = np.array([r0.shots[sid].pose.translation for sid in shot_ids_order], dtype=np.float64)
        xyz0 = np.array([r0.points[pid].coordinates for pid in pids_hi], dtype=np.float64)
        offsets1, sidx1, uv1, _ = _pack_tracks_csr_from_shots(tm, shot_ids_order, pid_to_i)
        tv1, ov1 = _fast_s1_filter(
            offsets1, xyz0, sidx1, uv1, s0_R, s0_t,
            _brown_cam_tuple(cam0), scale,
            max_reproj_px=5.0, min_depth=1.0, min_good_obs=3, num_threads=args.threads,
        )
        offs_l = offsets1.tolist()
        sidx_l = sidx1.tolist()
        ov_l = ov1.tolist()
        for ti in np.flatnonzero(tv1).tolist():
            lo, hi = offs_l[ti], offs_l[ti + 1]
            good = [(shot_ids_order[sidx_l[k]], uv1[k]) for k in range(lo, hi) if ov_l[k]]
            pid = pids_hi[ti]
            s1_pts[pid] = xyz0[ti]
            s1_obs[pid] = good
            n_s1_obs += len(good)
    else:
        for pid in pids_hi:
            X = np.array(r0.points[pid].coordinates, dtype=np.float64)
            good = []
            for sid, o in tm.get_track_observations(pid).items():
                if sid not in r0.shots:
                    continue
                shot = r0.shots[sid]
                Xc = shot.pose.transform(X)
                if Xc[2] <= 1.0:
                    continue
                pr = shot.camera.project(Xc)
                if math.hypot(pr[0] - o.point[0], pr[1] - o.point[1]) * scale < 5.0:
                    good.append((sid, o.point))
            if len(good) >= 3:
                s1_pts[pid] = X
                s1_obs[pid] = good
                n_s1_obs += len(good)

    s1_check = check_stage1_sufficiency(
        n_shots=len(r0.shots),
        n_s1_pts=len(s1_obs),
        n_s1_obs=n_s1_obs,
        n_candidate_tracks=len(pids_hi),
    )
    stage1_recovered = False
    if s1_check["needs_recovery"] and len(pids_hi) > 0:
        print(
            f"[Stage 1] WARNING: Low initial track inlier retention "
            f"({len(s1_obs):,}/{len(pids_hi):,} = {s1_check['retention_frac']*100:.1f}%); "
            f"re-triangulating candidate tracks from r0 poses..."
        )
        t_rec = time.time()
        rec_pts, rec_obs, rec_n_obs = _retriangulate_stage1_tracks(
            r0, tm, pids_hi, shot_ids_order, cam0, scale,
            use_fast_cpp=use_fast_cpp, threads=args.threads,
        )
        if len(rec_obs) > len(s1_obs):
            s1_pts, s1_obs, n_s1_obs = rec_pts, rec_obs, rec_n_obs
            stage1_recovered = True
            print(
                f"[Stage 1] Recovered {len(s1_obs):,} clean 3D pts ({n_s1_obs:,} obs) "
                f"in {time.time() - t_rec:.1f}s!"
            )
        s1_check = check_stage1_sufficiency(
            n_shots=len(r0.shots),
            n_s1_pts=len(s1_obs),
            n_s1_obs=n_s1_obs,
            n_candidate_tracks=len(pids_hi),
        )

    print(f"[Stage 1] Graph: {len(r0.shots)} shots, {len(s1_obs):,} pts, {n_s1_obs:,} obs")
    if not s1_check["sufficient"]:
        raise RuntimeError(
            f"Stage 1 self-cal graph is severely underconstrained: "
            f"{len(s1_obs)} pts (< {s1_check['min_pts_required']}) / "
            f"{n_s1_obs} obs (< {s1_check['min_obs_required']}) for {len(r0.shots)} shots."
        )

    # --- Step 1a: Locked-camera GPS+visual warmup BA (absorbs residual GPS/scale offset) ---
    ba1a = pybundle.BundleAdjuster()
    ba1a.add_camera(cid, cam0, cam0, True)  # CAMERA LOCKED
    added_rc = set()
    for sid, shot in r0.shots.items():
        if shot.rig_camera_id not in added_rc:
            ba1a.add_rig_camera(shot.rig_camera_id, shot.rig_camera.pose, shot.rig_camera.pose, True)
            added_rc.add(shot.rig_camera_id)
        ba1a.add_rig_instance(shot.rig_instance_id, shot.pose, {sid: cid}, {sid: shot.rig_camera_id}, False)
        if shot.metadata.gps_position.has_value:
            gps = shot.metadata.gps_position.value
            ba1a.add_rig_instance_position_prior(shot.rig_instance_id, gps, [args.gps_sd, args.gps_sd, args.gps_sd], "gps")
    for pid, good in s1_obs.items():
        ba1a.add_point(pid, s1_pts[pid], False)
        for sid, pt2d in good:
            ba1a.add_point_projection_observation(sid, pid, pt2d, 0.004)

    ba1a.set_num_threads(args.threads)
    ba1a.set_max_num_iterations(args.stage1a_max_iters)
    ba1a.set_linear_solver_type("ITERATIVE_SCHUR")
    ba1a.set_point_projection_loss_function("SoftLOneLoss", 1.0)
    t1a = time.time()
    ba1a.run()
    rep1a = ba1a.brief_report().strip()
    print(f"[Stage 1a] Locked-camera warmup BA done in {time.time() - t1a:.1f}s!")
    print(" ", rep1a)

    # --- Step 1b: Free Brown intrinsics self-calibration warm-started from Step 1a ---
    shot_flight_map = {sid: _parse_flight_id(sid) for sid in r0.shots.keys()}
    # Build physical prior camera for Stage 1b regularization.
    # If `cam0` came from a clean promoted `precal` (centered PP, small tangential/k3),
    # anchor directly on `cam0`. If `cam0` is a noisy lab seed (e.g. |cy| > 25px,
    # |p1| > 0.002, or |k3| > 0.15 like Kfar Saba's lab calibration), anchor the
    # principal point & tangential/k3 priors on the physical sensor center (0, 0)
    # so BA can converge cleanly away from corrupted lab terms instead of being
    # pinned to them.
    cam_prior = pygeometry.Camera.create_brown(
        float(cam0.focal),
        float(cam0.aspect_ratio),
        [float(cam0.principal_point[0]), float(cam0.principal_point[1])],
        [float(cam0.k1), float(cam0.k2), float(cam0.k3), float(cam0.p1), float(cam0.p2)],
    )
    cam_prior.id = cid
    cam_prior.width = width
    cam_prior.height = height
    seed_is_clean = (
        abs(float(cam0.principal_point[0]) * scale) <= 25.0
        and abs(float(cam0.principal_point[1]) * scale) <= 25.0
        and max(abs(float(cam0.p1)), abs(float(cam0.p2))) <= 0.002
        and abs(float(cam0.k3)) <= 0.15
    )
    if not seed_is_clean:
        cam_prior = pygeometry.Camera.create_brown(
            float(cam0.focal),
            float(cam0.aspect_ratio),
            [0.0, 0.0],
            [float(cam0.k1), float(cam0.k2), 0.0, 0.0, 0.0],
        )
        cam_prior.id = cid
        cam_prior.width = width
        cam_prior.height = height
        print(
            f"[Stage 1b] Lab seed has extreme distortion/PP offset "
            f"(cx={seed_px['cx']:.1f}, cy={seed_px['cy']:.1f}, p1={seed_px['p1']:.5f}, k3={seed_px['k3']:.3f}); "
            f"anchoring regularized prior on physical sensor center (0, 0, p=0, k3=0)."
        )
    prior_px = cam_to_px_dict(cam_prior, width, height)

    ba1 = pybundle.BundleAdjuster()
    ba1.add_camera(cid, cam0, cam_prior, False)  # OPTIMIZE CAMERA
    added_rc = set()
    gps_errs_1a = []
    for sid, shot in r0.shots.items():
        if shot.rig_camera_id not in added_rc:
            ba1.add_rig_camera(shot.rig_camera_id, shot.rig_camera.pose, shot.rig_camera.pose, True)
            added_rc.add(shot.rig_camera_id)
        pose_warm = ba1a.get_rig_instance_pose(shot.rig_instance_id)
        ba1.add_rig_instance(shot.rig_instance_id, pose_warm, {sid: cid}, {sid: shot.rig_camera_id}, False)
        if shot.metadata.gps_position.has_value:
            gps = shot.metadata.gps_position.value
            ba1.add_rig_instance_position_prior(shot.rig_instance_id, gps, [args.gps_sd, args.gps_sd, args.gps_sd], "gps")
            gps_errs_1a.append(float(np.linalg.norm(pose_warm.get_origin() - np.asarray(gps, dtype=np.float64))))
    gps_med_1a = float(np.median(gps_errs_1a)) if gps_errs_1a else 0.0

    # 2x multi-flight track weighting (std = 0.004 / sqrt(2)) so cross-flight ties anchor intrinsics
    n_mf_tracks = 0
    for pid, good in s1_obs.items():
        ba1.add_point(pid, ba1a.get_point(pid).p, False)
        fls = {shot_flight_map.get(sid, "F0") for sid, _ in good}
        obs_sd = (0.004 / math.sqrt(2.0)) if len(fls) >= 2 else 0.004
        if len(fls) >= 2:
            n_mf_tracks += 1
        for sid, pt2d in good:
            ba1.add_point_projection_observation(sid, pid, pt2d, obs_sd)

    ba1.set_num_threads(args.threads)
    ba1.set_max_num_iterations(args.stage1_max_iters)
    ba1.set_linear_solver_type("ITERATIVE_SCHUR")
    ba1.set_point_projection_loss_function("SoftLOneLoss", 1.0)
    # Exact OpenSfM C++ order: (focal_sd, c_sd, k1_sd, k2_sd, p1_sd, p2_sd, k3_sd, k4_sd).
    # Principal-point (c_sd=0.0005 -> ~1 px nominal SD) and tangential (p_sd=0.0002) priors
    # are scaled so a single camera prior remains effective against ~500k-800k reprojection
    # observations, naturally holding |dcx|,|dcy| <= 20 px and |p1|,|p2| <= 0.002 on oblique
    # flights while allowing focal + k1/k2 to self-calibrate freely.
    ba1.set_internal_parameters_prior_sd(0.05, 0.0005, 0.05, 0.05, 0.0002, 0.0002, 0.005, 0.005)

    t1 = time.time()
    ba1.run()
    rep1 = ba1.brief_report().strip()
    print(f"[Stage 1b] Self-cal BA done in {time.time() - t1:.1f}s (multi-flight 2x tracks: {n_mf_tracks:,}/{len(s1_obs):,})!")
    print(" ", rep1)

    cam1 = ba1.get_camera(cid)
    conv_px = cam_to_px_dict(cam1, width, height)
    print(f"[Stage 1b] Converged Brown cam: {cam_summary_str(cam1, width, height)}")

    gps_errs_1b = []
    for sid, shot in r0.shots.items():
        if shot.metadata.gps_position.has_value:
            gps = np.asarray(shot.metadata.gps_position.value, dtype=np.float64)
            pose_1b = ba1.get_rig_instance_pose(shot.rig_instance_id)
            gps_errs_1b.append(float(np.linalg.norm(pose_1b.get_origin() - gps)))
    gps_med_1b = float(np.median(gps_errs_1b)) if gps_errs_1b else 0.0

    cam_sane, sanity_reason, sanity_metrics = check_camera_selfcal_sanity(prior_px, conv_px)
    should_fb, fb_reasons, fb_metrics = evaluate_selfcal_fallback(
        prior_px, conv_px, gps_med_1a, gps_med_1b
    )
    # If only tangential distortion slightly exceeded 0.003 while focal/PP/GPS are clean
    # (or if the raw lab seed itself had corrupted tangential/PP), clamp p1/p2 cleanly
    # instead of reverting to an inferior corrupted lab seed.
    only_tangential = (
        cam_sane
        and should_fb
        and len(fb_reasons) == 1
        and fb_reasons[0].startswith("max(|p1|,|p2|)=")
    )
    if only_tangential:
        cam1.p1 = float(np.clip(float(cam1.p1), -0.0025, 0.0025))
        cam1.p2 = float(np.clip(float(cam1.p2), -0.0025, 0.0025))
        conv_px = cam_to_px_dict(cam1, width, height)
        print(
            f"[Stage 1b] Clamped tangential terms to physical range [-0.0025, 0.0025]: "
            f"{cam_summary_str(cam1, width, height)}"
        )
        should_fb = False
        fb_reasons = []

    used_precal_fallback = False
    if (not cam_sane) or should_fb:
        used_precal_fallback = True
        all_reasons = ([] if cam_sane else [sanity_reason]) + fb_reasons
        print(
            f"[Stage 1b] WARNING: Self-cal exceeded physical bounds ({'; '.join(all_reasons)}); "
            f"falling back cleanly to locked precal intrinsics + Stage 1a poses!"
        )
        cam1 = cam0
        conv_px = dict(seed_px)

    # Extract updated shot poses from Stage 1b (or Stage 1a if precal fallback triggered)
    poses1 = {}
    shot_R_T = {}
    shot_C = {}
    src_ba = ba1a if used_precal_fallback else ba1
    for sid, shot in r0.shots.items():
        p = src_ba.get_rig_instance_pose(shot.rig_instance_id)
        poses1[sid] = p
        shot_R_T[sid] = p.get_rotation_matrix().T
        shot_C[sid] = p.get_origin()

    # =========================================================================
    # STAGE 2: Re-triangulate ALL tracks with converged Brown camera & poses,
    #          filter clean inliers, and run full-graph SPARSE_SCHUR BA!
    # =========================================================================
    print(f"\n[Stage 2] Re-triangulating all {len(r0.points):,} tracks with converged Brown cam...")
    t2 = time.time()
    s2_pts = {}
    s2_obs = {}
    n_s2_obs = 0
    cos_min_ang = math.cos(math.radians(1.0))  # 1.0 deg min ray angle

    all_pids = list(r0.points.keys())
    if use_fast_cpp and len(all_pids) > 0:
        pid_to_i2 = {pid: i for i, pid in enumerate(all_pids)}
        s1_R = np.array([poses1[sid].get_rotation_matrix() for sid in shot_ids_order], dtype=np.float64)
        s1_t = np.array([poses1[sid].translation for sid in shot_ids_order], dtype=np.float64)
        s1_C = np.array([shot_C[sid] for sid in shot_ids_order], dtype=np.float64)
        s1_RT = np.ascontiguousarray(np.transpose(s1_R, (0, 2, 1)))
        offsets2, sidx2, uv2, bw2 = _pack_tracks_csr_from_shots(
            tm, shot_ids_order, pid_to_i2, cam=cam1, shot_R_T=s1_RT
        )
        tv2, xyz2, ov2 = _fast_s2_retri(
            offsets2, sidx2, uv2, bw2, s1_R, s1_t, s1_C,
            _brown_cam_tuple(cam1), scale,
            max_reproj_px=3.5, min_depth=1.0, min_ray_angle_deg=1.0, num_threads=args.threads,
        )
        offs_l = offsets2.tolist()
        sidx_l = sidx2.tolist()
        ov_l = ov2.tolist()
        for ti in np.flatnonzero(tv2).tolist():
            lo, hi = offs_l[ti], offs_l[ti + 1]
            good = [(shot_ids_order[sidx_l[k]], uv2[k]) for k in range(lo, hi) if ov_l[k]]
            pid = all_pids[ti]
            s2_pts[pid] = xyz2[ti]
            s2_obs[pid] = good
            n_s2_obs += len(good)
    else:
        for pid in all_pids:
            obs_dict = tm.get_track_observations(pid)
            rays = []
            sids_pts = []
            for sid, o in obs_dict.items():
                if sid not in poses1:
                    continue
                b_cam = cam1.pixel_bearing(o.point)
                d = shot_R_T[sid] @ b_cam
                rays.append((shot_C[sid], d))
                sids_pts.append((sid, o.point))
            if len(rays) < 2:
                continue
            X = triangulate_linear(rays)
            if X is None or not np.all(np.isfinite(X)):
                continue
            good = []
            dirs = []
            for sid, pt2d in sids_pts:
                Xc = poses1[sid].transform(X)
                if Xc[2] <= 1.0:
                    continue
                pr = cam1.project(Xc)
                if math.hypot(pr[0] - pt2d[0], pr[1] - pt2d[1]) * scale < 3.5:
                    good.append((sid, pt2d))
                    v = X - shot_C[sid]
                    vn = np.linalg.norm(v)
                    if vn > 1e-6:
                        dirs.append(v / vn)
            if len(good) < 2 or len(dirs) < 2:
                continue
            ok_ang = False
            for i in range(len(dirs)):
                for j in range(i + 1, len(dirs)):
                    if float(np.dot(dirs[i], dirs[j])) < cos_min_ang:
                        ok_ang = True
                        break
                if ok_ang:
                    break
            if not ok_ang:
                continue
            s2_pts[pid] = X
            s2_obs[pid] = good
            n_s2_obs += len(good)

    print(f"[Stage 2] Re-triangulated {len(s2_pts):,} clean 3D pts ({n_s2_obs:,} obs) in {time.time() - t2:.1f}s")

    # Scale gps_sd by 1/sqrt(n_s2_obs / n_s1_obs) with safe lower floor (>= 0.25 m)
    gps_sd_s2 = compute_stage2_gps_sd(
        args.gps_sd, n_s1_obs, n_s2_obs, min_gps_sd=args.min_stage2_gps_sd
    )
    print(f"[Stage 2] Running full-graph SPARSE_SCHUR BA (gps_sd={gps_sd_s2:.3f}m, matched weight to Stage 1)...")

    def _run_stage2_ba(outlier_z_flights: set[str], init_poses: dict, init_pts: dict) -> Any:
        ba = pybundle.BundleAdjuster()
        ba.add_camera(cid, cam1, cam1, True)  # Camera locked to Stage-1 converged Brown K
        added_rc_l = set()
        for sid, shot in r0.shots.items():
            if shot.rig_camera_id not in added_rc_l:
                ba.add_rig_camera(shot.rig_camera_id, shot.rig_camera.pose, shot.rig_camera.pose, True)
                added_rc_l.add(shot.rig_camera_id)
            ba.add_rig_instance(shot.rig_instance_id, init_poses[sid], {sid: cid}, {sid: shot.rig_camera_id}, False)
            if shot.metadata.gps_position.has_value:
                gps = shot.metadata.gps_position.value
                fl = shot_flight_map.get(sid, "F0")
                z_sd = min(0.5, gps_sd_s2) if fl in outlier_z_flights else gps_sd_s2
                ba.add_rig_instance_position_prior(shot.rig_instance_id, gps, [gps_sd_s2, gps_sd_s2, z_sd], "gps")
        for pid, X in init_pts.items():
            ba.add_point(pid, X, False)
            for sid, pt2d in s2_obs[pid]:
                ba.add_point_projection_observation(sid, pid, pt2d, 0.004)
        ba.set_num_threads(args.threads)
        ba.set_max_num_iterations(args.stage2_max_iters)
        ba.set_linear_solver_type("SPARSE_SCHUR")
        ba.set_point_projection_loss_function("SoftLOneLoss", 1.0)
        ba.run()
        return ba

    t3 = time.time()
    ba2 = _run_stage2_ba(set(), poses1, s2_pts)
    rep2 = ba2.brief_report().strip()
    print(f"[Stage 2] Full BA done in {time.time() - t3:.1f}s!")
    print(" ", rep2)

    # Per-flight Z - DTM (or shot Z - GPS_Z fallback) coherence check & 1-pass vertical tighten
    dtm_cand = args.dtm_gpkg
    if not dtm_cand:
        for p_dtm in ("/geo/DSM/israelDTM.gpkg", "/data/geo-resources/DSM/israelDTM.gpkg"):
            if os.path.isfile(p_dtm):
                dtm_cand = p_dtm
                break
    per_fl_z_meds: dict[str, float] = {}
    z_check_source = "gps_dz"
    coords_path = os.path.join(os.path.dirname(osfm_dir), "odm_georeferencing", "coords.txt")
    if dtm_cand and os.path.isfile(dtm_cand) and os.path.isfile(coords_path):
        try:
            with open(coords_path, "r") as cf:
                clines = [ln.strip() for ln in cf if ln.strip()]
            e0_c, n0_c = [float(x) for x in clines[1].split()[:2]]
            ref_alt = float(getattr(r0.reference, "alt", 0.0))
            fl_pts: dict[str, list[np.ndarray]] = {}
            for pid in s2_pts:
                X = np.asarray(ba2.get_point(pid).p, dtype=np.float64)
                if not np.all(np.isfinite(X)):
                    continue
                fls = {shot_flight_map.get(sid, "F0") for sid, _ in s2_obs[pid]}
                for fl in fls:
                    lst = fl_pts.setdefault(fl, [])
                    if len(lst) < 8000:
                        lst.append(X)
            for fl, pts_l in sorted(fl_pts.items()):
                if len(pts_l) < 50:
                    continue
                arr = np.asarray(pts_l, dtype=np.float64)
                utm_xy = np.column_stack([e0_c + arr[:, 0], n0_c + arr[:, 1]])
                dtm_z = _sample_dtm_z(dtm_cand, utm_xy)
                if dtm_z is not None:
                    ok_z = np.isfinite(dtm_z)
                    if int(np.sum(ok_z)) >= 50:
                        per_fl_z_meds[fl] = float(np.median((arr[ok_z, 2] + ref_alt) - dtm_z[ok_z]))
            if len(per_fl_z_meds) >= 2:
                z_check_source = "dtm_pts"
        except Exception as exc:
            print(f"[Stage 2] WARNING: DTM coherence sampling failed ({exc}); falling back to GPS dZ")

    if len(per_fl_z_meds) < 2:
        fl_dzs: dict[str, list[float]] = {}
        for sid, shot in r0.shots.items():
            if not shot.metadata.gps_position.has_value:
                continue
            fl = shot_flight_map.get(sid, "F0")
            C_f = ba2.get_rig_instance_pose(shot.rig_instance_id).get_origin()
            fl_dzs.setdefault(fl, []).append(float(C_f[2] - shot.metadata.gps_position.value[2]))
        per_fl_z_meds = {fl: float(np.median(vs)) for fl, vs in fl_dzs.items() if len(vs) >= 5}

    z_spread_m, z_outliers = detect_z_outlier_flights(per_fl_z_meds, max_spread_m=1.5)
    print(
        f"[Stage 2] Per-flight Z coherence ({z_check_source}): spread={z_spread_m:.3f}m "
        f"meds={ {k: round(v, 3) for k, v in sorted(per_fl_z_meds.items())} }"
    )
    if z_outliers:
        print(
            f"[Stage 2] Per-flight Z spread {z_spread_m:.3f}m > 1.5m — tightening vertical GPS SD "
            f"(0.5m) on outlier flight(s) {z_outliers} and re-running Stage 2 SPARSE_SCHUR BA once..."
        )
        poses2_init = {sid: ba2.get_rig_instance_pose(shot.rig_instance_id) for sid, shot in r0.shots.items()}
        pts2_init = {pid: np.asarray(ba2.get_point(pid).p, dtype=np.float64) for pid in s2_pts}
        t3b = time.time()
        ba2 = _run_stage2_ba(set(z_outliers), poses2_init, pts2_init)
        rep2 = ba2.brief_report().strip()
        print(f"[Stage 2b] Z-tightened Full BA done in {time.time() - t3b:.1f}s!")
        print(" ", rep2)

    # Final clean topocentric reconstruction (< 3.0 px & >= 1.0 deg ray angle)
    r_out = types.Reconstruction()
    r_out.reference = r0.reference
    r_out.add_camera(cam1)
    for rcid, rc in r0.rig_cameras.items():
        r_out.add_rig_camera(rc)
    for sid, shot in r0.shots.items():
        pose_f = ba2.get_rig_instance_pose(shot.rig_instance_id)
        s_new = r_out.create_shot(sid, cid, pose_f)
        s_new.metadata = shot.metadata
        s_new.metadata.gps_accuracy.value = args.gps_sd

    kept_pts = 0
    reerrs = []
    if use_fast_cpp and len(s2_pts) > 0:
        s2_pids = list(s2_pts.keys())
        sid_to_i = {sid: i for i, sid in enumerate(shot_ids_order)}
        sf_R = np.array([r_out.shots[sid].pose.get_rotation_matrix() for sid in shot_ids_order], dtype=np.float64)
        sf_t = np.array([r_out.shots[sid].pose.translation for sid in shot_ids_order], dtype=np.float64)
        sf_C = np.array([r_out.shots[sid].pose.get_origin() for sid in shot_ids_order], dtype=np.float64)
        xyz_f = np.array([ba2.get_point(pid).p for pid in s2_pids], dtype=np.float64)
        offsets3 = np.zeros(len(s2_pids) + 1, dtype=np.int32)
        sidx3_l = []
        uv3_l = []
        for i, pid in enumerate(s2_pids):
            obs_l = s2_obs[pid]
            offsets3[i + 1] = offsets3[i] + len(obs_l)
            for sid, pt2d in obs_l:
                sidx3_l.append(sid_to_i[sid])
                uv3_l.append(pt2d)
        sidx3 = np.asarray(sidx3_l, dtype=np.int32)
        uv3 = np.asarray(uv3_l, dtype=np.float64)
        tv3, ov3, errs3 = _fast_s3_filter(
            offsets3, xyz_f, sidx3, uv3, sf_R, sf_t, sf_C,
            _brown_cam_tuple(cam1), scale,
            max_reproj_px=3.0, min_depth=1.0, min_ray_angle_deg=1.0, num_threads=args.threads,
        )
        offs3_l = offsets3.tolist()
        ov3_l = ov3.tolist()
        for ti in np.flatnonzero(tv3).tolist():
            pid = s2_pids[ti]
            pt_obj = r_out.create_point(pid, xyz_f[ti])
            pt_obj.color = r0.points[pid].color
            kept_pts += 1
            if kept_pts <= 150000:
                lo, hi = offs3_l[ti], offs3_l[ti + 1]
                for k in range(lo, hi):
                    if ov3_l[k]:
                        reerrs.append(float(errs3[k]))
    else:
        for pid in s2_pts:
            X = np.array(ba2.get_point(pid).p, dtype=np.float64)
            if not np.all(np.isfinite(X)):
                continue
            good_n = 0
            dirs = []
            pt_errs = []
            for sid, pt2d in s2_obs[pid]:
                pose_f = r_out.shots[sid].pose
                Xc = pose_f.transform(X)
                if Xc[2] <= 1.0:
                    continue
                pr = cam1.project(Xc)
                e = math.hypot(pr[0] - pt2d[0], pr[1] - pt2d[1]) * scale
                if e < 3.0:
                    good_n += 1
                    pt_errs.append(e)
                    v = X - pose_f.get_origin()
                    vn = np.linalg.norm(v)
                    if vn > 1e-6:
                        dirs.append(v / vn)
            if good_n < 2 or len(dirs) < 2:
                continue
            ok_ang = False
            for i in range(len(dirs)):
                for j in range(i + 1, len(dirs)):
                    if float(np.dot(dirs[i], dirs[j])) < cos_min_ang:
                        ok_ang = True
                        break
                if ok_ang:
                    break
            if not ok_ang:
                continue
            pt_obj = r_out.create_point(pid, X)
            pt_obj.color = r0.points[pid].color
            kept_pts += 1
            if kept_pts <= 150000:
                reerrs.extend(pt_errs)

    # Prune any tiny residual fraction (<=2%) of physically invalid sky-pointing
    # (optical axis z = R[2,2] > 0) or inverted (camera up z = -R[1,2] < 0) shots
    # before writing the final reconstruction so they never corrupt dense/texturing.
    bad_orient_sids = []
    for sid, shot in list(r_out.shots.items()):
        Rm = shot.pose.get_rotation_matrix()
        if float(Rm[2, 2]) > 0.0 or float(Rm[1, 2]) > 0.0:
            bad_orient_sids.append(sid)
    if bad_orient_sids and len(bad_orient_sids) <= max(5, int(0.02 * len(r_out.shots))):
        bad_set = set(bad_orient_sids)
        for sid in bad_orient_sids:
            r_out.remove_shot(sid)
        # Drop any 3D points orphaned by shot removal (< 2 surviving shot observations),
        # otherwise opensfm export_visualsfm raises "Accessing invalid track ID".
        orphaned_pids = [
            pid
            for pid in list(r_out.points.keys())
            if sum(1 for s_id, _ in s2_obs.get(pid, ()) if s_id not in bad_set) < 2
        ]
        for pid in orphaned_pids:
            r_out.remove_point(pid)
        kept_pts = len(r_out.points)
        print(
            f"[Stage 2] Pruned {len(bad_orient_sids)} residual sky-pointing/inverted shot(s) "
            f"and {len(orphaned_pids):,} orphaned 3D pts: {bad_orient_sids[:8]}"
        )

    reerrs = np.array(reerrs, dtype=np.float64)
    print(
        f"\n[Final Clean Topocentric Recon] {len(r_out.shots)} shots, {kept_pts:,} pts | "
        f"reproj med={np.median(reerrs):.3f}px p90={np.percentile(reerrs, 90):.3f}px"
    )

    topo_path = os.path.join(osfm_dir, "reconstruction.selfcal.topo.json")
    with open(topo_path, "w") as fp:
        json.dump(io.reconstructions_to_json([r_out]), fp)
    shutil.copy2(topo_path, os.path.join(osfm_dir, "reconstruction.json"))
    print(f"Wrote {topo_path} and copied to opensfm/reconstruction.json")

    cam_dict = {
        cid: {
            "projection_type": "brown",
            "width": width,
            "height": height,
            "focal_x": float(cam1.focal),
            "focal_y": float(cam1.focal * cam1.aspect_ratio),
            "c_x": float(cam1.principal_point[0]),
            "c_y": float(cam1.principal_point[1]),
            "k1": float(cam1.k1),
            "k2": float(cam1.k2),
            "p1": float(cam1.p1),
            "p2": float(cam1.p2),
            "k3": float(cam1.k3),
        }
    }
    cam_dict_prior = {
        cid: {
            **cam_dict[cid],
            "focal_x_prior": float(cam1.focal),
            "focal_y_prior": float(cam1.focal * cam1.aspect_ratio),
            "c_x_prior": float(cam1.principal_point[0]),
            "c_y_prior": float(cam1.principal_point[1]),
            "k1_prior": float(cam1.k1),
            "k2_prior": float(cam1.k2),
            "p1_prior": float(cam1.p1),
            "p2_prior": float(cam1.p2),
            "k3_prior": float(cam1.k3),
        }
    }
    targets = [
        (os.path.join(osfm_dir, "camera_models.json"), cam_dict_prior),
        (os.path.join(osfm_dir, "camera_models_overrides.json"), cam_dict_prior),
        (args.cameras_selfcal_out, cam_dict),
        (args.cameras_main_out, cam_dict),
    ]
    for p, d in targets:
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        with open(p, "w") as fp:
            json.dump(d, fp, indent=2)

    meta_out = os.path.join(osfm_dir, "selfcal_ba_summary.json")
    with open(meta_out, "w") as fp:
        json.dump(
            {
                "shots": len(r_out.shots),
                "initial_points": len(r0.points),
                "stage1_points": len(s1_obs),
                "stage1_obs": n_s1_obs,
                "stage1_recovered_stale_points": stage1_recovered,
                "stage1a_report": rep1a,
                "stage1_report": rep1,
                "stage1_camera_sanity": sanity_metrics,
                "stage2_points_input": len(s2_pts),
                "stage2_obs": n_s2_obs,
                "stage2_report": rep2,
                "final_points": kept_pts,
                "gps_sd_stage1_m": args.gps_sd,
                "gps_sd_stage2_m": round(gps_sd_s2, 4),
                "reproj_sample_med_px": round(float(np.median(reerrs)), 4),
                "reproj_sample_p90_px": round(float(np.percentile(reerrs, 90)), 4),
                "converged_camera": cam_dict[cid],
                "elapsed_sec": round(time.time() - t0, 2),
            },
            fp,
            indent=2,
        )
    print(f"Updated camera models & wrote summary to {meta_out}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

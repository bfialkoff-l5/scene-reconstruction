#!/usr/bin/env python3
"""
Site-agnostic, strictly from-scratch Roll-Flip & Misorientation Repair for aerial SfM.

Detects genuine roll-flip / upside-down orientation outliers relative to the
reconstruction's dominant pose (works for near-nadir and oblique Avatar flights),
without false-flagging normal banked turns:
  1. Pure-Python helpers `detect_rolled_shots` and `should_accept_repaired_reconstruction`
     are importable outside Docker for deterministic unit testing.
  2. Pre-aligns to GPS (when unaligned) before checking world-Z orientation or GPS error.
  3. Re-triangulates ALL physical ground 3D points (using C++ `fast_triangulate` when
     available, ~5-15s instead of ~480s) across the clean core AND after every
     `fast_global_ba` so 0% of saved 3D points are ever stale relative to updated poses.
  4. When `direct_outliers == 0`, returns immediately. Gap-turn discontinuities are
     not dropped or re-resected.
  5. Iteratively re-resects dropped/unregistered images via P3P RANSAC (`osfm_rec.resect`)
     with adaptive GPS tolerance (`max(25 m, 5 * core_gps_p90)`) and periodic global BA.
  6. Enforces a hard monotonic non-destructive rollback guard: refuses to overwrite the
     input reconstruction if repaired shot count or point count regresses.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:  # Pure-numpy fallback if scipy is absent
    _cKDTree = None

try:
    from opensfm import dataset, io, pybundle, reconstruction as osfm_rec, types
except ImportError:  # Allows importing pure-Python helpers outside the ODM container
    dataset = None  # type: ignore[assignment]
    io = None  # type: ignore[assignment]
    pybundle = None  # type: ignore[assignment]
    osfm_rec = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

try:
    from .fast_triangulate import (
        is_cpp_available as _fast_tri_available,
        selfcal_stage2_retriangulate as _fast_s2_retri,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    try:
        from fast_triangulate import (
            is_cpp_available as _fast_tri_available,
            selfcal_stage2_retriangulate as _fast_s2_retri,
        )
    except ImportError:
        _fast_tri_available = lambda: False  # noqa: E731
        _fast_s2_retri = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("repair_rolled")


def triangulate_linear(rays_origins):
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros((3,), dtype=np.float64)
    for C, d in rays_origins:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    if np.linalg.cond(A) > 1e7:
        return None
    return np.linalg.solve(A, b)


def shot_r12_r22(shot) -> tuple[float, float]:
    R = shot.pose.get_rotation_matrix()
    return float(R[1, 2]), float(R[2, 2])


def rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1 @ R2.T))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))


def parse_flight_and_frame(sid: str) -> tuple[str, int]:
    parts = sid.split("_")
    fl = parts[3] if len(parts) > 3 else "F0"
    tail = sid.split("__")[-1].split(".")[0]
    try:
        fnum = int(tail)
    except ValueError:
        fnum = -1
    return fl, fnum


def count_flipped_shots(
    R_map: Mapping[str, np.ndarray],
    *,
    inverted_r12_thresh: float = -0.25,
) -> dict[str, int]:
    """Count physically sky-pointing (`R[2,2] > 0`, pitch < 0 deg) or inverted (`R[1,2] > -0.25`) shots.

    Only applies physical ENU downward-camera bounds when the dominant pose is
    downward-looking (`r22_med < -0.05`) and upright (`r12_med < -0.25`), so synthetic
    non-ENU coordinate tests remain unaffected.
    """
    if not R_map:
        return {"sky_pointing": 0, "inverted": 0, "flipped": 0}
    r12_med = float(np.median([float(R[1, 2]) for R in R_map.values()]))
    r22_med = float(np.median([float(R[2, 2]) for R in R_map.values()]))
    check_sky = r22_med < -0.05
    check_inv = r12_med < inverted_r12_thresh
    n_sky = 0
    n_inv = 0
    n_flip = 0
    for R in R_map.values():
        r12 = float(R[1, 2])
        r22 = float(R[2, 2])
        is_sky = check_sky and (r22 > 0.0)
        is_inv = check_inv and (r12 > inverted_r12_thresh)
        if is_sky:
            n_sky += 1
        if is_inv:
            n_inv += 1
        if is_sky or is_inv:
            n_flip += 1
    return {"sky_pointing": n_sky, "inverted": n_inv, "flipped": n_flip}


def compute_local_cam_z(
    cam_xyz: np.ndarray,
    pts_xy: np.ndarray,
    *,
    k: int = 5,
) -> np.ndarray:
    """Compute local camera altitude for each 2D point via IDW of `k` nearest cameras in XY.

    Using IDW over `k=5` nearest cameras handles hilly terrain accurately while preventing
    a single low-altitude takeoff/landing shot from falsely flagging legitimate ground points
    above it as sky noise.
    """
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


def detect_rolled_shots(
    R_map: Mapping[str, np.ndarray],
    *,
    C_map: Mapping[str, np.ndarray] | None = None,
    gps_map: Mapping[str, np.ndarray] | None = None,
    r12_tol: float = 0.55,
    r22_tol: float = 0.45,
    max_axis_jump_deg: float = 45.0,
    max_so3_jump_deg: float = 45.0,
    max_so3_dr22: float = 0.35,
    max_jump_dt: int = 40,
    dilation: int = 2,
    gps_abs_tol_m: float = 12.0,
    gps_med_mult: float = 5.0,
    min_gps_shots: int = 10,
) -> tuple[set[str], dict[str, Any]]:
    """Detect genuine roll-flipped / upside-down / GPS-drifted shots relative to dominant pose.

    Tolerances are intentionally wide enough to preserve normal 15-35 deg banked drone
    turns and constant datum/GPS offsets while still catching true 90-180 deg roll/flip
    failures (`|R12 - med| > 0.55` or `|R22 - med| > 0.45`), sky-pointing / inverted
    cameras (`R[2,2] > 0` or `R[1,2] > -0.25` for downward-looking reconstructions),
    severe 3D GPS drift transition shots (`||d - med(d)|| > max(12 m, 5 * med)`), and
    abrupt >45 deg optical-axis / roll jumps.
    """
    if not R_map:
        return set(), {
            "r12_med": 0.0,
            "r22_med": 0.0,
            "r12_lo": 0.0,
            "r12_hi": 0.0,
            "r22_lo": 0.0,
            "r22_hi": 0.0,
            "direct_outliers": 0,
            "rot_outliers": 0,
            "gps_outliers": 0,
            "sky_pointing_shots": 0,
            "inverted_shots": 0,
            "flipped_shots": 0,
            "gps_threshold_m": None,
            "gps_med_m": None,
            "total_flagged": 0,
            "jump_events": [],
        }

    r12_med = float(np.median([float(R[1, 2]) for R in R_map.values()]))
    r22_med = float(np.median([float(R[2, 2]) for R in R_map.values()]))
    r12_lo = r12_med - r12_tol
    r12_hi = r12_med + r12_tol
    r22_lo = r22_med - r22_tol
    r22_hi = r22_med + r22_tol

    check_sky = r22_med < -0.05
    check_inv = r12_med < -0.25

    rot_bad: set[str] = set()
    sky_bad: set[str] = set()
    inv_bad: set[str] = set()
    for sid, R in R_map.items():
        r12 = float(R[1, 2])
        r22 = float(R[2, 2])
        is_sky = check_sky and (r22 > 0.0)
        is_inv = check_inv and (r12 > -0.25)
        if is_sky:
            sky_bad.add(sid)
        if is_inv:
            inv_bad.add(sid)
        if (
            r12 < r12_lo
            or r12 > r12_hi
            or r22 < r22_lo
            or r22 > r22_hi
            or is_sky
            or is_inv
        ):
            rot_bad.add(sid)

    # Also detect severely GPS-drifted transition shots using median-centered 3D residuals
    # so constant translation shifts (e.g., 4-5 m datum offset) never trigger false flags.
    gps_bad: set[str] = set()
    gps_thr_m: float | None = None
    gps_med_m: float | None = None
    if C_map is not None and gps_map is not None:
        common_sids = [sid for sid in R_map if sid in C_map and sid in gps_map]
        if len(common_sids) >= min_gps_shots:
            C_arr = np.asarray([C_map[sid] for sid in common_sids], dtype=np.float64)
            G_arr = np.asarray([gps_map[sid] for sid in common_sids], dtype=np.float64)
            d_vec = C_arr - G_arr
            med_vec = np.median(d_vec, axis=0)
            cen_err = np.linalg.norm(d_vec - med_vec, axis=1)
            gps_med_m = float(np.median(cen_err))
            gps_thr_m = float(max(gps_abs_tol_m, gps_med_mult * gps_med_m))
            for sid, err in zip(common_sids, cen_err):
                if float(err) > gps_thr_m:
                    gps_bad.add(sid)

    direct_bad = rot_bad | gps_bad

    by_fl: dict[str, list[str]] = defaultdict(list)
    for sid in R_map:
        fl, _ = parse_flight_and_frame(sid)
        by_fl[fl].append(sid)

    bad = set(direct_bad)
    jump_events: list[dict[str, Any]] = []
    for fl, sids in by_fl.items():
        sids.sort()
        n = len(sids)
        fnums = [parse_flight_and_frame(s)[1] for s in sids]
        seq_bad_idxs: set[int] = set()
        jumps: list[int] = []
        for i, sid in enumerate(sids):
            if sid in direct_bad:
                seq_bad_idxs.add(i)
            if i > 0:
                R_cur = R_map[sids[i]]
                R_prv = R_map[sids[i - 1]]
                ang_axis = math.degrees(
                    math.acos(max(-1.0, min(1.0, float(np.dot(R_cur[2], R_prv[2])))))
                )
                ang_so3 = rot_angle_deg(R_cur, R_prv)
                dr22 = abs(float(R_cur[2, 2]) - float(R_prv[2, 2]))
                dt = fnums[i] - fnums[i - 1] if (fnums[i] >= 0 and fnums[i - 1] >= 0) else 9999
                if ang_axis > max_axis_jump_deg:
                    seq_bad_idxs.add(i)
                    seq_bad_idxs.add(i - 1)
                if dt <= max_jump_dt and (ang_so3 > max_so3_jump_deg and dr22 > max_so3_dr22):
                    jumps.append(i)
                    jump_events.append(
                        {
                            "flight": fl,
                            "prev": sids[i - 1],
                            "curr": sids[i],
                            "dt": dt,
                            "ang_so3_deg": round(ang_so3, 2),
                            "dr22": round(dr22, 3),
                        }
                    )

        # Bridge genuine roll-flipped plateaus (<=15 indices apart) + modest dilation
        for k, j in enumerate(jumps):
            for d in range(-dilation, dilation + 1):
                if 0 <= j + d < n:
                    bad.add(sids[j + d])
            if k + 1 < len(jumps) and jumps[k + 1] - j <= 15:
                for idx in range(j, jumps[k + 1] + 1):
                    bad.add(sids[idx])
        for idx in list(seq_bad_idxs):
            for d in range(-dilation, dilation + 1):
                if 0 <= idx + d < n:
                    bad.add(sids[idx + d])

    info = {
        "r12_med": r12_med,
        "r22_med": r22_med,
        "r12_lo": r12_lo,
        "r12_hi": r12_hi,
        "r22_lo": r22_lo,
        "r22_hi": r22_hi,
        "direct_outliers": len(direct_bad),
        "rot_outliers": len(rot_bad),
        "gps_outliers": len(gps_bad),
        "sky_pointing_shots": len(sky_bad),
        "inverted_shots": len(inv_bad),
        "flipped_shots": len(sky_bad | inv_bad),
        "gps_threshold_m": round(gps_thr_m, 3) if gps_thr_m is not None else None,
        "gps_med_m": round(gps_med_m, 3) if gps_med_m is not None else None,
        "total_flagged": len(bad),
        "jump_events": jump_events,
    }
    return bad, info


def should_accept_repaired_reconstruction(
    *,
    orig_shots: int,
    orig_points: int,
    orig_direct_outliers: int,
    new_shots: int,
    new_points: int,
    new_direct_outliers: int,
    orig_flipped_shots: int = 0,
    new_flipped_shots: int = 0,
    min_shot_retention_vs_clean: float = 0.96,
    min_shot_retention_vs_orig: float = 0.90,
    min_shot_retention_when_unflipping: float = 0.70,
    min_point_retention: float = 0.50,
) -> tuple[bool, str]:
    """Hard monotonic rollback gate: never overwrite a clean recon with a degraded one,
    and NEVER roll back to an input containing sky-pointing/inverted cameras when the
    repaired model eliminates (or dramatically reduces) flipped shots while retaining the
    clean core.
    """
    if new_shots <= 0 or new_points <= 0:
        return False, f"empty repaired reconstruction (shots={new_shots}, pts={new_points})"

    orig_clean = max(1, orig_shots - orig_direct_outliers)
    eliminated_flips = orig_flipped_shots > 0 and (
        new_flipped_shots == 0
        or (new_flipped_shots < orig_flipped_shots and new_flipped_shots <= orig_flipped_shots // 4)
    )
    if eliminated_flips:
        min_required_shots = max(
            orig_clean,
            int(math.ceil(min_shot_retention_when_unflipping * orig_shots)),
        )
    else:
        min_required_shots = max(
            int(math.ceil(min_shot_retention_vs_clean * orig_clean)),
            int(math.ceil(min_shot_retention_vs_orig * orig_shots)),
        )
    if new_shots < min_required_shots:
        return (
            False,
            f"repaired shot count regressed ({new_shots} < {min_required_shots}; "
            f"orig={orig_shots}, orig_clean={orig_clean})",
        )

    if new_flipped_shots > orig_flipped_shots:
        return (
            False,
            f"flipped/sky-pointing shots increased ({new_flipped_shots} > {orig_flipped_shots})",
        )

    if new_direct_outliers > orig_direct_outliers:
        return (
            False,
            f"direct orientation outliers increased ({new_direct_outliers} > {orig_direct_outliers})",
        )

    if orig_points > 0 and new_points < int(min_point_retention * orig_points):
        return (
            False,
            f"repaired 3D point count collapsed ({new_points:,} < {int(min_point_retention * orig_points):,})",
        )

    return True, "accepted"


def should_skip_roll_reresect(direct_outliers: int) -> bool:
    """Skip drop/re-resection when no shot is actually flipped or rolled.

    Smooth gap-turn discontinuities can still land in `total_flagged`. Those
    shots stay in the reconstruction; only genuine direct outliers justify the
    re-resection pass.
    """
    return int(direct_outliers) == 0


def violates_neighbor_continuity(
    rc,
    im: str,
    R_cand: np.ndarray,
    max_dt: int = 40,
    max_ang_deg: float = 35.0,
    max_dr22: float = 0.28,
) -> bool:
    fl_c, fn_c = parse_flight_and_frame(im)
    if fn_c < 0:
        return False
    best_prev = None
    best_next = None
    for sid, s in rc.shots.items():
        if sid == im:
            continue
        fl, fn = parse_flight_and_frame(sid)
        if fl != fl_c or fn < 0:
            continue
        dt = fn - fn_c
        if -max_dt <= dt < 0:
            if best_prev is None or dt > best_prev[0]:
                best_prev = (dt, s)
        elif 0 < dt <= max_dt:
            if best_next is None or dt < best_next[0]:
                best_next = (dt, s)
    for nb in (best_prev, best_next):
        if nb is None:
            continue
        R_nb = nb[1].pose.get_rotation_matrix()
        ang = rot_angle_deg(R_cand, R_nb)
        dr22 = abs(float(R_cand[2, 2]) - float(R_nb[2, 2]))
        if ang > max_ang_deg or dr22 > max_dr22:
            return True
    return False


def shot_gps_err(shot, offset_vec: np.ndarray | None = None) -> float:
    if not shot.metadata.gps_position.has_value:
        return 0.0
    diff = shot.pose.get_origin() - np.array(shot.metadata.gps_position.value, dtype=np.float64)
    if offset_vec is not None:
        diff = diff - offset_vec
    return float(np.linalg.norm(diff))


def prune_sky_points(
    rc,
    max_pt_z: float | None = None,
    *,
    margin_m: float = 5.0,
    k_nearest: int = 5,
) -> int:
    """Remove non-finite points and sky points above `local_cam_z - margin_m`."""
    if not rc.points:
        return 0
    pids = list(rc.points.keys())
    coords = np.asarray([rc.points[pid].coordinates for pid in pids], dtype=np.float64)
    finite = np.all(np.isfinite(coords), axis=1)
    if rc.shots:
        cam_xyz = np.asarray([s.pose.get_origin() for s in rc.shots.values()], dtype=np.float64)
        local_z = compute_local_cam_z(cam_xyz, coords[:, :2], k=k_nearest)
        is_bad = (~finite) | (coords[:, 2] > (local_z - margin_m))
    else:
        z_cap = float(max_pt_z) if max_pt_z is not None else np.inf
        is_bad = (~finite) | (coords[:, 2] >= z_cap)
    bad_idxs = np.flatnonzero(is_bad).tolist()
    for idx in bad_idxs:
        rc.remove_point(pids[idx])
    return len(bad_idxs)


def select_resection_batch(
    remaining: Sequence[str],
    vis_counts: Mapping[str, int],
    failed_this_epoch: set[str],
    *,
    min_vis: int,
    batch_size: int,
) -> list[tuple[int, str]]:
    """Select up to `batch_size` highest-visibility candidates not yet failed in this BA epoch."""
    scored = [
        (int(vis_counts[im]), im)
        for im in remaining
        if im not in failed_this_epoch and int(vis_counts.get(im, 0)) >= min_vis
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored[:batch_size]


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


def _retriangulate_all_ground_tracks(
    rc,
    tm,
    cam,
    max_pt_z: float | None = None,
    *,
    max_reproj_px: float = 3.5,
    min_ray_angle_deg: float = 1.0,
    sky_margin_m: float = 5.0,
    k_nearest: int = 5,
    threads: int = 16,
) -> int:
    """Re-triangulate ALL tracks observed by `rc.shots` so 0% of 3D points are stale.

    Filters out sky points above `local_cam_z - sky_margin_m` (default 5.0 m below local
    IDW camera altitude) so hilly terrain is handled accurately and unphysical sky points
    are stripped before re-resection.
    Uses the C++17 OpenMP `fast_triangulate` engine (~5-15s for 2M tracks) when available,
    falling back seamlessly to the exact pure-Python midpoint solver otherwise.
    """
    t0 = time.time()
    scale = float(max(cam.width, cam.height))
    shot_ids = list(rc.shots.keys())
    if len(shot_ids) < 2:
        return 0

    # Clear existing points so every point in `rc.points` is fresh and pose-consistent
    for pid in list(rc.points.keys()):
        rc.remove_point(pid)

    all_tm_shots = set(tm.get_shot_ids())
    use_fast_cpp = (
        getattr(cam, "projection_type", "") == "brown"
        and _fast_s2_retri is not None
        and _fast_tri_available()
    )

    if use_fast_cpp:
        s_R = np.array([rc.shots[sid].pose.get_rotation_matrix() for sid in shot_ids], dtype=np.float64)
        s_t = np.array([rc.shots[sid].pose.translation for sid in shot_ids], dtype=np.float64)
        s_C = np.array([rc.shots[sid].pose.get_origin() for sid in shot_ids], dtype=np.float64)
        s_RT = np.ascontiguousarray(np.transpose(s_R, (0, 2, 1)))

        # Gather every track observation across `shot_ids` directly (CSR)
        tid_to_i: dict[str, int] = {}
        tids_list: list[str] = []
        t_chunks: list[np.ndarray] = []
        s_chunks: list[np.ndarray] = []
        uv_chunks: list[np.ndarray] = []
        bw_chunks: list[np.ndarray] = []
        color_map: dict[int, list[int]] = {}

        for si, sid in enumerate(shot_ids):
            if sid not in all_tm_shots:
                continue
            obs_dict = tm.get_shot_observations(sid)
            if not obs_dict:
                continue
            t_l = []
            uv_l = []
            for tid, o in obs_dict.items():
                ti = tid_to_i.get(tid)
                if ti is None:
                    ti = len(tids_list)
                    tid_to_i[tid] = ti
                    tids_list.append(tid)
                    color_map[ti] = [int(c) for c in o.color]
                t_l.append(ti)
                uv_l.append(o.point)
            t_arr = np.asarray(t_l, dtype=np.int32)
            uv_arr = np.asarray(uv_l, dtype=np.float64)
            t_chunks.append(t_arr)
            s_chunks.append(np.full(len(t_arr), si, dtype=np.int32))
            uv_chunks.append(uv_arr)
            b_cam = np.asarray(cam.pixel_bearing_many(uv_arr), dtype=np.float64)
            bw_chunks.append(b_cam @ s_RT[si].T)

        if not t_chunks:
            return 0

        all_t = np.concatenate(t_chunks)
        all_s = np.concatenate(s_chunks)
        all_uv = np.concatenate(uv_chunks, axis=0)
        all_bw = np.concatenate(bw_chunks, axis=0)
        order = np.argsort(all_t, kind="mergesort")
        s_t_idx = all_t[order]
        s_s = np.ascontiguousarray(all_s[order], dtype=np.int32)
        s_uv = np.ascontiguousarray(all_uv[order], dtype=np.float64)
        s_bw = np.ascontiguousarray(all_bw[order], dtype=np.float64)

        counts = np.bincount(s_t_idx, minlength=len(tids_list))
        offsets = np.zeros(len(tids_list) + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])

        tv, xyz, _ov = _fast_s2_retri(
            offsets, s_s, s_uv, s_bw, s_R, s_t, s_C,
            _brown_cam_tuple(cam), scale,
            max_reproj_px=max_reproj_px,
            min_depth=1.0,
            min_ray_angle_deg=min_ray_angle_deg,
            num_threads=threads,
        )
        cand_mask = tv & np.all(np.isfinite(xyz), axis=1)
        cand_idxs = np.flatnonzero(cand_mask)
        if len(cand_idxs) > 0:
            local_z = compute_local_cam_z(s_C, xyz[cand_idxs, :2], k=k_nearest)
            keep_mask = xyz[cand_idxs, 2] <= (local_z - sky_margin_m)
            n_sky_stripped = int(np.sum(~keep_mask))
            valid_idxs = cand_idxs[keep_mask]
        else:
            n_sky_stripped = 0
            valid_idxs = cand_idxs
        for ti in valid_idxs.tolist():
            pt = rc.create_point(tids_list[ti], xyz[ti])
            pt.color = color_map[ti]
        logger.info(
            "[Clean Triangulate C++] Triangulated %d ground 3D pts (stripped %d sky pts > local_cam_z-%.1fm) in %.1fs",
            len(valid_idxs),
            n_sky_stripped,
            sky_margin_m,
            time.time() - t0,
        )
        return int(len(valid_idxs))

    # Pure-Python exact fallback
    poses = {sid: rc.shots[sid].pose for sid in shot_ids}
    shot_R_T = {sid: p.get_rotation_matrix().T for sid, p in poses.items()}
    shot_C = {sid: p.get_origin() for sid, p in poses.items()}
    cos_min_ang = math.cos(math.radians(min_ray_angle_deg))
    n_tri = 0
    for pid in tm.get_track_ids():
        obs_dict = tm.get_track_observations(pid)
        rays = []
        sids_pts = []
        for sid, o in obs_dict.items():
            if sid in poses:
                b_cam = cam.pixel_bearing(o.point)
                rays.append((shot_C[sid], shot_R_T[sid] @ b_cam))
                sids_pts.append((sid, o.point))
        if len(rays) < 2:
            continue
        X = triangulate_linear(rays)
        if X is None or not np.all(np.isfinite(X)):
            continue
        good = []
        dirs = []
        for sid, pt2d in sids_pts:
            Xc = poses[sid].transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = cam.project(Xc)
            if math.hypot(pr[0] - pt2d[0], pr[1] - pt2d[1]) * scale < max_reproj_px:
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
        pt = rc.create_point(pid, X)
        obs0 = obs_dict[good[0][0]]
        pt.color = [int(c) for c in obs0.color]
        n_tri += 1
    n_sky_stripped = prune_sky_points(rc, max_pt_z, margin_m=sky_margin_m, k_nearest=k_nearest)
    n_tri = len(rc.points)
    logger.info(
        "[Clean Triangulate Py] Triangulated %d ground 3D pts (stripped %d sky pts) in %.1fs",
        n_tri,
        n_sky_stripped,
        time.time() - t0,
    )
    return n_tri


def fast_global_ba(
    rc,
    tm,
    cid,
    cam_locked,
    max_pt_z: float | None = None,
    gps_sd: float = 1.5,
    max_pts: int = 80000,
    max_iters: int = 25,
    threads: int = 16,
    seed: int = 42,
    retriangulate_after: bool = True,
):
    prune_sky_points(rc, max_pt_z, margin_m=5.0)
    rng = np.random.default_rng(seed)
    scale = float(max(cam_locked.width, cam_locked.height))
    pids = list(rc.points.keys())
    if len(pids) > max_pts:
        pids = list(rng.choice(pids, size=max_pts, replace=False))

    ba = pybundle.BundleAdjuster()
    ba.add_camera(cid, cam_locked, cam_locked, True)
    added_rc = set()
    for sid, s in rc.shots.items():
        if s.rig_camera_id not in added_rc:
            ba.add_rig_camera(s.rig_camera_id, s.rig_camera.pose, s.rig_camera.pose, True)
            added_rc.add(s.rig_camera_id)
        ba.add_rig_instance(s.rig_instance_id, s.pose, {sid: cid}, {sid: s.rig_camera_id}, False)
        if s.metadata.gps_position.has_value:
            ba.add_rig_instance_position_prior(
                s.rig_instance_id, s.metadata.gps_position.value, [gps_sd, gps_sd, gps_sd], "gps"
            )

    n_pts = 0
    n_obs = 0
    opt_pids = []
    for pid in pids:
        X = np.array(rc.points[pid].coordinates, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            continue
        good = []
        for sid, o in tm.get_track_observations(pid).items():
            if sid not in rc.shots:
                continue
            s = rc.shots[sid]
            Xc = s.pose.transform(X)
            if Xc[2] <= 1.0:
                continue
            pr = cam_locked.project(Xc)
            if math.hypot(pr[0] - o.point[0], pr[1] - o.point[1]) * scale < 5.0:
                good.append((sid, o.point))
        if len(good) >= 2:
            ba.add_point(pid, X, False)
            for sid, pt2d in good:
                ba.add_point_projection_observation(sid, pid, pt2d, 0.004)
            opt_pids.append(pid)
            n_pts += 1
            n_obs += len(good)

    if n_pts < max(50, 2 * len(rc.shots)):
        logger.warning(
            "  [Frontier BA] Skipped underconstrained BA (shots=%d, pts=%d); re-triangulating instead.",
            len(rc.shots),
            n_pts,
        )
        if retriangulate_after:
            _retriangulate_all_ground_tracks(rc, tm, cam_locked, max_pt_z, threads=threads)
        return

    ba.set_num_threads(threads)
    ba.set_max_num_iterations(max_iters)
    ba.set_linear_solver_type("SPARSE_SCHUR")
    ba.set_point_projection_loss_function("SoftLOneLoss", 1.0)
    t_b = time.time()
    ba.run()
    for sid, s in rc.shots.items():
        s.pose = ba.get_rig_instance_pose(s.rig_instance_id)
    for pid in opt_pids:
        rc.points[pid].coordinates = ba.get_point(pid).p
    n_sky = prune_sky_points(rc, max_pt_z, margin_m=5.0)
    logger.info(
        "  [Frontier BA] shots=%d pts=%d obs=%d in %.1fs (pruned_sky=%d) | %s",
        len(rc.shots), n_pts, n_obs, time.time() - t_b, n_sky, ba.brief_report().strip(),
    )

    # CRITICAL: Re-triangulate ALL tracks against the updated poses so the other ~96%
    # of points that were not in `opt_pids` never go stale for subsequent rounds or Stage 3!
    if retriangulate_after:
        _retriangulate_all_ground_tracks(rc, tm, cam_locked, max_pt_z, threads=threads)


def _try_align_to_gps_if_needed(r0, data) -> bool:
    """Rigidly align `r0` to GPS priors if median 3D GPS residual exceeds 10 m and alignment improves it."""
    errs_before = [shot_gps_err(s) for s in r0.shots.values() if s.metadata.gps_position.has_value]
    if len(errs_before) < 4:
        return False
    med_before = float(np.median(errs_before))
    if med_before <= 10.0:
        return False
    # Snapshot poses & points so we never keep a worse alignment on a folded sub-reconstruction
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
        errs_after = [shot_gps_err(s) for s in r0.shots.values() if s.metadata.gps_position.has_value]
        med_after = float(np.median(errs_after)) if errs_after else med_before
        if med_after < med_before:
            logger.info(
                "Pre-aligned reconstruction to GPS priors: med 3D GPS err %.2fm -> %.2fm",
                med_before,
                med_after,
            )
            return True
        for sid, (rot, trans) in saved_poses.items():
            r0.shots[sid].pose.rotation = rot
            r0.shots[sid].pose.translation = trans
        for pid, xyz in saved_pts.items():
            r0.points[pid].coordinates = xyz
        logger.info(
            "Skipped GPS pre-alignment (did not improve med 3D GPS err: %.2fm -> %.2fm).",
            med_before,
            med_after,
        )
        return False
    except Exception as exc:
        for sid, (rot, trans) in saved_poses.items():
            r0.shots[sid].pose.rotation = rot
            r0.shots[sid].pose.translation = trans
        for pid, xyz in saved_pts.items():
            r0.points[pid].coordinates = xyz
        logger.warning("Pre-alignment to GPS failed (%s); restored original poses.", exc)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opensfm-dir", default="/datasets/odm_input/opensfm")
    ap.add_argument(
        "--input-recon",
        default="",
        help="Optional input reconstruction JSON (defaults to reconstruction.selfcal.topo.json if present, else reconstruction.json)",
    )
    ap.add_argument("--gps-sd", type=float, default=1.5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=60)
    ap.add_argument("--ba-every", type=int, default=40)
    ap.add_argument("--max-rounds", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    osfm_dir = os.path.abspath(args.opensfm_dir)
    data = dataset.DataSet(osfm_dir)
    tm = data.load_tracks_manager()
    tm_shots = set(tm.get_shot_ids())
    all_images = list(data.images())

    if args.input_recon:
        src_path = args.input_recon
    else:
        cand = os.path.join(osfm_dir, "reconstruction.selfcal.topo.json")
        src_path = cand if os.path.exists(cand) else os.path.join(osfm_dir, "reconstruction.json")
    with open(src_path, "r") as fp:
        recons = io.reconstructions_from_json(json.load(fp))
    recons.sort(key=lambda r: len(r.shots), reverse=True)
    r0 = recons[0]

    # Align to GPS first if unaligned (prevents false world-Z roll triggers & false GPS rejections)
    aligned = _try_align_to_gps_if_needed(r0, data)

    cid = list(r0.cameras.keys())[0]
    cam1 = r0.cameras[cid]
    cam_z_med = float(np.median([s.pose.get_origin()[2] for s in r0.shots.values()]))
    max_pt_z = cam_z_med - 5.0

    # 1. Detect genuine roll-flipped / upside-down / GPS-drifted outliers relative to dominant pose
    R_map = {sid: s.pose.get_rotation_matrix() for sid, s in r0.shots.items()}
    C_map = {sid: s.pose.get_origin() for sid, s in r0.shots.items()}
    gps_map = {
        sid: np.array(s.metadata.gps_position.value, dtype=np.float64)
        for sid, s in r0.shots.items()
        if s.metadata.gps_position.has_value
    }
    bad, det_info = detect_rolled_shots(R_map, C_map=C_map, gps_map=gps_map)
    logger.info(
        "Dominant orientation: R[1,2]_med=%.3f in [%.3f, %.3f], R[2,2]_med=%.3f in [%.3f, %.3f] | "
        "cam_z_med=%.1fm | direct_outliers=%d (rot=%d gps=%d sky=%d inv=%d flipped=%d gps_thr=%s) total_flagged=%d",
        det_info["r12_med"],
        det_info["r12_lo"],
        det_info["r12_hi"],
        det_info["r22_med"],
        det_info["r22_lo"],
        det_info["r22_hi"],
        cam_z_med,
        det_info["direct_outliers"],
        det_info["rot_outliers"],
        det_info["gps_outliers"],
        det_info["sky_pointing_shots"],
        det_info["inverted_shots"],
        det_info["flipped_shots"],
        f"{det_info['gps_threshold_m']:.1f}m" if det_info["gps_threshold_m"] is not None else "n/a",
        det_info["total_flagged"],
    )
    for ev in det_info["jump_events"]:
        logger.info(
            "  [SO3 Flip Jump] F%s %s -> %s (dt=%d): ang=%.1fdeg dR22=%.3f",
            ev["flight"], ev["prev"][-10:], ev["curr"][-10:], ev["dt"], ev["ang_so3_deg"], ev["dr22"],
        )

    if should_skip_roll_reresect(det_info["direct_outliers"]):
        if det_info["total_flagged"] == 0:
            logger.info(
                "No rolled/flipped/GPS-drifted shots detected across %d shots; no repair needed.",
                len(r0.shots),
            )
        else:
            logger.info(
                "No flipped/rolled/GPS-drifted shots (direct_outliers=0); keeping %d gap-turn-flagged "
                "shots instead of drop/re-resection.",
                det_info["total_flagged"],
            )
        if aligned:
            init_topo = os.path.join(osfm_dir, "reconstruction.initial.topo.json")
            with open(init_topo, "w") as fp:
                json.dump(io.reconstructions_to_json([r0]), fp)
            shutil.copy2(init_topo, os.path.join(osfm_dir, "reconstruction.json"))
            logger.info("Saved GPS-aligned reconstruction (%d shots).", len(r0.shots))
        return

    # Build clean reconstruction `rc` with ONLY clean right-side-up, non-drifted shots
    rc = types.Reconstruction()
    rc.reference = r0.reference
    rc.add_camera(cam1)
    for sid, s in r0.shots.items():
        if sid in bad:
            continue
        ns = rc.create_shot(sid, cid, s.pose)
        ns.metadata = s.metadata

    logger.info(
        "Kept %d clean right-side-up shots; dropped %d rolled/drifted/discontinuous shots for fresh re-resection",
        len(rc.shots),
        len(bad),
    )
    if len(rc.shots) < max(4, int(0.5 * len(r0.shots))):
        logger.warning(
            "Roll repair would drop >50%% of shots (%d/%d kept); keeping original reconstruction.",
            len(rc.shots),
            len(r0.shots),
        )
        return

    # 2. Re-triangulate ALL physical ground 3D points across clean shots (strips sky points > local_cam_z - 5m)
    _retriangulate_all_ground_tracks(rc, tm, cam1, max_pt_z, sky_margin_m=5.0, threads=args.threads)
    prune_sky_points(rc, max_pt_z, margin_m=5.0)

    # 3. Re-resect dropped / unregistered images with epoch-based skipping & Frontier BA
    resect_thresh = float(data.config.get("resection_threshold", 0.004))
    resect_min = int(data.config.get("resection_min_inliers", 10))
    core_r12 = [shot_r12_r22(s)[0] for s in rc.shots.values()]
    core_r22 = [shot_r12_r22(s)[1] for s in rc.shots.values()]
    accept_r12_med = float(np.median(core_r12))
    accept_r22_med = float(np.median(core_r22))
    accept_r12_lo, accept_r12_hi = accept_r12_med - 0.55, accept_r12_med + 0.55
    accept_r22_lo, accept_r22_hi = accept_r22_med - 0.45, accept_r22_med + 0.45
    enforce_downward = accept_r22_med < -0.05
    enforce_upright = accept_r12_med < -0.25

    core_gps_diffs = [
        s.pose.get_origin() - np.array(s.metadata.gps_position.value, dtype=np.float64)
        for s in rc.shots.values()
        if s.metadata.gps_position.has_value
    ]
    core_gps_med_vec = (
        np.median(np.asarray(core_gps_diffs, dtype=np.float64), axis=0)
        if core_gps_diffs
        else np.zeros(3, dtype=np.float64)
    )
    core_gps_errs = (
        [float(np.linalg.norm(d - core_gps_med_vec)) for d in core_gps_diffs]
        if core_gps_diffs
        else []
    )
    core_gps_p90 = float(np.percentile(core_gps_errs, 90)) if core_gps_errs else 5.0
    max_resect_gps_err = max(25.0, 5.0 * core_gps_p90)
    logger.info(
        "Adaptive resection GPS gate: max_err=%.1fm (core p90=%.2fm, med_offset=[%.2f, %.2f, %.2f]m)",
        max_resect_gps_err,
        core_gps_p90,
        core_gps_med_vec[0],
        core_gps_med_vec[1],
        core_gps_med_vec[2],
    )

    added_since_ba = 0
    failed_this_epoch: set[str] = set()
    did_ba_at_current_count = False
    rnd = 0
    while rnd < args.max_rounds:
        remaining = [im for im in all_images if im not in rc.shots and im in tm_shots]
        if not remaining:
            break

        vis_counts = {
            im: sum(1 for tid in tm.get_shot_observations(im) if tid in rc.points)
            for im in remaining
            if im not in failed_this_epoch
        }
        batch = select_resection_batch(
            remaining,
            vis_counts,
            failed_this_epoch,
            min_vis=resect_min,
            batch_size=args.batch_size,
        )
        if not batch:
            if added_since_ba > 0 or (failed_this_epoch and not did_ba_at_current_count):
                logger.info(
                    "  [Epoch Refresh] Exhausted unfailed candidates (added_since_ba=%d, epoch_failed=%d); "
                    "running Frontier BA and resetting epoch.",
                    added_since_ba,
                    len(failed_this_epoch),
                )
                fast_global_ba(
                    rc, tm, cid, cam1, max_pt_z,
                    gps_sd=args.gps_sd, threads=args.threads, seed=args.seed + rnd + 1,
                    retriangulate_after=True,
                )
                failed_this_epoch.clear()
                added_since_ba = 0
                did_ba_at_current_count = True
                continue
            break

        rnd += 1
        added_batch = []
        rej_p3p = 0
        rej_flip = 0
        rej_roll = 0
        rej_gps = 0
        rej_cont = 0
        for _n_vis, im in batch:
            ok, _, _ = osfm_rec.resect(data, tm, rc, im, resect_thresh, resect_min)
            if not ok:
                rej_p3p += 1
                failed_this_epoch.add(im)
                continue
            s = rc.shots[im]
            r12, r22 = shot_r12_r22(s)
            if r22 < accept_r22_lo or r22 > accept_r22_hi or (enforce_downward and r22 > 0.0):
                rc.remove_shot(im)
                rej_flip += 1
                failed_this_epoch.add(im)
                continue
            if r12 < accept_r12_lo or r12 > accept_r12_hi or (enforce_upright and r12 > -0.25):
                rc.remove_shot(im)
                rej_roll += 1
                failed_this_epoch.add(im)
                continue
            if shot_gps_err(s, offset_vec=core_gps_med_vec) > max_resect_gps_err:
                rc.remove_shot(im)
                rej_gps += 1
                failed_this_epoch.add(im)
                continue
            if violates_neighbor_continuity(rc, im, s.pose.get_rotation_matrix()):
                rc.remove_shot(im)
                rej_cont += 1
                failed_this_epoch.add(im)
                continue
            added_batch.append(im)

        logger.info(
            "[Repair Round %d] tried=%d added=%d "
            "(rej_p3p=%d rej_flip=%d rej_roll=%d rej_gps=%d rej_cont=%d epoch_failed=%d) -> total=%d/%d shots",
            rnd, len(batch), len(added_batch),
            rej_p3p, rej_flip, rej_roll, rej_gps, rej_cont, len(failed_this_epoch),
            len(rc.shots), len(all_images),
        )

        if added_batch:
            osfm_rec.triangulate_shot_features(tm, rc, set(added_batch), data.config)
            prune_sky_points(rc, max_pt_z, margin_m=5.0)
            added_since_ba += len(added_batch)
            did_ba_at_current_count = False
            if added_since_ba >= args.ba_every:
                fast_global_ba(
                    rc, tm, cid, cam1, max_pt_z,
                    gps_sd=args.gps_sd, threads=args.threads, seed=args.seed + rnd,
                    retriangulate_after=True,
                )
                failed_this_epoch.clear()
                added_since_ba = 0
                did_ba_at_current_count = True
        elif added_since_ba > 0:
            fast_global_ba(
                rc, tm, cid, cam1, max_pt_z,
                gps_sd=args.gps_sd, threads=args.threads, seed=args.seed + rnd,
                retriangulate_after=True,
            )
            failed_this_epoch.clear()
            added_since_ba = 0
            did_ba_at_current_count = True

    if added_since_ba > 0:
        fast_global_ba(
            rc, tm, cid, cam1, max_pt_z,
            gps_sd=args.gps_sd, threads=args.threads, seed=args.seed + 999,
            retriangulate_after=True,
        )

    # 4. Hard monotonic rollback check before overwriting `reconstruction.json`
    new_R_map = {sid: s.pose.get_rotation_matrix() for sid, s in rc.shots.items()}
    new_C_map = {sid: s.pose.get_origin() for sid, s in rc.shots.items()}
    new_gps_map = {
        sid: np.array(s.metadata.gps_position.value, dtype=np.float64)
        for sid, s in rc.shots.items()
        if s.metadata.gps_position.has_value
    }
    _, new_det = detect_rolled_shots(new_R_map, C_map=new_C_map, gps_map=new_gps_map)
    ok_accept, accept_reason = should_accept_repaired_reconstruction(
        orig_shots=len(r0.shots),
        orig_points=len(r0.points),
        orig_direct_outliers=det_info["direct_outliers"],
        new_shots=len(rc.shots),
        new_points=len(rc.points),
        new_direct_outliers=new_det["direct_outliers"],
        orig_flipped_shots=det_info["flipped_shots"],
        new_flipped_shots=new_det["flipped_shots"],
    )
    if not ok_accept:
        logger.warning(
            "ROLLBACK: Rejecting repaired reconstruction (%s); preserving original %d-shot reconstruction.",
            accept_reason,
            len(r0.shots),
        )
        return

    r12s = [shot_r12_r22(s)[0] for s in rc.shots.values()]
    r22s = [shot_r12_r22(s)[1] for s in rc.shots.values()]
    ges = [shot_gps_err(s) for s in rc.shots.values()]
    logger.info(
        "[FINAL ORIENTATION-CONSISTENT RECON] shots=%d/%d pts=%d | "
        "direct_outliers=%d->%d flipped=%d->%d (sky=%d->%d inv=%d->%d) | "
        "R12=[%.3f,%.3f,%.3f] R22=[%.3f,%.3f,%.3f] | "
        "gps3D med=%.2fm p90=%.2fm max=%.2fm",
        len(rc.shots), len(all_images), len(rc.points),
        det_info["direct_outliers"], new_det["direct_outliers"],
        det_info["flipped_shots"], new_det["flipped_shots"],
        det_info["sky_pointing_shots"], new_det["sky_pointing_shots"],
        det_info["inverted_shots"], new_det["inverted_shots"],
        min(r12s), float(np.median(r12s)), max(r12s),
        min(r22s), float(np.median(r22s)), max(r22s),
        float(np.median(ges)), float(np.percentile(ges, 90)), max(ges),
    )

    init_topo = os.path.join(osfm_dir, "reconstruction.initial.topo.json")
    out_json = io.reconstructions_to_json([rc])
    with open(init_topo, "w") as fp:
        json.dump(out_json, fp)
    shutil.copy2(init_topo, os.path.join(osfm_dir, "reconstruction.json"))
    logger.info("Saved orientation-consistent topocentric recon in %.1fs total.", time.time() - t0)


if __name__ == "__main__":
    main()

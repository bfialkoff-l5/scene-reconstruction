#!/usr/bin/env python3
"""Zero-shortcut per-frame `gt_<stream>.csv` visual localization and VI polish.

Localizes every video frame `f in [0, N-1]` of a flight against a multi-flight
OpenSfM `reconstruction.json` (working both WITH and WITHOUT `opensfm/tracks.csv`):
  1. Exact camera-to-IMU boresight (`SO(3)` Weiszfeld median) and angular-velocity
     cross-correlation timestamp lag diagnostic.
  2. Fast spatial 3D landmark index + Z-buffered, corner-filtered, multi-view
     LK-verified keyframe 2D-3D anchor extraction (or direct `tracks.csv` loading).
  3. Parallel sequential-decode bidirectional pyramidal Lucas-Kanade tracking
     across every bracket `[k_L, k_R]` (with dynamic 3D-map re-seeding on long
     gaps and outward airborne extension past `k_first`/`k_last`).
  4. Automatic RootSIFT + exact GPU L2 (`GpuL2Matcher` from `fast_match_features.py`,
     CPU fallback if no GPU) fallback for any frame with `< 40` verified LK tracks.
  5. Calibrated PnP-RANSAC (`SOLVEPNP_SQPNP`) + C++17 OpenMP non-linear Brown
     pose-only LM BA (`brown_pose_ba.py`) with exact `6x6` posterior covariance.
  6. Sparse banded Gauss-Newton visual-inertial factor-graph continuity polish
     over the full trajectory `[0, N-1]` preserving visually locked frames and
     smoothly bridging rare blurred frames and takeoff/landing tails.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from scene_recon.geometry.extrinsics import CameraPose
from scene_recon.region.odm_v2.brown_pose_ba import (
    opensfm_norm_to_pixels,
    pose_se3_to_world_euler_jacobian,
    project_brown_points,
    propagate_se3_cov_to_gt_variances,
    refine_poses_brown_lm_batch,
)
from scene_recon.region.odm_v2.fast_lk_engine import (
    FastPyrLkEngine,
    compute_frame_reproj_stats_fast,
    is_cuda_lk_available,
    merge_fwd_bwd_fast,
    parse_tracks_v102_fast,
)
from scene_recon.region.odm_v2.pose_io import (
    brown_dict_to_pixel_params,
    cam_to_enu_to_rpy,
    clean_brown_camera_entry,
    load_utm_offset_from_coords,
    matrix_to_rodrigues,
    opensfm_pose_to_camera_pose,
    parse_shot_filename,
    rodrigues_to_matrix,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fast 2D XY spatial hash grid over millions of 3D map points
# ---------------------------------------------------------------------------
class SpatialPointIndex:
    """CSR 2D-XY grid index for millisecond frustum queries over 2M+ 3D points."""

    def __init__(self, pts_3d: np.ndarray, cell_size_m: float = 20.0) -> None:
        self.pts = np.ascontiguousarray(pts_3d, dtype=np.float64).reshape(-1, 3)
        self.cell_size = float(cell_size_m)
        self.z_med = float(np.median(self.pts[:, 2])) if len(self.pts) > 0 else 0.0
        if len(self.pts) == 0:
            self.nx = self.ny = 0
            self.x0 = self.y0 = 0.0
            self.offsets = np.zeros(1, dtype=np.int32)
            self.sorted_pts = np.empty((0, 3), dtype=np.float64)
            self.sorted_ids = np.empty(0, dtype=np.int32)
            return

        self.x0 = float(np.min(self.pts[:, 0]))
        self.y0 = float(np.min(self.pts[:, 1]))
        gx = np.floor((self.pts[:, 0] - self.x0) / self.cell_size).astype(np.int32)
        gy = np.floor((self.pts[:, 1] - self.y0) / self.cell_size).astype(np.int32)
        self.nx = int(np.max(gx)) + 1
        self.ny = int(np.max(gy)) + 1
        cell_id = gy.astype(np.int64) * self.nx + gx.astype(np.int64)
        order = np.argsort(cell_id, kind="mergesort")
        self.sorted_pts = np.ascontiguousarray(self.pts[order], dtype=np.float64)
        self.sorted_ids = order.astype(np.int32)
        counts = np.bincount(cell_id, minlength=self.nx * self.ny)
        self.offsets = np.empty(self.nx * self.ny + 1, dtype=np.int32)
        self.offsets[0] = 0
        np.cumsum(counts, out=self.offsets[1:])

    def query_box(
        self, cx: float, cy: float, radius_m: float, max_points: int = 80000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(pts_xyz (K,3), point_ids (K,))` inside `[cx-r, cx+r] x [cy-r, cy+r]`."""
        if len(self.pts) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int32)
        ix0 = max(0, int(math.floor((cx - radius_m - self.x0) / self.cell_size)))
        ix1 = min(self.nx - 1, int(math.floor((cx + radius_m - self.x0) / self.cell_size)))
        iy0 = max(0, int(math.floor((cy - radius_m - self.y0) / self.cell_size)))
        iy1 = min(self.ny - 1, int(math.floor((cy + radius_m - self.y0) / self.cell_size)))
        if ix0 > ix1 or iy0 > iy1:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int32)

        slices = []
        total = 0
        for iy in range(iy0, iy1 + 1):
            base = iy * self.nx
            s = int(self.offsets[base + ix0])
            e = int(self.offsets[base + ix1 + 1])
            if e > s:
                slices.append((s, e))
                total += e - s
        if total == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int32)

        stride = max(1, total // max_points)
        if len(slices) == 1:
            s, e = slices[0]
            return self.sorted_pts[s:e:stride], self.sorted_ids[s:e:stride]

        pts_chunks = [self.sorted_pts[s:e:stride] for s, e in slices]
        id_chunks = [self.sorted_ids[s:e:stride] for s, e in slices]
        return np.vstack(pts_chunks), np.concatenate(id_chunks)

    def query_camera_frustum_candidates(
        self, R_w2c: np.ndarray, t_w2c: np.ndarray, max_points: int = 80000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Query candidate 3D points around the camera's ground-footprint / look center."""
        R_c2w = R_w2c.T
        C = -(R_c2w @ t_w2c)
        fwd = R_c2w[:, 2]
        if fwd[2] < -0.1 and C[2] > self.z_med + 5.0:
            d_g = max(30.0, min(300.0, (self.z_med - C[2]) / fwd[2]))
            look = C + d_g * fwd
            radius = max(180.0, 2.2 * d_g)
        else:
            look = C + 90.0 * fwd
            radius = 260.0
        return self.query_box(float(look[0]), float(look[1]), radius, max_points=max_points)


# ---------------------------------------------------------------------------
# Exact SO(3) boresight & angular-velocity cross-correlation lag diagnostic
# ---------------------------------------------------------------------------
def _rotation_angle_deg(R: np.ndarray) -> float:
    c = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    return math.degrees(math.acos(c))


def _project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def estimate_boresight_and_lag(
    kf_frame_indices: Sequence[int],
    kf_R_c2w_sfm: Sequence[np.ndarray],
    gt_R_c2w: np.ndarray,
    time_us: np.ndarray,
    max_lag_frames: int = 30,
) -> Tuple[np.ndarray, dict[str, Any]]:
    """Compute robust `SO(3)` Weiszfeld median boresight `R_sfm ≈ R_gt @ R_b` and lag diagnostic."""
    n_kf = len(kf_frame_indices)
    if n_kf == 0:
        return np.eye(3, dtype=np.float64), {
            "num_keyframes": 0,
            "d_roll_deg": 0.0,
            "d_pitch_deg": 0.0,
            "d_yaw_deg": 0.0,
            "residual_med_deg": 0.0,
            "residual_mad_deg": 0.0,
            "residual_p90_deg": 0.0,
            "time_lag_frames": 0.0,
            "time_lag_ms": 0.0,
        }

    R_samples = [gt_R_c2w[idx].T @ R_sfm for idx, R_sfm in zip(kf_frame_indices, kf_R_c2w_sfm)]
    R_b = _project_so3(np.mean(R_samples, axis=0))

    # Weiszfeld L1 median on SO(3)
    for _ in range(20):
        w_sum = 0.0
        v_sum = np.zeros(3, dtype=np.float64)
        for Ri in R_samples:
            vi = matrix_to_rodrigues(R_b.T @ Ri)
            wi = 1.0 / max(float(np.linalg.norm(vi)), 1e-4)
            v_sum += wi * vi
            w_sum += wi
        step = v_sum / max(w_sum, 1e-12)
        R_b = R_b @ rodrigues_to_matrix(step)
        if float(np.linalg.norm(step)) < 1e-10:
            break
    R_b = _project_so3(R_b)

    res_deg = np.array([_rotation_angle_deg(R_b.T @ Ri) for Ri in R_samples], dtype=np.float64)
    med_deg = float(np.median(res_deg))
    mad_deg = 1.4826 * float(np.median(np.abs(res_deg - med_deg)))

    # Small-angle / Rodrigues components in camera [right(pitch), down(yaw), forward(roll)] frame
    rvec_deg = np.degrees(matrix_to_rodrigues(R_b))
    d_pitch_deg, d_yaw_deg, d_roll_deg = float(rvec_deg[0]), float(rvec_deg[1]), float(rvec_deg[2])

    # Angular-velocity cross-correlation lag diagnostic between consecutive keyframes
    N = len(gt_R_c2w)
    pairs = []
    for i in range(n_kf - 1):
        fa, fb = int(kf_frame_indices[i]), int(kf_frame_indices[i + 1])
        dt = float(time_us[fb] - time_us[fa]) * 1e-6
        if 0 < fb - fa <= 120 and dt > 1e-4:
            w_sfm = matrix_to_rodrigues(kf_R_c2w_sfm[i].T @ kf_R_c2w_sfm[i + 1]) / dt
            pairs.append((fa, fb, dt, w_sfm))

    dt_frame_ms = float(np.median(np.diff(time_us))) * 1e-3 if len(time_us) > 1 else 16.667
    best_lag = 0.0
    corr_zero = 0.0
    corr_best = 0.0
    rms_zero = 0.0
    rms_best = 0.0

    if len(pairs) >= 5:
        lags = list(range(-max_lag_frames, max_lag_frames + 1))
        corrs = np.full(len(lags), -1.0, dtype=np.float64)
        rmss = np.full(len(lags), 1e9, dtype=np.float64)
        for li, lag in enumerate(lags):
            ws_list = []
            wg_list = []
            for fa, fb, dt, w_sfm in pairs:
                ia, ib = fa + lag, fb + lag
                if 0 <= ia < N and 0 <= ib < N:
                    dR_gt = R_b.T @ (gt_R_c2w[ia].T @ gt_R_c2w[ib]) @ R_b
                    w_gt = matrix_to_rodrigues(dR_gt) / dt
                    ws_list.append(w_sfm)
                    wg_list.append(w_gt)
            if len(ws_list) < 5:
                continue
            W_s = np.asarray(ws_list).ravel()
            W_g = np.asarray(wg_list).ravel()
            ns = float(np.linalg.norm(W_s - W_s.mean()))
            ng = float(np.linalg.norm(W_g - W_g.mean()))
            if ns > 1e-9 and ng > 1e-9:
                corrs[li] = float(np.dot(W_s - W_s.mean(), W_g - W_g.mean()) / (ns * ng))
            rmss[li] = float(np.degrees(np.sqrt(np.mean((W_s - W_g) ** 2))))

        zero_idx = lags.index(0)
        best_idx = int(np.argmax(corrs))
        corr_zero = float(corrs[zero_idx])
        corr_best = float(corrs[best_idx])
        rms_zero = float(rmss[zero_idx])
        rms_best = float(rmss[best_idx])
        best_lag = float(lags[best_idx])
        # Parabolic sub-frame refinement if interior peak
        if 0 < best_idx < len(lags) - 1:
            y0, y1, y2 = corrs[best_idx - 1], corrs[best_idx], corrs[best_idx + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9 and denom < 0.0:
                best_lag += 0.5 * (y0 - y2) / denom

    summary = {
        "num_keyframes": int(n_kf),
        "d_roll_deg": round(d_roll_deg, 4),
        "d_pitch_deg": round(d_pitch_deg, 4),
        "d_yaw_deg": round(d_yaw_deg, 4),
        "total_angle_deg": round(_rotation_angle_deg(R_b), 4),
        "residual_med_deg": round(med_deg, 4),
        "residual_mad_deg": round(mad_deg, 4),
        "residual_p90_deg": round(float(np.percentile(res_deg, 90)), 4),
        "residual_max_deg": round(float(np.max(res_deg)), 4),
        "time_lag_frames": round(best_lag, 3),
        "time_lag_ms": round(best_lag * dt_frame_ms, 3),
        "omega_corr_at_zero": round(corr_zero, 4),
        "omega_corr_at_best": round(corr_best, 4),
        "omega_rms_at_zero_deg_s": round(rms_zero, 4),
        "omega_rms_at_best_deg_s": round(rms_best, 4),
    }
    return R_b, summary


# ---------------------------------------------------------------------------
# Tracks loader (when opensfm/tracks.csv exists) & anchor selection (no tracks.csv)
# ---------------------------------------------------------------------------
def load_keyframe_tracks_csv(
    tracks_path: Path,
    shot_names_set: set[str],
    points_dict: Mapping[str, Any],
    cam: Mapping[str, Any],
) -> dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load exact `(X_world (M,3), uv_px (M,2), pt_ids (M,))` per keyframe from `tracks.csv`.

    Supports both plain-text OpenSfM `tracks.csv` (`v0`..`v2`, tab-separated) and
    ODM 3.6+ binary `OPENSFM_TRACKS_VERSION_v102` `tracks.csv` files.
    """
    import struct

    w, h = int(cam["width"]), int(cam["height"])
    per_shot_xyz: dict[str, list[list[float]]] = {s: [] for s in shot_names_set}
    per_shot_uv: dict[str, list[tuple[float, float]]] = {s: [] for s in shot_names_set}
    per_shot_id: dict[str, list[int]] = {s: [] for s in shot_names_set}

    pid_to_int: dict[str, int] = {}
    with tracks_path.open("rb") as fh_probe:
        first_line = fh_probe.readline()

    if first_line.strip() == b"OPENSFM_TRACKS_VERSION_v102":
        fast_out = parse_tracks_v102_fast(tracks_path, shot_names_set, points_dict, w, h)
        if fast_out is not None:
            return fast_out
        raw = tracks_path.read_bytes()
        pos = len(first_line)
        nbytes = len(raw)
        shot_bytes_to_str = {s.encode("utf-8"): s for s in shot_names_set}
        unpack_lens = struct.Struct("<HH").unpack_from
        unpack_xy = struct.Struct("<ff").unpack_from
        while pos + 4 <= nbytes:
            shot_len, track_len = unpack_lens(raw, pos)
            pos += 4
            rec_end = pos + shot_len + track_len + 20
            if rec_end > nbytes:
                break
            shot_b = raw[pos : pos + shot_len]
            shot = shot_bytes_to_str.get(shot_b)
            if shot is not None:
                tid = raw[pos + shot_len : pos + shot_len + track_len].decode("utf-8")
                pt = points_dict.get(tid)
                if pt is not None:
                    pid = pid_to_int.get(tid)
                    if pid is None:
                        pid = len(pid_to_int)
                        pid_to_int[tid] = pid
                    # TrackRecord layout: int32 feature_id, float32 x, float32 y, float32 scale, uint8 r,g,b,pad
                    x, y = unpack_xy(raw, pos + shot_len + track_len + 4)
                    per_shot_xyz[shot].append(pt["coordinates"])
                    per_shot_uv[shot].append((float(x), float(y)))
                    per_shot_id[shot].append(pid)
            pos = rec_end
    else:
        with tracks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                shot = parts[0]
                if shot not in shot_names_set:
                    continue
                tid = parts[1]
                pt = points_dict.get(tid)
                if pt is None:
                    continue
                pid = pid_to_int.get(tid)
                if pid is None:
                    pid = len(pid_to_int)
                    pid_to_int[tid] = pid
                per_shot_xyz[shot].append(pt["coordinates"])
                per_shot_uv[shot].append((float(parts[3]), float(parts[4])))
                per_shot_id[shot].append(pid)

    out: dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for s in shot_names_set:
        if per_shot_xyz[s]:
            xyz = np.asarray(per_shot_xyz[s], dtype=np.float64)
            uv_n = np.asarray(per_shot_uv[s], dtype=np.float64)
            uv_px = opensfm_norm_to_pixels(uv_n, w, h)
            ids = np.asarray(per_shot_id[s], dtype=np.int32)
            out[s] = (xyz, uv_px, ids)
    return out


_LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


def extract_verified_anchors_for_pose(
    gray_cur: np.ndarray,
    R_cur: np.ndarray,
    t_cur: np.ndarray,
    spatial_index: SpatialPointIndex,
    cam: Mapping[str, Any],
    *,
    gray_nbr: Optional[np.ndarray] = None,
    R_nbr: Optional[np.ndarray] = None,
    t_nbr: Optional[np.ndarray] = None,
    grid_cols: int = 20,
    grid_rows: int = 12,
    max_per_cell: int = 2,
    margin_px: int = 16,
    min_depth: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select well-distributed, Z-buffered, corner-strong, multi-view-verified 3D anchors."""
    w, h = int(cam["width"]), int(cam["height"])
    cand_xyz, cand_ids = spatial_index.query_camera_frustum_candidates(R_cur, t_cur)
    if len(cand_xyz) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )

    uv, depth = project_brown_points(cand_xyz, R_cur, t_cur, cam, num_threads=1)
    inb = (
        (depth > min_depth)
        & (uv[:, 0] >= margin_px)
        & (uv[:, 0] < w - margin_px)
        & (uv[:, 1] >= margin_px)
        & (uv[:, 1] < h - margin_px)
    )
    if not np.any(inb):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )
    cand_xyz = cand_xyz[inb]
    cand_ids = cand_ids[inb]
    uv = uv[inb]
    depth = depth[inb]

    # Coarse Z-buffer occlusion filter (60x34 cells)
    z_nx, z_ny = 60, 34
    zx = np.clip((uv[:, 0] * (z_nx / w)).astype(np.int32), 0, z_nx - 1)
    zy = np.clip((uv[:, 1] * (z_ny / h)).astype(np.int32), 0, z_ny - 1)
    zcell = zy * z_nx + zx
    z_min = np.full(z_nx * z_ny, np.inf, dtype=np.float64)
    np.minimum.at(z_min, zcell, depth)
    unocc = depth <= (z_min[zcell] * 1.25 + 3.0)
    cand_xyz, cand_ids, uv = cand_xyz[unocc], cand_ids[unocc], uv[unocc]

    # Local cornerness filter (Shi-Tomasi min eigenvalue guarantees strong LK conditioning)
    eig = cv2.cornerMinEigenVal(gray_cur, blockSize=5, ksize=3)
    ui = np.clip(np.round(uv[:, 0]).astype(np.int32), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(np.int32), 0, h - 1)
    scores = eig[vi, ui]
    thresh = 0.0003
    strong = scores > thresh
    if int(np.sum(strong)) < 120:
        thresh = float(np.percentile(scores, 50)) * 0.5
        strong = scores >= thresh
    cand_xyz, cand_ids, uv, scores = (
        cand_xyz[strong],
        cand_ids[strong],
        uv[strong],
        scores[strong],
    )
    if len(cand_xyz) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )

    # Prefer candidates also visible in neighbor frame when multi-view verification is enabled
    uv_nbr_all: Optional[np.ndarray] = None
    if gray_nbr is not None and R_nbr is not None and t_nbr is not None:
        uv_n, depth_n = project_brown_points(cand_xyz, R_nbr, t_nbr, cam, num_threads=1)
        vis_n = (
            (depth_n > min_depth)
            & (uv_n[:, 0] >= margin_px)
            & (uv_n[:, 0] < w - margin_px)
            & (uv_n[:, 1] >= margin_px)
            & (uv_n[:, 1] < h - margin_px)
        )
        if int(np.sum(vis_n)) >= 80:
            cand_xyz = cand_xyz[vis_n]
            cand_ids = cand_ids[vis_n]
            uv = uv[vis_n]
            scores = scores[vis_n]
            uv_nbr_all = uv_n[vis_n]

    # Grid-bin spatially across the image (top max_per_cell by corner score per cell)
    gx = np.clip((uv[:, 0] * (grid_cols / w)).astype(np.int32), 0, grid_cols - 1)
    gy = np.clip((uv[:, 1] * (grid_rows / h)).astype(np.int32), 0, grid_rows - 1)
    cell = gy * grid_cols + gx
    order = np.argsort(-scores)
    counts = np.zeros(grid_cols * grid_rows, dtype=np.int32)
    keep_idx: list[int] = []
    # Over-select slightly before multi-view verification
    cap_per_cell = max_per_cell + (1 if uv_nbr_all is not None else 0)
    for idx in order:
        c = int(cell[idx])
        if counts[c] < cap_per_cell:
            counts[c] += 1
            keep_idx.append(int(idx))
    keep = np.asarray(keep_idx, dtype=np.int32)
    cand_xyz = cand_xyz[keep]
    cand_ids = cand_ids[keep]
    uv = uv[keep]

    # Multi-view LK verification against neighbor frame eliminates remaining occluded/bad points
    if uv_nbr_all is not None and gray_nbr is not None:
        uv_nbr = uv_nbr_all[keep]
        p1 = uv.astype(np.float32).reshape(-1, 1, 2)
        p2_init = uv_nbr.astype(np.float32).reshape(-1, 1, 2)
        p2_lk, st1, _ = cv2.calcOpticalFlowPyrLK(
            gray_cur, gray_nbr, p1, p2_init.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **_LK_PARAMS
        )
        p1_back, st2, _ = cv2.calcOpticalFlowPyrLK(
            gray_nbr, gray_cur, p2_lk, p1.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **_LK_PARAMS
        )
        err_proj = np.linalg.norm(p2_lk.reshape(-1, 2) - uv_nbr, axis=1)
        err_fb = np.linalg.norm(p1_back.reshape(-1, 2) - uv, axis=1)
        ok_tight = (st1.ravel() == 1) & (st2.ravel() == 1) & (err_proj < 1.2) & (err_fb < 0.5)
        ok = ok_tight if int(np.sum(ok_tight)) >= 120 else (
            (st1.ravel() == 1) & (st2.ravel() == 1) & (err_proj < 1.8) & (err_fb < 0.6)
        )
        if int(np.sum(ok)) >= 50:
            cand_xyz = cand_xyz[ok]
            cand_ids = cand_ids[ok]
            uv = uv[ok]

    return cand_xyz, uv, cand_ids


def _pnp_ransac_pose(
    X_world: np.ndarray,
    uv_px: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    reproj_thresh_px: float = 2.5,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run calibrated PnP-RANSAC (`SQPNP` with `EPNP` fallback) -> `(R_w2c, t_w2c, inlier_mask)`."""
    n = len(X_world)
    if n < 6:
        return None
    X_in = np.ascontiguousarray(X_world, dtype=np.float64).reshape(-1, 1, 3)
    uv_in = np.ascontiguousarray(uv_px, dtype=np.float64).reshape(-1, 1, 2)
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                X_in, uv_in, K, dist,
                iterationsCount=200,
                reprojectionError=float(reproj_thresh_px),
                confidence=0.999,
                flags=flag,
            )
        except cv2.error:
            ok, inliers = False, None
        if ok and inliers is not None and len(inliers) >= 6:
            R = rodrigues_to_matrix(rvec.reshape(3))
            t = tvec.reshape(3).astype(np.float64)
            mask = np.zeros(n, dtype=bool)
            mask[inliers.ravel()] = True
            return R, t, mask
    return None


def _lk_step_bidirectional(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    pts_a: np.ndarray,
    w: int,
    h: int,
    fb_thresh_px: float = 0.5,
    margin_px: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """One bidirectional pyramidal LK step -> `(pts_b (K,2), ok_mask (K,))`."""
    if len(pts_a) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=bool)
    p0 = pts_a.astype(np.float32).reshape(-1, 1, 2)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p0, None, **_LK_PARAMS)
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, p1, None, **_LK_PARAMS)
    p1_2d = p1.reshape(-1, 2).astype(np.float64)
    fb = np.linalg.norm(p0_back.reshape(-1, 2) - pts_a, axis=1)
    ok = (
        (st1.ravel() == 1)
        & (st2.ravel() == 1)
        & (fb < fb_thresh_px)
        & (p1_2d[:, 0] >= margin_px)
        & (p1_2d[:, 0] < w - margin_px)
        & (p1_2d[:, 1] >= margin_px)
        & (p1_2d[:, 1] < h - margin_px)
    )
    return p1_2d, ok


def _merge_fwd_bwd_correspondences(
    X_f: Optional[np.ndarray],
    uv_f: Optional[np.ndarray],
    id_f: Optional[np.ndarray],
    X_b: Optional[np.ndarray],
    uv_b: Optional[np.ndarray],
    id_b: Optional[np.ndarray],
    agree_thresh_px: float = 1.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge forward and backward LK tracks, averaging shared landmarks that agree."""
    return merge_fwd_bwd_fast(
        X_f, uv_f, id_f, X_b, uv_b, id_b, agree_thresh_px=agree_thresh_px
    )


# ---------------------------------------------------------------------------
# Vectorized SO(3) / Euler pose helpers (exact match to pose_io / CameraPose)
# ---------------------------------------------------------------------------
def _batch_matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Vectorized `(N, 3, 3) -> (N, 3)` Rodrigues logarithm matching `matrix_to_rodrigues`."""
    n = len(R)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    skew = np.stack(
        [
            R[:, 2, 1] - R[:, 1, 2],
            R[:, 0, 2] - R[:, 2, 0],
            R[:, 1, 0] - R[:, 0, 1],
        ],
        axis=1,
    )
    sin_th = 0.5 * np.linalg.norm(skew, axis=1)
    cos_th = np.clip(0.5 * (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1.0), -1.0, 1.0)
    theta = np.arctan2(sin_th, cos_th)

    small = theta < 1e-7
    near_pi = (math.pi - theta) < 1e-5
    scale = np.empty(n, dtype=np.float64)
    scale[small] = 0.5 * (1.0 + (theta[small] ** 2) / 6.0 + (7.0 * (theta[small] ** 4)) / 360.0)
    reg = (~small) & (~near_pi)
    scale[reg] = theta[reg] / (2.0 * sin_th[reg])
    out = skew * scale[:, None]
    if np.any(near_pi):
        for idx in np.flatnonzero(near_pi):
            out[idx] = matrix_to_rodrigues(R[idx])
    return out


def _batch_rodrigues_to_matrix(v: np.ndarray) -> np.ndarray:
    """Vectorized `(N, 3) -> (N, 3, 3)` Rodrigues exponential matching `rodrigues_to_matrix`."""
    n = len(v)
    if n == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    th2 = np.sum(v * v, axis=1)
    small = th2 < 1e-12
    a = np.empty(n, dtype=np.float64)
    b = np.empty(n, dtype=np.float64)
    th2_s = th2[small]
    a[small] = 1.0 - th2_s / 6.0 + (th2_s * th2_s) / 120.0
    b[small] = 0.5 - th2_s / 24.0 + (th2_s * th2_s) / 720.0
    reg = ~small
    if np.any(reg):
        th = np.sqrt(th2[reg])
        a[reg] = np.sin(th) / th
        b[reg] = (1.0 - np.cos(th)) / th2[reg]
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    vx2, vy2, vz2 = vx * vx, vy * vy, vz * vz
    vxy, vxz, vyz = vx * vy, vx * vz, vy * vz
    out = np.empty((n, 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1.0 - b * (vy2 + vz2)
    out[:, 0, 1] = -a * vz + b * vxy
    out[:, 0, 2] = a * vy + b * vxz
    out[:, 1, 0] = a * vz + b * vxy
    out[:, 1, 1] = 1.0 - b * (vx2 + vz2)
    out[:, 1, 2] = -a * vx + b * vyz
    out[:, 2, 0] = -a * vy + b * vxz
    out[:, 2, 1] = a * vx + b * vyz
    out[:, 2, 2] = 1.0 - b * (vx2 + vy2)
    return out


def _batch_rpy_to_cam_to_enu(
    roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray
) -> np.ndarray:
    """Vectorized exact `CameraPose.R_cam_to_enu()` for `(N,)` arrays."""
    n = len(roll)
    nadir = 0.5 * math.pi + pitch
    s = np.sin(nadir)
    f = np.stack([np.sin(yaw) * s, np.cos(yaw) * s, -np.cos(nadir)], axis=1)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    # right0 = f x [0, 0, 1] = [f_y, -f_x, 0]
    right0 = np.stack([f[:, 1], -f[:, 0], np.zeros(n, dtype=np.float64)], axis=1)
    rn = np.linalg.norm(right0, axis=1)
    degen = rn < 1e-8
    if np.any(degen):
        az = np.stack([np.sin(yaw[degen]), np.cos(yaw[degen]), np.zeros(int(np.sum(degen)))], axis=1)
        r_deg = np.cross(f[degen], az)
        right0[degen] = r_deg
        rn[degen] = np.linalg.norm(r_deg, axis=1)
    right0 /= rn[:, None]
    down0 = np.cross(f, right0)
    down0 /= np.linalg.norm(down0, axis=1, keepdims=True)
    c = np.cos(roll)[:, None]
    sr = np.sin(roll)[:, None]
    right = c * right0 + sr * down0
    down = -sr * right0 + c * down0
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, :, 0] = right
    R[:, :, 1] = down
    R[:, :, 2] = f
    return R


def _batch_cam_to_enu_to_rpy(R: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact `cam_to_enu_to_rpy` for `(N, 3, 3)` arrays."""
    n = len(R)
    right = R[:, :, 0]
    f = R[:, :, 2]
    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    f = np.where(f_norm > 0.0, f / np.maximum(f_norm, 1e-30), f)
    horiz = np.hypot(f[:, 0], f[:, 1])
    pitch = np.arctan2(f[:, 2], horiz)
    yaw = np.arctan2(f[:, 0], f[:, 1])

    right0 = np.stack([f[:, 1], -f[:, 0], np.zeros(n, dtype=np.float64)], axis=1)
    rn = np.maximum(horiz, 1e-30)
    right0 /= rn[:, None]
    down0 = np.cross(f, right0)
    down0 /= np.maximum(np.linalg.norm(down0, axis=1, keepdims=True), 1e-30)
    roll = np.arctan2(np.sum(right * down0, axis=1), np.sum(right * right0, axis=1))

    degen = horiz < 1e-8
    if np.any(degen):
        for idx in np.flatnonzero(degen):
            r_i, p_i, y_i = cam_to_enu_to_rpy(R[idx])
            roll[idx], pitch[idx], yaw[idx] = r_i, p_i, y_i
    return roll, pitch, yaw


# ---------------------------------------------------------------------------
# RootSIFT + exact GPU L2 (or CPU fallback) matcher for difficult frames
# ---------------------------------------------------------------------------
# 0 = keep 100% of verified OpenSfM anchors (CUDA GPU LK handles 8k-10k pts in ~2 ms/frame).
MAX_LK_ANCHORS = 0
# Gaps up to this size decode sequentially ONCE (zero slow H.264 backward seeks)
# and run chunked 48-frame GPU chain tracking; only extreme gaps > 2000 stream from disk.
LONG_GAP_STREAM_THRESH = 2000
GPU_BRACKET_DIRECT_MAX = 64
LONG_GAP_CONSEC_FAIL = 16
# Stride for coarse-to-fine SIFT probing on large unlocalized runs (> 96 frames).
SIFT_PROBE_STRIDE = 10
_SIFT_TLS = threading.local()


def _thread_sift(nfeatures: int = 4000) -> Any:
    """Per-thread SIFT handle (OpenCV SIFT is not safe to share across threads)."""
    cached = getattr(_SIFT_TLS, "sift", None)
    cached_n = getattr(_SIFT_TLS, "nfeatures", None)
    if cached is None or cached_n != int(nfeatures):
        _SIFT_TLS.sift = cv2.SIFT_create(nfeatures=int(nfeatures))
        _SIFT_TLS.nfeatures = int(nfeatures)
    return _SIFT_TLS.sift


def _extract_rootsift(gray: np.ndarray, nfeatures: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
    """Extract `(xy (K,2) float64, rootsift_desc (K,128) float32)`."""
    sift = _thread_sift(nfeatures)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kps) < 2:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 128), dtype=np.float32)
    xy = np.array([kp.pt for kp in kps], dtype=np.float64)
    desc = desc.astype(np.float32)
    l1 = np.sum(np.abs(desc), axis=1, keepdims=True) + 1e-7
    desc = np.sqrt(np.maximum(desc / l1, 0.0)).astype(np.float32)
    return xy, desc


def _match_descriptors_cpu(
    desc1: np.ndarray, desc2: np.ndarray, lowes_ratio: float = 0.8
) -> np.ndarray:
    """Exact CPU L2 Lowe-ratio + symmetric mutual matcher fallback."""
    if len(desc1) < 2 or len(desc2) < 2:
        return np.empty((0, 2), dtype=np.int64)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    m12 = bf.knnMatch(desc1, desc2, k=2)
    m21 = bf.knnMatch(desc2, desc1, k=2)
    best_12: dict[int, int] = {}
    for pair in m12:
        if len(pair) == 2 and pair[0].distance < lowes_ratio * pair[1].distance:
            best_12[pair[0].queryIdx] = pair[0].trainIdx
    matches = []
    for pair in m21:
        if len(pair) == 2 and pair[0].distance < lowes_ratio * pair[1].distance:
            j, i = pair[0].queryIdx, pair[0].trainIdx
            if best_12.get(i) == j:
                matches.append((i, j))
    return np.asarray(matches, dtype=np.int64) if matches else np.empty((0, 2), dtype=np.int64)


def subsample_anchors_grid(
    X: np.ndarray,
    uv: np.ndarray,
    ids: np.ndarray,
    width: int,
    height: int,
    max_points: int = MAX_LK_ANCHORS,
    grid_cols: int = 30,
    grid_rows: int = 18,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spatially uniform grid subsample of 2D-3D anchors (keeps pose-quality density)."""
    n = len(X)
    if n <= max_points:
        return X, uv, ids
    gx = np.clip((uv[:, 0] * (grid_cols / float(width))).astype(np.int32), 0, grid_cols - 1)
    gy = np.clip((uv[:, 1] * (grid_rows / float(height))).astype(np.int32), 0, grid_rows - 1)
    cell = gy * grid_cols + gx
    # Stable per-cell round-robin so we keep coverage even when max_points << n.
    order = np.argsort(cell, kind="mergesort")
    per_cell = int(math.ceil(max_points / float(grid_cols * grid_rows)))
    counts = np.zeros(grid_cols * grid_rows, dtype=np.int32)
    keep: list[int] = []
    for idx in order:
        c = int(cell[idx])
        if counts[c] < per_cell:
            counts[c] += 1
            keep.append(int(idx))
            if len(keep) >= max_points:
                break
    if len(keep) < max_points:
        # Fill remaining from unused indices (still spatially mixed via order).
        kept = np.zeros(n, dtype=bool)
        kept[np.asarray(keep, dtype=np.int32)] = True
        for idx in order:
            if not kept[idx]:
                keep.append(int(idx))
                if len(keep) >= max_points:
                    break
    sel = np.asarray(keep[:max_points], dtype=np.int32)
    return X[sel], uv[sel], ids[sel]


def contiguous_index_ranges(indices: Sequence[int]) -> list[Tuple[int, int]]:
    """Compress sorted integer indices into inclusive `[start, end]` runs."""
    if not indices:
        return []
    out: list[Tuple[int, int]] = []
    run_a = run_b = int(indices[0])
    for x in indices[1:]:
        xi = int(x)
        if xi == run_b + 1:
            run_b = xi
        else:
            out.append((run_a, run_b))
            run_a = run_b = xi
    out.append((run_a, run_b))
    return out


# ---------------------------------------------------------------------------
# Sparse Visual-Inertial Factor-Graph Continuity Polish (full trajectory 0..N-1)
# ---------------------------------------------------------------------------
def vi_smooth_trajectory(
    time_us: np.ndarray,
    gt_pos_local: np.ndarray,
    gt_R_c2w: np.ndarray,
    R_boresight: np.ndarray,
    vis_locked: np.ndarray,
    is_keyframe: np.ndarray,
    vis_pos_local: np.ndarray,
    vis_R_c2w: np.ndarray,
    vis_hessian_se3: np.ndarray,
    vis_sigma2_px: np.ndarray,
    *,
    sigma_gyro_rad_sqrt_s: float = 0.02,
    sigma_acc_m_s2: float = 4.0,
    sigma_gps_vel_m_sqrt_s: float = 0.6,
    sigma_abs_rot_rad: float = 0.035,
    max_gn_iters: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sparse banded Gauss-Newton VI smoother over all `N` frames (`0..N-1`).

    Combines:
      - Exact visual pose factors weighted by each localized frame's true visual
        Fisher information (pinning `sfm_ba` keyframes tightly),
      - Frame-to-frame boresight-corrected IMU relative rotation increments,
      - Smooth 2nd-order position acceleration prior (`dt = diff(TimeUS)`),
      - Relative GPS/GT displacement + weak absolute IMU orientation on
        unlocalized `vi_bridge` edges so takeoff/landing tails and rare blurred
        gaps stay smooth and physically grounded with zero jumps.

    Returns `(pos_local_out (N,3), R_c2w_out (N,3,3))`.
    """
    N = len(time_us)
    if N == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3, 3), dtype=np.float64)

    dt = np.diff(time_us.astype(np.float64)) * 1e-6
    dt = np.clip(dt, 1e-4, 1.0)

    # Boresight-corrected GT orientation for every frame: R_imu[f] = R_gt[f] @ R_boresight
    R_imu = np.einsum("nij,jk->nik", gt_R_c2w, R_boresight)
    # Relative IMU rotation increments dR_imu[f] = R_imu[f]^T @ R_imu[f+1]
    dR_imu = np.einsum("nji,njk->nik", R_imu[:-1], R_imu[1:])
    dp_gt = gt_pos_local[1:] - gt_pos_local[:-1]

    # 1. Continuous initialization (anchors visual poses, bridges gaps & tails cleanly)
    pos = np.empty((N, 3), dtype=np.float64)
    R = np.empty((N, 3, 3), dtype=np.float64)
    locked_idx = np.flatnonzero(vis_locked)

    if len(locked_idx) == 0:
        return gt_pos_local.copy(), R_imu.copy()

    # Copy locked frames directly
    pos[locked_idx] = vis_pos_local[locked_idx]
    R[locked_idx] = vis_R_c2w[locked_idx]

    # Leading tail before first visual lock
    f0 = int(locked_idx[0])
    if f0 > 0:
        off_p = pos[f0] - gt_pos_local[f0]
        off_R = R_imu[f0].T @ R[f0]
        for f in range(f0):
            pos[f] = gt_pos_local[f] + off_p
            R[f] = R_imu[f] @ off_R

    # Trailing tail after last visual lock
    f_last = int(locked_idx[-1])
    if f_last < N - 1:
        off_p = pos[f_last] - gt_pos_local[f_last]
        off_R = R_imu[f_last].T @ R[f_last]
        for f in range(f_last + 1, N):
            pos[f] = gt_pos_local[f] + off_p
            R[f] = R_imu[f] @ off_R

    # Interior gaps between consecutive locked frames: endpoint-blended GPS+IMU integration
    for k in range(len(locked_idx) - 1):
        a, b = int(locked_idx[k]), int(locked_idx[k + 1])
        if b - a <= 1:
            continue
        off_pa = pos[a] - gt_pos_local[a]
        off_pb = pos[b] - gt_pos_local[b]
        off_Ra = R_imu[a].T @ R[a]
        off_Rb = R_imu[b].T @ R[b]
        d_off_R = matrix_to_rodrigues(off_Ra.T @ off_Rb)
        span = float(b - a)
        for f in range(a + 1, b):
            alpha = (f - a) / span
            pos[f] = gt_pos_local[f] + (1.0 - alpha) * off_pa + alpha * off_pb
            R[f] = R_imu[f] @ off_Ra @ rodrigues_to_matrix(alpha * d_off_R)

    # Precompute transformed visual Fisher information in body-rot + world-pos state [dtheta, dp]
    # Relationship: xi_se3 = [dphi, dt] = diag(-I, -R_w2c) @ [dtheta, dp]
    vis_info = np.zeros((N, 6, 6), dtype=np.float64)
    for f in locked_idx:
        if is_keyframe[f]:
            # Pin exact SfM BA keyframes tightly
            vis_info[f, 0, 0] = vis_info[f, 1, 1] = vis_info[f, 2, 2] = 1e10
            vis_info[f, 3, 3] = vis_info[f, 4, 4] = vis_info[f, 5, 5] = 1e6
        else:
            s2 = max(float(vis_sigma2_px[f]), 0.25)
            H_se3 = vis_hessian_se3[f] / s2
            T = np.zeros((6, 6), dtype=np.float64)
            T[0:3, 0:3] = -np.eye(3)
            T[3:6, 3:6] = -vis_R_c2w[f].T
            Lambda = T.T @ H_se3 @ T
            Lambda = 0.5 * (Lambda + Lambda.T)
            # Gentle floor ensures SPD even on narrow-FOV frames
            Lambda[0, 0] += 1e2
            Lambda[1, 1] += 1e2
            Lambda[2, 2] += 1e2
            Lambda[3, 3] += 1.0
            Lambda[4, 4] += 1.0
            Lambda[5, 5] += 1.0
            vis_info[f] = Lambda

    # Precompute constant acceleration weights for f = 1..N-2
    if N >= 3:
        dt_m = dt[:-1]
        dt_p = dt[1:]
        dt_avg = 0.5 * (dt_m + dt_p)
        c_m = 1.0 / (dt_m * dt_avg)
        c_p = 1.0 / (dt_p * dt_avg)
        c_0 = -(c_m + c_p)
        w_acc = dt_avg / (sigma_acc_m_s2 ** 2)
    else:
        c_m = c_p = c_0 = w_acc = np.empty(0, dtype=np.float64)

    w_imu = 1.0 / ((sigma_gyro_rad_sqrt_s ** 2) * dt)
    edge_bridge = (~vis_locked[:-1]) | (~vis_locked[1:])
    w_dpos = np.where(edge_bridge, 1.0 / ((sigma_gps_vel_m_sqrt_s ** 2) * dt), 0.0)
    w_abs_rot = 1.0 / (sigma_abs_rot_rad ** 2)

    dim = 6 * N
    idx_f = np.arange(N, dtype=np.int64)
    idx_e = np.arange(N - 1, dtype=np.int64)

    def _mat_coo(rows_f: np.ndarray, cols_f: np.ndarray, row_off: int, col_off: int, blocks: np.ndarray):
        """Convert `(M, r, c)` blocks into flat `(rows, cols, vals)` arrays."""
        M, r, c = blocks.shape
        rr = (rows_f[:, None, None] * 6 + row_off + np.arange(r)[None, :, None])
        cc = (cols_f[:, None, None] * 6 + col_off + np.arange(c)[None, None, :])
        rr = np.broadcast_to(rr, (M, r, c)).ravel()
        cc = np.broadcast_to(cc, (M, r, c)).ravel()
        return rr, cc, blocks.ravel()

    # 2. Sparse banded Gauss-Newton iterations
    for _ in range(max_gn_iters):
        coo_r: list[np.ndarray] = []
        coo_c: list[np.ndarray] = []
        coo_v: list[np.ndarray] = []
        grad = np.zeros(dim, dtype=np.float64)

        # (a) Visual pose factors on locked frames
        if len(locked_idx) > 0:
            rr, cc, vv = _mat_coo(locked_idx, locked_idx, 0, 0, vis_info[locked_idx])
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            dR_vis = np.einsum("nji,njk->nik", vis_R_c2w[locked_idx], R[locked_idx])
            r_th = _batch_matrix_to_rodrigues(dR_vis)
            r_p = pos[locked_idx] - vis_pos_local[locked_idx]
            res6 = np.concatenate([r_th, r_p], axis=1)
            g_vis = np.einsum("nij,nj->ni", vis_info[locked_idx], res6)
            grad.reshape(N, 6)[locked_idx] += g_vis

        # (b) Weak absolute boresight-corrected IMU rotation prior on unlocalized frames
        unloc_idx = np.flatnonzero(~vis_locked)
        if len(unloc_idx) > 0:
            eye3 = np.broadcast_to(np.eye(3) * w_abs_rot, (len(unloc_idx), 3, 3))
            rr, cc, vv = _mat_coo(unloc_idx, unloc_idx, 0, 0, eye3)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            dR_abs = np.einsum("nji,njk->nik", R_imu[unloc_idx], R[unloc_idx])
            e_abs = _batch_matrix_to_rodrigues(dR_abs)
            grad.reshape(N, 6)[unloc_idx, 0:3] += w_abs_rot * e_abs

        # (c) Frame-to-frame relative IMU rotation factors
        if N >= 2:
            # J_a = -R_{f+1}^T R_f, J_b = +I_3
            RtR = np.einsum("nji,njk->nik", R[1:], R[:-1])  # (N-1, 3, 3)
            Ja = -RtR
            # J_a^T J_a = I_3 (orthogonal!), J_b^T J_b = I_3, J_a^T J_b = J_a^T = -R_f^T R_{f+1}
            wI = w_imu[:, None, None] * np.eye(3)[None, :, :]
            wJaT = w_imu[:, None, None] * np.swapaxes(Ja, 1, 2)
            wJa = w_imu[:, None, None] * Ja

            rr, cc, vv = _mat_coo(idx_e, idx_e, 0, 0, wI)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            rr, cc, vv = _mat_coo(idx_e + 1, idx_e + 1, 0, 0, wI)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            rr, cc, vv = _mat_coo(idx_e, idx_e + 1, 0, 0, wJaT)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            rr, cc, vv = _mat_coo(idx_e + 1, idx_e, 0, 0, wJa)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)

            # Residuals e_rot[f] = log(dR_imu[f]^T R[f]^T R[f+1])
            dR_cur = np.einsum("nji,njk->nik", R[:-1], R[1:])
            E_mat = np.einsum("nji,njk->nik", dR_imu, dR_cur)
            e_rot = _batch_matrix_to_rodrigues(E_mat)
            we = w_imu[:, None] * e_rot
            g_view = grad.reshape(N, 6)
            g_view[:-1, 0:3] += np.einsum("nji,nj->ni", Ja, we)
            g_view[1:, 0:3] += we

        # (d) Relative GPS displacement factors on vi_bridge edges
        be = np.flatnonzero(w_dpos > 0.0)
        if len(be) > 0:
            w_b = w_dpos[be]
            wI = w_b[:, None, None] * np.eye(3)[None, :, :]
            rr, cc, vv = _mat_coo(be, be, 3, 3, wI)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            rr, cc, vv = _mat_coo(be + 1, be + 1, 3, 3, wI)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            rr, cc, vv = _mat_coo(be, be + 1, 3, 3, -wI)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)
            rr, cc, vv = _mat_coo(be + 1, be, 3, 3, -wI)
            coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)

            e_dp = (pos[be + 1] - pos[be]) - dp_gt[be]  # (K, 3)
            we_dp = w_b[:, None] * e_dp
            g_view = grad.reshape(N, 6)
            np.add.at(g_view[:, 3:6], be, -we_dp)
            np.add.at(g_view[:, 3:6], be + 1, we_dp)

        # (e) Smooth 2nd-order acceleration factors on f = 1..N-2
        if N >= 3:
            mid = np.arange(1, N - 1, dtype=np.int64)
            eye3 = np.eye(3)[None, :, :]
            pairs_acc = [
                (mid - 1, mid - 1, w_acc * c_m * c_m),
                (mid, mid, w_acc * c_0 * c_0),
                (mid + 1, mid + 1, w_acc * c_p * c_p),
                (mid - 1, mid, w_acc * c_m * c_0),
                (mid, mid - 1, w_acc * c_0 * c_m),
                (mid, mid + 1, w_acc * c_0 * c_p),
                (mid + 1, mid, w_acc * c_p * c_0),
                (mid - 1, mid + 1, w_acc * c_m * c_p),
                (mid + 1, mid - 1, w_acc * c_p * c_m),
            ]
            for ra, ca, ww in pairs_acc:
                rr, cc, vv = _mat_coo(ra, ca, 3, 3, ww[:, None, None] * eye3)
                coo_r.append(rr); coo_c.append(cc); coo_v.append(vv)

            acc = (
                c_m[:, None] * pos[:-2]
                + c_0[:, None] * pos[1:-1]
                + c_p[:, None] * pos[2:]
            )
            wa = w_acc[:, None] * acc
            # Accumulate cleanly into grad via np.add.at
            for axis in range(3):
                np.add.at(grad, 6 * (mid - 1) + 3 + axis, c_m * wa[:, axis])
                np.add.at(grad, 6 * mid + 3 + axis, c_0 * wa[:, axis])
                np.add.at(grad, 6 * (mid + 1) + 3 + axis, c_p * wa[:, axis])

        # Tiny Levenberg damping for numerical safety
        diag_idx = np.arange(dim, dtype=np.int64)
        coo_r.append(diag_idx)
        coo_c.append(diag_idx)
        coo_v.append(np.full(dim, 1e-8, dtype=np.float64))

        H = sparse.coo_matrix(
            (np.concatenate(coo_v), (np.concatenate(coo_r), np.concatenate(coo_c))),
            shape=(dim, dim),
        ).tocsc()

        dx = spsolve(H, -grad).reshape(N, 6)
        max_step = float(np.max(np.abs(dx)))
        pos += dx[:, 3:6]
        dth = dx[:, 0:3]
        nz = np.sum(dth * dth, axis=1) > 1e-24
        if np.any(nz):
            dR_upd = _batch_rodrigues_to_matrix(dth[nz])
            R[nz] = np.einsum("nij,njk->nik", R[nz], dR_upd)
        if max_step < 1e-7:
            break

    return pos, R


# ---------------------------------------------------------------------------
# Bridge covariance estimation for unlocalized frames
# ---------------------------------------------------------------------------
def _compute_bridge_gt_variances(
    time_us: np.ndarray,
    vis_locked: np.ndarray,
    gt_vars: np.ndarray,
    prior_pos_var: Tuple[float, float, float],
    prior_rot_var: Tuple[float, float, float],
    diff_pos_m2_s: float = 0.25,
    diff_rot_rad2_s: float = 4e-4,
) -> None:
    """Fill strictly positive, honest `(6,)` GT variances for `~vis_locked` frames in-place."""
    N = len(time_us)
    t_s = (time_us.astype(np.float64) - float(time_us[0])) * 1e-6
    locked = np.flatnonzero(vis_locked)
    prior_v = np.array([*prior_pos_var, *prior_rot_var], dtype=np.float64)
    diff_v = np.array(
        [diff_pos_m2_s, diff_pos_m2_s, diff_pos_m2_s, diff_rot_rad2_s, diff_rot_rad2_s, diff_rot_rad2_s],
        dtype=np.float64,
    )
    if len(locked) == 0:
        gt_vars[:] = prior_v[None, :]
        return

    # Left/right nearest locked index for every frame
    pos_in_locked = np.searchsorted(locked, np.arange(N))
    for f in range(N):
        if vis_locked[f]:
            continue
        idx_r = int(pos_in_locked[f])
        has_l = idx_r > 0
        has_r = idx_r < len(locked)
        if has_l and has_r:
            fl, fr = int(locked[idx_r - 1]), int(locked[idx_r])
            dl = max(1e-4, t_s[f] - t_s[fl])
            dr = max(1e-4, t_s[fr] - t_s[f])
            v_bridge = (dr * gt_vars[fl] + dl * gt_vars[fr]) / (dl + dr) + diff_v * (dl * dr / (dl + dr))
        elif has_l:
            fl = int(locked[idx_r - 1])
            dl = max(1e-4, t_s[f] - t_s[fl])
            v_bridge = gt_vars[fl] + diff_v * dl
        else:
            fr = int(locked[idx_r])
            dr = max(1e-4, t_s[fr] - t_s[f])
            v_bridge = gt_vars[fr] + diff_v * dr
        # Combine with empirical GPS/IMU prior variance in information space
        v_eff = 1.0 / (1.0 / np.maximum(v_bridge, 1e-12) + 1.0 / np.maximum(prior_v, 1e-12))
        gt_vars[f] = np.maximum(v_eff, np.array([1e-8, 1e-8, 1e-8, 1e-10, 1e-10, 1e-10]))


# ---------------------------------------------------------------------------
# Main flight localization pipeline
# ---------------------------------------------------------------------------
def _infer_stream_name(gt_csv: Path, video_path: Path, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    stem = gt_csv.stem
    if stem.startswith("gt_"):
        return stem[3:]
    return video_path.stem


def _decode_single_gray(video_path: Path, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def refine_flight_gt_csv(
    odm_input: Path | str,
    gt_csv: Path | str,
    video_path: Path | str,
    out_dir: Path | str,
    *,
    stream_name: Optional[str] = None,
    flight_slug: Optional[str] = None,
    workers: int = 0,
    use_gpu: bool = True,
    min_lk_corr: int = 40,
    min_inliers: int = 20,
    max_reproj_med_px: float = 2.0,
    tracks_csv: Optional[Path | str] = None,
    reconstruction: Optional[Mapping[str, Any]] = None,
    preloaded_kf_tracks: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    shared_spatial_index: Optional[SpatialPointIndex] = None,
    max_lk_anchors: int = MAX_LK_ANCHORS,
) -> dict[str, Any]:
    """Run zero-shortcut per-frame visual localization and VI polish for one flight.

    Optional `preloaded_kf_tracks` / `shared_spatial_index` let a multi-flight
    caller (Stage 9 runner) hoist the once-per-site `tracks.csv` parse and 3D
    spatial index instead of rebuilding them for every flight.
    """
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    odm_dir = Path(odm_input).resolve()
    gt_path = Path(gt_csv).resolve()
    vid_path = Path(video_path).resolve()
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    stream = _infer_stream_name(gt_path, vid_path, stream_name)
    n_workers = int(workers) if workers > 0 else min(12, max(1, os.cpu_count() or 4))
    max_anchors = int(max_lk_anchors) if int(max_lk_anchors) > 0 else 0

    # 1. Load raw gt_<stream>.csv preserving exact columns and row count
    t_stage = time.perf_counter()
    with gt_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        input_fieldnames = list(reader.fieldnames or [])
        gt_rows = list(reader)
    N = len(gt_rows)
    if N == 0:
        raise ValueError(f"Empty gt CSV: {gt_path}")

    frame_numbers = np.fromiter((int(r["FrameNumber"]) for r in gt_rows), dtype=np.int64, count=N)
    time_us = np.fromiter((int(r["TimeUS"]) for r in gt_rows), dtype=np.int64, count=N)
    fn_to_row = {int(fn): i for i, fn in enumerate(frame_numbers)}

    # 2. Load reconstruction, coords.txt UTM offset, and Brown camera
    coords_path = odm_dir / "odm_georeferencing" / "coords.txt"
    if coords_path.exists():
        e0, n0, crs_line = load_utm_offset_from_coords(coords_path)
    else:
        e0, n0, crs_line = 0.0, 0.0, ""
    utm_offset = np.array([e0, n0, 0.0], dtype=np.float64)

    if reconstruction is None:
        recon_path = odm_dir / "opensfm" / "reconstruction.json"
        if not recon_path.exists():
            raise FileNotFoundError(f"Missing reconstruction.json: {recon_path}")
        raw_recons = json.loads(recon_path.read_text(encoding="utf-8"))
        rec = raw_recons[0]
    else:
        rec = reconstruction

    cam_map = rec.get("cameras") or {}
    if not cam_map:
        for cand in (odm_dir / "opensfm" / "camera_models.json", odm_dir / "cameras.json"):
            if cand.exists():
                cam_map = json.loads(cand.read_text(encoding="utf-8"))
                break
    primary_cid = next(iter(cam_map.keys()))
    cam = clean_brown_camera_entry(cam_map[primary_cid])
    px = brown_dict_to_pixel_params(cam)
    w, h = int(px["width"]), int(px["height"])
    K_cv = np.array(
        [[px["fx"], 0.0, px["cx"]], [0.0, px["fy"], px["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_cv = np.array([px["k1"], px["k2"], px["p1"], px["p2"], px["k3"]], dtype=np.float64)

    # Parse raw GT poses in local UTM-offset coordinates (vectorized exact match to CameraPose)
    raw_e = np.fromiter((float(r["easting"]) for r in gt_rows), dtype=np.float64, count=N)
    raw_n = np.fromiter((float(r["northing"]) for r in gt_rows), dtype=np.float64, count=N)
    raw_z = np.fromiter((float(r["altamsl"]) for r in gt_rows), dtype=np.float64, count=N)
    raw_roll = np.fromiter((float(r["roll_rad"]) for r in gt_rows), dtype=np.float64, count=N)
    raw_pitch = np.fromiter((float(r["pitch_rad"]) for r in gt_rows), dtype=np.float64, count=N)
    raw_yaw = np.fromiter((float(r["yaw_rad"]) for r in gt_rows), dtype=np.float64, count=N)
    gt_pos_local = np.column_stack([raw_e - e0, raw_n - n0, raw_z])
    gt_R_c2w = _batch_rpy_to_cam_to_enu(raw_roll, raw_pitch, raw_yaw)

    # Match registered SfM keyframes for this stream
    shots = rec.get("shots", {})
    kfs: list[dict[str, Any]] = []
    for shot_name, shot in shots.items():
        fl, st, fn = parse_shot_filename(shot_name)
        if st != stream and (stream not in shot_name):
            continue
        if flight_slug and fl and fl != flight_slug:
            continue
        row_idx = fn_to_row.get(fn)
        if row_idx is None:
            continue
        R_w2c = rodrigues_to_matrix(shot["rotation"])
        t_w2c = np.asarray(shot["translation"], dtype=np.float64).reshape(3)
        C_local = -(R_w2c.T @ t_w2c)
        kfs.append({
            "shot": shot_name,
            "frame_number": fn,
            "row_idx": row_idx,
            "R_w2c": R_w2c,
            "t_w2c": t_w2c,
            "R_c2w": R_w2c.T,
            "C_local": C_local,
        })
    kfs.sort(key=lambda x: x["row_idx"])
    if len(kfs) < 2:
        raise RuntimeError(
            f"Found only {len(kfs)} registered keyframes for stream '{stream}' in {odm_dir}"
        )

    # Extract 3D points and build spatial hash index (or reuse a site-level index)
    points_dict = rec.get("points", {})
    if shared_spatial_index is not None:
        spatial_index = shared_spatial_index
        pts_3d = spatial_index.pts
    else:
        pts_3d = np.array(
            [pt["coordinates"] for pt in points_dict.values()], dtype=np.float64
        ).reshape(-1, 3)
        spatial_index = SpatialPointIndex(pts_3d, cell_size_m=20.0)

    # Optional tracks.csv (prefer caller-hoisted parse across flights)
    tracks_path = Path(tracks_csv) if tracks_csv else (odm_dir / "opensfm" / "tracks.csv")
    shot_set = {k["shot"] for k in kfs}
    kf_tracks: dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    has_tracks_csv = False
    if preloaded_kf_tracks is not None:
        has_tracks_csv = True
        kf_tracks = {s: preloaded_kf_tracks[s] for s in shot_set if s in preloaded_kf_tracks}
    elif tracks_path.exists():
        has_tracks_csv = True
        kf_tracks = load_keyframe_tracks_csv(tracks_path, shot_set, points_dict, cam)
    timings["load_and_index_s"] = round(time.perf_counter() - t_stage, 3)

    # 3. Exact boresight & timestamp lag diagnostic
    t_stage = time.perf_counter()
    kf_rows = [k["row_idx"] for k in kfs]
    R_boresight, boresight_diag = estimate_boresight_and_lag(
        kf_rows, [k["R_c2w"] for k in kfs], gt_R_c2w, time_us
    )
    kf_dpos = np.array([k["C_local"] - gt_pos_local[k["row_idx"]] for k in kfs], dtype=np.float64)
    med_gt_offset = np.median(kf_dpos, axis=0)
    rms_gt_pos = np.sqrt(np.mean((kf_dpos - med_gt_offset) ** 2, axis=0))
    prior_pos_var = tuple(max(float(v * v), 0.25) for v in rms_gt_pos)
    rot_prior_rad = max(math.radians(boresight_diag["residual_p90_deg"]), 0.025)
    prior_rot_var = (rot_prior_rad ** 2, rot_prior_rad ** 2, rot_prior_rad ** 2)
    timings["boresight_s"] = round(time.perf_counter() - t_stage, 3)

    # 4. Parallel per-bracket sequential-decode bidirectional LK tracking + outward tails
    t_stage = time.perf_counter()
    # Per-frame candidate storage (filled by worker threads, disjoint frame indices!)
    cand_X: dict[int, np.ndarray] = {}
    cand_uv: dict[int, np.ndarray] = {}
    cand_init_R: dict[int, np.ndarray] = {}
    cand_init_t: dict[int, np.ndarray] = {}
    cand_source: dict[int, str] = {}
    kf_anchors_cache: dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    kf_row_set = set(kf_rows)
    n_brackets = len(kfs) - 1

    def _maybe_cap(
        X: np.ndarray, uv: np.ndarray, ids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if max_anchors > 0 and len(X) > max_anchors:
            return subsample_anchors_grid(X, uv, ids, w, h, max_points=max_anchors)
        return X, uv, ids

    def _get_kf_anchors(
        ki: int,
        gray_k: np.ndarray,
        gray_nbr: Optional[np.ndarray],
        nbr_ki: Optional[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = kfs[ki]
        if k["shot"] in kf_tracks:
            X, uv, pids = kf_tracks[k["shot"]]
            uv_p, d = project_brown_points(X, k["R_w2c"], k["t_w2c"], cam, num_threads=1)
            err = np.linalg.norm(uv_p - uv, axis=1)
            ok = (d > 1.0) & (err < 3.0) & (uv[:, 0] >= 8) & (uv[:, 0] < w - 8) & (uv[:, 1] >= 8) & (uv[:, 1] < h - 8)
            if int(np.sum(ok)) >= 40:
                return _maybe_cap(X[ok], uv[ok], pids[ok])
        R_n = kfs[nbr_ki]["R_w2c"] if nbr_ki is not None else None
        t_n = kfs[nbr_ki]["t_w2c"] if nbr_ki is not None else None
        X_a, uv_a, id_a = extract_verified_anchors_for_pose(
            gray_k, k["R_w2c"], k["t_w2c"], spatial_index, cam,
            gray_nbr=gray_nbr, R_nbr=R_n, t_nbr=t_n,
        )
        return _maybe_cap(X_a, uv_a, id_a)

    # Create FastPyrLkEngine pool (2 concurrent CUDA GPU engines when GPU available,
    # or per-worker single-thread C++17 OpenMP engines on CPU-only hosts).
    import queue

    use_cuda_lk = bool(use_gpu and is_cuda_lk_available())
    n_lk_engines = 2 if use_cuda_lk else n_workers
    lk_engines: list[FastPyrLkEngine] = [
        FastPyrLkEngine(use_gpu=use_cuda_lk, device=0, cpu_threads=1)
        for _ in range(n_lk_engines)
    ]
    lk_pool: queue.Queue[FastPyrLkEngine] = queue.Queue()
    for eng in lk_engines:
        lk_pool.put(eng)
    lk_backend_name = lk_engines[0].backend if lk_engines else "opencv"
    logger.info("LK engine initialized: backend=%s (pool=%d)", lk_backend_name, n_lk_engines)

    def _fast_lk_step(
        eng: FastPyrLkEngine,
        gray_a: np.ndarray,
        gray_b: np.ndarray,
        pts_a: np.ndarray,
        token_a: int = -1,
        token_b: int = -1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        res = eng.lk_step_bidirectional(
            gray_a, gray_b, pts_a, fb_thresh_px=0.5, margin_px=6.0,
            token_a=token_a, token_b=token_b,
        )
        if res is not None:
            return res
        return _lk_step_bidirectional(gray_a, gray_b, pts_a, w, h)

    def _commit_merged_frame(
        f_row: int,
        fwd_X: Optional[np.ndarray],
        fwd_uv: Optional[np.ndarray],
        fwd_id: Optional[np.ndarray],
        bwd_X: Optional[np.ndarray],
        bwd_uv: Optional[np.ndarray],
        bwd_id: Optional[np.ndarray],
    ) -> None:
        Xm, uvm = _merge_fwd_bwd_correspondences(fwd_X, fwd_uv, fwd_id, bwd_X, bwd_uv, bwd_id)
        if len(Xm) < min_lk_corr:
            return
        pnp = _pnp_ransac_pose(Xm, uvm, K_cv, dist_cv, reproj_thresh_px=2.5)
        if pnp is not None and int(np.sum(pnp[2])) >= min_inliers:
            R0, t0, inl = pnp
            cand_X[f_row] = Xm[inl]
            cand_uv[f_row] = uvm[inl]
            cand_init_R[f_row] = R0
            cand_init_t[f_row] = t0
            cand_source[f_row] = "visual_lk_ba"

    def _maybe_reseed(
        gray_cur: np.ndarray,
        gray_nbr: Optional[np.ndarray],
        cur_X: np.ndarray,
        cur_uv: np.ndarray,
        cur_id: np.ndarray,
        prev_pose: Optional[Tuple[int, np.ndarray, np.ndarray]],
        cur_s: int,
        nbr_s: int,
        gap: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Tuple[int, np.ndarray, np.ndarray]]]:
        if not (gap > 30 and len(cur_X) < 160 and len(cur_X) >= min_inliers):
            return cur_X, cur_uv, cur_id, prev_pose
        pnp = _pnp_ransac_pose(cur_X, cur_uv, K_cv, dist_cv, reproj_thresh_px=2.5)
        if pnp is None or int(np.sum(pnp[2])) < min_inliers:
            return cur_X, cur_uv, cur_id, prev_pose
        R_s, t_s, _ = pnp
        # Only pass multi-view neighbor verification when `prev_pose` actually belongs to `nbr_s`
        # (never pair a stale pose from 40 frames ago with an adjacent grayscale frame!).
        use_nbr = (
            gray_nbr is not None
            and prev_pose is not None
            and prev_pose[0] == nbr_s
        )
        R_prev = prev_pose[1] if use_nbr and prev_pose is not None else None
        t_prev = prev_pose[2] if use_nbr and prev_pose is not None else None
        nX, nuv, nid = extract_verified_anchors_for_pose(
            gray_cur, R_s, t_s, spatial_index, cam,
            gray_nbr=gray_nbr if use_nbr else None,
            R_nbr=R_prev, t_nbr=t_prev,
        )
        nX, nuv, nid = _maybe_cap(nX, nuv, nid)
        if len(nX) >= 80:
            return nX, nuv, nid, (cur_s, R_s, t_s)
        return cur_X, cur_uv, cur_id, (cur_s, R_s, t_s)

    def _track_pass_chunked_in_mem(
        grays_arr: np.ndarray,
        rL: int,
        gap: int,
        s_indices: list[int],
        start_idx: int,
        init_X: np.ndarray,
        init_uv: np.ndarray,
        init_id: np.ndarray,
        init_R: np.ndarray,
        init_t: np.ndarray,
        out_X: list[Optional[np.ndarray]],
        out_uv: list[Optional[np.ndarray]],
        out_id: list[Optional[np.ndarray]],
    ) -> None:
        """Track one direction (fwd or bwd) across an already-decoded bracket using 48-frame GPU chains."""
        cur_X, cur_uv, cur_id = init_X, init_uv, init_id
        prev_pose: Optional[Tuple[int, np.ndarray, np.ndarray]] = (start_idx, init_R, init_t)
        prev_idx = start_idx
        consec_fail = 0
        chunk_sz = 48
        total_steps = len(s_indices)
        pos = 0
        while pos < total_steps and consec_fail < LONG_GAP_CONSEC_FAIL:
            sub = s_indices[pos : pos + chunk_sz]
            n_sub = len(sub)
            # Try batched GPU chain when tracks are healthy (>= 160)
            chain_res = None
            if len(cur_uv) >= 160:
                buf_idx = [prev_idx] + sub
                # Slice directly when contiguous ascending, else gather
                if sub[0] == prev_idx + 1 and sub[-1] == prev_idx + n_sub:
                    buf = grays_arr[prev_idx : prev_idx + n_sub + 1]
                elif sub[0] == prev_idx - 1 and sub[-1] == prev_idx - n_sub:
                    buf = np.ascontiguousarray(grays_arr[prev_idx - n_sub : prev_idx + 1][::-1])
                else:
                    buf = np.ascontiguousarray(grays_arr[buf_idx])
                eng = lk_pool.get()
                try:
                    chain_res = eng.track_chain(buf, cur_uv, fb_thresh_px=0.5, margin_px=6.0)
                finally:
                    lk_pool.put(eng)

            step_from = 0
            if chain_res is not None:
                c_uv, c_ok = chain_res
                for k_i, s in enumerate(sub):
                    ok = c_ok[k_i]
                    n_ok = int(np.sum(ok))
                    if n_ok > 0:
                        out_X[s] = cur_X[ok]
                        out_uv[s] = c_uv[k_i][ok].astype(np.float64)
                        out_id[s] = cur_id[ok]
                        consec_fail = 0
                    else:
                        consec_fail += 1
                    nbr_s = prev_idx if k_i == 0 else sub[k_i - 1]
                    if n_ok < 160 or consec_fail >= LONG_GAP_CONSEC_FAIL:
                        if n_ok > 0:
                            cur_X, cur_uv, cur_id = out_X[s], out_uv[s], out_id[s]  # type: ignore[assignment]
                            cur_X, cur_uv, cur_id, prev_pose = _maybe_reseed(
                                grays_arr[s], grays_arr[nbr_s],
                                cur_X, cur_uv, cur_id, prev_pose, s, nbr_s, gap,
                            )
                            if len(cur_X) > 0:
                                out_X[s], out_uv[s], out_id[s] = cur_X, cur_uv, cur_id
                        else:
                            cur_X = cur_X[:0]
                            cur_uv = cur_uv[:0]
                            cur_id = cur_id[:0]
                        prev_idx = s
                        step_from = k_i + 1
                        break
                else:
                    last_s = sub[-1]
                    cur_X, cur_uv, cur_id = out_X[last_s], out_uv[last_s], out_id[last_s]  # type: ignore[assignment]
                    prev_idx = last_s
                    step_from = n_sub

            for k_i in range(step_from, n_sub):
                if consec_fail >= LONG_GAP_CONSEC_FAIL:
                    break
                s = sub[k_i]
                nbr_s = prev_idx
                if len(cur_uv) == 0:
                    consec_fail += 1
                    prev_idx = s
                    continue
                eng = lk_pool.get()
                try:
                    nxt_uv, ok = _fast_lk_step(
                        eng, grays_arr[nbr_s], grays_arr[s], cur_uv,
                        token_a=rL + nbr_s, token_b=rL + s,
                    )
                finally:
                    lk_pool.put(eng)
                cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                if len(cur_X) > 0:
                    out_X[s], out_uv[s], out_id[s] = cur_X, cur_uv, cur_id
                cur_X, cur_uv, cur_id, prev_pose = _maybe_reseed(
                    grays_arr[s], grays_arr[nbr_s],
                    cur_X, cur_uv, cur_id, prev_pose, s, nbr_s, gap,
                )
                if len(cur_X) > 0:
                    out_X[s], out_uv[s], out_id[s] = cur_X, cur_uv, cur_id
                    consec_fail = 0
                else:
                    consec_fail += 1
                prev_idx = s

            pos += n_sub

    def _track_bracket_buffered(
        bi: int,
        grays_arr: np.ndarray,
    ) -> None:
        """Bidirectional buffered LK path using GPU/C++ engine (zero H.264 backward seeks)."""
        kL = kfs[bi]
        kR = kfs[bi + 1]
        rL, rR = int(kL["row_idx"]), int(kR["row_idx"])
        gap = rR - rL
        verify_R = gap <= 45
        X_L, uv_L, id_L = _get_kf_anchors(
            bi, grays_arr[0], grays_arr[-1] if verify_R else None, (bi + 1) if verify_R else None
        )
        X_R, uv_R, id_R = _get_kf_anchors(
            bi + 1, grays_arr[-1], grays_arr[0] if verify_R else None, bi if verify_R else None
        )
        if bi not in kf_anchors_cache and len(X_L) > 0:
            kf_anchors_cache[bi] = (X_L, uv_L, id_L)
        if (bi + 1) not in kf_anchors_cache and len(X_R) > 0:
            kf_anchors_cache[bi + 1] = (X_R, uv_R, id_R)
        if gap <= 1:
            return

        fwd_X: list[Optional[np.ndarray]] = [None] * gap
        fwd_uv: list[Optional[np.ndarray]] = [None] * gap
        fwd_id: list[Optional[np.ndarray]] = [None] * gap
        bwd_X: list[Optional[np.ndarray]] = [None] * gap
        bwd_uv: list[Optional[np.ndarray]] = [None] * gap
        bwd_id: list[Optional[np.ndarray]] = [None] * gap

        if gap > GPU_BRACKET_DIRECT_MAX:
            # Long in-memory bracket: 48-frame chunked GPU chains (bounded VRAM, zero disk seeks!)
            _track_pass_chunked_in_mem(
                grays_arr, rL, gap, list(range(1, gap)), 0,
                X_L, uv_L, id_L, kL["R_w2c"], kL["t_w2c"],
                fwd_X, fwd_uv, fwd_id,
            )
            _track_pass_chunked_in_mem(
                grays_arr, rL, gap, list(range(gap - 1, 0, -1)), gap,
                X_R, uv_R, id_R, kR["R_w2c"], kR["t_w2c"],
                bwd_X, bwd_uv, bwd_id,
            )
            for s in range(1, gap):
                _commit_merged_frame(
                    rL + s, fwd_X[s], fwd_uv[s], fwd_id[s], bwd_X[s], bwd_uv[s], bwd_id[s]
                )
            return

        eng = lk_pool.get()
        try:
            gpu_res = eng.track_bracket(grays_arr, uv_L, uv_R, fb_thresh_px=0.5, margin_px=6.0)
        finally:
            lk_pool.put(eng)

        if gpu_res is not None:
            f_uv_all, f_ok_all, b_uv_all, b_ok_all = gpu_res
            reseed_fwd_s: Optional[int] = None
            for s in range(1, gap):
                ok = f_ok_all[s - 1]
                n_ok = int(np.sum(ok))
                if n_ok > 0:
                    fwd_X[s] = X_L[ok]
                    fwd_uv[s] = f_uv_all[s - 1][ok].astype(np.float64)
                    fwd_id[s] = id_L[ok]
                if gap > 30 and min_inliers <= n_ok < 160:
                    reseed_fwd_s = s
                    break
            if reseed_fwd_s is not None:
                cur_X = fwd_X[reseed_fwd_s]
                cur_uv = fwd_uv[reseed_fwd_s]
                cur_id = fwd_id[reseed_fwd_s]
                assert cur_X is not None and cur_uv is not None and cur_id is not None
                prev_pose_fwd: Optional[Tuple[int, np.ndarray, np.ndarray]] = (0, kL["R_w2c"], kL["t_w2c"])
                cur_X, cur_uv, cur_id, prev_pose_fwd = _maybe_reseed(
                    grays_arr[reseed_fwd_s], grays_arr[reseed_fwd_s - 1],
                    cur_X, cur_uv, cur_id, prev_pose_fwd, reseed_fwd_s, reseed_fwd_s - 1, gap,
                )
                if len(cur_X) > 0:
                    fwd_X[reseed_fwd_s], fwd_uv[reseed_fwd_s], fwd_id[reseed_fwd_s] = cur_X, cur_uv, cur_id
                eng = lk_pool.get()
                try:
                    for s in range(reseed_fwd_s + 1, gap):
                        if len(cur_uv) == 0:
                            break
                        nxt_uv, ok = _fast_lk_step(
                            eng, grays_arr[s - 1], grays_arr[s], cur_uv,
                            token_a=rL + s - 1, token_b=rL + s,
                        )
                        cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                        if len(cur_X) > 0:
                            fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id
                        cur_X, cur_uv, cur_id, prev_pose_fwd = _maybe_reseed(
                            grays_arr[s], grays_arr[s - 1],
                            cur_X, cur_uv, cur_id, prev_pose_fwd, s, s - 1, gap,
                        )
                        if len(cur_X) > 0:
                            fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id
                finally:
                    lk_pool.put(eng)

            reseed_bwd_s: Optional[int] = None
            for s in range(gap - 1, 0, -1):
                ok = b_ok_all[s - 1]
                n_ok = int(np.sum(ok))
                if n_ok > 0:
                    bwd_X[s] = X_R[ok]
                    bwd_uv[s] = b_uv_all[s - 1][ok].astype(np.float64)
                    bwd_id[s] = id_R[ok]
                if gap > 30 and min_inliers <= n_ok < 160:
                    reseed_bwd_s = s
                    break
            if reseed_bwd_s is not None:
                cur_X = bwd_X[reseed_bwd_s]
                cur_uv = bwd_uv[reseed_bwd_s]
                cur_id = bwd_id[reseed_bwd_s]
                assert cur_X is not None and cur_uv is not None and cur_id is not None
                prev_pose_bwd: Optional[Tuple[int, np.ndarray, np.ndarray]] = (gap, kR["R_w2c"], kR["t_w2c"])
                cur_X, cur_uv, cur_id, prev_pose_bwd = _maybe_reseed(
                    grays_arr[reseed_bwd_s], grays_arr[reseed_bwd_s + 1],
                    cur_X, cur_uv, cur_id, prev_pose_bwd, reseed_bwd_s, reseed_bwd_s + 1, gap,
                )
                if len(cur_X) > 0:
                    bwd_X[reseed_bwd_s], bwd_uv[reseed_bwd_s], bwd_id[reseed_bwd_s] = cur_X, cur_uv, cur_id
                eng = lk_pool.get()
                try:
                    for s in range(reseed_bwd_s - 1, 0, -1):
                        if len(cur_uv) == 0:
                            break
                        nxt_uv, ok = _fast_lk_step(
                            eng, grays_arr[s + 1], grays_arr[s], cur_uv,
                            token_a=rL + s + 1, token_b=rL + s,
                        )
                        cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                        if len(cur_X) > 0:
                            bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id
                        cur_X, cur_uv, cur_id, prev_pose_bwd = _maybe_reseed(
                            grays_arr[s], grays_arr[s + 1],
                            cur_X, cur_uv, cur_id, prev_pose_bwd, s, s + 1, gap,
                        )
                        if len(cur_X) > 0:
                            bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id
                finally:
                    lk_pool.put(eng)
        else:
            # Pure OpenCV fallback when neither CUDA nor C++ compiler is available
            cur_X, cur_uv, cur_id = X_L, uv_L, id_L
            prev_pose_fwd = (0, kL["R_w2c"], kL["t_w2c"])
            for s in range(1, gap):
                if len(cur_uv) == 0:
                    break
                nxt_uv, ok = _lk_step_bidirectional(grays_arr[s - 1], grays_arr[s], cur_uv, w, h)
                cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                if len(cur_X) > 0:
                    fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id
                cur_X, cur_uv, cur_id, prev_pose_fwd = _maybe_reseed(
                    grays_arr[s], grays_arr[s - 1],
                    cur_X, cur_uv, cur_id, prev_pose_fwd, s, s - 1, gap,
                )
                if len(cur_X) > 0:
                    fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id

            cur_X, cur_uv, cur_id = X_R, uv_R, id_R
            prev_pose_bwd = (gap, kR["R_w2c"], kR["t_w2c"])
            for s in range(gap - 1, 0, -1):
                if len(cur_uv) == 0:
                    break
                nxt_uv, ok = _lk_step_bidirectional(grays_arr[s + 1], grays_arr[s], cur_uv, w, h)
                cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                if len(cur_X) > 0:
                    bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id
                cur_X, cur_uv, cur_id, prev_pose_bwd = _maybe_reseed(
                    grays_arr[s], grays_arr[s + 1],
                    cur_X, cur_uv, cur_id, prev_pose_bwd, s, s + 1, gap,
                )
                if len(cur_X) > 0:
                    bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id

        for s in range(1, gap):
            _commit_merged_frame(
                rL + s, fwd_X[s], fwd_uv[s], fwd_id[s], bwd_X[s], bwd_uv[s], bwd_id[s]
            )

    def _track_bracket_streaming(cap: cv2.VideoCapture, bi: int) -> Optional[np.ndarray]:
        """Stream long gaps from both ends using cached GPU/C++ LK; skip unreachable interiors."""
        kL = kfs[bi]
        kR = kfs[bi + 1]
        rL, rR = int(kL["row_idx"]), int(kR["row_idx"])
        fnL, fnR = int(frame_numbers[rL]), int(frame_numbers[rR])
        gap = rR - rL

        cap.set(cv2.CAP_PROP_POS_FRAMES, fnL)
        ok_l, bgr_l = cap.read()
        if not ok_l or bgr_l is None:
            return None
        gL = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2GRAY)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnR)
        ok_r, bgr_r = cap.read()
        if not ok_r or bgr_r is None:
            return None
        gR = cv2.cvtColor(bgr_r, cv2.COLOR_BGR2GRAY)

        X_L, uv_L, id_L = _get_kf_anchors(bi, gL, None, None)
        X_R, uv_R, id_R = _get_kf_anchors(bi + 1, gR, None, None)
        if bi not in kf_anchors_cache and len(X_L) > 0:
            kf_anchors_cache[bi] = (X_L, uv_L, id_L)
        if (bi + 1) not in kf_anchors_cache and len(X_R) > 0:
            kf_anchors_cache[bi + 1] = (X_R, uv_R, id_R)
        if gap <= 1:
            return gR

        fwd_X: list[Optional[np.ndarray]] = [None] * gap
        fwd_uv: list[Optional[np.ndarray]] = [None] * gap
        fwd_id: list[Optional[np.ndarray]] = [None] * gap
        bwd_X: list[Optional[np.ndarray]] = [None] * gap
        bwd_uv: list[Optional[np.ndarray]] = [None] * gap
        bwd_id: list[Optional[np.ndarray]] = [None] * gap

        # Forward stream from L in 48-frame chunks (only for extreme gaps > 2000 frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fnL + 1)
        cur_X, cur_uv, cur_id = X_L, uv_L, id_L
        g_prev = gL
        tok_prev = rL
        prev_pose_fwd: Optional[Tuple[int, np.ndarray, np.ndarray]] = (0, kL["R_w2c"], kL["t_w2c"])
        consec_fail = 0
        chunk_sz = 48
        for s0 in range(1, gap, chunk_sz):
            if consec_fail >= LONG_GAP_CONSEC_FAIL:
                break
            s1 = min(gap - 1, s0 + chunk_sz - 1)
            n_read = s1 - s0 + 1
            buf = np.empty((n_read + 1, h, w), dtype=np.uint8)
            buf[0] = g_prev
            actual = 0
            for k_i in range(n_read):
                ok_f, bgr = cap.read()
                if not ok_f or bgr is None:
                    break
                cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY, dst=buf[k_i + 1])
                actual += 1
            if actual == 0:
                break

            chain_res = None
            if len(cur_uv) >= 160:
                eng = lk_pool.get()
                try:
                    chain_res = eng.track_chain(buf[: actual + 1], cur_uv, fb_thresh_px=0.5, margin_px=6.0)
                finally:
                    lk_pool.put(eng)

            step_from = 0
            if chain_res is not None:
                c_uv, c_ok = chain_res
                for k_i in range(actual):
                    s = s0 + k_i
                    ok = c_ok[k_i]
                    n_ok = int(np.sum(ok))
                    if n_ok > 0:
                        fwd_X[s] = cur_X[ok]
                        fwd_uv[s] = c_uv[k_i][ok].astype(np.float64)
                        fwd_id[s] = cur_id[ok]
                        consec_fail = 0
                    else:
                        consec_fail += 1
                    if n_ok < 160 or consec_fail >= LONG_GAP_CONSEC_FAIL:
                        if n_ok > 0:
                            cur_X, cur_uv, cur_id = fwd_X[s], fwd_uv[s], fwd_id[s]  # type: ignore[assignment]
                            cur_X, cur_uv, cur_id, prev_pose_fwd = _maybe_reseed(
                                buf[k_i + 1], buf[k_i], cur_X, cur_uv, cur_id, prev_pose_fwd, s, s - 1, gap
                            )
                            if len(cur_X) > 0:
                                fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id
                        else:
                            cur_X = cur_X[:0]
                            cur_uv = cur_uv[:0]
                            cur_id = cur_id[:0]
                        g_prev = buf[k_i + 1]
                        tok_prev = rL + s
                        step_from = k_i + 1
                        break
                else:
                    last_s = s0 + actual - 1
                    cur_X, cur_uv, cur_id = fwd_X[last_s], fwd_uv[last_s], fwd_id[last_s]  # type: ignore[assignment]
                    g_prev = buf[actual]
                    tok_prev = rL + last_s
                    step_from = actual

            for k_i in range(step_from, actual):
                if consec_fail >= LONG_GAP_CONSEC_FAIL:
                    break
                s = s0 + k_i
                g_cur = buf[k_i + 1]
                tok_cur = rL + s
                if len(cur_uv) == 0:
                    consec_fail += 1
                    if consec_fail >= LONG_GAP_CONSEC_FAIL:
                        break
                    g_prev, tok_prev = g_cur, tok_cur
                    continue
                eng = lk_pool.get()
                try:
                    nxt_uv, ok = _fast_lk_step(eng, g_prev, g_cur, cur_uv, token_a=tok_prev, token_b=tok_cur)
                finally:
                    lk_pool.put(eng)
                cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                if len(cur_X) > 0:
                    fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id
                cur_X, cur_uv, cur_id, prev_pose_fwd = _maybe_reseed(
                    g_cur, g_prev, cur_X, cur_uv, cur_id, prev_pose_fwd, s, s - 1, gap
                )
                if len(cur_X) > 0:
                    fwd_X[s], fwd_uv[s], fwd_id[s] = cur_X, cur_uv, cur_id
                    consec_fail = 0
                else:
                    consec_fail += 1
                    if consec_fail >= LONG_GAP_CONSEC_FAIL:
                        break
                g_prev, tok_prev = g_cur, tok_cur

        # Backward stream from R in reverse-decoded 48-frame chunks
        cur_X, cur_uv, cur_id = X_R, uv_R, id_R
        g_prev = gR
        tok_prev = rR
        prev_pose_bwd: Optional[Tuple[int, np.ndarray, np.ndarray]] = (gap, kR["R_w2c"], kR["t_w2c"])
        consec_fail = 0
        for c0 in range(1, gap, chunk_sz):
            if consec_fail >= LONG_GAP_CONSEC_FAIL:
                break
            c1 = min(gap - 1, c0 + chunk_sz - 1)
            s_lo = gap - c1
            fn_start = fnL + s_lo
            n_read = c1 - c0 + 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn_start)
            buf = np.empty((n_read + 1, h, w), dtype=np.uint8)
            buf[0] = g_prev
            ok_chunk = True
            for k_i in range(n_read):
                ok_f, bgr = cap.read()
                if not ok_f or bgr is None:
                    ok_chunk = False
                    break
                cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY, dst=buf[n_read - k_i])
            if not ok_chunk:
                break

            s_seq = list(range(gap - c0, gap - c1 - 1, -1))
            chain_res = None
            if len(cur_uv) >= 160:
                eng = lk_pool.get()
                try:
                    chain_res = eng.track_chain(buf, cur_uv, fb_thresh_px=0.5, margin_px=6.0)
                finally:
                    lk_pool.put(eng)

            step_from = 0
            if chain_res is not None:
                c_uv, c_ok = chain_res
                for k_i, s in enumerate(s_seq):
                    ok = c_ok[k_i]
                    n_ok = int(np.sum(ok))
                    if n_ok > 0:
                        bwd_X[s] = cur_X[ok]
                        bwd_uv[s] = c_uv[k_i][ok].astype(np.float64)
                        bwd_id[s] = cur_id[ok]
                        consec_fail = 0
                    else:
                        consec_fail += 1
                    if n_ok < 160 or consec_fail >= LONG_GAP_CONSEC_FAIL:
                        if n_ok > 0:
                            cur_X, cur_uv, cur_id = bwd_X[s], bwd_uv[s], bwd_id[s]  # type: ignore[assignment]
                            cur_X, cur_uv, cur_id, prev_pose_bwd = _maybe_reseed(
                                buf[k_i + 1], buf[k_i], cur_X, cur_uv, cur_id, prev_pose_bwd, s, s + 1, gap
                            )
                            if len(cur_X) > 0:
                                bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id
                        else:
                            cur_X = cur_X[:0]
                            cur_uv = cur_uv[:0]
                            cur_id = cur_id[:0]
                        g_prev = buf[k_i + 1]
                        tok_prev = rL + s
                        step_from = k_i + 1
                        break
                else:
                    last_s = s_seq[-1]
                    cur_X, cur_uv, cur_id = bwd_X[last_s], bwd_uv[last_s], bwd_id[last_s]  # type: ignore[assignment]
                    g_prev = buf[n_read]
                    tok_prev = rL + last_s
                    step_from = n_read

            for k_i in range(step_from, n_read):
                if consec_fail >= LONG_GAP_CONSEC_FAIL:
                    break
                s = s_seq[k_i]
                g_cur = buf[k_i + 1]
                tok_cur = rL + s
                if len(cur_uv) == 0:
                    consec_fail += 1
                    if consec_fail >= LONG_GAP_CONSEC_FAIL:
                        break
                    g_prev, tok_prev = g_cur, tok_cur
                    continue
                eng = lk_pool.get()
                try:
                    nxt_uv, ok = _fast_lk_step(eng, g_prev, g_cur, cur_uv, token_a=tok_prev, token_b=tok_cur)
                finally:
                    lk_pool.put(eng)
                cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                if len(cur_X) > 0:
                    bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id
                cur_X, cur_uv, cur_id, prev_pose_bwd = _maybe_reseed(
                    g_cur, g_prev, cur_X, cur_uv, cur_id, prev_pose_bwd, s, s + 1, gap
                )
                if len(cur_X) > 0:
                    bwd_X[s], bwd_uv[s], bwd_id[s] = cur_X, cur_uv, cur_id
                    consec_fail = 0
                else:
                    consec_fail += 1
                    if consec_fail >= LONG_GAP_CONSEC_FAIL:
                        break
                g_prev, tok_prev = g_cur, tok_cur
            if consec_fail >= LONG_GAP_CONSEC_FAIL:
                break

        for s in range(1, gap):
            _commit_merged_frame(
                rL + s, fwd_X[s], fwd_uv[s], fwd_id[s], bwd_X[s], bwd_uv[s], bwd_id[s]
            )
        return gR

    def _track_chunk(bracket_range: Tuple[int, int]) -> None:
        b_start, b_end = bracket_range
        if b_start >= b_end:
            return
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {vid_path}")
        try:
            first_fn = int(frame_numbers[kfs[b_start]["row_idx"]])
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_fn)
            cur_fn = first_fn

            def _read_into(dst: np.ndarray) -> bool:
                nonlocal cur_fn
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    return False
                cur_fn += 1
                cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY, dst=dst)
                return True

            prev_kf_gray: Optional[np.ndarray] = None
            for bi in range(b_start, b_end):
                kL = kfs[bi]
                kR = kfs[bi + 1]
                rL, rR = int(kL["row_idx"]), int(kR["row_idx"])
                fnL, fnR = int(frame_numbers[rL]), int(frame_numbers[rR])
                gap = rR - rL

                if gap > LONG_GAP_STREAM_THRESH:
                    _track_bracket_streaming(cap, bi)
                    # Streaming seeks backwards inside the bracket; force a clean seek on next bracket.
                    prev_kf_gray = None
                    cur_fn = -1
                    continue

                # Short/medium gaps: sequential decode directly into contiguous (gap+1, h, w) uint8 buffer
                grays_arr = np.empty((gap + 1, h, w), dtype=np.uint8)
                if prev_kf_gray is not None and cur_fn == fnL + 1:
                    grays_arr[0] = prev_kf_gray
                else:
                    if cur_fn != fnL:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fnL)
                        cur_fn = fnL
                    if not _read_into(grays_arr[0]):
                        break

                ok_all = True
                for fi in range(1, gap + 1):
                    if not _read_into(grays_arr[fi]):
                        ok_all = False
                        break
                if not ok_all:
                    prev_kf_gray = None
                    continue
                prev_kf_gray = grays_arr[gap].copy()
                _track_bracket_buffered(bi, grays_arr)
        finally:
            cap.release()

    try:
        # LPT-ordered balanced chunks: isolate long-gap brackets (> 150 frames) into their
        # own chunks and dispatch heaviest chunks first so no tail worker stalls the pool.
        bracket_weights = [kfs[i + 1]["row_idx"] - kfs[i]["row_idx"] for i in range(n_brackets)]
        total_w = max(1, sum(bracket_weights))
        n_target_chunks = min(n_brackets, max(n_workers, 12))
        target_per_chunk = max(1.0, total_w / float(n_target_chunks))
        chunks: list[Tuple[int, int]] = []
        cur_start = 0
        acc_w = 0
        for bi, bw in enumerate(bracket_weights):
            if bw > 150:
                if cur_start < bi:
                    chunks.append((cur_start, bi))
                chunks.append((bi, bi + 1))
                cur_start = bi + 1
                acc_w = 0
                continue
            acc_w += bw
            if acc_w >= target_per_chunk:
                chunks.append((cur_start, bi + 1))
                cur_start = bi + 1
                acc_w = 0
        if cur_start < n_brackets:
            chunks.append((cur_start, n_brackets))
        # Sort heaviest chunks first (LPT scheduling) so long gaps start at t=0
        chunks.sort(key=lambda ab: sum(bracket_weights[ab[0]:ab[1]]), reverse=True)

        prev_cv_thr = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=min(n_workers, max(1, len(chunks)))) as ex:
                list(ex.map(_track_chunk, chunks))
        finally:
            cv2.setNumThreads(prev_cv_thr)
        timings["lk_tracking_pnp_s"] = round(time.perf_counter() - t_stage, 3)
        logger.info(
            "Bracket LK+PnP finished in %.2fs (%d intermediate frames locked, backend=%s)",
            timings["lk_tracking_pnp_s"], len(cand_source), lk_backend_name,
        )

        # 5. Outward LK extension before k_first and after k_last (parallelized across both tails)
        t_stage = time.perf_counter()

        def _extend_outward(kf_idx: int, direction: int, max_frames: int = 300) -> None:
            k0 = kfs[kf_idx]
            r0 = int(k0["row_idx"])
            g_prev = _decode_single_gray(vid_path, int(frame_numbers[r0]))
            if g_prev is None:
                return
            anc = kf_anchors_cache.get(kf_idx)
            if anc is None:
                anc = _get_kf_anchors(kf_idx, g_prev, None, None)
            cur_X, cur_uv, cur_id = anc
            if len(cur_X) < min_inliers:
                return
            R_prev, t_prev = k0["R_w2c"], k0["t_w2c"]
            tok_prev = r0
            consec_fail = 0

            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                return
            try:
                chunk_sz = 60
                for c0 in range(1, max_frames + 1, chunk_sz):
                    c1 = min(max_frames, c0 + chunk_sz - 1)
                    step_rows = [r0 + direction * s for s in range(c0, c1 + 1)]
                    step_rows = [r for r in step_rows if 0 <= r < N and r not in kf_row_set]
                    if not step_rows:
                        break
                    if direction == 1:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_numbers[step_rows[0]]))
                        chunk_grays = []
                        for _ in step_rows:
                            ok_r, bgr = cap.read()
                            if not ok_r or bgr is None:
                                break
                            chunk_grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                    else:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_numbers[step_rows[-1]]))
                        fwd_grays = []
                        for _ in range(len(step_rows)):
                            ok_r, bgr = cap.read()
                            if not ok_r or bgr is None:
                                break
                            fwd_grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                        chunk_grays = list(reversed(fwd_grays))

                    stopped = False
                    for f_row, g_cur in zip(step_rows, chunk_grays):
                        eng = lk_pool.get()
                        try:
                            nxt_uv, ok = _fast_lk_step(
                                eng, g_prev, g_cur, cur_uv, token_a=tok_prev, token_b=f_row
                            )
                        finally:
                            lk_pool.put(eng)
                        cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]

                        locked_this = False
                        if len(cur_X) >= min_lk_corr:
                            pnp = _pnp_ransac_pose(cur_X, cur_uv, K_cv, dist_cv, reproj_thresh_px=2.5)
                            if pnp is not None and int(np.sum(pnp[2])) >= min_inliers:
                                R_s, t_s, inl = pnp
                                C_s = -(R_s.T @ t_s)
                                if float(np.linalg.norm(C_s - (gt_pos_local[f_row] + med_gt_offset))) < 25.0:
                                    cand_X[f_row] = cur_X[inl]
                                    cand_uv[f_row] = cur_uv[inl]
                                    cand_init_R[f_row] = R_s
                                    cand_init_t[f_row] = t_s
                                    cand_source[f_row] = "visual_lk_ba"
                                    locked_this = True
                                    consec_fail = 0
                                    if len(cur_X) < 120:
                                        nX, nuv, nid = extract_verified_anchors_for_pose(
                                            g_cur, R_s, t_s, spatial_index, cam,
                                            gray_nbr=g_prev, R_nbr=R_prev, t_nbr=t_prev,
                                        )
                                        if len(nX) >= 60:
                                            cur_X, cur_uv, cur_id = nX, nuv, nid
                                    R_prev, t_prev = R_s, t_s
                        if not locked_this:
                            consec_fail += 1
                            if consec_fail >= 5 or len(cur_X) < min_inliers:
                                stopped = True
                                break
                        g_prev, tok_prev = g_cur, f_row
                    if stopped:
                        break
            finally:
                cap.release()

        with ThreadPoolExecutor(max_workers=2) as ex_tail:
            f_l = ex_tail.submit(_extend_outward, 0, -1, 240)
            f_r = ex_tail.submit(_extend_outward, len(kfs) - 1, +1, 240)
            f_l.result()
            f_r.result()
        timings["outward_extension_s"] = round(time.perf_counter() - t_stage, 3)

        # 6. Automatic RootSIFT + exact GPU L2 fallback (`GpuL2Matcher`) for unlocalized bracket frames.
        # On large missing sets (> 96 frames): parallel chunked sequential decode + strided SIFT
        # probing (stride=6) + bidirectional GPU/C++ LK propagation from SIFT seeds + boundary SIFT.
        t_stage = time.perf_counter()
        first_kf_row, last_kf_row = kf_rows[0], kf_rows[-1]
        missing_airborne = [
            f for f in range(first_kf_row, last_kf_row + 1)
            if (f not in kf_row_set) and (f not in cand_source)
        ]
        logger.info(
            "Outward extension done in %.2fs; %d airborne frames need RootSIFT fallback",
            timings["outward_extension_s"], len(missing_airborne),
        )

        if missing_airborne:
            gpu_matcher = None
            if use_gpu:
                try:
                    from scene_recon.region.odm_v2.fast_match_features import (
                        GpuL2Matcher,
                        cuda_gpu_available,
                    )
                    if cuda_gpu_available():
                        gpu_matcher = GpuL2Matcher(device=0)
                except Exception as exc:
                    logger.warning("GpuL2Matcher unavailable, using CPU L2 fallback: %s", exc)
                    gpu_matcher = None

            kf_sift_cache: dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            kf_rows_arr = np.asarray(kf_rows, dtype=np.int64)
            sift_workers = min(16, max(n_workers, os.cpu_count() or 8))

            def _build_kf_sift_3d(ki: int, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                k = kfs[ki]
                xy, desc = _extract_rootsift(gray, nfeatures=4000)
                if len(xy) < 10:
                    return np.empty((0, 128), np.float32), np.empty((0, 3), np.float64)
                cand_xyz, _ = spatial_index.query_camera_frustum_candidates(k["R_w2c"], k["t_w2c"])
                uv_p, d_p = project_brown_points(cand_xyz, k["R_w2c"], k["t_w2c"], cam, num_threads=1)
                inb = (d_p > 2.0) & (uv_p[:, 0] >= 8) & (uv_p[:, 0] < w - 8) & (uv_p[:, 1] >= 8) & (uv_p[:, 1] < h - 8)
                cand_xyz, uv_p = cand_xyz[inb], uv_p[inb]
                if len(uv_p) < 10:
                    return np.empty((0, 128), np.float32), np.empty((0, 3), np.float64)
                tree_2d = cKDTree(uv_p)
                dists, idxs = tree_2d.query(xy, distance_upper_bound=2.5)
                ok = np.isfinite(dists) & (idxs < len(cand_xyz))
                return (
                    np.ascontiguousarray(desc[ok], dtype=np.float32),
                    np.ascontiguousarray(cand_xyz[idxs[ok]], dtype=np.float64),
                )

            needed_kis: set[int] = set()
            for f_row in missing_airborne:
                pos_k = int(np.searchsorted(kf_rows_arr, f_row))
                for dk in (-1, 0, -2, 1):
                    ki = pos_k + dk
                    if 0 <= ki < len(kfs):
                        needed_kis.add(ki)

            try:
                # 6a. Decode + RootSIFT neighbor keyframes in parallel
                def _prep_one_kf(ki: int) -> Tuple[int, Tuple[np.ndarray, np.ndarray]]:
                    g = _decode_single_gray(vid_path, int(frame_numbers[kfs[ki]["row_idx"]]))
                    if g is None:
                        empty = (np.empty((0, 128), np.float32), np.empty((0, 3), np.float64))
                        return ki, empty
                    return ki, _build_kf_sift_3d(ki, g)

                prev_cv_thr = cv2.getNumThreads()
                cv2.setNumThreads(1)
                try:
                    with ThreadPoolExecutor(max_workers=min(sift_workers, max(1, len(needed_kis)))) as ex:
                        for ki, res in ex.map(_prep_one_kf, sorted(needed_kis)):
                            kf_sift_cache[ki] = res
                finally:
                    cv2.setNumThreads(prev_cv_thr)

                # 6b. Parallel chunked sequential decode of missing ranges
                ranges = contiguous_index_ranges(missing_airborne)
                decode_chunks: list[Tuple[int, int]] = []
                for a, b in ranges:
                    step_c = 250
                    for c0 in range(a, b + 1, step_c):
                        decode_chunks.append((c0, min(b, c0 + step_c - 1)))

                frame_gray: dict[int, np.ndarray] = {}

                def _decode_chunk(ab: Tuple[int, int]) -> dict[int, np.ndarray]:
                    a0, b0 = ab
                    local_map: dict[int, np.ndarray] = {}
                    cap_c = cv2.VideoCapture(str(vid_path))
                    if not cap_c.isOpened():
                        return local_map
                    try:
                        cap_c.set(cv2.CAP_PROP_POS_FRAMES, int(frame_numbers[a0]))
                        for f_r in range(a0, b0 + 1):
                            ok_r, bgr = cap_c.read()
                            if not ok_r or bgr is None:
                                break
                            local_map[f_r] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    finally:
                        cap_c.release()
                    return local_map

                with ThreadPoolExecutor(max_workers=min(8, max(1, len(decode_chunks)))) as ex:
                    for part in ex.map(_decode_chunk, decode_chunks):
                        frame_gray.update(part)

                def _run_sift_on_subset(target_rows: list[int]) -> list[int]:
                    """Run parallel RootSIFT + GPU L2 match + PnP on `target_rows`; return localized rows."""
                    valid_rows = [f for f in target_rows if f in frame_gray and f not in cand_source]
                    if not valid_rows:
                        return []

                    def _sift_one(f_row: int) -> Tuple[int, np.ndarray, np.ndarray]:
                        xy, desc = _extract_rootsift(frame_gray[f_row], nfeatures=4000)
                        return f_row, xy, desc

                    sift_feats: dict[int, Tuple[np.ndarray, np.ndarray]] = {}
                    cv2.setNumThreads(1)
                    try:
                        with ThreadPoolExecutor(max_workers=sift_workers) as ex:
                            for f_row, xy, desc in ex.map(_sift_one, valid_rows):
                                if len(xy) >= min_inliers:
                                    sift_feats[f_row] = (xy, desc)
                    finally:
                        cv2.setNumThreads(prev_cv_thr)

                    # Match (serial on GPU matcher) then PnP in parallel
                    matched_pairs: list[Tuple[int, np.ndarray, np.ndarray]] = []
                    for f_row in valid_rows:
                        feat = sift_feats.get(f_row)
                        if feat is None:
                            continue
                        xy_f, desc_f = feat
                        pos_k = int(np.searchsorted(kf_rows_arr, f_row))
                        nbr_kis: list[int] = []
                        for dk in (-1, 0, -2, 1):
                            ki = pos_k + dk
                            if 0 <= ki < len(kfs) and ki not in nbr_kis:
                                nbr_kis.append(ki)
                        X_all: list[np.ndarray] = []
                        uv_all: list[np.ndarray] = []
                        for ki in nbr_kis[:3]:
                            desc_k, X_k = kf_sift_cache.get(
                                ki, (np.empty((0, 128), np.float32), np.empty((0, 3), np.float64))
                            )
                            if len(desc_k) < 10:
                                continue
                            if gpu_matcher is not None:
                                m = gpu_matcher.match_descriptors(
                                    desc_f, desc_k, lowes_ratio=0.8, symmetric=True, key2=f"kf_{ki}"
                                )
                            else:
                                m = _match_descriptors_cpu(desc_f, desc_k, lowes_ratio=0.8)
                            if len(m) > 0:
                                X_all.append(X_k[m[:, 1]])
                                uv_all.append(xy_f[m[:, 0]])
                        if X_all:
                            matched_pairs.append((f_row, np.vstack(X_all), np.vstack(uv_all)))

                    def _pnp_one(item: Tuple[int, np.ndarray, np.ndarray]):
                        f_row, Xm, uvm = item
                        pnp = _pnp_ransac_pose(Xm, uvm, K_cv, dist_cv, reproj_thresh_px=2.5)
                        if pnp is not None and int(np.sum(pnp[2])) >= min_inliers:
                            return f_row, Xm, uvm, pnp
                        return None

                    locked_out: list[int] = []
                    with ThreadPoolExecutor(max_workers=min(n_workers, max(1, len(matched_pairs)))) as ex:
                        for res_p in ex.map(_pnp_one, matched_pairs):
                            if res_p is None:
                                continue
                            f_row, Xm, uvm, (R_pnp, t_pnp, inl) = res_p
                            cand_X[f_row] = Xm[inl]
                            cand_uv[f_row] = uvm[inl]
                            cand_init_R[f_row] = R_pnp
                            cand_init_t[f_row] = t_pnp
                            cand_source[f_row] = "visual_sift_ba"
                            locked_out.append(f_row)
                    return locked_out

                if len(missing_airborne) <= 96:
                    _run_sift_on_subset(missing_airborne)
                else:
                    # 6c. Strided SIFT probe (stride=6) across every missing run
                    probe_rows: list[int] = []
                    for a, b in ranges:
                        probe_rows.extend(range(a, b + 1, SIFT_PROBE_STRIDE))
                        if probe_rows[-1] != b:
                            probe_rows.append(b)
                    sift_seeds = sorted(_run_sift_on_subset(probe_rows))

                    # 6d. Bidirectional GPU/C++ LK propagation from every SIFT seed into adjacent missing frames
                    if sift_seeds:
                        def _propagate_from_seed(f_seed: int) -> None:
                            need_fwd = ((f_seed + 1) in frame_gray) and ((f_seed + 1) not in cand_source)
                            need_bwd = ((f_seed - 1) in frame_gray) and ((f_seed - 1) not in cand_source)
                            if not need_fwd and not need_bwd:
                                return
                            g_seed = frame_gray.get(f_seed)
                            if g_seed is None:
                                return
                            R_s0 = cand_init_R[f_seed]
                            t_s0 = cand_init_t[f_seed]
                            C_s0 = -(R_s0.T @ t_s0)
                            if float(np.linalg.norm(C_s0 - (gt_pos_local[f_seed] + med_gt_offset))) > 30.0:
                                return
                            nX, nuv, nid = extract_verified_anchors_for_pose(
                                g_seed, R_s0, t_s0, spatial_index, cam,
                            )
                            if len(nX) >= 40:
                                seed_X, seed_uv, seed_id = nX, nuv, nid
                            else:
                                seed_X = cand_X[f_seed]
                                seed_uv = cand_uv[f_seed]
                                seed_id = np.arange(len(seed_X), dtype=np.int32)
                            if len(seed_X) < min_inliers:
                                return

                            for direction, needed in ((+1, need_fwd), (-1, need_bwd)):
                                if not needed:
                                    continue
                                cur_X, cur_uv, cur_id = seed_X, seed_uv, seed_id
                                g_prev = g_seed
                                tok_prev = f_seed
                                R_prev, t_prev = R_s0, t_s0
                                consec_fail = 0
                                f_cur = f_seed + direction
                                while f_cur in frame_gray and f_cur not in cand_source:
                                    g_cur = frame_gray[f_cur]
                                    eng = lk_pool.get()
                                    try:
                                        nxt_uv, ok = _fast_lk_step(
                                            eng, g_prev, g_cur, cur_uv, token_a=tok_prev, token_b=f_cur
                                        )
                                    finally:
                                        lk_pool.put(eng)
                                    cur_X, cur_uv, cur_id = cur_X[ok], nxt_uv[ok], cur_id[ok]
                                    locked_this = False
                                    if len(cur_X) >= min_lk_corr:
                                        pnp = _pnp_ransac_pose(cur_X, cur_uv, K_cv, dist_cv, reproj_thresh_px=2.5)
                                        if pnp is not None and int(np.sum(pnp[2])) >= min_inliers:
                                            R_s, t_s, inl = pnp
                                            C_s = -(R_s.T @ t_s)
                                            if float(np.linalg.norm(C_s - (gt_pos_local[f_cur] + med_gt_offset))) < 25.0:
                                                cand_X[f_cur] = cur_X[inl]
                                                cand_uv[f_cur] = cur_uv[inl]
                                                cand_init_R[f_cur] = R_s
                                                cand_init_t[f_cur] = t_s
                                                cand_source[f_cur] = "visual_lk_ba"
                                                locked_this = True
                                                consec_fail = 0
                                                if len(cur_X) < 120:
                                                    rX, ruv, rid = extract_verified_anchors_for_pose(
                                                        g_cur, R_s, t_s, spatial_index, cam,
                                                        gray_nbr=g_prev, R_nbr=R_prev, t_nbr=t_prev,
                                                    )
                                                    if len(rX) >= 60:
                                                        cur_X, cur_uv, cur_id = rX, ruv, rid
                                                R_prev, t_prev = R_s, t_s
                                    if not locked_this:
                                        consec_fail += 1
                                        if consec_fail >= 4 or len(cur_X) < min_inliers:
                                            break
                                    g_prev, tok_prev = g_cur, f_cur
                                    f_cur += direction

                        for f_seed in sift_seeds:
                            _propagate_from_seed(f_seed)

                    # 6e. Edge-only boundary SIFT refinement: check up to 4 frames past each cluster endpoint
                    boundary_rows: list[int] = []
                    missing_set = set(missing_airborne)
                    newly_locked = sorted(f for f in missing_airborne if f in cand_source)
                    checked_b: set[int] = set()
                    for cl_a, cl_b in contiguous_index_ranges(newly_locked):
                        for df in range(1, 5):
                            for nb in (cl_a - df, cl_b + df):
                                if nb in missing_set and nb not in cand_source and nb not in checked_b:
                                    checked_b.add(nb)
                                    boundary_rows.append(nb)
                    if boundary_rows:
                        _run_sift_on_subset(sorted(boundary_rows))

                frame_gray.clear()
            finally:
                if gpu_matcher is not None:
                    gpu_matcher.close()
        timings["sift_fallback_s"] = round(time.perf_counter() - t_stage, 3)
    finally:
        for eng in lk_engines:
            eng.close()

    # 7. Batch C++17 OpenMP Brown Pose-Only LM BA on all localized frames + exact covariance on keyframes
    t_stage = time.perf_counter()
    vis_locked = np.zeros(N, dtype=bool)
    is_keyframe = np.zeros(N, dtype=bool)
    sources = ["vi_bridge"] * N
    vis_pos_local = np.zeros((N, 3), dtype=np.float64)
    vis_R_c2w = np.zeros((N, 3, 3), dtype=np.float64)
    vis_hessian_se3 = np.zeros((N, 6, 6), dtype=np.float64)
    vis_cov_se3 = np.zeros((N, 6, 6), dtype=np.float64)
    vis_sigma2_px = np.ones(N, dtype=np.float64)
    num_corr_arr = np.zeros(N, dtype=np.int32)
    num_inliers_arr = np.zeros(N, dtype=np.int32)
    reproj_med_arr = np.full(N, float("nan"), dtype=np.float64)
    reproj_p90_arr = np.full(N, float("nan"), dtype=np.float64)

    # 7a. Refine all candidate non-keyframe frames in one parallel C++ batch
    cand_rows = sorted(cand_source.keys())
    cand_X_stacked: Optional[np.ndarray] = None
    cand_uv_stacked: Optional[np.ndarray] = None
    cand_ba_off: Optional[np.ndarray] = None
    if cand_rows:
        offsets = [0]
        X_flat = []
        uv_flat = []
        Ri_list = []
        ti_list = []
        for f_row in cand_rows:
            X_flat.append(cand_X[f_row])
            uv_flat.append(cand_uv[f_row])
            offsets.append(offsets[-1] + len(cand_X[f_row]))
            Ri_list.append(cand_init_R[f_row])
            ti_list.append(cand_init_t[f_row])

        cand_ba_off = np.asarray(offsets, dtype=np.int32)
        cand_X_stacked = np.vstack(X_flat)
        cand_uv_stacked = np.vstack(uv_flat)
        ba_threads = max(1, os.cpu_count() or 8)
        ba_res = refine_poses_brown_lm_batch(
            cand_ba_off,
            cand_X_stacked,
            cand_uv_stacked,
            np.asarray(Ri_list, dtype=np.float64),
            np.asarray(ti_list, dtype=np.float64),
            cam,
            obs_in_pixels=True,
            max_iters=25,
            huber_delta_px=1.5,
            loss="huber",
            inlier_thresh_px=2.0,
            min_depth=0.5,
            lambda_reg=1e-9,
            min_sigma_px=0.25,
            num_threads=ba_threads,
        )
        med_all, p90_all = compute_frame_reproj_stats_fast(
            cand_ba_off, ba_res["residuals_px"], ba_res["inlier_mask"], num_threads=ba_threads
        )

        for bi, f_row in enumerate(cand_rows):
            s0, s1 = offsets[bi], offsets[bi + 1]
            n_inl = int(ba_res["num_inliers"][bi])
            if n_inl < min_inliers or not bool(ba_res["converged"][bi]):
                continue
            med_px = float(med_all[bi])
            if med_px >= max_reproj_med_px:
                continue
            R_w2c = ba_res["R_w2c"][bi]
            t_w2c = ba_res["t_w2c"][bi]
            R_c2w = R_w2c.T
            C_loc = -(R_c2w @ t_w2c)
            # Sanity check vs boresight-corrected GT (rejects wild PnP outliers)
            pos_dev = float(np.linalg.norm(C_loc - (gt_pos_local[f_row] + med_gt_offset)))
            rot_dev = _rotation_angle_deg((gt_R_c2w[f_row] @ R_boresight).T @ R_c2w)
            if pos_dev > 30.0 or rot_dev > 25.0:
                continue

            vis_locked[f_row] = True
            sources[f_row] = cand_source[f_row]
            vis_pos_local[f_row] = C_loc
            vis_R_c2w[f_row] = R_c2w
            vis_hessian_se3[f_row] = ba_res["hessian_se3"][bi]
            vis_cov_se3[f_row] = ba_res["cov_se3"][bi]
            vis_sigma2_px[f_row] = float(ba_res["sigma2_px"][bi])
            num_corr_arr[f_row] = s1 - s0
            num_inliers_arr[f_row] = n_inl
            reproj_med_arr[f_row] = med_px
            reproj_p90_arr[f_row] = float(p90_all[bi])

    # 7b. Evaluate exact fixed-pose residuals & covariance on all SfM BA keyframes (max_iters=0)
    kf_eval_indices = []
    kf_offsets = [0]
    kf_X_flat = []
    kf_uv_flat = []
    kf_Ri = []
    kf_ti = []
    for ki, k in enumerate(kfs):
        f_row = int(k["row_idx"])
        vis_locked[f_row] = True
        is_keyframe[f_row] = True
        sources[f_row] = "sfm_ba"
        vis_pos_local[f_row] = k["C_local"]
        vis_R_c2w[f_row] = k["R_c2w"]
        anc = kf_anchors_cache.get(ki)
        if anc is not None and len(anc[0]) >= 6:
            kf_eval_indices.append(f_row)
            kf_X_flat.append(anc[0])
            kf_uv_flat.append(anc[1])
            kf_offsets.append(kf_offsets[-1] + len(anc[0]))
            kf_Ri.append(k["R_w2c"])
            kf_ti.append(k["t_w2c"])

    if kf_eval_indices:
        kf_off_arr = np.asarray(kf_offsets, dtype=np.int32)
        kf_threads = max(1, os.cpu_count() or 8)
        kf_res = refine_poses_brown_lm_batch(
            kf_off_arr,
            np.vstack(kf_X_flat),
            np.vstack(kf_uv_flat),
            np.asarray(kf_Ri, dtype=np.float64),
            np.asarray(kf_ti, dtype=np.float64),
            cam,
            obs_in_pixels=True,
            max_iters=0,  # Exact evaluation at fixed SfM BA pose!
            huber_delta_px=1.5,
            loss="huber",
            inlier_thresh_px=2.0,
            min_depth=0.5,
            lambda_reg=1e-9,
            min_sigma_px=0.25,
            num_threads=kf_threads,
        )
        kf_med, kf_p90 = compute_frame_reproj_stats_fast(
            kf_off_arr, kf_res["residuals_px"], kf_res["inlier_mask"], num_threads=kf_threads
        )
        for bi, f_row in enumerate(kf_eval_indices):
            s0, s1 = kf_offsets[bi], kf_offsets[bi + 1]
            n_inl = int(kf_res["num_inliers"][bi])
            vis_hessian_se3[f_row] = kf_res["hessian_se3"][bi]
            vis_cov_se3[f_row] = kf_res["cov_se3"][bi]
            vis_sigma2_px[f_row] = float(kf_res["sigma2_px"][bi])
            num_corr_arr[f_row] = s1 - s0
            num_inliers_arr[f_row] = n_inl
            if n_inl > 0:
                reproj_med_arr[f_row] = float(kf_med[bi])
                reproj_p90_arr[f_row] = float(kf_p90[bi])
    timings["brown_lm_ba_s"] = round(time.perf_counter() - t_stage, 3)

    # 8. Sparse Visual-Inertial Factor-Graph Continuity Polish across all [0..N-1]
    t_stage = time.perf_counter()
    final_pos_local, final_R_c2w = vi_smooth_trajectory(
        time_us,
        gt_pos_local,
        gt_R_c2w,
        R_boresight,
        vis_locked,
        is_keyframe,
        vis_pos_local,
        vis_R_c2w,
        vis_hessian_se3,
        vis_sigma2_px,
    )
    # Re-evaluate exact reprojection residuals at the FINAL polished poses for 100% honest reporting
    # Zero-copy reuse of cand_X_stacked / cand_uv_stacked from Step 7a avoids a 3+ GB re-stack.
    if cand_rows and cand_X_stacked is not None and cand_uv_stacked is not None and cand_ba_off is not None:
        cand_rows_arr = np.asarray(cand_rows, dtype=np.int64)
        p_R = np.ascontiguousarray(np.swapaxes(final_R_c2w[cand_rows_arr], 1, 2))
        p_t = np.ascontiguousarray(-np.einsum("nij,nj->ni", p_R, final_pos_local[cand_rows_arr]))
        post_threads = max(1, os.cpu_count() or 8)
        post_res = refine_poses_brown_lm_batch(
            cand_ba_off,
            cand_X_stacked,
            cand_uv_stacked,
            p_R,
            p_t,
            cam,
            obs_in_pixels=True,
            max_iters=0,
            inlier_thresh_px=2.0,
            min_depth=0.5,
            lambda_reg=1e-9,
            min_sigma_px=0.25,
            num_threads=post_threads,
        )
        post_med, post_p90 = compute_frame_reproj_stats_fast(
            cand_ba_off, post_res["residuals_px"], post_res["inlier_mask"], num_threads=post_threads
        )
        for bi, f_row in enumerate(cand_rows):
            if not (vis_locked[f_row] and not is_keyframe[f_row]):
                continue
            n_inl = int(post_res["num_inliers"][bi])
            num_inliers_arr[f_row] = n_inl
            if n_inl > 0:
                reproj_med_arr[f_row] = float(post_med[bi])
                reproj_p90_arr[f_row] = float(post_p90[bi])
            vis_cov_se3[f_row] = post_res["cov_se3"][bi]
    timings["vi_polish_s"] = round(time.perf_counter() - t_stage, 3)

    # 9. Propagate exact 6x6 covariances to UTM + (roll, pitch, yaw) variances + bridge covariances
    t_stage = time.perf_counter()
    gt_vars = np.zeros((N, 6), dtype=np.float64)
    for f in np.flatnonzero(vis_locked):
        R_w2c = final_R_c2w[f].T
        if np.any(vis_cov_se3[f]):
            gt_vars[f] = propagate_se3_cov_to_gt_variances(R_w2c, vis_cov_se3[f])
        else:
            gt_vars[f] = np.array([1e-4, 1e-4, 2e-4, 1e-7, 1e-7, 1e-7], dtype=np.float64)
    _compute_bridge_gt_variances(
        time_us, vis_locked, gt_vars, prior_pos_var, prior_rot_var
    )

    # 10. Write gt_<stream>.refined.csv and gt_<stream>.refinement_audit.csv (vectorized + fast writer)
    refined_csv_path = dest / f"gt_{stream}.refined.csv"
    audit_csv_path = dest / f"gt_{stream}.refinement_audit.csv"
    report_json_path = dest / f"gt_{stream}.refinement_report.json"

    final_e = final_pos_local[:, 0] + e0
    final_n = final_pos_local[:, 1] + n0
    final_z = final_pos_local[:, 2]
    final_roll, final_pitch, final_yaw = _batch_cam_to_enu_to_rpy(final_R_c2w)

    dpos_all = final_pos_local - gt_pos_local
    dE_arr = dpos_all[:, 0].copy()
    dN_arr = dpos_all[:, 1].copy()
    dZ_arr = dpos_all[:, 2].copy()
    dR_rel = np.einsum("nji,njk->nik", gt_R_c2w, final_R_c2w)
    cos_d = np.clip(0.5 * (dR_rel[:, 0, 0] + dR_rel[:, 1, 1] + dR_rel[:, 2, 2] - 1.0), -1.0, 1.0)
    drot_arr = np.degrees(np.arccos(cos_d))
    sigma_pos_arr = np.sqrt(gt_vars[:, 0] + gt_vars[:, 1] + gt_vars[:, 2])
    sigma_rot_arr = np.degrees(np.sqrt(gt_vars[:, 3] + gt_vars[:, 4] + gt_vars[:, 5]))

    audit_fields = [
        "TimeUS", "FrameNumber", "source", "num_corr", "num_inliers",
        "reproj_med_px", "reproj_p90_px",
        "dE_m", "dN_m", "dZ_m", "drot_deg", "sigma_pos_m", "sigma_rot_deg",
    ]
    col_idx = {name: i for i, name in enumerate(input_fieldnames)}
    override_cols = {
        "easting", "northing", "altamsl",
        "roll_rad", "pitch_rad", "yaw_rad",
        "cov_easting_easting", "cov_northing_northing", "cov_alt_alt",
        "cov_roll_roll", "cov_pitch_pitch", "cov_yaw_yaw",
    }
    has_all_override = override_cols.issubset(col_idx)

    with (
        refined_csv_path.open("w", newline="", encoding="utf-8") as fh_ref,
        audit_csv_path.open("w", newline="", encoding="utf-8") as fh_aud,
    ):
        w_ref = csv.writer(fh_ref)
        w_ref.writerow(input_fieldnames)
        w_aud = csv.writer(fh_aud)
        w_aud.writerow(audit_fields)

        if has_all_override:
            i_e, i_n, i_z = col_idx["easting"], col_idx["northing"], col_idx["altamsl"]
            i_r, i_p, i_y = col_idx["roll_rad"], col_idx["pitch_rad"], col_idx["yaw_rad"]
            i_ce, i_cn, i_cz = col_idx["cov_easting_easting"], col_idx["cov_northing_northing"], col_idx["cov_alt_alt"]
            i_cr, i_cp, i_cy = col_idx["cov_roll_roll"], col_idx["cov_pitch_pitch"], col_idx["cov_yaw_yaw"]
            for f in range(N):
                gr = gt_rows[f]
                row_vals = [gr[k] for k in input_fieldnames]
                v = gt_vars[f]
                row_vals[i_e] = f"{final_e[f]:.10f}"
                row_vals[i_n] = f"{final_n[f]:.10f}"
                row_vals[i_z] = f"{final_z[f]:.10f}"
                row_vals[i_r] = f"{final_roll[f]:.12f}"
                row_vals[i_p] = f"{final_pitch[f]:.12f}"
                row_vals[i_y] = f"{final_yaw[f]:.12f}"
                row_vals[i_ce] = f"{v[0]:.6e}"
                row_vals[i_cn] = f"{v[1]:.6e}"
                row_vals[i_cz] = f"{v[2]:.6e}"
                row_vals[i_cr] = f"{v[3]:.6e}"
                row_vals[i_cp] = f"{v[4]:.6e}"
                row_vals[i_cy] = f"{v[5]:.6e}"
                w_ref.writerow(row_vals)
                rm = reproj_med_arr[f]
                rp = reproj_p90_arr[f]
                w_aud.writerow([
                    gr["TimeUS"], gr["FrameNumber"], sources[f],
                    int(num_corr_arr[f]), int(num_inliers_arr[f]),
                    "" if math.isnan(rm) else f"{rm:.4f}",
                    "" if math.isnan(rp) else f"{rp:.4f}",
                    f"{dE_arr[f]:.4f}", f"{dN_arr[f]:.4f}", f"{dZ_arr[f]:.4f}",
                    f"{drot_arr[f]:.4f}", f"{sigma_pos_arr[f]:.5f}", f"{sigma_rot_arr[f]:.5f}",
                ])
        else:
            w_ref_d = csv.DictWriter(fh_ref, fieldnames=input_fieldnames)
            for f in range(N):
                gr = gt_rows[f]
                v = gt_vars[f]
                out_row = dict(gr)
                out_row["easting"] = f"{final_e[f]:.10f}"
                out_row["northing"] = f"{final_n[f]:.10f}"
                out_row["altamsl"] = f"{final_z[f]:.10f}"
                out_row["roll_rad"] = f"{final_roll[f]:.12f}"
                out_row["pitch_rad"] = f"{final_pitch[f]:.12f}"
                out_row["yaw_rad"] = f"{final_yaw[f]:.12f}"
                out_row["cov_easting_easting"] = f"{v[0]:.6e}"
                out_row["cov_northing_northing"] = f"{v[1]:.6e}"
                out_row["cov_alt_alt"] = f"{v[2]:.6e}"
                out_row["cov_roll_roll"] = f"{v[3]:.6e}"
                out_row["cov_pitch_pitch"] = f"{v[4]:.6e}"
                out_row["cov_yaw_yaw"] = f"{v[5]:.6e}"
                w_ref_d.writerow(out_row)
                rm = reproj_med_arr[f]
                rp = reproj_p90_arr[f]
                w_aud.writerow([
                    gr["TimeUS"], gr["FrameNumber"], sources[f],
                    int(num_corr_arr[f]), int(num_inliers_arr[f]),
                    "" if math.isnan(rm) else f"{rm:.4f}",
                    "" if math.isnan(rp) else f"{rp:.4f}",
                    f"{dE_arr[f]:.4f}", f"{dN_arr[f]:.4f}", f"{dZ_arr[f]:.4f}",
                    f"{drot_arr[f]:.4f}", f"{sigma_pos_arr[f]:.5f}", f"{sigma_rot_arr[f]:.5f}",
                ])
    timings["export_csv_s"] = round(time.perf_counter() - t_stage, 3)
    timings["total_s"] = round(time.perf_counter() - t_start, 3)

    # 11. Compute summary metrics & boundary continuity diagnostics
    source_counts: dict[str, int] = {}
    for s in sources:
        source_counts[s] = source_counts.get(s, 0) + 1

    airborne_slice = slice(first_kf_row, last_kf_row + 1)
    n_airborne = last_kf_row - first_kf_row + 1
    n_airborne_vis = int(np.sum(vis_locked[airborne_slice]))
    airborne_vis_pct = 100.0 * n_airborne_vis / max(1, n_airborne)

    reproj_eval_mask = vis_locked & np.isfinite(reproj_med_arr) & (True if has_tracks_csv else ~is_keyframe)
    vis_reproj_valid = reproj_med_arr[reproj_eval_mask]
    vis_p90_valid = reproj_p90_arr[reproj_eval_mask]

    # Keyframe boundary continuity: compare 2nd-order step jump at keyframe vs neighbor frames
    kf_pos_jumps = []
    kf_rot_jumps = []
    for f in kf_rows:
        if 1 <= f < N - 1:
            interp_p = 0.5 * (final_pos_local[f - 1] + final_pos_local[f + 1])
            kf_pos_jumps.append(float(np.linalg.norm(final_pos_local[f] - interp_p)))
            dR_l = matrix_to_rodrigues(final_R_c2w[f - 1].T @ final_R_c2w[f])
            dR_r = matrix_to_rodrigues(final_R_c2w[f].T @ final_R_c2w[f + 1])
            kf_rot_jumps.append(float(np.degrees(np.linalg.norm(dR_r - dR_l))))

    report: dict[str, Any] = {
        "stream": stream,
        "odm_input": str(odm_dir),
        "gt_csv": str(gt_path),
        "video_path": str(vid_path),
        "crs": crs_line,
        "utm_offset": [e0, n0, 0.0],
        "used_tracks_csv": has_tracks_csv,
        "num_3d_points": int(len(pts_3d)),
        "total_rows": N,
        "keyframe_range": [int(frame_numbers[first_kf_row]), int(frame_numbers[last_kf_row])],
        "airborne_span_frames": n_airborne,
        "airborne_visual_localized_frames": n_airborne_vis,
        "airborne_visual_localization_pct": round(airborne_vis_pct, 3),
        "source_counts": source_counts,
        "reprojection_px": {
            "median_of_frame_medians": round(float(np.median(vis_reproj_valid)), 4) if len(vis_reproj_valid) else None,
            "p90_of_frame_medians": round(float(np.percentile(vis_reproj_valid, 90)), 4) if len(vis_reproj_valid) else None,
            "median_of_frame_p90s": round(float(np.median(vis_p90_valid)), 4) if len(vis_p90_valid) else None,
            "mean_inliers_visual": round(float(np.mean(num_inliers_arr[vis_locked])), 2) if np.any(vis_locked) else 0.0,
        },
        "keyframe_boundary_continuity": {
            "pos_accel_jump_med_m": round(float(np.median(kf_pos_jumps)), 5) if kf_pos_jumps else 0.0,
            "pos_accel_jump_p90_m": round(float(np.percentile(kf_pos_jumps, 90)), 5) if kf_pos_jumps else 0.0,
            "rot_accel_jump_med_deg": round(float(np.median(kf_rot_jumps)), 5) if kf_rot_jumps else 0.0,
            "rot_accel_jump_p90_deg": round(float(np.percentile(kf_rot_jumps, 90)), 5) if kf_rot_jumps else 0.0,
        },
        "delta_vs_raw_gt": {
            "dE_med_m": round(float(np.median(dE_arr[airborne_slice])), 4),
            "dN_med_m": round(float(np.median(dN_arr[airborne_slice])), 4),
            "dZ_med_m": round(float(np.median(dZ_arr[airborne_slice])), 4),
            "drot_med_deg": round(float(np.median(drot_arr[airborne_slice])), 4),
            "drot_p90_deg": round(float(np.percentile(drot_arr[airborne_slice], 90)), 4),
        },
        "boresight": boresight_diag,
        "timings_s": timings,
        "artifacts": {
            "refined_csv": str(refined_csv_path),
            "audit_csv": str(audit_csv_path),
            "report_json": str(report_json_path),
        },
    }
    report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(
        description="Zero-shortcut per-frame visual localization and VI polish for gt_<stream>.csv."
    )
    ap.add_argument("--odm-input", required=True, help="Path to odm_input directory")
    ap.add_argument("--gt-csv", required=True, help="Path to raw gt_<stream>.csv")
    ap.add_argument("--video", required=True, help="Path to raw flight <stream>.mp4")
    ap.add_argument("--out-dir", required=True, help="Output directory for refined CSV, audit CSV, and report JSON")
    ap.add_argument("--stream", default="", help="Optional explicit stream name (e.g. AvatarS0095)")
    ap.add_argument("--flight", default="", help="Optional flight slug filter")
    ap.add_argument("--workers", type=int, default=0, help="Worker thread count (0 = auto)")
    ap.add_argument("--cpu-only", action="store_true", help="Disable GPU L2 matcher for RootSIFT fallback")
    args = ap.parse_args(argv)

    rep = refine_flight_gt_csv(
        odm_input=args.odm_input,
        gt_csv=args.gt_csv,
        video_path=args.video,
        out_dir=args.out_dir,
        stream_name=args.stream or None,
        flight_slug=args.flight or None,
        workers=args.workers,
        use_gpu=not args.cpu_only,
    )
    print(
        f"Refined {rep['stream']}: {rep['total_rows']} rows, "
        f"airborne visual lock {rep['airborne_visual_localization_pct']:.2f}% "
        f"({rep['airborne_visual_localized_frames']}/{rep['airborne_span_frames']}), "
        f"med reproj={rep['reprojection_px']['median_of_frame_medians']} px, "
        f"wall={rep['timings_s']['total_s']:.2f}s -> {rep['artifacts']['refined_csv']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

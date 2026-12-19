#!/usr/bin/env python3
"""Cross-Flight Radiometric Exposure & White-Balance Normalization (`region-odm-v2`, Tier 2A).

Solves a sparse weighted Huber IRLS block adjustment in linear-light sRGB over millions of
dense multi-view 3D mesh surface observations (collected via fast half-res GPU `GL_R32UI`
Face-ID visibility with propeller-corner & bottom-border exclusion) to estimate per-image
per-channel linear gains `g_{i,c} in [0.65, 1.55]` and optional small regularized haze/black
offsets `b_{i,c} in [-0.025, +0.025]`.

Eliminates warm/cool & bright/dark cross-flight patch jumps under `--skip_global_seam_leveling`
without introducing Poisson seam-leveling blotches or modifying `opensfm/undistorted/images/`.
Normalized `.tif` views + matching `reconstruction.nvm` are written to a temporary directory
for `texrecon_datacost.py` and `texrecon`, then cleaned up once texturing completes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy import linalg as scipy_linalg
from scipy.sparse import csr_matrix, diags

from .texrecon_datacost import (
    DEFAULT_RENDER_IMAGE,
    apply_propeller_soft_mask,
    compute_undistort_valid_mask,
    parse_nvm_cameras,
    read_ply_mesh,
)


# ---------------------------------------------------------------------------
# Linear-Light sRGB & Soft-Knee Highlight Rolloff Helpers (Pure NumPy)
# ---------------------------------------------------------------------------
def srgb_to_linear(srgb_01: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB `[0, 1]` to linear-light `[0, 1]` (IEC 61966-2-1)."""
    s = np.clip(np.asarray(srgb_01, dtype=np.float64), 0.0, 1.0)
    return np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4))


def linear_to_srgb(lin_01: np.ndarray) -> np.ndarray:
    """Convert linear-light `[0, 1]` to normalized sRGB `[0, 1]` (IEC 61966-2-1)."""
    x = np.clip(np.asarray(lin_01, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)


def soft_knee_linear(x: np.ndarray, *, knee: float = 0.85) -> np.ndarray:
    """C1-smooth highlight rolloff above `knee` preventing hard clipping and hue shifts."""
    arr = np.asarray(x, dtype=np.float64)
    k = float(knee)
    if k >= 1.0 or k <= 0.0:
        return np.clip(arr, 0.0, 1.0)
    head = 1.0 - k
    over = arr > k
    out = np.where(over, k + head * np.tanh((arr - k) / head), arr)
    return np.clip(out, 0.0, 1.0)


def build_channel_lut(gain: float, offset: float = 0.0, *, knee: float = 0.85) -> np.ndarray:
    """Build a 256-entry uint8 LUT mapping sRGB -> linear -> gain*x+offset -> soft_knee -> sRGB."""
    x_u8 = np.arange(256, dtype=np.float64) / 255.0
    lin = srgb_to_linear(x_u8)
    corr = soft_knee_linear(float(gain) * lin + float(offset), knee=knee)
    out_srgb = linear_to_srgb(corr)
    return np.clip(np.rint(out_srgb * 255.0), 0, 255).astype(np.uint8)


def apply_radiometric_lut_bgr(img_bgr: np.ndarray, gains_rgb: Sequence[float], offsets_rgb: Sequence[float] = (0.0, 0.0, 0.0), *, knee: float = 0.85) -> np.ndarray:
    """Apply per-channel linear-light gain/offset LUT to a uint8 BGR image."""
    lut_r = build_channel_lut(gains_rgb[0], offsets_rgb[0], knee=knee)
    lut_g = build_channel_lut(gains_rgb[1], offsets_rgb[1], knee=knee)
    lut_b = build_channel_lut(gains_rgb[2], offsets_rgb[2], knee=knee)
    # OpenCV image channel order is B, G, R
    out = np.empty_like(img_bgr)
    out[:, :, 0] = cv2.LUT(img_bgr[:, :, 0], lut_b)
    out[:, :, 1] = cv2.LUT(img_bgr[:, :, 1], lut_g)
    out[:, :, 2] = cv2.LUT(img_bgr[:, :, 2], lut_r)
    return out


# ---------------------------------------------------------------------------
# Flight Grouping & Temporal Chain Extraction
# ---------------------------------------------------------------------------
_FRAME_RE = re.compile(r"(\d+)(?=\.[^/]+$)")


def parse_flight_and_frame(rel_path: str) -> tuple[str, int]:
    """Extract `(flight_key, frame_number)` from an undistorted shot filename."""
    name = Path(rel_path).name
    stem = name
    for ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    parts = stem.split("__")
    if len(parts) >= 3:
        flight_key = f"{parts[0]}__{parts[1]}"
        m = re.search(r"(\d+)$", parts[-1])
        frame_num = int(m.group(1)) if m else 0
        return flight_key, frame_num
    if len(parts) == 2:
        m = re.search(r"(\d+)$", parts[-1])
        return parts[0], int(m.group(1)) if m else 0
    m = _FRAME_RE.search(name)
    return "default", int(m.group(1)) if m else 0


def build_within_flight_temporal_pairs(rel_paths: Sequence[str]) -> tuple[list[tuple[int, int]], dict[str, list[int]]]:
    """Return consecutive `(view_i, view_j)` pairs within each flight sorted by frame index."""
    by_flight: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for vi, rp in enumerate(rel_paths):
        fl, fn = parse_flight_and_frame(rp)
        by_flight[fl].append((fn, vi))

    pairs: list[tuple[int, int]] = []
    flight_views: dict[str, list[int]] = {}
    for fl, items in sorted(by_flight.items()):
        items.sort(key=lambda x: (x[0], x[1]))
        vids = [vi for _, vi in items]
        flight_views[fl] = vids
        for a, b in zip(vids[:-1], vids[1:]):
            pairs.append((a, b))
    return pairs, flight_views


# ---------------------------------------------------------------------------
# Sparse Schur-Complement Weighted Huber IRLS Radiometric Solver
# ---------------------------------------------------------------------------
def _build_regularization_matrix(
    n_views: int,
    prior_w: float,
    temporal_pairs: Sequence[tuple[int, int]],
    temporal_w: float,
) -> np.ndarray:
    R = np.zeros((n_views, n_views), dtype=np.float64)
    np.fill_diagonal(R, float(prior_w))
    if temporal_w > 0.0 and temporal_pairs:
        tw = float(temporal_w)
        for i, j in temporal_pairs:
            R[i, i] += tw
            R[j, j] += tw
            R[i, j] -= tw
            R[j, i] -= tw
    return R


def _solve_schur_irls_1d(
    f_idx: np.ndarray,
    v_idx: np.ndarray,
    z_val: np.ndarray,
    base_w: np.ndarray,
    *,
    n_views: int,
    n_faces: int,
    R_mat: np.ndarray,
    active_views: np.ndarray,
    huber_delta: float,
    n_iters: int,
) -> np.ndarray:
    """Solve `min_{x, l} sum w * rho(x_i + z_{f,i} - l_f) + 0.5 x^T R x` via exact Schur IRLS."""
    x = np.zeros(n_views, dtype=np.float64)
    w_cur = base_w.astype(np.float64, copy=True)

    for it in range(int(n_iters)):
        if it > 0:
            W_f = np.bincount(f_idx, weights=w_cur, minlength=n_faces)
            ell_f = np.bincount(f_idx, weights=w_cur * (x[v_idx] + z_val), minlength=n_faces) / np.maximum(W_f, 1e-12)
            resid = np.abs(x[v_idx] + z_val - ell_f[f_idx])
            psi = np.where(resid <= huber_delta, 1.0, huber_delta / np.maximum(resid, 1e-12))
            w_cur = base_w * psi

        B = csr_matrix((w_cur, (v_idx, f_idx)), shape=(n_views, n_faces))
        W_f = np.asarray(B.sum(axis=0)).ravel()
        inv_Wf = diags(1.0 / np.maximum(W_f, 1e-12))
        diag_v = np.asarray(B.sum(axis=1)).ravel()

        # Exact Schur complement: H = diag(B 1) - B D_F^{-1} B^T + R
        schur = (B @ inv_Wf @ B.T).toarray()
        H = R_mat - schur
        H[np.arange(n_views), np.arange(n_views)] += diag_v

        z_bar = np.bincount(f_idx, weights=w_cur * z_val, minlength=n_faces) / np.maximum(W_f, 1e-12)
        rhs = -np.bincount(v_idx, weights=w_cur * (z_val - z_bar[f_idx]), minlength=n_views)

        try:
            x = scipy_linalg.solve(H, rhs, assume_a="pos")
        except scipy_linalg.LinAlgError:
            # Tiny jitter fallback if nearly singular
            H[np.arange(n_views), np.arange(n_views)] += 1e-6
            x = scipy_linalg.solve(H, rhs, assume_a="sym")

        if np.any(active_views):
            x = x - float(np.mean(x[active_views]))

    return x


def _face_consistency_rgb_metrics(
    f_idx: np.ndarray,
    v_idx: np.ndarray,
    rgb_lin: np.ndarray,
    gains: np.ndarray,
    offsets: np.ndarray,
    n_faces: int,
    *,
    knee: float = 0.85,
) -> dict[str, float]:
    """Measure cross-view RGB discrepancy (in 8-bit sRGB units) on shared 3D faces."""
    corr_lin = soft_knee_linear(rgb_lin * gains[v_idx] + offsets[v_idx], knee=knee)
    corr_srgb = linear_to_srgb(corr_lin) * 255.0

    cnt_f = np.bincount(f_idx, minlength=n_faces).astype(np.float64)
    inv_cnt = 1.0 / np.maximum(cnt_f, 1.0)
    mean_c = np.empty((n_faces, 3), dtype=np.float64)
    for c in range(3):
        mean_c[:, c] = np.bincount(f_idx, weights=corr_srgb[:, c], minlength=n_faces) * inv_cnt

    diff = corr_srgb - mean_c[f_idx]
    err_l2 = np.sqrt(np.mean(diff * diff, axis=1))
    abs_err = np.mean(np.abs(diff), axis=1)
    return {
        "rms_srgb": round(float(np.sqrt(np.mean(diff * diff))), 3),
        "mae_srgb": round(float(np.mean(abs_err)), 3),
        "median_srgb": round(float(np.median(err_l2)), 3),
        "p90_srgb": round(float(np.percentile(err_l2, 90)), 3),
    }


def solve_radiometric_gains(
    obs_face_ids: np.ndarray,
    obs_view_ids: np.ndarray,
    obs_rgb_lin: np.ndarray,
    obs_weights: np.ndarray,
    n_views: int,
    *,
    temporal_pairs: Sequence[tuple[int, int]] = (),
    flight_views: dict[str, list[int]] | None = None,
    gain_min: float = 0.80,
    gain_max: float = 1.25,
    huber_delta: float = 0.08,
    prior_weight: float = 0.05,
    temporal_weight: float = 2.0,
    n_irls_iters: int = 8,
    solve_offset: bool = False,
    offset_max: float = 0.025,
    offset_prior_weight: float = 0.50,
    offset_temporal_weight: float = 0.20,
    knee: float = 0.93,
) -> dict[str, Any]:
    """Solve per-view linear RGB gains (and optional small offsets) from shared 3D observations."""
    t0 = time.monotonic()
    f_raw = np.asarray(obs_face_ids, dtype=np.int64).ravel()
    v_raw = np.asarray(obs_view_ids, dtype=np.int64).ravel()
    rgb_raw = np.asarray(obs_rgb_lin, dtype=np.float64).reshape(-1, 3)
    w_raw = np.asarray(obs_weights, dtype=np.float64).ravel()

    if len(f_raw) == 0:
        gains = np.ones((n_views, 3), dtype=np.float64)
        offsets = np.zeros((n_views, 3), dtype=np.float64)
        return {
            "gains": gains,
            "offsets": offsets,
            "n_observations_used": 0,
            "n_shared_faces": 0,
            "active_views": 0,
            "before": {},
            "after": {},
            "per_flight": {},
            "solve_sec": round(time.monotonic() - t0, 3),
        }

    # Keep only faces seen by >= 2 observations (needed to constrain relative view gains)
    uniq_f, inv_f, cnt_f = np.unique(f_raw, return_inverse=True, return_counts=True)
    multi = cnt_f[inv_f] >= 2
    if not np.any(multi):
        gains = np.ones((n_views, 3), dtype=np.float64)
        offsets = np.zeros((n_views, 3), dtype=np.float64)
        return {
            "gains": gains,
            "offsets": offsets,
            "n_observations_used": 0,
            "n_shared_faces": 0,
            "active_views": 0,
            "before": {},
            "after": {},
            "per_flight": {},
            "solve_sec": round(time.monotonic() - t0, 3),
        }

    f_keep = f_raw[multi]
    v_idx = v_raw[multi]
    rgb_lin = np.clip(rgb_raw[multi], 1e-4, 1.0)
    base_w = np.maximum(w_raw[multi], 1e-6)
    _, f_idx = np.unique(f_keep, return_inverse=True)
    n_act_faces = int(f_idx.max()) + 1

    v_weight = np.bincount(v_idx, weights=base_w, minlength=n_views)
    active_views = v_weight > 0.0
    med_vw = float(np.median(v_weight[active_views])) if np.any(active_views) else 1.0

    R_gain = _build_regularization_matrix(
        n_views,
        prior_w=float(prior_weight) * med_vw,
        temporal_pairs=temporal_pairs,
        temporal_w=float(temporal_weight) * med_vw,
    )

    before_metrics = _face_consistency_rgb_metrics(
        f_idx,
        v_idx,
        rgb_lin,
        np.ones((n_views, 3), dtype=np.float64),
        np.zeros((n_views, 3), dtype=np.float64),
        n_act_faces,
        knee=knee,
    )

    gains = np.ones((n_views, 3), dtype=np.float64)
    for c in range(3):
        z = np.log(rgb_lin[:, c])
        alpha = _solve_schur_irls_1d(
            f_idx,
            v_idx,
            z,
            base_w,
            n_views=n_views,
            n_faces=n_act_faces,
            R_mat=R_gain,
            active_views=active_views,
            huber_delta=float(huber_delta),
            n_iters=int(n_irls_iters),
        )
        g_c = np.clip(np.exp(alpha), float(gain_min), float(gain_max))
        if np.any(active_views):
            g_c = np.clip(g_c / math.exp(float(np.mean(np.log(g_c[active_views])))), float(gain_min), float(gain_max))
        gains[:, c] = g_c

    offsets = np.zeros((n_views, 3), dtype=np.float64)
    if solve_offset and offset_max > 0.0:
        R_off = _build_regularization_matrix(
            n_views,
            prior_w=float(offset_prior_weight) * med_vw,
            temporal_pairs=temporal_pairs,
            temporal_w=float(offset_temporal_weight) * med_vw,
        )
        for c in range(3):
            y_corr = rgb_lin[:, c] * gains[v_idx, c]
            b_c = _solve_schur_irls_1d(
                f_idx,
                v_idx,
                y_corr,
                base_w,
                n_views=n_views,
                n_faces=n_act_faces,
                R_mat=R_off,
                active_views=active_views,
                huber_delta=0.04,
                n_iters=4,
            )
            b_c = np.clip(b_c, -float(offset_max), float(offset_max))
            if np.any(active_views):
                b_c = b_c - float(np.mean(b_c[active_views]))
            offsets[:, c] = np.clip(b_c, -float(offset_max), float(offset_max))

    after_metrics = _face_consistency_rgb_metrics(
        f_idx,
        v_idx,
        rgb_lin,
        gains,
        offsets,
        n_act_faces,
        knee=knee,
    )

    per_flight: dict[str, Any] = {}
    if flight_views:
        for fl, vids in flight_views.items():
            va = np.asarray(vids, dtype=np.int64)
            per_flight[fl] = {
                "n_views": int(len(va)),
                "gain_rgb_mean": [round(float(x), 4) for x in np.mean(gains[va], axis=0)],
                "gain_rgb_std": [round(float(x), 4) for x in np.std(gains[va], axis=0)],
                "offset_rgb_mean": [round(float(x), 5) for x in np.mean(offsets[va], axis=0)],
            }

    return {
        "gains": gains,
        "offsets": offsets,
        "n_observations_used": int(len(f_idx)),
        "n_shared_faces": n_act_faces,
        "active_views": int(np.sum(active_views)),
        "gain_min_actual": round(float(np.min(gains)), 4),
        "gain_max_actual": round(float(np.max(gains)), 4),
        "gain_std_rgb": [round(float(x), 4) for x in np.std(gains[active_views], axis=0)] if np.any(active_views) else [0.0, 0.0, 0.0],
        "before": before_metrics,
        "after": after_metrics,
        "per_flight": per_flight,
        "solve_sec": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# GPU Worker (runs inside scene-recon-render container)
# ---------------------------------------------------------------------------
def _load_blurred_half_rgb(path: Path, wr: int, hr: int) -> np.ndarray | None:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        return None
    if im.shape[1] != wr or im.shape[0] != hr:
        im = cv2.resize(im, (wr, hr), interpolation=cv2.INTER_AREA)
    # 3x3 box filter on half-res (= 6x6 native px) suppresses sub-pixel pose/mesh micro-jitter
    im = cv2.blur(im, (3, 3))
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    import moderngl

    t0 = time.monotonic()
    mesh_path = Path(args.mesh).resolve()
    nvm_path = Path(args.nvm).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_images = out_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    print(f"[radnorm] Loading mesh {mesh_path}...", flush=True)
    verts, faces = read_ply_mesh(mesh_path)
    n_faces = len(faces)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cents = ((v0 + v1 + v2) * np.float32(1.0 / 3.0)).astype(np.float32)
    raw_n = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(raw_n, axis=1)
    valid_face = n_len > 1e-10
    normals = np.zeros_like(raw_n, dtype=np.float32)
    normals[valid_face] = (raw_n[valid_face] / n_len[valid_face, None]).astype(np.float32)
    del v0, v1, v2, raw_n, n_len

    cams = parse_nvm_cameras(nvm_path)
    n_views = len(cams)
    undist_dir = nvm_path.parent
    sample_im = undist_dir / cams[0]["rel_path"]
    with Image.open(sample_im) as im:
        W, H = im.size
    scale = float(args.render_scale)
    Wr = max(64, int(round(W * scale)))
    Hr = max(64, int(round(H * scale)))
    face_stride = max(1, n_faces // max(1000, int(args.target_sample_faces)))
    print(
        f"[radnorm] {n_views:,} views ({W}x{H} -> render {Wr}x{Hr}), "
        f"{n_faces:,} faces (sample stride={face_stride})",
        flush=True,
    )

    cam_json_cand = next(
        (
            p
            for p in [
                undist_dir.parent.parent / "cameras.json",
                undist_dir.parent / "camera_models.json",
                undist_dir.parent.parent.parent / "cameras.json",
            ]
            if p.is_file()
        ),
        None,
    )
    valid_mask_2d, _bdist, rad_border_stats = compute_undistort_valid_mask(
        [undist_dir / c["rel_path"] for c in cams],
        W,
        H,
        cameras_json=cam_json_cand,
        erosion_px=10,
        n_sample=8,
    )
    print(
        f"[radnorm] Undistort 2D valid mask ({rad_border_stats['source']}): "
        f"pure-blk T/B/L/R={rad_border_stats['pure_black_tblr_px']}, valid={rad_border_stats['eroded_valid_pct']}%",
        flush=True,
    )

    ctx = moderngl.create_standalone_context(backend="egl", require=330)
    prog = ctx.program(
        vertex_shader="""#version 330 core
            uniform mat4 view;
            uniform mat4 projection;
            in vec3 position;
            void main() {
                gl_Position = projection * view * vec4(position, 1.0);
            }
        """,
        fragment_shader="""#version 330 core
            layout(location = 0) out uint out_face_id;
            void main() {
                out_face_id = uint(gl_PrimitiveID + 1);
            }
        """,
    )
    vbo = ctx.buffer(verts.astype(np.float32).tobytes())
    ibo = ctx.buffer(faces.astype(np.uint32).tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f", "position")], index_buffer=ibo, index_element_size=4)
    fid_tex = ctx.texture((Wr, Hr), 1, dtype="u4")
    dep_rb = ctx.depth_renderbuffer((Wr, Hr))
    fbo = ctx.framebuffer([fid_tex], dep_rb)

    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.CULL_FACE)
    ctx.viewport = (0, 0, Wr, Hr)

    seen_buf = np.zeros(n_faces + 1, dtype=np.bool_)
    cos_min = float(math.cos(math.radians(args.max_angle_deg)))
    near, far = 1.0, 2500.0
    srgb_lut = srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0).astype(np.float32)

    obs_f_list: list[np.ndarray] = []
    obs_v_list: list[np.ndarray] = []
    obs_rgb_list: list[np.ndarray] = []
    obs_w_list: list[np.ndarray] = []

    t_gpu = time.monotonic()
    prefetch = 8
    executor = ThreadPoolExecutor(max_workers=6)
    futures: dict[int, Any] = {}
    for k in range(min(prefetch, n_views)):
        futures[k] = executor.submit(_load_blurred_half_rgb, undist_dir / cams[k]["rel_path"], Wr, Hr)

    try:
        for vi, cam in enumerate(cams):
            nxt = vi + prefetch
            if nxt < n_views:
                futures[nxt] = executor.submit(_load_blurred_half_rgb, undist_dir / cams[nxt]["rel_path"], Wr, Hr)
            rgb_half = futures.pop(vi).result()
            if rgb_half is None:
                continue

            focal = cam["focal"]
            R_w2c = cam["R_w2c"]
            C = cam["C"]
            P = np.array(
                [
                    [2.0 * focal / W, 0.0, 0.0, 0.0],
                    [0.0, -2.0 * focal / H, 0.0, 0.0],
                    [0.0, 0.0, (far + near) / (far - near), -2.0 * far * near / (far - near)],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            )
            view_m = np.eye(4, dtype=np.float32)
            view_m[:3, :3] = R_w2c.astype(np.float32)
            view_m[:3, 3] = (-R_w2c @ C).astype(np.float32)

            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            prog["view"].write(view_m.T.tobytes())
            prog["projection"].write(P.T.tobytes())
            vao.render(moderngl.TRIANGLES)

            fid_img = np.frombuffer(fid_tex.read(), dtype=np.uint32).reshape(Hr, Wr)[::-1]
            seen_buf[fid_img.ravel()] = True
            seen_buf[0] = False
            hit_fids = (np.flatnonzero(seen_buf) - 1).astype(np.int32)
            seen_buf[hit_fids + 1] = False
            if len(hit_fids) == 0:
                continue

            if face_stride > 1:
                hit_fids = hit_fids[(hit_fids % face_stride) == 0]
            if len(hit_fids) == 0:
                continue

            R32 = R_w2c.astype(np.float32)
            C32 = C.astype(np.float32)
            vec = C32[None, :] - cents[hit_fids]
            dist2 = np.sum(vec * vec, axis=1)
            ok_d = dist2 > 1.0
            if not np.any(ok_d):
                continue
            hit_fids = hit_fids[ok_d]
            vec = vec[ok_d]
            dist2 = dist2[ok_d]

            cos_t = np.sum(normals[hit_fids] * vec, axis=1) / np.sqrt(dist2)
            min_nz = float(args.min_normal_z)
            ok_a = (cos_t >= cos_min) & (normals[hit_fids, 2] >= min_nz)
            if not np.any(ok_a):
                continue
            hit_fids = hit_fids[ok_a]
            cos_t = cos_t[ok_a]

            rel = cents[hit_fids] - C32[None, :]
            cam_c = rel @ R32.T
            zc = cam_c[:, 2]
            ok_z = zc > 1.0
            if not np.any(ok_z):
                continue
            hit_fids = hit_fids[ok_z]
            cos_t = cos_t[ok_z]
            cam_c = cam_c[ok_z]
            zc = zc[ok_z]

            inv_z = np.float32(focal) / zc
            uc = cam_c[:, 0] * inv_z + np.float32(W * 0.5)
            vc = cam_c[:, 1] * inv_z + np.float32(H * 0.5)
            margin = float(args.border_margin)
            ok_uv = (uc >= margin) & (uc <= (W - margin)) & (vc >= margin) & (vc <= (H - margin))
            if not np.any(ok_uv):
                continue
            hit_fids = hit_fids[ok_uv]
            cos_t = cos_t[ok_uv]
            uc = uc[ok_uv]
            vc = vc[ok_uv]

            masked = apply_propeller_soft_mask(
                uc,
                vc,
                W,
                H,
                prop_tl_x=args.prop_tl_x,
                prop_tl_y=args.prop_tl_y,
                prop_tr_x=args.prop_tr_x,
                prop_tr_y=args.prop_tr_y,
                bottom_margin=args.bottom_margin,
                valid_mask_2d=valid_mask_2d,
            )
            keep = ~masked
            if not np.any(keep):
                continue
            hit_fids = hit_fids[keep]
            cos_t = cos_t[keep]
            ui = np.clip(np.rint(uc[keep] * (Wr / float(W))).astype(np.int32), 0, Wr - 1)
            vi_px = np.clip(np.rint(vc[keep] * (Hr / float(H))).astype(np.int32), 0, Hr - 1)
            rgb_u8 = rgb_half[vi_px, ui]

            # Exclude deep shadows & clipped highlights from radiometric ratio estimation
            lo_ok = np.min(rgb_u8, axis=1) >= int(args.min_srgb)
            hi_ok = np.max(rgb_u8, axis=1) <= int(args.max_srgb)
            ok_px = lo_ok & hi_ok
            if not np.any(ok_px):
                continue

            obs_f_list.append(hit_fids[ok_px].astype(np.int32))
            obs_v_list.append(np.full(int(np.sum(ok_px)), vi, dtype=np.int32))
            obs_rgb_list.append(srgb_lut[rgb_u8[ok_px]])
            obs_w_list.append((cos_t[ok_px] * cos_t[ok_px]).astype(np.float32))
    finally:
        executor.shutdown(wait=True)

    fbo.release()
    fid_tex.release()
    dep_rb.release()
    vao.release()
    vbo.release()
    ibo.release()
    prog.release()
    ctx.release()

    gpu_sec = round(time.monotonic() - t_gpu, 2)
    obs_f = np.concatenate(obs_f_list) if obs_f_list else np.empty(0, dtype=np.int32)
    obs_v = np.concatenate(obs_v_list) if obs_v_list else np.empty(0, dtype=np.int32)
    obs_rgb = np.concatenate(obs_rgb_list) if obs_rgb_list else np.empty((0, 3), dtype=np.float32)
    obs_w = np.concatenate(obs_w_list) if obs_w_list else np.empty(0, dtype=np.float32)
    print(f"[radnorm] Collected {len(obs_f):,} surface RGB observations in {gpu_sec:.1f}s", flush=True)

    rel_paths = [c["rel_path"] for c in cams]
    temporal_pairs, flight_views = build_within_flight_temporal_pairs(rel_paths)

    sol = solve_radiometric_gains(
        obs_f,
        obs_v,
        obs_rgb,
        obs_w,
        n_views=n_views,
        temporal_pairs=temporal_pairs,
        flight_views=flight_views,
        gain_min=args.gain_min,
        gain_max=args.gain_max,
        huber_delta=args.huber_delta,
        prior_weight=args.prior_weight,
        temporal_weight=args.temporal_weight,
        n_irls_iters=args.irls_iters,
        solve_offset=bool(args.solve_offset),
        offset_max=args.offset_max,
        knee=args.soft_knee,
    )
    gains = sol["gains"]
    offsets = sol["offsets"]
    print(
        f"[radnorm] Solved in {sol['solve_sec']:.2f}s | shared_faces={sol['n_shared_faces']:,} "
        f"| gain range=[{sol['gain_min_actual']:.3f}, {sol['gain_max_actual']:.3f}] "
        f"| cross-view RMS sRGB: {sol['before'].get('rms_srgb')} -> {sol['after'].get('rms_srgb')} "
        f"(MAE {sol['before'].get('mae_srgb')} -> {sol['after'].get('mae_srgb')})",
        flush=True,
    )
    for fl, fmeta in sol["per_flight"].items():
        print(f"  [radnorm] {fl}: n={fmeta['n_views']} gain_rgb={fmeta['gain_rgb_mean']} +/- {fmeta['gain_rgb_std']}", flush=True)

    # Apply per-view LUTs and write normalized uncompressed TIFFs + reconstruction.nvm
    t_wr = time.monotonic()
    knee = float(args.soft_knee)
    tif_params = [int(cv2.IMWRITE_TIFF_COMPRESSION), 1]  # uncompressed = ultra-fast write & texrecon read

    def _rewrite_one(vi: int) -> None:
        rel = cams[vi]["rel_path"]
        src = undist_dir / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read undistorted image: {src}")
        corr = apply_radiometric_lut_bgr(bgr, gains[vi], offsets[vi], knee=knee)
        ok = cv2.imwrite(str(dst), corr, tif_params)
        if not ok:
            raise RuntimeError(f"Failed to write normalized image: {dst}")

    with ThreadPoolExecutor(max_workers=int(args.io_threads)) as pool:
        list(pool.map(_rewrite_one, range(n_views)))

    out_nvm = out_dir / "reconstruction.nvm"
    shutil.copy2(nvm_path, out_nvm)
    write_sec = round(time.monotonic() - t_wr, 2)

    summary = {
        "mesh": str(mesh_path),
        "source_nvm": str(nvm_path),
        "normalized_nvm": str(out_nvm),
        "n_views": n_views,
        "n_observations_used": sol["n_observations_used"],
        "n_shared_faces": sol["n_shared_faces"],
        "active_views": sol["active_views"],
        "gain_min_actual": sol["gain_min_actual"],
        "gain_max_actual": sol["gain_max_actual"],
        "gain_std_rgb": sol["gain_std_rgb"],
        "cross_view_consistency_before": sol["before"],
        "cross_view_consistency_after": sol["after"],
        "per_flight": sol["per_flight"],
        "params": {
            "gain_min": float(args.gain_min),
            "gain_max": float(args.gain_max),
            "huber_delta": float(args.huber_delta),
            "prior_weight": float(args.prior_weight),
            "temporal_weight": float(args.temporal_weight),
            "irls_iters": int(args.irls_iters),
            "solve_offset": bool(args.solve_offset),
            "offset_max": float(args.offset_max),
            "soft_knee": float(args.soft_knee),
            "max_angle_deg": float(args.max_angle_deg),
            "min_normal_z": float(args.min_normal_z),
            "render_scale": float(args.render_scale),
            "target_sample_faces": int(args.target_sample_faces),
        },
        "timings_sec": {
            "gpu_collect": gpu_sec,
            "irls_solve": sol["solve_sec"],
            "rewrite_images": write_sec,
            "total": round(time.monotonic() - t0, 2),
        },
    }
    sum_path = Path(args.summary_json).resolve() if args.summary_json else (out_dir / "radiometric_norm_summary.json")
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[radnorm] Wrote {n_views:,} normalized views in {write_sec:.1f}s "
        f"(total {summary['timings_sec']['total']:.1f}s) -> {out_nvm}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Host Docker Launcher
# ---------------------------------------------------------------------------
def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def run_radiometric_norm_in_docker(
    odm_input: Path | str,
    mesh_ply: Path | str,
    out_dir: Path | str,
    *,
    nvm_path: Path | str | None = None,
    summary_json: Path | str | None = None,
    docker_image: str = DEFAULT_RENDER_IMAGE,
    memory: str = "54g",
    gain_min: float = 0.80,
    gain_max: float = 1.25,
    huber_delta: float = 0.08,
    prior_weight: float = 0.05,
    temporal_weight: float = 2.0,
    irls_iters: int = 8,
    solve_offset: bool = False,
    offset_max: float = 0.025,
    soft_knee: float = 0.93,
    max_angle_deg: float = 70.0,
    min_normal_z: float = 0.75,
    render_scale: float = 0.5,
    target_sample_faces: int = 100000,
    io_threads: int = 12,
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    """Launch the GPU radiometric normalization worker inside `scene-recon-render`."""
    odm_in = Path(odm_input).resolve()
    mesh_p = Path(mesh_ply).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    nvm_p = Path(nvm_path).resolve() if nvm_path is not None else (odm_in / "opensfm" / "undistorted" / "reconstruction.nvm")
    sum_p = Path(summary_json).resolve() if summary_json is not None else (out_p / "radiometric_norm_summary.json")
    sum_p.parent.mkdir(parents=True, exist_ok=True)

    if not mesh_p.is_file():
        raise FileNotFoundError(f"Missing input mesh for radiometric norm: {mesh_p}")
    if not nvm_p.is_file():
        raise FileNotFoundError(f"Missing undistorted NVM bundle for radiometric norm: {nvm_p}")

    # Mount the entire odm_v2 package dir so relative imports (`from .texrecon_datacost import ...`) work cleanly
    pkg_dir = Path(__file__).resolve().parent
    mounts: list[str] = []
    out_in_odm = _is_within(out_p, odm_in)
    if out_in_odm:
        mounts += ["--mount", f"type=bind,source={odm_in},target={odm_in}"]
    else:
        mounts += ["--mount", f"type=bind,source={odm_in},target={odm_in},readonly"]
        mounts += ["--mount", f"type=bind,source={out_p},target={out_p}"]

    for extra_rw in (sum_p.parent,):
        if not _is_within(extra_rw, odm_in) and not _is_within(extra_rw, out_p):
            mounts += ["--mount", f"type=bind,source={extra_rw},target={extra_rw}"]
    for extra_ro in (mesh_p.parent, nvm_p.parent):
        if not _is_within(extra_ro, odm_in) and not _is_within(extra_ro, out_p) and not _is_within(extra_ro, sum_p.parent):
            mounts += ["--mount", f"type=bind,source={extra_ro},target={extra_ro},readonly"]

    mounts += ["--mount", f"type=bind,source={pkg_dir},target=/worker/odm_v2,readonly"]

    cmd = [
        "docker", "run", "--rm",
        "--gpus", "all",
        "--memory", str(memory),
        "--user", f"{os.getuid()}:{os.getgid()}",
        *mounts,
        "-e", "PYTHONPATH=/worker",
        "--entrypoint", "python3",
        docker_image,
        "-m", "odm_v2.radiometric_norm",
        "--worker",
        "--mesh", str(mesh_p),
        "--nvm", str(nvm_p),
        "--out-dir", str(out_p),
        "--summary-json", str(sum_p),
        "--gain-min", str(float(gain_min)),
        "--gain-max", str(float(gain_max)),
        "--huber-delta", str(float(huber_delta)),
        "--prior-weight", str(float(prior_weight)),
        "--temporal-weight", str(float(temporal_weight)),
        "--irls-iters", str(int(irls_iters)),
        "--offset-max", str(float(offset_max)),
        "--soft-knee", str(float(soft_knee)),
        "--max-angle-deg", str(float(max_angle_deg)),
        "--min-normal-z", str(float(min_normal_z)),
        "--render-scale", str(float(render_scale)),
        "--target-sample-faces", str(int(target_sample_faces)),
        "--io-threads", str(int(io_threads)),
    ]
    if solve_offset:
        cmd.append("--solve-offset")

    print(f"[radnorm] EXEC: {' '.join(cmd)}", flush=True)
    if log_path is not None:
        lp = Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("ab") as lf:
            lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n".encode("utf-8"))
            lf.flush()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                try:
                    os.write(1, line)
                except OSError:
                    pass
            ret = proc.wait()
            if ret != 0:
                raise subprocess.CalledProcessError(ret, cmd)
    else:
        subprocess.run(cmd, check=True)

    return json.loads(sum_p.read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Cross-flight linear-light radiometric exposure & white-balance normalizer.")
    ap.add_argument("--worker", action="store_true", help="Internal worker entrypoint inside scene-recon-render")
    ap.add_argument("--odm-input", type=Path, help="Path to odm_input directory (host mode)")
    ap.add_argument("--mesh", type=Path, required=True, help="Input binary PLY mesh")
    ap.add_argument("--nvm", type=Path, default=None, help="Input reconstruction.nvm")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for normalized images/ + reconstruction.nvm")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--docker-image", default=DEFAULT_RENDER_IMAGE)
    ap.add_argument("--docker-memory", default="54g")
    ap.add_argument("--gain-min", type=float, default=0.80)
    ap.add_argument("--gain-max", type=float, default=1.25)
    ap.add_argument("--huber-delta", type=float, default=0.08)
    ap.add_argument("--prior-weight", type=float, default=0.05)
    ap.add_argument("--temporal-weight", type=float, default=2.0)
    ap.add_argument("--irls-iters", type=int, default=8)
    ap.add_argument("--solve-offset", action="store_true", default=False)
    ap.add_argument("--offset-max", type=float, default=0.025)
    ap.add_argument("--soft-knee", type=float, default=0.93)
    ap.add_argument("--max-angle-deg", type=float, default=70.0)
    ap.add_argument("--min-normal-z", type=float, default=0.75)
    ap.add_argument("--render-scale", type=float, default=0.5)
    ap.add_argument("--target-sample-faces", type=int, default=100000)
    ap.add_argument("--min-srgb", type=int, default=15)
    ap.add_argument("--max-srgb", type=int, default=242)
    ap.add_argument("--prop-tl-x", type=float, default=390.0)
    ap.add_argument("--prop-tl-y", type=float, default=345.0)
    ap.add_argument("--prop-tr-x", type=float, default=390.0)
    ap.add_argument("--prop-tr-y", type=float, default=345.0)
    ap.add_argument("--bottom-margin", type=float, default=22.0)
    ap.add_argument("--border-margin", type=float, default=4.0)
    ap.add_argument("--io-threads", type=int, default=12)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.worker:
        if args.nvm is None:
            ap.error("--nvm is required in --worker mode")
        run_worker(args)
        return

    odm_in = args.odm_input or args.mesh.resolve().parents[1]
    rep = run_radiometric_norm_in_docker(
        odm_input=odm_in,
        mesh_ply=args.mesh,
        out_dir=args.out_dir,
        nvm_path=args.nvm,
        summary_json=args.summary_json,
        docker_image=args.docker_image,
        memory=args.docker_memory,
        gain_min=args.gain_min,
        gain_max=args.gain_max,
        huber_delta=args.huber_delta,
        prior_weight=args.prior_weight,
        temporal_weight=args.temporal_weight,
        irls_iters=args.irls_iters,
        solve_offset=args.solve_offset,
        offset_max=args.offset_max,
        soft_knee=args.soft_knee,
        max_angle_deg=args.max_angle_deg,
        min_normal_z=args.min_normal_z,
        render_scale=args.render_scale,
        target_sample_faces=args.target_sample_faces,
        io_threads=args.io_threads,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

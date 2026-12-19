#!/usr/bin/env python3
"""Tiled Native `1920x1080` GPU OpenMVS `RefineMesh L0` (`region-odm-v2`, Tier 2B).

Breaks the 23 GB L4 VRAM wall that causes monolithic `RefineMesh --resolution-level 0` to
hit `CUDA_ERROR_OUT_OF_MEMORY` on ~1,500–1,800 camera sites (~55 GB VRAM) by:
  1. Partitioning the watertight Delaunay Graph-Cut (+ Taubin) mesh into balanced spatial XY
     tiles (e.g. 2x2 or 2x3) with a `40 m` overlap halo so each tile sees <= `max_cams`
     (~300–450 cameras -> ~11–16 GB VRAM peak at full native `1920x1080`!).
  2. Exporting per-tile camera-pruned `.mvs` files via stock `opensfm.pydense.OpenMVSExporter`.
  3. Running GPU `RefineMesh --resolution-level 0` on each tile submesh with fixed topology
     (`--decimate 1 --close-holes 0 --ensure-edge-size 0 --max-face-area 0`).
  4. Transferring vertex displacements `(v_refined - v_orig)` back onto the EXACT original
     watertight triangle topology using smooth C1 cosine partition-of-unity feather weights
     over the `50 m` overlap zone (with a `15 m` zero-weight dead-guard buffer at every
     tile cut edge) — guaranteeing ZERO seam cracks, ZERO boundary holes, and ZERO welding
     artifacts!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from . import DEFAULT_DOCKER_IMAGE
from .mesh_quality import read_ply_mesh
from .openmvs_mesh import OPENMVS_REFINE_BIN, _default_docker_exec, write_binary_ply_mesh
from .texrecon_datacost import parse_nvm_cameras


# ---------------------------------------------------------------------------
# Spatial Tile Partitioning, Frustum Camera Pruning & C1 Displacement Blending
# ---------------------------------------------------------------------------
def compute_balanced_xy_tiles(
    verts: np.ndarray,
    *,
    nx: int = 2,
    ny: int = 2,
    halo_m: float = 40.0,
) -> list[dict[str, Any]]:
    """Compute `nx * ny` quantile-balanced XY tile definitions with `halo_m` interior overlap."""
    vx = np.asarray(verts[:, 0], dtype=np.float64)
    vy = np.asarray(verts[:, 1], dtype=np.float64)
    if len(vx) == 0:
        raise ValueError("Empty vertex array for tiling")

    # Use [0.5, 99.5] core percentiles for interior cuts so outer skirt tails don't skew tiles
    x_core_lo, x_core_hi = np.percentile(vx, [0.5, 99.5])
    y_core_lo, y_core_hi = np.percentile(vy, [0.5, 99.5])
    in_core = (vx >= x_core_lo) & (vx <= x_core_hi) & (vy >= y_core_lo) & (vy <= y_core_hi)
    vx_c = vx[in_core] if np.any(in_core) else vx
    vy_c = vy[in_core] if np.any(in_core) else vy

    x_cuts = [float(np.min(vx)) - 1.0]
    for i in range(1, int(nx)):
        x_cuts.append(float(np.quantile(vx_c, i / float(nx))))
    x_cuts.append(float(np.max(vx)) + 1.0)

    y_cuts = [float(np.min(vy)) - 1.0]
    for j in range(1, int(ny)):
        y_cuts.append(float(np.quantile(vy_c, j / float(ny))))
    y_cuts.append(float(np.max(vy)) + 1.0)

    tiles: list[dict[str, Any]] = []
    tid = 0
    for iy in range(int(ny)):
        for ix in range(int(nx)):
            has_left = ix > 0
            has_right = ix < (int(nx) - 1)
            has_bot = iy > 0
            has_top = iy < (int(ny) - 1)

            x0_core, x1_core = x_cuts[ix], x_cuts[ix + 1]
            y0_core, y1_core = y_cuts[iy], y_cuts[iy + 1]
            x0_halo = (x0_core - float(halo_m)) if has_left else x0_core
            x1_halo = (x1_core + float(halo_m)) if has_right else x1_core
            y0_halo = (y0_core - float(halo_m)) if has_bot else y0_core
            y1_halo = (y1_core + float(halo_m)) if has_top else y1_core

            tiles.append(
                {
                    "tile_id": tid,
                    "ix": ix,
                    "iy": iy,
                    "core_bounds": [x0_core, x1_core, y0_core, y1_core],
                    "halo_bounds": [x0_halo, x1_halo, y0_halo, y1_halo],
                    "interior_edges": {
                        "left": has_left,
                        "right": has_right,
                        "bottom": has_bot,
                        "top": has_top,
                    },
                }
            )
            tid += 1
    return tiles


def extract_tile_submesh(
    verts: np.ndarray,
    faces: np.ndarray,
    halo_bounds: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract submesh of all faces whose 3 vertices fall inside `halo_bounds = [x0, x1, y0, y1]`.

    Returns `(sub_verts, sub_faces, orig_vert_ids)` where `sub_verts == verts[orig_vert_ids]`.
    """
    x0, x1, y0, y1 = map(float, halo_bounds)
    in_v = (
        (verts[:, 0] >= x0)
        & (verts[:, 0] <= x1)
        & (verts[:, 1] >= y0)
        & (verts[:, 1] <= y1)
    )
    in_f = in_v[faces[:, 0]] & in_v[faces[:, 1]] & in_v[faces[:, 2]]
    f_keep = faces[in_f]
    if len(f_keep) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    orig_v_ids, inv = np.unique(f_keep.ravel(), return_inverse=True)
    sub_verts = np.ascontiguousarray(verts[orig_v_ids], dtype=np.float32)
    sub_faces = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32)
    return sub_verts, sub_faces, orig_v_ids.astype(np.int32)


def compute_tile_feather_weights(
    xy: np.ndarray,
    tile: dict[str, Any],
    *,
    fade_half_m: float = 25.0,
) -> np.ndarray:
    """Compute smooth C1 cosine partition-of-unity blend weights `w in [0, 1]` for tile vertices.

    Across every interior cut edge `c`, weight smoothly ramps from `1.0` at `fade_half_m`
    inside the tile down to `0.0` at `fade_half_m` outside the tile into the halo. With
    `halo_m = 40 m` and `fade_half_m = 25 m`, the outer `15 m` around every tile cut boundary
    receives exact weight `0.0` so boundary artifacts never enter the merged global mesh.
    """
    x = np.asarray(xy[:, 0], dtype=np.float64)
    y = np.asarray(xy[:, 1], dtype=np.float64)
    x0, x1, y0, y1 = map(float, tile["core_bounds"])
    ie = tile["interior_edges"]
    fh = max(1e-3, float(fade_half_m))

    def _ramp_up(coord: np.ndarray, cut: float) -> np.ndarray:
        # 0 at cut - fh, 1 at cut + fh
        t = np.clip((coord - (cut - fh)) / (2.0 * fh), 0.0, 1.0)
        return 0.5 * (1.0 - np.cos(math.pi * t))

    def _ramp_down(coord: np.ndarray, cut: float) -> np.ndarray:
        # 1 at cut - fh, 0 at cut + fh
        t = np.clip((coord - (cut - fh)) / (2.0 * fh), 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(math.pi * t))

    w = np.ones(len(x), dtype=np.float64)
    if ie["left"]:
        w *= _ramp_up(x, x0)
    if ie["right"]:
        w *= _ramp_down(x, x1)
    if ie["bottom"]:
        w *= _ramp_up(y, y0)
    if ie["top"]:
        w *= _ramp_down(y, y1)
    return w


def select_tile_cameras(
    sub_verts: np.ndarray,
    cams: Sequence[dict[str, Any]],
    width: int,
    height: int,
    *,
    sample_verts: int = 6000,
    min_visible_pts: int = 25,
    max_dist_m: float = 250.0,
) -> list[str]:
    """Return shot names (basenames matching OpenSfM undistorted shot IDs) observing `sub_verts`."""
    if len(sub_verts) == 0 or not cams:
        return []
    stride = max(1, len(sub_verts) // max(100, int(sample_verts)))
    pts = np.asarray(sub_verts[::stride], dtype=np.float32)
    cx = np.float32(width * 0.5)
    cy = np.float32(height * 0.5)

    hits: list[tuple[int, str]] = []
    for cam in cams:
        R32 = cam["R_w2c"].astype(np.float32)
        C32 = cam["C"].astype(np.float32)
        focal = np.float32(cam["focal"])
        rel = pts - C32[None, :]
        # Fast coarse distance filter
        cam_p = rel @ R32.T
        z = cam_p[:, 2]
        ok_z = (z > 1.0) & (z < float(max_dist_m))
        if int(np.sum(ok_z)) < int(min_visible_pts):
            continue
        inv_z = focal / z[ok_z]
        u = cam_p[ok_z, 0] * inv_z + cx
        v = cam_p[ok_z, 1] * inv_z + cy
        n_in = int(np.sum((u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)))
        if n_in >= int(min_visible_pts):
            shot_id = Path(cam["rel_path"]).name
            hits.append((n_in, shot_id))

    hits.sort(key=lambda x: x[0], reverse=True)
    return [sid for _, sid in hits]


def choose_tile_grid_for_vram(
    verts: np.ndarray,
    faces: np.ndarray,
    cams: Sequence[dict[str, Any]],
    width: int,
    height: int,
    *,
    max_cameras_per_tile: int = 500,
    halo_m: float = 40.0,
    force_grid: tuple[int, int] | None = (2, 2),
    candidate_grids: Sequence[tuple[int, int]] = ((2, 2), (2, 3), (3, 3), (3, 4), (4, 4)),
) -> tuple[tuple[int, int], list[dict[str, Any]], list[list[str]]]:
    """Pick a spatial tile grid where every tile observes `<= max_cameras_per_tile` views."""
    grids_to_try = [force_grid] if force_grid is not None else list(candidate_grids)
    best_result: tuple[tuple[int, int], list[dict[str, Any]], list[list[str]]] | None = None
    for nx, ny in grids_to_try:
        tiles = compute_balanced_xy_tiles(verts, nx=nx, ny=ny, halo_m=halo_m)
        tile_cams: list[list[str]] = []
        max_c = 0
        for tile in tiles:
            sv, _, _ = extract_tile_submesh(verts, faces, tile["halo_bounds"])
            sc = select_tile_cameras(sv, cams, width, height)
            tile_cams.append(sc)
            max_c = max(max_c, len(sc))
        best_result = ((nx, ny), tiles, tile_cams)
        if max_c <= int(max_cameras_per_tile):
            return best_result
    assert best_result is not None
    # Cap each tile's camera list to the top-ranked views (preserving uniform spatial stride if oversubscribed)
    grid, tiles, tile_cams = best_result
    capped: list[list[str]] = []
    cap = int(max_cameras_per_tile)
    for tc in tile_cams:
        if len(tc) <= cap:
            capped.append(tc)
        else:
            # Keep top 50% highest-overlap cameras + evenly strided sample of remaining views for full spatial coverage
            n_top = cap // 2
            rem = tc[n_top:]
            idxs = np.linspace(0, len(rem) - 1, cap - n_top, dtype=int)
            capped.append(tc[:n_top] + [rem[int(i)] for i in idxs])
    return grid, tiles, capped


def compute_tile_displacement(
    sub_verts_orig: np.ndarray,
    sub_faces_orig: np.ndarray,
    sub_verts_ref: np.ndarray,
    sub_faces_ref: np.ndarray,
    *,
    max_disp_m: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute per-vertex 3D displacement `(v_ref - v_orig)` for a refined tile submesh.

    Uses exact 1:1 index matching when topology is preserved identically, falling back to
    nearest-neighbor KDTree transfer if OpenMVS internally cleaned/reordered degenerate faces.
    Returns `(disp, valid_mask, match_mode)`.
    """
    n_orig = len(sub_verts_orig)
    if n_orig == 0 or len(sub_verts_ref) == 0:
        return np.zeros((n_orig, 3), dtype=np.float64), np.zeros(n_orig, dtype=bool), "empty"

    if (
        len(sub_verts_ref) == n_orig
        and len(sub_faces_ref) == len(sub_faces_orig)
        and np.array_equal(sub_faces_ref, sub_faces_orig)
    ):
        disp = sub_verts_ref.astype(np.float64) - sub_verts_orig.astype(np.float64)
        mode = "exact_topology"
    else:
        tree = cKDTree(sub_verts_ref.astype(np.float64))
        dists, nn_idx = tree.query(sub_verts_orig.astype(np.float64), k=1, workers=-1)
        disp = sub_verts_ref[nn_idx].astype(np.float64) - sub_verts_orig.astype(np.float64)
        mode = "kdtree_transfer"

    norms = np.linalg.norm(disp, axis=1)
    valid = np.isfinite(norms) & (norms <= float(max_disp_m))
    disp[~valid] = 0.0
    return disp, valid, mode


def blend_tiled_refinements(
    verts_orig: np.ndarray,
    tile_results: Sequence[dict[str, Any]],
    *,
    fade_half_m: float = 25.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Feather-blend per-tile vertex displacements back onto the exact original global topology."""
    n_v = len(verts_orig)
    disp_accum = np.zeros((n_v, 3), dtype=np.float64)
    w_accum = np.zeros(n_v, dtype=np.float64)

    for res in tile_results:
        orig_ids = np.asarray(res["orig_vert_ids"], dtype=np.int64)
        disp = np.asarray(res["disp"], dtype=np.float64)
        valid = np.asarray(res["valid"], dtype=bool)
        if len(orig_ids) == 0:
            continue
        w = compute_tile_feather_weights(verts_orig[orig_ids, :2], res["tile"], fade_half_m=fade_half_m)
        w = np.where(valid, w, 0.0)
        disp_accum[orig_ids] += disp * w[:, None]
        w_accum[orig_ids] += w

    covered = w_accum > 1e-8
    verts_out = verts_orig.astype(np.float64).copy()
    verts_out[covered] += disp_accum[covered] / w_accum[covered, None]

    delta = verts_out - verts_orig.astype(np.float64)
    mag = np.linalg.norm(delta, axis=1)
    stats = {
        "n_verts": int(n_v),
        "covered_verts": int(np.sum(covered)),
        "covered_pct": round(100.0 * float(np.sum(covered)) / max(1, n_v), 3),
        "moved_gt_1cm_pct": round(100.0 * float(np.sum(mag > 0.01)) / max(1, n_v), 2),
        "disp_median_m": round(float(np.median(mag[covered])), 4) if np.any(covered) else 0.0,
        "disp_p95_m": round(float(np.percentile(mag[covered], 95)), 4) if np.any(covered) else 0.0,
        "disp_max_m": round(float(np.max(mag[covered])), 4) if np.any(covered) else 0.0,
    }
    return verts_out.astype(np.float32), stats


# ---------------------------------------------------------------------------
# OpenMVS Container Helpers for Per-Tile .mvs Export & RefineMesh L0
# ---------------------------------------------------------------------------
_EXPORT_TILES_PY = r"""
import json, os, sys
import cv2
import numpy as np
from opensfm import pydense

undist_dir = sys.argv[1]
spec_json = sys.argv[2]

recon_path = os.path.join(undist_dir, "reconstruction.json")
with open(recon_path, "r", encoding="utf-8") as fh:
    recons = json.load(fh)
if not recons:
    raise RuntimeError(f"No undistorted reconstruction found in {recon_path}")
recon = recons[0]
spec = json.load(open(spec_json, "r", encoding="utf-8"))

for item in spec:
    out_mvs = item["out_mvs"]
    keep_set = set(item["shots"])
    exporter = pydense.OpenMVSExporter()
    for cid, cam in recon["cameras"].items():
        w, h = int(cam["width"]), int(cam["height"])
        f = float(cam["focal"]) * max(w, h)
        K = np.array([
            [f, 0.0, (w - 1.0) / 2.0],
            [0.0, f, (h - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        exporter.add_camera(str(cid), K, w, h)
    n_added = 0
    for sid, shot in recon["shots"].items():
        if sid not in keep_set and (sid + ".tif") not in keep_set and sid.removesuffix(".tif") not in keep_set:
            continue
        img_p = os.path.abspath(os.path.join(undist_dir, "images", sid))
        if not os.path.isfile(img_p) and os.path.isfile(img_p + ".tif"):
            img_p = img_p + ".tif"
        rvec = np.asarray(shot["rotation"], dtype=np.float64)
        tvec = np.asarray(shot["translation"], dtype=np.float64)
        R, _ = cv2.Rodrigues(rvec)
        C = -R.T @ tvec
        exporter.add_shot(img_p, "", str(sid), str(shot["camera"]), R, C)
        n_added += 1
    os.makedirs(os.path.dirname(os.path.abspath(out_mvs)), exist_ok=True)
    exporter.export(out_mvs)
    print(f"[tile-mvs] Exported {out_mvs} ({n_added} shots)", flush=True)
"""


def build_tiled_refine_cmd(
    *,
    tile_mvs_ctr: str,
    tile_mesh_in_ctr: str,
    tile_mesh_out_ctr: str,
    working_dir_ctr: str = "/datasets/odm_input/opensfm/undistorted/openmvs/depthmaps",
    resolution_level: int = 0,
    min_resolution: int = 640,
    max_views: int = 4,
    alternate_pair: int = 1,
    reduce_memory: int = 0,
    scales: int = 1,
    regularity_weight: float = 0.05,
    fixed_topology: bool = True,
    max_face_area: int = 32,
    threads: int = 12,
    cuda_device: int = -1,
    verbosity: int = 2,
) -> list[str]:
    """Build GPU OpenMVS `RefineMesh` args for a spatial tile submesh."""
    cmd = [
        "-i", tile_mvs_ctr,
        "-m", tile_mesh_in_ctr,
        "-o", tile_mesh_out_ctr,
        "-w", working_dir_ctr,
        "--resolution-level", str(int(resolution_level)),
        "--min-resolution", str(int(min_resolution)),
        "--max-views", str(int(max_views)),
        "--alternate-pair", str(int(alternate_pair)),
        "--scales", str(int(scales)),
        "--decimate", "1",
        "--close-holes", "0",
        "--ensure-edge-size", "0" if fixed_topology else "1",
        "--max-face-area", "0" if fixed_topology else str(int(max_face_area)),
        "--regularity-weight", str(float(regularity_weight)),
        "--reduce-memory", str(int(reduce_memory)),
        "--archive-type", "3",
        "--max-threads", str(int(threads)),
        "--cuda-device", str(int(cuda_device)),
        "-v", str(int(verbosity)),
    ]
    return cmd


def apply_zero_mean_z_drift_guard(
    verts_orig: np.ndarray,
    verts_refined: np.ndarray,
    *,
    max_abs_z_drift_m: float = 0.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Enforce zero-mean vertical bias guard (`|Δz_p50| < max_abs_z_drift_m`) on refined mesh."""
    v0 = np.asarray(verts_orig, dtype=np.float32)
    v1 = np.asarray(verts_refined, dtype=np.float32).copy()
    if len(v0) == 0 or len(v0) != len(v1):
        return v1, {"z_drift_p50_before_m": 0.0, "z_drift_p50_after_m": 0.0, "z_drift_guard_triggered": False}
    dz = v1[:, 2].astype(np.float64) - v0[:, 2].astype(np.float64)
    finite = np.isfinite(dz)
    if not np.any(finite):
        return v1, {"z_drift_p50_before_m": 0.0, "z_drift_p50_after_m": 0.0, "z_drift_guard_triggered": False}
    dz_p50 = float(np.median(dz[finite]))
    triggered = abs(dz_p50) >= float(max_abs_z_drift_m)
    if triggered:
        v1[:, 2] = (v1[:, 2].astype(np.float64) - dz_p50).astype(np.float32)
    dz_after = float(np.median((v1[finite, 2].astype(np.float64) - v0[finite, 2].astype(np.float64))))
    return v1, {
        "z_drift_p50_before_m": round(dz_p50, 4),
        "z_drift_p50_after_m": round(dz_after, 4),
        "max_abs_z_drift_m": float(max_abs_z_drift_m),
        "z_drift_guard_triggered": triggered,
    }


def run_tiled_refine_mesh(
    workspace: Path | str,
    in_mesh_ply: Path | str,
    out_mesh_ply: Path | str,
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    docker_memory: str = "110g",
    threads: int = 12,
    resolution_level: int = 0,
    scales: int = 1,
    regularity_weight: float = 0.05,
    max_views: int = 4,
    alternate_pair: int = 1,
    reduce_memory: int = 0,
    max_cameras_per_tile: int = 500,
    force_grid: tuple[int, int] | None = (2, 2),
    halo_m: float = 40.0,
    fade_half_m: float = 25.0,
    fixed_topology: bool = True,
    max_disp_m: float = 2.0,
    cuda_device: int = -1,
    cleanup_tiles: bool = True,
    log_path: Path | str | None = None,
    docker_exec: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run tiled native `1920x1080` GPU OpenMVS `RefineMesh` and C1-blend back onto global mesh."""
    t0 = time.monotonic()
    ws = Path(workspace).resolve()
    in_p = Path(in_mesh_ply).resolve()
    out_p = Path(out_mesh_ply).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    undist_dir = ws / "odm_input" / "opensfm" / "undistorted"
    nvm_path = undist_dir / "reconstruction.nvm"
    if not nvm_path.is_file():
        raise FileNotFoundError(f"Missing undistorted NVM: {nvm_path}")

    verts, faces = read_ply_mesh(in_p)
    cams = parse_nvm_cameras(nvm_path)
    from PIL import Image
    with Image.open(undist_dir / cams[0]["rel_path"]) as im:
        W, H = im.size

    grid, tiles, tile_cams = choose_tile_grid_for_vram(
        verts,
        faces,
        cams,
        W,
        H,
        max_cameras_per_tile=max_cameras_per_tile,
        halo_m=halo_m,
        force_grid=force_grid,
    )
    print(
        f"[tiled-refine] Grid {grid[0]}x{grid[1]} ({len(tiles)} tiles) | "
        f"res_level={resolution_level} ({W >> resolution_level}x{H >> resolution_level}) | "
        f"cams/tile={[len(tc) for tc in tile_cams]} (max={max_cameras_per_tile})",
        flush=True,
    )

    tile_rel = ".tmp/tiled_refine"
    tile_host = ws / tile_rel
    if tile_host.exists():
        shutil.rmtree(tile_host)
    tile_host.mkdir(parents=True, exist_ok=True)
    tile_ctr = f"/datasets/{tile_rel}"

    # 1. Extract submeshes and write per-tile export spec
    sub_cache: list[dict[str, Any]] = []
    export_spec: list[dict[str, Any]] = []
    for tile, sc in zip(tiles, tile_cams):
        tid = tile["tile_id"]
        sv, sf, orig_ids = extract_tile_submesh(verts, faces, tile["halo_bounds"])
        in_tile_ply = tile_host / f"tile_{tid}_in.ply"
        write_binary_ply_mesh(in_tile_ply, sv, sf)
        sub_cache.append(
            {
                "tile": tile,
                "shots": sc,
                "sub_verts": sv,
                "sub_faces": sf,
                "orig_vert_ids": orig_ids,
                "in_ply_ctr": f"{tile_ctr}/tile_{tid}_in.ply",
                "mvs_ctr": f"{tile_ctr}/tile_{tid}.mvs",
                "out_mvs_ctr": f"{tile_ctr}/tile_{tid}_ref.mvs",
                "out_ply_host": tile_host / f"tile_{tid}_ref.ply",
            }
        )
        export_spec.append({"out_mvs": f"{tile_ctr}/tile_{tid}.mvs", "shots": sc})

    spec_host = tile_host / "export_spec.json"
    spec_host.write_text(json.dumps(export_spec, indent=2), encoding="utf-8")
    script_host = tile_host / "export_tiles.py"
    script_host.write_text(_EXPORT_TILES_PY, encoding="utf-8")

    run_fn = docker_exec or _default_docker_exec
    log_str = str(log_path) if log_path is not None else str(ws / "tiled_refine_L0.log")

    # 2. Export per-tile camera-pruned .mvs files in ONE fast container call
    t_exp = time.monotonic()
    run_fn(
        docker_image,
        str(ws),
        [
            "-c",
            f"PYTHONPATH=/code:/code/SuperBuild/install/bin/opensfm:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages "
            f"python3 {tile_ctr}/export_tiles.py /datasets/odm_input/opensfm/undistorted {tile_ctr}/export_spec.json",
        ],
        entrypoint="bash",
        gpus=False,
        memory=docker_memory,
        log_path=log_str,
    )
    export_sec = round(time.monotonic() - t_exp, 2)

    # 3. Run GPU RefineMesh on each tile sequentially on the dedicated L4 GPU
    tile_timings: list[dict[str, Any]] = []
    tile_results: list[dict[str, Any]] = []
    for item in sub_cache:
        tid = item["tile"]["tile_id"]
        if len(item["sub_faces"]) == 0 or len(item["shots"]) < 2:
            print(f"[tiled-refine] Skipping empty tile {tid}", flush=True)
            continue
        t_t = time.monotonic()
        print(
            f"[tiled-refine] Tile {tid + 1}/{len(sub_cache)}: "
            f"{len(item['sub_verts']):,} verts, {len(item['sub_faces']):,} faces, "
            f"{len(item['shots'])} cams @ L{resolution_level}...",
            flush=True,
        )
        run_fn(
            docker_image,
            str(ws),
            build_tiled_refine_cmd(
                tile_mvs_ctr=item["mvs_ctr"],
                tile_mesh_in_ctr=item["in_ply_ctr"],
                tile_mesh_out_ctr=item["out_mvs_ctr"],
                resolution_level=resolution_level,
                max_views=max_views,
                alternate_pair=alternate_pair,
                reduce_memory=reduce_memory,
                scales=scales,
                regularity_weight=regularity_weight,
                fixed_topology=fixed_topology,
                threads=threads,
                cuda_device=cuda_device,
            ),
            entrypoint=OPENMVS_REFINE_BIN,
            gpus=True,
            memory=docker_memory,
            log_path=log_str,
        )
        t_sec = round(time.monotonic() - t_t, 2)
        if not item["out_ply_host"].is_file():
            raise FileNotFoundError(f"Missing refined tile PLY: {item['out_ply_host']}")
        v_ref, f_ref = read_ply_mesh(item["out_ply_host"])
        disp, valid, mode = compute_tile_displacement(
            item["sub_verts"],
            item["sub_faces"],
            v_ref,
            f_ref,
            max_disp_m=max_disp_m,
        )
        tile_results.append(
            {
                "tile": item["tile"],
                "orig_vert_ids": item["orig_vert_ids"],
                "disp": disp,
                "valid": valid,
            }
        )
        tile_timings.append(
            {
                "tile_id": tid,
                "n_cams": len(item["shots"]),
                "in_verts": int(len(item["sub_verts"])),
                "out_verts": int(len(v_ref)),
                "in_faces": int(len(item["sub_faces"])),
                "out_faces": int(len(f_ref)),
                "match_mode": mode,
                "valid_pct": round(100.0 * float(np.mean(valid)), 2),
                "runtime_sec": t_sec,
            }
        )
        print(
            f"[tiled-refine] Tile {tid + 1}/{len(sub_cache)} done in {t_sec:.1f}s "
            f"(mode={mode}, valid={tile_timings[-1]['valid_pct']}%)",
            flush=True,
        )

    # 4. C1 cosine feather-blend displacements back onto exact original watertight topology
    t_bl = time.monotonic()
    verts_blended, blend_stats = blend_tiled_refinements(
        verts,
        tile_results,
        fade_half_m=fade_half_m,
    )
    verts_blended, z_guard_stats = apply_zero_mean_z_drift_guard(
        verts, verts_blended, max_abs_z_drift_m=0.15
    )
    blend_stats.update(z_guard_stats)
    if z_guard_stats["z_drift_guard_triggered"]:
        print(
            f"[tiled-refine] Zero-mean Z-drift guard triggered: "
            f"dz_p50 {z_guard_stats['z_drift_p50_before_m']:+.4f}m -> {z_guard_stats['z_drift_p50_after_m']:+.4f}m",
            flush=True,
        )
    write_binary_ply_mesh(out_p, verts_blended, faces)
    blend_sec = round(time.monotonic() - t_bl, 2)

    if cleanup_tiles:
        shutil.rmtree(tile_host, ignore_errors=True)

    summary = {
        "in_mesh": str(in_p),
        "out_mesh": str(out_p),
        "grid": list(grid),
        "n_tiles": len(tiles),
        "resolution_level": int(resolution_level),
        "scales": int(scales),
        "regularity_weight": float(regularity_weight),
        "max_cameras_per_tile": int(max_cameras_per_tile),
        "halo_m": float(halo_m),
        "fade_half_m": float(fade_half_m),
        "fixed_topology": bool(fixed_topology),
        "tiles": tile_timings,
        "blend_stats": blend_stats,
        "timings_sec": {
            "export_tile_mvs": export_sec,
            "tiles_refine_sum": round(sum(t["runtime_sec"] for t in tile_timings), 2),
            "blend_and_write": blend_sec,
            "total": round(time.monotonic() - t0, 2),
        },
    }
    print(
        f"[tiled-refine] Blended {len(tiles)} tiles in {summary['timings_sec']['total']:.1f}s | "
        f"covered={blend_stats['covered_pct']}% | med_disp={blend_stats['disp_median_m']}m | "
        f"p95_disp={blend_stats['disp_p95_m']}m",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tiled Native 1920x1080 GPU OpenMVS RefineMesh L0.")
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--in-mesh", type=Path, required=True)
    ap.add_argument("--out-mesh", type=Path, required=True)
    ap.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    ap.add_argument("--docker-memory", default="110g")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--resolution-level", type=int, default=0)
    ap.add_argument("--scales", type=int, default=1)
    ap.add_argument("--regularity-weight", type=float, default=0.035)
    ap.add_argument("--max-views", type=int, default=8)
    ap.add_argument("--max-cameras-per-tile", type=int, default=480)
    ap.add_argument("--halo-m", type=float, default=40.0)
    ap.add_argument("--fade-half-m", type=float, default=25.0)
    ap.add_argument("--keep-tiles", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    rep = run_tiled_refine_mesh(
        args.workspace,
        args.in_mesh,
        args.out_mesh,
        docker_image=args.docker_image,
        docker_memory=args.docker_memory,
        threads=args.threads,
        resolution_level=args.resolution_level,
        scales=args.scales,
        regularity_weight=args.regularity_weight,
        max_views=args.max_views,
        max_cameras_per_tile=args.max_cameras_per_tile,
        halo_m=args.halo_m,
        fade_half_m=args.fade_half_m,
        cleanup_tiles=not args.keep_tiles,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

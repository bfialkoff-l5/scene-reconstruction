#!/usr/bin/env python3
"""OpenMVS 3D Delaunay Graph-Cut Meshing, GPU RefineMesh, and Outer-Skirt Trimming.

Production implementation of the Wave 2 winning 3D meshing recipe for `region-odm-v2`:
  1. Fuse cached `depthmaps/*.dmap` into a unified `scene_dense_full.mvs`
     (stock OpenMVS `DensifyPointCloud`, `--archive-type 2`, omitting `--fusion-mode`).
  2. Build 3D surface via OpenMVS Delaunay Graph-Cut (`ReconstructMesh`) with
     configurable target face count, minimum point distance, and smoothing iterations.
  3. Optionally refine geometry photometrically on GPU via OpenMVS `RefineMesh`
     (`--resolution-level 1`, 2 scales, `--archive-type 3`).
  4. Trim outer Delaunay skirts, underground plunges, huge spanning triangles, and
     tiny disconnected floater islands via a hole-free full-footprint mask derived from
     `odm_filterpoints/point_cloud.ply` (NEVER punches interior holes in sparse fields
     or canopy).

Runnable as a CLI for standalone trimming (`--trim-only`) or full OpenMVS meshing.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import DEFAULT_DOCKER_IMAGE
from .mesh_quality import iter_ply_vertex_chunks, read_ply_mesh


OPENMVS_DENSIFY_BIN = "/code/SuperBuild/install/bin/DensifyPointCloud"
OPENMVS_RECONSTRUCT_BIN = "/code/SuperBuild/install/bin/ReconstructMesh"
OPENMVS_REFINE_BIN = "/code/SuperBuild/install/bin/RefineMesh"
SUBSCENE_CONFIG_CONTENT = "Optimize = 0\nEstimation Geometric Iters = 0\nMin Views Filter = 1\n"


def write_binary_ply_mesh(path: Path | str, verts: np.ndarray, faces: np.ndarray) -> None:
    """Write a binary_little_endian PLY triangle mesh (`float x/y/z` + `uchar int` faces)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v_arr = np.ascontiguousarray(np.asarray(verts, dtype="<f4").reshape(-1, 3))
    f_in = np.asarray(faces, dtype="<i4").reshape(-1, 3)
    tri_dt = np.dtype([("n", "u1"), ("v0", "<i4"), ("v1", "<i4"), ("v2", "<i4")])
    f_arr = np.empty(len(f_in), dtype=tri_dt)
    if len(f_in) > 0:
        f_arr["n"] = 3
        f_arr["v0"] = f_in[:, 0]
        f_arr["v1"] = f_in[:, 1]
        f_arr["v2"] = f_in[:, 2]

    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(v_arr)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(f_arr)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    with out_path.open("wb") as fp:
        fp.write(hdr)
        v_arr.tofile(fp)
        f_arr.tofile(fp)


def estimate_ground_and_footprint(
    point_cloud_ply: Path | str,
    *,
    grid_res: float = 2.0,
    close_radius_m: float = 16.0,
    ground_open_m: float = 60.0,
) -> dict[str, Any]:
    """Stream a binary PLY point cloud to build a hole-free XY footprint, ground Z, and Z-max envelope.

    Uses a hole-free full-footprint mask (`cnt >= 1`, morphological closing with radius
    `close_radius_m`, `binary_fill_holes`, largest connected component) so distance to the
    footprint is 0.0 everywhere inside the survey core and interior sparse fields or canopy
    pockets are NEVER punched. Bare-earth ground Z is estimated from 3x3 median-filtered
    per-cell `z_min` followed by a wide `ground_open_m` (default 60 m) grey morphological
    opening so tall dense tree groves never bias `ground_z` upward into the canopy.
    """
    pc_path = Path(point_cloud_ply).resolve()
    t0 = time.monotonic()

    xs_s: list[np.ndarray] = []
    ys_s: list[np.ndarray] = []
    n_tot = 0
    for ch in iter_ply_vertex_chunks(pc_path, chunk_size=4_000_000):
        n_tot += len(ch)
        stride = 16 if len(ch) >= 64 else 1
        xs_s.append(np.asarray(ch["x"][::stride], dtype=np.float32))
        ys_s.append(np.asarray(ch["y"][::stride], dtype=np.float32))

    if n_tot == 0 or not xs_s:
        raise ValueError(f"Point cloud is empty: {pc_path}")

    xs = np.concatenate(xs_s)
    ys = np.concatenate(ys_s)
    finite_xy = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[finite_xy]
    ys = ys[finite_xy]
    if len(xs) == 0:
        raise ValueError(f"Point cloud has no finite XY vertices: {pc_path}")

    x_lo, x_hi = np.percentile(xs, [0.1, 99.9])
    y_lo, y_hi = np.percentile(ys, [0.1, 99.9])
    res = float(grid_res)
    x0 = math.floor((float(x_lo) - 20.0) / res) * res
    y0 = math.floor((float(y_lo) - 20.0) / res) * res
    nx = max(8, int(math.ceil((float(x_hi) + 20.0 - x0) / res)))
    ny = max(8, int(math.ceil((float(y_hi) + 20.0 - y0) / res)))

    cnt = np.zeros(nx * ny, dtype=np.int32)
    z_min = np.full(nx * ny, np.inf, dtype=np.float32)
    z_max = np.full(nx * ny, -np.inf, dtype=np.float32)

    for ch in iter_ply_vertex_chunks(pc_path, chunk_size=4_000_000):
        x = ch["x"]
        y = ch["y"]
        z = ch["z"]
        ix = np.floor((x - x0) / res).astype(np.int64)
        iy = np.floor((y - y0) / res).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(z)
        if not np.any(ok):
            continue
        flat = iy[ok] * nx + ix[ok]
        zk = np.asarray(z[ok], dtype=np.float32)
        cnt += np.bincount(flat, minlength=nx * ny).astype(np.int32)
        np.minimum.at(z_min, flat, zk)
        np.maximum.at(z_max, flat, zk)

    cnt2 = cnt.reshape(ny, nx)
    valid = cnt2 > 0
    if not np.any(valid):
        raise ValueError(f"No valid point-cloud cells fell inside XY grid for {pc_path}")

    z_min2 = np.where(valid, z_min.reshape(ny, nx), np.nan).astype(np.float32)
    z_max2 = np.where(valid, z_max.reshape(ny, nx), np.nan).astype(np.float32)

    # Hole-free full-footprint mask: cnt >= 1, close r=close_radius_m, fill interior holes, largest component
    occ = cnt2 >= 1
    r_close = max(1, int(round(float(close_radius_m) / res)))
    yy, xx = np.ogrid[-r_close : r_close + 1, -r_close : r_close + 1]
    closed = ndimage.binary_closing(occ, structure=(xx * xx + yy * yy) <= r_close * r_close)
    filled = ndimage.binary_fill_holes(closed)
    lbl, ncomp = ndimage.label(filled)
    if ncomp > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        main_comp = lbl == int(np.argmax(sizes))
    else:
        main_comp = filled

    r_dil = max(1, int(round(10.0 / res)))
    yy2, xx2 = np.ogrid[-r_dil : r_dil + 1, -r_dil : r_dil + 1]
    keep_xy = ndimage.binary_dilation(main_comp, structure=(xx2 * xx2 + yy2 * yy2) <= r_dil * r_dil)

    # Distance from filled main footprint (0 everywhere inside survey core -> ZERO interior holes)
    occ_main = valid & keep_xy
    if not np.any(occ_main):
        occ_main = valid
    dist_to_footprint_m = (ndimage.distance_transform_edt(~main_comp) * res).astype(np.float32)

    # Smooth bare-earth ground surface via 3x3 median-filtered per-cell z_min + wide grey opening
    _, nearest = ndimage.distance_transform_edt(~occ_main, return_indices=True)
    z_min_fill = z_min2[nearest[0], nearest[1]].astype(np.float32)
    z_min_med = ndimage.median_filter(z_min_fill, size=3).astype(np.float32)
    z_max_fill = z_max2[nearest[0], nearest[1]].astype(np.float32)
    # Dilate z_max by 1 cell so steep treetop edges never get clipped
    z_max_dil = ndimage.maximum_filter(z_max_fill, size=3).astype(np.float32)

    open_px = max(3, int(round(float(ground_open_m) / res)) | 1)
    yk, xk = np.ogrid[-open_px // 2 : open_px // 2 + 1, -open_px // 2 : open_px // 2 + 1]
    disk = (xk * xk + yk * yk) <= (open_px / 2.0) ** 2
    trend = ndimage.gaussian_filter(z_min_med, sigma=max(1.0, 30.0 / res))
    g_resid = ndimage.gaussian_filter(
        ndimage.grey_opening(z_min_med - trend, footprint=disk).astype(np.float32),
        sigma=2.0,
    )
    ground_z = (trend + g_resid).astype(np.float32)

    footprint_ha = float(main_comp.sum()) * res * res / 1e4
    print(
        f"[openmvs-trim] Grid {nx}x{ny} @ {res}m built from {n_tot:,} pts in "
        f"{time.monotonic() - t0:.1f}s | main footprint={footprint_ha:.2f} ha",
        flush=True,
    )
    return {
        "x0": x0,
        "y0": y0,
        "res": res,
        "nx": nx,
        "ny": ny,
        "main_comp": main_comp,
        "keep_xy": keep_xy,
        "occ_main": occ_main,
        "dist_to_footprint_m": dist_to_footprint_m,
        "ground_z": ground_z,
        "z_max_dil": z_max_dil,
        "n_points": int(n_tot),
        "main_footprint_ha": round(footprint_ha, 3),
    }


def taubin_smooth_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    iters: int = 2,
    lam: float = 0.50,
    mu: float = -0.56,
) -> np.ndarray:
    """Volume-preserving Taubin (1995) lambda/mu smoothing with boundary vertices locked.

    Unfolds high-frequency Delaunay tetrahedral staircase facets from `ReconstructMesh --smooth 0`
    while preserving convex treetop crown heights (zero Laplacian peak shrinkage).
    """
    if iters <= 0 or len(verts) == 0 or len(faces) == 0:
        return np.asarray(verts, dtype=np.float32).copy()

    t0 = time.monotonic()
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    n_v = len(v)
    n64 = np.uint64(n_v)

    e0 = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    e1 = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    fwd = e0.astype(np.uint64) * n64 + e1.astype(np.uint64)
    rev = e1.astype(np.uint64) * n64 + e0.astype(np.uint64)
    is_int = np.isin(fwd, rev)
    bnd_v = np.zeros(n_v, dtype=bool)
    bnd_v[e0[~is_int]] = True
    bnd_v[e1[~is_int]] = True

    u = np.minimum(e0, e1)
    w = np.maximum(e0, e1)
    _, uniq_idx = np.unique(u.astype(np.uint64) * n64 + w.astype(np.uint64), return_index=True)
    u, w = u[uniq_idx], w[uniq_idx]
    src = np.concatenate([u, w])
    dst = np.concatenate([w, u])
    deg = np.bincount(src, minlength=n_v).astype(np.float64)
    valid = (deg > 0) & (~bnd_v)
    inv_deg = np.where(valid, 1.0 / np.maximum(deg, 1.0), 0.0)

    def _lap_step(arr: np.ndarray, factor: float) -> np.ndarray:
        sx = np.bincount(src, weights=arr[dst, 0], minlength=n_v) * inv_deg
        sy = np.bincount(src, weights=arr[dst, 1], minlength=n_v) * inv_deg
        sz = np.bincount(src, weights=arr[dst, 2], minlength=n_v) * inv_deg
        out = arr.copy()
        out[valid, 0] += factor * (sx[valid] - arr[valid, 0])
        out[valid, 1] += factor * (sy[valid] - arr[valid, 1])
        out[valid, 2] += factor * (sz[valid] - arr[valid, 2])
        return out

    for _ in range(int(iters)):
        v = _lap_step(v, float(lam))
        v = _lap_step(v, float(mu))

    print(
        f"[openmvs-taubin] {iters} iters (lam={lam}, mu={mu}) on {n_v:,} verts "
        f"({int(bnd_v.sum()):,} boundary locked) in {time.monotonic() - t0:.2f}s",
        flush=True,
    )
    return v.astype(np.float32)


def trim_mesh_outer_skirt(
    in_mesh_ply: Path | str,
    point_cloud_ply: Path | str,
    out_mesh_ply: Path | str,
    *,
    grid_res: float = 2.0,
    close_radius_m: float = 16.0,
    ground_open_m: float = 60.0,
    max_footprint_dist_m: float = 12.0,
    below_ground_m: float = 6.0,
    above_max_m: float = 15.0,
    max_edge_m: float = 35.0,
    min_component_faces: int = 500,
) -> dict[str, Any]:
    """Remove outer Delaunay skirts, underground plunges, huge triangles, and tiny islands.

    Uses a hole-free full-footprint mask (`cnt >= 1`, closing radius `close_radius_m`,
    `binary_fill_holes`, largest component) and a canopy-proof bare-earth ground estimator
    (3x3 median-filtered per-cell `z_min` + `ground_open_m` grey opening) so interior sparse
    fields and tall tree-grove floors are never punched while outer plunges and far-field
    spanning triangles are cleanly removed.
    """
    t0 = time.monotonic()
    in_path = Path(in_mesh_ply).resolve()
    pc_path = Path(point_cloud_ply).resolve()
    out_path = Path(out_mesh_ply).resolve()

    grid = estimate_ground_and_footprint(
        pc_path,
        grid_res=grid_res,
        close_radius_m=close_radius_m,
        ground_open_m=ground_open_m,
    )
    verts, faces = read_ply_mesh(in_path)
    n_v0, n_f0 = int(len(verts)), int(len(faces))

    z_min_before = float(np.min(verts[:, 2])) if n_v0 > 0 else None
    z_max_before = float(np.max(verts[:, 2])) if n_v0 > 0 else None

    if n_v0 == 0 or n_f0 == 0:
        write_binary_ply_mesh(out_path, verts, faces)
        return {
            "in_mesh": str(in_path),
            "point_cloud": str(pc_path),
            "out_mesh": str(out_path),
            "in_verts": n_v0,
            "in_faces": n_f0,
            "out_verts": n_v0,
            "out_faces": n_f0,
            "trimmed_verts": 0,
            "trimmed_faces": 0,
            "kept_faces_pct": 0.0,
            "trimmed_by_footprint_or_z_faces": 0,
            "trimmed_by_max_edge_faces": 0,
            "trimmed_by_small_components_faces": 0,
            "z_min_before": z_min_before,
            "z_max_before": z_max_before,
            "z_min_after": z_min_before,
            "z_max_after": z_max_before,
            "components_kept": 0,
            "components_total": 0,
            "main_footprint_ha": grid["main_footprint_ha"],
            "runtime_sec": round(time.monotonic() - t0, 2),
        }

    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    ix = np.floor((verts[:, 0] - x0) / res).astype(np.int64)
    iy = np.floor((verts[:, 1] - y0) / res).astype(np.int64)
    in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

    dist_m = np.full(n_v0, 1e6, dtype=np.float32)
    gz = np.full(n_v0, np.nan, dtype=np.float32)
    zmax = np.full(n_v0, np.nan, dtype=np.float32)
    idx_b = np.flatnonzero(in_b)
    if len(idx_b) > 0:
        dist_m[idx_b] = grid["dist_to_footprint_m"][iy[idx_b], ix[idx_b]]
        gz[idx_b] = grid["ground_z"][iy[idx_b], ix[idx_b]]
        zmax[idx_b] = grid["z_max_dil"][iy[idx_b], ix[idx_b]]

    keep_v = (
        in_b
        & (dist_m <= float(max_footprint_dist_m))
        & (verts[:, 2] >= (gz - float(below_ground_m)))
        & (verts[:, 2] <= (zmax + float(above_max_m)))
    )
    keep_f = keep_v[faces[:, 0]] & keep_v[faces[:, 1]] & keep_v[faces[:, 2]]
    faces_k = faces[keep_f]
    trimmed_fp_z = n_f0 - int(len(faces_k))

    # Filter huge spanning triangles (> max_edge_m)
    if len(faces_k) > 0:
        v0 = verts[faces_k[:, 0]]
        v1 = verts[faces_k[:, 1]]
        v2 = verts[faces_k[:, 2]]
        e01 = np.sum((v1 - v0) ** 2, axis=1)
        e12 = np.sum((v2 - v1) ** 2, axis=1)
        e20 = np.sum((v0 - v2) ** 2, axis=1)
        max_e2 = np.maximum(e01, np.maximum(e12, e20))
        ok_edge = max_e2 <= (float(max_edge_m) * float(max_edge_m))
        trimmed_edge = int(len(faces_k) - int(np.sum(ok_edge)))
        faces_k = faces_k[ok_edge]
    else:
        trimmed_edge = 0

    # Connected-component pruning of tiny disconnected floater islands
    if len(faces_k) > 0:
        u_v, inv = np.unique(faces_k.ravel(), return_inverse=True)
        verts_k = verts[u_v]
        faces_k = inv.reshape(-1, 3).astype(np.int32)

        n_vk = len(verts_k)
        rows = np.concatenate([faces_k[:, 0], faces_k[:, 1], faces_k[:, 2]])
        cols = np.concatenate([faces_k[:, 1], faces_k[:, 2], faces_k[:, 0]])
        adj = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_vk, n_vk))
        n_comp, labels = connected_components(adj, directed=False)
        f_comp = labels[faces_k[:, 0]]
        comp_face_cnt = np.bincount(f_comp, minlength=n_comp)
        good_comp = comp_face_cnt >= int(min_component_faces)
        if not np.any(good_comp):
            good_comp[int(np.argmax(comp_face_cnt))] = True
        keep_comp = good_comp[f_comp]
        trimmed_comp = int(len(faces_k) - int(np.sum(keep_comp)))
        faces_k = faces_k[keep_comp]

        u_v2, inv2 = np.unique(faces_k.ravel(), return_inverse=True)
        verts_out = verts_k[u_v2]
        faces_out = inv2.reshape(-1, 3).astype(np.int32)
        comps_kept = int(good_comp.sum())
        comps_total = int(n_comp)
    else:
        verts_out = np.empty((0, 3), dtype=np.float32)
        faces_out = np.empty((0, 3), dtype=np.int32)
        trimmed_comp = 0
        comps_kept = 0
        comps_total = 0

    write_binary_ply_mesh(out_path, verts_out, faces_out)

    z_min_after = float(np.min(verts_out[:, 2])) if len(verts_out) > 0 else None
    z_max_after = float(np.max(verts_out[:, 2])) if len(verts_out) > 0 else None

    summary: dict[str, Any] = {
        "in_mesh": str(in_path),
        "point_cloud": str(pc_path),
        "out_mesh": str(out_path),
        "in_verts": n_v0,
        "in_faces": n_f0,
        "out_verts": int(len(verts_out)),
        "out_faces": int(len(faces_out)),
        "trimmed_verts": int(n_v0 - len(verts_out)),
        "trimmed_faces": int(n_f0 - len(faces_out)),
        "kept_faces_pct": round(100.0 * len(faces_out) / max(1, n_f0), 2),
        "trimmed_by_footprint_or_z_faces": int(trimmed_fp_z),
        "trimmed_by_max_edge_faces": int(trimmed_edge),
        "trimmed_by_small_components_faces": int(trimmed_comp),
        "z_min_before": round(z_min_before, 3) if z_min_before is not None else None,
        "z_max_before": round(z_max_before, 3) if z_max_before is not None else None,
        "z_min_after": round(z_min_after, 3) if z_min_after is not None else None,
        "z_max_after": round(z_max_after, 3) if z_max_after is not None else None,
        "components_kept": comps_kept,
        "components_total": comps_total,
        "main_footprint_ha": grid["main_footprint_ha"],
        "runtime_sec": round(time.monotonic() - t0, 2),
        "params": {
            "grid_res": float(grid_res),
            "close_radius_m": float(close_radius_m),
            "ground_open_m": float(ground_open_m),
            "max_footprint_dist_m": float(max_footprint_dist_m),
            "below_ground_m": float(below_ground_m),
            "above_max_m": float(above_max_m),
            "max_edge_m": float(max_edge_m),
            "min_component_faces": int(min_component_faces),
        },
    }
    print(f"[openmvs-trim] {json.dumps(summary)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# OpenMVS Container Command Builders (stock opendronemap/odm:3.6.1-gpu)
# ---------------------------------------------------------------------------
def ensure_subscene_config(config_path: Path | str) -> Path:
    """Ensure `subscene-config.ini` exists with the verified fuse-only OpenMVS settings."""
    p = Path(config_path)
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(SUBSCENE_CONFIG_CONTENT, encoding="utf-8")
    return p


def fuse_dense_mvs_cmd(
    *,
    scene_mvs: str = "/datasets/odm_input/opensfm/undistorted/openmvs/scene.mvs",
    out_dense_mvs: str = "/datasets/.tmp/openmvs_mesh/scene_dense_full.mvs",
    depthmaps_dir: str = "/datasets/odm_input/opensfm/undistorted/openmvs/depthmaps",
    dense_config_file: str = "/datasets/odm_input/opensfm/undistorted/openmvs/subscene-config.ini",
    number_views_fuse: int = 3,
    resolution_level: int | None = None,
    max_resolution: int | None = None,
    threads: int = 12,
    cuda_device: int = -1,
    verbosity: int = 2,
) -> list[str]:
    """Build OpenMVS `DensifyPointCloud` args to fuse cached `*.dmap` -> `scene_dense_full.mvs`.

    Explicitly omits `--fusion-mode` so OpenMVS 2.2.0 reuses cached depthmaps and writes a
    single unified MVS archive (`--archive-type 2`) suitable for `ReconstructMesh`.
    """
    cmd = [
        "-i", scene_mvs,
        "-o", out_dense_mvs,
        "-w", depthmaps_dir,
        "--dense-config-file", dense_config_file,
        "--number-views-fuse", str(int(number_views_fuse)),
        "--postprocess-dmaps", "0",
        "--geometric-iters", "0",
        "--archive-type", "2",
        "--max-threads", str(int(threads)),
        "--cuda-device", str(int(cuda_device)),
        "-v", str(int(verbosity)),
    ]
    if resolution_level is not None:
        cmd += ["--resolution-level", str(int(resolution_level))]
    if max_resolution is not None:
        cmd += ["--max-resolution", str(int(max_resolution))]
    return cmd


def reconstruct_mesh_cmd(
    *,
    in_dense_mvs: str = "/datasets/.tmp/openmvs_mesh/scene_dense_full.mvs",
    out_mesh_mvs: str = "/datasets/.tmp/openmvs_mesh/graphcut.mvs",
    working_dir: str = "/datasets/odm_input/opensfm/undistorted/openmvs/depthmaps",
    target_faces: int = 3500000,
    min_point_distance: float = 2.5,
    smooth: int = 0,
    close_holes: int = 60,
    threads: int = 12,
    cuda_device: int = -1,
    verbosity: int = 2,
) -> list[str]:
    """Build OpenMVS Delaunay Graph-Cut `ReconstructMesh` args (`graphcut.mvs` + `graphcut.ply`).

    Passes the same `-w` working directory used during `DensifyPointCloud` fusion so OpenMVS
    resolves relative `../../images/*.tif` paths stored inside `scene_dense_full.mvs`.
    """
    return [
        "-i", in_dense_mvs,
        "-o", out_mesh_mvs,
        "-w", working_dir,
        "--min-point-distance", str(float(min_point_distance)),
        "--constant-weight", "1",
        "--remove-spurious", "20",
        "--remove-spikes", "1",
        "--close-holes", str(int(close_holes)),
        "--smooth", str(int(smooth)),
        "--target-face-num", str(int(target_faces)),
        "--crop-to-roi", "0",
        "--archive-type", "2",
        "--max-threads", str(int(threads)),
        "--cuda-device", str(int(cuda_device)),
        "-v", str(int(verbosity)),
    ]


def export_mesh_ply_cmd(
    *,
    in_mesh_mvs: str = "/datasets/.tmp/openmvs_mesh/graphcut.mvs",
    out_mesh_ply: str = "/datasets/.tmp/openmvs_mesh/graphcut.ply",
    working_dir: str = "/datasets/odm_input/opensfm/undistorted/openmvs/depthmaps",
    threads: int = 12,
    cuda_device: int = -1,
) -> list[str]:
    """Fallback `ReconstructMesh` args to export a pure binary PLY (`--archive-type 3`)."""
    return [
        "-i", in_mesh_mvs,
        "-o", out_mesh_ply,
        "-w", working_dir,
        "--archive-type", "3",
        "--remove-spurious", "0",
        "--remove-spikes", "0",
        "--smooth", "0",
        "--close-holes", "0",
        "--max-threads", str(int(threads)),
        "--cuda-device", str(int(cuda_device)),
        "-v", "1",
    ]


def refine_mesh_cmd(
    *,
    in_mesh_mvs: str = "/datasets/.tmp/openmvs_mesh/graphcut.mvs",
    out_refined_mvs: str = "/datasets/.tmp/openmvs_mesh/refined_L1.mvs",
    working_dir: str = "/datasets/odm_input/opensfm/undistorted/openmvs/depthmaps",
    in_mesh_ply: str | None = None,
    resolution_level: int = 1,
    min_resolution: int = 640,
    max_views: int = 8,
    scales: int = 1,
    decimate: int = 1,
    max_face_area: int = 32,
    close_holes: int = 60,
    regularity_weight: float = 0.035,
    threads: int = 12,
    cuda_device: int = -1,
    verbosity: int = 2,
) -> list[str]:
    """Build GPU OpenMVS `RefineMesh` args (`refined_L1.mvs` + `refined_L1.ply` via `--archive-type 3`)."""
    cmd = ["-i", in_mesh_mvs]
    if in_mesh_ply:
        cmd += ["-m", in_mesh_ply]
    cmd += [
        "-o", out_refined_mvs,
        "-w", working_dir,
        "--resolution-level", str(int(resolution_level)),
        "--min-resolution", str(int(min_resolution)),
        "--max-views", str(int(max_views)),
        "--scales", str(int(scales)),
        "--decimate", str(int(decimate)),
        "--max-face-area", str(int(max_face_area)),
        "--close-holes", str(int(close_holes)),
        "--regularity-weight", str(float(regularity_weight)),
        "--reduce-memory", "1",
        "--archive-type", "3",
        "--max-threads", str(int(threads)),
        "--cuda-device", str(int(cuda_device)),
        "-v", str(int(verbosity)),
    ]
    return cmd


def _default_docker_exec(
    image: str,
    workspace: str,
    inner_cmd: list[str],
    *,
    entrypoint: str,
    gpus: bool,
    memory: str,
    log_path: str | None,
) -> None:
    uid, gid = os.getuid(), os.getgid()
    tmp_dir = os.path.join(workspace, ".tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    cmd = [
        "docker", "run", "--rm",
        "--user", f"{uid}:{gid}",
        "--memory", memory,
        "-w", "/datasets/.tmp",
        "-v", f"{workspace}:/datasets",
        "-e", "HOME=/datasets/.tmp",
        "-e", "TMPDIR=/datasets/.tmp",
    ]
    if gpus:
        cmd += ["--gpus", "all"]
    cmd += ["--entrypoint", entrypoint, image] + inner_cmd
    print(f"[openmvs-mesh] EXEC: {' '.join(cmd)}", flush=True)
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        with open(log_path, "ab") as lf:
            lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n".encode("utf-8"))
            lf.flush()
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    else:
        subprocess.run(cmd, check=True)


def _resolve_dense_res_args(depthmap_resolution: int, max_dim: int = 1920) -> tuple[int | None, int | None]:
    """Return `(resolution_level, max_resolution)` for OpenMVS `DensifyPointCloud` fusion."""
    dres = int(depthmap_resolution)
    if dres <= 0:
        return None, None
    if dres >= max_dim:
        return 0, int(max_dim)
    ratio = float(max_dim) / float(dres)
    log2_r = math.log2(ratio)
    if abs(log2_r - round(log2_r)) < 0.05:
        return int(round(log2_r)), int(max_dim)
    return 0, dres


def build_openmvs_mesh(
    workspace: Path | str,
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    docker_memory: str = "110g",
    threads: int = 12,
    depthmap_resolution: int = 1280,
    number_views_fuse: int = 3,
    target_faces: int = 4000000,
    min_point_distance: float = 2.8,
    smooth: int = 0,
    close_holes: int = 60,
    taubin_iters: int = 2,
    taubin_lam: float = 0.50,
    taubin_mu: float = -0.56,
    refine_mesh: bool = True,
    refine_mode: str = "l1",
    refine_resolution_level: int = 1,
    refine_scales: int = 1,
    refine_regularity_weight: float = 0.035,
    trim_outer_skirt: bool = True,
    cuda_device: int = -1,
    cleanup_intermediates: bool = True,
    log_path: Path | str | None = None,
    docker_exec: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute full OpenMVS 3D meshing (fuse -> ReconstructMesh -> optional Taubin -> optional RefineMesh -> skirt trim).

    Writes the final 3D mesh to `<workspace>/odm_input/odm_meshing/odm_mesh.ply` and a JSON
    summary to `<workspace>/openmvs_mesh_summary.json`.
    """
    t_all = time.monotonic()
    ws = Path(workspace).resolve()
    odm_input = ws / "odm_input"
    mvs_dir = odm_input / "opensfm" / "undistorted" / "openmvs"
    scene_mvs_host = mvs_dir / "scene.mvs"
    dmaps_host = mvs_dir / "depthmaps"
    if not scene_mvs_host.is_file():
        raise FileNotFoundError(f"Missing OpenMVS scene: {scene_mvs_host}")
    if not glob.glob(str(dmaps_host / "*.dmap")):
        raise FileNotFoundError(f"No cached depthmaps (*.dmap) found in {dmaps_host}")

    ensure_subscene_config(mvs_dir / "subscene-config.ini")

    work_rel = ".tmp/openmvs_mesh"
    work_host = ws / work_rel
    work_host.mkdir(parents=True, exist_ok=True)
    work_ctr = f"/datasets/{work_rel}"

    run_fn = docker_exec or _default_docker_exec
    log_str = str(log_path) if log_path is not None else str(ws / "openmvs_3d_mesh.log")

    dense_mvs_host = work_host / "scene_dense_full.mvs"
    dense_mvs_ctr = f"{work_ctr}/scene_dense_full.mvs"
    graphcut_mvs_host = work_host / "graphcut.mvs"
    graphcut_mvs_ctr = f"{work_ctr}/graphcut.mvs"
    graphcut_ply_host = work_host / "graphcut.ply"
    graphcut_ply_ctr = f"{work_ctr}/graphcut.ply"

    # Step 1: Fuse cached .dmap -> scene_dense_full.mvs
    t0 = time.monotonic()
    fuse_res_lvl, fuse_max_res = _resolve_dense_res_args(depthmap_resolution)
    if not (dense_mvs_host.is_file() and dense_mvs_host.stat().st_size > 0):
        print(
            f"[openmvs-mesh] Step 1/3: Fusing cached depthmaps (depthmap_res={depthmap_resolution}) -> scene_dense_full.mvs",
            flush=True,
        )
        run_fn(
            docker_image,
            str(ws),
            fuse_dense_mvs_cmd(
                out_dense_mvs=dense_mvs_ctr,
                number_views_fuse=number_views_fuse,
                resolution_level=fuse_res_lvl,
                max_resolution=fuse_max_res,
                threads=threads,
                cuda_device=cuda_device,
            ),
            entrypoint=OPENMVS_DENSIFY_BIN,
            gpus=True,
            memory=docker_memory,
            log_path=log_str,
        )
    fuse_sec = round(time.monotonic() - t0, 2)

    # Step 2: OpenMVS Delaunay Graph-Cut ReconstructMesh (with OOM + 32-bit IBFS truncation mpd retry ladder)
    t1 = time.monotonic()
    mpd_candidates: list[float] = [float(min_point_distance)]
    for bump in (0.3, 0.5, 0.8, 1.2, 1.6):
        nxt = round(float(min_point_distance) + bump, 2)
        if nxt not in mpd_candidates:
            mpd_candidates.append(nxt)

    effective_mpd = float(min_point_distance)
    for attempt_idx, mpd_try in enumerate(mpd_candidates):
        print(
            f"[openmvs-mesh] Step 2/3: ReconstructMesh (target_faces={target_faces:,}, "
            f"min_pt_dist={mpd_try}, smooth={smooth}, close_holes={close_holes}, "
            f"attempt={attempt_idx + 1}/{len(mpd_candidates)})",
            flush=True,
        )
        try:
            run_fn(
                docker_image,
                str(ws),
                reconstruct_mesh_cmd(
                    in_dense_mvs=dense_mvs_ctr,
                    out_mesh_mvs=graphcut_mvs_ctr,
                    target_faces=target_faces,
                    min_point_distance=mpd_try,
                    smooth=smooth,
                    close_holes=close_holes,
                    threads=threads,
                    cuda_device=cuda_device,
                ),
                entrypoint=OPENMVS_RECONSTRUCT_BIN,
                gpus=True,
                memory=docker_memory,
                log_path=log_str,
            )
            # Guard against OpenMVS 32-bit IBFS graph-cut overflow (>~180M Delaunay cells truncating mesh)
            if (
                graphcut_ply_host.is_file()
                and int(target_faces) >= 1_000_000
                and (attempt_idx + 1) < len(mpd_candidates)
            ):
                try:
                    _vc, _fc = read_ply_mesh(graphcut_ply_host)
                    if 0 < len(_fc) < int(0.45 * int(target_faces)):
                        next_mpd = mpd_candidates[attempt_idx + 1]
                        print(
                            f"[openmvs-mesh] WARNING: ReconstructMesh produced only {len(_fc):,} faces "
                            f"(< 45% of target {target_faces:,}) at mpd={mpd_try} (possible 32-bit IBFS "
                            f"overflow); retrying with mpd={next_mpd}...",
                            flush=True,
                        )
                        for stale in (graphcut_mvs_host, graphcut_ply_host):
                            if stale.is_file():
                                stale.unlink()
                        continue
                except Exception:
                    pass
            effective_mpd = mpd_try
            break
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 137 and (attempt_idx + 1) < len(mpd_candidates):
                next_mpd = mpd_candidates[attempt_idx + 1]
                print(
                    f"[openmvs-mesh] WARNING: ReconstructMesh hit memory limit (exit 137) at "
                    f"min_point_distance={mpd_try}; retrying with min_point_distance={next_mpd}...",
                    flush=True,
                )
                for stale in (graphcut_mvs_host, graphcut_ply_host):
                    if stale.is_file():
                        stale.unlink()
                continue
            raise
    if (not refine_mesh or int(taubin_iters) > 0) and not graphcut_ply_host.is_file():
        run_fn(
            docker_image,
            str(ws),
            export_mesh_ply_cmd(
                in_mesh_mvs=graphcut_mvs_ctr,
                out_mesh_ply=graphcut_ply_ctr,
                threads=threads,
                cuda_device=cuda_device,
            ),
            entrypoint=OPENMVS_RECONSTRUCT_BIN,
            gpus=True,
            memory=docker_memory,
            log_path=log_str,
        )
    reconstruct_sec = round(time.monotonic() - t1, 2)

    # Step 2b: Optional volume-preserving Taubin lambda/mu pre-smoothing (unfolds staircase facets
    # from --smooth 0 without shrinking convex tree crowns before RefineMesh photometric optimization)
    t_tb = time.monotonic()
    taubin_ply_host = work_host / "graphcut_taubin.ply"
    taubin_ply_ctr: str | None = None
    if int(taubin_iters) > 0 and graphcut_ply_host.is_file():
        v_gc, f_gc = read_ply_mesh(graphcut_ply_host)
        v_tb = taubin_smooth_mesh(
            v_gc,
            f_gc,
            iters=int(taubin_iters),
            lam=float(taubin_lam),
            mu=float(taubin_mu),
        )
        write_binary_ply_mesh(taubin_ply_host, v_tb, f_gc)
        taubin_ply_ctr = f"{work_ctr}/graphcut_taubin.ply"
    taubin_sec = round(time.monotonic() - t_tb, 2)

    # Step 3: Optional GPU RefineMesh (monolithic L1 or tiled native 1920x1080 L0)
    t2 = time.monotonic()
    tiled_refine_summary: dict[str, Any] | None = None
    if refine_mesh and str(refine_mode).lower() == "tiled_l0":
        from . import tiled_refine

        in_for_tile = taubin_ply_host if taubin_ply_ctr is not None else graphcut_ply_host
        raw_mesh_ply = work_host / "refined_L0_tiled.ply"
        print(
            f"[openmvs-mesh] Step 3/3: Tiled Native 1920x1080 GPU RefineMesh L0 -> {raw_mesh_ply.name}",
            flush=True,
        )
        tiled_refine_summary = tiled_refine.run_tiled_refine_mesh(
            ws,
            in_for_tile,
            raw_mesh_ply,
            docker_image=docker_image,
            docker_memory=docker_memory,
            threads=threads,
            resolution_level=0,
            scales=refine_scales,
            regularity_weight=refine_regularity_weight,
            cuda_device=cuda_device,
            log_path=log_str,
            docker_exec=run_fn,
        )
    elif refine_mesh:
        ref_stem = f"refined_L{int(refine_resolution_level)}"
        ref_mvs_ctr = f"{work_ctr}/{ref_stem}.mvs"
        raw_mesh_ply = work_host / f"{ref_stem}.ply"
        print(
            f"[openmvs-mesh] Step 3/3: GPU RefineMesh (resolution-level={refine_resolution_level}, "
            f"scales={refine_scales}, reg_w={refine_regularity_weight}) -> {raw_mesh_ply.name}",
            flush=True,
        )
        run_fn(
            docker_image,
            str(ws),
            refine_mesh_cmd(
                in_mesh_mvs=graphcut_mvs_ctr,
                in_mesh_ply=taubin_ply_ctr,
                out_refined_mvs=ref_mvs_ctr,
                resolution_level=refine_resolution_level,
                scales=refine_scales,
                close_holes=close_holes,
                regularity_weight=refine_regularity_weight,
                threads=threads,
                cuda_device=cuda_device,
            ),
            entrypoint=OPENMVS_REFINE_BIN,
            gpus=True,
            memory=docker_memory,
            log_path=log_str,
        )
    else:
        raw_mesh_ply = taubin_ply_host if taubin_ply_ctr is not None else graphcut_ply_host
    refine_sec = round(time.monotonic() - t2, 2)

    if not raw_mesh_ply.is_file():
        raise FileNotFoundError(
            f"Expected OpenMVS output mesh PLY missing: {raw_mesh_ply} "
            f"(files in {work_host}: {sorted(p.name for p in work_host.iterdir())})"
        )

    # Step 4: Optional hole-free outer-skirt trim -> odm_meshing/odm_mesh.ply
    out_mesh_ply = odm_input / "odm_meshing" / "odm_mesh.ply"
    out_mesh_ply.parent.mkdir(parents=True, exist_ok=True)
    trim_summary: dict[str, Any] | None = None
    t3 = time.monotonic()
    if trim_outer_skirt:
        pc_ply = odm_input / "odm_filterpoints" / "point_cloud.ply"
        if not pc_ply.is_file():
            raise FileNotFoundError(f"Missing filtered point cloud for skirt trim: {pc_ply}")
        trim_summary = trim_mesh_outer_skirt(raw_mesh_ply, pc_ply, out_mesh_ply)
    else:
        shutil.copy2(raw_mesh_ply, out_mesh_ply)
    trim_sec = round(time.monotonic() - t3, 2)

    # Reclaim multi-GB OpenMVS intermediates once final odm_mesh.ply is safely written
    if cleanup_intermediates and out_mesh_ply.is_file() and out_mesh_ply.stat().st_size > 0:
        shutil.rmtree(work_host, ignore_errors=True)

    summary: dict[str, Any] = {
        "mesh_method": "openmvs_graphcut",
        "out_mesh": str(out_mesh_ply),
        "depthmap_resolution": int(depthmap_resolution),
        "target_faces": int(target_faces),
        "min_point_distance": float(min_point_distance),
        "effective_min_point_distance": float(effective_mpd),
        "smooth": int(smooth),
        "close_holes": int(close_holes),
        "taubin_iters": int(taubin_iters),
        "refine_mesh": bool(refine_mesh),
        "refine_mode": str(refine_mode) if refine_mesh else None,
        "refine_resolution_level": (0 if str(refine_mode).lower() == "tiled_l0" else int(refine_resolution_level)) if refine_mesh else None,
        "refine_scales": int(refine_scales) if refine_mesh else None,
        "refine_regularity_weight": float(refine_regularity_weight) if refine_mesh else None,
        "tiled_refine_summary": tiled_refine_summary,
        "trim_outer_skirt": bool(trim_outer_skirt),
        "trim_summary": trim_summary,
        "timings_sec": {
            "fuse_dense_mvs": fuse_sec,
            "reconstruct_mesh": reconstruct_sec,
            "taubin_smooth": taubin_sec,
            "refine_mesh": refine_sec,
            "trim_outer_skirt": trim_sec,
            "total": round(time.monotonic() - t_all, 2),
        },
    }
    sum_path = ws / "openmvs_mesh_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="OpenMVS 3D Delaunay Graph-Cut Meshing + GPU RefineMesh + Outer-Skirt Trimming"
    )
    ap.add_argument("--trim-only", action="store_true", help="Run host-only outer-skirt mesh trim on an existing PLY")
    ap.add_argument("--in-mesh", type=Path, help="Input PLY mesh (required with --trim-only)")
    ap.add_argument("--point-cloud", type=Path, help="Reference filtered point_cloud.ply (required with --trim-only)")
    ap.add_argument("--out-mesh", type=Path, help="Output trimmed PLY mesh (required with --trim-only)")
    ap.add_argument("--grid-res", type=float, default=2.0)
    ap.add_argument("--close-radius-m", type=float, default=16.0)
    ap.add_argument("--ground-open-m", type=float, default=60.0)
    ap.add_argument("--max-footprint-dist-m", type=float, default=12.0)
    ap.add_argument("--below-ground-m", type=float, default=6.0)
    ap.add_argument("--above-max-m", type=float, default=15.0)
    ap.add_argument("--max-edge-m", type=float, default=35.0)
    ap.add_argument("--min-component-faces", type=int, default=500)
    # Full OpenMVS build args
    ap.add_argument("--workspace", type=Path, help="Pipeline workspace directory (full build mode)")
    ap.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE)
    ap.add_argument("--docker-memory", default="110g")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--depthmap-resolution", type=int, default=1280)
    ap.add_argument("--number-views-fuse", type=int, default=3)
    ap.add_argument("--target-faces", type=int, default=4000000)
    ap.add_argument("--min-point-distance", type=float, default=2.8)
    ap.add_argument("--smooth", type=int, default=0)
    ap.add_argument("--close-holes", type=int, default=60)
    ap.add_argument("--taubin-iters", type=int, default=2)
    ap.add_argument("--refine-mesh", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--refine-mode", choices=("l1", "tiled_l0"), default="l1")
    ap.add_argument("--refine-scales", type=int, default=1)
    ap.add_argument("--refine-regularity-weight", type=float, default=0.035)
    ap.add_argument("--trim-outer-skirt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep-intermediates", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.trim_only:
        if not (args.in_mesh and args.point_cloud and args.out_mesh):
            ap.error("--trim-only requires --in-mesh, --point-cloud, and --out-mesh")
        rep = trim_mesh_outer_skirt(
            args.in_mesh,
            args.point_cloud,
            args.out_mesh,
            grid_res=args.grid_res,
            close_radius_m=args.close_radius_m,
            ground_open_m=args.ground_open_m,
            max_footprint_dist_m=args.max_footprint_dist_m,
            below_ground_m=args.below_ground_m,
            above_max_m=args.above_max_m,
            max_edge_m=args.max_edge_m,
            min_component_faces=args.min_component_faces,
        )
        print(json.dumps(rep, indent=2))
        return

    if not args.workspace:
        ap.error("--workspace is required unless --trim-only is specified")
    rep = build_openmvs_mesh(
        args.workspace,
        docker_image=args.docker_image,
        docker_memory=args.docker_memory,
        threads=args.threads,
        depthmap_resolution=args.depthmap_resolution,
        number_views_fuse=args.number_views_fuse,
        target_faces=args.target_faces,
        min_point_distance=args.min_point_distance,
        smooth=args.smooth,
        close_holes=args.close_holes,
        taubin_iters=args.taubin_iters,
        refine_mesh=args.refine_mesh,
        refine_mode=args.refine_mode,
        refine_scales=args.refine_scales,
        refine_regularity_weight=args.refine_regularity_weight,
        trim_outer_skirt=args.trim_outer_skirt,
        cleanup_intermediates=not args.keep_intermediates,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

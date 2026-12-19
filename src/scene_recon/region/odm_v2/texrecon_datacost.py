#!/usr/bin/env python3
"""GPU Face-ID Z-Buffer Visibility + Photometric Consensus Custom Data-Cost (`-D .spt`) for `region-odm-v2`.

Production implementation of the Wave 2 winning v3 custom `texrecon` data-cost engine:
  1. Exact O(N) GPU Face-ID Z-buffer visibility (`GL_R32UI`, `gl_PrimitiveID + 1`, backface
     culling disabled) inside `scene-recon-render:c270950ee59a3ffabeac51a8`.
  2. Pass-2 sub-pixel centroid Z-buffer rescue (`tol = max(0.35, 0.005 * z)`) so tiny canopy
     triangles falling between pixel centers are never dropped.
  3. Admits viewing incidence up to `--max-angle-deg` (default 85 deg, bypassing stock
     `texrecon`'s hardcoded 75 deg cutoff).
  4. Propeller-corner & bottom undistortion-margin soft-fallback mask (TL/TR 390x345 px +
     bottom 22 px at 1920x1080, scaled proportionally for other image dimensions): masked views
     are omitted whenever a face has >= 1 unmasked view, falling back at `cost = 0.985..0.995`
     only when a face would otherwise have 0 eligible views.
  5. Oblique-camera exact GSD ranking (`cos_theta^1.05 / dist^2` with NO bottom-of-frame
     vignette penalty) + bounded smooth local Sobel sharpness factor.
  6. Multi-view gross photometric outlier consensus (`median-RGB MAD >= max(55, 3.5 * sigma)`):
     rejects drifted cross-flight poses & residual prop blades without fragmenting healthy canopy.
  7. Balanced Potts MRF normalization (`cost_scale=0.35`, `min_ratio=0.25`, `top_k=14`):
     slashes texture atlas fragmentation (~3x fewer atlases) while preserving sharp GSD.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

DEFAULT_RENDER_IMAGE = "scene-recon-render:c270950ee59a3ffabeac51a8"

_PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}

SPT_RECORD_DTYPE = np.dtype([("col", "<u4"), ("row", "<u2"), ("val", "<f4")])


# ---------------------------------------------------------------------------
# Standalone PLY, NVM, and SPT 0.2 I/O (safe inside render container & host)
# ---------------------------------------------------------------------------
def read_ply_mesh(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Read binary_little_endian PLY vertices `(V, 3)` float32 and triangle faces `(F, 3)` int32."""
    p = Path(path)
    elements: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    fmt = ""
    with p.open("rb") as fh:
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {p}")
            line = raw.decode("ascii", errors="replace").strip()
            if line == "end_header":
                data_offset = fh.tell()
                break
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                cur = {"name": parts[1], "count": int(parts[2]), "properties": []}
                elements.append(cur)
            elif line.startswith("property ") and cur is not None:
                parts = line.split()
                if parts[1] == "list":
                    cur["properties"].append(("list", parts[2], parts[3], parts[4]))
                else:
                    cur["properties"].append(("scalar", parts[1], parts[2]))

    if fmt != "binary_little_endian":
        raise ValueError(f"Unsupported PLY format '{fmt}' in {p}")

    v_el = next(e for e in elements if e["name"] == "vertex")
    f_el = next(e for e in elements if e["name"] == "face")
    v_dt = np.dtype([(prop[2], _PLY_TYPE_MAP[prop[1]]) for prop in v_el["properties"]])
    n_v = int(v_el["count"])
    v_bytes = n_v * v_dt.itemsize

    v_mm = np.memmap(p, dtype=v_dt, mode="r", offset=data_offset, shape=(n_v,))
    verts = np.empty((n_v, 3), dtype=np.float32)
    verts[:, 0] = v_mm["x"]
    verts[:, 1] = v_mm["y"]
    verts[:, 2] = v_mm["z"]
    del v_mm

    n_f = int(f_el["count"])
    f_offset = data_offset + v_bytes
    f_props = f_el["properties"]
    cnt_dt = np.dtype(_PLY_TYPE_MAP[f_props[0][1]])
    idx_dt = np.dtype(_PLY_TYPE_MAP[f_props[0][2]])
    tri_dt = np.dtype([("n", cnt_dt), ("v0", idx_dt), ("v1", idx_dt), ("v2", idx_dt)])
    file_size = p.stat().st_size
    if len(f_props) == 1 and f_offset + n_f * tri_dt.itemsize == file_size:
        f_mm = np.memmap(p, dtype=tri_dt, mode="r", offset=f_offset, shape=(n_f,))
        if np.all(f_mm["n"] == 3):
            faces = np.empty((n_f, 3), dtype=np.int32)
            faces[:, 0] = f_mm["v0"]
            faces[:, 1] = f_mm["v1"]
            faces[:, 2] = f_mm["v2"]
            del f_mm
            return verts, faces
        del f_mm

    faces_list: list[tuple[int, int, int]] = []
    with p.open("rb") as fh:
        fh.seek(f_offset)
        for _ in range(n_f):
            c = int(np.frombuffer(fh.read(cnt_dt.itemsize), dtype=cnt_dt)[0])
            idxs = np.frombuffer(fh.read(c * idx_dt.itemsize), dtype=idx_dt)
            for k in range(1, c - 1):
                faces_list.append((int(idxs[0]), int(idxs[k]), int(idxs[k + 1])))
    return verts, np.asarray(faces_list, dtype=np.int32)


def parse_nvm_cameras(nvm_path: Path | str) -> list[dict[str, Any]]:
    """Parse NVM_V3 camera entries in exact `texrecon` view-index order (`0..N-1`)."""
    p = Path(nvm_path)
    cams: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip()
        if not header.startswith("NVM_V3"):
            raise ValueError(f"Unexpected NVM header in {p}: {header!r}")
        line = fh.readline().strip()
        while line == "":
            line = fh.readline().strip()
        n = int(line.split()[0])
        for _ in range(n):
            parts = fh.readline().split()
            if len(parts) < 9:
                continue
            rel = parts[0]
            focal = float(parts[1])
            qw, qx, qy, qz = map(float, parts[2:6])
            C = np.array([float(parts[6]), float(parts[7]), float(parts[8])], dtype=np.float64)
            R_w2c = np.array(
                [
                    [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
                    [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
                    [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
                ],
                dtype=np.float64,
            )
            cams.append({"rel_path": rel, "focal": focal, "R_w2c": R_w2c, "C": C})
    return cams


def write_spt_file(
    out_spt: Path | str,
    *,
    n_faces: int,
    n_views: int,
    face_ids: np.ndarray,
    view_ids: np.ndarray,
    costs: np.ndarray,
) -> dict[str, Any]:
    """Write a canonically sorted `mvs-texturing` `SPT 0.2` binary sparse data-cost file."""
    out_path = Path(out_spt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fids = np.asarray(face_ids, dtype=np.uint32).ravel()
    vids = np.asarray(view_ids, dtype=np.uint16).ravel()
    vals = np.asarray(costs, dtype=np.float32).ravel()
    if not (len(fids) == len(vids) == len(vals)):
        raise ValueError("face_ids, view_ids, and costs must have equal length")

    if len(fids) > 1:
        sort_key = (fids.astype(np.uint64) << np.uint64(16)) | vids.astype(np.uint64)
        perm = np.argsort(sort_key)
        fids = fids[perm]
        vids = vids[perm]
        vals = vals[perm]

    rec = np.empty(len(fids), dtype=SPT_RECORD_DTYPE)
    rec["col"] = fids
    rec["row"] = vids
    rec["val"] = vals

    hdr = f"SPT 0.2 {int(n_faces)} {int(n_views)} {len(rec)}\n".encode("ascii")
    with out_path.open("wb") as fp:
        fp.write(hdr)
        rec.tofile(fp)
    size_bytes = int(out_path.stat().st_size)
    return {
        "path": str(out_path),
        "n_faces": int(n_faces),
        "n_views": int(n_views),
        "nnz": int(len(rec)),
        "size_bytes": size_bytes,
    }


def read_spt_file(spt_path: Path | str) -> dict[str, Any]:
    """Read an `SPT 0.2` binary sparse data-cost file into a structured dictionary."""
    p = Path(spt_path)
    with p.open("rb") as fp:
        hdr = fp.readline().decode("ascii").strip().split()
        if len(hdr) != 5 or hdr[0] != "SPT":
            raise ValueError(f"Invalid SPT header in {p}: {hdr!r}")
        version = hdr[1]
        n_faces = int(hdr[2])
        n_views = int(hdr[3])
        nnz = int(hdr[4])
        arr = np.fromfile(fp, dtype=SPT_RECORD_DTYPE)
    if len(arr) != nnz:
        raise ValueError(f"SPT nnz mismatch in {p}: header={nnz}, actual={len(arr)}")
    return {
        "version": version,
        "n_faces": n_faces,
        "n_views": n_views,
        "nnz": nnz,
        "face_ids": np.asarray(arr["col"], dtype=np.uint32),
        "view_ids": np.asarray(arr["row"], dtype=np.uint16),
        "costs": np.asarray(arr["val"], dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Exact 2D Curved Undistortion Valid-Pixel Mask & Distance Transform
# ---------------------------------------------------------------------------
def _analytical_brown_valid_mask(
    cameras_json_path: Path | str | None,
    width: int,
    height: int,
) -> np.ndarray | None:
    """Compute exact OpenSfM Brown->centered-pinhole valid-pixel mask from `cameras.json`."""
    if not cameras_json_path:
        return None
    p = Path(cameras_json_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data:
            return None
        cam = next(iter(data.values()))
        cw = int(cam.get("width", 0))
        ch = int(cam.get("height", 0))
        if cw != int(width) or ch != int(height):
            return None
        sc = float(max(cw, ch))
        fx = float(cam.get("focal_x", cam.get("focal", 0.0))) * sc
        fy = float(cam.get("focal_y", cam.get("focal", 0.0))) * sc
        if fx <= 1.0 or fy <= 1.0:
            return None
        cx = (cw - 1) * 0.5 + float(cam.get("c_x", 0.0)) * sc
        cy = (ch - 1) * 0.5 + float(cam.get("c_y", 0.0)) * sc
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.array(
            [
                float(cam.get("k1", 0.0)),
                float(cam.get("k2", 0.0)),
                float(cam.get("p1", 0.0)),
                float(cam.get("p2", 0.0)),
                float(cam.get("k3", 0.0)),
            ],
            dtype=np.float64,
        )
        K_new = np.array([[fx, 0.0, (cw - 1) * 0.5], [0.0, fy, (ch - 1) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K_new, (cw, ch), cv2.CV_32FC1)
        return (map1 >= 0.0) & (map1 <= float(cw - 1)) & (map2 >= 0.0) & (map2 <= float(ch - 1))
    except Exception:
        return None


def compute_undistort_valid_mask(
    img_paths: Sequence[Path | str],
    width: int,
    height: int,
    *,
    cameras_json: Path | str | None = None,
    erosion_px: int = 10,
    n_sample: int = 8,
    zero_thresh: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Detect exact 2D curved undistortion valid mask + Euclidean distance-to-border map.

    Intersects empirical non-zero pixel union (`im > zero_thresh` across up to `n_sample`
    sampled undistorted images) with the exact analytical Brown-to-pinhole remap mask
    when `cameras_json` is available, then zeroes the 1-px outer boundary and erodes by
    `erosion_px` using an elliptical structuring element to clear bilinear edge darkening.

    Returns `(eroded_valid_bool (H, W), dist_to_border_f32 (H, W), stats_dict)`.
    """
    W, H = int(width), int(height)
    emp_union: np.ndarray | None = None
    paths_list = [Path(p) for p in img_paths if Path(p).is_file()]
    n_used = 0
    if paths_list and int(n_sample) > 0:
        pick_idx = np.linspace(0, len(paths_list) - 1, min(int(n_sample), len(paths_list)), dtype=int)
        for idx in pick_idx:
            im = cv2.imread(str(paths_list[int(idx)]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if im.shape[1] != W or im.shape[0] != H:
                im = cv2.resize(im, (W, H), interpolation=cv2.INTER_NEAREST)
            nz = np.any(im > int(zero_thresh), axis=2)
            emp_union = nz if emp_union is None else (emp_union | nz)
            n_used += 1

    ana_mask = _analytical_brown_valid_mask(cameras_json, W, H)

    if emp_union is not None and ana_mask is not None:
        raw_valid = emp_union & ana_mask
        source = "empirical_and_analytical"
    elif emp_union is not None:
        raw_valid = emp_union
        source = "empirical_union"
    elif ana_mask is not None:
        raw_valid = ana_mask
        source = "analytical"
    else:
        raw_valid = np.ones((H, W), dtype=np.bool_)
        source = "full_frame_fallback"

    # Measure raw 4-edge black border widths (pure <2% valid and curved <99% valid)
    row_frac = raw_valid.mean(axis=1)
    col_frac = raw_valid.mean(axis=0)
    top_blk = int(np.argmax(row_frac > 0.02)) if np.any(row_frac > 0.02) else H
    bot_blk = int(np.argmax(row_frac[::-1] > 0.02)) if np.any(row_frac > 0.02) else H
    lft_blk = int(np.argmax(col_frac > 0.02)) if np.any(col_frac > 0.02) else W
    rgt_blk = int(np.argmax(col_frac[::-1] > 0.02)) if np.any(col_frac > 0.02) else W
    # Measure curved <99% margins strictly inside the non-black interior strip of the orthogonal axis
    # so a bottom bar never causes left/right col_frac to drop below 0.99!
    x_lo = min(W - 1, lft_blk + 8)
    x_hi = max(x_lo + 1, W - rgt_blk - 8)
    row_frac_in = raw_valid[:, x_lo:x_hi].mean(axis=1)
    top_99 = int(np.argmax(row_frac_in >= 0.99)) if np.any(row_frac_in >= 0.99) else top_blk
    bot_99 = int(np.argmax(row_frac_in[::-1] >= 0.99)) if np.any(row_frac_in >= 0.99) else bot_blk
    y_lo = min(H - 1, top_99 + 8)
    y_hi = max(y_lo + 1, H - bot_99 - 8)
    col_frac_in = raw_valid[y_lo:y_hi, :].mean(axis=0)
    lft_99 = int(np.argmax(col_frac_in >= 0.99)) if np.any(col_frac_in >= 0.99) else lft_blk
    rgt_99 = int(np.argmax(col_frac_in[::-1] >= 0.99)) if np.any(col_frac_in >= 0.99) else rgt_blk

    valid_u8 = raw_valid.astype(np.uint8) * 255
    valid_u8[0, :] = 0
    valid_u8[-1, :] = 0
    valid_u8[:, 0] = 0
    valid_u8[:, -1] = 0

    er_px = max(0, int(erosion_px))
    if er_px > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1))
        eroded_u8 = cv2.erode(valid_u8, ker)
    else:
        eroded_u8 = valid_u8

    eroded_bool = eroded_u8 > 0
    dist_f32 = cv2.distanceTransform(eroded_u8, cv2.DIST_L2, 3).astype(np.float32)
    leaked_black_px = int(np.count_nonzero(eroded_bool & (~raw_valid)))

    stats = {
        "source": source,
        "sampled_images": n_used,
        "erosion_px": er_px,
        "pure_black_tblr_px": [top_blk, bot_blk, lft_blk, rgt_blk],
        "curved_lt99_tblr_px": [top_99, bot_99, lft_99, rgt_99],
        "raw_black_pct": round(100.0 * float(1.0 - raw_valid.mean()), 3),
        "eroded_valid_pct": round(100.0 * float(eroded_bool.mean()), 3),
        "leaked_black_px": leaked_black_px,
    }
    return eroded_bool, dist_f32, stats


def check_vertices_in_valid_mask(
    u: np.ndarray,
    v: np.ndarray,
    valid_mask_2d: np.ndarray | None,
) -> np.ndarray:
    """Return boolean `(M,)` True iff all vertices of each face project inside `valid_mask_2d`."""
    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    if valid_mask_2d is None:
        return np.ones(u_arr.shape[0], dtype=np.bool_)
    H, W = valid_mask_2d.shape[:2]
    ui = np.floor(u_arr).astype(np.int32)
    vi = np.floor(v_arr).astype(np.int32)
    in_b = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui_c = np.clip(ui, 0, W - 1)
    vi_c = np.clip(vi, 0, H - 1)
    ok = in_b & valid_mask_2d[vi_c, ui_c]
    if ok.ndim == 1:
        return ok
    return np.all(ok, axis=1)


# ---------------------------------------------------------------------------
# Pure-NumPy Scoring, Soft-Fallback Masking & Photometric Consensus
# ---------------------------------------------------------------------------
def apply_propeller_soft_mask(
    u: np.ndarray,
    v: np.ndarray,
    width: int,
    height: int,
    *,
    prop_tl_x: float = 390.0,
    prop_tl_y: float = 345.0,
    prop_tr_x: float = 390.0,
    prop_tr_y: float = 345.0,
    bottom_margin: float = 22.0,
    valid_mask_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask `(M,)` marking faces with any vertex in TL/TR prop or invalid border.

    When `valid_mask_2d` is supplied, invalid undistortion border pixels are handled by
    `check_vertices_in_valid_mask` (hard exclusion) and also flagged here for compatibility.
    """
    sx = float(width) / 1920.0
    sy = float(height) / 1080.0
    tl_x = float(prop_tl_x) * sx
    tl_y = float(prop_tl_y) * sy
    tr_x = float(prop_tr_x) * sx
    tr_y = float(prop_tr_y) * sy
    bot_y = float(height) - float(bottom_margin) * sy

    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    in_tl = (u_arr <= tl_x) & (v_arr <= tl_y)
    in_tr = (u_arr >= (float(width) - tr_x)) & (v_arr <= tr_y)
    in_bot = v_arr >= bot_y if valid_mask_2d is None else np.zeros_like(in_tl)
    hit = in_tl | in_tr | in_bot
    if hit.ndim == 1:
        out = hit
    else:
        out = np.any(hit, axis=1)
    if valid_mask_2d is not None:
        out = out | (~check_vertices_in_valid_mask(u_arr, v_arr, valid_mask_2d))
    return out


def compute_oblique_gsd_quality(
    u: np.ndarray,
    v: np.ndarray,
    width: int,
    height: int,
    focal: float,
    cos_theta: np.ndarray,
    dist2: np.ndarray,
    *,
    gmag_vals: np.ndarray | None = None,
    angle_power: float = 1.40,
    vignette_strength: float = 0.10,
    sharpness_weight: float = 0.40,
    border_dist_vals: np.ndarray | None = None,
    border_ramp_px: float = 24.0,
    border_min_weight: float = 0.55,
    ray_depression_deg: np.ndarray | None = None,
) -> np.ndarray:
    """Compute oblique-camera exact GSD quality + 4-edge soft border feather + grazing downweight."""
    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    uc = np.mean(u_arr, axis=1) if u_arr.ndim == 2 else u_arr
    vc = np.mean(v_arr, axis=1) if v_arr.ndim == 2 else v_arr

    cx = np.float32(width * 0.5)
    cy = np.float32(height * 0.5)
    f32 = np.float32(focal)

    # Oblique-camera vignette on left/right/top; 4-edge interior feather is applied via border_dist_vals
    rx = np.abs(uc - cx) / max(1.0, float(cx))
    rtop = np.maximum(0.0, (cy - vc) / max(1.0, float(cy)))
    rn = np.maximum(rx, rtop)
    w_vig = 1.0 - np.float32(vignette_strength) * (rn * rn * rn * rn)

    cos_a = np.maximum(np.asarray(cos_theta, dtype=np.float32), 1e-6)
    d2 = np.maximum(np.asarray(dist2, dtype=np.float32), 1.0)
    q = ((f32 * f32) * np.power(cos_a, np.float32(angle_power)) / d2) * w_vig

    if border_dist_vals is not None and float(border_ramp_px) > 0.0:
        w_edge = np.clip(
            np.asarray(border_dist_vals, dtype=np.float32) / np.float32(border_ramp_px),
            np.float32(border_min_weight),
            np.float32(1.0),
        )
        q = q * w_edge

    if ray_depression_deg is not None:
        # Downweight ultra-oblique far-horizon strips (<18 deg depression, e.g. Dvira 6.6-18 deg)
        w_depr = np.clip(
            (np.asarray(ray_depression_deg, dtype=np.float32) - np.float32(8.0)) / np.float32(10.0),
            np.float32(0.15),
            np.float32(1.0),
        )
        q = q * w_depr

    if gmag_vals is not None and sharpness_weight > 0.0:
        g_norm = np.clip(np.asarray(gmag_vals, dtype=np.float32) / 45.0, 0.0, 1.5)
        w_sharp = (1.0 - np.float32(sharpness_weight)) + np.float32(sharpness_weight) * g_norm
        q = q * w_sharp

    return np.maximum(q, 1e-12).astype(np.float32)


def photometric_consensus_filter(
    best_q: np.ndarray,
    best_v: np.ndarray,
    best_rgb: np.ndarray,
    *,
    outlier_sigma: float = 3.5,
    min_abs_rgb_thresh: float = 55.0,
    chunk_size: int = 250_000,
) -> tuple[int, int]:
    """Reject gross photometric outlier views (drifted cross-flight poses, residual prop blades).

    Modifies `best_q` and `best_v` in-place. Returns `(n_rejected_entries, n_faces_filtered)`.
    """
    n_faces, _ = best_v.shape
    n_rej = 0
    n_faces_filt = 0

    for start in range(0, n_faces, chunk_size):
        end = min(n_faces, start + chunk_size)
        v_ch = best_v[start:end]
        q_ch = best_q[start:end]
        rgb_ch = best_rgb[start:end].astype(np.float32)

        valid = (v_ch >= 0) & (q_ch > 0.0)
        cnt = np.sum(valid, axis=1)
        elig = np.flatnonzero(cnt >= 3)
        if len(elig) == 0:
            continue

        v_e = v_ch[elig]
        q_e = q_ch[elig]
        rgb_e = rgb_ch[elig]
        val_e = valid[elig]

        rgb_nan = np.where(val_e[:, :, None], rgb_e, np.nan)
        med = np.nanmedian(rgb_nan, axis=1)
        diff = rgb_nan - med[:, None, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2))

        mad = np.nanmedian(dist, axis=1)
        sigma = np.maximum(16.0, 1.4826 * mad)
        thresh = np.maximum(float(min_abs_rgb_thresh), np.minimum(110.0, float(outlier_sigma) * sigma))

        bad = val_e & (dist > thresh[:, None])
        all_bad = np.sum(val_e & (~bad), axis=1) == 0
        if np.any(all_bad):
            ab_idx = np.flatnonzero(all_bad)
            dist_fill = np.where(val_e[ab_idx], dist[ab_idx], 1e9)
            best_med_slot = np.argmin(dist_fill, axis=1)
            bad[ab_idx, best_med_slot] = False

        if np.any(bad):
            n_rej += int(np.sum(bad))
            n_faces_filt += int(np.sum(np.any(bad, axis=1)))
            v_e[bad] = -1
            q_e[bad] = 0.0

        v_ch[elig] = v_e
        q_ch[elig] = q_e

    return n_rej, n_faces_filt


def normalize_potts_costs(
    best_q: np.ndarray,
    best_v: np.ndarray,
    fb_q: np.ndarray,
    fb_v: np.ndarray,
    *,
    min_ratio: float = 0.50,
    min_keep_views: int = 2,
    cost_scale: float = 0.90,
    cost_gamma: float = 1.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Normalize per-face top-K qualities into SPT arrays with soft-fallback for masked-only faces.

    Returns `(face_ids, view_ids, costs, counts_dict)`.
    """
    n_faces, K_top = best_q.shape
    order = np.argsort(-best_q, axis=1)
    rows_idx = np.arange(n_faces)[:, None]
    bq = best_q[rows_idx, order]
    bv = best_v[rows_idx, order]

    q_max = bq[:, 0]
    has_unm = q_max > 0.0

    ratios = np.zeros_like(bq, dtype=np.float32)
    ratios[has_unm] = bq[has_unm] / q_max[has_unm, None]
    rank_idx = np.broadcast_to(np.arange(K_top)[None, :], (n_faces, K_top))
    keep_unm = (bv >= 0) & (bq > 0.0) & ((rank_idx < int(min_keep_views)) | (ratios >= float(min_ratio)))

    r_norm = np.clip((ratios - float(min_ratio)) / max(1e-4, 1.0 - float(min_ratio)), 0.0, 1.0)
    costs_unm = np.clip(
        float(cost_scale) * (1.0 - np.power(r_norm, float(cost_gamma))),
        0.0,
        0.95,
    ).astype(np.float32)

    u_fids, u_slots = np.nonzero(keep_unm)
    u_views = bv[u_fids, u_slots].astype(np.uint16)
    u_costs = costs_unm[u_fids, u_slots].astype(np.float32)
    u_fids = u_fids.astype(np.uint32)

    # Soft-fallback: only emit masked views for faces with ZERO unmasked views
    fb_faces = np.flatnonzero((~has_unm) & (np.max(fb_q, axis=1) > 0.0))
    if len(fb_faces) > 0:
        fb_q_sub = fb_q[fb_faces]
        fb_v_sub = fb_v[fb_faces]
        fb_ord = np.argsort(-fb_q_sub, axis=1)
        rr = np.arange(len(fb_faces))[:, None]
        fb_q_sub = fb_q_sub[rr, fb_ord]
        fb_v_sub = fb_v_sub[rr, fb_ord]
        fb_qmax = np.maximum(fb_q_sub[:, 0:1], 1e-12)
        fb_ratio = fb_q_sub / fb_qmax
        fb_keep = (fb_v_sub >= 0) & (fb_q_sub > 0.0)
        ff_local, ff_slot = np.nonzero(fb_keep)
        m_fids = fb_faces[ff_local].astype(np.uint32)
        m_views = fb_v_sub[ff_local, ff_slot].astype(np.uint16)
        m_costs = (0.985 + 0.010 * (1.0 - fb_ratio[ff_local, ff_slot])).astype(np.float32)
    else:
        m_fids = np.empty(0, dtype=np.uint32)
        m_views = np.empty(0, dtype=np.uint16)
        m_costs = np.empty(0, dtype=np.float32)

    all_fids = np.concatenate([u_fids, m_fids])
    all_views = np.concatenate([u_views, m_views])
    all_costs = np.concatenate([u_costs, m_costs])
    n_unm = int(np.sum(has_unm))
    n_fb = int(len(fb_faces))
    counts = {
        "covered_unmasked_faces": n_unm,
        "covered_fallback_faces": n_fb,
        "covered_total_faces": n_unm + n_fb,
    }
    return all_fids, all_views, all_costs, counts


def _update_topk_with_rgb(
    best_q: np.ndarray,
    best_v: np.ndarray,
    best_rgb: np.ndarray | None,
    fids: np.ndarray,
    q_vals: np.ndarray,
    rgb_vals: np.ndarray | None,
    view_id: int,
) -> None:
    if len(fids) == 0:
        return
    cur_q = best_q[fids]
    min_slot = np.argmin(cur_q, axis=1)
    min_val = cur_q[np.arange(len(fids)), min_slot]
    imp = q_vals > min_val
    if np.any(imp):
        fi_imp = fids[imp]
        sl_imp = min_slot[imp]
        best_q[fi_imp, sl_imp] = q_vals[imp]
        best_v[fi_imp, sl_imp] = view_id
        if best_rgb is not None and rgb_vals is not None:
            best_rgb[fi_imp, sl_imp] = rgb_vals[imp]


def _load_bgr_and_sharp_half(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        return None
    half = cv2.resize(im, (max(1, im.shape[1] // 2), max(1, im.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    gmag_s = cv2.blur(gmag, (7, 7))
    return half, gmag_s


def _project_and_score(
    fids: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    cents: np.ndarray,
    normals: np.ndarray,
    R_w2c: np.ndarray,
    C: np.ndarray,
    focal: float,
    W: int,
    H: int,
    img_pair: tuple[np.ndarray, np.ndarray] | None,
    *,
    cos_min: float,
    angle_power: float,
    sharpness_weight: float,
    margin: float,
    prop_tl_x: float,
    prop_tl_y: float,
    prop_tr_x: float,
    prop_tr_y: float,
    bottom_margin: float,
    vignette_strength: float,
    valid_mask_2d: np.ndarray | None = None,
    border_dist_2d: np.ndarray | None = None,
    border_ramp_px: float = 24.0,
    border_min_weight: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float32)
    empty_rgb = np.empty((0, 3), dtype=np.uint8) if img_pair is not None else None
    if len(fids) == 0:
        return empty_i, empty_f, empty_rgb, empty_i, empty_f

    R32 = R_w2c.astype(np.float32)
    C32 = C.astype(np.float32)
    cx = np.float32(W * 0.5)
    cy = np.float32(H * 0.5)
    f32 = np.float32(focal)

    vec = C32[None, :] - cents[fids]
    dist2 = np.sum(vec * vec, axis=1)
    ok_d = dist2 > 1.0
    if not np.any(ok_d):
        return empty_i, empty_f, empty_rgb, empty_i, empty_f

    fids = fids[ok_d]
    vec = vec[ok_d]
    dist2 = dist2[ok_d]
    inv_d = 1.0 / np.sqrt(dist2)
    cos_theta = np.sum(normals[fids] * vec, axis=1) * inv_d
    ok_a = cos_theta >= cos_min
    if not np.any(ok_a):
        return empty_i, empty_f, empty_rgb, empty_i, empty_f

    fids = fids[ok_a]
    vec = vec[ok_a]
    dist2 = dist2[ok_a]
    inv_d = inv_d[ok_a]
    cos_theta = cos_theta[ok_a]

    tri_idx = faces[fids]
    M = len(fids)
    pts = (verts[tri_idx] - C32[None, None, :]).reshape(M * 3, 3)
    cam = (pts @ R32.T).reshape(M, 3, 3)
    z = cam[:, :, 2]
    ok_z = np.all(z > 1.0, axis=1)
    if not np.any(ok_z):
        return empty_i, empty_f, empty_rgb, empty_i, empty_f

    fids = fids[ok_z]
    vec = vec[ok_z]
    dist2 = dist2[ok_z]
    inv_d = inv_d[ok_z]
    cos_theta = cos_theta[ok_z]
    cam = cam[ok_z]
    z = z[ok_z]

    inv_z = f32 / z
    u = cam[:, :, 0] * inv_z + cx
    v = cam[:, :, 1] * inv_z + cy

    ok_uv = (
        np.all(u >= margin, axis=1)
        & np.all(u <= (W - margin), axis=1)
        & np.all(v >= margin, axis=1)
        & np.all(v <= (H - margin), axis=1)
    )
    if valid_mask_2d is not None:
        # HARD-EXCLUDE any face touching undistortion black border (never enters even fallback!)
        ok_uv = ok_uv & check_vertices_in_valid_mask(u, v, valid_mask_2d)
    if not np.any(ok_uv):
        return empty_i, empty_f, empty_rgb, empty_i, empty_f

    fids = fids[ok_uv]
    vec = vec[ok_uv]
    dist2 = dist2[ok_uv]
    inv_d = inv_d[ok_uv]
    cos_theta = cos_theta[ok_uv]
    u = u[ok_uv]
    v = v[ok_uv]

    # Ray depression angle (deg above horizontal from surface to camera)
    depr_deg = np.degrees(np.arcsin(np.clip(vec[:, 2] * inv_d, -1.0, 1.0))).astype(np.float32)

    is_masked = apply_propeller_soft_mask(
        u,
        v,
        W,
        H,
        prop_tl_x=prop_tl_x,
        prop_tl_y=prop_tl_y,
        prop_tr_x=prop_tr_x,
        prop_tr_y=prop_tr_y,
        bottom_margin=bottom_margin,
        valid_mask_2d=valid_mask_2d,
    )
    unm = ~is_masked

    bdist_unm = None
    bdist_msk = None
    if border_dist_2d is not None:
        uc_all = np.clip(np.mean(u, axis=1).astype(np.int32), 0, W - 1)
        vc_all = np.clip(np.mean(v, axis=1).astype(np.int32), 0, H - 1)
        bdist_all = border_dist_2d[vc_all, uc_all]
        bdist_unm = bdist_all[unm]
        bdist_msk = bdist_all[is_masked]

    if img_pair is not None:
        img_half, gmag_half = img_pair
        hh, hw = img_half.shape[:2]
        uc_unm = np.mean(u[unm], axis=1)
        vc_unm = np.mean(v[unm], axis=1)
        ui = np.clip((uc_unm * 0.5).astype(np.int32), 0, hw - 1)
        vi = np.clip((vc_unm * 0.5).astype(np.int32), 0, hh - 1)
        unm_rgb = img_half[vi, ui]
        g_vals = gmag_half[vi, ui] if sharpness_weight > 0.0 else None
    else:
        unm_rgb = None
        g_vals = None

    q_unm = compute_oblique_gsd_quality(
        u[unm],
        v[unm],
        W,
        H,
        focal,
        cos_theta[unm],
        dist2[unm],
        gmag_vals=g_vals,
        angle_power=angle_power,
        vignette_strength=vignette_strength,
        sharpness_weight=sharpness_weight,
        border_dist_vals=bdist_unm,
        border_ramp_px=border_ramp_px,
        border_min_weight=border_min_weight,
        ray_depression_deg=depr_deg[unm],
    )
    q_msk = compute_oblique_gsd_quality(
        u[is_masked],
        v[is_masked],
        W,
        H,
        focal,
        cos_theta[is_masked],
        dist2[is_masked],
        gmag_vals=None,
        angle_power=angle_power,
        vignette_strength=vignette_strength,
        sharpness_weight=0.0,
        border_dist_vals=bdist_msk,
        border_ramp_px=border_ramp_px,
        border_min_weight=border_min_weight,
        ray_depression_deg=depr_deg[is_masked],
    )
    return fids[unm], q_unm, unm_rgb, fids[is_masked], q_msk


def pass3_zero_hit_rescue_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    cents: np.ndarray,
    normals: np.ndarray,
    valid_face: np.ndarray,
    cams: Sequence[dict[str, Any]],
    W: int,
    H: int,
    best_q: np.ndarray,
    best_v: np.ndarray,
    fb_q: np.ndarray,
    fb_v: np.ndarray,
    *,
    render_depth_fn: Callable[[int, dict[str, Any]], np.ndarray],
    max_angle_deg: float = 88.5,
    border_margin: float = 1.0,
    min_nz: float = 0.05,
    far: float = 2500.0,
    max_depth_tol_m: float = 3.5,
    angle_power: float = 1.40,
    vignette_strength: float = 0.10,
    prop_tl_x: float = 390.0,
    prop_tl_y: float = 345.0,
    prop_tr_x: float = 390.0,
    prop_tr_y: float = 345.0,
    bottom_margin: float = 22.0,
    valid_mask_2d: np.ndarray | None = None,
    border_dist_2d: np.ndarray | None = None,
    border_ramp_px: float = 24.0,
    border_min_weight: float = 0.55,
) -> dict[str, int]:
    """Pass-3 zero-hit rescue strictly for upward faces (`nz > min_nz`) with 0 Pass-1/2 views.

    Zero-regression invariant: faces with `>= 1` candidate view in `best_q` or `fb_q` are
    NEVER modified. Only remaining zero-hit upward faces are tested against a relaxed frustum
    (`border_margin=1 px`, `max_angle_deg=88.5 deg`, grazing-slope-aware Z-buffer occlusion
    tolerance, and propeller/bottom soft-fallback at `~0.99` cost via `fb_q`/`fb_v`).
    """
    has_any = (np.max(best_q, axis=1) > 0.0) | (np.max(fb_q, axis=1) > 0.0)
    p3_fids = np.flatnonzero(valid_face & (~has_any) & (normals[:, 2] > float(min_nz))).astype(np.int32)
    n_elig = int(len(p3_fids))
    if n_elig == 0 or len(cams) == 0:
        return {
            "eligible_unseen_upward": n_elig,
            "rescued_unmasked": 0,
            "rescued_fallback": 0,
            "rescued_total": 0,
            "views_rendered": 0,
        }

    p3_cents = cents[p3_fids]
    p3_normals = normals[p3_fids]
    K_top = best_q.shape[1]
    K_fb = fb_q.shape[1]
    p3_unm_q = np.zeros((n_elig, K_top), dtype=np.float32)
    p3_unm_v = np.full((n_elig, K_top), -1, dtype=np.int32)
    p3_fb_q = np.zeros((n_elig, K_fb), dtype=np.float32)
    p3_fb_v = np.full((n_elig, K_fb), -1, dtype=np.int32)

    cos_min_p3 = np.float32(math.cos(math.radians(float(max_angle_deg))))
    b_margin = np.float32(border_margin)
    cx = np.float32(W * 0.5)
    cy = np.float32(H * 0.5)
    far32 = np.float32(far)
    max_tol32 = np.float32(max_depth_tol_m)
    n_views_rendered = 0

    for vi, cam in enumerate(cams):
        focal = float(cam["focal"])
        f32 = np.float32(focal)
        C32 = np.asarray(cam["C"], dtype=np.float32)
        R32 = np.asarray(cam["R_w2c"], dtype=np.float32)

        # 1. Centroid depth & relaxed border frustum pre-filter
        rel = p3_cents - C32[None, :]
        cam_c = rel @ R32.T
        zc = cam_c[:, 2]
        ok_z = (zc > np.float32(1.0)) & (zc < far32)
        if not np.any(ok_z):
            continue
        idx1 = np.flatnonzero(ok_z)
        inv_z = f32 / zc[idx1]
        uc = cam_c[idx1, 0] * inv_z + cx
        vc = cam_c[idx1, 1] * inv_z + cy
        ok_cuv = (
            (uc >= b_margin)
            & (uc <= (np.float32(W) - b_margin))
            & (vc >= b_margin)
            & (vc <= (np.float32(H) - b_margin))
        )
        if not np.any(ok_cuv):
            continue
        idx2 = idx1[ok_cuv]
        uc2 = uc[ok_cuv]
        vc2 = vc[ok_cuv]
        zc2 = zc[idx2]

        # 2. Grazing incidence filter (up to max_angle_deg = 88.5 deg)
        vec = -rel[idx2]
        d2 = np.sum(vec * vec, axis=1)
        ok_d = d2 > np.float32(1.0)
        if not np.any(ok_d):
            continue
        idx2 = idx2[ok_d]
        uc2 = uc2[ok_d]
        vc2 = vc2[ok_d]
        zc2 = zc2[ok_d]
        vec = vec[ok_d]
        d2 = d2[ok_d]

        cos_t = np.sum(p3_normals[idx2] * vec, axis=1) / np.sqrt(d2)
        ok_a = cos_t >= cos_min_p3
        if not np.any(ok_a):
            continue
        idx3 = idx2[ok_a]
        uc3 = uc2[ok_a]
        vc3 = vc2[ok_a]
        zc3 = zc2[ok_a]
        d2_3 = d2[ok_a]
        cos3 = cos_t[ok_a]

        # 3. All-3-vertices depth & relaxed border check (keeps texrecon UV sampling in-bounds)
        tri_idx = faces[p3_fids[idx3]]
        M = len(idx3)
        pts = (verts[tri_idx] - C32[None, None, :]).reshape(M * 3, 3)
        cam_v = (pts @ R32.T).reshape(M, 3, 3)
        zv = cam_v[:, :, 2]
        ok_vz = np.all(zv > np.float32(1.0), axis=1)
        if not np.any(ok_vz):
            continue
        idx4 = idx3[ok_vz]
        uc4 = uc3[ok_vz]
        vc4 = vc3[ok_vz]
        zc4 = zc3[ok_vz]
        d2_4 = d2_3[ok_vz]
        cos4 = cos3[ok_vz]
        cam_v = cam_v[ok_vz]
        zv = zv[ok_vz]

        inv_zv = f32 / zv
        uv = cam_v[:, :, 0] * inv_zv + cx
        vv = cam_v[:, :, 1] * inv_zv + cy
        ok_vuv = (
            np.all(uv >= b_margin, axis=1)
            & np.all(uv <= (np.float32(W) - b_margin), axis=1)
            & np.all(vv >= b_margin, axis=1)
            & np.all(vv <= (np.float32(H) - b_margin), axis=1)
        )
        if valid_mask_2d is not None:
            ok_vuv = ok_vuv & check_vertices_in_valid_mask(uv, vv, valid_mask_2d)
        if not np.any(ok_vuv):
            continue
        idx5 = idx4[ok_vuv]
        uc5 = uc4[ok_vuv]
        vc5 = vc4[ok_vuv]
        zc5 = zc4[ok_vuv]
        d2_5 = d2_4[ok_vuv]
        cos5 = cos4[ok_vuv]
        uv5 = uv[ok_vuv]
        vv5 = vv[ok_vuv]

        # 4. Z-buffer occlusion check (exact floor pixel center + grazing-slope tolerance)
        dep_img = render_depth_fn(vi, cam)
        n_views_rendered += 1
        ui = np.clip(np.floor(uc5).astype(np.int32), 0, W - 1)
        vi_px = np.clip(np.floor(vc5).astype(np.int32), 0, H - 1)
        z_buf = dep_img[vi_px, ui]

        sin5 = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - cos5 * cos5))
        slope_tol = (
            np.float32(0.75)
            * (zc5 / np.float32(max(1.0, focal)))
            * (sin5 / np.maximum(cos5, np.float32(0.04)))
        )
        base_tol = np.maximum(np.float32(0.35), np.float32(0.005) * zc5)
        tol = np.minimum(max_tol32, base_tol + slope_tol)
        vis_ok = (z_buf <= np.float32(0.0)) | (zc5 <= (z_buf + tol))
        if not np.any(vis_ok):
            continue

        idx_ok = idx5[vis_ok]
        uv_ok = uv5[vis_ok]
        vv_ok = vv5[vis_ok]
        cos_ok = cos5[vis_ok]
        d2_ok = d2_5[vis_ok]

        # 5. Soft-mask split: prefer unmasked views; allow prop corners only as ~0.99 fallback
        is_masked = apply_propeller_soft_mask(
            uv_ok,
            vv_ok,
            W,
            H,
            prop_tl_x=prop_tl_x,
            prop_tl_y=prop_tl_y,
            prop_tr_x=prop_tr_x,
            prop_tr_y=prop_tr_y,
            bottom_margin=bottom_margin,
            valid_mask_2d=valid_mask_2d,
        )
        bdist_ok = None
        if border_dist_2d is not None:
            uc_o = np.clip(np.mean(uv_ok, axis=1).astype(np.int32), 0, W - 1)
            vc_o = np.clip(np.mean(vv_ok, axis=1).astype(np.int32), 0, H - 1)
            bdist_ok = border_dist_2d[vc_o, uc_o]
        unm = ~is_masked
        if np.any(unm):
            q_unm = compute_oblique_gsd_quality(
                uv_ok[unm],
                vv_ok[unm],
                W,
                H,
                focal,
                cos_ok[unm],
                d2_ok[unm],
                gmag_vals=None,
                angle_power=angle_power,
                vignette_strength=vignette_strength,
                sharpness_weight=0.0,
                border_dist_vals=bdist_ok[unm] if bdist_ok is not None else None,
                border_ramp_px=border_ramp_px,
                border_min_weight=border_min_weight,
            )
            _update_topk_with_rgb(p3_unm_q, p3_unm_v, None, idx_ok[unm], q_unm, None, vi)
        if np.any(is_masked):
            q_msk = compute_oblique_gsd_quality(
                uv_ok[is_masked],
                vv_ok[is_masked],
                W,
                H,
                focal,
                cos_ok[is_masked],
                d2_ok[is_masked],
                gmag_vals=None,
                angle_power=angle_power,
                vignette_strength=vignette_strength,
                sharpness_weight=0.0,
                border_dist_vals=bdist_ok[is_masked] if bdist_ok is not None else None,
                border_ramp_px=border_ramp_px,
                border_min_weight=border_min_weight,
            )
            _update_topk_with_rgb(p3_fb_q, p3_fb_v, None, idx_ok[is_masked], q_msk, None, vi)

    res_unm_mask = np.max(p3_unm_q, axis=1) > 0.0
    res_fb_mask = (~res_unm_mask) & (np.max(p3_fb_q, axis=1) > 0.0)
    if np.any(res_unm_mask):
        u_fids = p3_fids[res_unm_mask]
        best_q[u_fids] = p3_unm_q[res_unm_mask]
        best_v[u_fids] = p3_unm_v[res_unm_mask]
    if np.any(res_fb_mask):
        f_fids = p3_fids[res_fb_mask]
        fb_q[f_fids] = p3_fb_q[res_fb_mask]
        fb_v[f_fids] = p3_fb_v[res_fb_mask]

    n_res_unm = int(np.sum(res_unm_mask))
    n_res_fb = int(np.sum(res_fb_mask))
    return {
        "eligible_unseen_upward": n_elig,
        "rescued_unmasked": n_res_unm,
        "rescued_fallback": n_res_fb,
        "rescued_total": n_res_unm + n_res_fb,
        "views_rendered": n_views_rendered,
    }


def pass4_neighbor_label_rescue(
    verts: np.ndarray,
    faces: np.ndarray,
    valid_face: np.ndarray,
    cams: list[dict[str, Any]],
    W: int,
    H: int,
    best_q: np.ndarray,
    best_v: np.ndarray,
    fb_q: np.ndarray,
    fb_v: np.ndarray,
    *,
    valid_mask_2d: np.ndarray | None = None,
    max_waves: int = 8,
    fallback_weight: float = 1e-4,
    border_margin: float = 2.0,
) -> dict[str, int]:
    """Pass-4 graph-propagated fallback for occluded zero-view faces (e.g. ultra-oblique canopy valleys).

    Propagates top-1 valid neighbor view labels across shared mesh edges in BFS waves,
    strictly verifying that all 3 face vertices project in front of the camera (`z > 1.0`)
    and inside `valid_mask_2d` (zero black-border leakage). Writes strictly to `fb_q`/`fb_v`
    with tiny weight `fallback_weight` so directly visible Pass 1-3 views are never overridden.
    """
    n_faces = len(faces)
    has_unm = np.max(best_q, axis=1) > 0.0
    has_fb = np.max(fb_q, axis=1) > 0.0
    has_any = has_unm | has_fb
    zero_mask = valid_face & (~has_any)
    n_zero_initial = int(np.sum(zero_mask))
    if n_zero_initial == 0 or n_faces == 0:
        return {"zero_view_initial": n_zero_initial, "rescued_pass4": 0, "waves_run": 0}

    # Build top-1 seed view per covered face
    top_v = np.full(n_faces, -1, dtype=np.int32)
    top_q = np.zeros(n_faces, dtype=np.float32)
    if np.any(has_unm):
        idx_u = np.flatnonzero(has_unm)
        best_col = np.argmax(best_q[idx_u], axis=1)
        top_v[idx_u] = best_v[idx_u, best_col]
        top_q[idx_u] = best_q[idx_u, best_col]
    fb_only = (~has_unm) & has_fb
    if np.any(fb_only):
        idx_f = np.flatnonzero(fb_only)
        best_col = np.argmax(fb_q[idx_f], axis=1)
        top_v[idx_f] = fb_v[idx_f, best_col]
        top_q[idx_f] = fb_q[idx_f, best_col]

    # Build fast vectorized face adjacency ONLY for edges touching zero-view faces or their BFS neighborhood
    n_verts = len(verts)
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    all_e = np.vstack([e0, e1, e2])
    a = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    b = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = a * np.int64(n_verts) + b
    fids_e = np.tile(np.arange(n_faces, dtype=np.int32), 3)

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = fids_e[order]
    same = ks[:-1] == ks[1:]
    fa = fs[:-1][same]
    fb_adj = fs[1:][same]

    # Symmetrize adjacency into CSR arrays (src -> dst)
    src = np.concatenate([fa, fb_adj])
    dst = np.concatenate([fb_adj, fa])

    cx = np.float32(W * 0.5)
    cy = np.float32(H * 0.5)
    b_m = np.float32(border_margin)
    rescued_total = 0
    waves_run = 0

    for _wave in range(int(max_waves)):
        # Edges where src is currently zero-view and dst has a known view
        cand_e = zero_mask[src] & (top_v[dst] >= 0)
        if not np.any(cand_e):
            break
        waves_run += 1
        c_fids = src[cand_e]
        c_views = top_v[dst[cand_e]]
        c_qs = top_q[dst[cand_e]]

        # Deduplicate (face, view) pairs keeping highest neighbor quality
        pair_key = c_fids.astype(np.int64) * np.int64(max(1, len(cams))) + c_views.astype(np.int64)
        p_ord = np.argsort(pair_key, kind="mergesort")
        c_fids = c_fids[p_ord]
        c_views = c_views[p_ord]
        c_qs = c_qs[p_ord]
        pk_s = pair_key[p_ord]
        uniq = np.ones(len(pk_s), dtype=np.bool_)
        uniq[1:] = pk_s[1:] != pk_s[:-1]
        c_fids = c_fids[uniq]
        c_views = c_views[uniq]
        c_qs = c_qs[uniq]

        # Group by candidate view and batch-verify strict in-bounds + valid_mask_2d projection
        v_ord = np.argsort(c_views, kind="mergesort")
        c_fids = c_fids[v_ord]
        c_views = c_views[v_ord]
        c_qs = c_qs[v_ord]
        uniq_v, v_starts, v_counts = np.unique(c_views, return_index=True, return_counts=True)

        wave_best_v: dict[int, tuple[int, float]] = {}
        for vi, st, cnt in zip(uniq_v.tolist(), v_starts.tolist(), v_counts.tolist()):
            f_sub = c_fids[st : st + cnt]
            q_sub = c_qs[st : st + cnt]
            cam = cams[vi]
            R32 = cam["R_w2c"].astype(np.float32)
            C32 = cam["C"].astype(np.float32)
            f32 = np.float32(cam["focal"])

            tri_idx = faces[f_sub]
            M = len(f_sub)
            pts = (verts[tri_idx] - C32[None, None, :]).reshape(M * 3, 3)
            cam_v = (pts @ R32.T).reshape(M, 3, 3)
            zv = cam_v[:, :, 2]
            ok = np.all(zv > np.float32(1.0), axis=1)
            if not np.any(ok):
                continue
            f_sub = f_sub[ok]
            q_sub = q_sub[ok]
            cam_v = cam_v[ok]
            zv = zv[ok]

            inv_zv = f32 / zv
            uv = cam_v[:, :, 0] * inv_zv + cx
            vv = cam_v[:, :, 1] * inv_zv + cy
            ok_uv = (
                np.all(uv >= b_m, axis=1)
                & np.all(uv <= (np.float32(W) - b_m), axis=1)
                & np.all(vv >= b_m, axis=1)
                & np.all(vv <= (np.float32(H) - b_m), axis=1)
            )
            if valid_mask_2d is not None:
                ok_uv = ok_uv & check_vertices_in_valid_mask(uv, vv, valid_mask_2d)
            if not np.any(ok_uv):
                continue

            for fid_i, qi in zip(f_sub[ok_uv].tolist(), q_sub[ok_uv].tolist()):
                prev = wave_best_v.get(fid_i)
                if prev is None or qi > prev[1]:
                    wave_best_v[fid_i] = (vi, qi)

        if not wave_best_v:
            break
        w_fids = np.array(list(wave_best_v.keys()), dtype=np.int32)
        w_vs = np.array([wave_best_v[int(f)][0] for f in w_fids], dtype=np.int32)
        w_qs = np.array([max(1e-8, wave_best_v[int(f)][1] * float(fallback_weight)) for f in w_fids], dtype=np.float32)

        fb_q[w_fids, 0] = w_qs
        fb_v[w_fids, 0] = w_vs
        top_v[w_fids] = w_vs
        top_q[w_fids] = w_qs
        zero_mask[w_fids] = False
        rescued_total += len(w_fids)

    return {
        "zero_view_initial": n_zero_initial,
        "rescued_pass4": rescued_total,
        "waves_run": waves_run,
    }


# ---------------------------------------------------------------------------
# GPU ModernGL Worker (runs inside scene-recon-render container)
# ---------------------------------------------------------------------------
def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    import moderngl

    t0 = time.monotonic()
    mesh_path = Path(args.mesh).resolve()
    nvm_path = Path(args.nvm).resolve()
    out_spt = Path(args.out_spt).resolve()
    out_spt.parent.mkdir(parents=True, exist_ok=True)

    print(f"[datacost] Loading mesh {mesh_path}...", flush=True)
    verts, faces = read_ply_mesh(mesh_path)
    n_verts = len(verts)
    n_faces = len(faces)
    print(f"[datacost] Mesh: {n_verts:,} verts, {n_faces:,} faces", flush=True)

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
    print(f"[datacost] NVM: {n_views:,} views at {W}x{H} (focal med={np.median([c['focal'] for c in cams]):.1f})", flush=True)

    # Auto-detect exact 2D curved undistortion valid mask + distance-to-border map across all 4 edges
    cam_json_cand = next(
        (
            p
            for p in [
                undist_dir.parent.parent / "cameras.json",
                undist_dir.parent.parent / "odm_input" / "cameras.json",
                undist_dir.parent / "camera_models.json",
                undist_dir.parent.parent.parent / "cameras.json",
            ]
            if p.is_file()
        ),
        None,
    )
    img_paths_all = [undist_dir / c["rel_path"] for c in cams]
    valid_mask_2d, border_dist_2d, border_mask_stats = compute_undistort_valid_mask(
        img_paths_all,
        W,
        H,
        cameras_json=cam_json_cand,
        erosion_px=int(getattr(args, "undistort_erosion_px", 10)),
        n_sample=8,
    )
    print(
        f"[datacost] Undistort 2D valid mask ({border_mask_stats['source']}, erosion={border_mask_stats['erosion_px']}px): "
        f"pure-blk T/B/L/R={border_mask_stats['pure_black_tblr_px']} | "
        f"curved<99% T/B/L/R={border_mask_stats['curved_lt99_tblr_px']} | "
        f"valid={border_mask_stats['eroded_valid_pct']}%",
        flush=True,
    )

    ctx = moderngl.create_standalone_context(backend="egl", require=330)
    print(f"[datacost] GPU: {ctx.info['GL_RENDERER']}", flush=True)

    prog = ctx.program(
        vertex_shader="""#version 330 core
            uniform mat4 view;
            uniform mat4 projection;
            in vec3 position;
            out float v_zcam;
            void main() {
                vec4 cam_p = view * vec4(position, 1.0);
                v_zcam = cam_p.z;
                gl_Position = projection * cam_p;
            }
        """,
        fragment_shader="""#version 330 core
            in float v_zcam;
            layout(location = 0) out uint out_face_id;
            layout(location = 1) out float out_depth;
            void main() {
                out_face_id = uint(gl_PrimitiveID + 1);
                out_depth = v_zcam;
            }
        """,
    )

    vbo = ctx.buffer(verts.astype(np.float32).tobytes())
    ibo = ctx.buffer(faces.astype(np.uint32).tobytes())
    vao = ctx.vertex_array(prog, [(vbo, "3f", "position")], index_buffer=ibo, index_element_size=4)

    fid_tex = ctx.texture((W, H), 1, dtype="u4")
    dep_tex = ctx.texture((W, H), 1, dtype="f4")
    dep_rb = ctx.depth_renderbuffer((W, H))
    fbo = ctx.framebuffer([fid_tex, dep_tex], dep_rb)

    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.CULL_FACE)
    ctx.viewport = (0, 0, W, H)

    K_top = int(args.top_k)
    K_fb = 4
    use_img = (args.photo_outlier_sigma > 0.0) or (args.sharpness_weight > 0.0)
    best_q = np.zeros((n_faces, K_top), dtype=np.float32)
    best_v = np.full((n_faces, K_top), -1, dtype=np.int32)
    best_rgb = np.zeros((n_faces, K_top, 3), dtype=np.uint8) if args.photo_outlier_sigma > 0.0 else None
    fb_q = np.zeros((n_faces, K_fb), dtype=np.float32)
    fb_v = np.full((n_faces, K_fb), -1, dtype=np.int32)

    seen_buf = np.zeros(n_faces + 1, dtype=np.bool_)
    cos_min = float(math.cos(math.radians(args.max_angle_deg)))
    near, far = 1.0, 2500.0
    sanity_checked = False

    t_p1 = time.monotonic()
    prefetch = 6
    executor = ThreadPoolExecutor(max_workers=4) if use_img else None
    futures: dict[int, Any] = {}
    if executor is not None:
        for k in range(min(prefetch, n_views)):
            futures[k] = executor.submit(_load_bgr_and_sharp_half, undist_dir / cams[k]["rel_path"])

    try:
        for vi, cam in enumerate(cams):
            if executor is not None:
                nxt = vi + prefetch
                if nxt < n_views:
                    futures[nxt] = executor.submit(_load_bgr_and_sharp_half, undist_dir / cams[nxt]["rel_path"])
                img_pair = futures.pop(vi).result()
            else:
                img_pair = None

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

            fid_img = np.frombuffer(fid_tex.read(), dtype=np.uint32).reshape(H, W)[::-1]
            seen_buf[fid_img.ravel()] = True
            seen_buf[0] = False
            hit_fids = (np.flatnonzero(seen_buf) - 1).astype(np.int32)
            seen_buf[hit_fids + 1] = False
            if len(hit_fids) == 0:
                continue

            if not sanity_checked and len(hit_fids) > 100:
                sample_idx = np.linspace(0, len(hit_fids) - 1, min(64, len(hit_fids)), dtype=np.int32)
                sample_fids = hit_fids[sample_idx]
                matches = 0
                first_sample = (int(sample_fids[0]), 0, 0)
                for j, sf in enumerate(sample_fids):
                    pc = R_w2c @ (cents[sf].astype(np.float64) - C)
                    if pc[2] <= 0.0:
                        continue
                    su = int(round(focal * pc[0] / pc[2] + W * 0.5))
                    sv = int(round(focal * pc[1] / pc[2] + H * 0.5))
                    if j == 0:
                        first_sample = (int(sf), su, sv)
                    if 0 <= su < W and 0 <= sv < H:
                        patch = fid_img[max(0, sv - 2) : min(H, sv + 3), max(0, su - 2) : min(W, su + 3)]
                        if np.any(patch == (sf + 1)):
                            matches += 1
                match_frac = matches / float(len(sample_fids))
                match_ok = match_frac >= 0.75
                print(
                    f"[datacost] Projection sanity check (view {vi}, n={len(sample_fids)}, "
                    f"first face {first_sample[0]} @ ({first_sample[1]},{first_sample[2]})): "
                    f"matched={matches}/{len(sample_fids)} ({100.0 * match_frac:.1f}%) ok={match_ok}",
                    flush=True,
                )
                if not match_ok:
                    raise RuntimeError(
                        f"GPU Face-ID projection mismatch! ({matches}/{len(sample_fids)} matched)"
                    )
                sanity_checked = True

            unm_f, unm_q, unm_rgb, msk_f, msk_q = _project_and_score(
                hit_fids,
                verts,
                faces,
                cents,
                normals,
                R_w2c,
                C,
                focal,
                W,
                H,
                img_pair,
                cos_min=cos_min,
                angle_power=args.angle_power,
                sharpness_weight=args.sharpness_weight,
                margin=args.border_margin,
                prop_tl_x=args.prop_tl_x,
                prop_tl_y=args.prop_tl_y,
                prop_tr_x=args.prop_tr_x,
                prop_tr_y=args.prop_tr_y,
                bottom_margin=args.bottom_margin,
                vignette_strength=args.vignette_strength,
                valid_mask_2d=valid_mask_2d,
                border_dist_2d=border_dist_2d,
                border_ramp_px=float(getattr(args, "border_ramp_px", 24.0)),
                border_min_weight=float(getattr(args, "border_min_weight", 0.55)),
            )
            _update_topk_with_rgb(best_q, best_v, best_rgb, unm_f, unm_q, unm_rgb, vi)
            _update_topk_with_rgb(fb_q, fb_v, None, msk_f, msk_q, None, vi)

            if (vi + 1) % 300 == 0 or (vi + 1) == n_views:
                cov_unm = int(np.sum(np.max(best_q, axis=1) > 0))
                print(
                    f"  [Pass 1] {vi + 1}/{n_views} views ({time.monotonic() - t_p1:.1f}s) | "
                    f"unmasked covered: {cov_unm:,}/{n_faces:,} ({100.0 * cov_unm / n_faces:.2f}%)",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    # Pass 2: Sub-pixel face centroid Z-buffer rescue
    has_unm = np.max(best_q, axis=1) > 0
    has_fb = np.max(fb_q, axis=1) > 0
    miss_fids = np.flatnonzero(valid_face & (~has_unm) & (~has_fb)).astype(np.int32)
    rescued_unm = 0
    rescued_fb = 0

    if args.subpixel_rescue and len(miss_fids) > 0:
        t_p2 = time.monotonic()
        print(f"[datacost] Pass 2 sub-pixel rescue on {len(miss_fids):,} zero-hit faces...", flush=True)
        miss_cents = cents[miss_fids]
        miss_normals = normals[miss_fids]

        for vi, cam in enumerate(cams):
            focal = cam["focal"]
            R_w2c = cam["R_w2c"]
            C = cam["C"]
            C32 = C.astype(np.float32)
            R32 = R_w2c.astype(np.float32)

            rel = miss_cents - C32[None, :]
            cam_c = rel @ R32.T
            zc = cam_c[:, 2]
            ok = (zc > 1.0) & (zc < 1800.0)
            if not np.any(ok):
                continue
            idx1 = np.flatnonzero(ok)
            inv_z = np.float32(focal) / zc[idx1]
            uc = cam_c[idx1, 0] * inv_z + np.float32(W * 0.5)
            vc = cam_c[idx1, 1] * inv_z + np.float32(H * 0.5)
            ok2 = (
                (uc >= args.border_margin)
                & (uc <= (W - args.border_margin))
                & (vc >= args.border_margin)
                & (vc <= (H - args.border_margin))
            )
            if not np.any(ok2):
                continue
            idx2 = idx1[ok2]
            vec = -rel[idx2]
            d2 = np.sum(vec * vec, axis=1)
            cos_t = np.sum(miss_normals[idx2] * vec, axis=1) / np.sqrt(np.maximum(d2, 1e-6))
            ok3 = cos_t >= cos_min
            if not np.any(ok3):
                continue
            idx3 = idx2[ok3]
            cand_fids = miss_fids[idx3]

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
            view_m[:3, :3] = R32
            view_m[:3, 3] = (-R_w2c @ C).astype(np.float32)
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            prog["view"].write(view_m.T.tobytes())
            prog["projection"].write(P.T.tobytes())
            vao.render(moderngl.TRIANGLES)

            dep_img = np.frombuffer(dep_tex.read(), dtype=np.float32).reshape(H, W)[::-1]
            ui = np.clip(np.round(uc[ok2][ok3]).astype(np.int32), 0, W - 1)
            vi_px = np.clip(np.round(vc[ok2][ok3]).astype(np.int32), 0, H - 1)
            z_buf = dep_img[vi_px, ui]
            z_f = zc[idx3]
            tol = np.maximum(0.35, 0.005 * z_f)
            vis_ok = (z_buf > 0.0) & (z_f <= (z_buf + tol))
            if not np.any(vis_ok):
                continue

            vis_fids = cand_fids[vis_ok]
            img_pair = _load_bgr_and_sharp_half(undist_dir / cam["rel_path"]) if use_img else None
            unm_f, unm_q, unm_rgb, msk_f, msk_q = _project_and_score(
                vis_fids,
                verts,
                faces,
                cents,
                normals,
                R_w2c,
                C,
                focal,
                W,
                H,
                img_pair,
                cos_min=cos_min,
                angle_power=args.angle_power,
                sharpness_weight=args.sharpness_weight,
                margin=args.border_margin,
                prop_tl_x=args.prop_tl_x,
                prop_tl_y=args.prop_tl_y,
                prop_tr_x=args.prop_tr_x,
                prop_tr_y=args.prop_tr_y,
                bottom_margin=args.bottom_margin,
                vignette_strength=args.vignette_strength,
                valid_mask_2d=valid_mask_2d,
                border_dist_2d=border_dist_2d,
                border_ramp_px=float(getattr(args, "border_ramp_px", 24.0)),
                border_min_weight=float(getattr(args, "border_min_weight", 0.55)),
            )
            _update_topk_with_rgb(best_q, best_v, best_rgb, unm_f, unm_q, unm_rgb, vi)
            _update_topk_with_rgb(fb_q, fb_v, None, msk_f, msk_q, None, vi)

        new_unm = np.max(best_q, axis=1) > 0
        new_fb = np.max(fb_q, axis=1) > 0
        rescued_unm = int(np.sum(new_unm & (~has_unm)))
        rescued_fb = int(np.sum((~new_unm) & new_fb & (~has_fb)))
        print(
            f"[datacost] Pass 2 done in {time.monotonic() - t_p2:.1f}s | "
            f"rescued unmasked={rescued_unm:,}, fallback={rescued_fb:,}",
            flush=True,
        )

    # Gross photometric outlier consensus (runs on Pass 1 + Pass 2 unmasked views only)
    n_photo_rej = 0
    n_photo_faces = 0
    if args.photo_outlier_sigma > 0.0 and best_rgb is not None:
        t_ph = time.monotonic()
        n_photo_rej, n_photo_faces = photometric_consensus_filter(
            best_q,
            best_v,
            best_rgb,
            outlier_sigma=args.photo_outlier_sigma,
            min_abs_rgb_thresh=args.photo_min_rgb_thresh,
        )
        print(
            f"[datacost] Photometric consensus ({args.photo_outlier_sigma}s / min {args.photo_min_rgb_thresh} RGB) in "
            f"{time.monotonic() - t_ph:.1f}s: rejected {n_photo_rej:,} outlier view entries "
            f"across {n_photo_faces:,} faces",
            flush=True,
        )
        del best_rgb

    # Pass 3: Zero-hit rescue strictly for upward faces (nz > pass3_min_nz) with 0 Pass-1/2 views
    p3_stats = {
        "eligible_unseen_upward": 0,
        "rescued_unmasked": 0,
        "rescued_fallback": 0,
        "rescued_total": 0,
        "views_rendered": 0,
    }
    if args.pass3_zero_hit_rescue:
        t_p3 = time.monotonic()

        def _render_depth_pass3(_vi: int, cam: dict[str, Any]) -> np.ndarray:
            focal_c = cam["focal"]
            R_c = cam["R_w2c"]
            C_c = cam["C"]
            P_c = np.array(
                [
                    [2.0 * focal_c / W, 0.0, 0.0, 0.0],
                    [0.0, -2.0 * focal_c / H, 0.0, 0.0],
                    [0.0, 0.0, (far + near) / (far - near), -2.0 * far * near / (far - near)],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                dtype=np.float32,
            )
            vm_c = np.eye(4, dtype=np.float32)
            vm_c[:3, :3] = R_c.astype(np.float32)
            vm_c[:3, 3] = (-R_c @ C_c).astype(np.float32)
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            prog["view"].write(vm_c.T.tobytes())
            prog["projection"].write(P_c.T.tobytes())
            vao.render(moderngl.TRIANGLES)
            return np.frombuffer(dep_tex.read(), dtype=np.float32).reshape(H, W)[::-1]

        p3_stats = pass3_zero_hit_rescue_faces(
            verts,
            faces,
            cents,
            normals,
            valid_face,
            cams,
            W,
            H,
            best_q,
            best_v,
            fb_q,
            fb_v,
            render_depth_fn=_render_depth_pass3,
            max_angle_deg=args.pass3_max_angle_deg,
            border_margin=args.pass3_border_margin,
            min_nz=args.pass3_min_nz,
            far=far,
            angle_power=args.angle_power,
            vignette_strength=args.vignette_strength,
            prop_tl_x=args.prop_tl_x,
            prop_tl_y=args.prop_tl_y,
            prop_tr_x=args.prop_tr_x,
            prop_tr_y=args.prop_tr_y,
            bottom_margin=args.bottom_margin,
            valid_mask_2d=valid_mask_2d,
            border_dist_2d=border_dist_2d,
            border_ramp_px=float(getattr(args, "border_ramp_px", 24.0)),
            border_min_weight=float(getattr(args, "border_min_weight", 0.55)),
        )
        print(
            f"[datacost] Pass-3 zero-hit rescue: rescued {p3_stats['rescued_total']:,} / "
            f"{p3_stats['eligible_unseen_upward']:,} previously unseen upward faces "
            f"(unmasked={p3_stats['rescued_unmasked']:,}, fallback={p3_stats['rescued_fallback']:,}, "
            f"views={p3_stats['views_rendered']:,}) in {time.monotonic() - t_p3:.1f}s",
            flush=True,
        )

    # Pass 4: Neighbor-label fallback rescue for occluded zero-view faces (e.g. ultra-oblique canopy valleys)
    p4_stats = {"zero_view_initial": 0, "rescued_pass4": 0, "waves_run": 0}
    if bool(getattr(args, "pass4_neighbor_rescue", True)):
        t_p4 = time.monotonic()
        p4_stats = pass4_neighbor_label_rescue(
            verts,
            faces,
            valid_face,
            cams,
            W,
            H,
            best_q,
            best_v,
            fb_q,
            fb_v,
            valid_mask_2d=valid_mask_2d,
            max_waves=int(getattr(args, "pass4_max_waves", 8)),
            fallback_weight=1e-4,
            border_margin=args.pass3_border_margin,
        )
        print(
            f"[datacost] Pass-4 neighbor-label rescue: rescued {p4_stats['rescued_pass4']:,} / "
            f"{p4_stats['zero_view_initial']:,} remaining unseen faces "
            f"(waves={p4_stats['waves_run']}) in {time.monotonic() - t_p4:.1f}s",
            flush=True,
        )

    fbo.release()
    fid_tex.release()
    dep_tex.release()
    dep_rb.release()
    vao.release()
    vbo.release()
    ibo.release()
    prog.release()
    ctx.release()

    t_w = time.monotonic()
    all_fids, all_views, all_costs, counts = normalize_potts_costs(
        best_q,
        best_v,
        fb_q,
        fb_v,
        min_ratio=args.min_ratio,
        min_keep_views=args.min_keep_views,
        cost_scale=args.cost_scale,
        cost_gamma=args.cost_gamma,
    )
    spt_meta = write_spt_file(
        out_spt,
        n_faces=n_faces,
        n_views=n_views,
        face_ids=all_fids,
        view_ids=all_views,
        costs=all_costs,
    )

    n_covered_unm = counts["covered_unmasked_faces"]
    n_covered_fb = counts["covered_fallback_faces"]
    n_covered_tot = counts["covered_total_faces"]
    has_any = (np.max(best_q, axis=1) > 0.0) | (np.max(fb_q, axis=1) > 0.0)
    n_upward = int(np.sum(normals[:, 2] > 0.15))
    n_upward_cov = int(np.sum((normals[:, 2] > 0.15) & has_any))

    summary = {
        "mesh": str(mesh_path),
        "nvm": str(nvm_path),
        "out_spt": str(out_spt),
        "n_faces": n_faces,
        "n_views": n_views,
        "nnz": spt_meta["nnz"],
        "mean_views_per_covered_face": round(float(spt_meta["nnz"]) / max(1, n_covered_tot), 2),
        "covered_unmasked_faces": n_covered_unm,
        "covered_fallback_faces": n_covered_fb,
        "covered_total_faces": n_covered_tot,
        "covered_total_pct": round(100.0 * n_covered_tot / max(1, n_faces), 3),
        "upward_faces_total": n_upward,
        "upward_faces_covered_pct": round(100.0 * n_upward_cov / max(1, n_upward), 3),
        "rescued_unmasked_pass2": rescued_unm,
        "rescued_fallback_pass2": rescued_fb,
        "pass3_eligible_unseen_upward_faces": p3_stats["eligible_unseen_upward"],
        "rescued_unmasked_pass3": p3_stats["rescued_unmasked"],
        "rescued_fallback_pass3": p3_stats["rescued_fallback"],
        "rescued_total_pass3": p3_stats["rescued_total"],
        "pass4_zero_view_initial": p4_stats["zero_view_initial"],
        "rescued_pass4": p4_stats["rescued_pass4"],
        "pass4_waves_run": p4_stats["waves_run"],
        "undistort_valid_mask": border_mask_stats,
        "photo_outliers_rejected_entries": n_photo_rej,
        "photo_outliers_filtered_faces": n_photo_faces,
        "spt_size_mb": round(spt_meta["size_bytes"] / (1024 * 1024), 1),
        "runtime_sec": round(time.monotonic() - t0, 2),
        "params": {
            "max_angle_deg": float(args.max_angle_deg),
            "angle_power": float(args.angle_power),
            "sharpness_weight": float(args.sharpness_weight),
            "cost_scale": float(args.cost_scale),
            "cost_gamma": float(args.cost_gamma),
            "min_ratio": float(args.min_ratio),
            "min_keep_views": int(args.min_keep_views),
            "top_k": K_top,
            "photo_outlier_sigma": float(args.photo_outlier_sigma),
            "photo_min_rgb_thresh": float(args.photo_min_rgb_thresh),
            "prop_tl": [float(args.prop_tl_x), float(args.prop_tl_y)],
            "prop_tr": [float(args.prop_tr_x), float(args.prop_tr_y)],
            "bottom_margin": float(args.bottom_margin),
            "border_margin": float(args.border_margin),
            "vignette_strength": float(args.vignette_strength),
            "subpixel_rescue": bool(args.subpixel_rescue),
            "pass3_zero_hit_rescue": bool(args.pass3_zero_hit_rescue),
            "pass3_max_angle_deg": float(args.pass3_max_angle_deg),
            "pass3_border_margin": float(args.pass3_border_margin),
            "pass3_min_nz": float(args.pass3_min_nz),
        },
    }
    stats_path = out_spt.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[datacost] Wrote {out_spt} ({summary['spt_size_mb']} MB, {spt_meta['nnz']:,} nnz, "
        f"avg {summary['mean_views_per_covered_face']} views/face) in "
        f"{time.monotonic() - t_w:.1f}s (total {summary['runtime_sec']}s) | "
        f"all={summary['covered_total_pct']}% | upward={summary['upward_faces_covered_pct']}%",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Host Docker Launcher (invoked by runner.py Stage 8)
# ---------------------------------------------------------------------------
def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _build_docker_mounts(
    odm_input: Path,
    mesh_ply: Path,
    out_spt: Path,
    nvm_path: Path,
    worker_script: Path,
) -> list[str]:
    """Build non-overlapping Docker `--mount` arguments for the GPU datacost worker."""
    odm_in = odm_input.resolve()
    mesh_p = mesh_ply.resolve()
    out_dir = out_spt.resolve().parent
    nvm_p = nvm_path.resolve()
    worker_p = worker_script.resolve()

    mounts: list[str] = []
    out_inside_odm = _is_within(out_dir, odm_in)
    if out_inside_odm:
        mounts += ["--mount", f"type=bind,source={odm_in},target={odm_in}"]
    else:
        mounts += ["--mount", f"type=bind,source={odm_in},target={odm_in},readonly"]
        mounts += ["--mount", f"type=bind,source={out_dir},target={out_dir}"]

    for extra_p in (mesh_p.parent, nvm_p.parent):
        if not _is_within(extra_p, odm_in) and (out_inside_odm or not _is_within(extra_p, out_dir)):
            mounts += ["--mount", f"type=bind,source={extra_p},target={extra_p},readonly"]

    mounts += ["--mount", f"type=bind,source={worker_p},target=/worker/texrecon_datacost.py,readonly"]
    return mounts


def build_texrecon_datacost_in_docker(
    odm_input: Path | str,
    mesh_ply: Path | str,
    out_spt: Path | str,
    *,
    nvm_path: Path | str | None = None,
    docker_image: str = DEFAULT_RENDER_IMAGE,
    memory: str = "54g",
    max_angle_deg: float = 85.0,
    angle_power: float = 1.40,
    sharpness_weight: float = 0.40,
    cost_scale: float = 0.90,
    cost_gamma: float = 1.10,
    min_ratio: float = 0.50,
    min_keep_views: int = 2,
    top_k: int = 14,
    photo_outlier_sigma: float = 3.5,
    photo_min_rgb_thresh: float = 55.0,
    subpixel_rescue: bool = True,
    pass3_zero_hit_rescue: bool = True,
    pass3_max_angle_deg: float = 88.5,
    pass3_border_margin: float = 1.0,
    pass3_min_nz: float = 0.05,
    log_path: Path | str | None = None,
) -> dict[str, Any]:
    """Launch the GPU ModernGL datacost worker inside `scene-recon-render` and return its stats JSON."""
    odm_in = Path(odm_input).resolve()
    mesh_p = Path(mesh_ply).resolve()
    out_p = Path(out_spt).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    nvm_p = Path(nvm_path).resolve() if nvm_path is not None else (odm_in / "opensfm" / "undistorted" / "reconstruction.nvm")

    if not mesh_p.is_file():
        raise FileNotFoundError(f"Missing input mesh for datacost: {mesh_p}")
    if not nvm_p.is_file():
        raise FileNotFoundError(f"Missing undistorted NVM bundle for datacost: {nvm_p}")

    worker_script = Path(__file__).resolve()
    mounts = _build_docker_mounts(odm_in, mesh_p, out_p, nvm_p, worker_script)
    cmd = [
        "docker", "run", "--rm",
        "--gpus", "all",
        "--memory", str(memory),
        "--user", f"{os.getuid()}:{os.getgid()}",
        *mounts,
        "--entrypoint", "python3",
        docker_image,
        "/worker/texrecon_datacost.py",
        "--worker",
        "--mesh", str(mesh_p),
        "--nvm", str(nvm_p),
        "--out-spt", str(out_p),
        "--max-angle-deg", str(float(max_angle_deg)),
        "--angle-power", str(float(angle_power)),
        "--sharpness-weight", str(float(sharpness_weight)),
        "--cost-scale", str(float(cost_scale)),
        "--cost-gamma", str(float(cost_gamma)),
        "--min-ratio", str(float(min_ratio)),
        "--min-keep-views", str(int(min_keep_views)),
        "--top-k", str(int(top_k)),
        "--photo-outlier-sigma", str(float(photo_outlier_sigma)),
        "--photo-min-rgb-thresh", str(float(photo_min_rgb_thresh)),
        "--pass3-max-angle-deg", str(float(pass3_max_angle_deg)),
        "--pass3-border-margin", str(float(pass3_border_margin)),
        "--pass3-min-nz", str(float(pass3_min_nz)),
    ]
    if not subpixel_rescue:
        cmd.append("--no-subpixel-rescue")
    if not pass3_zero_hit_rescue:
        cmd.append("--no-pass3-zero-hit-rescue")

    print(f"[datacost] EXEC: {' '.join(cmd)}", flush=True)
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

    stats_p = out_p.with_suffix(".stats.json")
    if stats_p.is_file():
        return json.loads(stats_p.read_text(encoding="utf-8"))
    return {"out_spt": str(out_p)}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GPU Face-ID Z-Buffer + Photometric Consensus SPT builder for texrecon -D.")
    ap.add_argument("--worker", action="store_true", help="Internal worker entrypoint inside scene-recon-render")
    ap.add_argument("--odm-input", type=Path, help="Path to odm_input directory (host mode)")
    ap.add_argument("--mesh", type=Path, required=True, help="Input binary PLY mesh")
    ap.add_argument("--nvm", type=Path, default=None, help="Input reconstruction.nvm (required in worker mode)")
    ap.add_argument("--out-spt", type=Path, required=True, help="Output .spt file path")
    ap.add_argument("--docker-image", default=DEFAULT_RENDER_IMAGE)
    ap.add_argument("--docker-memory", default="54g")
    ap.add_argument("--max-angle-deg", type=float, default=85.0)
    ap.add_argument("--angle-power", type=float, default=1.40)
    ap.add_argument("--sharpness-weight", type=float, default=0.40)
    ap.add_argument("--cost-scale", type=float, default=0.90)
    ap.add_argument("--cost-gamma", type=float, default=1.10)
    ap.add_argument("--min-ratio", type=float, default=0.50)
    ap.add_argument("--min-keep-views", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=14)
    ap.add_argument("--photo-outlier-sigma", type=float, default=3.5)
    ap.add_argument("--photo-min-rgb-thresh", type=float, default=55.0)
    ap.add_argument("--prop-tl-x", type=float, default=390.0)
    ap.add_argument("--prop-tl-y", type=float, default=345.0)
    ap.add_argument("--prop-tr-x", type=float, default=390.0)
    ap.add_argument("--prop-tr-y", type=float, default=345.0)
    ap.add_argument("--bottom-margin", type=float, default=22.0)
    ap.add_argument("--border-margin", type=float, default=4.0)
    ap.add_argument("--vignette-strength", type=float, default=0.10)
    ap.add_argument("--no-subpixel-rescue", dest="subpixel_rescue", action="store_false", default=True)
    ap.add_argument("--no-pass3-zero-hit-rescue", dest="pass3_zero_hit_rescue", action="store_false", default=True)
    ap.add_argument("--pass3-max-angle-deg", type=float, default=88.5)
    ap.add_argument("--pass3-border-margin", type=float, default=1.0)
    ap.add_argument("--pass3-min-nz", type=float, default=0.05)
    ap.add_argument("--undistort-erosion-px", type=int, default=10)
    ap.add_argument("--border-ramp-px", type=float, default=24.0)
    ap.add_argument("--border-min-weight", type=float, default=0.55)
    ap.add_argument("--no-pass4-neighbor-rescue", dest="pass4_neighbor_rescue", action="store_false", default=True)
    ap.add_argument("--pass4-max-waves", type=int, default=8)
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
    rep = build_texrecon_datacost_in_docker(
        odm_input=odm_in,
        mesh_ply=args.mesh,
        out_spt=args.out_spt,
        nvm_path=args.nvm,
        docker_image=args.docker_image,
        memory=args.docker_memory,
        max_angle_deg=args.max_angle_deg,
        angle_power=args.angle_power,
        sharpness_weight=args.sharpness_weight,
        cost_scale=args.cost_scale,
        cost_gamma=args.cost_gamma,
        min_ratio=args.min_ratio,
        min_keep_views=args.min_keep_views,
        top_k=args.top_k,
        photo_outlier_sigma=args.photo_outlier_sigma,
        photo_min_rgb_thresh=args.photo_min_rgb_thresh,
        subpixel_rescue=args.subpixel_rescue,
        pass3_zero_hit_rescue=args.pass3_zero_hit_rescue,
        pass3_max_angle_deg=args.pass3_max_angle_deg,
        pass3_border_margin=args.pass3_border_margin,
        pass3_min_nz=args.pass3_min_nz,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

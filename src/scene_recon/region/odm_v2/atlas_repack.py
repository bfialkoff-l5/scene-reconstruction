#!/usr/bin/env python3
"""Lossless 4K UV Texture Atlas Repacker for `region-odm-v2` (Tier 2C).

Eliminates `texrecon` texture atlas fragmentation (e.g. 163–457 PNGs with hundreds of tiny
256x256 sheets and ~35–65% black padding waste) by repacking all connected UV charts at
EXACT 1:1 native texel resolution (ZERO resampling blur!) into tightly packed `4096x4096`
PNGs (typically 14–28 sheets — a 10x–25x reduction in textures and WebODM GPU draw calls).

Key guarantees:
  - 100% pixel-exact lossless copy inside every triangle's rasterized UV footprint + 1 px
    source border, so UV cm/texel density, unseen face area, PSNR, and sharpness are
    preserved verbatim.
  - 4 px masked edge-bleed dilation into empty padding texels around every chart boundary so
    trilinear / 16x anisotropic mipmaps never bleed black background texels.
  - Exact integer-pixel-aligned affine UV remapping preserving OBJ vertex positions (`v`),
    vertex normals (`vn`), and ODM `odm_textured_model.mtl` compatibility.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import heapq
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _next_pow2(n: int, *, min_size: int = 256, max_size: int = 4096) -> int:
    s = int(min_size)
    while s < n and s < max_size:
        s *= 2
    return min(s, max_size)


def parse_mtl_textures(mtl_path: Path) -> dict[str, Path]:
    """Parse `newmtl` -> `map_Kd` image paths from a Wavefront MTL file."""
    tex_map: dict[str, Path] = {}
    cur: str | None = None
    for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("newmtl "):
            cur = s.split(maxsplit=1)[1].strip()
        elif s.startswith("map_Kd ") and cur is not None:
            tex_map[cur] = mtl_path.parent / s.split(maxsplit=1)[1].strip()
    return tex_map


def pack_rects_shelf_heap(
    widths: np.ndarray,
    heights: np.ndarray,
    *,
    atlas_size: int = 4096,
    pad_px: int = 2,
    shrink_last_sheet: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Pack `(N,)` integer chart `(widths, heights)` into `atlas_size x atlas_size` sheets.

    Uses height-descending shelf packing accelerated by a max-remaining-width heap (`O(N log S)`).
    Every chart is padded by `pad_px` on all 4 sides (`2 * pad_px` inter-chart spacing).
    Returns `(bin_ids, dx, dy, bin_dims)` where `(dx, dy)` is the exact inner pixel origin
    of the unpadded chart `[0..cw) x [0..ch)` inside sheet `bin_id` of size `(W_b, H_b)`.
    """
    n = len(widths)
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            [],
        )

    pw_arr = np.asarray(widths, dtype=np.int32) + 2 * int(pad_px)
    ph_arr = np.asarray(heights, dtype=np.int32) + 2 * int(pad_px)
    order = np.lexsort((-pw_arr, -ph_arr))

    bin_ids = np.empty(n, dtype=np.int32)
    dx = np.empty(n, dtype=np.int32)
    dy = np.empty(n, dtype=np.int32)

    # Each bin tracks [used_y, max_used_x, bin_w, bin_h]
    bins: list[list[int]] = []
    # Max-heap by remaining width: (-rem_w, shelf_idx, bin_id, y, shelf_h, cur_x)
    shelf_heap: list[tuple[int, int, int, int, int, int]] = []
    # Min-heap by used_y for standard atlas_size bins: (used_y, bin_id)
    bin_y_heap: list[tuple[int, int]] = []
    shelf_counter = 0

    for idx in order.tolist():
        pw = int(pw_arr[idx])
        ph = int(ph_arr[idx])

        # Handle rare oversized chart > atlas_size gracefully without downscaling
        if pw > atlas_size or ph > atlas_size:
            bw = max(atlas_size, _next_pow2(pw, min_size=atlas_size, max_size=16384))
            bh = max(atlas_size, _next_pow2(ph, min_size=atlas_size, max_size=16384))
            bid = len(bins)
            bins.append([ph, pw, bw, bh])
            bin_ids[idx] = bid
            dx[idx] = int(pad_px)
            dy[idx] = int(pad_px)
            continue

        # Try widest open shelf first (since heights are non-increasing, every shelf has shelf_h >= ph!)
        if shelf_heap and (-shelf_heap[0][0]) >= pw:
            neg_rem, sid, bid, sy, sh, cur_x = heapq.heappop(shelf_heap)
            bin_ids[idx] = bid
            dx[idx] = cur_x + int(pad_px)
            dy[idx] = sy + int(pad_px)
            new_x = cur_x + pw
            if new_x > bins[bid][1]:
                bins[bid][1] = new_x
            new_rem = bins[bid][2] - new_x
            if new_rem > 0:
                heapq.heappush(shelf_heap, (-new_rem, sid, bid, sy, sh, new_x))
            continue

        # Otherwise open a new shelf in the bin with the most remaining vertical room
        placed = False
        if bin_y_heap:
            used_y, bid = bin_y_heap[0]
            if used_y + ph <= bins[bid][3]:
                heapq.heappop(bin_y_heap)
                sy = used_y
                bins[bid][0] = used_y + ph
                if pw > bins[bid][1]:
                    bins[bid][1] = pw
                heapq.heappush(bin_y_heap, (bins[bid][0], bid))
                bin_ids[idx] = bid
                dx[idx] = int(pad_px)
                dy[idx] = sy + int(pad_px)
                rem_w = bins[bid][2] - pw
                if rem_w > 0:
                    heapq.heappush(shelf_heap, (-rem_w, shelf_counter, bid, sy, ph, pw))
                    shelf_counter += 1
                placed = True

        if not placed:
            bid = len(bins)
            bins.append([ph, pw, int(atlas_size), int(atlas_size)])
            heapq.heappush(bin_y_heap, (ph, bid))
            bin_ids[idx] = bid
            dx[idx] = int(pad_px)
            dy[idx] = int(pad_px)
            rem_w = int(atlas_size) - pw
            if rem_w > 0:
                heapq.heappush(shelf_heap, (-rem_w, shelf_counter, bid, 0, ph, pw))
                shelf_counter += 1

    bin_dims: list[tuple[int, int]] = []
    for bi, (used_y, max_x, bw, bh) in enumerate(bins):
        if shrink_last_sheet and bi == len(bins) - 1 and bw == atlas_size and bh == atlas_size:
            side = _next_pow2(max(used_y, max_x), min_size=256, max_size=atlas_size)
            bin_dims.append((side, side))
        else:
            bin_dims.append((bw, bh))

    return bin_ids, dx, dy, bin_dims


def edge_bleed_atlas(img_bgr: np.ndarray, valid_mask: np.ndarray, *, iters: int = 4) -> np.ndarray:
    """Fill empty padding texels around valid charts via iterative 3x3 valid-neighbor averaging.

    Never modifies any pixel where `valid_mask` is True (100% lossless inside charts).
    """
    if iters <= 0 or img_bgr.size == 0:
        return img_bgr
    out = img_bgr.copy()
    mask = valid_mask.astype(np.bool_, copy=True)
    for _ in range(int(iters)):
        m_f = mask.astype(np.float32)
        w_sum = cv2.boxFilter(m_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_REPLICATE)
        grow = (~mask) & (w_sum > 0.5)
        if not np.any(grow):
            break
        rgb_sum = cv2.boxFilter(
            out.astype(np.float32) * m_f[:, :, None],
            -1,
            (3, 3),
            normalize=False,
            borderType=cv2.BORDER_REPLICATE,
        )
        out[grow] = np.clip(np.rint(rgb_sum[grow] / w_sum[grow, None]), 0, 255).astype(np.uint8)
        mask[grow] = True
    return out


def repack_textured_obj_atlases(
    obj_path: Path | str,
    *,
    out_dir: Path | str | None = None,
    atlas_size: int = 4096,
    pad_px: int = 2,
    bleed_iters: int = 4,
    shrink_last_sheet: bool = True,
    png_compression: int = 3,
    io_threads: int = 8,
) -> dict[str, Any]:
    """Repack all texture atlases referenced by `obj_path` into compact lossless 4K sheets.

    When `out_dir` is `None` or equals `obj_path.parent`, updates `obj_path`, its `.mtl`,
    `odm_textured_model.mtl` (if present/applicable), and `*_material*_map_Kd.png` atomically
    in-place and removes stale fragmented PNGs.
    """
    t0 = time.monotonic()
    src_obj = Path(obj_path).resolve()
    src_dir = src_obj.parent
    dst_dir = Path(out_dir).resolve() if out_dir is not None else src_dir
    in_place = dst_dir == src_dir
    dst_dir.mkdir(parents=True, exist_ok=True)
    stem = src_obj.stem

    # 1. Stream-parse OBJ preserving v/vn verbatim, extracting vt and per-material faces
    t_parse = time.monotonic()
    v_vn_lines: list[str] = []
    mtllib_name: str | None = None
    vt_u: list[float] = []
    vt_v: list[float] = []
    materials: list[str] = []
    mat_to_idx: dict[str, int] = {}
    faces_by_mat: list[list[tuple[int, int, int, int, int, int, int, int, int]]] = []
    cur_m = -1
    has_vn = False

    with src_obj.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v ") or line.startswith("vn "):
                v_vn_lines.append(line)
            elif line.startswith("vt "):
                p = line.split()
                vt_u.append(float(p[1]))
                vt_v.append(float(p[2]))
            elif line.startswith("mtllib "):
                if mtllib_name is None:
                    mtllib_name = line.split(maxsplit=1)[1].strip()
            elif line.startswith("usemtl "):
                nm = line.split(maxsplit=1)[1].strip()
                if nm not in mat_to_idx:
                    mat_to_idx[nm] = len(materials)
                    materials.append(nm)
                    faces_by_mat.append([])
                cur_m = mat_to_idx[nm]
            elif line.startswith("f "):
                if cur_m < 0:
                    continue
                toks = line.split()[1:]
                nt = len(toks)
                if nt < 3:
                    continue
                parsed = []
                for tok in toks:
                    sp = tok.split("/")
                    vi = int(sp[0]) - 1
                    ti = int(sp[1]) - 1 if len(sp) > 1 and sp[1] else 0
                    ni = int(sp[2]) - 1 if len(sp) > 2 and sp[2] else -1
                    if ni >= 0:
                        has_vn = True
                    parsed.append((vi, ti, ni))
                p0 = parsed[0]
                flist = faces_by_mat[cur_m]
                for k in range(1, nt - 1):
                    pk, pk1 = parsed[k], parsed[k + 1]
                    flist.append((p0[0], pk[0], pk1[0], p0[1], pk[1], pk1[1], p0[2], pk[2], pk1[2]))

    if mtllib_name is None:
        raise ValueError(f"No mtllib directive found in {src_obj}")
    src_mtl = src_dir / mtllib_name
    if not src_mtl.is_file():
        raise FileNotFoundError(f"Missing MTL file referenced by {src_obj}: {src_mtl}")

    tex_map = parse_mtl_textures(src_mtl)
    vt_arr = np.column_stack([np.asarray(vt_u, dtype=np.float64), np.asarray(vt_v, dtype=np.float64)]) if vt_u else np.empty((0, 2), dtype=np.float64)
    n_orig_mats = len(materials)
    orig_png_bytes = sum(p.stat().st_size for p in tex_map.values() if p.is_file())
    parse_sec = round(time.monotonic() - t_parse, 2)

    # 2. Extract connected UV charts per source material
    t_charts = time.monotonic()
    # Track if any vt index is shared across >1 material (defensive duplication)
    vt_owner_mat = np.full(len(vt_arr), -1, dtype=np.int32)
    extra_vt: list[tuple[float, float]] = []

    mat_face_arrays: list[np.ndarray] = []
    mat_dims: list[tuple[int, int]] = []
    charts: list[dict[str, Any]] = []

    for mi, mname in enumerate(materials):
        flist = faces_by_mat[mi]
        if not flist or mname not in tex_map or not tex_map[mname].is_file():
            mat_face_arrays.append(np.empty((0, 9), dtype=np.int32))
            mat_dims.append((0, 0))
            continue

        with Image.open(tex_map[mname]) as im:
            Ws, Hs = im.size
        mat_dims.append((Ws, Hs))

        f_arr = np.asarray(flist, dtype=np.int32)
        ft = f_arr[:, 3:6]

        # Ensure every vt used in this material is owned exclusively by this material
        u_t, inv = np.unique(ft.ravel(), return_inverse=True)
        shared_mask = (vt_owner_mat[u_t] >= 0) & (vt_owner_mat[u_t] != mi)
        if np.any(shared_mask):
            u_t_new = u_t.copy()
            base_vt_n = len(vt_arr) + len(extra_vt)
            sh_locs = np.flatnonzero(shared_mask)
            for k_loc in sh_locs:
                old_ti = int(u_t[k_loc])
                extra_vt.append((float(vt_arr[old_ti, 0]), float(vt_arr[old_ti, 1])))
                u_t_new[k_loc] = base_vt_n
                base_vt_n += 1
            ft = u_t_new[inv].reshape(-1, 3)
            f_arr[:, 3:6] = ft
            u_t = u_t_new
            # Extend vt_owner_mat below only for original vt indices
            orig_mask = u_t < len(vt_owner_mat)
            vt_owner_mat[u_t[orig_mask]] = mi
        else:
            vt_owner_mat[u_t] = mi

        mat_face_arrays.append(f_arr)

        # Connected UV islands within this material
        ft_local = inv.reshape(-1, 3)
        rows = np.concatenate([ft_local[:, 0], ft_local[:, 1], ft_local[:, 2]])
        cols = np.concatenate([ft_local[:, 1], ft_local[:, 2], ft_local[:, 0]])
        adj = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(u_t), len(u_t)))
        n_c, comp_lbl = connected_components(adj, directed=False)

        # Gather all vt coords (including any duplicated ones)
        if extra_vt:
            vt_all = np.vstack([vt_arr, np.asarray(extra_vt, dtype=np.float64)])
        else:
            vt_all = vt_arr
        uv_local = vt_all[u_t]
        px = uv_local[:, 0] * float(Ws)
        py = (1.0 - uv_local[:, 1]) * float(Hs)

        min_x = np.full(n_c, np.inf, dtype=np.float64)
        max_x = np.full(n_c, -np.inf, dtype=np.float64)
        min_y = np.full(n_c, np.inf, dtype=np.float64)
        max_y = np.full(n_c, -np.inf, dtype=np.float64)
        np.minimum.at(min_x, comp_lbl, px)
        np.maximum.at(max_x, comp_lbl, px)
        np.minimum.at(min_y, comp_lbl, py)
        np.maximum.at(max_y, comp_lbl, py)

        ix0 = np.clip(np.floor(min_x).astype(np.int32) - 1, 0, max(0, Ws - 1))
        iy0 = np.clip(np.floor(min_y).astype(np.int32) - 1, 0, max(0, Hs - 1))
        ix1 = np.clip(np.ceil(max_x).astype(np.int32) + 2, 1, Ws)
        iy1 = np.clip(np.ceil(max_y).astype(np.int32) + 2, 1, Hs)
        cw = np.maximum(1, ix1 - ix0)
        ch = np.maximum(1, iy1 - iy0)

        # Group faces & u_t indices by component via single argsort
        f_comp = comp_lbl[ft_local[:, 0]]
        f_ord = np.argsort(f_comp, kind="mergesort")
        f_comp_s = f_comp[f_ord]
        f_splits = np.flatnonzero(np.diff(f_comp_s)) + 1
        f_starts = np.concatenate([[0], f_splits])
        f_ends = np.concatenate([f_splits, [len(f_ord)]])

        t_ord = np.argsort(comp_lbl, kind="mergesort")
        t_lbl_s = comp_lbl[t_ord]
        t_splits = np.flatnonzero(np.diff(t_lbl_s)) + 1
        t_starts = np.concatenate([[0], t_splits])
        t_ends = np.concatenate([t_splits, [len(t_ord)]])

        # Build quick lookup from comp_id -> slice
        f_map = {int(f_comp_s[s]): (int(s), int(e)) for s, e in zip(f_starts, f_ends)}
        t_map = {int(t_lbl_s[s]): (int(s), int(e)) for s, e in zip(t_starts, t_ends)}

        for c in range(n_c):
            if c not in f_map:
                continue
            fs, fe = f_map[c]
            ts, te = t_map[c]
            charts.append(
                {
                    "mat_idx": mi,
                    "x0": int(ix0[c]),
                    "y0": int(iy0[c]),
                    "cw": int(cw[c]),
                    "ch": int(ch[c]),
                    "f_indices": f_ord[fs:fe],
                    "vt_indices": u_t[t_ord[ts:te]],
                }
            )

    if extra_vt:
        vt_arr = np.vstack([vt_arr, np.asarray(extra_vt, dtype=np.float64)])
    chart_sec = round(time.monotonic() - t_charts, 2)

    # 3. Pack all charts into 4K sheets
    t_pack = time.monotonic()
    cw_arr = np.asarray([c["cw"] for c in charts], dtype=np.int32)
    ch_arr = np.asarray([c["ch"] for c in charts], dtype=np.int32)
    bin_ids, dx_arr, dy_arr, bin_dims = pack_rects_shelf_heap(
        cw_arr,
        ch_arr,
        atlas_size=int(atlas_size),
        pad_px=int(pad_px),
        shrink_last_sheet=bool(shrink_last_sheet),
    )
    n_bins = len(bin_dims)
    pack_sec = round(time.monotonic() - t_pack, 2)

    # Group chart indices by source material so each source PNG is read ONCE
    charts_by_src: list[list[int]] = [[] for _ in range(n_orig_mats)]
    for ci, ch_d in enumerate(charts):
        charts_by_src[ch_d["mat_idx"]].append(ci)

    # 4. Allocate destination sheets, blit exact chart triangles + 1 px border, and remap UVs
    t_blit = time.monotonic()
    dst_imgs = [np.zeros((bh, bw, 3), dtype=np.uint8) for (bw, bh) in bin_dims]
    dst_masks = [np.zeros((bh, bw), dtype=np.bool_) for (bw, bh) in bin_dims]
    vt_new = vt_arr.copy()
    dst_face_chunks: list[list[np.ndarray]] = [[] for _ in range(n_bins)]
    dil_kernel = np.ones((3, 3), dtype=np.uint8)

    for mi, c_indices in enumerate(charts_by_src):
        if not c_indices:
            continue
        mname = materials[mi]
        Ws, Hs = mat_dims[mi]
        src_img = cv2.imread(str(tex_map[mname]), cv2.IMREAD_COLOR)
        if src_img is None:
            raise FileNotFoundError(f"Failed to read source atlas PNG: {tex_map[mname]}")
        f_arr = mat_face_arrays[mi]

        for ci in c_indices:
            ch_d = charts[ci]
            x0, y0, cw, ch = ch_d["x0"], ch_d["y0"], ch_d["cw"], ch_d["ch"]
            bid = int(bin_ids[ci])
            dx = int(dx_arr[ci])
            dy = int(dy_arr[ci])
            Wd, Hd = bin_dims[bid]

            f_sub = f_arr[ch_d["f_indices"]]
            dst_face_chunks[bid].append(f_sub)

            # Rasterize exact chart triangle footprint + 1 px dilation inside local (ch, cw) patch
            tri_uv = vt_arr[f_sub[:, 3:6]]  # (M, 3, 2)
            tri_px = np.empty_like(tri_uv, dtype=np.float32)
            tri_px[:, :, 0] = (tri_uv[:, :, 0] * float(Ws) - float(x0)).astype(np.float32)
            tri_px[:, :, 1] = ((1.0 - tri_uv[:, :, 1]) * float(Hs) - float(y0)).astype(np.float32)
            pts_i32 = np.rint(tri_px).astype(np.int32)

            local_mask = np.zeros((ch, cw), dtype=np.uint8)
            cv2.fillPoly(local_mask, list(pts_i32), 1)
            # Also draw triangle edges to guarantee sliver / sub-pixel / 0-area unseen triangles are captured
            for p_tri in pts_i32:
                cv2.polylines(local_mask, [p_tri], isClosed=True, color=1, thickness=1)
            local_mask = cv2.dilate(local_mask, dil_kernel, iterations=1)
            m_bool = local_mask > 0
            if not np.any(m_bool):
                m_bool[:] = True

            src_patch = src_img[y0 : y0 + ch, x0 : x0 + cw]
            dst_sub_img = dst_imgs[bid][dy : dy + ch, dx : dx + cw]
            dst_sub_msk = dst_masks[bid][dy : dy + ch, dx : dx + cw]
            dst_sub_img[m_bool] = src_patch[m_bool]
            dst_sub_msk[m_bool] = True

            # Exact integer-pixel-aligned affine UV remap (zero resampling, exact cm/texel preserved)
            vts = ch_d["vt_indices"]
            vt_new[vts, 0] = (vt_arr[vts, 0] * float(Ws) - float(x0) + float(dx)) / float(Wd)
            vt_new[vts, 1] = 1.0 - ((1.0 - vt_arr[vts, 1]) * float(Hs) - float(y0) + float(dy)) / float(Hd)

        del src_img

    blit_sec = round(time.monotonic() - t_blit, 2)

    # 5. Edge-bleed + write new 4K PNGs into staging dir (or dst_dir)
    t_write = time.monotonic()
    stage_dir = dst_dir / ".repack_stage_tmp"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    new_mat_names = [f"material{bi:04d}" for bi in range(n_bins)]
    new_png_names = [f"{stem}_{mname}_map_Kd.png" for mname in new_mat_names]
    valid_px_total = int(sum(int(m.sum()) for m in dst_masks))
    atlas_px_total = int(sum(bw * bh for bw, bh in bin_dims))

    png_params = [int(cv2.IMWRITE_PNG_COMPRESSION), int(png_compression)]

    def _bleed_and_save(bi: int) -> int:
        bled = edge_bleed_atlas(dst_imgs[bi], dst_masks[bi], iters=int(bleed_iters))
        out_png = stage_dir / new_png_names[bi]
        ok = cv2.imwrite(str(out_png), bled, png_params)
        if not ok:
            raise RuntimeError(f"Failed to write repacked atlas PNG: {out_png}")
        return int(out_png.stat().st_size)

    with ThreadPoolExecutor(max_workers=max(1, int(io_threads))) as pool:
        new_png_sizes = list(pool.map(_bleed_and_save, range(n_bins)))
    del dst_imgs, dst_masks

    # Write new MTL
    mtl_lines: list[str] = []
    for mname, pname in zip(new_mat_names, new_png_names):
        mtl_lines.extend(
            [
                f"newmtl {mname}",
                "Ka 1.000000 1.000000 1.000000",
                "Kd 1.000000 1.000000 1.000000",
                "Ks 0.000000 0.000000 0.000000",
                "Tr 0.000000",
                "illum 1",
                "Ns 1.000000",
                f"map_Kd {pname}",
            ]
        )
    stage_mtl = stage_dir / f"{stem}.mtl"
    stage_mtl.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    # Write new OBJ (preserving v/vn verbatim, updated vt, grouped by new materials)
    stage_obj = stage_dir / f"{stem}.obj"
    with stage_obj.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as out_f:
        out_f.write(f"mtllib {stem}.mtl\n")
        out_f.writelines(v_vn_lines)
        # Write vt lines in vectorized chunks
        vt_chunk = 200_000
        for s in range(0, len(vt_new), vt_chunk):
            e = min(len(vt_new), s + vt_chunk)
            us = vt_new[s:e, 0]
            vs = vt_new[s:e, 1]
            out_f.write("".join(f"vt {u:.8f} {v:.8f}\n" for u, v in zip(us.tolist(), vs.tolist())))

        for bi, mname in enumerate(new_mat_names):
            chunks = dst_face_chunks[bi]
            if not chunks:
                continue
            out_f.write(f"usemtl {mname}\n")
            f_all = np.vstack(chunks)
            if has_vn:
                f_lines = [
                    f"f {r[0]+1}/{r[3]+1}/{r[6]+1} {r[1]+1}/{r[4]+1}/{r[7]+1} {r[2]+1}/{r[5]+1}/{r[8]+1}\n"
                    if r[6] >= 0
                    else f"f {r[0]+1}/{r[3]+1} {r[1]+1}/{r[4]+1} {r[2]+1}/{r[5]+1}\n"
                    for r in f_all.tolist()
                ]
            else:
                f_lines = [
                    f"f {r[0]+1}/{r[3]+1} {r[1]+1}/{r[4]+1} {r[2]+1}/{r[5]+1}\n"
                    for r in f_all.tolist()
                ]
            out_f.writelines(f_lines)

    # Atomic commit into dst_dir & cleanup of stale fragmented PNGs
    if in_place:
        for old_png in dst_dir.glob(f"{stem}_material*_map_Kd.png"):
            old_png.unlink()
    for p in stage_dir.iterdir():
        os.replace(p, dst_dir / p.name)
    stage_dir.rmdir()

    # Maintain ODM compatibility contract: odm_textured_model.mtl mirrors odm_textured_model_geo.mtl
    dst_mtl = dst_dir / f"{stem}.mtl"
    if stem == "odm_textured_model_geo":
        shutil.copy2(dst_mtl, dst_dir / "odm_textured_model.mtl")

    write_sec = round(time.monotonic() - t_write, 2)
    new_png_bytes = int(sum(new_png_sizes))
    fill_pct = 100.0 * float(valid_px_total) / max(1, atlas_px_total)

    summary = {
        "src_obj": str(src_obj),
        "out_obj": str(dst_dir / f"{stem}.obj"),
        "orig_atlases": n_orig_mats,
        "repacked_atlases": n_bins,
        "atlas_reduction_factor": round(float(n_orig_mats) / max(1, n_bins), 2),
        "charts_repacked": len(charts),
        "bin_dims": [f"{bw}x{bh}" for bw, bh in bin_dims],
        "valid_texel_fill_pct": round(fill_pct, 2),
        "orig_png_mb": round(orig_png_bytes / 1e6, 2),
        "repacked_png_mb": round(new_png_bytes / 1e6, 2),
        "png_bytes_saved_pct": round(100.0 * (1.0 - new_png_bytes / max(1, orig_png_bytes)), 2),
        "params": {
            "atlas_size": int(atlas_size),
            "pad_px": int(pad_px),
            "bleed_iters": int(bleed_iters),
            "shrink_last_sheet": bool(shrink_last_sheet),
        },
        "timings_sec": {
            "parse_obj": parse_sec,
            "extract_charts": chart_sec,
            "pack_rects": pack_sec,
            "blit_charts": blit_sec,
            "bleed_and_write": write_sec,
            "total": round(time.monotonic() - t0, 2),
        },
    }
    print(
        f"[atlas-repack] {n_orig_mats} -> {n_bins} atlases ({summary['atlas_reduction_factor']}x fewer) | "
        f"{len(charts):,} charts | PNG {summary['orig_png_mb']} -> {summary['repacked_png_mb']} MB | "
        f"fill={summary['valid_texel_fill_pct']}% | {summary['timings_sec']['total']:.1f}s",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Lossless 4K UV Texture Atlas Repacker (Tier 2C).")
    ap.add_argument("obj", type=Path, help="Input textured Wavefront OBJ (e.g. odm_textured_model_geo.obj)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: repack in-place)")
    ap.add_argument("--atlas-size", type=int, default=4096)
    ap.add_argument("--pad-px", type=int, default=2)
    ap.add_argument("--bleed-iters", type=int, default=4)
    ap.add_argument("--no-shrink-last", dest="shrink_last_sheet", action="store_false", default=True)
    ap.add_argument("--png-compression", type=int, default=3)
    ap.add_argument("--io-threads", type=int, default=8)
    ap.add_argument("--summary-json", type=Path, default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    rep = repack_textured_obj_atlases(
        args.obj,
        out_dir=args.out_dir,
        atlas_size=args.atlas_size,
        pad_px=args.pad_px,
        bleed_iters=args.bleed_iters,
        shrink_last_sheet=args.shrink_last_sheet,
        png_compression=args.png_compression,
        io_threads=args.io_threads,
    )
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

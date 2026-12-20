#!/usr/bin/env python3
"""Comprehensive 3D mesh, dense point-cloud attrition, canopy, and visual sharpness metrics.

Measures the exact failure modes that nadir ortho NCC and sparse tie-point reprojection
error miss:
  A. Stage-by-stage point & surface attrition (Ground vs Canopy) from raw OpenMVS fusion
     -> OpenMVS visibility filter (-20) -> ODM FPCFilter -> Poisson/ReconstructMesh
     -> texrecon textured 3D mesh (catching unseen-face deletion!).
  B. 3D mesh topology & 2D projected interior hole census (untextured vs textured delta,
     open boundary edges, underground Poisson balloons, connected hole sizes & UTM coords).
  C. Canopy structure (vertical p90-p10 thickness, treetop height loss, surface normal
     dispersion, and mean view support).
  D. Texture atlas & orthophoto sharpness (Ground vs Canopy UV cm/texel density, atlas
     fragmentation, and masked Laplacian variance / Tenengrad sharpness ratios).
  E. Optional GPU flythrough visual-fidelity probe (invoking `flythrough_quality.py`
     inside `scene-recon-render` for Real-vs-Rendered sharpness retention and low-altitude
     oblique hole rate).

Pure NumPy/SciPy/OpenCV/Rasterio/PIL — zero extra pip dependencies.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

try:
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.windows import Window
except ImportError:  # pragma: no cover
    rasterio = None  # type: ignore[assignment]

DEFAULT_DTM_PATH = Path("/data/geo-resources/DSM/israelDTM.gpkg")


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


# ---------------------------------------------------------------------------
# Fast Binary PLY & Wavefront OBJ Readers
# ---------------------------------------------------------------------------
def parse_ply_header(path: Path) -> dict[str, Any]:
    """Parse ASCII header of a binary_little_endian PLY file."""
    elements: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    fmt = ""
    with path.open("rb") as fh:
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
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
        raise ValueError(f"Unsupported PLY format '{fmt}' in {path} (expected binary_little_endian)")
    return {"format": fmt, "elements": elements, "data_offset": data_offset}


def _vertex_dtype(props: list[tuple[Any, ...]]) -> np.dtype:
    fields = []
    for p in props:
        if p[0] != "scalar":
            raise ValueError(f"Non-scalar vertex property unsupported: {p}")
        fields.append((p[2], _PLY_TYPE_MAP[p[1]]))
    return np.dtype(fields)


def iter_ply_vertex_chunks(path: Path, chunk_size: int = 4_000_000) -> Iterator[np.ndarray]:
    """Stream structured vertex arrays from a binary_little_endian PLY via memmap."""
    hdr = parse_ply_header(path)
    v_el = next((e for e in hdr["elements"] if e["name"] == "vertex"), None)
    if v_el is None or v_el["count"] == 0:
        return
    dt = _vertex_dtype(v_el["properties"])
    n = int(v_el["count"])
    mm = np.memmap(path, dtype=dt, mode="r", offset=hdr["data_offset"], shape=(n,))
    try:
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            yield np.asarray(mm[start:end])
    finally:
        del mm


def read_ply_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read vertices (V, 3) float32 and triangle faces (F, 3) int32 from a binary PLY mesh."""
    hdr = parse_ply_header(path)
    v_el = next((e for e in hdr["elements"] if e["name"] == "vertex"), None)
    f_el = next((e for e in hdr["elements"] if e["name"] == "face"), None)
    if v_el is None:
        raise ValueError(f"PLY has no vertex element: {path}")
    v_dt = _vertex_dtype(v_el["properties"])
    n_v = int(v_el["count"])
    v_bytes = n_v * v_dt.itemsize

    v_mm = np.memmap(path, dtype=v_dt, mode="r", offset=hdr["data_offset"], shape=(n_v,))
    verts = np.empty((n_v, 3), dtype=np.float32)
    verts[:, 0] = v_mm["x"]
    verts[:, 1] = v_mm["y"]
    verts[:, 2] = v_mm["z"]
    del v_mm

    if f_el is None or int(f_el["count"]) == 0:
        return verts, np.empty((0, 3), dtype=np.int32)

    n_f = int(f_el["count"])
    f_offset = hdr["data_offset"] + v_bytes
    # Fast path for standard triangle-only PLY face element: property list uint8 uint32/int32 vertex_indices
    f_props = f_el["properties"]
    if len(f_props) == 1 and f_props[0][0] == "list":
        cnt_dt = np.dtype(_PLY_TYPE_MAP[f_props[0][1]])
        idx_dt = np.dtype(_PLY_TYPE_MAP[f_props[0][2]])
        tri_dt = np.dtype([("n", cnt_dt), ("v0", idx_dt), ("v1", idx_dt), ("v2", idx_dt)])
        file_size = path.stat().st_size
        if f_offset + n_f * tri_dt.itemsize == file_size:
            f_mm = np.memmap(path, dtype=tri_dt, mode="r", offset=f_offset, shape=(n_f,))
            if np.all(f_mm["n"] == 3):
                faces = np.empty((n_f, 3), dtype=np.int32)
                faces[:, 0] = f_mm["v0"]
                faces[:, 1] = f_mm["v1"]
                faces[:, 2] = f_mm["v2"]
                del f_mm
                return verts, faces
            del f_mm

    # General fallback for mixed polygon lists
    faces_list: list[tuple[int, int, int]] = []
    cnt_dt = np.dtype(_PLY_TYPE_MAP[f_props[0][1]])
    idx_dt = np.dtype(_PLY_TYPE_MAP[f_props[0][2]])
    with path.open("rb") as fh:
        fh.seek(f_offset)
        for _ in range(n_f):
            c = int(np.frombuffer(fh.read(cnt_dt.itemsize), dtype=cnt_dt)[0])
            idxs = np.frombuffer(fh.read(c * idx_dt.itemsize), dtype=idx_dt)
            for k in range(1, c - 1):
                faces_list.append((int(idxs[0]), int(idxs[k]), int(idxs[k + 1])))
    return verts, np.asarray(faces_list, dtype=np.int32)


def read_obj_mesh(obj_path: Path) -> dict[str, Any]:
    """Stream-parse a textured Wavefront OBJ + MTL libraries into compact NumPy arrays."""
    v_count = vt_count = f_count = 0
    with obj_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            c0 = line[0]
            if c0 == "v":
                if line.startswith("v "):
                    v_count += 1
                elif line.startswith("vt "):
                    vt_count += 1
            elif c0 == "f" and line.startswith("f "):
                n_toks = len(line.split()) - 1
                if n_toks >= 3:
                    f_count += n_toks - 2

    verts = np.empty((v_count, 3), dtype=np.float32)
    vt = np.empty((vt_count, 2), dtype=np.float32)
    fv = np.empty((f_count, 3), dtype=np.int32)
    ft = np.empty((f_count, 3), dtype=np.int32)
    mat_ids = np.full(f_count, -1, dtype=np.int32)

    materials: list[str] = []
    mat_map: dict[str, int] = {}
    mtl_libs: list[str] = []
    cur_mat = -1
    vi = ti = fi = 0

    with obj_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            c0 = line[0]
            if c0 == "v":
                if line.startswith("v "):
                    s = line.split()
                    verts[vi, 0] = float(s[1])
                    verts[vi, 1] = float(s[2])
                    verts[vi, 2] = float(s[3])
                    vi += 1
                elif line.startswith("vt "):
                    s = line.split()
                    vt[ti, 0] = float(s[1])
                    vt[ti, 1] = float(s[2])
                    ti += 1
            elif c0 == "f" and line.startswith("f "):
                toks = line.split()[1:]
                nt = len(toks)
                if nt < 3:
                    continue
                if nt == 3:
                    t0, t1, t2 = toks
                    if "/" in t0:
                        p0 = t0.split("/")
                        p1 = t1.split("/")
                        p2 = t2.split("/")
                        fv[fi, 0] = int(p0[0]) - 1
                        fv[fi, 1] = int(p1[0]) - 1
                        fv[fi, 2] = int(p2[0]) - 1
                        ft[fi, 0] = int(p0[1]) - 1 if len(p0) > 1 and p0[1] else -1
                        ft[fi, 1] = int(p1[1]) - 1 if len(p1) > 1 and p1[1] else -1
                        ft[fi, 2] = int(p2[1]) - 1 if len(p2) > 1 and p2[1] else -1
                    else:
                        fv[fi, 0] = int(t0) - 1
                        fv[fi, 1] = int(t1) - 1
                        fv[fi, 2] = int(t2) - 1
                        ft[fi] = -1
                    mat_ids[fi] = cur_mat
                    fi += 1
                else:
                    v_ids = []
                    t_ids = []
                    for tok in toks:
                        p = tok.split("/")
                        v_ids.append(int(p[0]) - 1)
                        t_ids.append(int(p[1]) - 1 if len(p) > 1 and p[1] else -1)
                    for k in range(1, nt - 1):
                        fv[fi] = (v_ids[0], v_ids[k], v_ids[k + 1])
                        ft[fi] = (t_ids[0], t_ids[k], t_ids[k + 1])
                        mat_ids[fi] = cur_mat
                        fi += 1
            elif c0 == "u" and line.startswith("usemtl "):
                mname = line.split(maxsplit=1)[1].strip()
                if mname not in mat_map:
                    mat_map[mname] = len(materials)
                    materials.append(mname)
                cur_mat = mat_map[mname]
            elif c0 == "m" and line.startswith("mtllib "):
                mtl_libs.extend(line.split()[1:])

    # Parse MTL texture map paths
    mat_textures: dict[str, Path] = {}
    for lib in mtl_libs:
        mtl_path = obj_path.parent / lib
        if not mtl_path.is_file():
            continue
        cur = None
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("newmtl "):
                cur = s.split(maxsplit=1)[1].strip()
            elif s.startswith("map_Kd ") and cur is not None:
                mat_textures[cur] = obj_path.parent / s.split(maxsplit=1)[1].strip()

    return {
        "verts": verts[:vi],
        "vt": vt[:ti],
        "fv": fv[:fi],
        "ft": ft[:fi],
        "mat_ids": mat_ids[:fi],
        "materials": materials,
        "mat_textures": mat_textures,
    }


def parse_geo_origin(odm_input: Path) -> tuple[np.ndarray, str]:
    """Read local UTM origin (ox, oy, oz) from ODM georeferencing metadata."""
    for rel in (
        "odm_georeferencing/odm_georeferencing_model_geo.txt",
        "odm_georeferencing/coords.txt",
    ):
        p = odm_input / rel
        if p.is_file():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if len(lines) >= 2:
                parts = lines[1].split()
                ox = float(parts[0])
                oy = float(parts[1])
                oz = float(parts[2]) if len(parts) >= 3 else 0.0
                return np.array([ox, oy, oz], dtype=np.float64), lines[0]
    return np.zeros(3, dtype=np.float64), "LOCAL"


def load_camera_centers(odm_input: Path) -> np.ndarray | None:
    """Load reconstructed camera centers `(N, 3)` in local mesh coordinates.

    Reads `opensfm/undistorted/reconstruction.nvm` (fast path when present and current,
    matching ODM's local coordinate frame) and falls back to `opensfm/reconstruction.json`
    (`C = -R^T t` from Rodrigues rotation & translation).
    """
    recon_json = odm_input / "opensfm" / "reconstruction.json"
    nvm_candidates = (
        odm_input / "opensfm" / "undistorted" / "reconstruction.nvm",
        odm_input / "opensfm" / "reconstruction.nvm",
    )

    def _parse_nvm(p: Path) -> np.ndarray | None:
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                hdr = fh.readline().strip()
                if not hdr.startswith("NVM_V3"):
                    return None
                line = fh.readline()
                while line and not line.strip():
                    line = fh.readline()
                if not line:
                    return None
                n = int(line.strip().split()[0])
                if n <= 0:
                    return None
                pts = np.empty((n, 3), dtype=np.float64)
                k = 0
                for _ in range(n):
                    parts = fh.readline().split()
                    if len(parts) < 9:
                        continue
                    pts[k, 0] = float(parts[6])
                    pts[k, 1] = float(parts[7])
                    pts[k, 2] = float(parts[8])
                    k += 1
                if k == 0:
                    return None
                pts = pts[:k]
                ok = np.all(np.isfinite(pts), axis=1)
                return pts[ok] if np.any(ok) else None
        except Exception:
            return None

    def _parse_recon_json(p: Path) -> np.ndarray | None:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            rec = data[0] if isinstance(data, list) and data else data
            if not isinstance(rec, Mapping):
                return None
            shots = rec.get("shots")
            if not isinstance(shots, Mapping) or not shots:
                return None
            pts_list: list[np.ndarray] = []
            for s in shots.values():
                if not isinstance(s, Mapping):
                    continue
                rot = s.get("rotation")
                trans = s.get("translation")
                if rot is None or trans is None or len(rot) != 3 or len(trans) != 3:
                    continue
                r_vec = np.asarray(rot, dtype=np.float64)
                t_vec = np.asarray(trans, dtype=np.float64)
                R, _ = cv2.Rodrigues(r_vec)
                C = -(R.T @ t_vec)
                if np.all(np.isfinite(C)):
                    pts_list.append(C)
            if not pts_list:
                return None
            return np.vstack(pts_list)
        except Exception:
            return None

    # Prefer NVM fast path when present and either no JSON exists, JSON is huge (>20 MB),
    # or NVM is at least as new as JSON.
    for nvm_p in nvm_candidates:
        if nvm_p.is_file():
            use_nvm = (
                (not recon_json.is_file())
                or (recon_json.stat().st_size > 20_000_000)
                or (nvm_p.stat().st_mtime >= recon_json.stat().st_mtime)
            )
            if use_nvm:
                cams = _parse_nvm(nvm_p)
                if cams is not None and len(cams) > 0:
                    return cams

    if recon_json.is_file():
        cams = _parse_recon_json(recon_json)
        if cams is not None and len(cams) > 0:
            return cams

    for nvm_p in nvm_candidates:
        if nvm_p.is_file():
            cams = _parse_nvm(nvm_p)
            if cams is not None and len(cams) > 0:
                return cams
    return None


def estimate_local_camera_z_grid(
    cam_centers: np.ndarray,
    grid: dict[str, Any],
    *,
    k_neighbors: int = 31,
    percentile: float = 75.0,
    step_m: float = 4.0,
) -> np.ndarray:
    """Estimate smooth local cruise camera altitude `(ny, nx)` across `grid`.

    Uses the upper-quartile (p75) Z of the `k_neighbors` nearest cameras in XY so low
    takeoff/landing climb/descent ramps never drag the camera ceiling down onto real trees
    or hills, while faithfully tracking local cruise altitude over rolling terrain.
    """
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    cams = np.asarray(cam_centers, dtype=np.float64)
    if cams.ndim != 2 or cams.shape[0] == 0:
        return np.full((ny, nx), np.nan, dtype=np.float32)

    step = max(1, int(round(step_m / res)))
    xs = x0 + (np.arange(0, nx, step) + 0.5) * res
    ys = y0 + (np.arange(0, ny, step) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)

    tree = cKDTree(cams[:, :2])
    kk = min(max(1, int(k_neighbors)), len(cams))
    _, idx = tree.query(np.column_stack([xx.ravel(), yy.ravel()]), k=kk)
    if kk == 1:
        zc = cams[idx, 2]
    else:
        zc = np.percentile(cams[idx, 2], percentile, axis=1)
    zc_2d = zc.reshape(xx.shape).astype(np.float32)
    return cv2.resize(zc_2d, (nx, ny), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def compute_ply_cell_percentile_grid(
    ply_path: Path,
    grid: dict[str, Any],
    *,
    percentile: float = 10.0,
    max_z_grid: np.ndarray | None = None,
    max_points: int = 20_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a robust per-cell lower Z percentile grid `(ny, nx)` from a binary PLY.

    Optionally excludes points above `max_z_grid` (e.g. `local_cam_z - 10 m`) BEFORE
    taking the percentile so floating sky-ghost sheets can never poison bare-earth cells.
    """
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    hdr = parse_ply_header(ply_path)
    v_el = next((e for e in hdr["elements"] if e["name"] == "vertex"), None)
    n_tot = int(v_el["count"]) if v_el is not None else 0
    if n_tot == 0:
        return np.full((ny, nx), np.nan, dtype=np.float32), np.zeros((ny, nx), dtype=bool)
    stride = max(1, n_tot // max(1, int(max_points)))

    cell_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []
    for chunk in iter_ply_vertex_chunks(ply_path):
        if stride > 1:
            chunk = chunk[::stride]
        x = chunk["x"]
        y = chunk["y"]
        z = chunk["z"]
        ix = np.floor((x - x0) / res).astype(np.int64)
        iy = np.floor((y - y0) / res).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(z)
        if not np.any(ok):
            continue
        if max_z_grid is not None:
            ok_idx = np.flatnonzero(ok)
            z_cap = max_z_grid[iy[ok_idx], ix[ok_idx]]
            keep = (~np.isfinite(z_cap)) | (z[ok_idx] <= z_cap)
            ok_idx = ok_idx[keep]
            if len(ok_idx) == 0:
                continue
            cell_chunks.append((iy[ok_idx] * nx + ix[ok_idx]).astype(np.int32))
            z_chunks.append(z[ok_idx].astype(np.float32))
        else:
            cell_chunks.append((iy[ok] * nx + ix[ok]).astype(np.int32))
            z_chunks.append(z[ok].astype(np.float32))

    if not cell_chunks:
        return np.full((ny, nx), np.nan, dtype=np.float32), np.zeros((ny, nx), dtype=bool)

    cells = np.concatenate(cell_chunks)
    zs = np.concatenate(z_chunks)
    order = np.lexsort((zs, cells))
    cells_s = cells[order]
    zs_s = zs[order]

    breaks = np.flatnonzero(np.diff(cells_s)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(cells_s)]))
    counts = ends - starts
    u_cells = cells_s[starts]
    q = float(np.clip(percentile, 0.0, 100.0)) / 100.0
    zp = zs_s[starts + np.floor((counts - 1) * q).astype(np.int64)]

    out = np.full(nx * ny, np.nan, dtype=np.float32)
    out[u_cells] = zp
    out_2d = out.reshape(ny, nx)
    return out_2d, np.isfinite(out_2d)


# ---------------------------------------------------------------------------
# Grid Helpers, Local Ground Surface, and Survey Core Mask
# ---------------------------------------------------------------------------
def build_grid_spec(
    xs: np.ndarray,
    ys: np.ndarray,
    res: float = 0.5,
    pad_m: float = 5.0,
) -> dict[str, Any]:
    """Define a regular grid covering the 0.2–99.8% spatial extent of points."""
    x_lo, x_hi = np.percentile(xs, [0.2, 99.8])
    y_lo, y_hi = np.percentile(ys, [0.2, 99.8])
    x0 = math.floor((float(x_lo) - pad_m) / res) * res
    y0 = math.floor((float(y_lo) - pad_m) / res) * res
    x1 = math.ceil((float(x_hi) + pad_m) / res) * res
    y1 = math.ceil((float(y_hi) + pad_m) / res) * res
    nx = max(1, int(round((x1 - x0) / res)))
    ny = max(1, int(round((y1 - y0) / res)))
    return {"x0": x0, "y0": y0, "res": float(res), "nx": nx, "ny": ny}


def accumulate_ply_to_grid(
    ply_path: Path,
    grid: dict[str, Any],
    *,
    compute_exg: bool = True,
    max_z_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Stream a binary PLY point cloud onto the 0.5 m grid in pure NumPy.

    When `max_z_grid` is provided, points above `max_z_grid[iy, ix]` (floating sky-ghosts)
    are excluded from grid elevations/counts so they cannot inflate `core_mask` or poison
    canopy/ground height classification, while still being counted in `sky_ghost_points`.
    """
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    n_cells = nx * ny
    counts = np.zeros(n_cells, dtype=np.int32)
    z_max = np.full(n_cells, -np.inf, dtype=np.float32)
    z_min = np.full(n_cells, np.inf, dtype=np.float32)
    z_sum = np.zeros(n_cells, dtype=np.float64)
    views_sum = np.zeros(n_cells, dtype=np.float64)
    exg_sum = np.zeros(n_cells, dtype=np.float64)

    total_pts = 0
    sky_ghost_pts = 0
    has_views = False
    has_rgb = False
    total_views = 0.0

    for chunk in iter_ply_vertex_chunks(ply_path):
        total_pts += len(chunk)
        names = chunk.dtype.names or ()
        if not has_views and "views" in names:
            has_views = True
        if not has_rgb and ("red" in names and "green" in names and "blue" in names):
            has_rgb = True

        x = chunk["x"]
        y = chunk["y"]
        z = chunk["z"]
        ix = np.floor((x - x0) / res).astype(np.int64)
        iy = np.floor((y - y0) / res).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(z)
        if not np.any(ok):
            continue
        if max_z_grid is not None:
            ok_idx = np.flatnonzero(ok)
            z_cap = max_z_grid[iy[ok_idx], ix[ok_idx]]
            is_sky_pt = np.isfinite(z_cap) & (z[ok_idx] > z_cap)
            sky_ghost_pts += int(is_sky_pt.sum())
            keep_idx = ok_idx[~is_sky_pt]
            if len(keep_idx) == 0:
                continue
            flat = iy[keep_idx] * nx + ix[keep_idx]
            zk = z[keep_idx].astype(np.float32, copy=False)
            sel = keep_idx
        else:
            flat = iy[ok] * nx + ix[ok]
            zk = z[ok].astype(np.float32, copy=False)
            sel = ok

        counts += np.bincount(flat, minlength=n_cells).astype(np.int32)
        np.maximum.at(z_max, flat, zk)
        np.minimum.at(z_min, flat, zk)
        z_sum += np.bincount(flat, weights=zk, minlength=n_cells)
        if has_views:
            vk = chunk["views"][sel].astype(np.float64)
            views_sum += np.bincount(flat, weights=vk, minlength=n_cells)
            total_views += float(vk.sum())
        if compute_exg and has_rgb:
            r = chunk["red"][sel].astype(np.float32)
            g = chunk["green"][sel].astype(np.float32)
            b = chunk["blue"][sel].astype(np.float32)
            exg = 2.0 * g - r - b
            exg_sum += np.bincount(flat, weights=exg, minlength=n_cells)

    counts_2d = counts.reshape(ny, nx)
    valid = counts_2d > 0
    z_max_2d = np.where(valid, z_max.reshape(ny, nx), np.nan).astype(np.float32)
    z_min_2d = np.where(valid, z_min.reshape(ny, nx), np.nan).astype(np.float32)
    z_mean_2d = np.where(valid, (z_sum / np.maximum(counts, 1)).reshape(ny, nx), np.nan).astype(np.float32)
    views_mean_2d = (
        np.where(valid, (views_sum / np.maximum(counts, 1)).reshape(ny, nx), np.nan).astype(np.float32)
        if has_views
        else None
    )
    exg_mean_2d = (
        np.where(valid, (exg_sum / np.maximum(counts, 1)).reshape(ny, nx), np.nan).astype(np.float32)
        if (compute_exg and has_rgb)
        else None
    )
    kept_pts = max(1, total_pts - sky_ghost_pts)
    return {
        "total_points": int(total_pts),
        "sky_ghost_points": int(sky_ghost_pts),
        "counts": counts_2d,
        "valid": valid,
        "z_max": z_max_2d,
        "z_min": z_min_2d,
        "z_mean": z_mean_2d,
        "views_mean": views_mean_2d,
        "exg_mean": exg_mean_2d,
        "has_views": has_views,
        "has_rgb": has_rgb,
        "global_mean_views": round(total_views / kept_pts, 3) if has_views else None,
    }


def compute_masked_cell_quantiles_ply(
    ply_path: Path,
    grid: dict[str, Any],
    cell_mask: np.ndarray,
    *,
    max_points: int = 12_000_000,
    max_z_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact per-cell Z quantiles (p10, p50, p90, p95) inside `cell_mask`.

    When `max_z_grid` is provided, excludes sky-ghost points above `max_z_grid[iy, ix]`
    so floating sheets above real trees can never inflate canopy thickness or treetop p95.
    """
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    mask_flat = cell_mask.ravel()
    if not np.any(mask_flat):
        return {"n_cells": 0}

    cell_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []
    collected = 0
    for chunk in iter_ply_vertex_chunks(ply_path):
        x = chunk["x"]
        y = chunk["y"]
        z = chunk["z"]
        ix = np.floor((x - x0) / res).astype(np.int64)
        iy = np.floor((y - y0) / res).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(z)
        if not np.any(ok):
            continue
        ix_ok = ix[ok]
        iy_ok = iy[ok]
        flat = iy_ok * nx + ix_ok
        in_m = mask_flat[flat]
        if not np.any(in_m):
            continue
        z_m = z[ok][in_m].astype(np.float32)
        f_m = flat[in_m].astype(np.int32)
        if max_z_grid is not None:
            z_cap = max_z_grid[iy_ok[in_m], ix_ok[in_m]]
            keep = (~np.isfinite(z_cap)) | (z_m <= z_cap)
            if not np.any(keep):
                continue
            f_m = f_m[keep]
            z_m = z_m[keep]
        cell_chunks.append(f_m)
        z_chunks.append(z_m)
        collected += len(f_m)

    if collected == 0:
        return {"n_cells": 0}

    cells = np.concatenate(cell_chunks)
    zs = np.concatenate(z_chunks)
    if len(cells) > max_points:
        stride = max(1, len(cells) // max_points)
        cells = cells[::stride]
        zs = zs[::stride]

    order = np.lexsort((zs, cells))
    cells_s = cells[order]
    zs_s = zs[order]

    # Segment boundaries per unique cell
    breaks = np.flatnonzero(np.diff(cells_s)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(cells_s)]))
    counts = ends - starts
    # Require >= 3 points per cell for meaningful vertical spread
    good = counts >= 3
    if not np.any(good):
        return {"n_cells": 0}

    s_g = starts[good]
    c_g = counts[good]
    u_cells = cells_s[s_g]
    p10 = zs_s[s_g + ((c_g - 1) * 0.10).astype(np.int64)]
    p50 = zs_s[s_g + ((c_g - 1) * 0.50).astype(np.int64)]
    p90 = zs_s[s_g + ((c_g - 1) * 0.90).astype(np.int64)]
    p95 = zs_s[s_g + ((c_g - 1) * 0.95).astype(np.int64)]
    thick = p90 - p10

    z_p95_map = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p95_map[u_cells] = p95
    thick_map = np.full(nx * ny, np.nan, dtype=np.float32)
    thick_map[u_cells] = thick

    return {
        "n_cells": int(len(u_cells)),
        "thickness_p90_p10_m": {
            "median": round(float(np.median(thick)), 3),
            "p75": round(float(np.percentile(thick, 75)), 3),
            "p90": round(float(np.percentile(thick, 90)), 3),
            "mean": round(float(np.mean(thick)), 3),
        },
        "z_p95_map": z_p95_map.reshape(ny, nx),
        "thickness_map": thick_map.reshape(ny, nx),
    }


def estimate_local_ground_surface(
    z_surface_grid: np.ndarray,
    valid_mask: np.ndarray,
    res: float = 0.5,
    open_diameter_m: float = 22.0,
    trend_sigma_m: float = 30.0,
    *,
    max_z_grid: np.ndarray | None = None,
    high_outlier_margin_m: float = 20.0,
    low_outlier_margin_m: float = 12.0,
) -> np.ndarray:
    """Estimate smooth bare-earth ground elevation via outlier-immune detrended opening.

    1. Masks out invalid cells and optional ceiling violations (`z > max_z_grid`, e.g.
       `local_cam_z - 10 m`), then downsamples to 2 m blocks (median Z per block).
    2. Computes an outlier-immune coarse terrain trend via 2D median filtering (~48 m)
       and rejects floating sky-ghost curtains (`> trend0 + high_outlier_margin_m`) and
       deep underground pits (`< trend0 - low_outlier_margin_m`) before fitting the smooth
       terrain trend.
    3. Suppresses isolated deep negative spikes via a `3x3` median floor (without filling
       real ditches/gullies) before detrended morphological opening (`open_diameter_m`),
       preserving flat & sloped terrain to centimeters while stripping trees, buildings,
       sky-ghosts, and sub-ground outliers.
    """
    ny, nx = z_surface_grid.shape
    v = valid_mask & np.isfinite(z_surface_grid)
    if max_z_grid is not None:
        v = v & ((~np.isfinite(max_z_grid)) | (z_surface_grid <= max_z_grid))

    factor = max(1, int(round(2.0 / res)))
    cy = (ny + factor - 1) // factor
    cx = (nx + factor - 1) // factor

    pad_y = cy * factor - ny
    pad_x = cx * factor - nx
    z_pad = np.pad(
        np.where(v, z_surface_grid, np.nan).astype(np.float32),
        ((0, pad_y), (0, pad_x)),
        constant_values=np.nan,
    )
    z_blk = z_pad.reshape(cy, factor, cx, factor).transpose(0, 2, 1, 3).reshape(cy, cx, factor * factor)
    coarse_valid = np.any(np.isfinite(z_blk), axis=2)
    if not np.any(coarse_valid):
        return np.zeros((ny, nx), dtype=np.float32)

    coarse_med = np.full((cy, cx), np.nan, dtype=np.float32)
    with np.errstate(all="ignore"):
        coarse_med[coarse_valid] = np.nanmedian(z_blk[coarse_valid], axis=1)

    # Fill missing coarse cells by nearest valid neighbor
    _, nearest = ndimage.distance_transform_edt(~coarse_valid, return_indices=True)
    coarse_filled = coarse_med[nearest[0], nearest[1]].astype(np.float32)

    # Pass 1: Outlier-immune coarse terrain trend via median filter so floating sky-ghost
    # blobs or deep outlier pits can never pull the Gaussian trend away from true bare earth.
    coarse_res = res * factor
    if min(cy, cx) > 32:
        sub = max(1, int(round(8.0 / coarse_res)))
        sc_y = max(1, cy // sub)
        sc_x = max(1, cx // sub)
        small = cv2.resize(coarse_filled, (sc_x, sc_y), interpolation=cv2.INTER_AREA).astype(np.float32)
        med_k = max(3, int(round(48.0 / (coarse_res * sub))) | 1)
        small_med = ndimage.median_filter(small, size=med_k, mode="nearest")
        trend0 = cv2.resize(small_med, (cx, cy), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        med_k = max(3, min(25, (min(cy, cx) - 1) | 1))
        trend0 = ndimage.median_filter(coarse_filled, size=med_k, mode="nearest").astype(np.float32)
    trend0 = ndimage.gaussian_filter(trend0, sigma=max(1.0, trend_sigma_m / coarse_res))

    inlier = (
        coarse_valid
        & (coarse_med <= (trend0 + float(high_outlier_margin_m)))
        & (coarse_med >= (trend0 - float(low_outlier_margin_m)))
    )
    if np.any(inlier):
        _, near2 = ndimage.distance_transform_edt(~inlier, return_indices=True)
        coarse_clean = coarse_med[near2[0], near2[1]].astype(np.float32)
    else:
        coarse_clean = coarse_filled

    # Pass 2: Detrend rolling terrain first so morphological opening never drags downhill on slopes
    trend = ndimage.gaussian_filter(coarse_clean, sigma=max(1.0, trend_sigma_m / coarse_res))
    resid = coarse_clean - trend
    # Suppress isolated deep negative spikes without filling real ditches/gullies
    resid_med3 = ndimage.median_filter(resid, size=3, mode="nearest")
    resid_no_pit = np.maximum(resid, resid_med3 - 1.5)

    open_px = max(3, int(round(open_diameter_m / coarse_res)) | 1)
    y_k, x_k = np.ogrid[-open_px // 2 : open_px // 2 + 1, -open_px // 2 : open_px // 2 + 1]
    disk = (x_k * x_k + y_k * y_k) <= (open_px / 2.0) ** 2
    g_resid = ndimage.gaussian_filter(ndimage.grey_opening(resid_no_pit, footprint=disk).astype(np.float32), sigma=2.0)
    ground_coarse = (trend + g_resid).astype(np.float32)

    # Bilinear upsample back to (ny, nx)
    ground_full = cv2.resize(ground_coarse, (nx, ny), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return ground_full


def sample_dtm_and_slope_to_grid(
    dtm_path: Path,
    grid: dict[str, Any],
    origin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Bilinearly sample an external GeoTIFF/GPKG DTM and its terrain slope (deg) onto the local grid.

    Terrain slope is computed in degrees via central finite differences on the native DTM
    raster grid using its actual metric pixel spacing `(dx, dy)`, then bilinearly sampled
    at exact pixel centers onto the local `(ny, nx)` grid.
    """
    if rasterio is None or not dtm_path.is_file():
        return None
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    ox, oy = float(origin[0]), float(origin[1])
    # UTM bounds of our grid
    e_min = ox + x0
    e_max = ox + x0 + nx * res
    n_min = oy + y0
    n_max = oy + y0 + ny * res

    try:
        with rasterio.open(dtm_path) as ds:
            b = ds.bounds
            if e_max <= b.left or e_min >= b.right or n_max <= b.bottom or n_min >= b.top:
                return None
            r0, c0 = ds.index(e_min, n_max)
            r1, c1 = ds.index(e_max, n_min)
            r_lo = max(0, min(r0, r1) - 3)
            r_hi = min(ds.height, max(r0, r1) + 4)
            c_lo = max(0, min(c0, c1) - 3)
            c_hi = min(ds.width, max(c0, c1) + 4)
            if r_hi <= r_lo or c_hi <= c_lo:
                return None
            win = Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
            arr = ds.read(1, window=win).astype(np.float64)
            if ds.nodata is not None:
                arr = np.where(arr == ds.nodata, np.nan, arr)
            if not np.any(np.isfinite(arr)):
                return None
            w_tf = ds.window_transform(win)

            # Fill isolated nodata via nearest finite neighbor so gradients have no artificial step
            nan_mask = ~np.isfinite(arr)
            if np.any(nan_mask):
                _, nearest_idx = ndimage.distance_transform_edt(nan_mask, return_indices=True)
                arr_clean = arr[tuple(nearest_idx)]
            else:
                arr_clean = arr

            # Actual pixel spacing (dx, dy) in meters on the DTM raster grid
            dx_m = math.hypot(float(w_tf.a), float(w_tf.d))
            dy_m = math.hypot(float(w_tf.b), float(w_tf.e))
            if ds.crs is not None and ds.crs.is_geographic:
                lat_mid = 0.5 * (n_min + n_max)
                dy_m *= 111320.0
                dx_m *= 111320.0 * max(math.cos(math.radians(lat_mid)), 1e-6)
            dx_m = max(dx_m, 1e-6)
            dy_m = max(dy_m, 1e-6)

            # Central finite differences on native DTM grid -> slope in degrees
            dz_drow = (
                np.gradient(arr_clean, dy_m, axis=0)
                if arr_clean.shape[0] >= 2
                else np.zeros_like(arr_clean)
            )
            dz_dcol = (
                np.gradient(arr_clean, dx_m, axis=1)
                if arr_clean.shape[1] >= 2
                else np.zeros_like(arr_clean)
            )
            slope_deg_arr = np.degrees(np.arctan(np.hypot(dz_dcol, dz_drow)))

            # Use coarse 2 m grid only when DTM pixels are much coarser than local grid;
            # keep native local grid when DTM is fine (e.g. <= 2 m synthetic/LiDAR DTMs).
            coarse_target = min(2.0, 0.5 * min(dx_m, dy_m))
            step = max(1, int(round(coarse_target / res)))
            nx_c = max(1, (nx + step - 1) // step) if step > 1 else nx
            ny_c = max(1, (ny + step - 1) // step) if step > 1 else ny

            # Align coarse pixel centers exactly to OpenCV cv2.resize geometry
            xs_c = ox + x0 + (np.arange(nx_c, dtype=np.float64) + 0.5) * (nx / nx_c) * res
            ys_c = oy + y0 + (np.arange(ny_c, dtype=np.float64) + 0.5) * (ny / ny_c) * res
            ee, nn = np.meshgrid(xs_c, ys_c)
            inv = ~w_tf
            cols_f, rows_f = inv * (ee, nn)
            # Pixel-center convention (GDAL AREA_OR_POINT=Area): pixel (r, c) center is (c+0.5, r+0.5)
            coords = [rows_f - 0.5, cols_f - 0.5]
            dtm_c = ndimage.map_coordinates(arr_clean, coords, order=1, mode="nearest").astype(np.float32)
            slope_c = ndimage.map_coordinates(slope_deg_arr, coords, order=1, mode="nearest").astype(np.float32)
            if nx_c != nx or ny_c != ny:
                dtm_full = cv2.resize(dtm_c, (nx, ny), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                slope_full = cv2.resize(slope_c, (nx, ny), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            else:
                dtm_full = dtm_c
                slope_full = slope_c
            return dtm_full, slope_full
    except Exception:
        return None


def sample_dtm_to_grid(
    dtm_path: Path,
    grid: dict[str, Any],
    origin: np.ndarray,
) -> np.ndarray | None:
    """Bilinearly sample an external GeoTIFF/GPKG DTM onto the local 0.5 m grid."""
    res_pair = sample_dtm_and_slope_to_grid(dtm_path, grid, origin)
    return res_pair[0] if res_pair is not None else None


def _fit_robust_plane_tilt(
    e_coords: np.ndarray,
    n_coords: np.ndarray,
    dz_vals: np.ndarray,
    slope_deg: np.ndarray,
) -> dict[str, Any]:
    """Fit `dz = a*(E - E0) + b*(N - N0) + c` via Huber + Tukey biweight IRLS.

    Prefers `slope < 10 deg` cells when >= 50 are available, falling back to all cells
    otherwise so steep-slope artifacts, canopy, and outlier spikes do not bias the tilt.
    """
    n_all = len(dz_vals)
    if n_all < 3:
        return {
            "tilt_deg": None,
            "slope_e_m_per_km": None,
            "slope_n_m_per_km": None,
            "offset_m": None,
            "n_cells_used": 0,
        }

    flat_mask = slope_deg < 10.0
    if int(np.sum(flat_mask)) >= 50:
        e_use = e_coords[flat_mask]
        n_use = n_coords[flat_mask]
        y = dz_vals[flat_mask]
    else:
        e_use = e_coords
        n_use = n_coords
        y = dz_vals

    e0 = float(np.mean(e_use))
    n0 = float(np.mean(n_use))
    de = e_use - e0
    dn = n_use - n0
    A = np.column_stack([de, dn, np.ones_like(de)])

    def _solve_weighted(weights: np.ndarray) -> np.ndarray:
        Aw = A * weights[:, None]
        AtWA = Aw.T @ A
        AtWy = Aw.T @ y
        try:
            return np.linalg.solve(AtWA, AtWy)
        except np.linalg.LinAlgError:
            sw = np.sqrt(np.maximum(weights, 0.0))
            beta_ls, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
            return beta_ls

    # Robust initial guess: trim extreme raw outliers (>3.5*MAD or top/bottom 5%)
    med_y = float(np.median(y))
    mad_y = 1.4826 * float(np.median(np.abs(y - med_y)))
    keep = np.abs(y - med_y) <= max(3.5 * mad_y, 2.0)
    if int(np.sum(keep)) < max(3, int(0.5 * len(y))):
        lo, hi = np.percentile(y, [5.0, 95.0])
        keep = (y >= lo) & (y <= hi)
    if int(np.sum(keep)) < 3:
        keep = np.ones(len(y), dtype=bool)
    beta = _solve_weighted(keep.astype(np.float64))

    # Stage 1: Globally convergent Huber IRLS
    for _ in range(10):
        r = y - A @ beta
        r_med = float(np.median(r))
        sigma = max(1.4826 * float(np.median(np.abs(r - r_med))), 1e-4)
        delta = 1.345 * sigma
        ar = np.abs(r)
        w = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
        beta_new = _solve_weighted(w)
        if float(np.max(np.abs(beta_new - beta))) < 1e-9:
            beta = beta_new
            break
        beta = beta_new

    # Stage 2: Redescending Tukey biweight IRLS to completely reject asymmetric spikes/canopy
    w_final = np.ones(len(y), dtype=np.float64)
    for _ in range(6):
        r = y - A @ beta
        r_med = float(np.median(r))
        sigma = max(1.4826 * float(np.median(np.abs(r - r_med))), 1e-4)
        c_tuk = 4.685 * sigma
        u = r / c_tuk
        w_tuk = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
        if int(np.sum(w_tuk > 0.0)) < max(3, int(0.3 * len(y))):
            break
        beta_new = _solve_weighted(w_tuk)
        w_final = w_tuk
        if float(np.max(np.abs(beta_new - beta))) < 1e-9:
            beta = beta_new
            break
        beta = beta_new

    a, b, c = float(beta[0]), float(beta[1]), float(beta[2])
    tilt_deg = math.degrees(math.atan(math.hypot(a, b)))
    n_used = int(np.sum(w_final > 0.0))
    return {
        "tilt_deg": round(tilt_deg, 4),
        "slope_e_m_per_km": round(a * 1000.0, 3),
        "slope_n_m_per_km": round(b * 1000.0, 3),
        "offset_m": round(c, 3),
        "n_cells_used": n_used,
    }


def compute_dtm_check(
    verts: np.ndarray,
    faces: np.ndarray,
    dtm_z: np.ndarray,
    local_ground_z: np.ndarray,
    core_mask: np.ndarray,
    grid: dict[str, Any],
    *,
    dtm_path: Path | None = None,
    dtm_slope_deg: np.ndarray | None = None,
) -> dict[str, Any]:
    """Independent datum-aligned `mesh - DTM` and `local_ground_z - DTM` cross-check,
    with slope-stratified residuals and robust global 2D plane tilt."""
    if len(verts) == 0 or len(faces) == 0 or dtm_z is None:
        return {"available": False}
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    cx = (p0[:, 0] + p1[:, 0] + p2[:, 0]) * (1.0 / 3.0)
    cy = (p0[:, 1] + p1[:, 1] + p2[:, 1]) * (1.0 / 3.0)
    cz = (p0[:, 2] + p1[:, 2] + p2[:, 2]) * (1.0 / 3.0)
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0).astype(np.float64), axis=1)

    ix = np.floor((cx - x0) / res).astype(np.int64)
    iy = np.floor((cy - y0) / res).astype(np.int64)
    in_g = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(cz)
    if not np.any(in_g):
        return {"available": False}

    dtm_f = dtm_z[iy[in_g], ix[in_g]].astype(np.float64)
    cz_f = cz[in_g].astype(np.float64)
    a_f = areas[in_g]
    fin = np.isfinite(dtm_f) & np.isfinite(cz_f)
    if not np.any(fin):
        return {"available": False}

    raw_diff = cz_f[fin] - dtm_f[fin]
    datum_offset_m = float(np.median(raw_diff))
    dz = raw_diff - datum_offset_m
    a_fin = a_f[fin]

    out: dict[str, Any] = {
        "available": True,
        "dtm_path": str(dtm_path) if dtm_path is not None else None,
        "datum_offset_m": round(datum_offset_m, 3),
        "mesh_vs_dtm_p01_m": round(float(np.percentile(dz, 1)), 2),
        "mesh_vs_dtm_p99_m": round(float(np.percentile(dz, 99)), 2),
        "mesh_below_dtm_5m_ha": round(float(a_fin[dz < -5.0].sum()) / 1e4, 4),
        "mesh_above_dtm_40m_ha": round(float(a_fin[dz > 40.0].sum()) / 1e4, 4),
    }

    g_m = core_mask & np.isfinite(local_ground_z) & np.isfinite(dtm_z)
    if np.any(g_m):
        g_raw = local_ground_z[g_m].astype(np.float64) - dtm_z[g_m].astype(np.float64)
        g_off = float(np.median(g_raw))
        g_err = np.abs(g_raw - g_off)
        out["ground_est_vs_dtm_max_err_m"] = round(float(np.max(g_err)), 2)
        out["ground_est_vs_dtm_p99_err_m"] = round(float(np.percentile(g_err, 99)), 2)
        out["ground_est_vs_dtm_p50_err_m"] = round(float(np.median(g_err)), 2)
    else:
        out["ground_est_vs_dtm_max_err_m"] = None

    # Resolve DTM slope grid (prefer native-DTM central differences; fallback to dtm_z grid)
    if dtm_slope_deg is not None and dtm_slope_deg.shape == (ny, nx):
        slope_grid = dtm_slope_deg.astype(np.float64)
    else:
        dtm_f64 = dtm_z.astype(np.float64)
        nan_m = ~np.isfinite(dtm_f64)
        if np.any(nan_m) and np.any(~nan_m):
            _, near_idx = ndimage.distance_transform_edt(nan_m, return_indices=True)
            dtm_clean = dtm_f64[tuple(near_idx)]
        else:
            dtm_clean = np.nan_to_num(dtm_f64, nan=0.0)
        dz_dy = np.gradient(dtm_clean, float(res), axis=0) if ny >= 2 else np.zeros_like(dtm_clean)
        dz_dx = np.gradient(dtm_clean, float(res), axis=1) if nx >= 2 else np.zeros_like(dtm_clean)
        slope_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
        slope_grid[nan_m] = np.nan

    # Aggregate mesh elevation per local grid cell (area-weighted face centroids, with
    # vertex/edge-midpoint fallback only for uncovered cells on coarser meshes).
    n_cells = nx * ny
    flat_c = iy[in_g] * nx + ix[in_g]
    w_c = np.maximum(a_f, 1e-12)
    w_sum = np.bincount(flat_c, weights=w_c, minlength=n_cells)
    zw_sum = np.bincount(flat_c, weights=cz_f * w_c, minlength=n_cells)
    has_cell = w_sum > 0.0
    mesh_z_flat = np.full(n_cells, np.nan, dtype=np.float64)
    mesh_z_flat[has_cell] = zw_sum[has_cell] / w_sum[has_cell]

    # Fill cells spanned by coarse triangles without centroids (e.g. 1 m quads on 0.5 m grid)
    if np.any(~has_cell):
        p0_g = p0[in_g]
        p1_g = p1[in_g]
        p2_g = p2[in_g]
        aux_sum = np.zeros(n_cells, dtype=np.float64)
        aux_cnt = np.zeros(n_cells, dtype=np.int64)
        for pts_sample in (
            p0_g,
            p1_g,
            p2_g,
            0.5 * (p0_g + p1_g),
            0.5 * (p1_g + p2_g),
            0.5 * (p2_g + p0_g),
        ):
            sx = np.floor((pts_sample[:, 0] - x0) / res).astype(np.int64)
            sy = np.floor((pts_sample[:, 1] - y0) / res).astype(np.int64)
            sz = pts_sample[:, 2].astype(np.float64)
            ok_s = (sx >= 0) & (sx < nx) & (sy >= 0) & (sy < ny) & np.isfinite(sz)
            if np.any(ok_s):
                sf = sy[ok_s] * nx + sx[ok_s]
                need = ~has_cell[sf]
                if np.any(need):
                    sf_n = sf[need]
                    aux_sum += np.bincount(sf_n, weights=sz[ok_s][need], minlength=n_cells)
                    aux_cnt += np.bincount(sf_n, minlength=n_cells)
        fill_m = (~has_cell) & (aux_cnt > 0)
        if np.any(fill_m):
            mesh_z_flat[fill_m] = aux_sum[fill_m] / aux_cnt[fill_m]
            has_cell[fill_m] = True

    mesh_z_grid = mesh_z_flat.reshape(ny, nx)
    cell_valid = has_cell.reshape(ny, nx) & np.isfinite(dtm_z) & np.isfinite(slope_grid)
    if core_mask is not None and np.any(cell_valid & core_mask):
        cell_valid = cell_valid & core_mask

    cell_area = float(res) * float(res)
    if np.any(cell_valid):
        vy, vx = np.nonzero(cell_valid)
        z_mesh_v = mesh_z_grid[vy, vx]
        z_dtm_v = dtm_z[vy, vx].astype(np.float64)
        slope_v = slope_grid[vy, vx]
        raw_cell_diff = z_mesh_v - z_dtm_v
        dz_cell = raw_cell_diff - datum_offset_m

        def _stratum_stats(mask: np.ndarray) -> dict[str, Any]:
            cnt = int(np.sum(mask))
            if cnt == 0:
                return {
                    "count": 0,
                    "area_ha": 0.0,
                    "med_m": None,
                    "std_m": None,
                    "p01_m": None,
                    "p99_m": None,
                    "frac_gt5m_below": None,
                }
            d = dz_cell[mask]
            return {
                "count": cnt,
                "area_ha": round(float(cnt) * cell_area / 1e4, 4),
                "med_m": round(float(np.median(d)), 3),
                "std_m": round(float(np.std(d)), 3),
                "p01_m": round(float(np.percentile(d, 1)), 2),
                "p99_m": round(float(np.percentile(d, 99)), 2),
                "frac_gt5m_below": round(float(np.mean(d < -5.0)), 4),
            }

        dtm_relief_m = round(float(np.percentile(z_dtm_v, 99) - np.percentile(z_dtm_v, 1)), 2)
        out["slope_strata"] = {
            "flat_lt5deg": _stratum_stats(slope_v < 5.0),
            "moderate_5_20deg": _stratum_stats((slope_v >= 5.0) & (slope_v < 20.0)),
            "steep_ge20deg": _stratum_stats(slope_v >= 20.0),
            "dtm_relief_m": dtm_relief_m,
        }

        e_cell = x0 + (vx.astype(np.float64) + 0.5) * res
        n_cell = y0 + (vy.astype(np.float64) + 0.5) * res
        out["plane_tilt"] = _fit_robust_plane_tilt(e_cell, n_cell, raw_cell_diff, slope_v)
    else:
        empty_stratum = {
            "count": 0,
            "area_ha": 0.0,
            "med_m": None,
            "std_m": None,
            "p01_m": None,
            "p99_m": None,
            "frac_gt5m_below": None,
        }
        out["slope_strata"] = {
            "flat_lt5deg": dict(empty_stratum),
            "moderate_5_20deg": dict(empty_stratum),
            "steep_ge20deg": dict(empty_stratum),
            "dtm_relief_m": None,
        }
        out["plane_tilt"] = {
            "tilt_deg": None,
            "slope_e_m_per_km": None,
            "slope_n_m_per_km": None,
            "offset_m": None,
            "n_cells_used": 0,
        }

    return out


def build_survey_core_mask(
    support_mask: np.ndarray,
    res: float = 0.5,
    close_radius_m: float = 5.0,
    erode_margin_m: float = 10.0,
) -> np.ndarray:
    """Build interior survey-core mask: close small gaps, fill interior holes, keep main
    component, and erode inward so outer ragged borders are never counted as interior holes."""
    if not np.any(support_mask):
        return np.zeros_like(support_mask, dtype=bool)
    r_close = max(1, int(round(close_radius_m / res)))
    y, x = np.ogrid[-r_close : r_close + 1, -r_close : r_close + 1]
    disk_close = (x * x + y * y) <= r_close * r_close
    closed = ndimage.binary_closing(support_mask, structure=disk_close)
    filled = ndimage.binary_fill_holes(closed)

    lbl, n_comp = ndimage.label(filled)
    if n_comp > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        filled = lbl == int(np.argmax(sizes))

    # Erode inward via distance transform (much faster than large structuring element)
    erode_px = erode_margin_m / res
    dist = ndimage.distance_transform_edt(filled)
    core = dist >= erode_px
    if not np.any(core):
        # Tiny synthetic test fallback: erode by 1 cell
        core = ndimage.binary_erosion(filled, iterations=1)
    return core.astype(bool)


# ---------------------------------------------------------------------------
# Fast Exact Mesh Rasterizer & Topology Analysis
# ---------------------------------------------------------------------------
def _rasterize_face_subset_mask(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    f_idx: np.ndarray,
    *,
    x0: float,
    y0: float,
    res: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Fast boolean 2D coverage rasterization for a subset of triangle indices `f_idx`."""
    cov = np.zeros((ny, nx), dtype=bool)
    if len(f_idx) == 0:
        return cov
    px0 = (p0[f_idx, 0] - x0) / res
    py0 = (p0[f_idx, 1] - y0) / res
    px1 = (p1[f_idx, 0] - x0) / res
    py1 = (p1[f_idx, 1] - y0) / res
    px2 = (p2[f_idx, 0] - x0) / res
    py2 = (p2[f_idx, 1] - y0) / res

    ix_lo = np.floor(np.minimum(np.minimum(px0, px1), px2)).astype(np.int32)
    ix_hi = np.floor(np.maximum(np.maximum(px0, px1), px2)).astype(np.int32)
    iy_lo = np.floor(np.minimum(np.minimum(py0, py1), py2)).astype(np.int32)
    iy_hi = np.floor(np.maximum(np.maximum(py0, py1), py2)).astype(np.int32)

    in_b = (ix_hi >= 0) & (ix_lo < nx) & (iy_hi >= 0) & (iy_lo < ny)
    if not np.any(in_b):
        return cov
    px0, py0 = px0[in_b], py0[in_b]
    px1, py1 = px1[in_b], py1[in_b]
    px2, py2 = px2[in_b], py2[in_b]
    ix_lo, ix_hi = np.clip(ix_lo[in_b], 0, nx - 1), np.clip(ix_hi[in_b], 0, nx - 1)
    iy_lo, iy_hi = np.clip(iy_lo[in_b], 0, ny - 1), np.clip(iy_hi[in_b], 0, ny - 1)

    cov_flat = cov.ravel()
    pcx = (px0 + px1 + px2) * (1.0 / 3.0)
    pcy = (py0 + py1 + py2) * (1.0 / 3.0)
    for (vx_f, vy_f) in (
        (pcx, pcy),
        (px0, py0),
        (px1, py1),
        (px2, py2),
        (0.5 * (px0 + px1), 0.5 * (py0 + py1)),
        (0.5 * (px1 + px2), 0.5 * (py1 + py2)),
        (0.5 * (px2 + px0), 0.5 * (py2 + py0)),
    ):
        vix = np.floor(vx_f).astype(np.int64)
        viy = np.floor(vy_f).astype(np.int64)
        ok_v = (vix >= 0) & (vix < nx) & (viy >= 0) & (viy < ny)
        if np.any(ok_v):
            cov_flat[viy[ok_v] * nx + vix[ok_v]] = True

    big = ((ix_hi - ix_lo) >= 3) | ((iy_hi - iy_lo) >= 3)
    big_ids = np.flatnonzero(big)
    if len(big_ids) > 0:
        cov_u8 = cov.view(np.uint8)
        for bi in big_ids:
            x_a, x_b = int(ix_lo[bi]), int(ix_hi[bi])
            y_a, y_b = int(iy_lo[bi]), int(iy_hi[bi])
            w = x_b - x_a + 1
            h = y_b - y_a + 1
            pts = np.array(
                [
                    [round((float(px0[bi]) - x_a) * 16), round((float(py0[bi]) - y_a) * 16)],
                    [round((float(px1[bi]) - x_a) * 16), round((float(py1[bi]) - y_a) * 16)],
                    [round((float(px2[bi]) - x_a) * 16), round((float(py2[bi]) - y_a) * 16)],
                ],
                dtype=np.int32,
            )
            sub_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(sub_mask, pts, 1, shift=4)
            ys_hit, xs_hit = np.nonzero(sub_mask)
            if len(ys_hit) > 0:
                cov_u8[y_a + ys_hit, x_a + xs_hit] = 1
    return cov


def rasterize_mesh_to_grid(
    verts: np.ndarray,
    faces: np.ndarray,
    grid: dict[str, Any],
    *,
    local_ground_z: np.ndarray | None = None,
    local_cam_z: np.ndarray | None = None,
    underground_margin_m: float = 5.0,
    sky_margin_m: float = 60.0,
    cam_clearance_m: float = 10.0,
) -> dict[str, Any]:
    """Rasterize 3D mesh triangles onto the 0.5 m grid (exact coverage + height + normal dispersion).

    Filters out underground Poisson balloon faces (`z < local_ground - 5 m`) and floating
    sky-ghost faces (`z > local_ground + sky_margin_m` or `z > local_cam_z - cam_clearance_m`)
    from `covered` so balloons/ghosts do NOT falsely hide holes, while also returning
    `covered_physical` (coverage of ANY finite triangle regardless of height gate).
    """
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    covered = np.zeros((ny, nx), dtype=bool)
    tri_count = np.zeros((ny, nx), dtype=np.int32)
    z_max = np.full((ny, nx), -np.inf, dtype=np.float32)
    z_min = np.full((ny, nx), np.inf, dtype=np.float32)
    nz_sum = np.zeros((ny, nx), dtype=np.float64)
    nz2_sum = np.zeros((ny, nx), dtype=np.float64)

    n_faces = len(faces)
    if n_faces == 0 or len(verts) == 0:
        return {
            "covered": covered,
            "covered_physical": covered.copy(),
            "tri_count": tri_count,
            "z_max": np.full((ny, nx), np.nan, dtype=np.float32),
            "z_min": np.full((ny, nx), np.nan, dtype=np.float32),
            "nz_std": np.full((ny, nx), np.nan, dtype=np.float32),
            "n_faces_valid": 0,
            "n_faces_underground": 0,
            "n_faces_sky": 0,
            "face_valid_mask": np.zeros(0, dtype=bool),
        }

    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    cx = (p0[:, 0] + p1[:, 0] + p2[:, 0]) * (1.0 / 3.0)
    cy = (p0[:, 1] + p1[:, 1] + p2[:, 1]) * (1.0 / 3.0)
    cz = (p0[:, 2] + p1[:, 2] + p2[:, 2]) * (1.0 / 3.0)

    # Face normals (unsigned vertical alignment |nz| so flipped normals don't bias)
    e1 = p1 - p0
    e2 = p2 - p0
    cross = np.cross(e1, e2)
    cross_norm = np.linalg.norm(cross, axis=1)
    nz = np.where(cross_norm > 1e-12, np.abs(cross[:, 2]) / np.maximum(cross_norm, 1e-12), 0.0)

    # Filter underground / sky outlier faces relative to local_ground_z and local_cam_z
    c_ix = np.clip(np.floor((cx - x0) / res).astype(np.int64), 0, nx - 1)
    c_iy = np.clip(np.floor((cy - y0) / res).astype(np.int64), 0, ny - 1)
    finite_f = np.isfinite(cx) & np.isfinite(cy) & np.isfinite(cz) & (cross_norm > 1e-12)

    is_under = np.zeros(n_faces, dtype=bool)
    is_sky = np.zeros(n_faces, dtype=bool)
    if local_ground_z is not None:
        g_z = local_ground_z[c_iy, c_ix]
        is_under = finite_f & np.isfinite(g_z) & (cz < (g_z - underground_margin_m))
        is_sky = finite_f & np.isfinite(g_z) & (cz > (g_z + sky_margin_m))
    if local_cam_z is not None:
        cam_z = local_cam_z[c_iy, c_ix]
        is_sky = is_sky | (finite_f & np.isfinite(cam_z) & (cz > (cam_z - cam_clearance_m)))
    valid_f = finite_f & (~is_under) & (~is_sky)
    excl_idx = np.flatnonzero(finite_f & (~valid_f))

    v_idx = np.flatnonzero(valid_f)
    if len(v_idx) == 0:
        cov_phys = _rasterize_face_subset_mask(p0, p1, p2, excl_idx, x0=x0, y0=y0, res=res, nx=nx, ny=ny)
        return {
            "covered": covered,
            "covered_physical": cov_phys,
            "tri_count": tri_count,
            "z_max": np.full((ny, nx), np.nan, dtype=np.float32),
            "z_min": np.full((ny, nx), np.nan, dtype=np.float32),
            "nz_std": np.full((ny, nx), np.nan, dtype=np.float32),
            "n_faces_valid": 0,
            "n_faces_underground": int(is_under.sum()),
            "n_faces_sky": int(is_sky.sum()),
            "face_valid_mask": valid_f,
        }

    # Compute 2D pixel bounding boxes of valid faces
    px0 = (p0[v_idx, 0] - x0) / res
    py0 = (p0[v_idx, 1] - y0) / res
    px1 = (p1[v_idx, 0] - x0) / res
    py1 = (p1[v_idx, 1] - y0) / res
    px2 = (p2[v_idx, 0] - x0) / res
    py2 = (p2[v_idx, 1] - y0) / res

    ix_lo = np.floor(np.minimum(np.minimum(px0, px1), px2)).astype(np.int32)
    ix_hi = np.floor(np.maximum(np.maximum(px0, px1), px2)).astype(np.int32)
    iy_lo = np.floor(np.minimum(np.minimum(py0, py1), py2)).astype(np.int32)
    iy_hi = np.floor(np.maximum(np.maximum(py0, py1), py2)).astype(np.int32)

    in_bounds = (ix_hi >= 0) & (ix_lo < nx) & (iy_hi >= 0) & (iy_lo < ny)
    v_idx = v_idx[in_bounds]
    px0, py0 = px0[in_bounds], py0[in_bounds]
    px1, py1 = px1[in_bounds], py1[in_bounds]
    px2, py2 = px2[in_bounds], py2[in_bounds]
    ix_lo, ix_hi = np.clip(ix_lo[in_bounds], 0, nx - 1), np.clip(ix_hi[in_bounds], 0, nx - 1)
    iy_lo, iy_hi = np.clip(iy_lo[in_bounds], 0, ny - 1), np.clip(iy_hi[in_bounds], 0, ny - 1)

    cz_v = cz[v_idx]
    nz_v = nz[v_idx]
    c_ix_v = c_ix[v_idx]
    c_iy_v = c_iy[v_idx]

    # Always accumulate triangle count & normal statistics at triangle centroids
    flat_c = c_iy_v * nx + c_ix_v
    n_cells = nx * ny
    tri_count = np.bincount(flat_c, minlength=n_cells).astype(np.int32).reshape(ny, nx)
    nz_sum = np.bincount(flat_c, weights=nz_v, minlength=n_cells).reshape(ny, nx)
    nz2_sum = np.bincount(flat_c, weights=nz_v * nz_v, minlength=n_cells).reshape(ny, nx)

    # Stamp centroid + 3 vertices + 3 edge midpoints for every valid triangle (covers all triangles up to 2x2 cells!)
    covered_flat = covered.ravel()
    zmax_flat = z_max.ravel()
    zmin_flat = z_min.ravel()

    covered_flat[flat_c] = True
    np.maximum.at(zmax_flat, flat_c, cz_v)
    np.minimum.at(zmin_flat, flat_c, cz_v)

    pz0 = p0[v_idx, 2]
    pz1 = p1[v_idx, 2]
    pz2 = p2[v_idx, 2]
    for (vx_f, vy_f, vz_f) in (
        (px0, py0, pz0),
        (px1, py1, pz1),
        (px2, py2, pz2),
        (0.5 * (px0 + px1), 0.5 * (py0 + py1), 0.5 * (pz0 + pz1)),
        (0.5 * (px1 + px2), 0.5 * (py1 + py2), 0.5 * (pz1 + pz2)),
        (0.5 * (px2 + px0), 0.5 * (py2 + py0), 0.5 * (pz2 + pz0)),
    ):
        vix = np.floor(vx_f).astype(np.int64)
        viy = np.floor(vy_f).astype(np.int64)
        ok_v = (vix >= 0) & (vix < nx) & (viy >= 0) & (viy < ny)
        if np.any(ok_v):
            vf = viy[ok_v] * nx + vix[ok_v]
            covered_flat[vf] = True
            np.maximum.at(zmax_flat, vf, vz_f[ok_v])
            np.minimum.at(zmin_flat, vf, vz_f[ok_v])

    # Tier 2: Exact rasterization for larger triangles spanning >= 3 cells in X or Y
    big = ((ix_hi - ix_lo) >= 3) | ((iy_hi - iy_lo) >= 3)
    big_ids = np.flatnonzero(big)
    if len(big_ids) > 0:
        cov_u8 = covered.view(np.uint8)
        for bi in big_ids:
            x_a, x_b = int(ix_lo[bi]), int(ix_hi[bi])
            y_a, y_b = int(iy_lo[bi]), int(iy_hi[bi])
            w = x_b - x_a + 1
            h = y_b - y_a + 1
            # Local integer polygon in [0..w, 0..h] with subpixel shift for exactness
            pts = np.array(
                [
                    [round((float(px0[bi]) - x_a) * 16), round((float(py0[bi]) - y_a) * 16)],
                    [round((float(px1[bi]) - x_a) * 16), round((float(py1[bi]) - y_a) * 16)],
                    [round((float(px2[bi]) - x_a) * 16), round((float(py2[bi]) - y_a) * 16)],
                ],
                dtype=np.int32,
            )
            sub_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(sub_mask, pts, 1, shift=4)
            ys_hit, xs_hit = np.nonzero(sub_mask)
            if len(ys_hit) == 0:
                continue
            gy = y_a + ys_hit
            gx = x_a + xs_hit
            cov_u8[gy, gx] = 1
            # Fast linear Z from triangle centroid (or exact barycentric when huge)
            z_val = float(cz_v[bi])
            if w * h <= 4096:
                # Exact barycentric Z interpolation
                dx1 = float(px1[bi] - px0[bi])
                dy1 = float(py1[bi] - py0[bi])
                dx2 = float(px2[bi] - px0[bi])
                dy2 = float(py2[bi] - py0[bi])
                denom = dx1 * dy2 - dx2 * dy1
                if abs(denom) > 1e-8:
                    rx = (gx + 0.5) - float(px0[bi])
                    ry = (gy + 0.5) - float(py0[bi])
                    u = (rx * dy2 - dx2 * ry) / denom
                    v = (dx1 * ry - rx * dy1) / denom
                    u = np.clip(u, 0.0, 1.0)
                    v = np.clip(v, 0.0, 1.0 - u)
                    z_hit = (
                        (1.0 - u - v) * float(p0[v_idx[bi], 2])
                        + u * float(p1[v_idx[bi], 2])
                        + v * float(p2[v_idx[bi], 2])
                    ).astype(np.float32)
                    z_max[gy, gx] = np.maximum(z_max[gy, gx], z_hit)
                    z_min[gy, gx] = np.minimum(z_min[gy, gx], z_hit)
                    continue
            z_max[gy, gx] = np.maximum(z_max[gy, gx], z_val)
            z_min[gy, gx] = np.minimum(z_min[gy, gx], z_val)

    z_max_out = np.where(covered, z_max, np.nan).astype(np.float32)
    z_min_out = np.where(covered, z_min, np.nan).astype(np.float32)
    has_tri = tri_count > 0
    nz_mean = np.where(has_tri, nz_sum / np.maximum(tri_count, 1), 0.0)
    nz_var = np.where(has_tri, np.maximum(0.0, nz2_sum / np.maximum(tri_count, 1) - nz_mean * nz_mean), np.nan)
    nz_std = np.sqrt(nz_var).astype(np.float32)

    if len(excl_idx) > 0:
        covered_excl = _rasterize_face_subset_mask(p0, p1, p2, excl_idx, x0=x0, y0=y0, res=res, nx=nx, ny=ny)
        covered_physical = covered | covered_excl
    else:
        covered_physical = covered.copy()

    return {
        "covered": covered,
        "covered_physical": covered_physical,
        "tri_count": tri_count,
        "z_max": z_max_out,
        "z_min": z_min_out,
        "nz_std": nz_std,
        "n_faces_valid": int(len(v_idx)),
        "n_faces_underground": int(is_under.sum()),
        "n_faces_sky": int(is_sky.sum()),
        "face_valid_mask": valid_f,
    }


def compute_mesh_topology(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    grid: dict[str, Any] | None = None,
    canopy_mask: np.ndarray | None = None,
    ground_mask: np.ndarray | None = None,
    local_ground_z: np.ndarray | None = None,
    local_cam_z: np.ndarray | None = None,
    cam_clearance_m: float = 10.0,
    core_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute mesh topology, boundary (open hole) edges, balloons, plunges, and Ground vs Canopy triangle sizes."""
    n_v = int(len(verts))
    n_f = int(len(faces))
    if n_v == 0 or n_f == 0:
        return {"n_vertices": n_v, "n_faces": n_f}

    p0 = verts[faces[:, 0]]
    p1 = verts[faces[:, 1]]
    p2 = verts[faces[:, 2]]
    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1
    cross = np.cross(e01, e02).astype(np.float64)
    cross_norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_norm
    total_area = max(1e-9, float(areas.sum()))
    signed_nz = np.where(cross_norm > 1e-12, cross[:, 2] / np.maximum(cross_norm, 1e-12), 0.0)
    proj_xy_area = 0.5 * np.abs(cross[:, 2])
    max_edge = np.maximum(
        np.maximum(np.linalg.norm(e01, axis=1), np.linalg.norm(e02, axis=1)),
        np.linalg.norm(e12, axis=1),
    ).astype(np.float64)

    # Edge incidence via packed int64 keys (v_lo << 32) | v_hi
    e_a = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]]).astype(np.int64)
    e_b = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]]).astype(np.int64)
    lo = np.minimum(e_a, e_b)
    hi = np.maximum(e_a, e_b)
    keys = (lo << 32) | hi
    u_keys, u_counts = np.unique(keys, return_counts=True)
    n_edges = int(len(u_keys))
    bnd_mask = u_counts == 1
    nonman_mask = u_counts > 2
    n_bnd = int(bnd_mask.sum())
    n_nonman = int(nonman_mask.sum())

    # Total length of open boundary edges (directly measures total perimeter of holes + outer rim)
    bnd_keys = u_keys[bnd_mask]
    b_lo = (bnd_keys >> 32).astype(np.int32)
    b_hi = (bnd_keys & 0xFFFFFFFF).astype(np.int32)
    bnd_len_m = float(np.linalg.norm(verts[b_hi] - verts[b_lo], axis=1).sum()) if n_bnd > 0 else 0.0

    down_mask = signed_nz < 0.0
    huge_mask = max_edge > 5.0
    edge_plunge: dict[str, Any] = {
        "downward_normal_face_pct": round(100.0 * float(down_mask.sum()) / max(1, n_f), 3),
        "downward_normal_area_pct": round(100.0 * float(areas[down_mask].sum()) / total_area, 3),
        "huge_triangle_area_pct": round(100.0 * float(areas[huge_mask].sum()) / total_area, 3),
        "max_edge_m": round(float(max_edge.max()), 3),
    }

    out: dict[str, Any] = {
        "n_vertices": n_v,
        "n_faces": n_f,
        "n_unique_edges": n_edges,
        "surface_area_m2": round(float(areas.sum()), 1),
        "n_boundary_edges": n_bnd,
        "boundary_edge_ratio_pct": round(100.0 * n_bnd / max(1, n_edges), 3),
        "boundary_edge_length_m": round(bnd_len_m, 1),
        "n_nonmanifold_edges": n_nonman,
        "triangle_area_m2": {
            "p50": round(float(np.median(areas)), 5),
            "p90": round(float(np.percentile(areas, 90)), 5),
            "p99": round(float(np.percentile(areas, 99)), 4),
            "max": round(float(areas.max()), 2),
        },
        "triangle_max_edge_m": {
            "p50": round(float(np.median(max_edge)), 4),
            "p90": round(float(np.percentile(max_edge, 90)), 4),
            "p99": round(float(np.percentile(max_edge, 99)), 3),
            "max": round(float(max_edge.max()), 3),
        },
        "edge_plunge": edge_plunge,
    }

    if grid is not None:
        x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
        cx = (p0[:, 0] + p1[:, 0] + p2[:, 0]) * (1.0 / 3.0)
        cy = (p0[:, 1] + p1[:, 1] + p2[:, 1]) * (1.0 / 3.0)
        cz = (p0[:, 2] + p1[:, 2] + p2[:, 2]) * (1.0 / 3.0)
        ix = np.floor((cx - x0) / res).astype(np.int64)
        iy = np.floor((cy - y0) / res).astype(np.int64)
        in_g = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

        if local_ground_z is not None:
            v_ix = np.clip(np.floor((verts[:, 0] - x0) / res).astype(np.int64), 0, nx - 1)
            v_iy = np.clip(np.floor((verts[:, 1] - y0) / res).astype(np.int64), 0, ny - 1)
            vg = local_ground_z[v_iy, v_ix]
            under_v = verts[:, 2] < (vg - 5.0)
            sky_v = verts[:, 2] > (vg + 60.0)
            fg_clamped = local_ground_z[np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)].astype(np.float64)
            fg = np.where(in_g, fg_clamped, 0.0)
            under_f = in_g & (cz < (fg - 5.0))
            out["underground_balloon"] = {
                "vertices": int(under_v.sum()),
                "vertex_pct": round(100.0 * float(under_v.sum()) / max(1, n_v), 3),
                "faces": int(under_f.sum()),
                "face_pct": round(100.0 * float(under_f.sum()) / max(1, n_f), 3),
                "min_z_m": round(float(np.nanmin(verts[:, 2])), 2),
                "sky_vertices": int(sky_v.sum()),
            }

            # Downward plunges & extrapolated skirts (evaluate across all finite faces via clamped border ground Z)
            dz_rel = cz.astype(np.float64) - fg_clamped
            fin_dz = np.isfinite(dz_rel)
            if np.any(fin_dz):
                dz_fin = dz_rel[fin_dz]
                below_5m = fin_dz & (dz_rel < -5.0)
                below_25m = fin_dz & (dz_rel < -25.0)
                area_below_5m = float(areas[below_5m].sum())
                area_below_25m = float(areas[below_25m].sum())
                edge_plunge["plunge_depth_below_ground_p01_m"] = round(float(np.percentile(dz_fin, 1)), 2)
                edge_plunge["min_z_below_ground_m"] = round(float(np.min(dz_fin)), 2)
                edge_plunge["faces_below_ground_5m_area_pct"] = round(100.0 * area_below_5m / total_area, 3)
                edge_plunge["faces_below_ground_5m_area_ha"] = round(area_below_5m / 1e4, 4)
                edge_plunge["faces_below_ground_25m_area_pct"] = round(100.0 * area_below_25m / total_area, 3)

            if core_mask is not None:
                core_area_m2 = float(core_mask.sum()) * float(res) * float(res)
                if core_area_m2 > 0.0:
                    in_core_f = np.zeros(n_f, dtype=bool)
                    in_core_f[in_g] = core_mask[iy[in_g], ix[in_g]]
                    above_gnd = fin_dz & (dz_rel >= -2.0)
                    core_up = in_core_f & above_gnd & (signed_nz >= 0.0)
                    core_dn = in_core_f & above_gnd & (signed_nz < 0.0)
                    edge_plunge["double_sheet_core_upward_ratio"] = round(
                        float(proj_xy_area[core_up].sum()) / core_area_m2, 4
                    )
                    edge_plunge["double_sheet_core_downward_ratio"] = round(
                        float(proj_xy_area[core_dn].sum()) / core_area_m2, 4
                    )

        if local_ground_z is not None or local_cam_z is not None:
            sky_ghost: dict[str, Any] = {}
            c_ix_cl = np.clip(ix, 0, nx - 1)
            c_iy_cl = np.clip(iy, 0, ny - 1)
            if local_ground_z is not None:
                fg_cl = local_ground_z[c_iy_cl, c_ix_cl].astype(np.float64)
                dz_g = cz.astype(np.float64) - fg_cl
                gt40 = np.isfinite(dz_g) & (dz_g > 40.0)
                sky_ghost["sky_ghost_gt40m_faces"] = int(gt40.sum())
                sky_ghost["sky_ghost_gt40m_faces_pct"] = round(100.0 * float(gt40.sum()) / max(1, n_f), 3)
                sky_ghost["sky_ghost_gt40m_area_ha"] = round(float(areas[gt40].sum()) / 1e4, 4)
            else:
                sky_ghost["sky_ghost_gt40m_faces"] = None
                sky_ghost["sky_ghost_gt40m_faces_pct"] = None
                sky_ghost["sky_ghost_gt40m_area_ha"] = None

            if local_cam_z is not None:
                fc_cl = local_cam_z[c_iy_cl, c_ix_cl].astype(np.float64)
                above_cam = np.isfinite(cz) & np.isfinite(fc_cl) & (cz > (fc_cl - float(cam_clearance_m)))
                sky_ghost["sky_ghost_above_cam_faces"] = int(above_cam.sum())
                sky_ghost["sky_ghost_above_cam_faces_pct"] = round(100.0 * float(above_cam.sum()) / max(1, n_f), 3)
                sky_ghost["sky_ghost_above_cam_area_ha"] = round(float(areas[above_cam].sum()) / 1e4, 4)
            else:
                sky_ghost["sky_ghost_above_cam_faces"] = None
                sky_ghost["sky_ghost_above_cam_faces_pct"] = None
                sky_ghost["sky_ghost_above_cam_area_ha"] = None
            out["sky_ghost"] = sky_ghost

        if canopy_mask is not None and ground_mask is not None:
            f_canopy = np.zeros(n_f, dtype=bool)
            f_ground = np.zeros(n_f, dtype=bool)
            f_canopy[in_g] = canopy_mask[iy[in_g], ix[in_g]]
            f_ground[in_g] = ground_mask[iy[in_g], ix[in_g]]
            for label, fm in (("ground", f_ground), ("canopy", f_canopy)):
                if np.any(fm):
                    out[f"triangle_area_{label}_m2"] = {
                        "count": int(fm.sum()),
                        "p50": round(float(np.median(areas[fm])), 5),
                        "p90": round(float(np.percentile(areas[fm], 90)), 5),
                        "p99": round(float(np.percentile(areas[fm], 99)), 4),
                    }
                    out[f"triangle_max_edge_{label}_m"] = {
                        "p50": round(float(np.median(max_edge[fm])), 4),
                        "p90": round(float(np.percentile(max_edge[fm], 90)), 4),
                    }
    return out


# ---------------------------------------------------------------------------
# 2D Projected Interior Hole Census
# ---------------------------------------------------------------------------
def compute_hole_census(
    covered_mask: np.ndarray,
    core_mask: np.ndarray,
    canopy_mask: np.ndarray,
    ground_mask: np.ndarray,
    grid: dict[str, Any],
    origin: np.ndarray,
    *,
    physical_covered_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Enumerate interior holes inside `core_mask`, split by Ground vs Canopy, with UTM coords.

    When `physical_covered_mask` (coverage of ANY finite triangle regardless of height gate)
    is provided, also reports `physical_interior_hole_pct` / `physical_interior_hole_area_m2`
    / `physical_largest_hole_m2` / `height_clipped_only_hole_area_m2` so height-band clipping
    can never disguise a sky-ghost or underground balloon as a physical mesh hole.
    """
    res = float(grid["res"])
    cell_area = res * res
    x0, y0 = float(grid["x0"]), float(grid["y0"])
    ox, oy = float(origin[0]), float(origin[1])

    core_cells = int(core_mask.sum())
    canopy_cells = int((core_mask & canopy_mask).sum())
    ground_cells = int((core_mask & ground_mask).sum())

    holes = core_mask & (~covered_mask)
    hole_cells = int(holes.sum())
    canopy_hole_cells = int((holes & canopy_mask).sum())
    ground_hole_cells = int((holes & ground_mask).sum())

    lbl, n_comp = ndimage.label(holes)  # 4-connected
    comp_areas: list[float] = []
    top_holes: list[dict[str, Any]] = []
    if n_comp > 0:
        sizes = np.bincount(lbl.ravel())[1:]  # exclude 0
        areas_m2 = sizes.astype(np.float64) * cell_area
        comp_areas = areas_m2.tolist()
        # Sort top 10 largest holes
        top_idx = np.argsort(sizes)[::-1][:10]
        # Compute centroids & zone for top 10 only (fast)
        for ci in top_idx:
            comp_id = int(ci) + 1
            ys, xs = np.nonzero(lbl == comp_id)
            area = float(len(ys) * cell_area)
            e_utm = ox + x0 + (float(xs.mean()) + 0.5) * res
            n_utm = oy + y0 + (float(ys.mean()) + 0.5) * res
            c_frac = float(canopy_mask[ys, xs].mean())
            g_frac = float(ground_mask[ys, xs].mean())
            zone = "canopy" if c_frac >= 0.5 else ("ground" if g_frac >= 0.5 else "mixed")
            top_holes.append(
                {
                    "area_m2": round(area, 2),
                    "easting": round(e_utm, 1),
                    "northing": round(n_utm, 1),
                    "canopy_frac": round(c_frac, 2),
                    "zone": zone,
                }
            )

    arr_a = np.asarray(comp_areas, dtype=np.float64) if comp_areas else np.zeros(0, dtype=np.float64)
    out: dict[str, Any] = {
        "core_area_m2": round(core_cells * cell_area, 1),
        "canopy_area_m2": round(canopy_cells * cell_area, 1),
        "ground_area_m2": round(ground_cells * cell_area, 1),
        "total_hole_area_m2": round(hole_cells * cell_area, 2),
        "total_hole_pct": round(100.0 * hole_cells / max(1, core_cells), 4),
        "canopy_hole_area_m2": round(canopy_hole_cells * cell_area, 2),
        "canopy_hole_pct": round(100.0 * canopy_hole_cells / max(1, canopy_cells), 4),
        "ground_hole_area_m2": round(ground_hole_cells * cell_area, 2),
        "ground_hole_pct": round(100.0 * ground_hole_cells / max(1, ground_cells), 4),
        "hole_count_total": int(n_comp),
        "hole_count_ge_1m2": int(np.sum(arr_a >= 1.0)),
        "hole_count_ge_2m2": int(np.sum(arr_a >= 2.0)),
        "hole_count_ge_10m2": int(np.sum(arr_a >= 10.0)),
        "largest_hole_m2": round(float(arr_a.max()), 2) if len(arr_a) else 0.0,
        "p90_hole_m2": round(float(np.percentile(arr_a, 90)), 2) if len(arr_a) else 0.0,
        "top_10_holes": top_holes,
    }
    if physical_covered_mask is not None:
        phys_holes = core_mask & (~physical_covered_mask)
        phys_hole_cells = int(phys_holes.sum())
        p_lbl, p_n = ndimage.label(phys_holes)
        if p_n > 0:
            p_areas = np.bincount(p_lbl.ravel())[1:].astype(np.float64) * cell_area
            p_largest = round(float(p_areas.max()), 2)
            p_ge2 = int(np.sum(p_areas >= 2.0))
        else:
            p_largest = 0.0
            p_ge2 = 0
        clipped_only_cells = int((core_mask & physical_covered_mask & (~covered_mask)).sum())
        out["physical_interior_hole_area_m2"] = round(phys_hole_cells * cell_area, 2)
        out["physical_interior_hole_pct"] = round(100.0 * phys_hole_cells / max(1, core_cells), 4)
        out["physical_largest_hole_m2"] = p_largest
        out["physical_hole_count_ge_2m2"] = p_ge2
        out["height_clipped_only_hole_area_m2"] = round(clipped_only_cells * cell_area, 2)
    return out


# ---------------------------------------------------------------------------
# UV Texel Density, Atlas Fragmentation, & Sharpness (Atlas + Ortho)
# ---------------------------------------------------------------------------
def _patch_sharpness(gray: np.ndarray) -> tuple[float, float, float]:
    """Return (laplacian_var, tenengrad_mean, hf_dog_energy) on a grayscale float32 image."""
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    hf = float(np.mean((gray - blur) ** 2))
    return lap_var, tenengrad, hf


def compute_uv_and_atlas_metrics(
    obj: dict[str, Any],
    grid: dict[str, Any],
    canopy_mask: np.ndarray,
    ground_mask: np.ndarray,
    *,
    max_atlases_for_sharpness: int = 24,
    core_mask: np.ndarray | None = None,
    local_ground_z: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure 3D-mesh UV texel density (cm/texel on Ground vs Canopy), unseen shards, and atlas fragmentation."""
    verts = obj["verts"]
    vt = obj["vt"]
    fv = obj["fv"]
    ft = obj["ft"]
    mat_ids = obj["mat_ids"]
    materials = obj["materials"]
    mat_textures: Mapping[str, Path] = obj["mat_textures"]

    n_f = len(fv)
    if n_f == 0 or len(vt) == 0:
        return {"n_atlases": 0}

    # Read atlas dimensions quickly (header-only via PIL)
    atlas_w = np.zeros(len(materials), dtype=np.float32)
    atlas_h = np.zeros(len(materials), dtype=np.float32)
    valid_atlases: list[tuple[int, Path]] = []
    total_mpix = 0.0
    for i, mname in enumerate(materials):
        p = mat_textures.get(mname)
        if p is not None and p.is_file():
            with Image.open(p) as im:
                w, h = im.size
            atlas_w[i] = float(w)
            atlas_h[i] = float(h)
            total_mpix += (w * h) / 1e6
            valid_atlases.append((i, p))

    # 3D triangle areas & signed vertical normal
    p0 = verts[fv[:, 0]]
    p1 = verts[fv[:, 1]]
    p2 = verts[fv[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0).astype(np.float64)
    cross_norm = np.linalg.norm(cross, axis=1)
    area_3d = 0.5 * cross_norm
    signed_nz = np.where(cross_norm > 1e-12, cross[:, 2] / np.maximum(cross_norm, 1e-12), 0.0)

    # UV triangle pixel areas
    has_uv = (mat_ids >= 0) & (ft[:, 0] >= 0) & (ft[:, 1] >= 0) & (ft[:, 2] >= 0)
    uv_area_px = np.zeros(n_f, dtype=np.float64)
    if np.any(has_uv):
        mid = mat_ids[has_uv]
        w_f = atlas_w[mid]
        h_f = atlas_h[mid]
        uv0 = vt[ft[has_uv, 0]]
        uv1 = vt[ft[has_uv, 1]]
        uv2 = vt[ft[has_uv, 2]]
        du1 = (uv1[:, 0] - uv0[:, 0]) * w_f
        dv1 = (uv1[:, 1] - uv0[:, 1]) * h_f
        du2 = (uv2[:, 0] - uv0[:, 0]) * w_f
        dv2 = (uv2[:, 1] - uv0[:, 1]) * h_f
        uv_area_px[has_uv] = 0.5 * np.abs(du1 * dv2 - du2 * dv1)

    unseen_flat = uv_area_px <= 0.65
    unseen_flat_face_pct = round(100.0 * float(unseen_flat.sum()) / max(1, n_f), 3)

    good_uv = has_uv & (area_3d > 1e-8) & (uv_area_px > 1e-4)
    cm_per_texel = np.full(n_f, np.nan, dtype=np.float64)
    cm_per_texel[good_uv] = np.sqrt(area_3d[good_uv] / uv_area_px[good_uv]) * 100.0

    # Classify faces into Ground vs Canopy via 0.5 m grid
    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    cx = (p0[:, 0] + p1[:, 0] + p2[:, 0]) * (1.0 / 3.0)
    cy = (p0[:, 1] + p1[:, 1] + p2[:, 1]) * (1.0 / 3.0)
    cz = (p0[:, 2] + p1[:, 2] + p2[:, 2]) * (1.0 / 3.0)
    ix = np.floor((cx - x0) / res).astype(np.int64)
    iy = np.floor((cy - y0) / res).astype(np.int64)
    in_g = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

    f_ground = np.zeros(n_f, dtype=bool)
    f_canopy = np.zeros(n_f, dtype=bool)
    f_ground[in_g] = ground_mask[iy[in_g], ix[in_g]]
    f_canopy[in_g] = canopy_mask[iy[in_g], ix[in_g]]

    unseen_core_upward_face_pct: float | None = None
    unseen_core_upward_area_ha: float | None = None
    texel_density_seen_core_upward: dict[str, Any] | None = None
    if core_mask is not None:
        in_core = np.zeros(n_f, dtype=bool)
        in_core[in_g] = core_mask[iy[in_g], ix[in_g]]
        if local_ground_z is not None:
            fg = np.full(n_f, np.nan, dtype=np.float64)
            fg[in_g] = local_ground_z[iy[in_g], ix[in_g]]
            above_gnd = np.isfinite(fg) & (cz >= (fg - 2.0))
        else:
            above_gnd = np.ones(n_f, dtype=bool)
        core_upward = in_core & above_gnd & (signed_nz >= 0.0)
        unseen_cu = core_upward & unseen_flat
        n_cu = int(core_upward.sum())
        unseen_core_upward_face_pct = round(100.0 * float(unseen_cu.sum()) / max(1, n_cu), 3) if n_cu > 0 else 0.0
        unseen_core_upward_area_ha = round(float(area_3d[unseen_cu].sum()) / 1e4, 4)

        seen_cu = core_upward & (~unseen_flat) & good_uv
        if np.any(seen_cu):
            vals_scu = cm_per_texel[seen_cu]
            area_scu = area_3d[seen_cu]
            a_tot = max(1e-9, float(area_scu.sum()))
            texel_density_seen_core_upward = {
                "n_faces": int(seen_cu.sum()),
                "p10_cm_per_texel": round(float(np.percentile(vals_scu, 10)), 2),
                "median_cm_per_texel": round(float(np.median(vals_scu)), 2),
                "p90_cm_per_texel": round(float(np.percentile(vals_scu, 90)), 2),
                "area_gt_15cm_pct": round(100.0 * float(area_scu[vals_scu > 15.0].sum()) / a_tot, 2),
                "area_gt_25cm_pct": round(100.0 * float(area_scu[vals_scu > 25.0].sum()) / a_tot, 2),
            }

    def _summ(mask: np.ndarray) -> dict[str, Any] | None:
        m = mask & good_uv
        if not np.any(m):
            return None
        vals = cm_per_texel[m]
        return {
            "n_faces": int(m.sum()),
            "p10_cm_per_texel": round(float(np.percentile(vals, 10)), 2),
            "median_cm_per_texel": round(float(np.median(vals)), 2),
            "p90_cm_per_texel": round(float(np.percentile(vals, 90)), 2),
        }

    # Sample up to `max_atlases_for_sharpness` stratified atlases for fill ratio & texture sharpness
    fill_ratios = []
    atlas_laps = []
    atlas_tens = []
    if valid_atlases:
        sample_idxs = np.linspace(0, len(valid_atlases) - 1, min(len(valid_atlases), max_atlases_for_sharpness), dtype=int)
        for si in sorted(set(sample_idxs.tolist())):
            _, ap = valid_atlases[si]
            img = cv2.imread(str(ap), cv2.IMREAD_COLOR)
            if img is None:
                continue
            nonzero = np.any(img > 0, axis=2)
            fill = float(nonzero.mean())
            fill_ratios.append(fill)
            # Only score interior non-boundary texels (erode nonzero by 2 px so atlas padding edges don't inflate Laplacian!)
            inner = cv2.erode(nonzero.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if int(inner.sum()) < 1000:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            atlas_laps.append(float(np.var(lap[inner])))
            atlas_tens.append(float(np.mean((gx * gx + gy * gy)[inner])))

    return {
        "n_atlases": len(valid_atlases),
        "total_atlas_megapixels": round(total_mpix, 1),
        "mean_faces_per_atlas": round(n_f / max(1, len(valid_atlases)), 1),
        "atlas_used_texel_pct": round(100.0 * float(np.mean(fill_ratios)), 1) if fill_ratios else None,
        "unseen_flat_face_pct": unseen_flat_face_pct,
        "unseen_core_upward_face_pct": unseen_core_upward_face_pct,
        "unseen_core_upward_area_ha": unseen_core_upward_area_ha,
        "atlas_sharpness_sampled": {
            "n_sampled": len(atlas_laps),
            "laplacian_var_median": round(float(np.median(atlas_laps)), 2) if atlas_laps else None,
            "tenengrad_median": round(float(np.median(atlas_tens)), 2) if atlas_tens else None,
        },
        "texel_density_all": _summ(np.ones(n_f, dtype=bool)),
        "texel_density_ground": _summ(f_ground),
        "texel_density_canopy": _summ(f_canopy),
        "texel_density_seen_core_upward": texel_density_seen_core_upward,
    }


def compute_ortho_sharpness(
    ortho_path: Path,
    grid: dict[str, Any],
    origin: np.ndarray,
    core_mask: np.ndarray,
    ground_mask: np.ndarray,
    canopy_mask: np.ndarray,
    canopy_green_mask: np.ndarray | None = None,
    *,
    block_m: float = 4.0,
    max_blocks_per_stratum: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure native-resolution orthophoto sharpness (Laplacian var, Tenengrad, HF DoG)
    stratified into Ground, Canopy, and Green-Canopy (trees)."""
    if rasterio is None or not ortho_path.is_file():
        return {"available": False}

    x0, y0, res, nx, ny = grid["x0"], grid["y0"], grid["res"], grid["nx"], grid["ny"]
    ox, oy = float(origin[0]), float(origin[1])
    step = max(2, int(round(block_m / res)))  # e.g. 8 cells = 4 m x 4 m block (~80x80 px at 5 cm)

    # Identify pure/dominant blocks on the 0.5 m grid
    rng = np.random.default_rng(seed)

    def _find_blocks(mask: np.ndarray, min_frac: float) -> list[tuple[int, int]]:
        hits = []
        for by in range(0, ny - step, step):
            for bx in range(0, nx - step, step):
                if not core_mask[by : by + step, bx : bx + step].all():
                    continue
                if float(mask[by : by + step, bx : bx + step].mean()) >= min_frac:
                    hits.append((bx, by))
        if len(hits) > max_blocks_per_stratum:
            chosen = rng.choice(len(hits), size=max_blocks_per_stratum, replace=False)
            hits = [hits[int(i)] for i in sorted(chosen)]
        return hits

    strata: dict[str, list[tuple[int, int]]] = {
        "ground": _find_blocks(ground_mask, 0.85),
        "canopy": _find_blocks(canopy_mask, 0.55),
    }
    if canopy_green_mask is not None and np.any(canopy_green_mask):
        strata["canopy_trees_green"] = _find_blocks(canopy_green_mask, 0.45)

    results: dict[str, Any] = {"available": True, "block_size_m": block_m}
    with rasterio.open(ortho_path) as ds:
        gsd_m = 0.5 * (abs(float(ds.transform.a)) + abs(float(ds.transform.e)))
        results["gsd_cm"] = round(gsd_m * 100.0, 2)
        for name, blocks in strata.items():
            laps, tens, hfs = [], [], []
            for bx, by in blocks:
                e_lo = ox + x0 + bx * res
                e_hi = ox + x0 + (bx + step) * res
                n_lo = oy + y0 + by * res
                n_hi = oy + y0 + (by + step) * res
                r0, c0 = ds.index(e_lo, n_hi)
                r1, c1 = ds.index(e_hi, n_lo)
                r_lo, r_hi = max(0, min(r0, r1)), min(ds.height, max(r0, r1))
                c_lo, c_hi = max(0, min(c0, c1)), min(ds.width, max(c0, c1))
                if (r_hi - r_lo) < 16 or (c_hi - c_lo) < 16:
                    continue
                win = Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
                msk = ds.dataset_mask(window=win)
                if float((msk > 0).mean()) < 0.95:
                    continue
                rgb = ds.read([1, 2, 3], window=win)
                gray = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).astype(np.float32)
                lv, tn, hf = _patch_sharpness(gray)
                laps.append(lv)
                tens.append(tn)
                hfs.append(hf)
            results[name] = {
                "n_blocks": len(laps),
                "laplacian_var_median": round(float(np.median(laps)), 2) if laps else None,
                "laplacian_var_mean": round(float(np.mean(laps)), 2) if laps else None,
                "tenengrad_median": round(float(np.median(tens)), 2) if tens else None,
                "hf_dog_median": round(float(np.median(hfs)), 2) if hfs else None,
            }

    g_lap = (results.get("ground") or {}).get("laplacian_var_median")
    c_lap = (results.get("canopy") or {}).get("laplacian_var_median")
    gt_lap = (results.get("canopy_trees_green") or {}).get("laplacian_var_median")
    if g_lap and c_lap:
        results["canopy_to_ground_lap_ratio"] = round(float(c_lap) / float(g_lap), 3)
    if g_lap and gt_lap:
        results["green_canopy_to_ground_lap_ratio"] = round(float(gt_lap) / float(g_lap), 3)
    return results


# ---------------------------------------------------------------------------
# Diagnostic Visualization Maps
# ---------------------------------------------------------------------------
def save_diagnostic_maps(
    out_png: Path,
    *,
    hag: np.ndarray,
    core_mask: np.ndarray,
    canopy_mask: np.ndarray,
    raw_counts: np.ndarray | None,
    filt_counts: np.ndarray | None,
    mesh_untex_cov: np.ndarray | None,
    mesh_tex_cov: np.ndarray | None,
    title: str,
) -> None:
    """Save a compact 2x2 diagnostic PNG showing height, canopy attrition, and 3D mesh holes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Flip Y so North is UP in plots
    def _up(arr: np.ndarray) -> np.ndarray:
        return arr[::-1, :]

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), dpi=130)
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # 1. Height above ground (HAG) + Survey Core contour
    ax = axes[0, 0]
    hag_vis = np.where(core_mask, np.clip(hag, -1.0, 15.0), np.nan)
    im0 = ax.imshow(_up(hag_vis), cmap="viridis", vmin=0.0, vmax=12.0)
    ax.contour(_up(core_mask.astype(np.float32)), levels=[0.5], colors=["white"], linewidths=0.8)
    ax.set_title("1. Height Above Local Ground (m) & Survey Core")
    fig.colorbar(im0, ax=ax, fraction=0.04, pad=0.02)

    # 2. Point Retention (Raw -> OpenMVS -20 Filter)
    ax = axes[0, 1]
    if raw_counts is not None and filt_counts is not None:
        ret = np.where(
            core_mask & (raw_counts > 0),
            np.clip(filt_counts.astype(np.float32) / np.maximum(raw_counts, 1), 0.0, 1.0) * 100.0,
            np.nan,
        )
        im1 = ax.imshow(_up(ret), cmap="RdYlGn", vmin=0.0, vmax=100.0)
        ax.set_title("2. OpenMVS (-20) Point Retention % (Red = Lost)")
        fig.colorbar(im1, ax=ax, fraction=0.04, pad=0.02)
    else:
        ax.imshow(_up(np.where(core_mask, canopy_mask.astype(np.float32), np.nan)), cmap="Greens")
        ax.set_title("2. Canopy Mask (raw dense PLY unavailable)")

    # 3. 3D Textured Mesh Interior Holes (Blue=Ground, Green=Canopy, Yellow=Untex Hole, Red=Texrecon-Deleted Hole)
    ax = axes[1, 0]
    ny, nx = core_mask.shape
    canvas = np.full((ny, nx, 3), 25, dtype=np.uint8)
    canvas[core_mask] = (75, 85, 95)
    canvas[core_mask & canopy_mask] = (45, 130, 65)
    if mesh_untex_cov is not None and mesh_tex_cov is not None:
        untex_holes = core_mask & (~mesh_untex_cov)
        tex_only_holes = core_mask & mesh_untex_cov & (~mesh_tex_cov)
        # Dilate 1 px so thin holes are clearly visible at overview scale
        uh_vis = ndimage.binary_dilation(untex_holes, iterations=1)
        th_vis = ndimage.binary_dilation(tex_only_holes, iterations=1)
        canvas[th_vis] = (255, 50, 50)     # Bright red: holes CREATED by texrecon!
        canvas[uh_vis] = (255, 220, 40)    # Bright yellow: holes ALREADY in odm_mesh.ply
        ax.set_title("3. 3D Mesh Holes: Yellow=Poisson/Mesh | Red=Added by texrecon")
    elif mesh_tex_cov is not None:
        holes = ndimage.binary_dilation(core_mask & (~mesh_tex_cov), iterations=1)
        canvas[holes] = (255, 50, 50)
        ax.set_title("3. Textured 3D Mesh Interior Holes (Red)")
    ax.imshow(_up(canvas))

    # 4. Canopy-only Hole Zoom / Spatial Density of Holes (10 m smoothed hole %)
    ax = axes[1, 1]
    if mesh_tex_cov is not None:
        hole_f = (core_mask & (~mesh_tex_cov)).astype(np.float32)
        hole_density = ndimage.uniform_filter(hole_f, size=20) * 100.0  # 10 m window
        hole_density = np.where(core_mask, hole_density, np.nan)
        im3 = ax.imshow(_up(hole_density), cmap="magma", vmin=0.0, vmax=max(5.0, float(np.nanpercentile(hole_density, 99.5))))
        ax.set_title("4. Textured 3D Mesh Local Hole Density % (10 m window)")
        fig.colorbar(im3, ax=ax, fraction=0.04, pad=0.02)
    else:
        ax.axis("off")

    for row in axes:
        for a in row:
            a.set_xticks([])
            a.set_yticks([])

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Evaluation Orchestrator
# ---------------------------------------------------------------------------
def _stage_grid_summary(
    counts: np.ndarray,
    core_mask: np.ndarray,
    ground_mask: np.ndarray,
    canopy_mask: np.ndarray,
    *,
    cell_area: float,
    total_points: int,
    views_mean: np.ndarray | None = None,
    ref_counts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize point density, empty-cell %, mean views, and retention vs `ref_counts`."""
    out: dict[str, Any] = {"total_points": int(total_points)}
    for label, m in (
        ("core", core_mask),
        ("ground", core_mask & ground_mask),
        ("canopy", core_mask & canopy_mask),
    ):
        n_m = int(m.sum())
        if n_m == 0:
            out[label] = None
            continue
        c = counts[m]
        dens = c.astype(np.float64) / cell_area
        empty_pct = 100.0 * float(np.sum(c == 0)) / n_m
        s: dict[str, Any] = {
            "cells": n_m,
            "points_in_zone": int(c.sum()),
            "density_pts_per_m2_median": round(float(np.median(dens)), 1),
            "density_pts_per_m2_p10": round(float(np.percentile(dens, 10)), 1),
            "empty_cell_pct": round(empty_pct, 3),
        }
        if views_mean is not None:
            vm = views_mean[m]
            vm = vm[np.isfinite(vm)]
            if len(vm) > 0:
                s["mean_views"] = round(float(np.mean(vm)), 2)
                s["p10_views"] = round(float(np.percentile(vm, 10)), 2)
        if ref_counts is not None:
            ref_sum = int(ref_counts[m].sum())
            if ref_sum > 0:
                s["retention_vs_raw_pct"] = round(100.0 * float(c.sum()) / ref_sum, 2)
        out[label] = s
    return out


def evaluate_workspace(
    workspace: Path,
    *,
    dtm_gpkg: Path | None = None,
    dtm_path: Path | None = None,
    grid_res_m: float = 0.5,
    out_dir: Path | None = None,
    save_maps: bool = True,
) -> dict[str, Any]:
    """Run full Groups A–D mesh, dense attrition, canopy, and sharpness evaluation."""
    t0 = time.monotonic()
    ws = workspace.resolve()
    odm_input = ws / "odm_input" if (ws / "odm_input").is_dir() else ws
    if out_dir is None:
        out_dir = ws / "mesh_quality"
    out_dir.mkdir(parents=True, exist_ok=True)

    origin, crs_str = parse_geo_origin(odm_input)
    paths = {
        "raw_dense": odm_input / "opensfm" / "undistorted" / "openmvs" / "scene_dense.ply",
        "filt_m20": odm_input / "opensfm" / "undistorted" / "openmvs" / "scene_dense_dense_filtered.ply",
        "fpc_filter": odm_input / "odm_filterpoints" / "point_cloud.ply",
        "mesh_3d": odm_input / "odm_meshing" / "odm_mesh.ply",
        "mesh_25d": odm_input / "odm_meshing" / "odm_25dmesh.ply",
        "textured_3d": odm_input / "odm_texturing" / "odm_textured_model_geo.obj",
        "ortho": odm_input / "odm_orthophoto" / "odm_orthophoto.tif",
    }
    present = {k: p.is_file() for k, p in paths.items()}

    # 1. Establish unified 0.5 m grid from the best available geometric anchor
    print(f"[mesh_quality] Workspace: {ws}", flush=True)
    print(f"[mesh_quality] Artifacts present: {[k for k, v in present.items() if v]}", flush=True)

    preloaded_tex_obj: dict[str, Any] | None = None
    if present["mesh_3d"]:
        m3_verts, m3_faces = read_ply_mesh(paths["mesh_3d"])
        anchor_xy = (m3_verts[:, 0], m3_verts[:, 1])
    elif present["textured_3d"]:
        m3_verts = np.empty((0, 3), dtype=np.float32)
        m3_faces = np.empty((0, 3), dtype=np.int32)
        preloaded_tex_obj = read_obj_mesh(paths["textured_3d"])
        anchor_xy = (preloaded_tex_obj["verts"][:, 0], preloaded_tex_obj["verts"][:, 1])
    else:
        raise FileNotFoundError(f"Neither odm_mesh.ply nor odm_textured_model_geo.obj found under {odm_input}")

    grid = build_grid_spec(anchor_xy[0], anchor_xy[1], res=grid_res_m)
    cell_area = grid_res_m * grid_res_m
    print(
        f"[mesh_quality] Grid: {grid['nx']}x{grid['ny']} @ {grid_res_m} m "
        f"(x0={grid['x0']:.1f}, y0={grid['y0']:.1f}, origin=({origin[0]:.1f},{origin[1]:.1f}))",
        flush=True,
    )

    # 1b. Load camera altitude ceiling (`local_cam_z - 10 m`) when OpenSfM cameras exist
    cam_centers = load_camera_centers(odm_input)
    local_cam_z: np.ndarray | None = None
    cam_ceiling: np.ndarray | None = None
    if cam_centers is not None and len(cam_centers) > 0:
        local_cam_z = estimate_local_camera_z_grid(cam_centers, grid)
        cam_ceiling = (local_cam_z - 10.0).astype(np.float32)
        print(
            f"[mesh_quality] Cameras loaded: {len(cam_centers)} "
            f"(median Z={float(np.median(cam_centers[:, 2])):.1f} m)",
            flush=True,
        )

    # 2. Robust bare-earth ground surface FIRST using per-cell lower percentile (z_p10)
    # capped below `local_cam_z - 10 m` so floating sky-ghost sheets can NEVER pull ground up!
    ground_ply_key = next((k for k in ("filt_m20", "fpc_filter", "raw_dense") if present[k]), None)
    mesh_fallback_rast: dict[str, Any] | None = None
    if ground_ply_key is not None:
        ts = time.monotonic()
        print(
            f"[mesh_quality] Estimating bare-earth ground via z_p10 from {ground_ply_key} ({paths[ground_ply_key].name})...",
            flush=True,
        )
        ground_src_z, ground_src_v = compute_ply_cell_percentile_grid(
            paths[ground_ply_key], grid, percentile=10.0, max_z_grid=cam_ceiling
        )
        local_ground_z = estimate_local_ground_surface(
            ground_src_z, ground_src_v, res=grid_res_m, max_z_grid=cam_ceiling
        )
        print(f"  -> bare-earth ground surface estimated in {time.monotonic() - ts:.1f}s", flush=True)
    else:
        # Fallback when dense clouds were cleaned up (e.g., archive without PLYs)
        fb_v = m3_verts if len(m3_faces) > 0 else preloaded_tex_obj["verts"]  # type: ignore[index]
        fb_f = m3_faces if len(m3_faces) > 0 else preloaded_tex_obj["fv"]  # type: ignore[index]
        mesh_fallback_rast = rasterize_mesh_to_grid(fb_v, fb_f, grid, local_cam_z=local_cam_z)
        ground_src_z = mesh_fallback_rast["z_min"]
        ground_src_v = mesh_fallback_rast["covered"]
        local_ground_z = estimate_local_ground_surface(
            ground_src_z, ground_src_v, res=grid_res_m, max_z_grid=cam_ceiling
        )

    # Sky-ghost exclusion ceiling for point-cloud height/canopy classification
    point_z_cap = (local_ground_z + 40.0).astype(np.float32)
    if cam_ceiling is not None:
        point_z_cap = np.minimum(point_z_cap, cam_ceiling).astype(np.float32)

    # 3. Stream point-cloud stages onto grid (A1, A2, A3), excluding sky-ghosts from heights/core
    stage_grids: dict[str, dict[str, Any]] = {}
    for key in ("raw_dense", "filt_m20", "fpc_filter"):
        if present[key]:
            ts = time.monotonic()
            print(f"[mesh_quality] Streaming {key} ({paths[key].name})...", flush=True)
            stage_grids[key] = accumulate_ply_to_grid(
                paths[key], grid, compute_exg=(key == "raw_dense"), max_z_grid=point_z_cap
            )
            sg_ghost = stage_grids[key].get("sky_ghost_points", 0)
            ghost_note = f" (excluded {sg_ghost:,} sky-ghost pts)" if sg_ghost > 0 else ""
            print(
                f"  -> {stage_grids[key]['total_points']:,} pts{ghost_note} in {time.monotonic() - ts:.1f}s",
                flush=True,
            )

    # Build reference support, survey core, and Ground vs Canopy masks
    if "filt_m20" in stage_grids:
        surf_sg = stage_grids["filt_m20"]
        core_support = surf_sg["counts"] >= 2
        surf_z_mean = surf_sg["z_mean"]
    elif "fpc_filter" in stage_grids:
        surf_sg = stage_grids["fpc_filter"]
        core_support = surf_sg["counts"] >= 2
        surf_z_mean = surf_sg["z_mean"]
    elif "raw_dense" in stage_grids:
        surf_sg = stage_grids["raw_dense"]
        core_support = surf_sg["counts"] >= 4
        surf_z_mean = surf_sg["z_mean"]
    else:
        assert mesh_fallback_rast is not None
        core_support = mesh_fallback_rast["covered"]
        surf_z_mean = mesh_fallback_rast["z_max"]

    # Always use raw_dense ExG if present (preserves color on canopy points dropped by -20 filter!)
    ref_exg = (
        stage_grids["raw_dense"]["exg_mean"]
        if "raw_dense" in stage_grids and stage_grids["raw_dense"]["exg_mean"] is not None
        else (stage_grids["filt_m20"]["exg_mean"] if "filt_m20" in stage_grids else None)
    )

    core_mask = build_survey_core_mask(core_support, res=grid_res_m)

    # Optional independent DTM resolution (explicit dtm_path > dtm_gpkg > auto DEFAULT_DTM_PATH)
    resolved_dtm: Path | None = None
    if dtm_path is not None:
        resolved_dtm = Path(dtm_path)
    elif dtm_gpkg is not None:
        resolved_dtm = Path(dtm_gpkg)
    elif DEFAULT_DTM_PATH.is_file():
        resolved_dtm = DEFAULT_DTM_PATH
    dtm_pair = sample_dtm_and_slope_to_grid(resolved_dtm, grid, origin) if resolved_dtm is not None else None
    dtm_z = dtm_pair[0] if dtm_pair is not None else None
    dtm_slope_deg = dtm_pair[1] if dtm_pair is not None else None

    # Height above local ground: use non-ghost z_mean of raw_dense (if >=3 pts) falling back to surf z_mean
    # so canopies killed by -20 filter are STILL classified as canopy while sky-ghosts are NEVER canopy!
    if "raw_dense" in stage_grids:
        rd = stage_grids["raw_dense"]
        z_ref = np.where(rd["counts"] >= 3, rd["z_mean"], np.nan)
        if "filt_m20" in stage_grids:
            z_ref = np.where(np.isfinite(z_ref), z_ref, stage_grids["filt_m20"]["z_mean"])
        elif "fpc_filter" in stage_grids:
            z_ref = np.where(np.isfinite(z_ref), z_ref, stage_grids["fpc_filter"]["z_mean"])
        hag = z_ref - local_ground_z
    else:
        z_ref = surf_z_mean
        hag = z_ref - local_ground_z

    canopy_mask = core_mask & np.isfinite(hag) & (hag >= 2.0) & (hag <= 40.0)
    if cam_ceiling is not None:
        canopy_mask = canopy_mask & np.isfinite(z_ref) & (z_ref <= cam_ceiling)
    ground_mask = core_mask & np.isfinite(hag) & (hag > -1.5) & (hag < 1.0)
    canopy_green_mask = (
        canopy_mask & np.isfinite(ref_exg) & (ref_exg > 8.0)
        if ref_exg is not None
        else None
    )
    print(
        f"[mesh_quality] Core: {core_mask.sum() * cell_area / 1e4:.2f} ha | "
        f"Ground: {ground_mask.sum() * cell_area / 1e4:.2f} ha ({100.0 * ground_mask.sum() / max(1, core_mask.sum()):.1f}%) | "
        f"Canopy (>=2m): {canopy_mask.sum() * cell_area / 1e4:.2f} ha ({100.0 * canopy_mask.sum() / max(1, core_mask.sum()):.1f}%)",
        flush=True,
    )

    # 4. Group A — Stage-by-stage point-cloud attrition
    raw_counts = stage_grids["raw_dense"]["counts"] if "raw_dense" in stage_grids else None
    attrition: dict[str, Any] = {}
    for key in ("raw_dense", "filt_m20", "fpc_filter"):
        if key in stage_grids:
            sg = stage_grids[key]
            attrition[key] = _stage_grid_summary(
                sg["counts"],
                core_mask,
                ground_mask,
                canopy_mask,
                cell_area=cell_area,
                total_points=sg["total_points"],
                views_mean=sg["views_mean"],
                ref_counts=raw_counts if key != "raw_dense" else None,
            )

    # Compute exact stage-to-stage canopy attrition deltas
    attrition_deltas: dict[str, Any] = {}
    if "raw_dense" in attrition and "filt_m20" in attrition:
        if attrition["raw_dense"]["ground"] and attrition["filt_m20"]["ground"]:
            r_g = attrition["raw_dense"]["ground"]["points_in_zone"]
            f_g = attrition["filt_m20"]["ground"]["points_in_zone"]
            attrition_deltas["openmvs_m20_lost_ground_pct"] = round(100.0 * (1.0 - f_g / max(1, r_g)), 2)
        if attrition["raw_dense"]["canopy"] and attrition["filt_m20"]["canopy"]:
            r_c = attrition["raw_dense"]["canopy"]["points_in_zone"]
            f_c = attrition["filt_m20"]["canopy"]["points_in_zone"]
            attrition_deltas["openmvs_m20_lost_canopy_pct"] = round(100.0 * (1.0 - f_c / max(1, r_c)), 2)
    if "filt_m20" in attrition and "fpc_filter" in attrition:
        if attrition["filt_m20"]["ground"] and attrition["fpc_filter"]["ground"]:
            f_g = attrition["filt_m20"]["ground"]["points_in_zone"]
            p_g = attrition["fpc_filter"]["ground"]["points_in_zone"]
            attrition_deltas["odm_fpcfilter_lost_ground_pct"] = round(100.0 * (1.0 - p_g / max(1, f_g)), 2)
        if attrition["filt_m20"]["canopy"] and attrition["fpc_filter"]["canopy"]:
            f_c = attrition["filt_m20"]["canopy"]["points_in_zone"]
            p_c = attrition["fpc_filter"]["canopy"]["points_in_zone"]
            attrition_deltas["odm_fpcfilter_lost_canopy_pct"] = round(100.0 * (1.0 - p_c / max(1, f_c)), 2)

    # 5. Group B — Mesh rasterization, topology, and hole census (3D untextured, 3D textured, 2.5D)
    mesh_reports: dict[str, Any] = {}
    untex_rast: dict[str, Any] | None = None
    tex_rast: dict[str, Any] | None = None
    tex_obj_data: dict[str, Any] | None = None

    if present["mesh_3d"]:
        ts = time.monotonic()
        print("[mesh_quality] Analyzing untextured 3D mesh (odm_mesh.ply)...", flush=True)
        untex_rast = rasterize_mesh_to_grid(
            m3_verts,
            m3_faces,
            grid,
            local_ground_z=local_ground_z,
            local_cam_z=local_cam_z,
            sky_margin_m=40.0,
        )
        untex_topo = compute_mesh_topology(
            m3_verts,
            m3_faces,
            grid=grid,
            canopy_mask=canopy_mask,
            ground_mask=ground_mask,
            local_ground_z=local_ground_z,
            local_cam_z=local_cam_z,
            core_mask=core_mask,
        )
        untex_holes = compute_hole_census(
            untex_rast["covered"],
            core_mask,
            canopy_mask,
            ground_mask,
            grid,
            origin,
            physical_covered_mask=untex_rast["covered_physical"],
        )
        mesh_reports["untextured_3d"] = {
            "topology": untex_topo,
            "holes": untex_holes,
            "valid_faces_rasterized": untex_rast["n_faces_valid"],
            "underground_faces_excluded": untex_rast["n_faces_underground"],
            "sky_faces_excluded": untex_rast["n_faces_sky"],
        }
        print(
            f"  -> {len(m3_faces):,} faces | interior holes={untex_holes['total_hole_pct']:.3f}% "
            f"(phys={untex_holes['physical_interior_hole_pct']:.3f}%, "
            f"canopy={untex_holes['canopy_hole_pct']:.3f}%, ground={untex_holes['ground_hole_pct']:.3f}%) "
            f"in {time.monotonic() - ts:.1f}s",
            flush=True,
        )

    if present["textured_3d"]:
        ts = time.monotonic()
        print("[mesh_quality] Parsing & analyzing textured 3D mesh (odm_textured_model_geo.obj)...", flush=True)
        tex_obj_data = preloaded_tex_obj if preloaded_tex_obj is not None else read_obj_mesh(paths["textured_3d"])
        tex_rast = rasterize_mesh_to_grid(
            tex_obj_data["verts"],
            tex_obj_data["fv"],
            grid,
            local_ground_z=local_ground_z,
            local_cam_z=local_cam_z,
            sky_margin_m=40.0,
        )
        tex_topo = compute_mesh_topology(
            tex_obj_data["verts"],
            tex_obj_data["fv"],
            grid=grid,
            canopy_mask=canopy_mask,
            ground_mask=ground_mask,
            local_ground_z=local_ground_z,
            local_cam_z=local_cam_z,
            core_mask=core_mask,
        )
        tex_holes = compute_hole_census(
            tex_rast["covered"],
            core_mask,
            canopy_mask,
            ground_mask,
            grid,
            origin,
            physical_covered_mask=tex_rast["covered_physical"],
        )
        mesh_reports["textured_3d"] = {
            "topology": tex_topo,
            "holes": tex_holes,
            "valid_faces_rasterized": tex_rast["n_faces_valid"],
            "underground_faces_excluded": tex_rast["n_faces_underground"],
            "sky_faces_excluded": tex_rast["n_faces_sky"],
        }
        print(
            f"  -> {len(tex_obj_data['fv']):,} faces | interior holes={tex_holes['total_hole_pct']:.3f}% "
            f"(phys={tex_holes['physical_interior_hole_pct']:.3f}%, "
            f"canopy={tex_holes['canopy_hole_pct']:.3f}%, ground={tex_holes['ground_hole_pct']:.3f}%) "
            f"in {time.monotonic() - ts:.1f}s",
            flush=True,
        )

    if present["mesh_25d"]:
        ts = time.monotonic()
        print("[mesh_quality] Analyzing 2.5D mesh (odm_25dmesh.ply)...", flush=True)
        m25_verts, m25_faces = read_ply_mesh(paths["mesh_25d"])
        m25_rast = rasterize_mesh_to_grid(
            m25_verts,
            m25_faces,
            grid,
            local_ground_z=local_ground_z,
            local_cam_z=local_cam_z,
            sky_margin_m=40.0,
        )
        m25_holes = compute_hole_census(
            m25_rast["covered"],
            core_mask,
            canopy_mask,
            ground_mask,
            grid,
            origin,
            physical_covered_mask=m25_rast["covered_physical"],
        )
        mesh_reports["mesh_25d"] = {
            "n_vertices": int(len(m25_verts)),
            "n_faces": int(len(m25_faces)),
            "holes": m25_holes,
        }
        print(
            f"  -> {len(m25_faces):,} faces | interior holes={m25_holes['total_hole_pct']:.3f}% "
            f"in {time.monotonic() - ts:.1f}s",
            flush=True,
        )

    # Texrecon unseen-face deletion impact (the direct delta between untextured and textured 3D mesh!)
    if untex_rast is not None and tex_rast is not None:
        nf_u = mesh_reports["untextured_3d"]["topology"]["n_faces"]
        nf_t = mesh_reports["textured_3d"]["topology"]["n_faces"]
        added_holes_all = core_mask & untex_rast["covered"] & (~tex_rast["covered"])
        added_holes_can = added_holes_all & canopy_mask
        added_holes_gnd = added_holes_all & ground_mask
        attrition_deltas["texrecon_faces_dropped"] = int(nf_u - nf_t)
        attrition_deltas["texrecon_faces_dropped_pct"] = round(100.0 * (nf_u - nf_t) / max(1, nf_u), 2)
        attrition_deltas["texrecon_added_hole_area_m2"] = round(float(added_holes_all.sum() * cell_area), 2)
        attrition_deltas["texrecon_added_canopy_hole_m2"] = round(float(added_holes_can.sum() * cell_area), 2)
        attrition_deltas["texrecon_added_ground_hole_m2"] = round(float(added_holes_gnd.sum() * cell_area), 2)
        total_tex_hole_m2 = mesh_reports["textured_3d"]["holes"]["total_hole_area_m2"]
        attrition_deltas["share_of_textured_holes_caused_by_texrecon_pct"] = round(
            100.0 * float(added_holes_all.sum() * cell_area) / max(1e-6, total_tex_hole_m2), 1
        ) if total_tex_hole_m2 > 0 else 0.0

    # 6. Group C — Canopy Geometry & Structure (sky-ghost points excluded via point_z_cap!)
    canopy_structure: dict[str, Any] = {}
    if present["raw_dense"]:
        print("[mesh_quality] Computing canopy vertical structure (p90-p10 thickness & treetop loss)...", flush=True)
        raw_q = compute_masked_cell_quantiles_ply(
            paths["raw_dense"], grid, canopy_mask, max_z_grid=point_z_cap
        )
        canopy_structure["raw_dense"] = {
            k: v for k, v in raw_q.items() if k not in ("z_p95_map", "thickness_map")
        }
        raw_p95_map = raw_q.get("z_p95_map")
    else:
        raw_p95_map = None

    if present["filt_m20"]:
        filt_q = compute_masked_cell_quantiles_ply(
            paths["filt_m20"], grid, canopy_mask, max_z_grid=point_z_cap
        )
        canopy_structure["filt_m20"] = {
            k: v for k, v in filt_q.items() if k not in ("z_p95_map", "thickness_map")
        }

    # Mesh canopy treetop preservation & normal dispersion
    active_rast = tex_rast if tex_rast is not None else untex_rast
    if active_rast is not None:
        m_can = canopy_mask & active_rast["covered"]
        m_gnd = ground_mask & active_rast["covered"]
        if raw_p95_map is not None:
            both = m_can & np.isfinite(raw_p95_map) & np.isfinite(active_rast["z_max"])
            if np.any(both):
                dz_top = active_rast["z_max"][both] - raw_p95_map[both]
                canopy_structure["treetop_height_delta_mesh_minus_raw_p95_m"] = {
                    "n_cells": int(both.sum()),
                    "median": round(float(np.median(dz_top)), 3),
                    "p10": round(float(np.percentile(dz_top, 10)), 3),
                    "p90": round(float(np.percentile(dz_top, 90)), 3),
                }
        # Normal dispersion & triangle density in canopy vs ground
        for label, mm in (("ground", m_gnd), ("canopy", m_can)):
            nzs = active_rast["nz_std"][mm]
            nzs = nzs[np.isfinite(nzs)]
            tc = active_rast["tri_count"][mm].astype(np.float64) / cell_area
            canopy_structure[f"mesh_{label}_surface"] = {
                "triangles_per_m2_median": round(float(np.median(tc)), 1) if len(tc) else None,
                "normal_z_std_median": round(float(np.median(nzs)), 4) if len(nzs) else None,
            }

    if dtm_z is not None and np.any(ground_mask):
        g_diff = local_ground_z[ground_mask] - dtm_z[ground_mask]
        g_diff = g_diff[np.isfinite(g_diff)]
        if len(g_diff) > 0:
            canopy_structure["local_ground_vs_dtm_m"] = {
                "median": round(float(np.median(g_diff)), 3),
                "rmse": round(float(np.sqrt(np.mean(g_diff * g_diff))), 3),
            }

    # Independent DTM cross-check on active 3D mesh + ground estimator
    if dtm_z is not None:
        if tex_obj_data is not None and len(tex_obj_data["fv"]) > 0:
            dtm_v, dtm_f = tex_obj_data["verts"], tex_obj_data["fv"]
        else:
            dtm_v, dtm_f = m3_verts, m3_faces
        dtm_check = compute_dtm_check(
            dtm_v,
            dtm_f,
            dtm_z,
            local_ground_z,
            core_mask,
            grid,
            dtm_path=resolved_dtm,
            dtm_slope_deg=dtm_slope_deg,
        )
        if dtm_check.get("available"):
            ss = dtm_check.get("slope_strata") or {}
            pt = dtm_check.get("plane_tilt") or {}
            flat_s = ss.get("flat_lt5deg") or {}
            steep_s = ss.get("steep_ge20deg") or {}
            flat_std = f"{flat_s['std_m']:.2f}m" if flat_s.get("std_m") is not None else "n/a"
            flat_gt5 = (
                f"{flat_s['frac_gt5m_below'] * 100.0:.1f}%"
                if flat_s.get("frac_gt5m_below") is not None
                else "n/a"
            )
            steep_med = f"{steep_s['med_m']:+.2f}m" if steep_s.get("med_m") is not None else "n/a"
            tilt_str = f"{pt['tilt_deg']:.2f}°" if pt.get("tilt_deg") is not None else "n/a"
            print(
                f"[mesh_quality] DTM slope-stratified: flat<5° std={flat_std} (gt5m_below={flat_gt5}), "
                f"steep>=20° med={steep_med}, global tilt={tilt_str}",
                flush=True,
            )
    else:
        dtm_check = {"available": False}

    # 7. Group D — Texture Atlas UV Density & Orthophoto Sharpness
    uv_atlas: dict[str, Any] = {}
    if tex_obj_data is not None:
        print("[mesh_quality] Computing UV texel density & texture atlas stats...", flush=True)
        uv_atlas = compute_uv_and_atlas_metrics(
            tex_obj_data,
            grid,
            canopy_mask,
            ground_mask,
            core_mask=core_mask,
            local_ground_z=local_ground_z,
        )

    ortho_sharp: dict[str, Any] = {"available": False}
    if present["ortho"]:
        print("[mesh_quality] Computing orthophoto sharpness (Ground vs Canopy)...", flush=True)
        ortho_sharp = compute_ortho_sharpness(
            paths["ortho"],
            grid,
            origin,
            core_mask,
            ground_mask,
            canopy_mask,
            canopy_green_mask,
        )

    # Save diagnostic PNG
    diag_png = out_dir / "mesh_quality_maps.png"
    if save_maps:
        save_diagnostic_maps(
            diag_png,
            hag=hag,
            core_mask=core_mask,
            canopy_mask=canopy_mask,
            raw_counts=raw_counts,
            filt_counts=stage_grids["filt_m20"]["counts"] if "filt_m20" in stage_grids else None,
            mesh_untex_cov=untex_rast["covered"] if untex_rast is not None else None,
            mesh_tex_cov=tex_rast["covered"] if tex_rast is not None else None,
            title=f"Mesh & Canopy Quality Diagnostics — {ws.name}",
        )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "workspace": str(ws),
        "site_name": ws.name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_sec": round(time.monotonic() - t0, 2),
        "crs": crs_str,
        "local_origin": [float(origin[0]), float(origin[1]), float(origin[2])],
        "grid": grid,
        "artifacts_present": present,
        "cameras_loaded": int(len(cam_centers)) if cam_centers is not None else 0,
        "strata_summary": {
            "core_area_ha": round(float(core_mask.sum() * cell_area / 1e4), 3),
            "ground_area_ha": round(float(ground_mask.sum() * cell_area / 1e4), 3),
            "canopy_area_ha": round(float(canopy_mask.sum() * cell_area / 1e4), 3),
            "canopy_green_area_ha": (
                round(float(canopy_green_mask.sum() * cell_area / 1e4), 3)
                if canopy_green_mask is not None
                else None
            ),
            "canopy_share_of_core_pct": round(100.0 * float(canopy_mask.sum()) / max(1, int(core_mask.sum())), 2),
        },
        "stage_attrition": attrition,
        "attrition_deltas": attrition_deltas,
        "meshes": mesh_reports,
        "canopy_structure": canopy_structure,
        "dtm_check": dtm_check,
        "texture_uv_atlas": uv_atlas,
        "ortho_sharpness": ortho_sharp,
        "dense_z_bimodality": compute_dense_z_bimodality_frac(
            odm_input / "opensfm" / "undistorted" / "openmvs" / "scene_dense.ply",
            grid,
            ground_mask,
        ),
        "diagnostic_map_png": str(diag_png) if save_maps else None,
    }
    report["unified_regression_gates"] = evaluate_unified_regression_gates(report, workspace=ws)
    return report


# ---------------------------------------------------------------------------
# Baseline Comparison & Markdown Formatter
# ---------------------------------------------------------------------------
def compute_dense_z_bimodality_frac(
    ply_path: Path,
    grid_spec: dict[str, Any],
    ground_mask: np.ndarray,
    *,
    cell_size_m: float = 2.0,
    min_pts_per_cell: int = 8,
    min_spread_m: float = 3.0,
    min_mode_gap_m: float = 2.5,
    max_points: int = 8_000_000,
) -> dict[str, Any]:
    """Detect bimodal double-sheet Z ghosts in flat ground cells of a dense point cloud.

    A 2 m ground cell is flagged bimodal if `p90 - p10 > min_spread_m` AND splitting at the
    midpoint `(p10 + p90)/2` yields >= 25% of points on each side whose medians differ by
    `>= min_mode_gap_m` (catches Kfar Saba Flight-1 +6..8 m floating sheet directly!).
    """
    if not ply_path.is_file():
        return {"n_ground_cells_checked": 0, "n_bimodal_cells": 0, "dense_z_bimodality_frac": 0.0}
    res = float(grid_spec["res"])
    x0, y0 = float(grid_spec["x0"]), float(grid_spec["y0"])
    nx, ny = int(grid_spec["nx"]), int(grid_spec["ny"])
    factor = max(1, int(round(float(cell_size_m) / max(res, 1e-6))))
    cnx = (nx + factor - 1) // factor
    cny = (ny + factor - 1) // factor
    # Coarse ground mask (cell is ground if >= 75% of fine subcells are ground)
    pad_y = cny * factor - ny
    pad_x = cnx * factor - nx
    g_pad = np.pad(ground_mask.astype(np.uint8), ((0, pad_y), (0, pad_x)), constant_values=0)
    g_blk = g_pad.reshape(cny, factor, cnx, factor).mean(axis=(1, 3))
    coarse_g = (g_blk >= 0.75).ravel()

    cell_chunks = []
    z_chunks = []
    collected = 0
    for chunk in iter_ply_vertex_chunks(ply_path):
        if collected >= max_points:
            break
        x = np.asarray(chunk["x"], dtype=np.float64)
        y = np.asarray(chunk["y"], dtype=np.float64)
        z = np.asarray(chunk["z"], dtype=np.float32)
        cx = np.floor((x - x0) / (res * factor)).astype(np.int64)
        cy = np.floor((y - y0) / (res * factor)).astype(np.int64)
        ok = (cx >= 0) & (cx < cnx) & (cy >= 0) & (cy < cny) & np.isfinite(z)
        if not np.any(ok):
            continue
        flat = (cy[ok] * cnx + cx[ok]).astype(np.int32)
        in_g = coarse_g[flat]
        if not np.any(in_g):
            continue
        cell_chunks.append(flat[in_g])
        z_chunks.append(z[ok][in_g])
        collected += int(np.count_nonzero(in_g))

    if collected == 0:
        return {"n_ground_cells_checked": 0, "n_bimodal_cells": 0, "dense_z_bimodality_frac": 0.0}

    cells = np.concatenate(cell_chunks)
    zs = np.concatenate(z_chunks)
    order = np.lexsort((zs, cells))
    cells = cells[order]
    zs = zs[order]
    breaks = np.flatnonzero(np.diff(cells)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(cells)]))
    counts = ends - starts
    good = counts >= int(min_pts_per_cell)
    s_g = starts[good]
    e_g = ends[good]
    c_g = counts[good]
    n_checked = int(len(s_g))
    if n_checked == 0:
        return {"n_ground_cells_checked": 0, "n_bimodal_cells": 0, "dense_z_bimodality_frac": 0.0}

    p10 = zs[s_g + ((c_g - 1) * 0.10).astype(np.int64)]
    p90 = zs[s_g + ((c_g - 1) * 0.90).astype(np.int64)]
    wide = np.flatnonzero((p90 - p10) > float(min_spread_m))
    n_bimodal = 0
    for idx in wide:
        seg = zs[s_g[idx] : e_g[idx]]
        mid = 0.5 * (float(p10[idx]) + float(p90[idx]))
        lo = seg[seg <= mid]
        hi = seg[seg > mid]
        if len(lo) >= 0.25 * len(seg) and len(hi) >= 0.25 * len(seg):
            if (float(np.median(hi)) - float(np.median(lo))) >= float(min_mode_gap_m):
                n_bimodal += 1

    frac = float(n_bimodal) / float(n_checked)
    return {
        "n_ground_cells_checked": n_checked,
        "n_bimodal_cells": n_bimodal,
        "dense_z_bimodality_frac": round(frac, 5),
        "dense_z_bimodality_pct": round(100.0 * frac, 3),
    }


def evaluate_unified_regression_gates(
    report: Mapping[str, Any],
    *,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the 5 automated unified-recipe regression QA gates:

      1. `undistort_border_leak_px == 0`
      2. `intrinsics_pp_drift_px <= 30.0` AND `max_abs_tangential <= 0.003`
      3. `per_flight_dtm_z_spread_m < 1.5`
      4. `dense_z_bimodality_frac < 0.01` (< 1.0%)
      5. `fake_edge_shingle_ratio` in `[0.45, 1.25]`
    """
    failed: list[str] = []
    metrics: dict[str, Any] = {}

    # 1. Undistort border leak px (from texrecon_datacost stats if present)
    leak_px = None
    if workspace is not None:
        for cand in (
            workspace / "odm_input" / "odm_texturing" / "custom_datacost.stats.json",
            workspace / "texrecon_datacost.stats.json",
        ):
            if cand.is_file():
                try:
                    dc = json.loads(cand.read_text(encoding="utf-8"))
                    uvm = dc.get("undistort_valid_mask")
                    if isinstance(uvm, dict) and "leaked_black_px" in uvm:
                        leak_px = int(uvm["leaked_black_px"])
                        break
                except Exception:
                    pass
    metrics["undistort_border_leak_px"] = leak_px
    if leak_px is not None and leak_px > 0:
        failed.append(f"undistort_border_leak_px ({leak_px} != 0)")

    # 2 & 3. Sparse gate intrinsics drift + per-flight Z spread
    pp_drift = None
    max_tang = None
    z_spread = None
    if workspace is not None:
        sg_path = workspace / "stage1_sparse_gate.json"
        if sg_path.is_file():
            try:
                sg = json.loads(sg_path.read_text(encoding="utf-8"))
                gm = sg.get("gate", {}).get("metrics", {})
                pp_drift = gm.get("intrinsics_pp_drift_px")
                max_tang = gm.get("max_abs_tangential")
                if max_tang is None:
                    cc = sg.get("camera_converged", {})
                    if "p1" in cc and "p2" in cc:
                        max_tang = round(max(abs(float(cc["p1"])), abs(float(cc["p2"]))), 6)
                z_spread = gm.get("per_flight_dtm_z_spread_m")
                if z_spread is None:
                    z_spread = sg.get("gps_residuals", {}).get("overall", {}).get("inter_flight_dZ_med_range_m")
            except Exception:
                pass
    metrics["intrinsics_pp_drift_px"] = pp_drift
    metrics["max_abs_tangential"] = max_tang
    metrics["per_flight_dtm_z_spread_m"] = z_spread
    if pp_drift is not None and float(pp_drift) > 30.0:
        failed.append(f"intrinsics_pp_drift_px ({float(pp_drift):.2f} > 30.0)")
    if max_tang is not None and float(max_tang) > 0.003:
        failed.append(f"max_abs_tangential ({float(max_tang):.5f} > 0.003)")
    if z_spread is not None and float(z_spread) >= 1.5:
        failed.append(f"per_flight_dtm_z_spread_m ({float(z_spread):.3f} >= 1.5)")

    # 4. Dense Z bimodality fraction
    bimod = report.get("dense_z_bimodality")
    bimod_frac = bimod.get("dense_z_bimodality_frac") if isinstance(bimod, Mapping) else None
    metrics["dense_z_bimodality_frac"] = bimod_frac
    if bimod_frac is not None and float(bimod_frac) >= 0.01:
        failed.append(f"dense_z_bimodality_frac ({100.0 * float(bimod_frac):.2f}% >= 1.0%)")

    # 5. Fake edge shingle ratio (rendered/real ground Tenengrad ratio, with
    # Laplacian fallback & uncorrelated-shingle guard). Genuinely sharper meshes
    # on motion-blurred source video (high ground_ncc >= 0.70 & PSNR >= 19.5 dB
    # with zero border leak) are exempt from the upper 1.25 cap.
    ft_kf = _get_path(report, "flythrough.keyframes_real_vs_rendered")
    shingle_ratio = None
    ground_lap_ratio = None
    ground_ncc = None
    psnr_db = None
    if isinstance(ft_kf, Mapping):
        gt_ret = ft_kf.get("ground_tenengrad_retention_pct")
        gl_ret = ft_kf.get("ground_lap_retention_pct")
        if gl_ret is not None:
            ground_lap_ratio = round(float(gl_ret) / 100.0, 4)
        if gt_ret is not None:
            shingle_ratio = round(float(gt_ret) / 100.0, 4)
        elif ground_lap_ratio is not None:
            shingle_ratio = ground_lap_ratio
        if ft_kf.get("ground_ncc_median") is not None:
            ground_ncc = float(ft_kf["ground_ncc_median"])
        if ft_kf.get("psnr_db_median") is not None:
            psnr_db = float(ft_kf["psnr_db_median"])
    metrics["fake_edge_shingle_ratio"] = shingle_ratio
    metrics["ground_lap_ratio"] = ground_lap_ratio
    genuinely_sharper = (
        ground_ncc is not None
        and psnr_db is not None
        and ground_ncc >= 0.70
        and psnr_db >= 19.5
        and (leak_px is None or leak_px == 0)
    )
    if shingle_ratio is not None:
        if float(shingle_ratio) < 0.45:
            failed.append(f"fake_edge_shingle_ratio ({float(shingle_ratio):.3f} < 0.45)")
        elif float(shingle_ratio) > 1.25 and not genuinely_sharper:
            failed.append(f"fake_edge_shingle_ratio ({float(shingle_ratio):.3f} outside [0.45, 1.25])")
    if (
        ground_lap_ratio is not None
        and ground_ncc is not None
        and float(ground_lap_ratio) > 1.55
        and float(ground_ncc) < 0.55
        and (
            psnr_db is None
            or float(psnr_db) < 19.0
            or (shingle_ratio is not None and float(shingle_ratio) > 1.25)
            or (leak_px is not None and int(leak_px) > 0)
        )
    ):
        failed.append(
            f"uncorrelated_shingle_lap_ratio ({float(ground_lap_ratio):.3f} > 1.55 with ncc={float(ground_ncc):.3f} < 0.55)"
        )

    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "metrics": metrics,
        "thresholds": {
            "undistort_border_leak_px": 0,
            "intrinsics_pp_drift_px_max": 30.0,
            "max_abs_tangential": 0.003,
            "per_flight_dtm_z_spread_m_lt": 1.5,
            "dense_z_bimodality_frac_lt": 0.01,
            "fake_edge_shingle_ratio_range": [0.45, 1.25],
        },
    }


def _get_path(d: Mapping[str, Any] | None, path: str) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, Mapping) or k not in cur:
            return None
        cur = cur[k]
    return cur


def format_markdown_report(
    report: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
) -> str:
    """Format a concise, actionable Markdown scorecard (+ optional delta vs baseline)."""
    lines: list[str] = []
    title = f"# Mesh, Canopy & Visual Quality Report — `{report.get('site_name', 'site')}`"
    lines.append(title)
    lines.append("")
    lines.append(
        f"- Workspace: `{report.get('workspace')}`  \n"
        f"- Core area: **{report['strata_summary']['core_area_ha']} ha** "
        f"(Ground: {report['strata_summary']['ground_area_ha']} ha, "
        f"Canopy >=2 m: {report['strata_summary']['canopy_area_ha']} ha = "
        f"{report['strata_summary']['canopy_share_of_core_pct']}% of core)  \n"
        f"- Computed in: {report.get('runtime_sec')} s"
    )
    if baseline is not None:
        lines.append(f"- Baseline: `{baseline.get('workspace')}`")
    lines.append("")

    # Compact headline table
    rows = [
        ("Raw dense canopy density (pts/m² med)", "stage_attrition.raw_dense.canopy.density_pts_per_m2_median", "higher"),
        ("OpenMVS -20 canopy point loss (%)", "attrition_deltas.openmvs_m20_lost_canopy_pct", "lower"),
        ("OpenMVS -20 ground point loss (%)", "attrition_deltas.openmvs_m20_lost_ground_pct", "lower"),
        ("ODM FPCFilter canopy point loss (%)", "attrition_deltas.odm_fpcfilter_lost_canopy_pct", "lower"),
        ("Untextured 3D mesh interior holes (%)", "meshes.untextured_3d.holes.total_hole_pct", "lower"),
        ("Untextured 3D mesh canopy holes (%)", "meshes.untextured_3d.holes.canopy_hole_pct", "lower"),
        ("texrecon dropped unseen faces (%)", "attrition_deltas.texrecon_faces_dropped_pct", "lower"),
        ("Textured 3D mesh interior holes (%)", "meshes.textured_3d.holes.total_hole_pct", "lower"),
        ("Textured 3D mesh physical interior holes (%)", "meshes.textured_3d.holes.physical_interior_hole_pct", "lower"),
        ("Textured 3D mesh canopy holes (%)", "meshes.textured_3d.holes.canopy_hole_pct", "lower"),
        ("Textured 3D mesh ground holes (%)", "meshes.textured_3d.holes.ground_hole_pct", "lower"),
        ("Textured 3D mesh holes >= 2 m² (count)", "meshes.textured_3d.holes.hole_count_ge_2m2", "lower"),
        ("Textured 3D mesh largest hole (m²)", "meshes.textured_3d.holes.largest_hole_m2", "lower"),
        ("Textured 3D mesh physical largest hole (m²)", "meshes.textured_3d.holes.physical_largest_hole_m2", "lower"),
        ("Untextured 3D boundary edges (count)", "meshes.untextured_3d.topology.n_boundary_edges", "lower"),
        ("Textured 3D boundary edges (count)", "meshes.textured_3d.topology.n_boundary_edges", "lower"),
        ("Textured 3D boundary edge ratio (%)", "meshes.textured_3d.topology.boundary_edge_ratio_pct", "lower"),
        ("Textured 3D boundary edge length (m)", "meshes.textured_3d.topology.boundary_edge_length_m", "lower"),
        ("Textured 3D underground balloon faces (%)", "meshes.textured_3d.topology.underground_balloon.face_pct", "lower"),
        ("Textured 3D sky-ghost >40m faces (%)", "meshes.textured_3d.topology.sky_ghost.sky_ghost_gt40m_faces_pct", "lower"),
        ("Textured 3D sky-ghost >40m area (ha)", "meshes.textured_3d.topology.sky_ghost.sky_ghost_gt40m_area_ha", "lower"),
        ("Textured 3D sky-ghost above cam-10m faces (%)", "meshes.textured_3d.topology.sky_ghost.sky_ghost_above_cam_faces_pct", "lower"),
        ("Textured 3D sky-ghost above cam-10m area (ha)", "meshes.textured_3d.topology.sky_ghost.sky_ghost_above_cam_area_ha", "lower"),
        ("Textured 3D plunge depth p01 below ground (m)", "meshes.textured_3d.topology.edge_plunge.plunge_depth_below_ground_p01_m", "higher"),
        ("Textured 3D min Z below ground (m)", "meshes.textured_3d.topology.edge_plunge.min_z_below_ground_m", "higher"),
        ("Textured 3D faces >5m below ground area (%)", "meshes.textured_3d.topology.edge_plunge.faces_below_ground_5m_area_pct", "lower"),
        ("Textured 3D faces >5m below ground area (ha)", "meshes.textured_3d.topology.edge_plunge.faces_below_ground_5m_area_ha", "lower"),
        ("Textured 3D faces >25m below ground area (%)", "meshes.textured_3d.topology.edge_plunge.faces_below_ground_25m_area_pct", "lower"),
        ("Textured 3D downward-normal faces (%)", "meshes.textured_3d.topology.edge_plunge.downward_normal_face_pct", "lower"),
        ("Textured 3D downward-normal area (%)", "meshes.textured_3d.topology.edge_plunge.downward_normal_area_pct", "lower"),
        ("Textured 3D core double-sheet upward ratio", "meshes.textured_3d.topology.edge_plunge.double_sheet_core_upward_ratio", "lower"),
        ("Textured 3D core double-sheet downward ratio", "meshes.textured_3d.topology.edge_plunge.double_sheet_core_downward_ratio", "lower"),
        ("Textured 3D huge triangles >5m area (%)", "meshes.textured_3d.topology.edge_plunge.huge_triangle_area_pct", "lower"),
        ("Textured 3D max triangle edge (m)", "meshes.textured_3d.topology.edge_plunge.max_edge_m", "lower"),
        ("DTM check — datum offset (m)", "dtm_check.datum_offset_m", "info"),
        ("DTM check — mesh vs DTM p01 (m)", "dtm_check.mesh_vs_dtm_p01_m", "higher"),
        ("DTM check — mesh vs DTM p99 (m)", "dtm_check.mesh_vs_dtm_p99_m", "lower"),
        ("DTM check — mesh >5m below DTM (ha)", "dtm_check.mesh_below_dtm_5m_ha", "lower"),
        ("DTM check — mesh >40m above DTM (ha)", "dtm_check.mesh_above_dtm_40m_ha", "lower"),
        ("DTM check — ground est max err vs DTM (m)", "dtm_check.ground_est_vs_dtm_max_err_m", "lower"),
        ("DTM check — terrain relief p99-p01 (m)", "dtm_check.slope_strata.dtm_relief_m", "info"),
        ("DTM check — flat <5° residual std (m)", "dtm_check.slope_strata.flat_lt5deg.std_m", "lower"),
        ("DTM check — flat <5° >5m below frac", "dtm_check.slope_strata.flat_lt5deg.frac_gt5m_below", "lower"),
        ("DTM check — moderate 5–20° residual med (m)", "dtm_check.slope_strata.moderate_5_20deg.med_m", "info"),
        ("DTM check — steep >=20° residual med (m)", "dtm_check.slope_strata.steep_ge20deg.med_m", "info"),
        ("DTM check — global plane tilt (deg)", "dtm_check.plane_tilt.tilt_deg", "lower"),
        ("DTM check — plane tilt E (m/km)", "dtm_check.plane_tilt.slope_e_m_per_km", "info"),
        ("DTM check — plane tilt N (m/km)", "dtm_check.plane_tilt.slope_n_m_per_km", "info"),
        ("2.5D mesh interior holes (%)", "meshes.mesh_25d.holes.total_hole_pct", "lower"),
        ("Canopy thickness p90-p10 raw (m med)", "canopy_structure.raw_dense.thickness_p90_p10_m.median", "info"),
        ("Canopy thickness p90-p10 after -20 (m med)", "canopy_structure.filt_m20.thickness_p90_p10_m.median", "higher"),
        ("Treetop height delta mesh - raw p95 (m med)", "canopy_structure.treetop_height_delta_mesh_minus_raw_p95_m.median", "higher"),
        ("Canopy triangle max-edge median (m)", "meshes.textured_3d.topology.triangle_max_edge_canopy_m.p50", "lower"),
        ("Texture atlases (count)", "texture_uv_atlas.n_atlases", "info"),
        ("UV unseen flat faces <=0.65 px² (%)", "texture_uv_atlas.unseen_flat_face_pct", "lower"),
        ("UV in-core upward unseen faces (%)", "texture_uv_atlas.unseen_core_upward_face_pct", "lower"),
        ("UV in-core upward unseen area (ha)", "texture_uv_atlas.unseen_core_upward_area_ha", "lower"),
        ("UV texel density — ground (cm/texel med)", "texture_uv_atlas.texel_density_ground.median_cm_per_texel", "lower"),
        ("UV texel density — canopy (cm/texel med)", "texture_uv_atlas.texel_density_canopy.median_cm_per_texel", "lower"),
        ("UV seen core upward density (cm/texel med)", "texture_uv_atlas.texel_density_seen_core_upward.median_cm_per_texel", "lower"),
        ("UV seen core upward density (cm/texel p90)", "texture_uv_atlas.texel_density_seen_core_upward.p90_cm_per_texel", "lower"),
        ("UV seen core upward area >15 cm/texel (%)", "texture_uv_atlas.texel_density_seen_core_upward.area_gt_15cm_pct", "lower"),
        ("UV seen core upward area >25 cm/texel (%)", "texture_uv_atlas.texel_density_seen_core_upward.area_gt_25cm_pct", "lower"),
        ("Ortho sharpness — ground (Lap var med)", "ortho_sharpness.ground.laplacian_var_median", "higher"),
        ("Ortho sharpness — canopy (Lap var med)", "ortho_sharpness.canopy.laplacian_var_median", "higher"),
        ("Ortho sharpness — green trees (Lap var med)", "ortho_sharpness.canopy_trees_green.laplacian_var_median", "higher"),
        ("Ortho canopy / ground sharpness ratio", "ortho_sharpness.canopy_to_ground_lap_ratio", "higher"),
        ("Flythrough keyframe interior holes (% mean)", "flythrough.keyframes_real_vs_rendered.interior_hole_pct_mean", "lower"),
        ("Flythrough keyframe visible unseen pixels (% mean)", "flythrough.keyframes_real_vs_rendered.visible_unseen_pixel_pct_mean", "lower"),
        ("Flythrough keyframe visible unseen pixels (% max)", "flythrough.keyframes_real_vs_rendered.visible_unseen_pixel_pct_max", "lower"),
        ("Flythrough keyframe PSNR vs real (dB med)", "flythrough.keyframes_real_vs_rendered.psnr_db_median", "higher"),
        ("Flythrough keyframe ground NCC vs real", "flythrough.keyframes_real_vs_rendered.ground_ncc_median", "higher"),
        ("Flythrough keyframe canopy NCC vs real", "flythrough.keyframes_real_vs_rendered.canopy_ncc_median", "higher"),
        ("Flythrough keyframe ground Edge-NCC vs real", "flythrough.keyframes_real_vs_rendered.ground_edge_ncc_median", "higher"),
        ("Flythrough keyframe canopy Edge-NCC vs real", "flythrough.keyframes_real_vs_rendered.canopy_edge_ncc_median", "higher"),
        ("Flythrough keyframe ground Tenengrad retention (%)", "flythrough.keyframes_real_vs_rendered.ground_tenengrad_retention_pct", "higher"),
        ("Flythrough keyframe canopy Tenengrad retention (%)", "flythrough.keyframes_real_vs_rendered.canopy_tenengrad_retention_pct", "higher"),
        ("Flythrough low-alt interior holes (% mean)", "flythrough.low_alt_oblique.interior_hole_pct_mean", "lower"),
        ("Flythrough low-alt worst-frame holes (%)", "flythrough.low_alt_oblique.interior_hole_pct_max", "lower"),
        ("Flythrough low-alt frames >1% holes (%)", "flythrough.low_alt_oblique.frames_gt_1pct_holes_pct", "lower"),
        ("Flythrough low-alt visible unseen pixels (% mean)", "flythrough.low_alt_oblique.visible_unseen_pixel_pct_mean", "lower"),
        ("Flythrough low-alt visible unseen pixels (% max)", "flythrough.low_alt_oblique.visible_unseen_pixel_pct_max", "lower"),
        ("Flythrough low-alt canopy Lap var med", "flythrough.low_alt_oblique.canopy_lap_median", "higher"),
        ("Flythrough low-alt canopy/ground Lap ratio", "flythrough.low_alt_oblique.canopy_to_ground_lap_ratio", "higher"),
    ]

    if baseline is not None:
        lines.append("| Metric | Baseline | Current | Delta |")
        lines.append("|--------|---------:|--------:|------:|")
    else:
        lines.append("| Metric | Value |")
        lines.append("|--------|------:|")

    for label, key, _dir in rows:
        cur = _get_path(report, key)
        if cur is None and baseline is None:
            continue
        if baseline is not None:
            base = _get_path(baseline, key)
            if cur is None and base is None:
                continue
            delta_s = "—"
            if isinstance(cur, (int, float)) and isinstance(base, (int, float)):
                delta_s = f"{cur - base:+.3g}"
            lines.append(f"| {label} | {base if base is not None else '—'} | {cur if cur is not None else '—'} | {delta_s} |")
        else:
            lines.append(f"| {label} | {cur} |")

    # Top worst holes
    top_h = _get_path(report, "meshes.textured_3d.holes.top_10_holes") or []
    if top_h:
        lines.append("")
        lines.append("## Top Interior Holes in Textured 3D Mesh")
        lines.append("| # | Area (m²) | UTM E | UTM N | Canopy frac | Zone |")
        lines.append("|--:|----------:|------:|------:|------------:|------|")
        for idx, h in enumerate(top_h, 1):
            lines.append(
                f"| {idx} | {h['area_m2']} | {h['easting']} | {h['northing']} | {h['canopy_frac']} | {h['zone']} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Measure 3D mesh holes, dense attrition, canopy & visual sharpness.")
    ap.add_argument("workspace", type=Path, help="ODM v2 site workspace (containing odm_input/)")
    ap.add_argument("--dtm-gpkg", type=Path, default=None, help="Optional terrain DTM GPKG (e.g. israelDTM.gpkg)")
    ap.add_argument("--grid-res", type=float, default=0.5, help="Grid cell size in meters (default: 0.5)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <workspace>/mesh_quality)")
    ap.add_argument("--no-maps", action="store_true", help="Skip saving diagnostic PNG maps")
    ap.add_argument("--render-flythrough", action="store_true", help="Also run GPU ModernGL Real-vs-Rendered + low-alt flythrough probe")
    ap.add_argument("--n-keyframes", type=int, default=48, help="Stratified keyframes for Real-vs-Rendered probe")
    ap.add_argument("--n-lowalt", type=int, default=48, help="Low-altitude oblique viewpoints for flythrough probe")
    ap.add_argument("--compare", type=Path, default=None, help="Optional baseline mesh_quality_report.json for delta table")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or (args.workspace.resolve() / "mesh_quality")
    report = evaluate_workspace(
        args.workspace,
        dtm_gpkg=args.dtm_gpkg,
        grid_res_m=args.grid_res,
        out_dir=out_dir,
        save_maps=not args.no_maps,
    )

    if args.render_flythrough:
        from .flythrough_quality import run_flythrough_probe

        ft_report = run_flythrough_probe(
            args.workspace,
            out_dir=out_dir,
            n_keyframes=args.n_keyframes,
            n_lowalt=args.n_lowalt,
        )
        report["flythrough"] = ft_report
        report["unified_regression_gates"] = evaluate_unified_regression_gates(report, workspace=args.workspace)

    baseline = None
    if args.compare is not None and args.compare.is_file():
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))

    json_path = out_dir / "mesh_quality_report.json"
    md_path = out_dir / "mesh_quality_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_txt = format_markdown_report(report, baseline=baseline)
    md_path.write_text(md_txt, encoding="utf-8")
    print(f"\n[mesh_quality] Wrote {json_path} and {md_path}", flush=True)
    print("\n" + md_txt, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Reusable, site-agnostic OpenMVS Dense Reconstruction (region-odm-v2 recipe):
  Step 1: GPU depth-maps (960/1280 px cap, fusion-mode 1)
  Step 2: Spatial sub-scene split (--sub-scene-area 120000) or direct unified fusion
  Step 3: Per-tile depthmap fusion (subscene-config.ini) with strict exit-code &
          non-empty PLY verification and automatic unified DensifyPointCloud fallback
          (--sub-scene-area 0, --archive-type 2 -> scene_dense_full.mvs + .ply)
  Step 4: Fast binary PLY merge into scene_dense.ply (raw) and
          scene_dense_dense_filtered.ply (filtered) with vertex retention stats.
  Step 5: Vectorized, topography-independent camera-altitude ceiling filter
          (strips sky-ghost points above local cruise camera altitude - margin).

Runs inside `opendronemap/odm:3.6.1-gpu` with `--gpus all`.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import ndimage

try:
    from opendm import context as _odm_context
    from opendm.point_cloud import fast_merge_ply as _odm_fast_merge_ply
    from opendm.point_cloud import ply_info as _odm_ply_info
except ImportError:  # pragma: no cover - host unit-test mode outside ODM container
    _odm_context = None
    _odm_fast_merge_ply = None
    _odm_ply_info = None


DEFAULT_OPENMVS_DENSIFY_BIN = "/code/SuperBuild/install/bin/DensifyPointCloud"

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


def ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run_cmd(cmd: list[str]) -> None:
    print(f"[{ts()}] RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Binary PLY Header / Vertex Helpers (self-contained for container + host tests)
# ---------------------------------------------------------------------------
def parse_binary_ply_vertex_header(path: Path | str) -> dict[str, Any]:
    """Parse ASCII header of a binary_little_endian point-cloud PLY."""
    p = Path(path)
    header_lines: list[str] = []
    elements: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    fmt = ""
    with p.open("rb") as fh:
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"Unexpected EOF in PLY header: {p}")
            line = raw.decode("ascii", errors="replace").strip()
            header_lines.append(line)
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
    v_el = next((e for e in elements if e["name"] == "vertex"), None)
    if v_el is None:
        raise ValueError(f"PLY has no vertex element: {p}")
    fields = []
    for prop in v_el["properties"]:
        if prop[0] != "scalar":
            raise ValueError(f"Non-scalar vertex property unsupported: {prop}")
        fields.append((prop[2], _PLY_TYPE_MAP[prop[1]]))
    return {
        "header_lines": header_lines,
        "elements": elements,
        "vertex_count": int(v_el["count"]),
        "vertex_dtype": np.dtype(fields),
        "data_offset": int(data_offset),
    }


def ply_vertex_count(path: Path | str) -> int:
    """Return vertex count of a binary PLY file (uses opendm.ply_info when available)."""
    p = str(path)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        return 0
    if _odm_ply_info is not None:
        try:
            return int(_odm_ply_info(p)["vertex_count"])
        except Exception:
            pass
    try:
        return int(parse_binary_ply_vertex_header(p)["vertex_count"])
    except Exception:
        return 0


def merge_ply_files(inputs: list[str], output: str) -> None:
    """Fast binary PLY merge (delegates to opendm.point_cloud.fast_merge_ply inside container)."""
    if _odm_fast_merge_ply is not None:
        _odm_fast_merge_ply(inputs, output)
        return
    # Pure-Python fallback for identical-schema binary_little_endian point-cloud PLYs (host tests)
    infos = [parse_binary_ply_vertex_header(p) for p in inputs]
    total_verts = sum(i["vertex_count"] for i in infos)
    out_lines = []
    for ln in infos[0]["header_lines"]:
        if ln.startswith("element vertex "):
            out_lines.append(f"element vertex {total_verts}")
        else:
            out_lines.append(ln)
    hdr_bytes = ("\n".join(out_lines) + "\n").encode("ascii")
    tmp_out = output + ".merge_tmp"
    with open(tmp_out, "wb") as out_fp:
        out_fp.write(hdr_bytes)
        for p, info in zip(inputs, infos):
            nbytes = info["vertex_count"] * info["vertex_dtype"].itemsize
            with open(p, "rb") as in_fp:
                in_fp.seek(info["data_offset"])
                remaining = nbytes
                while remaining > 0:
                    buf = in_fp.read(min(remaining, 16 * 1024 * 1024))
                    if not buf:
                        break
                    out_fp.write(buf)
                    remaining -= len(buf)
    os.replace(tmp_out, output)


# ---------------------------------------------------------------------------
# Camera-Center Auto-Discovery & Takeoff-Safe Cruise Camera Ceiling Filter
# ---------------------------------------------------------------------------
def discover_recon_file(
    anchor_dir: Path | str,
    recon_json: Path | str | None = None,
) -> Path | None:
    """Auto-discover OpenSfM reconstruction.json (or undistorted NVM) relative to openmvs_dir / odm_input."""
    if recon_json is not None:
        p = Path(recon_json)
        if p.is_file():
            return p
    cur = Path(anchor_dir).resolve()
    candidates: list[Path] = []
    for parent in [cur] + list(cur.parents)[:6]:
        for base in (parent, parent / "odm_input"):
            candidates.extend([
                base / "opensfm" / "undistorted" / "reconstruction.json",
                base / "opensfm" / "reconstruction.json",
                base / "opensfm" / "undistorted" / "reconstruction.nvm",
                base / "undistorted" / "reconstruction.json",
                base / "reconstruction.json",
                base / "undistorted" / "reconstruction.nvm",
                base / "reconstruction.nvm",
            ])
    seen: set[Path] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if c.is_file():
            return c
    return None


def _rodrigues_to_R(r: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = r / th
    K = np.array(
        [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _extract_shots_dict_fast(json_path: Path) -> dict[str, Any] | None:
    """Extract only the `"shots"` object from large OpenSfM reconstruction.json (~50 ms for 500 MB)."""
    fsize = json_path.stat().st_size
    if fsize <= 8_000_000:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            if not data:
                return None
            data = data[0]
        return data.get("shots") if isinstance(data, dict) else None

    with json_path.open("rb") as fh:
        buf = fh.read(24_000_000)
    idx = buf.find(b'"shots"')
    if idx < 0:
        # Fallback: shots appeared after points
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            data = data[0] if data else {}
        return data.get("shots") if isinstance(data, dict) else None

    bs = buf.find(b"{", idx)
    if bs < 0:
        return None
    depth = 0
    in_str = False
    end = -1
    for m in re.finditer(rb'[{}"]', buf[bs:]):
        ch = m.group(0)
        if ch == b'"':
            pa = bs + m.start()
            k = pa - 1
            bsc = 0
            while k >= 0 and buf[k] == 92:
                bsc += 1
                k -= 1
            if bsc % 2 == 0:
                in_str = not in_str
        elif not in_str:
            if ch == b"{":
                depth += 1
            elif ch == b"}":
                depth -= 1
                if depth == 0:
                    end = bs + m.end()
                    break
    if end < 0:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            data = data[0] if data else {}
        return data.get("shots") if isinstance(data, dict) else None
    return json.loads(buf[bs:end].decode("utf-8"))


def load_camera_centers_xyz(recon_path: Path | str) -> np.ndarray:
    """Load registered camera centers `(N, 3)` in local metric coordinates from OpenSfM JSON or NVM."""
    p = Path(recon_path)
    if p.suffix.lower() == ".nvm":
        centers: list[list[float]] = []
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            n_cams = 0
            for ln in fh:
                s = ln.strip()
                if s.isdigit():
                    n_cams = int(s)
                    break
            for _ in range(n_cams):
                parts = fh.readline().split()
                if len(parts) >= 9:
                    centers.append([float(parts[6]), float(parts[7]), float(parts[8])])
        arr = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
        return arr[np.all(np.isfinite(arr), axis=1)]

    shots = _extract_shots_dict_fast(p)
    if not shots:
        return np.empty((0, 3), dtype=np.float64)
    centers_j: list[np.ndarray] = []
    for shot in shots.values():
        if not isinstance(shot, dict):
            continue
        rot = shot.get("rotation")
        trans = shot.get("translation")
        if rot is None or trans is None or len(rot) != 3 or len(trans) != 3:
            continue
        R = _rodrigues_to_R(np.asarray(rot, dtype=np.float64))
        t = np.asarray(trans, dtype=np.float64)
        c = -R.T @ t
        if np.all(np.isfinite(c)):
            centers_j.append(c)
    if not centers_j:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(centers_j)


def build_camera_ceiling_grid(
    cam_centers_xyz: np.ndarray,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    cell_res_m: float = 20.0,
    takeoff_drop_m: float = 15.0,
    cruise_radius_m: float = 60.0,
    smooth_sigma_cells: float = 1.5,
) -> dict[str, Any]:
    """Build a smooth, takeoff-safe 2D local cruise camera-altitude grid `cam_z(x, y)`.

    Uses per-cell 75th-percentile camera Z on a `cell_res_m` grid, discards low takeoff/landing
    cells that sit > `takeoff_drop_m` below cruise shots within `cruise_radius_m` (preventing
    launch-pad shots near trees/hills from clipping real terrain), fills exterior cells by
    nearest cruise neighbor, and applies gentle Gaussian smoothing so rolling relief is tracked.
    """
    cams = np.asarray(cam_centers_xyz, dtype=np.float64).reshape(-1, 3)
    cams = cams[np.all(np.isfinite(cams), axis=1)]
    if len(cams) == 0:
        raise ValueError("Cannot build camera ceiling grid from empty camera centers.")

    res = float(cell_res_m)
    x0 = math.floor((min(float(x_min), float(cams[:, 0].min())) - 2.0 * res) / res) * res
    y0 = math.floor((min(float(y_min), float(cams[:, 1].min())) - 2.0 * res) / res) * res
    x1 = math.ceil((max(float(x_max), float(cams[:, 0].max())) + 2.0 * res) / res) * res
    y1 = math.ceil((max(float(y_max), float(cams[:, 1].max())) + 2.0 * res) / res) * res
    nx = max(4, int(math.ceil((x1 - x0) / res)))
    ny = max(4, int(math.ceil((y1 - y0) / res)))

    cix = np.clip(np.floor((cams[:, 0] - x0) / res).astype(np.int64), 0, nx - 1)
    ciy = np.clip(np.floor((cams[:, 1] - y0) / res).astype(np.int64), 0, ny - 1)
    cell_zs: dict[tuple[int, int], list[float]] = {}
    for i in range(len(cams)):
        cell_zs.setdefault((int(ciy[i]), int(cix[i])), []).append(float(cams[i, 2]))

    grid = np.full((ny, nx), np.nan, dtype=np.float32)
    for (yy, xx), zs in cell_zs.items():
        grid[yy, xx] = float(np.percentile(zs, 75))
    valid = np.isfinite(grid)

    r_px = max(1, int(round(float(cruise_radius_m) / res)))
    yy_k, xx_k = np.ogrid[-r_px : r_px + 1, -r_px : r_px + 1]
    disk = (xx_k * xx_k + yy_k * yy_k) <= (r_px * r_px)
    loc_max = ndimage.maximum_filter(np.where(valid, grid, -1e9), footprint=disk)
    cruise_valid = valid & ((loc_max - grid) <= float(takeoff_drop_m))
    if not np.any(cruise_valid):
        cruise_valid = valid

    _, nearest = ndimage.distance_transform_edt(~cruise_valid, return_indices=True)
    filled = grid[nearest[0], nearest[1]].astype(np.float32)
    smoothed = ndimage.gaussian_filter(filled, sigma=float(smooth_sigma_cells)).astype(np.float32)
    return {
        "z_grid": smoothed,
        "x0": float(x0),
        "y0": float(y0),
        "res": float(res),
        "nx": int(nx),
        "ny": int(ny),
        "n_cameras": int(len(cams)),
        "cam_z_min": round(float(cams[:, 2].min()), 3),
        "cam_z_median": round(float(np.median(cams[:, 2])), 3),
        "cam_z_max": round(float(cams[:, 2].max()), 3),
    }


def sample_camera_ceiling(cam_grid: dict[str, Any], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized lookup of `local_cam_z(x, y)` on the cruise ceiling grid."""
    x0, y0, res = cam_grid["x0"], cam_grid["y0"], cam_grid["res"]
    nx, ny = cam_grid["nx"], cam_grid["ny"]
    ix = np.clip(np.floor((xs - x0) / res).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((ys - y0) / res).astype(np.int64), 0, ny - 1)
    return cam_grid["z_grid"][iy, ix]


def filter_ply_by_camera_ceiling(
    ply_path: Path | str,
    cam_centers_xyz: np.ndarray,
    *,
    ceiling_margin_m: float = 10.0,
    max_xy_pad_m: float = 350.0,
    chunk_size: int = 4_000_000,
) -> dict[str, Any]:
    """Strip dense points above `local_cam_z(x, y) - ceiling_margin_m` and far-horizon XY specks in-place.

    Points outside `[cam_x_min - max_xy_pad_m, cam_x_max + max_xy_pad_m]` ×
    `[cam_y_min - max_xy_pad_m, cam_y_max + max_xy_pad_m]` (when `max_xy_pad_m > 0`) are
    stripped in the same streaming chunk pass so distant horizon outliers cannot bloat
    `odm_25dmeshing`'s `mesh_dsm.tif` under relaxed `--pc-filter` thresholds.

    Preserves all binary PLY properties bit-for-bit. When zero points violate either bound, returns
    immediately without rewriting the file.
    """
    t0 = time.monotonic()
    p = Path(ply_path)
    info = parse_binary_ply_vertex_header(p)
    n_tot = info["vertex_count"]
    v_dt = info["vertex_dtype"]
    offset = info["data_offset"]
    if n_tot == 0 or len(cam_centers_xyz) == 0 or (ceiling_margin_m <= 0.0 and max_xy_pad_m <= 0.0):
        return {
            "applied": False,
            "n_before": n_tot,
            "n_after": n_tot,
            "ceiling_stripped_pts": 0,
            "xy_stripped_pts": 0,
            "ceiling_stripped_pct": 0.0,
            "runtime_sec": round(time.monotonic() - t0, 2),
        }

    mm = np.memmap(p, dtype=v_dt, mode="r", offset=offset, shape=(n_tot,))
    try:
        cam_x_min = float(cam_centers_xyz[:, 0].min())
        cam_x_max = float(cam_centers_xyz[:, 0].max())
        cam_y_min = float(cam_centers_xyz[:, 1].min())
        cam_y_max = float(cam_centers_xyz[:, 1].max())
        xy_pad = float(max_xy_pad_m)
        use_xy_guard = xy_pad > 0.0
        xy_lo_x = cam_x_min - xy_pad
        xy_hi_x = cam_x_max + xy_pad
        xy_lo_y = cam_y_min - xy_pad
        xy_hi_y = cam_y_max + xy_pad

        # Fast XY bounds from strided sample (<= 200k points)
        stride = max(1, n_tot // 200_000)
        samp = np.asarray(mm[::stride])
        sx = samp["x"]
        sy = samp["y"]
        fin = np.isfinite(sx) & np.isfinite(sy)
        if np.any(fin):
            x_min, x_max = float(np.percentile(sx[fin], 0.1)), float(np.percentile(sx[fin], 99.9))
            y_min, y_max = float(np.percentile(sy[fin], 0.1)), float(np.percentile(sy[fin], 99.9))
        else:
            x_min, x_max = cam_x_min, cam_x_max
            y_min, y_max = cam_y_min, cam_y_max

        cam_grid = build_camera_ceiling_grid(
            cam_centers_xyz,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
        )

        # Pass 1: count kept vertices without writing
        margin = float(ceiling_margin_m)
        use_z_guard = margin > 0.0
        n_kept = 0
        n_z_stripped = 0
        n_xy_stripped = 0
        for start in range(0, n_tot, chunk_size):
            end = min(n_tot, start + chunk_size)
            ch = np.asarray(mm[start:end])
            cx = ch["x"]
            cy = ch["y"]
            cz_pt = ch["z"]
            keep = np.isfinite(cx) & np.isfinite(cy) & np.isfinite(cz_pt)
            if use_z_guard:
                cz_ceil = sample_camera_ceiling(cam_grid, cx, cy)
                ok_z = cz_pt <= (cz_ceil - margin)
                n_z_stripped += int(np.count_nonzero(keep & ~ok_z))
                keep &= ok_z
            if use_xy_guard:
                ok_xy = (cx >= xy_lo_x) & (cx <= xy_hi_x) & (cy >= xy_lo_y) & (cy <= xy_hi_y)
                n_xy_stripped += int(np.count_nonzero(keep & ~ok_xy))
                keep &= ok_xy
            n_kept += int(np.count_nonzero(keep))

        n_stripped = n_tot - n_kept
        pct = 100.0 * n_stripped / max(1, n_tot)
        if n_stripped == 0:
            return {
                "applied": True,
                "rewrote_file": False,
                "n_before": n_tot,
                "n_after": n_tot,
                "ceiling_stripped_pts": 0,
                "xy_stripped_pts": 0,
                "ceiling_stripped_pct": 0.0,
                "cam_z_median": cam_grid["cam_z_median"],
                "runtime_sec": round(time.monotonic() - t0, 2),
            }

        # Safety guard against coordinate-frame mismatch wiping an entire cloud
        if n_kept < max(1, int(0.05 * n_tot)):
            print(
                f"[{ts()}] WARNING: Camera ceiling/XY filter would strip {pct:.2f}% ({n_stripped:,}/{n_tot:,}) "
                f"of {p.name}; refusing to strip (possible coordinate frame mismatch).",
                flush=True,
            )
            return {
                "applied": False,
                "aborted_safety_guard": True,
                "n_before": n_tot,
                "n_after": n_tot,
                "ceiling_stripped_pts": 0,
                "xy_stripped_pts": 0,
                "ceiling_stripped_pct": 0.0,
                "cam_z_median": cam_grid["cam_z_median"],
                "runtime_sec": round(time.monotonic() - t0, 2),
            }

        # Pass 2: stream-write kept records with exact updated header
        out_lines = []
        for ln in info["header_lines"]:
            if ln.startswith("element vertex "):
                out_lines.append(f"element vertex {n_kept}")
            else:
                out_lines.append(ln)
        hdr_bytes = ("\n".join(out_lines) + "\n").encode("ascii")

        tmp_path = p.with_name(p.name + ".ceiling_tmp")
        with tmp_path.open("wb") as out_fp:
            out_fp.write(hdr_bytes)
            for start in range(0, n_tot, chunk_size):
                end = min(n_tot, start + chunk_size)
                ch = np.asarray(mm[start:end])
                cx = ch["x"]
                cy = ch["y"]
                cz_pt = ch["z"]
                keep = np.isfinite(cx) & np.isfinite(cy) & np.isfinite(cz_pt)
                if use_z_guard:
                    cz_ceil = sample_camera_ceiling(cam_grid, cx, cy)
                    keep &= cz_pt <= (cz_ceil - margin)
                if use_xy_guard:
                    keep &= (cx >= xy_lo_x) & (cx <= xy_hi_x) & (cy >= xy_lo_y) & (cy <= xy_hi_y)
                if np.any(keep):
                    ch[keep].tofile(out_fp)
    finally:
        del mm

    os.replace(tmp_path, p)
    return {
        "applied": True,
        "rewrote_file": True,
        "n_before": n_tot,
        "n_after": n_kept,
        "ceiling_stripped_pts": int(n_stripped),
        "z_stripped_pts": int(n_z_stripped),
        "xy_stripped_pts": int(n_xy_stripped),
        "ceiling_stripped_pct": round(pct, 4),
        "cam_z_median": cam_grid["cam_z_median"],
        "runtime_sec": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Core Dense Pipeline Orchestrator
# ---------------------------------------------------------------------------
def _resolve_res_level(depthmap_resolution: int, max_resolution: int) -> tuple[int, int]:
    if depthmap_resolution >= max_resolution:
        return 0, max_resolution
    ratio = float(max_resolution) / float(depthmap_resolution)
    log2_r = math.log2(ratio)
    if abs(log2_r - round(log2_r)) < 0.05:
        return int(round(log2_r)), max_resolution
    return 0, depthmap_resolution


def _cleanup_paths(paths: list[str], protected: set[str]) -> None:
    for p in paths:
        ap = os.path.abspath(p)
        if ap in protected:
            continue
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def should_use_tiled_fusion(
    n_shots: int,
    depthmap_resolution: int,
    sub_scene_area: int,
    *,
    max_monolithic_load: float = 2200.0,
) -> tuple[bool, float]:
    """Decide whether to use tiled sub-scene fusion vs unified monolithic fusion.

    Unified monolithic fusion (`sub_scene_area <= 0`) is default; automatically falls back
    to RAM-safe tiled fusion when `n_shots * (depthmap_resolution / 1280)^2 > max_monolithic_load`.
    """
    load = float(max(0, int(n_shots))) * ((float(depthmap_resolution) / 1280.0) ** 2)
    if int(sub_scene_area) > 0:
        return True, round(load, 1)
    if load > float(max_monolithic_load):
        return True, round(load, 1)
    return False, round(load, 1)


def run_dense_pipeline(
    args: argparse.Namespace,
    *,
    run_cmd_fn: Callable[[list[str]], None] | None = None,
    densify_bin: str | None = None,
) -> dict[str, Any]:
    """Execute OpenMVS dense reconstruction with strict sub-scene verification, unified fallback,
    and camera-altitude ceiling filtering."""
    exec_cmd = run_cmd_fn or run_cmd
    if densify_bin is None:
        densify_bin = (
            getattr(_odm_context, "omvs_densify_path", None)
            if _odm_context is not None
            else DEFAULT_OPENMVS_DENSIFY_BIN
        ) or DEFAULT_OPENMVS_DENSIFY_BIN

    t0 = time.time()
    mvs_dir = os.path.abspath(args.openmvs_dir)
    scene_mvs = os.path.join(mvs_dir, "scene.mvs")
    if not os.path.exists(scene_mvs):
        raise FileNotFoundError(f"Missing {scene_mvs}; run opensfm export_openmvs first.")

    depthmaps_dir = os.path.join(mvs_dir, "depthmaps")
    os.makedirs(depthmaps_dir, exist_ok=True)

    res_level, eff_max_res = _resolve_res_level(args.depthmap_resolution, args.max_resolution)

    # Step 1: GPU depth-maps (fusion-mode 1 = estimate + save depthmaps only)
    t_dmaps0 = time.time()
    print(
        f"[{ts()}] Step 1: GPU depth-maps (eff_max_res={eff_max_res}, res_level={res_level} "
        f"-> ~{args.depthmap_resolution}px, fusion-mode 1)",
        flush=True,
    )
    exec_cmd([
        densify_bin,
        scene_mvs,
        "--resolution-level", str(res_level),
        "--max-resolution", str(eff_max_res),
        "--min-resolution", str(args.min_resolution),
        "--max-threads", str(args.threads),
        "--number-views-fuse", str(args.number_views_fuse),
        "--sub-resolution-levels", "2",
        "--archive-type", "3",
        "-w", depthmaps_dir,
        "-v", "0",
        "--fusion-mode", "1",
        "--cuda-device", str(args.cuda_device),
    ])
    dmap_files = glob.glob(os.path.join(depthmaps_dir, "*.dmap"))
    t_dmaps = time.time() - t_dmaps0
    print(f"[{ts()}] Depthmaps generated: {len(dmap_files)} in {t_dmaps:.1f}s", flush=True)

    # Write subscene-config.ini (exact ODM/Dvira fuse-only settings)
    subscene_ini = os.path.join(mvs_dir, "subscene-config.ini")
    with open(subscene_ini, "w", encoding="utf-8") as f:
        f.write("Optimize = 0\nEstimation Geometric Iters = 0\nMin Views Filter = 1\n")

    # Clean stale per-tile & unified outputs before fusion
    for old in glob.glob(os.path.join(mvs_dir, "scene_[0-9][0-9][0-9][0-9]*")):
        os.remove(old)
    unified_dense_mvs = os.path.join(mvs_dir, "scene_dense_full.mvs")
    unified_dense_ply = os.path.join(mvs_dir, "scene_dense_full.ply")
    for stale_u in (unified_dense_mvs, unified_dense_ply):
        if os.path.exists(stale_u):
            os.remove(stale_u)

    out_raw = os.path.join(mvs_dir, "scene_dense.ply")
    out_filt = os.path.join(mvs_dir, "scene_dense_dense_filtered.ply")

    def _run_unified_fusion() -> tuple[list[str], list[str], str]:
        """Fuse all cached depthmaps into a single unified scene_dense_full.mvs + .ply."""
        print(
            f"[{ts()}] Running unified DensifyPointCloud fuse-only (--sub-scene-area 0, --archive-type 2) "
            f"-> {os.path.basename(unified_dense_mvs)}",
            flush=True,
        )
        exec_cmd([
            densify_bin,
            "-i", scene_mvs,
            "-o", unified_dense_mvs,
            "--resolution-level", str(res_level),
            "--max-resolution", str(eff_max_res),
            "--sub-resolution-levels", "2",
            "--dense-config-file", subscene_ini,
            "--number-views-fuse", str(args.number_views_fuse),
            "--max-threads", str(args.threads),
            "--archive-type", "2",
            "--postprocess-dmaps", "0",
            "--geometric-iters", "0",
            "--sub-scene-area", "0",
            "-w", depthmaps_dir,
            "-v", "0",
            "--cuda-device", str(args.cuda_device),
        ])
        if not os.path.isfile(unified_dense_mvs) or os.path.getsize(unified_dense_mvs) == 0:
            raise RuntimeError(f"Unified fusion did not produce valid {unified_dense_mvs}")
        if not os.path.isfile(unified_dense_ply) or ply_vertex_count(unified_dense_ply) <= 0:
            raise RuntimeError(f"Unified fusion did not produce non-empty {unified_dense_ply}")

        raw_keep = os.path.join(mvs_dir, "scene_dense_full_raw_keep.ply")
        if os.path.exists(raw_keep):
            os.remove(raw_keep)
        os.rename(unified_dense_ply, raw_keep)

        if int(args.filter_th) == 0:
            return [raw_keep], [raw_keep], unified_dense_mvs

        print(f"[{ts()}] Filtering ({args.filter_th}) {os.path.basename(unified_dense_mvs)}...", flush=True)
        exec_cmd([
            densify_bin,
            unified_dense_mvs,
            "--filter-point-cloud", str(args.filter_th),
            "--max-threads", str(args.threads),
            "--archive-type", "3",
            "-w", depthmaps_dir,
            "-v", "0",
            "--cuda-device", str(args.cuda_device),
        ])
        u_filt = os.path.join(mvs_dir, "scene_dense_full_dense_filtered.ply")
        if os.path.isfile(u_filt) and ply_vertex_count(u_filt) > 0:
            return [raw_keep], [u_filt], unified_dense_mvs
        print(
            f"[{ts()}] WARNING: Unified filtered PLY missing/empty; falling back to raw unified cloud.",
            flush=True,
        )
        return [raw_keep], [raw_keep], unified_dense_mvs

    # Step 2 & 3: Sub-scene split + per-tile fusion, OR unified fusion (direct / automatic fallback)
    subscenes: list[str] = []
    failed_subscenes: list[str] = []
    used_unified_fallback = False
    produced_unified_mvs: str | None = None
    raw_plys: list[str] = []
    filt_plys: list[str] = []

    t_split0 = time.time()
    n_shots_est = 0
    try:
        recon_p = discover_recon_file(odm_input)
        if recon_p:
            n_shots_est = len(load_camera_centers_xyz(recon_p))
    except Exception:
        n_shots_est = 0
    use_tiled, mono_load = should_use_tiled_fusion(
        n_shots_est, int(args.depthmap_resolution), int(args.sub_scene_area)
    )
    eff_sub_scene_area = int(args.sub_scene_area)
    if use_tiled and eff_sub_scene_area <= 0:
        eff_sub_scene_area = 120000
        print(
            f"[{ts()}] RAM-safe auto-fallback: load={mono_load:.1f} > 2200 "
            f"(n_shots={n_shots_est}, res={args.depthmap_resolution}) -> tiled fusion (--sub-scene-area {eff_sub_scene_area})",
            flush=True,
        )
    want_unified = bool(getattr(args, "unified_fuse", False)) or (not use_tiled)
    if not want_unified:
        print(f"[{ts()}] Step 2: Sub-scene split (--sub-scene-area {eff_sub_scene_area})", flush=True)
        try:
            exec_cmd([
                densify_bin,
                scene_mvs,
                "--sub-scene-area", str(eff_sub_scene_area),
                "--max-threads", str(args.threads),
                "-w", depthmaps_dir,
                "-v", "0",
                "--cuda-device", str(args.cuda_device),
            ])
            subscenes = sorted(glob.glob(os.path.join(mvs_dir, "scene_[0-9][0-9][0-9][0-9].mvs")))
        except subprocess.CalledProcessError as e:
            print(f"[{ts()}] WARNING: sub-scene split failed ({e}); triggering unified fusion fallback.", flush=True)
            used_unified_fallback = True
    t_split = time.time() - t_split0

    t_fuse0 = time.time()
    if want_unified:
        print(f"[{ts()}] Unified fusion requested; skipping sub-scene split.", flush=True)
        raw_plys, filt_plys, produced_unified_mvs = _run_unified_fusion()
        subscenes_total = 1
    elif used_unified_fallback or not subscenes:
        used_unified_fallback = True
        print(
            f"[{ts()}] No valid scene_XXXX.mvs tiles produced; using unified fusion fallback.",
            flush=True,
        )
        raw_plys, filt_plys, produced_unified_mvs = _run_unified_fusion()
        subscenes_total = max(1, len(subscenes))
    else:
        subscenes_total = len(subscenes)
        print(f"[{ts()}] Generated {subscenes_total} sub-scenes in {t_split:.1f}s", flush=True)
        for sf in subscenes:
            base, _ = os.path.splitext(sf)
            raw_ply = base + "_dense.ply"
            dense_mvs = base + "_dense.mvs"
            filt_ply = base + "_dense_dense_filtered.ply"
            tile_name = os.path.basename(sf)

            if os.path.getsize(sf) == 0:
                print(f"[{ts()}] ERROR: Sub-scene {tile_name} is 0 bytes (corrupt split).", flush=True)
                failed_subscenes.append(tile_name)
                break

            print(f"[{ts()}] Fusing {tile_name}...", flush=True)
            try:
                exec_cmd([
                    densify_bin,
                    sf,
                    "--resolution-level", str(res_level),
                    "--max-resolution", str(eff_max_res),
                    "--sub-resolution-levels", "2",
                    "--dense-config-file", subscene_ini,
                    "--number-views-fuse", str(args.number_views_fuse),
                    "--max-threads", str(args.threads),
                    "--archive-type", "3",
                    "--postprocess-dmaps", "0",
                    "--geometric-iters", "0",
                    "-w", depthmaps_dir,
                    "-v", "0",
                    "--cuda-device", str(args.cuda_device),
                ])
            except subprocess.CalledProcessError as e:
                print(f"[{ts()}] ERROR: Sub-scene {tile_name} fusion failed ({e}).", flush=True)
                failed_subscenes.append(tile_name)
                break

            n_tile_verts = ply_vertex_count(raw_ply)
            if (
                not os.path.isfile(raw_ply)
                or os.path.getsize(raw_ply) == 0
                or n_tile_verts <= 0
                or not os.path.isfile(dense_mvs)
                or os.path.getsize(dense_mvs) == 0
            ):
                print(
                    f"[{ts()}] ERROR: Sub-scene {tile_name} produced missing/empty dense output "
                    f"(raw_ply_verts={n_tile_verts}, dense_mvs_exists={os.path.isfile(dense_mvs)}).",
                    flush=True,
                )
                failed_subscenes.append(tile_name)
                break

            raw_ply_keep = base + "_dense_raw_keep.ply"
            if os.path.exists(raw_ply_keep):
                os.remove(raw_ply_keep)
            os.rename(raw_ply, raw_ply_keep)
            raw_plys.append(raw_ply_keep)

            if int(args.filter_th) == 0:
                filt_plys.append(raw_ply_keep)
            else:
                print(f"[{ts()}] Filtering ({args.filter_th}) {os.path.basename(dense_mvs)}...", flush=True)
                try:
                    exec_cmd([
                        densify_bin,
                        dense_mvs,
                        "--filter-point-cloud", str(args.filter_th),
                        "--max-threads", str(args.threads),
                        "--archive-type", "3",
                        "-w", depthmaps_dir,
                        "-v", "0",
                        "--cuda-device", str(args.cuda_device),
                    ])
                except subprocess.CalledProcessError as e:
                    print(f"[{ts()}] ERROR: Sub-scene {tile_name} visibility filter failed ({e}).", flush=True)
                    failed_subscenes.append(tile_name)
                    break
                if os.path.isfile(filt_ply) and ply_vertex_count(filt_ply) > 0:
                    filt_plys.append(filt_ply)
                else:
                    print(
                        f"[{ts()}] WARNING: Filtered PLY missing/empty for {tile_name}; using raw tile.",
                        flush=True,
                    )
                    filt_plys.append(raw_ply_keep)

        if failed_subscenes:
            # Record any other obviously empty sub-scene files for forensic clarity
            for sf_other in subscenes:
                tn = os.path.basename(sf_other)
                if tn not in failed_subscenes and os.path.getsize(sf_other) == 0:
                    failed_subscenes.append(tn)

            allow_fallback = bool(getattr(args, "unified_fallback", True))
            if not allow_fallback:
                raise RuntimeError(
                    f"Sub-scene fusion failed for {failed_subscenes} (merged {len(raw_plys)}/{subscenes_total}); "
                    f"refusing to silently drop tiles."
                )
            print(
                f"[{ts()}] WARNING: {len(failed_subscenes)} sub-scene tile(s) failed ({failed_subscenes}); "
                f"discarding partial {len(raw_plys)}/{subscenes_total} tiles and falling back to unified fusion!",
                flush=True,
            )
            protected = {os.path.abspath(scene_mvs)}
            _cleanup_paths(raw_plys + filt_plys, protected)
            used_unified_fallback = True
            raw_plys, filt_plys, produced_unified_mvs = _run_unified_fusion()
    t_fuse = time.time() - t_fuse0

    # Step 4: Fast PLY merge / promotion for raw and filtered point clouds
    t_merge0 = time.time()
    if not raw_plys or not filt_plys:
        raise RuntimeError(f"Empty PLY list: raw={len(raw_plys)}, filt={len(filt_plys)}")

    def _promote_or_merge(inputs: list[str], output: str) -> None:
        abs_out = os.path.abspath(output)
        if len(inputs) == 1 and os.path.abspath(inputs[0]) == abs_out:
            return
        if len(inputs) == 1:
            src = inputs[0]
            if os.path.abspath(src) != abs_out:
                if os.path.exists(output):
                    os.remove(output)
                os.rename(src, output)
            return
        merge_ply_files(inputs, output)

    same_raw_and_filt = int(args.filter_th) == 0 and filt_plys == raw_plys
    _promote_or_merge(raw_plys, out_raw)
    if same_raw_and_filt:
        if os.path.exists(out_filt):
            os.remove(out_filt)
        try:
            os.link(out_raw, out_filt)
        except OSError:
            shutil.copy2(out_raw, out_filt)
    else:
        _promote_or_merge(filt_plys, out_filt)
    t_merge = time.time() - t_merge0

    # Step 5: Camera-altitude ceiling filter (topography-independent sky-ghost removal)
    t_ceil0 = time.time()
    ceiling_margin_m = float(getattr(args, "ceiling_margin_m", 10.0))
    recon_override = getattr(args, "recon_json", None)
    ceiling_info: dict[str, Any] = {
        "applied": False,
        "ceiling_stripped_pts": 0,
        "ceiling_stripped_pct": 0.0,
        "recon_source": None,
        "camera_count": 0,
    }
    if ceiling_margin_m > 0.0:
        recon_path = discover_recon_file(mvs_dir, recon_override)
        if recon_path is not None:
            try:
                cams = load_camera_centers_xyz(recon_path)
            except Exception as exc:
                print(f"[{ts()}] WARNING: Failed to load camera centers from {recon_path}: {exc}", flush=True)
                cams = np.empty((0, 3), dtype=np.float64)
            if len(cams) > 0:
                print(
                    f"[{ts()}] Step 5: Camera-altitude ceiling filter (margin={ceiling_margin_m:.1f}m, "
                    f"{len(cams)} cameras from {recon_path.name})",
                    flush=True,
                )
                c_raw = filter_ply_by_camera_ceiling(out_raw, cams, ceiling_margin_m=ceiling_margin_m)
                ceiling_info = {
                    **c_raw,
                    "recon_source": str(recon_path),
                    "camera_count": int(len(cams)),
                }
                if c_raw.get("rewrote_file"):
                    if same_raw_and_filt:
                        if os.path.exists(out_filt):
                            os.remove(out_filt)
                        try:
                            os.link(out_raw, out_filt)
                        except OSError:
                            shutil.copy2(out_raw, out_filt)
                    else:
                        filter_ply_by_camera_ceiling(out_filt, cams, ceiling_margin_m=ceiling_margin_m)
                print(
                    f"[{ts()}] Camera ceiling filter: stripped {ceiling_info['ceiling_stripped_pts']:,} pts "
                    f"({ceiling_info['ceiling_stripped_pct']:.4f}%) in {c_raw['runtime_sec']:.1f}s",
                    flush=True,
                )
        else:
            print(
                f"[{ts()}] Note: No OpenSfM reconstruction found relative to {mvs_dir}; "
                f"skipping camera-altitude ceiling filter.",
                flush=True,
            )
    t_ceil = time.time() - t_ceil0

    n_raw = ply_vertex_count(out_raw)
    n_filt = ply_vertex_count(out_filt)
    retention_pct = 100.0 * n_filt / max(1, n_raw)
    raw_gb = os.path.getsize(out_raw) / (1024 ** 3)
    filt_gb = os.path.getsize(out_filt) / (1024 ** 3)

    print(
        f"[{ts()}] Merged {len(raw_plys)} raw tile(s) -> {out_raw}: {n_raw:,} vertices ({raw_gb:.2f} GB)",
        flush=True,
    )
    print(
        f"[{ts()}] Merged {len(filt_plys)} filtered tile(s) -> {out_filt}: {n_filt:,} vertices "
        f"({filt_gb:.2f} GB) | retention={retention_pct:.2f}%",
        flush=True,
    )

    # Clean up per-tile intermediate PLYs/MVS to save NVMe space (keep merged raw/filtered & unified MVS).
    protected_paths = {
        os.path.abspath(scene_mvs),
        os.path.abspath(out_raw),
        os.path.abspath(out_filt),
    }
    if produced_unified_mvs:
        protected_paths.add(os.path.abspath(produced_unified_mvs))
    cleanup_list: list[str] = []
    for sf in subscenes:
        base, _ = os.path.splitext(sf)
        for suffix in (
            "_dense.ply",
            "_dense.mvs",
            "_dense_raw_keep.ply",
            "_dense_dense_filtered.ply",
            "_dense_dense_filtered.mvs",
        ):
            p = base + suffix
            if os.path.abspath(sf) == os.path.abspath(scene_mvs) and suffix == "_dense.mvs":
                continue
            cleanup_list.append(p)
    for extra in (
        os.path.join(mvs_dir, "scene_dense_full_raw_keep.ply"),
        os.path.join(mvs_dir, "scene_dense_full_dense_filtered.ply"),
        os.path.join(mvs_dir, "scene_dense_full_dense_filtered.mvs"),
    ):
        cleanup_list.append(extra)
    _cleanup_paths(cleanup_list, protected_paths)

    summary: dict[str, Any] = {
        "depthmaps_count": len(dmap_files),
        "subscenes_total": int(subscenes_total),
        "subscenes_merged": int(len(raw_plys)),
        "raw_tiles_merged": int(len(raw_plys)),
        "filtered_tiles_merged": int(len(filt_plys)),
        "failed_subscenes": failed_subscenes,
        "used_unified_fallback": bool(used_unified_fallback),
        "unified_dense_mvs": produced_unified_mvs,
        "raw_vertices": int(n_raw),
        "filtered_vertices": int(n_filt),
        "retention_pct": round(retention_pct, 3),
        "raw_ply_gb": round(raw_gb, 3),
        "filtered_ply_gb": round(filt_gb, 3),
        "ceiling_filter_applied": bool(ceiling_info.get("applied", False)),
        "ceiling_margin_m": round(ceiling_margin_m, 3),
        "ceiling_stripped_pts": int(ceiling_info.get("ceiling_stripped_pts", 0)),
        "ceiling_stripped_pct": float(ceiling_info.get("ceiling_stripped_pct", 0.0)),
        "ceiling_recon_source": ceiling_info.get("recon_source"),
        "ceiling_camera_count": int(ceiling_info.get("camera_count", 0)),
        "timings_sec": {
            "depthmaps": round(t_dmaps, 2),
            "subscene_split": round(t_split, 2),
            "fuse_and_filter": round(t_fuse, 2),
            "merge_ply": round(t_merge, 2),
            "ceiling_filter": round(t_ceil, 2),
            "total": round(time.time() - t0, 2),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[{ts()}] Wrote {args.summary_json} (total elapsed {summary['timings_sec']['total']:.1f}s)", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--openmvs-dir", default="/datasets/odm_input/opensfm/undistorted/openmvs")
    ap.add_argument("--max-resolution", type=int, default=1920)
    ap.add_argument("--depthmap-resolution", type=int, default=960)
    ap.add_argument("--min-resolution", type=int, default=640)
    ap.add_argument("--sub-scene-area", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--number-views-fuse", type=int, default=3)
    ap.add_argument(
        "--filter-th",
        type=int,
        default=0,
        help="OpenMVS --filter-point-cloud threshold (0 = skip per-tile visibility filter)",
    )
    ap.add_argument("--cuda-device", type=int, default=-1, help="-1 = best GPU, -2 = CPU")
    ap.add_argument("--summary-json", default="/datasets/openmvs_dense_summary.json")
    ap.add_argument(
        "--unified-fuse",
        action="store_true",
        default=False,
        help="Skip sub-scene split and run unified DensifyPointCloud fuse-only (--sub-scene-area 0).",
    )
    ap.add_argument(
        "--unified-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically fall back to unified fusion if any sub-scene tile fails (default: True).",
    )
    ap.add_argument(
        "--ceiling-margin-m",
        type=float,
        default=10.0,
        help="Strip dense points above local_cruise_cam_z - margin (<= 0 disables; default: 10.0 m).",
    )
    ap.add_argument(
        "--recon-json",
        default=None,
        help="Optional explicit OpenSfM reconstruction.json / .nvm for camera ceiling filter (auto-discovered if omitted).",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    run_dense_pipeline(args)


if __name__ == "__main__":
    main()

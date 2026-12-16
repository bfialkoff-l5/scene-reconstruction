#!/usr/bin/env python3
"""GPU synthetic flight video renderer (runs inside scene-recon-render container).

Matches the exact coordinate frame, UTM origin offset, camera_rotations(roll, pitch, yaw),
OpenGL projection matrix, and ModernGL Renderer conventions of
scene_recon.region.{render,selection}.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
try:
    import moderngl
except ImportError:  # pragma: no cover - host unit tests for CPU helpers
    moderngl = None  # type: ignore[assignment]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


# ---------------------------------------------------------------------------
# Exact camera convention from scene_recon.region.selection
# ---------------------------------------------------------------------------
def camera_rotations(roll, pitch, yaw) -> np.ndarray:
    """Vectorized exact CameraPose convention: camera axes right / down / forward.

    Returns R_cam_to_world of shape (N, 3, 3) whose columns are [right, down, forward].
    World-to-camera matrix for OpenGL view is R_cam_to_world[i].T.
    """
    roll, pitch, yaw = np.broadcast_arrays(
        np.asarray(roll, dtype=np.float64),
        np.asarray(pitch, dtype=np.float64),
        np.asarray(yaw, dtype=np.float64),
    )
    n = np.pi / 2.0 + pitch
    f = np.column_stack((np.sin(yaw) * np.sin(n), np.cos(yaw) * np.sin(n), -np.cos(n)))
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    right = np.cross(f, np.array([0.0, 0.0, 1.0]))
    bad = np.linalg.norm(right, axis=1) < 1e-8
    if np.any(bad):
        right[bad] = np.cross(
            f[bad],
            np.column_stack((np.sin(yaw[bad]), np.cos(yaw[bad]), np.zeros(int(np.sum(bad))))),
        )
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    down = np.cross(f, right)
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    return np.stack((c * right + s * down, -s * right + c * down, f), axis=2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_geo_origin(odm_dir: Path) -> tuple[np.ndarray, str]:
    geo_path = odm_dir / "odm_georeferencing" / "odm_georeferencing_model_geo.txt"
    lines = [ln.strip() for ln in geo_path.read_text().splitlines() if ln.strip()]
    crs = lines[0]
    parts = lines[1].split()
    ox, oy = float(parts[0]), float(parts[1])
    oz = float(parts[2]) if len(parts) >= 3 else 0.0
    return np.array([ox, oy, oz], dtype=np.float64), crs


def parse_undistorted_camera(odm_dir: Path) -> dict[str, Any]:
    rec_path = odm_dir / "opensfm" / "undistorted" / "reconstruction.json"
    # Fast parse: cameras dict is always near the start; fallback to full json load.
    data = json.loads(rec_path.read_text())
    comp = data[0] if isinstance(data, list) else data
    cameras = comp.get("cameras", {})
    if not cameras:
        raise ValueError(f"No cameras found in {rec_path}")
    cam = next(iter(cameras.values()))
    if cam.get("projection_type") != "perspective":
        raise ValueError(f"Expected perspective undistorted camera, got {cam.get('projection_type')}")
    return {
        "width": int(cam["width"]),
        "height": int(cam["height"]),
        "focal": float(cam["focal"]),
    }


def parse_brown_camera(odm_dir: Path) -> dict[str, Any] | None:
    """Read refined Brown (or perspective) camera from cameras.json or opensfm/reconstruction.json.

    Returns normalized OpenSfM parameters (width, height, focal_x, focal_y, c_x, c_y,
    k1, k2, p1, p2, k3), or None if unavailable.
    """
    for path in (
        odm_dir / "cameras.json",
        odm_dir / "opensfm" / "reconstruction.json",
    ):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list):
            comp = data[0] if data else {}
            cameras = comp.get("cameras", {}) if isinstance(comp, dict) else {}
        elif isinstance(data, dict):
            cameras = data["cameras"] if isinstance(data.get("cameras"), dict) else data
        else:
            continue
        for cam in cameras.values():
            if not isinstance(cam, dict):
                continue
            ptype = cam.get("projection_type", "")
            if "width" not in cam or "height" not in cam:
                continue
            if ptype == "brown":
                fx = float(cam.get("focal_x", cam.get("focal", 0.0)))
                fy = float(cam.get("focal_y", fx))
                if fx <= 0.0 or fy <= 0.0:
                    continue
                return {
                    "projection_type": "brown",
                    "width": int(cam["width"]),
                    "height": int(cam["height"]),
                    "focal_x": fx,
                    "focal_y": fy,
                    "c_x": float(cam.get("c_x", 0.0)),
                    "c_y": float(cam.get("c_y", 0.0)),
                    "k1": float(cam.get("k1", 0.0)),
                    "k2": float(cam.get("k2", 0.0)),
                    "p1": float(cam.get("p1", 0.0)),
                    "p2": float(cam.get("p2", 0.0)),
                    "k3": float(cam.get("k3", 0.0)),
                }
            if ptype == "perspective" and "focal" in cam:
                f = float(cam["focal"])
                if f <= 0.0:
                    continue
                return {
                    "projection_type": "perspective",
                    "width": int(cam["width"]),
                    "height": int(cam["height"]),
                    "focal_x": f,
                    "focal_y": f,
                    "c_x": float(cam.get("c_x", 0.0)),
                    "c_y": float(cam.get("c_y", 0.0)),
                    "k1": float(cam.get("k1", 0.0)),
                    "k2": float(cam.get("k2", 0.0)),
                    "p1": float(cam.get("p1", 0.0)),
                    "p2": float(cam.get("p2", 0.0)),
                    "k3": float(cam.get("k3", 0.0)),
                }
    return None


def brown_camera_matrices(
    brown_cam: dict[str, Any],
    src_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build OpenCV (K_brown, dist_brown) matching OpenSfM's exact BrownCamera pixel convention.

    OpenSfM defines normalized coordinates relative to image center (w/2, h/2) scaled by
    norm = max(w, h):
        fx = focal_x * norm,   cx = c_x * norm + w / 2.0
        fy = focal_y * norm,   cy = c_y * norm + h / 2.0
    """
    w_cam = float(brown_cam["width"])
    h_cam = float(brown_cam["height"])
    norm = max(w_cam, h_cam)
    if src_size is not None:
        sx = float(src_size[0]) / w_cam
        sy = float(src_size[1]) / h_cam
    else:
        sx = sy = 1.0
    K_brown = np.array(
        [
            [float(brown_cam["focal_x"]) * norm * sx, 0.0, (float(brown_cam.get("c_x", 0.0)) * norm + w_cam / 2.0) * sx],
            [0.0, float(brown_cam["focal_y"]) * norm * sy, (float(brown_cam.get("c_y", 0.0)) * norm + h_cam / 2.0) * sy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_brown = np.array(
        [
            float(brown_cam.get("k1", 0.0)),
            float(brown_cam.get("k2", 0.0)),
            float(brown_cam.get("p1", 0.0)),
            float(brown_cam.get("p2", 0.0)),
            float(brown_cam.get("k3", 0.0)),
        ],
        dtype=np.float64,
    )
    return K_brown, dist_brown


def build_brown_to_pinhole_undistort_maps(
    brown_cam: dict[str, Any],
    K_target: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    src_size: tuple[int, int] | None = None,
    map_type: int = cv2.CV_16SC2,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute fast OpenCV remap LUTs undistorting raw Brown frames to exact pinhole K_target."""
    K_brown, dist_brown = brown_camera_matrices(brown_cam, src_size=src_size)
    map1, map2 = cv2.initUndistortRectifyMap(
        K_brown,
        dist_brown,
        None,
        np.asarray(K_target, dtype=np.float64),
        (int(out_w), int(out_h)),
        map_type,
    )
    return map1, map2


def build_intrinsics(cam: dict[str, Any], out_w: int, out_h: int) -> np.ndarray:
    """Scale native perspective OpenSfM camera cleanly to output width x height."""
    w0, h0, focal = float(cam["width"]), float(cam["height"]), float(cam["focal"])
    # Native OpenSfM perspective focal is normalized by max(w0, h0) (= w0 for landscape).
    f_native = focal * max(w0, h0)
    # Scale uniformly by aspect-matched width if 16:9, else preserve horizontal FOV with square pixels.
    scale_x = out_w / w0
    scale_y = out_h / h0
    if abs(scale_x - scale_y) < 1e-4:
        fx = fy = f_native * scale_x
    else:
        fx = fy = f_native * min(scale_x, scale_y)
    return np.array([[fx, 0.0, out_w / 2.0], [0.0, fy, out_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Fast Mesh Cache + 2m Local DSM + Core Geometry
# ---------------------------------------------------------------------------
def ensure_mesh_cache(obj_path: Path, cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = sha256_file(obj_path)
    manifest_path = cache_dir / "manifest.json"

    rebuild = True
    if manifest_path.exists():
        try:
            meta = json.loads(manifest_path.read_text())
            if meta.get("sha256") == signature and all((cache_dir / f"{k}.npy").exists() for k in ("v", "vt", "fv", "ft", "material")):
                rebuild = False
        except Exception:
            rebuild = True

    if rebuild:
        t0 = time.monotonic()
        print(f"Building mesh cache for {obj_path} -> {cache_dir} ...", flush=True)
        counts = {"v": 0, "vt": 0, "f": 0}
        with obj_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    counts["v"] += 1
                elif line.startswith("vt "):
                    counts["vt"] += 1
                elif line.startswith("f "):
                    nverts = len(line.split()) - 1
                    counts["f"] += max(0, nverts - 2)
        arrays = {
            "v": np.empty((counts["v"], 3), np.float32),
            "vt": np.empty((counts["vt"], 2), np.float32),
            "fv": np.empty((counts["f"], 3), np.int32),
            "ft": np.empty((counts["f"], 3), np.int32),
            "material": np.empty(counts["f"], np.int32),
        }
        vi = ti = fi = 0
        materials: list[str] = []
        mat_idx: dict[str, int] = {}
        libraries: list[str] = []
        current = -1
        with obj_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    s = line.split()
                    arrays["v"][vi] = (float(s[1]), float(s[2]), float(s[3]))
                    vi += 1
                elif line.startswith("vt "):
                    s = line.split()
                    arrays["vt"][ti] = (float(s[1]), float(s[2]))
                    ti += 1
                elif line.startswith("mtllib "):
                    libraries.extend(line.split()[1:])
                elif line.startswith("usemtl "):
                    name = line.split(maxsplit=1)[1].strip()
                    if name not in mat_idx:
                        mat_idx[name] = len(materials)
                        materials.append(name)
                    current = mat_idx[name]
                elif line.startswith("f "):
                    s = line.split()[1:]
                    if len(s) < 3 or current < 0:
                        continue
                    v_ids = []
                    t_ids = []
                    for item in s:
                        fields = item.split("/")
                        v_ids.append(int(fields[0]) - 1)
                        t_ids.append(int(fields[1]) - 1 if len(fields) > 1 and fields[1] else 0)
                    for k in range(1, len(s) - 1):
                        arrays["fv"][fi] = (v_ids[0], v_ids[k], v_ids[k + 1])
                        arrays["ft"][fi] = (t_ids[0], t_ids[k], t_ids[k + 1])
                        arrays["material"][fi] = current
                        fi += 1
        assert (vi, ti, fi) == (counts["v"], counts["vt"], counts["f"])
        for key, arr in arrays.items():
            np.save(cache_dir / f"{key}.npy", arr)
        meta = {
            "sha256": signature,
            "materials": materials,
            "libraries": libraries,
            "counts": counts,
        }
        manifest_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Mesh cache built in {time.monotonic() - t0:.1f}s: {counts}", flush=True)

    meta = json.loads(manifest_path.read_text())
    arrays = {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in ("v", "vt", "fv", "ft", "material")}
    return meta, arrays


class LocalDSM:
    """2 m gridded local DSM + dense core mask + inscribed circle derived from mesh vertices."""

    def __init__(self, npz_path: Path):
        d = np.load(npz_path, allow_pickle=False)
        self.res = float(d["res"])
        self.x0 = float(d["x0"])
        self.y0 = float(d["y0"])
        self.nx = int(d["nx"])
        self.ny = int(d["ny"])
        self.z_med = d["z_med"].astype(np.float32)
        self.z_p90 = d["z_p90"].astype(np.float32)
        self.z_smooth = d["z_smooth"].astype(np.float32)
        self.z_canopy = d["z_canopy"].astype(np.float32)
        self.counts = d["counts"].astype(np.int32)
        self.valid_mask = d["valid_mask"].astype(bool)
        self.core_mask = d["core_mask"].astype(bool)
        self.core_dist_m = d["core_dist_m"].astype(np.float32)
        self.core_center = d["core_center"].astype(np.float64)
        self.core_radius_m = float(d["core_radius_m"])
        self.core_axis_rad = float(d["core_axis_rad"])
        self.core_major_m = float(d["core_major_m"])
        self.core_minor_m = float(d["core_minor_m"])
        self.bounds_local = d["bounds_local"].astype(np.float64)
        self.mesh_outline = d["mesh_outline"].astype(np.float64)
        self.core_outline = d["core_outline"].astype(np.float64)

    @classmethod
    def build_or_load(cls, verts: np.ndarray, mesh_sha: str, cache_dir: Path, res: float = 2.0) -> "LocalDSM":
        npz_path = cache_dir / "dsm_2m_v1.npz"
        meta_path = cache_dir / "dsm_2m_v1.json"
        if npz_path.exists() and meta_path.exists():
            try:
                m = json.loads(meta_path.read_text())
                if m.get("sha256") == mesh_sha and abs(m.get("res", 0.0) - res) < 1e-6:
                    return cls(npz_path)
            except Exception:
                pass

        t0 = time.monotonic()
        print("Building 2 m local DSM & dense-core geometry from mesh vertices...", flush=True)
        v = np.asarray(verts, dtype=np.float32)
        # Filter extreme outlier vertices using robust percentiles (Poisson skirts can drop hundreds of meters).
        qx_lo, qx_hi = np.percentile(v[:, 0], [0.2, 99.8])
        qy_lo, qy_hi = np.percentile(v[:, 1], [0.2, 99.8])
        qz_med = float(np.median(v[:, 2]))
        inlier = (
            (v[:, 0] >= qx_lo - 50) & (v[:, 0] <= qx_hi + 50) &
            (v[:, 1] >= qy_lo - 50) & (v[:, 1] <= qy_hi + 50) &
            (v[:, 2] >= qz_med - 150.0) & (v[:, 2] <= qz_med + 150.0)
        )
        vi = v[inlier]
        x0 = float(math.floor(float(vi[:, 0].min()) / res) * res)
        y0 = float(math.floor(float(vi[:, 1].min()) / res) * res)
        x1 = float(math.ceil(float(vi[:, 0].max()) / res) * res)
        y1 = float(math.ceil(float(vi[:, 1].max()) / res) * res)
        nx = max(1, int(round((x1 - x0) / res)) + 1)
        ny = max(1, int(round((y1 - y0) / res)) + 1)

        ix = np.clip(np.floor((vi[:, 0] - x0) / res).astype(np.int32), 0, nx - 1)
        iy = np.clip(np.floor((vi[:, 1] - y0) / res).astype(np.int32), 0, ny - 1)
        cell = iy.astype(np.int64) * nx + ix.astype(np.int64)

        order = np.lexsort((vi[:, 2], cell))
        cell_s = cell[order]
        z_s = vi[order, 2]
        uniq, starts, cnts = np.unique(cell_s, return_index=True, return_counts=True)

        counts = np.zeros((ny, nx), dtype=np.int32)
        z_med = np.full((ny, nx), np.nan, dtype=np.float32)
        z_p90 = np.full((ny, nx), np.nan, dtype=np.float32)

        uy = (uniq // nx).astype(np.int32)
        ux = (uniq % nx).astype(np.int32)
        counts[uy, ux] = cnts.astype(np.int32)
        z_med[uy, ux] = z_s[starts + (cnts // 2)]
        z_p90[uy, ux] = z_s[starts + np.minimum(cnts - 1, ((cnts - 1) * 0.90).astype(np.int64))]

        # Dense core mask: cells with >= 3 vertices per 2x2m cell (robust against sparse Poisson fringe).
        pos_counts = counts[counts > 0]
        dense_thresh = max(3, int(min(6, np.percentile(pos_counts, 35))))
        raw_dense = counts >= dense_thresh
        # Keep Z within plausible terrain band around dense-cell median Z.
        dense_z_med = float(np.nanmedian(z_med[raw_dense])) if np.any(raw_dense) else qz_med
        valid_mask = (counts >= 1) & np.isfinite(z_med) & (np.abs(z_med - dense_z_med) <= 100.0)
        core_raw = raw_dense & valid_mask

        # Clean morphological closing + largest connected component + fill interior holes.
        struct3 = np.ones((3, 3), dtype=bool)
        struct5 = np.ones((5, 5), dtype=bool)
        core_closed = ndimage.binary_closing(core_raw, structure=struct5)
        core_closed = ndimage.binary_fill_holes(core_closed)
        core_closed = ndimage.binary_opening(core_closed, structure=struct3)
        labeled, ncomp = ndimage.label(core_closed)
        if ncomp > 0:
            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            core_mask = labeled == int(np.argmax(sizes))
        else:
            core_mask = valid_mask.copy()
        core_mask = ndimage.binary_fill_holes(core_mask)

        # Full footprint mask (slightly looser than core, for minimap outline).
        foot_closed = ndimage.binary_closing(valid_mask, structure=struct5)
        foot_closed = ndimage.binary_fill_holes(foot_closed)
        flab, fncomp = ndimage.label(foot_closed)
        if fncomp > 0:
            fsizes = np.bincount(flab.ravel())
            fsizes[0] = 0
            foot_mask = flab == int(np.argmax(fsizes))
        else:
            foot_mask = core_mask.copy()

        # Hole-fill z_med and z_p90 via nearest valid neighbor.
        _, nearest_idx = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
        z_med_filled = z_med[nearest_idx[0], nearest_idx[1]].astype(np.float32)
        z_p90_filled = z_p90[nearest_idx[0], nearest_idx[1]].astype(np.float32)

        # Smooth terrain DSM for AGL reference & gentle altitude shaping.
        z_smooth = ndimage.gaussian_filter(z_med_filled, sigma=1.5).astype(np.float32)
        # Conservative upper-envelope canopy/rooftop DSM (local max over ~10m diameter + gentle smooth).
        z_canopy = ndimage.maximum_filter(z_p90_filled, size=5)
        z_canopy = ndimage.gaussian_filter(z_canopy, sigma=1.0).astype(np.float32)

        # Distance transform inside core_mask -> maximum inscribed circle!
        core_dist_m = (ndimage.distance_transform_edt(core_mask) * res).astype(np.float32)
        cy_i, cx_i = np.unravel_index(int(np.argmax(core_dist_m)), core_dist_m.shape)
        core_center = np.array([x0 + (cx_i + 0.5) * res, y0 + (cy_i + 0.5) * res], dtype=np.float64)
        core_radius_m = float(core_dist_m[cy_i, cx_i])

        # Principal axes of the dense core (for figure-8 alignment).
        ys, xs = np.nonzero(core_mask)
        pts_x = x0 + (xs + 0.5) * res
        pts_y = y0 + (ys + 0.5) * res
        pts = np.column_stack((pts_x - core_center[0], pts_y - core_center[1]))
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, 1]
        core_axis_rad = float(math.atan2(major_vec[1], major_vec[0]))
        core_major_m = float(2.0 * math.sqrt(max(eigvals[1], 1.0)))
        core_minor_m = float(2.0 * math.sqrt(max(eigvals[0], 1.0)))

        # Extract simplified outline polygons in local mesh coordinates for minimap.
        def extract_outline(mask: np.ndarray, eps_m: float = 4.0) -> np.ndarray:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return np.zeros((0, 2), dtype=np.float64)
            biggest = max(contours, key=cv2.contourArea)
            approx = cv2.approxPolyDP(biggest, eps_m / res, True)[:, 0, :]
            out = np.column_stack((x0 + (approx[:, 0] + 0.5) * res, y0 + (approx[:, 1] + 0.5) * res))
            return out.astype(np.float64)

        mesh_outline = extract_outline(foot_mask, eps_m=5.0)
        core_outline = extract_outline(core_mask, eps_m=4.0)

        fys, fxs = np.nonzero(foot_mask)
        bounds_local = np.array([
            x0 + fxs.min() * res,
            y0 + fys.min() * res,
            x0 + (fxs.max() + 1) * res,
            y0 + (fys.max() + 1) * res,
        ], dtype=np.float64)

        np.savez_compressed(
            npz_path,
            res=res, x0=x0, y0=y0, nx=nx, ny=ny,
            z_med=z_med_filled, z_p90=z_p90_filled, z_smooth=z_smooth, z_canopy=z_canopy,
            counts=counts, valid_mask=valid_mask, core_mask=core_mask, core_dist_m=core_dist_m,
            core_center=core_center, core_radius_m=core_radius_m,
            core_axis_rad=core_axis_rad, core_major_m=core_major_m, core_minor_m=core_minor_m,
            bounds_local=bounds_local, mesh_outline=mesh_outline, core_outline=core_outline,
        )
        meta_path.write_text(json.dumps({"sha256": mesh_sha, "res": res, "dense_thresh": dense_thresh}, indent=2) + "\n")
        print(
            f"DSM built in {time.monotonic() - t0:.1f}s: grid={nx}x{ny}, dense_z~{dense_z_med:.1f}m, "
            f"core_center=({core_center[0]:.1f},{core_center[1]:.1f}), R_inscribed={core_radius_m:.1f}m",
            flush=True,
        )
        return cls(npz_path)

    def _grid_coords(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx = np.clip((np.asarray(x, dtype=np.float64) - self.x0) / self.res - 0.5, 0.0, self.nx - 1.001)
        gy = np.clip((np.asarray(y, dtype=np.float64) - self.y0) / self.res - 0.5, 0.0, self.ny - 1.001)
        return gx, gy

    def _bilinear(self, grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gx, gy = self._grid_coords(x, y)
        x0 = np.floor(gx).astype(np.int32)
        y0 = np.floor(gy).astype(np.int32)
        x1 = np.minimum(x0 + 1, self.nx - 1)
        y1 = np.minimum(y0 + 1, self.ny - 1)
        wx = gx - x0
        wy = gy - y0
        v00 = grid[y0, x0]
        v10 = grid[y0, x1]
        v01 = grid[y1, x0]
        v11 = grid[y1, x1]
        return (
            v00 * (1.0 - wx) * (1.0 - wy)
            + v10 * wx * (1.0 - wy)
            + v01 * (1.0 - wx) * wy
            + v11 * wx * wy
        )

    def elevation(self, x, y) -> np.ndarray:
        return self._bilinear(self.z_smooth, x, y)

    def canopy(self, x, y) -> np.ndarray:
        return self._bilinear(self.z_canopy, x, y)

    def core_distance(self, x, y) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        inside = (
            (x_arr >= self.x0) & (x_arr < self.x0 + self.nx * self.res) &
            (y_arr >= self.y0) & (y_arr < self.y0 + self.ny * self.res)
        )
        out = np.zeros_like(x_arr, dtype=np.float64)
        if np.any(inside):
            out[inside] = self._bilinear(self.core_dist_m, x_arr[inside], y_arr[inside])
        return out


# ---------------------------------------------------------------------------
# ModernGL GPU Mesh Renderer with Physically Oriented Atmospheric Sky Backdrop
# ---------------------------------------------------------------------------
class MeshRenderer:
    GL_SRGB8 = 0x8C41

    def __init__(self, obj_path: Path, cache_dir: Path):
        if moderngl is None:
            raise RuntimeError("moderngl is required for GPU MeshRenderer")
        self.ctx = moderngl.create_standalone_context(backend="egl", require=330)
        self.mesh_program = self.ctx.program(
            vertex_shader="""#version 330
                uniform mat4 view;
                uniform mat4 projection;
                uniform vec3 cam_pos;
                in vec3 position;
                in vec2 uv;
                out vec2 texcoord;
                out vec3 v_world;
                out float v_dist;
                void main() {
                    gl_Position = projection * view * vec4(position, 1.0);
                    texcoord = uv;
                    v_world = position;
                    v_dist = length(position - cam_pos);
                }
            """,
            fragment_shader="""#version 330
                uniform sampler2D image;
                uniform int use_srgb;
                uniform float lod_bias;
                uniform vec3 cam_pos;
                in vec2 texcoord;
                in vec3 v_world;
                in float v_dist;
                out vec4 color;
                vec3 linear_to_srgb(vec3 c) {
                    vec3 lo = 12.92 * c;
                    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
                    return clamp(mix(lo, hi, step(vec3(0.0031308), c)), 0.0, 1.0);
                }
                vec3 eval_sky_haze(vec3 r_world) {
                    float elev = clamp(r_world.z, -1.0, 1.0);
                    vec3 horizon = vec3(0.77, 0.83, 0.89);
                    vec3 midsky  = vec3(0.49, 0.67, 0.86);
                    vec3 zenith  = vec3(0.27, 0.48, 0.76);
                    vec3 haze_dn = vec3(0.66, 0.70, 0.72);
                    if (elev >= 0.0) {
                        float t1 = smoothstep(0.0, 0.22, elev);
                        float t2 = smoothstep(0.18, 0.85, elev);
                        return mix(mix(horizon, midsky, t1), zenith, t2);
                    } else {
                        float td = smoothstep(0.0, -0.35, elev);
                        return mix(horizon, haze_dn, td);
                    }
                }
                void main() {
                    vec3 rgb = texture(image, texcoord, lod_bias).rgb;
                    if (use_srgb == 1) {
                        rgb = linear_to_srgb(rgb);
                    }
                    if (v_dist > 900.0) {
                        float fog = smoothstep(900.0, 2000.0, v_dist) * 0.65;
                        vec3 r_world = normalize(v_world - cam_pos);
                        rgb = mix(rgb, eval_sky_haze(r_world), fog);
                    }
                    color = vec4(rgb, 1.0);
                }
            """,
        )
        self.mesh_program["image"].value = 0
        self.mesh_program["use_srgb"].value = 0
        self.mesh_program["lod_bias"].value = -0.35

        # Fullscreen sky backdrop shader: writes alpha = 0.0 so mesh alpha = 1.0
        # preserves exact pixel-level mesh coverage measurement with zero CPU blend cost!
        self.sky_program = self.ctx.program(
            vertex_shader="""#version 330
                in vec2 ndc;
                out vec2 v_ndc;
                void main() {
                    v_ndc = ndc;
                    gl_Position = vec4(ndc, 0.99999, 1.0);
                }
            """,
            fragment_shader="""#version 330
                uniform mat3 cam_to_world;
                uniform vec4 proj_params; // (2*fx/w, 2*cx/w - 1, 2*fy/h, 1 - 2*cy/h)
                in vec2 v_ndc;
                out vec4 color;
                void main() {
                    float rx = (v_ndc.x - proj_params.y) / proj_params.x;
                    float ry = (proj_params.w - v_ndc.y) / proj_params.z;
                    vec3 r_cam = normalize(vec3(rx, ry, 1.0));
                    vec3 r_world = cam_to_world * r_cam;
                    float elev = clamp(r_world.z, -1.0, 1.0);
                    vec3 horizon = vec3(0.77, 0.83, 0.89);
                    vec3 midsky  = vec3(0.49, 0.67, 0.86);
                    vec3 zenith  = vec3(0.27, 0.48, 0.76);
                    vec3 haze_dn = vec3(0.66, 0.70, 0.72);
                    vec3 sky;
                    if (elev >= 0.0) {
                        float t1 = smoothstep(0.0, 0.22, elev);
                        float t2 = smoothstep(0.18, 0.85, elev);
                        sky = mix(horizon, midsky, t1);
                        sky = mix(sky, zenith, t2);
                    } else {
                        float td = smoothstep(0.0, -0.35, elev);
                        sky = mix(horizon, haze_dn, td);
                    }
                    color = vec4(sky, 0.0);
                }
            """,
        )
        quad = np.array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], dtype=np.float32)
        self.sky_vbo = self.ctx.buffer(quad.tobytes())
        self.sky_vao = self.ctx.vertex_array(self.sky_program, [(self.sky_vbo, "2f", "ndc")])

        self.meta, self.arrays = ensure_mesh_cache(obj_path, cache_dir)
        self.dsm = LocalDSM.build_or_load(self.arrays["v"], self.meta["sha256"], cache_dir, res=2.0)

        t0 = time.monotonic()
        textures: dict[str, Path] = {}
        for lib in self.meta["libraries"]:
            cur = None
            for line in (obj_path.parent / lib).read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("newmtl "):
                    cur = line.split(maxsplit=1)[1].strip()
                elif line.startswith("map_Kd ") and cur is not None:
                    textures[cur] = obj_path.parent / line.split(maxsplit=1)[1].strip()

        max_aniso = float(getattr(self.ctx, "max_anisotropy", 1.0) or 1.0)
        aniso = min(16.0, max_aniso)
        self.draws = []
        srgb_active = 0
        v = self.arrays["v"]
        vt = self.arrays["vt"]
        fv = self.arrays["fv"]
        ft = self.arrays["ft"]
        mat = self.arrays["material"]
        for i, mat_name in enumerate(self.meta["materials"]):
            ids = np.flatnonzero(mat == i)
            if len(ids) == 0:
                continue
            data = np.concatenate([v[fv[ids]], vt[ft[ids]]], axis=2).astype(np.float32)
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.vertex_array(self.mesh_program, [(vbo, "3f 2f", "position", "uv")])
            with Image.open(textures[mat_name]) as im:
                im = im.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                im_size = im.size
                raw_bytes = im.tobytes()
            try:
                tex = self.ctx.texture(im_size, 3, raw_bytes, internal_format=self.GL_SRGB8)
                tex_srgb = 1
                srgb_active += 1
            except Exception:
                tex = self.ctx.texture(im_size, 3, raw_bytes)
                tex_srgb = 0
            tex.repeat_x = False
            tex.repeat_y = False
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            if aniso > 1.0:
                try:
                    tex.anisotropy = aniso
                except Exception:
                    pass
            self.draws.append((tex, vao, vbo, tex_srgb))

        self.fbo = None
        print(
            f"GPU Renderer ready in {time.monotonic() - t0:.1f}s: "
            f"{self.ctx.info['GL_RENDERER']} | {len(self.draws)} materials "
            f"| aniso={aniso:.0f}x | srgb={srgb_active}/{len(self.draws)} | lod_bias=-0.35",
            flush=True,
        )

    def render(self, R_w2c: np.ndarray, C: np.ndarray, K: np.ndarray, w: int, h: int) -> tuple[np.ndarray, float]:
        if self.fbo is None or self.fbo.size != (w, h):
            if self.fbo is not None:
                self.fbo.release()
            self.fbo = self.ctx.simple_framebuffer((w, h), components=4)

        self.fbo.use()
        self.ctx.viewport = (0, 0, w, h)
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        # 1. Atmospheric sky backdrop (depth test disabled, alpha = 0.0).
        self.ctx.disable(moderngl.DEPTH_TEST)
        cam_to_world = R_w2c.T.astype(np.float32)
        self.sky_program["cam_to_world"].write(cam_to_world.T.tobytes())
        self.sky_program["proj_params"].value = (
            float(2.0 * K[0, 0] / w),
            float(2.0 * K[0, 2] / w - 1.0),
            float(2.0 * K[1, 1] / h),
            float(1.0 - 2.0 * K[1, 2] / h),
        )
        self.sky_vao.render(moderngl.TRIANGLES)

        # 2. Textured 3D mesh (depth test enabled, alpha = 1.0).
        self.ctx.enable(moderngl.DEPTH_TEST)
        near, far = 1.0, 2000.0
        P = np.array([
            [2.0 * K[0, 0] / w, 0.0, 2.0 * K[0, 2] / w - 1.0, 0.0],
            [0.0, -2.0 * K[1, 1] / h, 1.0 - 2.0 * K[1, 2] / h, 0.0],
            [0.0, 0.0, (far + near) / (far - near), -2.0 * far * near / (far - near)],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float32)
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = R_w2c.astype(np.float32)
        view[:3, 3] = (-R_w2c @ C).astype(np.float32)
        self.mesh_program["view"].write(view.T.tobytes())
        self.mesh_program["projection"].write(P.T.tobytes())
        self.mesh_program["cam_pos"].value = (float(C[0]), float(C[1]), float(C[2]))
        for tex, vao, _, tex_srgb in self.draws:
            self.mesh_program["use_srgb"].value = tex_srgb
            tex.use(0)
            vao.render(moderngl.TRIANGLES)

        rgba = np.frombuffer(self.fbo.read(components=4), dtype=np.uint8).reshape(h, w, 4)[::-1].copy()
        coverage = float((rgba[:, :, 3] > 0).mean())
        bgr = rgba[:, :, :3][:, :, ::-1].copy()
        return bgr, coverage


# ---------------------------------------------------------------------------
# Trajectory Generators
# ---------------------------------------------------------------------------
def load_gt_csv(gt_csv: Path, origin: np.ndarray) -> dict[str, np.ndarray]:
    with gt_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty GT CSV: {gt_csv}")
    rows.sort(key=lambda r: int(r["FrameNumber"]))
    time_us = np.array([float(r["TimeUS"]) for r in rows], dtype=np.float64)
    t = (time_us - time_us[0]) / 1e6
    x = np.array([float(r["easting"]) for r in rows], dtype=np.float64) - origin[0]
    y = np.array([float(r["northing"]) for r in rows], dtype=np.float64) - origin[1]
    z = np.array([float(r["altamsl"]) for r in rows], dtype=np.float64) - origin[2]
    roll = np.array([float(r["roll_rad"]) for r in rows], dtype=np.float64)
    pitch = np.array([float(r["pitch_rad"]) for r in rows], dtype=np.float64)
    yaw = np.unwrap(np.array([float(r["yaw_rad"]) for r in rows], dtype=np.float64))
    return {"t": t, "x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw}


def select_best_gt_window(gt: dict[str, np.ndarray], dsm: LocalDSM, duration_s: float) -> float:
    """Pick the contiguous duration_s window with best dense-core & lookpoint coverage."""
    t = gt["t"]
    if t[-1] - t[0] <= duration_s:
        return float(t[0])

    # Evaluate at 2 Hz for speed.
    t_eval = np.arange(t[0], t[-1], 0.5)
    x = np.interp(t_eval, t, gt["x"])
    y = np.interp(t_eval, t, gt["y"])
    z = np.interp(t_eval, t, gt["z"])
    roll = np.interp(t_eval, t, gt["roll"])
    pitch = np.interp(t_eval, t, gt["pitch"])
    yaw = np.interp(t_eval, t, gt["yaw"])

    ground_z = dsm.elevation(x, y)
    agl = z - ground_z
    spd = np.hypot(np.gradient(x, 0.5), np.gradient(y, 0.5))

    # Compute ground lookpoint where optical axis meets terrain plane.
    R_c2w = camera_rotations(roll, pitch, yaw)
    fwd = R_c2w[:, :, 2]  # (N, 3)
    down = -fwd[:, 2]
    # Look distance capped at 260 m for shallow pitch.
    dist = np.where(down > 0.08, np.clip(agl / np.maximum(down, 0.08), 0.0, 260.0), 260.0)
    lx = x + fwd[:, 0] * dist
    ly = y + fwd[:, 1] * dist

    cam_core = dsm.core_distance(x, y)
    look_core = dsm.core_distance(lx, ly)
    pitch_deg = np.degrees(pitch)

    # Per-sample quality: airborne, moving, camera & lookpoint deep inside dense core, downward pitch.
    airborne = (agl >= 25.0) & (spd >= 2.5)
    # Prefer rich downward oblique views (-40 to -12 deg), penalize sky-staring (pitch > -5 deg).
    pitch_score = np.clip((-pitch_deg - 2.0) / 28.0, 0.0, 1.0)
    # Prefer camera inside core (up to 90 m margin) and lookpoint deep inside core (up to 100 m margin).
    sample_score = (
        airborne.astype(np.float64) * (
            0.35 * np.clip(cam_core / 80.0, 0.0, 1.0)
            + 0.45 * np.clip(look_core / 90.0, 0.0, 1.0)
            + 0.20 * pitch_score
        )
        - (~airborne).astype(np.float64) * 3.0
    )

    win_n = int(round(duration_s / 0.5))
    if win_n >= len(sample_score):
        return float(t[0])
    cs = np.concatenate([[0.0], np.cumsum(sample_score)])
    win_scores = (cs[win_n:] - cs[:-win_n]) / win_n

    # Penalize windows that have too many low-AGL or stationary frames.
    air_cs = np.concatenate([[0], np.cumsum(airborne.astype(np.int32))])
    air_frac = (air_cs[win_n:] - air_cs[:-win_n]) / win_n
    win_scores = np.where(air_frac >= 0.98, win_scores, win_scores - 5.0)

    best_idx = int(np.argmax(win_scores))
    best_t = float(t_eval[best_idx])
    sl = slice(best_idx, best_idx + win_n)
    print(
        f"Auto-selected GT window: start={best_t:.1f}s..{best_t+duration_s:.1f}s | "
        f"score={win_scores[best_idx]:.3f} | AGL={agl[sl].mean():.1f}m "
        f"(min {agl[sl].min():.1f}m) | pitch={pitch_deg[sl].mean():.1f}deg | "
        f"look_core_dist={look_core[sl].mean():.1f}m",
        flush=True,
    )
    return best_t


def build_gt_trajectory(
    gt: dict[str, np.ndarray],
    dsm: LocalDSM,
    start_s: float,
    duration_s: float,
    fps: int,
    alt_delta_m: float = 0.0,
    min_agl_m: float = 17.0,
    smooth_sigma_s: float = 1.0,
    pitch_bias_deg: float = 0.0,
) -> dict[str, np.ndarray]:
    n_frames = int(round(duration_s * fps))
    t_rel = np.arange(n_frames, dtype=np.float64) / fps
    t_src = start_s + t_rel

    x = np.interp(t_src, gt["t"], gt["x"])
    y = np.interp(t_src, gt["t"], gt["y"])
    z_orig = np.interp(t_src, gt["t"], gt["z"])
    roll = np.interp(t_src, gt["t"], gt["roll"])
    pitch = np.interp(t_src, gt["t"], gt["pitch"])
    yaw = np.interp(t_src, gt["t"], gt["yaw"])

    if abs(alt_delta_m) > 1e-6:
        z_canopy = dsm.canopy(x, y)
        z_raw = z_orig + alt_delta_m
        # Clamp strictly above canopy + min_agl, smooth with Gaussian, then protect hard floor.
        z_clamped = np.maximum(z_raw, z_canopy + min_agl_m + 0.8)
        z = ndimage.gaussian_filter1d(z_clamped, sigma=max(1.0, smooth_sigma_s * fps), mode="nearest")
        z = np.maximum(z, z_canopy + min_agl_m - 0.5)
        z = ndimage.gaussian_filter1d(z, sigma=max(1.0, 0.35 * fps), mode="nearest")
        z = np.maximum(z, z_canopy + min_agl_m - 1.0)
    else:
        z = z_orig

    if abs(pitch_bias_deg) > 1e-6:
        pitch = np.clip(pitch + math.radians(pitch_bias_deg), math.radians(-65.0), math.radians(-3.0))

    ground_z = dsm.elevation(x, y)
    agl = z - ground_z
    dt_step = 1.0 / fps
    vx = np.gradient(x, dt_step)
    vy = np.gradient(y, dt_step)
    vz = np.gradient(z, dt_step)
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)
    return {
        "t": t_rel,
        "x": x,
        "y": y,
        "z": z,
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "agl": agl,
        "speed": speed,
    }


def parse_camera_core_center(odm_dir: Path, origin: np.ndarray) -> np.ndarray | None:
    """Estimate photographed core center from geo.txt when present."""
    geo_path = odm_dir / "geo.txt"
    if not geo_path.is_file():
        return None
    pts = []
    for line in geo_path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3:
            try:
                pts.append((float(parts[1]) - origin[0], float(parts[2]) - origin[1]))
            except ValueError:
                continue
    if len(pts) < 10:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    return np.median(arr, axis=0)


def build_novel_crosshatch_trajectory(
    dsm: LocalDSM,
    duration_s: float = 120.0,
    fps: int = 30,
    n_angles: int = 4,
    legs_per_angle: int = 2,
    alt_low_m: float = 22.0,
    alt_high_m: float = 75.0,
    alt_cycles: float = 5.0,
    min_agl_m: float = 18.0,
    pitch_low_deg: float = -27.0,
    pitch_high_deg: float = -37.0,
    inward_bias: float = 0.22,
    max_bank_deg: float = 18.0,
    edge_margin_m: float = 45.0,
    center_xy: tuple[float, float] | None = None,
    core_fill: float = 0.62,
) -> dict[str, np.ndarray]:
    """Generate a smooth, physically banked multi-angle 2D crosshatch spanning ~68-78% of the dense core."""
    from scipy.interpolate import CubicSpline

    n_frames = max(2, int(round(duration_s * fps)))
    t_rel = np.arange(n_frames, dtype=np.float64) / fps
    s = t_rel / max(duration_s, 1e-6)  # [0, 1)
    n_angles = max(1, int(n_angles))
    legs_per_angle = max(1, int(legs_per_angle))

    if center_xy is not None:
        cx, cy = float(center_xy[0]), float(center_xy[1])
    else:
        cx, cy = float(dsm.core_center[0]), float(dsm.core_center[1])
    center_margin = float(dsm.core_distance(cx, cy))
    if center_margin <= 1.0:
        cx, cy = float(dsm.core_center[0]), float(dsm.core_center[1])
        center_margin = float(dsm.core_distance(cx, cy))
    center = np.array([cx, cy], dtype=np.float64)

    eff_margin = min(float(edge_margin_m), max(2.0, 0.22 * center_margin))
    max_search = max(
        float(dsm.core_major_m),
        float(dsm.core_radius_m * 2.5),
        float(np.hypot(dsm.nx * dsm.res, dsm.ny * dsm.res)),
        120.0,
    )
    theta0 = float(dsm.core_axis_rad)
    angles = [theta0 + k * (math.pi / n_angles) for k in range(n_angles)]
    off_fracs = [0.0] if legs_per_angle == 1 else np.linspace(-0.42, 0.42, legs_per_angle).tolist()

    def _safe_ray_extent(p0: np.ndarray, direction: np.ndarray, max_dist: float, margin_req: float) -> float:
        if max_dist <= 1e-6:
            return 0.0
        n_steps = max(41, int(math.ceil(max_dist / max(dsm.res, 1.0))) + 1)
        dists = np.linspace(0.0, max_dist, min(n_steps, 401))
        px = p0[0] + dists * direction[0]
        py = p0[1] + dists * direction[1]
        cd = dsm.core_distance(px, py)
        bad = np.flatnonzero(cd < margin_req)
        if len(bad) == 0:
            return float(max_dist)
        idx = int(bad[0])
        if idx == 0:
            return 0.0
        return float(dists[idx - 1])

    def _reparam_arc_length(xs_in: np.ndarray, ys_in: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray, float]:
        ds = np.hypot(np.diff(xs_in), np.diff(ys_in))
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        total = float(cum[-1])
        if total < 1e-6:
            return np.full(n_out, xs_in[0], dtype=np.float64), np.full(n_out, ys_in[0], dtype=np.float64), 0.0
        s_uni = np.linspace(0.0, total, n_out)
        return np.interp(s_uni, cum, xs_in), np.interp(s_uni, cum, ys_in), total

    def _build_xy_for_fill(fill_frac: float) -> tuple[np.ndarray, np.ndarray, float]:
        # Straight legs stop slightly short of fill_frac of the true core boundary so wide U-turn
        # & Bezier arcs reach ~fill_frac organically while clamping strictly inside eff_margin.
        leg_fill = fill_frac * 0.80
        legs: list[tuple[np.ndarray, np.ndarray]] = []
        for k, theta in enumerate(angles):
            u_vec = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
            v_vec = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
            if legs_per_angle % 2 == 0:
                k_fracs = off_fracs
                start_sign = 1.0
            else:
                k_fracs = off_fracs if (k % 2 == 0) else list(reversed(off_fracs))
                start_sign = 1.0 if (k % 2 == 0) else -1.0

            perp_pos = min(
                _safe_ray_extent(center, v_vec, max_search, 1.0) * fill_frac,
                _safe_ray_extent(center, v_vec, max_search, eff_margin) * 0.92,
            )
            perp_neg = min(
                _safe_ray_extent(center, -v_vec, max_search, 1.0) * fill_frac,
                _safe_ray_extent(center, -v_vec, max_search, eff_margin) * 0.92,
            )
            safe_half_w = min(perp_pos, perp_neg)

            for j, frac in enumerate(k_fracs):
                sign = start_sign if (j % 2 == 0) else -start_sign
                off_dist = abs(frac) * safe_half_w
                off_dir = v_vec if frac >= 0.0 else -v_vec
                if off_dist > 1e-3:
                    safe_off = _safe_ray_extent(center, off_dir, off_dist, eff_margin)
                else:
                    safe_off = 0.0
                p_mid = center + safe_off * off_dir

                full_pos = _safe_ray_extent(p_mid, u_vec, max_search, 1.0)
                full_neg = _safe_ray_extent(p_mid, -u_vec, max_search, 1.0)
                safe_pos = _safe_ray_extent(p_mid, u_vec, max_search, eff_margin)
                safe_neg = _safe_ray_extent(p_mid, -u_vec, max_search, eff_margin)
                ext_pos = max(min(full_pos * leg_fill, safe_pos * 0.88), min(safe_pos, 10.0))
                ext_neg = max(min(full_neg * leg_fill, safe_neg * 0.88), min(safe_neg, 10.0))

                p_neg = p_mid - ext_neg * u_vec
                p_pos = p_mid + ext_pos * u_vec
                a_pt, b_pt = (p_neg, p_pos) if sign > 0.0 else (p_pos, p_neg)
                legs.append((a_pt, b_pt))

        wps: list[np.ndarray] = []
        for idx, (a_pt, b_pt) in enumerate(legs):
            for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
                wps.append(a_pt + frac * (b_pt - a_pt))
            if idx + 1 < len(legs):
                a_next, b_next = legs[idx + 1]
                t0 = b_pt - a_pt
                t0_len = float(np.linalg.norm(t0))
                t0 = t0 / max(t0_len, 1e-6)
                t1 = b_next - a_next
                t1 = t1 / max(float(np.linalg.norm(t1)), 1e-6)
                chord_vec = a_next - b_pt
                chord = float(np.linalg.norm(chord_vec))
                if float(np.dot(t0, t1)) < -0.90 and chord > 1e-3:
                    # Smooth C1 semicircular / elliptical intra-angle U-turn
                    n_perp = chord_vec / chord
                    mid = 0.5 * (b_pt + a_next)
                    r_nom = min(max(0.36 * chord, 18.0), 0.21 * max(t0_len, 40.0))
                    r_safe = _safe_ray_extent(mid, t0, r_nom, eff_margin)
                    r_bulge = min(r_nom, max(6.0, r_safe * 0.92))
                    for phi in (0.20 * math.pi, 0.40 * math.pi, 0.60 * math.pi, 0.80 * math.pi):
                        wps.append(mid + r_bulge * math.sin(phi) * t0 - (0.5 * chord) * math.cos(phi) * n_perp)
                else:
                    # Smooth C1 cubic Bezier inter-angle sweep turn
                    h_nom = min(max(0.38 * chord, 20.0), 0.25 * max(t0_len, 40.0))
                    h0 = min(h_nom, max(6.0, _safe_ray_extent(b_pt, t0, h_nom, eff_margin) * 0.90))
                    h1 = min(h_nom, max(6.0, _safe_ray_extent(a_next, -t1, h_nom, eff_margin) * 0.90))
                    p0, p1, p2, p3 = b_pt, b_pt + h0 * t0, a_next - h1 * t1, a_next
                    for uu in (0.20, 0.40, 0.60, 0.80):
                        om = 1.0 - uu
                        pt = (
                            (om ** 3) * p0
                            + 3.0 * (om ** 2) * uu * p1
                            + 3.0 * om * (uu ** 2) * p2
                            + (uu ** 3) * p3
                        )
                        wps.append(pt)

        # Deduplicate near-identical consecutive waypoints before spline fit.
        dedup = [wps[0]]
        for pt in wps[1:]:
            if float(np.linalg.norm(pt - dedup[-1])) > 1e-2:
                dedup.append(pt)
        wp_arr = np.asarray(dedup, dtype=np.float64)
        ds_wp = np.hypot(np.diff(wp_arr[:, 0]), np.diff(wp_arr[:, 1]))
        u_wp = np.concatenate([[0.0], np.cumsum(ds_wp)])
        cs_x = CubicSpline(u_wp, wp_arr[:, 0])
        cs_y = CubicSpline(u_wp, wp_arr[:, 1])

        n_dense = max(4000, n_frames * 4)
        u_dense = np.linspace(0.0, u_wp[-1], n_dense)
        x_dense = cs_x(u_dense)
        y_dense = cs_y(u_dense)
        x_uni, y_uni, _ = _reparam_arc_length(x_dense, y_dense, n_frames)

        # Gentle curvature smoothing with linear tangent extrapolation at both ends to prevent end-stalling.
        sigma_f = max(1.0, 0.35 * fps)
        pad = min(n_frames - 1, max(4, int(round(3.0 * sigma_f))))
        if pad >= 2 and n_frames > 4:
            dx0, dy0 = x_uni[1] - x_uni[0], y_uni[1] - y_uni[0]
            dx1, dy1 = x_uni[-1] - x_uni[-2], y_uni[-1] - y_uni[-2]
            pre_idx = np.arange(-pad, 0, dtype=np.float64)
            post_idx = np.arange(1, pad + 1, dtype=np.float64)
            x_pad = np.concatenate([x_uni[0] + pre_idx * dx0, x_uni, x_uni[-1] + post_idx * dx1])
            y_pad = np.concatenate([y_uni[0] + pre_idx * dy0, y_uni, y_uni[-1] + post_idx * dy1])
            x_sm = ndimage.gaussian_filter1d(x_pad, sigma=sigma_f, mode="nearest")[pad:-pad]
            y_sm = ndimage.gaussian_filter1d(y_pad, sigma=sigma_f, mode="nearest")[pad:-pad]
        else:
            x_sm, y_sm = x_uni, y_uni

        # Final uniform arc-length reparameterization for steady realistic horizontal speed.
        return _reparam_arc_length(x_sm, y_sm, n_frames)

    # Expand organically to fill ~68-78% of the site's actual dense core, shrinking gently only if needed
    # so every spline point maintains generous clearance inside core_mask.
    fill = float(np.clip(core_fill, 0.35, 0.90))
    x, y, total_len = _build_xy_for_fill(fill)
    min_req = eff_margin * 0.85
    min_margin = float(dsm.core_distance(x, y).min())
    for _ in range(25):
        if min_margin >= min_req or fill <= 0.35:
            break
        fill *= 0.93
        x, y, total_len = _build_xy_for_fill(fill)
        min_margin = float(dsm.core_distance(x, y).min())

    span_x = float(x.max() - x.min())
    span_y = float(y.max() - y.min())
    core_diam = max(2.0 * dsm.core_radius_m, 1.0)
    print(
        f"Crosshatch core fit: center=({cx:.1f},{cy:.1f}), angles={n_angles}x{legs_per_angle}, "
        f"fill={fill:.2f}, span={span_x:.0f}x{span_y:.0f}m ({0.5 * (span_x + span_y) / core_diam * 100:.0f}% of {core_diam:.0f}m core), "
        f"len={total_len:.0f}m, v_horiz={total_len / max(duration_s, 1e-6):.1f}m/s, "
        f"min_core_margin={min_margin:.1f}m",
        flush=True,
    )

    # Periodic Low <-> Med <-> High AGL cycling (deliberately out of phase with n_angles heading laps).
    agl_target = 0.5 * (alt_low_m + alt_high_m) + 0.5 * (alt_high_m - alt_low_m) * np.cos(
        2.0 * np.pi * alt_cycles * s
    )
    ground_z = dsm.elevation(x, y)
    canopy_z = dsm.canopy(x, y)
    z_raw = np.maximum(ground_z + agl_target, canopy_z + min_agl_m + 0.8)
    z = ndimage.gaussian_filter1d(z_raw, sigma=max(1.0, 1.0 * fps), mode="nearest")
    z = np.maximum(z, canopy_z + min_agl_m - 0.5)
    z = ndimage.gaussian_filter1d(z, sigma=max(1.0, 0.35 * fps), mode="nearest")
    z = np.maximum(z, canopy_z + min_agl_m)

    # Kinematics & physically banked attitude.
    dt_step = 1.0 / fps
    vx = np.gradient(x, dt_step)
    vy = np.gradient(y, dt_step)
    vz = np.gradient(z, dt_step)
    v_horiz = np.hypot(vx, vy)
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)

    # Compass yaw = atan2(vx, vy) (0=North/+Y, +pi/2=East/+X) + gentle inward look-bias on outer turns.
    yaw_tangent = np.unwrap(np.arctan2(vx, vy))
    yaw_rate = np.gradient(yaw_tangent, dt_step)
    yaw_to_center = np.arctan2(cx - x, cy - y)
    diff = (yaw_to_center - yaw_tangent + np.pi) % (2.0 * np.pi) - np.pi
    r_max = max(float(np.hypot(x - cx, y - cy).max()), 1.0)
    r_frac = np.clip(np.hypot(x - cx, y - cy) / r_max, 0.0, 1.0)
    yaw_offset = ndimage.gaussian_filter1d(
        inward_bias * (r_frac ** 1.4) * diff,
        sigma=max(1.0, 0.6 * fps),
        mode="nearest",
    )
    yaw = yaw_tangent + yaw_offset

    # Coordinated turn bank angle: roll = atan(v * omega / g), clipped to +/- max_bank_deg.
    a_lat = v_horiz * yaw_rate
    roll_raw = np.clip(np.arctan2(a_lat, 9.81), -math.radians(max_bank_deg), math.radians(max_bank_deg))
    roll = ndimage.gaussian_filter1d(roll_raw, sigma=max(1.0, 0.4 * fps), mode="nearest")

    # Altitude-adaptive pitch: shallower at Low AGL for close-up 3D relief, steeper at High AGL for overview.
    agl = z - ground_z
    alt_norm = np.clip((agl - alt_low_m) / max(alt_high_m - alt_low_m, 1.0), 0.0, 1.0)
    pitch_deg_arr = pitch_low_deg + (pitch_high_deg - pitch_low_deg) * alt_norm
    pitch = np.radians(np.clip(pitch_deg_arr, -55.0, -15.0))

    return {
        "t": t_rel,
        "x": x,
        "y": y,
        "z": z,
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "agl": agl,
        "speed": speed,
    }


def build_novel_figure8_trajectory(
    dsm: LocalDSM,
    duration_s: float,
    fps: int,
    alt_high_m: float = 55.0,
    alt_low_m: float = 21.0,
    alt_end_m: float = 45.0,
    min_agl_m: float = 18.0,
    pitch_deg: float = -32.0,
    inward_bias: float = 0.24,
    max_bank_deg: float = 20.0,
    edge_margin_m: float = 22.0,
    center_xy: tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Generate a smooth, physically banked descending swooping figure-8 inside dense mesh core."""
    n_frames = int(round(duration_s * fps))
    t_rel = np.arange(n_frames, dtype=np.float64) / fps
    s = t_rel / duration_s  # [0, 1)
    u = 2.0 * np.pi * s

    if center_xy is not None:
        cx, cy = float(center_xy[0]), float(center_xy[1])
    else:
        cx, cy = float(dsm.core_center[0]), float(dsm.core_center[1])
    theta = dsm.core_axis_rad
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    # Start from generous semi-axes aligned with core major/minor axes, then shrink if needed
    # so EVERY point on the figure-8 keeps >= edge_margin_m inside core_mask.
    rx = min(max(dsm.core_radius_m * 0.85, 55.0), dsm.core_major_m * 0.36, 130.0)
    ry = min(max(dsm.core_radius_m * 0.50, 35.0), dsm.core_minor_m * 0.28, 72.0)

    def eval_xy(rx_val: float, ry_val: float, u_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xl = rx_val * np.sin(u_val)
        yl = ry_val * np.sin(2.0 * u_val)
        xw = cx + xl * cos_t - yl * sin_t
        yw = cy + xl * sin_t + yl * cos_t
        return xw, yw

    for _ in range(40):
        tx, ty = eval_xy(rx, ry, u)
        min_margin = float(dsm.core_distance(tx, ty).min())
        if min_margin >= edge_margin_m or (rx <= 40.0 and ry <= 25.0):
            break
        rx *= 0.94
        ry *= 0.94

    x, y = eval_xy(rx, ry, u)
    min_margin = float(dsm.core_distance(x, y).min())
    print(
        f"Figure-8 core fit: center=({cx:.1f},{cy:.1f}), rx={rx:.1f}m, ry={ry:.1f}m, "
        f"axis={math.degrees(theta):.1f}deg, min_core_margin={min_margin:.1f}m",
        flush=True,
    )

    # Descending swoop: starts at alt_high_m, dips smoothly to alt_low_m at s=0.50, rises to alt_end_m at s=1.0.
    # Use smooth piecewise-cosine profile matching C1 continuity at s=0.5.
    agl_target = np.empty_like(s)
    first = s <= 0.5
    agl_target[first] = alt_low_m + (alt_high_m - alt_low_m) * 0.5 * (1.0 + np.cos(np.pi * (s[first] / 0.5)))
    agl_target[~first] = alt_low_m + (alt_end_m - alt_low_m) * 0.5 * (1.0 - np.cos(np.pi * ((s[~first] - 0.5) / 0.5)))

    ground_z = dsm.elevation(x, y)
    canopy_z = dsm.canopy(x, y)
    z_raw = np.maximum(ground_z + agl_target, canopy_z + min_agl_m + 0.8)
    z = ndimage.gaussian_filter1d(z_raw, sigma=max(1.0, 1.0 * fps), mode="nearest")
    z = np.maximum(z, canopy_z + min_agl_m - 0.5)
    z = ndimage.gaussian_filter1d(z, sigma=max(1.0, 0.35 * fps), mode="nearest")

    # Kinematics & physically banked attitude.
    dt_step = 1.0 / fps
    vx = np.gradient(x, dt_step)
    vy = np.gradient(y, dt_step)
    vz = np.gradient(z, dt_step)
    v_horiz = np.hypot(vx, vy)
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)

    # Compass yaw = atan2(vx, vy) (0=North/+Y, +pi/2=East/+X).
    yaw_tangent = np.unwrap(np.arctan2(vx, vy))
    yaw_rate = np.gradient(yaw_tangent, dt_step)  # rad/s, >0 means turning right (CW)

    # Gentle inward look-bias toward dense core center so lobes frame the 3D scene instead of edges.
    yaw_to_center = np.arctan2(cx - x, cy - y)
    # Shortest signed angular difference from tangent to center-bearing.
    diff = (yaw_to_center - yaw_tangent + np.pi) % (2.0 * np.pi) - np.pi
    # Weight inward bias slightly more when further from center (smoothly vanishes at center crossing).
    r_frac = np.clip(np.hypot(x - cx, y - cy) / max(rx, 1.0), 0.0, 1.0)
    yaw_offset = ndimage.gaussian_filter1d(inward_bias * (r_frac ** 1.2) * diff, sigma=0.6 * fps, mode="nearest")
    yaw = yaw_tangent + yaw_offset

    # Coordinated turn bank angle: roll = atan(v * omega / g), clipped to +/- max_bank_deg.
    a_lat = v_horiz * yaw_rate
    roll_raw = np.clip(np.arctan2(a_lat, 9.81), -math.radians(max_bank_deg), math.radians(max_bank_deg))
    roll = ndimage.gaussian_filter1d(roll_raw, sigma=0.35 * fps, mode="nearest")

    # Pitch gently tracks altitude (slightly steeper at high altitude, slightly more forward-sweeping at low swoop).
    agl = z - ground_z
    alt_norm = np.clip((agl - alt_low_m) / max(alt_high_m - alt_low_m, 1.0), 0.0, 1.0)
    pitch_deg_arr = (pitch_deg + 4.0) - 8.0 * alt_norm  # e.g. -28 deg at low swoop -> -36 deg at high
    pitch = np.radians(np.clip(pitch_deg_arr, -45.0, -20.0))

    return {
        "t": t_rel,
        "x": x,
        "y": y,
        "z": z,
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "agl": agl,
        "speed": speed,
    }


def build_novel_orbit_trajectory(
    dsm: LocalDSM,
    duration_s: float,
    fps: int,
    alt_high_m: float = 55.0,
    alt_low_m: float = 28.0,
    min_agl_m: float = 18.0,
    pitch_deg: float = -34.0,
    radius_scale: float = 0.65,
) -> dict[str, np.ndarray]:
    """Optional reusable smooth descending orbit around dense core center."""
    n_frames = int(round(duration_s * fps))
    t_rel = np.arange(n_frames, dtype=np.float64) / fps
    s = t_rel / duration_s
    u = 2.0 * np.pi * s
    cx, cy = float(dsm.core_center[0]), float(dsm.core_center[1])
    radius = min(max(dsm.core_radius_m * radius_scale, 35.0), 115.0)
    x = cx + radius * np.cos(u)
    y = cy + radius * np.sin(u)
    agl_target = alt_low_m + (alt_high_m - alt_low_m) * 0.5 * (1.0 + np.cos(2.0 * np.pi * s))
    ground_z = dsm.elevation(x, y)
    canopy_z = dsm.canopy(x, y)
    z = ndimage.gaussian_filter1d(np.maximum(ground_z + agl_target, canopy_z + min_agl_m), sigma=1.0 * fps, mode="nearest")
    dt_step = 1.0 / fps
    vx, vy, vz = np.gradient(x, dt_step), np.gradient(y, dt_step), np.gradient(z, dt_step)
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)
    yaw = np.unwrap(np.arctan2(cx - x, cy - y))
    roll = np.zeros_like(t_rel)
    pitch = np.full_like(t_rel, math.radians(pitch_deg))
    return {"t": t_rel, "x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw, "agl": z - ground_z, "speed": speed}


def build_custom_waypoints_trajectory(
    waypoints: list[dict[str, float]],
    dsm: LocalDSM,
    duration_s: float,
    fps: int,
    min_agl_m: float = 17.0,
) -> dict[str, np.ndarray]:
    """Reusable Catmull-Rom / cubic spline over custom local-coord waypoints."""
    from scipy.interpolate import CubicSpline

    if len(waypoints) < 2:
        raise ValueError("custom_waypoints requires at least 2 waypoints")
    n_frames = int(round(duration_s * fps))
    t_rel = np.arange(n_frames, dtype=np.float64) / fps
    ts = np.array([float(wp.get("t", i * duration_s / (len(waypoints) - 1))) for i, wp in enumerate(waypoints)])
    xs = np.array([float(wp["x"]) for wp in waypoints])
    ys = np.array([float(wp["y"]) for wp in waypoints])
    zs = np.array([float(wp["z"]) if "z" in wp else float(dsm.elevation(wp["x"], wp["y"])) + float(wp.get("agl", 40.0)) for wp in waypoints])
    x = CubicSpline(ts, xs)(t_rel)
    y = CubicSpline(ts, ys)(t_rel)
    z = CubicSpline(ts, zs)(t_rel)
    canopy_z = dsm.canopy(x, y)
    z = np.maximum(z, canopy_z + min_agl_m)
    dt_step = 1.0 / fps
    vx, vy, vz = np.gradient(x, dt_step), np.gradient(y, dt_step), np.gradient(z, dt_step)
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)
    if all("yaw_deg" in wp for wp in waypoints):
        yaw = CubicSpline(ts, np.unwrap(np.radians([float(wp["yaw_deg"]) for wp in waypoints])))(t_rel)
    else:
        yaw = np.unwrap(np.arctan2(vx, vy))
    if all("pitch_deg" in wp for wp in waypoints):
        pitch = CubicSpline(ts, np.radians([float(wp["pitch_deg"]) for wp in waypoints]))(t_rel)
    else:
        pitch = np.full_like(t_rel, math.radians(-30.0))
    if all("roll_deg" in wp for wp in waypoints):
        roll = CubicSpline(ts, np.radians([float(wp["roll_deg"]) for wp in waypoints]))(t_rel)
    else:
        roll = np.clip(np.arctan2(np.hypot(vx, vy) * np.gradient(yaw, dt_step), 9.81), -math.radians(20.0), math.radians(20.0))
    ground_z = dsm.elevation(x, y)
    return {"t": t_rel, "x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw, "agl": z - ground_z, "speed": speed}


# ---------------------------------------------------------------------------
# Crisp Subtle Telemetry HUD
# ---------------------------------------------------------------------------
class TelemetryHUD:
    def __init__(self, height: int):
        scale = max(0.75, height / 720.0)
        font_sz = int(round(14 * scale))
        self.pad_x = int(round(12 * scale))
        self.pad_y = int(round(7 * scale))
        self.margin = int(round(16 * scale))
        self.radius = int(round(7 * scale))
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if Path(font_path).exists():
            self.font = ImageFont.truetype(font_path, font_sz)
            self.font_bold = ImageFont.truetype(bold_path, font_sz) if Path(bold_path).exists() else self.font
        else:
            self.font = self.font_bold = ImageFont.load_default()

    def draw(self, bgr: np.ndarray, site_label: str, clip_label: str, agl_m: float, speed_mps: float, pitch_deg: float, t_s: float) -> np.ndarray:
        h, w = bgr.shape[:2]
        mins = int(t_s // 60)
        secs = t_s - mins * 60
        prefix = f"{site_label} · {clip_label}"
        metrics = f"   |   AGL {agl_m:4.1f}m   ·   {speed_mps:4.1f} m/s   ·   Pitch {pitch_deg:+5.1f}°   ·   {mins:02d}:{secs:04.1f}"

        # Measure text quickly.
        b1 = self.font_bold.getbbox(prefix)
        b2 = self.font.getbbox(metrics)
        tw = (b1[2] - b1[0]) + (b2[2] - b2[0])
        th = max(b1[3] - b1[1], b2[3] - b2[1])
        box_w = min(w - 2 * self.margin, tw + 2 * self.pad_x + 4)
        box_h = th + 2 * self.pad_y + 2
        x0 = self.margin
        y0 = h - self.margin - box_h

        # Composite onto only the small bottom-left ROI for blazing speed.
        roi_rgb = bgr[y0 : y0 + box_h, x0 : x0 + box_w, ::-1]
        base = Image.fromarray(roi_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rounded_rectangle(
            [0, 0, box_w - 1, box_h - 1],
            radius=self.radius,
            fill=(14, 21, 29, 178),
            outline=(140, 175, 210, 95),
            width=1,
        )
        tx = self.pad_x
        ty = self.pad_y - b1[1]
        draw.text((tx, ty), prefix, font=self.font_bold, fill=(235, 245, 255, 248))
        draw.text((tx + (b1[2] - b1[0]), self.pad_y - b2[1]), metrics, font=self.font, fill=(195, 216, 236, 235))
        comp = Image.alpha_composite(base, overlay).convert("RGB")
        bgr[y0 : y0 + box_h, x0 : x0 + box_w] = np.asarray(comp)[:, :, ::-1]
        return bgr

    def draw_badge(
        self,
        bgr: np.ndarray,
        label: str,
        x0: int | None = None,
        y0: int | None = None,
        accent_rgb: tuple[int, int, int] = (124, 197, 255),
    ) -> np.ndarray:
        """Draw a crisp top-corner pill badge (used for side-by-side panel headers)."""
        h, w = bgr.shape[:2]
        bb = self.font_bold.getbbox(label)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        dot_r = max(3, int(round(4 * max(0.75, h / 720.0))))
        dot_gap = dot_r * 2 + 8
        box_w = min(w - 2 * self.margin, tw + dot_gap + 2 * self.pad_x + 2)
        box_h = th + 2 * self.pad_y + 2
        px0 = self.margin if x0 is None else x0
        py0 = self.margin if y0 is None else y0
        if px0 + box_w > w or py0 + box_h > h:
            return bgr

        roi_rgb = bgr[py0 : py0 + box_h, px0 : px0 + box_w, ::-1]
        base = Image.fromarray(roi_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.rounded_rectangle(
            [0, 0, box_w - 1, box_h - 1],
            radius=self.radius,
            fill=(14, 21, 29, 192),
            outline=(*accent_rgb, 150),
            width=1,
        )
        cy = box_h // 2
        cx = self.pad_x + dot_r
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(*accent_rgb, 245))
        draw.text((self.pad_x + dot_gap, self.pad_y - bb[1]), label, font=self.font_bold, fill=(240, 247, 255, 250))
        comp = Image.alpha_composite(base, overlay).convert("RGB")
        bgr[py0 : py0 + box_h, px0 : px0 + box_w] = np.asarray(comp)[:, :, ::-1]
        return bgr


class RawVideoSegmentReader:
    """Sequential frame-exact reader for a contiguous raw drone video segment.

    When `brown_cam` and `K_synth` are provided, undistorts each decoded frame using a
    precomputed `cv2.initUndistortRectifyMap` / `cv2.remap` LUT into the exact pinhole
    `K_synth` used by `MeshRenderer` (removing both principal-point shift and Brown lens
    distortion so side-by-side panels align to sub-pixel accuracy).
    """

    def __init__(
        self,
        video_path: Path,
        start_s: float,
        *,
        brown_cam: dict[str, Any] | None = None,
        K_synth: np.ndarray | None = None,
    ):
        self.path = video_path
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open raw GT video: {video_path}")
        self.src_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 60.0)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.start_s = float(start_s)
        self.start_frame = max(0, int(round(self.start_s * self.src_fps)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self.next_frame_idx = self.start_frame
        self._last_bgr: np.ndarray | None = None
        self.brown_cam = brown_cam
        self.K_synth = np.asarray(K_synth, dtype=np.float64) if K_synth is not None else None
        self._remap_key: tuple[int, int, int, int] | None = None
        self._remap_maps: tuple[np.ndarray, np.ndarray] | None = None
        self._remap_at_native: bool = False

    def _undistort_and_resize(self, bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        src_h, src_w = bgr.shape[:2]
        if self.brown_cam is not None and self.K_synth is not None:
            key = (src_w, src_h, target_w, target_h)
            if self._remap_key != key:
                # Undistort at native resolution before INTER_AREA downscale when shrinking
                # so anti-aliasing & sub-pixel center match OpenSfM undistort exactly.
                if src_w >= target_w and src_h >= target_h and (src_w != target_w or src_h != target_h):
                    sx = src_w / float(target_w)
                    sy = src_h / float(target_h)
                    K_native = np.array(
                        [
                            [self.K_synth[0, 0] * sx, 0.0, self.K_synth[0, 2] * sx],
                            [0.0, self.K_synth[1, 1] * sy, self.K_synth[1, 2] * sy],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float64,
                    )
                    self._remap_maps = build_brown_to_pinhole_undistort_maps(
                        self.brown_cam, K_native, src_w, src_h, src_size=(src_w, src_h)
                    )
                    self._remap_at_native = True
                else:
                    self._remap_maps = build_brown_to_pinhole_undistort_maps(
                        self.brown_cam, self.K_synth, target_w, target_h, src_size=(src_w, src_h)
                    )
                    self._remap_at_native = False
                self._remap_key = key

            assert self._remap_maps is not None
            m1, m2 = self._remap_maps
            bgr = cv2.remap(bgr, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            if self._remap_at_native and (bgr.shape[1] != target_w or bgr.shape[0] != target_h):
                bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return bgr

        if src_w != target_w or src_h != target_h:
            bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return bgr

    def read_at_offset(self, dt_s: float, target_w: int, target_h: int) -> np.ndarray:
        target_idx = int(round((self.start_s + dt_s) * self.src_fps))
        if self.total_frames > 0:
            target_idx = min(target_idx, self.total_frames - 1)
        if target_idx < self.next_frame_idx and self._last_bgr is not None:
            bgr = self._last_bgr
        else:
            # Skip intermediate frames via cheap grab(), then decode target frame once.
            while self.next_frame_idx < target_idx:
                if not self.cap.grab():
                    break
                self.next_frame_idx += 1
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.next_frame_idx += 1
                self._last_bgr = frame
                bgr = frame
            elif self._last_bgr is not None:
                bgr = self._last_bgr
            else:
                return np.zeros((target_h, target_w, 3), dtype=np.uint8)
        return self._undistort_and_resize(bgr, target_w, target_h)

    def close(self) -> None:
        self.cap.release()


# ---------------------------------------------------------------------------
# Clip Encoding + Contact Sheet Generation
# ---------------------------------------------------------------------------
def render_clip(
    renderer: MeshRenderer,
    traj: dict[str, np.ndarray],
    K: np.ndarray,
    width: int,
    height: int,
    fps: int,
    mp4_path: Path,
    poster_path: Path,
    site_label: str,
    clip_label: str,
    hud: TelemetryHUD,
    gt_video_path: Path | None = None,
    gt_start_s: float | None = None,
    brown_cam: dict[str, Any] | None = None,
    sample_indices_override: list[int] | None = None,
    poster_idx_override: int | None = None,
) -> dict[str, Any]:
    n_frames = len(traj["t"])
    R_c2w = camera_rotations(traj["roll"], traj["pitch"], traj["yaw"])
    positions = np.column_stack((traj["x"], traj["y"], traj["z"]))

    side_by_side = gt_video_path is not None and gt_start_s is not None
    out_w = width * 2 if side_by_side else width
    out_h = height
    raw_reader = (
        RawVideoSegmentReader(gt_video_path, float(gt_start_s), brown_cam=brown_cam, K_synth=K)
        if side_by_side
        else None
    )
    panel_hud = TelemetryHUD(out_h) if side_by_side else hud

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = mp4_path.with_suffix(".tmp.mp4")
    encoder = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{out_w}x{out_h}", "-framerate", str(fps), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
    ]
    proc = subprocess.Popen(encoder, stdin=subprocess.PIPE)
    coverages = np.empty(n_frames, dtype=np.float32)
    if sample_indices_override:
        sample_indices = {int(np.clip(idx, 0, n_frames - 1)) for idx in sample_indices_override}
    else:
        sample_indices = {int(round(n_frames * 0.16)), int(round(n_frames * 0.50)), int(round(n_frames * 0.84))}
    if poster_idx_override is not None:
        poster_idx = int(np.clip(poster_idx_override, 0, n_frames - 1))
    else:
        poster_idx = int(round(n_frames * 0.48))
    sampled_frames: dict[int, np.ndarray] = {}

    t0 = time.monotonic()
    try:
        assert proc.stdin is not None
        for i in range(n_frames):
            R_w2c = R_c2w[i].T
            bgr_syn, cov = renderer.render(R_w2c, positions[i], K, width, height)
            coverages[i] = cov
            if side_by_side and raw_reader is not None:
                bgr_raw = raw_reader.read_at_offset(float(traj["t"][i]), width, height)
                panel_hud.draw_badge(
                    bgr_raw,
                    f"ORIGINAL DRONE VIDEO · {gt_video_path.name}",
                    accent_rgb=(255, 196, 92),
                )
                panel_hud.draw_badge(
                    bgr_syn,
                    "SYNTHETIC 3D MESH · REPAIRED ODM v2",
                    accent_rgb=(110, 200, 255),
                )
                bgr = np.hstack([bgr_raw, bgr_syn])
                # Subtle 2px vertical center divider.
                bgr[:, width - 1 : width + 1] = (34, 46, 60)
                panel_hud.draw(
                    bgr,
                    site_label=site_label,
                    clip_label=clip_label,
                    agl_m=float(traj["agl"][i]),
                    speed_mps=float(traj["speed"][i]),
                    pitch_deg=float(math.degrees(traj["pitch"][i])),
                    t_s=float(traj["t"][i]),
                )
            else:
                bgr = bgr_syn
                hud.draw(
                    bgr,
                    site_label=site_label,
                    clip_label=clip_label,
                    agl_m=float(traj["agl"][i]),
                    speed_mps=float(traj["speed"][i]),
                    pitch_deg=float(math.degrees(traj["pitch"][i])),
                    t_s=float(traj["t"][i]),
                )
            proc.stdin.write(bgr.tobytes())
            if i == poster_idx:
                cv2.imwrite(str(poster_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if i in sample_indices:
                sampled_frames[i] = bgr.copy()
            if (i + 1) % 150 == 0 or i == n_frames - 1:
                print(
                    f"  [{clip_label}] frame {i + 1}/{n_frames} "
                    f"({(i + 1) / max(time.monotonic() - t0, 1e-3):.1f} fps) "
                    f"cov={cov * 100:.1f}% agl={traj['agl'][i]:.1f}m",
                    flush=True,
                )
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")
    finally:
        if raw_reader is not None:
            raw_reader.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    tmp_mp4.replace(mp4_path)
    # Build 2 Hz compact trajectory track: [t, local_x, local_y, yaw_rad, agl_m].
    track_step = max(1, int(round(fps / 2.0)))
    idxs = list(range(0, n_frames, track_step))
    if idxs[-1] != n_frames - 1:
        idxs.append(n_frames - 1)
    track = [
        [
            round(float(traj["t"][i]), 2),
            round(float(traj["x"][i]), 2),
            round(float(traj["y"][i]), 2),
            round(float(((traj["yaw"][i] + np.pi) % (2.0 * np.pi)) - np.pi), 4),
            round(float(traj["agl"][i]), 1),
        ]
        for i in idxs
    ]
    return {
        "bytes": int(mp4_path.stat().st_size),
        "frames": n_frames,
        "duration_s": round(n_frames / fps, 2),
        "agl_min_m": round(float(traj["agl"].min()), 1),
        "agl_mean_m": round(float(traj["agl"].mean()), 1),
        "agl_max_m": round(float(traj["agl"].max()), 1),
        "speed_mean_mps": round(float(traj["speed"].mean()), 1),
        "pitch_mean_deg": round(float(np.degrees(traj["pitch"]).mean()), 1),
        "mesh_coverage_pct": round(float(coverages.mean() * 100.0), 1),
        "mesh_coverage_min_pct": round(float(coverages.min() * 100.0), 1),
        "track_hz": 2.0,
        "track": track,
        "samples": [sampled_frames[k] for k in sorted(sampled_frames.keys())],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def save_contact_sheet(
    rows_data: list[tuple[str, list[np.ndarray]]],
    out_path: Path,
    site_label: str,
    tile_w: int = 640,
    tile_h: int = 360,
) -> None:
    if not rows_data:
        return
    n_rows = len(rows_data)
    n_cols = max(len(imgs) for _, imgs in rows_data)
    header_h = 48
    row_lbl_h = 30
    pad = 10
    W = n_cols * tile_w + (n_cols + 1) * pad
    H = header_h + n_rows * (row_lbl_h + tile_h + pad) + pad
    sheet = np.full((H, W, 3), (20, 27, 36), dtype=np.uint8)
    for r, (_, imgs) in enumerate(rows_data):
        y_top = header_h + r * (row_lbl_h + tile_h + pad)
        for c, img in enumerate(imgs):
            x_left = pad + c * (tile_w + pad)
            ih, iw = img.shape[:2]
            scale = min(tile_w / iw, tile_h / ih)
            nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            ox = (tile_w - nw) // 2
            oy = (tile_h - nh) // 2
            sheet[y_top + row_lbl_h + oy : y_top + row_lbl_h + oy + nh, x_left + ox : x_left + ox + nw] = resized

    im = Image.fromarray(sheet[:, :, ::-1])
    draw = ImageDraw.Draw(im)
    font_bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font_reg_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title_font = ImageFont.truetype(font_bold_path, 22) if Path(font_bold_path).exists() else ImageFont.load_default()
    row_font = ImageFont.truetype(font_reg_path, 16) if Path(font_reg_path).exists() else ImageFont.load_default()
    draw.text(
        (pad + 4, 12),
        f"{site_label}  —  Synthetic Flights Visual Verification ({n_rows} clips × {n_cols} samples)",
        font=title_font,
        fill=(235, 242, 250),
    )
    for r, (label, _) in enumerate(rows_data):
        y_top = header_h + r * (row_lbl_h + tile_h + pad)
        draw.text((pad + 4, y_top + 6), label, font=row_font, fill=(185, 218, 248))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(str(out_path))
    print(f"Saved contact sheet: {out_path} ({W}x{H})", flush=True)


# ---------------------------------------------------------------------------
# Main Worker Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Synthetic flight GPU render worker")
    p.add_argument("--job-json", type=Path, required=True)
    args = p.parse_args()

    job = json.loads(args.job_json.read_text())
    site = job["site"]
    site_label = job["site_label"]
    odm_dir = Path(job["odm_dir"])
    output_dir = Path(job["output_dir"])
    cache_dir = Path(job["cache_dir"])
    catalog_out = Path(job["catalog_out"])
    video_url_prefix = job["video_url_prefix"].rstrip("/")
    contact_sheet = Path(job["contact_sheet"]) if job.get("contact_sheet") else None
    width = int(job["width"])
    height = int(job["height"])
    fps = int(job["fps"])

    origin, crs = parse_geo_origin(odm_dir)
    cam = parse_undistorted_camera(odm_dir)
    brown_cam = parse_brown_camera(odm_dir)
    if brown_cam is not None:
        print(
            f"Loaded refined {brown_cam['projection_type']} camera for raw-video undistortion: "
            f"fx={brown_cam['focal_x']:.5f}, fy={brown_cam['focal_y']:.5f}, "
            f"cx={brown_cam['c_x']:+.5f}, cy={brown_cam['c_y']:+.5f}, "
            f"k1={brown_cam['k1']:+.5f}, k2={brown_cam['k2']:+.5f}",
            flush=True,
        )
    else:
        print("No cameras.json / opensfm/reconstruction.json found; raw video will not be undistorted.", flush=True)
    K = build_intrinsics(cam, width, height)
    hfov_deg = round(math.degrees(2.0 * math.atan((width / 2.0) / K[0, 0])), 1)

    obj_path = odm_dir / "odm_texturing" / "odm_textured_model_geo.obj"
    renderer = MeshRenderer(obj_path, cache_dir)
    dsm = renderer.dsm
    hud = TelemetryHUD(height)

    gt_cache: dict[str, dict[str, np.ndarray]] = {}
    auto_window_cache: dict[tuple[str, float], float] = {}

    def get_gt(path_str: str) -> dict[str, np.ndarray]:
        if path_str not in gt_cache:
            gt_cache[path_str] = load_gt_csv(Path(path_str), origin)
        return gt_cache[path_str]

    only_clips = set(job["only_clips"]) if job.get("only_clips") else None
    sbs_w = int(job.get("sbs_panel_width", 960))
    sbs_h = int(job.get("sbs_panel_height", 540))
    K_sbs = build_intrinsics(cam, sbs_w, sbs_h)

    existing_clips_by_id: dict[str, dict[str, Any]] = {}
    if only_clips and catalog_out.exists():
        try:
            prev = json.loads(catalog_out.read_text())
            for c in prev.get("clips", []):
                if isinstance(c, dict) and c.get("id"):
                    existing_clips_by_id[c["id"]] = c
        except Exception:
            existing_clips_by_id = {}

    clips_catalog = []
    contact_rows: list[tuple[str, list[np.ndarray]]] = []

    for spec in job["clips"]:
        clip_id = spec["id"]
        if only_clips and clip_id not in only_clips:
            if clip_id in existing_clips_by_id:
                clips_catalog.append(existing_clips_by_id[clip_id])
            continue
        mode = spec["mode"]
        duration_s = float(spec.get("duration_s", 30.0))
        min_agl_m = float(spec.get("min_agl_m", 17.0))
        alt_delta_m = float(spec.get("alt_delta_m", 0.0))
        source_window = None
        gt_video_path: Path | None = None
        gt_start_s: float | None = None

        if mode in ("gt_original", "gt_lower"):
            gt_path = spec.get("gt_csv") or job.get("gt_csv")
            if not gt_path:
                raise ValueError(f"Clip {clip_id} ({mode}) requires gt_csv")
            gt = get_gt(gt_path)
            start_spec = spec.get("start_s", "auto")
            if start_spec in (None, "auto"):
                key = (gt_path, duration_s)
                if key not in auto_window_cache:
                    auto_window_cache[key] = select_best_gt_window(gt, dsm, duration_s)
                start_s = auto_window_cache[key]
            else:
                start_s = float(start_spec)
            traj = build_gt_trajectory(
                gt=gt,
                dsm=dsm,
                start_s=start_s,
                duration_s=duration_s,
                fps=fps,
                alt_delta_m=0.0 if mode == "gt_original" else alt_delta_m,
                min_agl_m=min_agl_m,
                smooth_sigma_s=float(spec.get("smooth_sigma_s", 1.0)),
                pitch_bias_deg=float(spec.get("pitch_bias_deg", 0.0)),
            )
            source_window = {
                "start_s": round(start_s, 2),
                "end_s": round(start_s + duration_s, 2),
                "gt_csv": Path(gt_path).name,
            }
            if mode == "gt_original":
                gv = spec.get("gt_video") or job.get("gt_video")
                if gv:
                    gt_video_path = Path(gv)
                    gt_start_s = start_s
                    source_window["gt_video"] = gt_video_path.name
        elif mode == "novel_crosshatch":
            center_xy = spec.get("center_xy")
            if center_xy is None:
                cam_center = parse_camera_core_center(odm_dir, origin)
                if cam_center is not None and float(dsm.core_distance(cam_center[0], cam_center[1])) >= 90.0:
                    center_xy = (float(cam_center[0]), float(cam_center[1]))
            traj = build_novel_crosshatch_trajectory(
                dsm=dsm,
                duration_s=duration_s,
                fps=fps,
                n_angles=int(spec.get("n_angles", 4)),
                legs_per_angle=int(spec.get("legs_per_angle", 2)),
                alt_low_m=float(spec.get("alt_low_m", 22.0)),
                alt_high_m=float(spec.get("alt_high_m", 75.0)),
                alt_cycles=float(spec.get("alt_cycles", 5.0)),
                min_agl_m=min_agl_m,
                pitch_low_deg=float(spec.get("pitch_low_deg", -27.0)),
                pitch_high_deg=float(spec.get("pitch_high_deg", -37.0)),
                inward_bias=float(spec.get("inward_bias", 0.22)),
                max_bank_deg=float(spec.get("max_bank_deg", 18.0)),
                edge_margin_m=float(spec.get("edge_margin_m", 45.0)),
                center_xy=tuple(center_xy) if center_xy is not None else None,
            )
        elif mode == "novel_figure8":
            center_xy = spec.get("center_xy")
            if center_xy is None:
                cam_center = parse_camera_core_center(odm_dir, origin)
                if cam_center is not None and float(dsm.core_distance(cam_center[0], cam_center[1])) >= 90.0:
                    center_xy = (float(cam_center[0]), float(cam_center[1]))
            traj = build_novel_figure8_trajectory(
                dsm=dsm,
                duration_s=duration_s,
                fps=fps,
                alt_high_m=float(spec.get("alt_high_m", 55.0)),
                alt_low_m=float(spec.get("alt_low_m", 21.0)),
                alt_end_m=float(spec.get("alt_end_m", 45.0)),
                min_agl_m=min_agl_m,
                pitch_deg=float(spec.get("pitch_deg", -32.0)),
                inward_bias=float(spec.get("inward_bias", 0.24)),
                max_bank_deg=float(spec.get("max_bank_deg", 20.0)),
                edge_margin_m=float(spec.get("edge_margin_m", 22.0)),
                center_xy=tuple(center_xy) if center_xy is not None else None,
            )
        elif mode == "novel_orbit":
            traj = build_novel_orbit_trajectory(
                dsm=dsm,
                duration_s=duration_s,
                fps=fps,
                alt_high_m=float(spec.get("alt_high_m", 55.0)),
                alt_low_m=float(spec.get("alt_low_m", 28.0)),
                min_agl_m=min_agl_m,
                pitch_deg=float(spec.get("pitch_deg", -34.0)),
            )
        elif mode == "custom_waypoints":
            traj = build_custom_waypoints_trajectory(
                waypoints=spec["waypoints"],
                dsm=dsm,
                duration_s=duration_s,
                fps=fps,
                min_agl_m=min_agl_m,
            )
        else:
            raise ValueError(f"Unsupported clip mode: {mode}")

        mean_agl = float(traj["agl"].mean())
        title = spec.get("title") or f"{clip_id} (~{mean_agl:.0f}m AGL)"
        title = title.replace("{agl}", f"{mean_agl:.0f}")
        hud_label = spec.get("hud_label") or title
        hud_label = hud_label.replace("{agl}", f"{mean_agl:.0f}")

        mp4_path = output_dir / f"{clip_id}.mp4"
        poster_path = output_dir / f"{clip_id}.jpg"
        is_sbs = gt_video_path is not None and gt_start_s is not None
        render_w = sbs_w if is_sbs else width
        render_h = sbs_h if is_sbs else height
        render_K = K_sbs if is_sbs else K
        out_w = render_w * 2 if is_sbs else render_w
        out_h = render_h
        sample_indices_override: list[int] | None = None
        poster_idx_override: int | None = None
        if mode == "novel_crosshatch":
            n_f = len(traj["agl"])
            agl_arr = traj["agl"]
            agl_mid = 0.5 * (float(agl_arr.min()) + float(agl_arr.max()))
            # Pick 3 well-spaced frames landing specifically at Low, Med, and High AGL bands.
            lo_a, lo_b = int(round(n_f * 0.06)), max(1, int(round(n_f * 0.30)))
            md_a, md_b = int(round(n_f * 0.34)), max(1, int(round(n_f * 0.62)))
            hi_a, hi_b = int(round(n_f * 0.62)), max(1, int(round(n_f * 0.92)))
            idx_low = lo_a + int(np.argmin(agl_arr[lo_a:lo_b])) if lo_b > lo_a else int(round(n_f * 0.17))
            idx_med = md_a + int(np.argmin(np.abs(agl_arr[md_a:md_b] - agl_mid))) if md_b > md_a else int(round(n_f * 0.42))
            idx_high = hi_a + int(np.argmax(agl_arr[hi_a:hi_b])) if hi_b > hi_a else int(round(n_f * 0.67))
            sample_indices_override = [idx_low, idx_med, idx_high]
            poster_idx_override = idx_med

        print(f"Rendering clip {site}/{clip_id} ({mode}{', side-by-side' if is_sbs else ''}) -> {mp4_path}", flush=True)
        stats = render_clip(
            renderer=renderer,
            traj=traj,
            K=render_K,
            width=render_w,
            height=render_h,
            fps=fps,
            mp4_path=mp4_path,
            poster_path=poster_path,
            site_label=site_label,
            clip_label=hud_label,
            hud=hud,
            gt_video_path=gt_video_path,
            gt_start_s=gt_start_s,
            brown_cam=brown_cam,
            sample_indices_override=sample_indices_override,
            poster_idx_override=poster_idx_override,
        )
        contact_rows.append((
            f"{clip_id}  |  {title}  |  AGL {stats['agl_min_m']:.0f}-{stats['agl_max_m']:.0f}m "
            f"(mean {stats['agl_mean_m']:.0f}m)  |  mesh cov {stats['mesh_coverage_pct']:.1f}%",
            stats.pop("samples"),
        ))
        entry = {
            "id": clip_id,
            "group": spec.get("group", mode),
            "group_label": spec.get("group_label", mode),
            "title": title,
            "subtitle": spec.get("subtitle", ""),
            "mode": mode,
            "side_by_side": is_sbs,
            "video": f"{video_url_prefix}/{clip_id}.mp4",
            "poster": f"{video_url_prefix}/{clip_id}.jpg",
            "width": out_w,
            "height": out_h,
            "fps": fps,
            "alt_delta_m": alt_delta_m,
            "source_window": source_window,
            **stats,
        }
        clips_catalog.append(entry)

    if contact_sheet is not None:
        save_contact_sheet(contact_rows, contact_sheet, site_label)

    catalog = {
        "schema": "synthetic-flights-v1",
        "site": site,
        "site_label": site_label,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source_mesh": str(obj_path),
        "origin_utm": [round(float(v), 3) for v in origin],
        "crs": crs,
        "camera": {
            "width": width,
            "height": height,
            "fps": fps,
            "focal_norm": round(float(cam["focal"]), 6),
            "hfov_deg": hfov_deg,
            "brown_camera_undistort": brown_cam is not None,
        },
        "footprint": {
            "bounds_local": [round(float(v), 1) for v in dsm.bounds_local],
            "mesh_outline": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in dsm.mesh_outline],
            "core_outline": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in dsm.core_outline],
            "core_center": [round(float(dsm.core_center[0]), 1), round(float(dsm.core_center[1]), 1)],
            "core_inscribed_radius_m": round(float(dsm.core_radius_m), 1),
        },
        "clips": clips_catalog,
    }
    catalog_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_cat = catalog_out.with_suffix(".tmp.json")
    tmp_cat.write_text(json.dumps(catalog, indent=2) + "\n")
    tmp_cat.replace(catalog_out)
    print(f"Wrote catalog: {catalog_out} ({len(clips_catalog)} clips)", flush=True)


if __name__ == "__main__":
    main()

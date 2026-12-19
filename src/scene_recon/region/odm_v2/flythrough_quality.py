#!/usr/bin/env python3
"""GPU ModernGL Real-vs-Rendered + Low-Altitude Flythrough Visual Quality Probe.

Runs inside `scene-recon-render:c270950ee59a3ffabeac51a8` (EGL GPU ModernGL) to measure
what synthetic flythrough videos actually look like:
  1. Keyframe Real-vs-Rendered (stratified shots from `reconstruction.nvm` paired with
     exact `opensfm/undistorted/images/*.tif` frames at native 1920x1080):
       - Exact interior mesh hole rate (rays intersecting survey core that miss the mesh)
       - Rendered / Real sharpness retention % (Laplacian var & Tenengrad) split by
         Ground vs Canopy (using exact per-pixel GPU world-Z above local ground!)
       - Photometric & Sobel Edge-NCC fidelity vs real drone frames (Ground vs Canopy)
  2. Low-Altitude Oblique Flythrough (deterministic viewpoints at ~35 m AGL, -35 deg pitch
     sweeping the dense core):
       - Interior hole rate (mean, p90, worst frame, % frames > 1% / > 5% holes)
       - Ground vs Canopy rendered sharpness
  3. Diagnostic contact sheet PNG:
       - Top row: 4 Real vs Rendered canopy close-up comparisons
       - Bottom row: 4 worst-hole low-altitude flythrough frames (holes highlighted magenta)

Can be invoked from host via `run_flythrough_probe(...)` or CLI; uses `--worker` inside Docker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

DEFAULT_RENDER_IMAGE = "scene-recon-render:c270950ee59a3ffabeac51a8"


# ---------------------------------------------------------------------------
# Camera & NVM Helpers (pure numpy, safe on both host and container)
# ---------------------------------------------------------------------------
def parse_nvm_cameras(nvm_path: Path) -> list[dict[str, Any]]:
    """Parse camera entries from VisualSFM / OpenSfM `reconstruction.nvm`."""
    cams: list[dict[str, Any]] = []
    with nvm_path.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip()
        if not header.startswith("NVM_V3"):
            raise ValueError(f"Unexpected NVM header in {nvm_path}: {header!r}")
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
            cams.append({"rel_path": rel, "name": Path(rel).name, "focal": focal, "R_w2c": R_w2c, "C": C})
    return cams


def look_at_w2c(C: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Build OpenCV-convention world-to-camera matrix (rows = right, down, forward)."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(C, dtype=np.float64)
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    down = np.cross(fwd, right)
    down /= max(1e-9, float(np.linalg.norm(down)))
    return np.vstack([right, down, fwd])


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation on 1D float32 arrays."""
    if len(a) < 64:
        return float("nan")
    a0 = a.astype(np.float64) - float(a.mean())
    b0 = b.astype(np.float64) - float(b.mean())
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-9:
        return float("nan")
    return float(np.dot(a0, b0) / denom)


# ---------------------------------------------------------------------------
# GPU Worker Implementation (runs inside scene-recon-render container)
# ---------------------------------------------------------------------------
def _sha256_head(path: Path) -> str:
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{int(st.st_mtime)}".encode())
    with path.open("rb") as fh:
        h.update(fh.read(1024 * 1024))
    return h.hexdigest()[:16]


def _load_or_cache_obj(obj_path: Path, cache_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig = _sha256_head(obj_path)
    man_path = cache_dir / "manifest.json"
    if man_path.is_file():
        try:
            meta = json.loads(man_path.read_text(encoding="utf-8"))
            if meta.get("sig") == sig and all((cache_dir / f"{k}.npy").is_file() for k in ("v", "vt", "fv", "ft", "mat")):
                arrs = {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in ("v", "vt", "fv", "ft", "mat")}
                return meta, arrs
        except Exception:
            pass

    t0 = time.monotonic()
    print(f"[flythrough] Caching OBJ {obj_path.name} -> {cache_dir}...", flush=True)
    v_n = vt_n = f_n = 0
    with obj_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                v_n += 1
            elif line.startswith("vt "):
                vt_n += 1
            elif line.startswith("f "):
                nt = len(line.split()) - 1
                if nt >= 3:
                    f_n += nt - 2

    v = np.empty((v_n, 3), dtype=np.float32)
    vt = np.empty((vt_n, 2), dtype=np.float32)
    fv = np.empty((f_n, 3), dtype=np.int32)
    ft = np.empty((f_n, 3), dtype=np.int32)
    mat = np.full(f_n, -1, dtype=np.int32)
    materials: list[str] = []
    mat_idx: dict[str, int] = {}
    libs: list[str] = []
    cur = -1
    vi = ti = fi = 0

    with obj_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                s = line.split()
                v[vi] = (float(s[1]), float(s[2]), float(s[3]))
                vi += 1
            elif line.startswith("vt "):
                s = line.split()
                vt[ti] = (float(s[1]), float(s[2]))
                ti += 1
            elif line.startswith("mtllib "):
                libs.extend(line.split()[1:])
            elif line.startswith("usemtl "):
                nm = line.split(maxsplit=1)[1].strip()
                if nm not in mat_idx:
                    mat_idx[nm] = len(materials)
                    materials.append(nm)
                cur = mat_idx[nm]
            elif line.startswith("f "):
                toks = line.split()[1:]
                nt = len(toks)
                if nt < 3 or cur < 0:
                    continue
                if nt == 3:
                    p0, p1, p2 = toks[0].split("/"), toks[1].split("/"), toks[2].split("/")
                    fv[fi] = (int(p0[0]) - 1, int(p1[0]) - 1, int(p2[0]) - 1)
                    ft[fi] = (
                        int(p0[1]) - 1 if len(p0) > 1 and p0[1] else 0,
                        int(p1[1]) - 1 if len(p1) > 1 and p1[1] else 0,
                        int(p2[1]) - 1 if len(p2) > 1 and p2[1] else 0,
                    )
                    mat[fi] = cur
                    fi += 1
                else:
                    vids = [int(t.split("/")[0]) - 1 for t in toks]
                    tids = [int(t.split("/")[1]) - 1 if "/" in t and t.split("/")[1] else 0 for t in toks]
                    for k in range(1, nt - 1):
                        fv[fi] = (vids[0], vids[k], vids[k + 1])
                        ft[fi] = (tids[0], tids[k], tids[k + 1])
                        mat[fi] = cur
                        fi += 1

    arrs_mem = {"v": v[:vi], "vt": vt[:ti], "fv": fv[:fi], "ft": ft[:fi], "mat": mat[:fi]}
    for k, a in arrs_mem.items():
        np.save(cache_dir / f"{k}.npy", a)
    meta = {"sig": sig, "materials": materials, "libraries": libs}
    man_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[flythrough] Cached {vi:,} verts / {fi:,} faces in {time.monotonic() - t0:.1f}s", flush=True)
    arrs = {k: np.load(cache_dir / f"{k}.npy", mmap_mode="r") for k in ("v", "vt", "fv", "ft", "mat")}
    return meta, arrs


def _build_local_ground_and_core(verts: np.ndarray, res: float = 2.0) -> dict[str, Any]:
    """Build 2 m bare-earth ground surface and eroded survey-core mask from mesh vertices."""
    vx = np.asarray(verts[:, 0], dtype=np.float32)
    vy = np.asarray(verts[:, 1], dtype=np.float32)
    vz = np.asarray(verts[:, 2], dtype=np.float32)
    x_lo, x_hi = np.percentile(vx, [0.5, 99.5])
    y_lo, y_hi = np.percentile(vy, [0.5, 99.5])
    z_lo_clip = float(np.percentile(vz, 2.0)) - 15.0  # exclude underground Poisson balloons
    x0 = math.floor((float(x_lo) - 4.0) / res) * res
    y0 = math.floor((float(y_lo) - 4.0) / res) * res
    nx = max(4, int(math.ceil((float(x_hi) + 4.0 - x0) / res)))
    ny = max(4, int(math.ceil((float(y_hi) + 4.0 - y0) / res)))

    ix = np.floor((vx - x0) / res).astype(np.int64)
    iy = np.floor((vy - y0) / res).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(vz) & (vz > z_lo_clip)
    flat = iy[ok] * nx + ix[ok]
    zk = vz[ok]

    z_sum = np.bincount(flat, weights=zk, minlength=nx * ny)
    z_max = np.full(nx * ny, -np.inf, dtype=np.float32)
    cnt = np.bincount(flat, minlength=nx * ny).reshape(ny, nx)
    np.maximum.at(z_max, flat, zk)
    valid = cnt > 0
    z_mean_2d = np.where(valid, z_sum.reshape(ny, nx) / np.maximum(cnt, 1), np.nan).astype(np.float32)
    z_max_2d = z_max.reshape(ny, nx)

    _, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
    z_min_fill = z_mean_2d[nearest[0], nearest[1]].astype(np.float32)
    z_max_fill = z_max_2d[nearest[0], nearest[1]].astype(np.float32)

    open_px = max(3, int(round(22.0 / res)) | 1)
    yk, xk = np.ogrid[-open_px // 2 : open_px // 2 + 1, -open_px // 2 : open_px // 2 + 1]
    disk = (xk * xk + yk * yk) <= (open_px / 2.0) ** 2
    trend = ndimage.gaussian_filter(z_min_fill, sigma=max(1.0, 30.0 / res))
    g_resid = ndimage.gaussian_filter(
        ndimage.grey_opening(z_min_fill - trend, footprint=disk).astype(np.float32),
        sigma=2.0,
    )
    ground_z = (trend + g_resid).astype(np.float32)

    # Core mask: close gaps up to 6 m, fill interior holes, keep largest component, erode inward 15 m
    r_c = max(1, int(round(6.0 / res)))
    yc, xc = np.ogrid[-r_c : r_c + 1, -r_c : r_c + 1]
    closed = ndimage.binary_closing(valid, structure=(xc * xc + yc * yc) <= r_c * r_c)
    filled = ndimage.binary_fill_holes(closed)
    lbl, ncomp = ndimage.label(filled)
    if ncomp > 1:
        sz = np.bincount(lbl.ravel())
        sz[0] = 0
        filled = lbl == int(np.argmax(sz))
    dist = ndimage.distance_transform_edt(filled)
    core_mask = dist >= (15.0 / res)
    if not np.any(core_mask):
        core_mask = filled

    ys_c, xs_c = np.nonzero(core_mask)
    core_center_x = x0 + (float(xs_c.mean()) + 0.5) * res
    core_center_y = y0 + (float(ys_c.mean()) + 0.5) * res
    core_radius_m = float(dist.max()) * res
    med_ground_z = float(np.median(ground_z[core_mask]))

    return {
        "x0": x0,
        "y0": y0,
        "res": res,
        "nx": nx,
        "ny": ny,
        "ground_z": ground_z,
        "z_max": z_max_fill,
        "core_mask": core_mask,
        "core_center": np.array([core_center_x, core_center_y], dtype=np.float64),
        "core_radius_m": core_radius_m,
        "med_ground_z": med_ground_z,
    }


def _compute_ray_in_core_mask(
    R_w2c: np.ndarray,
    C: np.ndarray,
    K: np.ndarray,
    w: int,
    h: int,
    dsm: dict[str, Any],
    stride: int = 4,
) -> np.ndarray:
    """Compute a fast boolean mask of pixels whose camera ray intersects the survey core ground plane."""
    ws = max(1, w // stride)
    hs = max(1, h // stride)
    us = (np.arange(ws, dtype=np.float64) + 0.5) * stride
    vs = (np.arange(hs, dtype=np.float64) + 0.5) * stride
    uu, vv = np.meshgrid(us, vs)
    rx = (uu - K[0, 2]) / K[0, 0]
    ry = (vv - K[1, 2]) / K[1, 1]
    rz = np.ones_like(rx)
    # R_c2w = R_w2c.T
    Rc2w = R_w2c.T
    dx = Rc2w[0, 0] * rx + Rc2w[0, 1] * ry + Rc2w[0, 2] * rz
    dy = Rc2w[1, 0] * rx + Rc2w[1, 1] * ry + Rc2w[1, 2] * rz
    dz = Rc2w[2, 0] * rx + Rc2w[2, 1] * ry + Rc2w[2, 2] * rz

    z_plane = dsm["med_ground_z"]
    down = dz < -0.05
    t = np.where(down, (z_plane - C[2]) / np.where(down, dz, -1.0), -1.0)
    ok_t = down & (t > 1.0) & (t < 1500.0)
    wx = C[0] + t * dx
    wy = C[1] + t * dy
    gx = np.floor((wx - dsm["x0"]) / dsm["res"]).astype(np.int64)
    gy = np.floor((wy - dsm["y0"]) / dsm["res"]).astype(np.int64)
    in_b = ok_t & (gx >= 0) & (gx < dsm["nx"]) & (gy >= 0) & (gy < dsm["ny"])
    in_core_s = np.zeros((hs, ws), dtype=np.uint8)
    in_core_s[in_b] = dsm["core_mask"][gy[in_b], gx[in_b]].astype(np.uint8)
    return cv2.resize(in_core_s, (w, h), interpolation=cv2.INTER_NEAREST) > 0


class _MRTRenderer:
    """EGL ModernGL 3.3 Core renderer outputting RGBA color and world-space (X, Y, Z, is_unseen)."""

    GL_SRGB8 = 0x8C41

    def __init__(self, obj_path: Path, cache_dir: Path):
        import moderngl

        self.mgl = moderngl
        self.ctx = moderngl.create_standalone_context(backend="egl", require=330)
        self.prog = self.ctx.program(
            vertex_shader="""#version 330
                uniform mat4 view;
                uniform mat4 projection;
                in vec3 position;
                in vec2 uv;
                in float is_unseen;
                out vec2 v_uv;
                out vec3 v_world;
                flat out float v_unseen;
                void main() {
                    gl_Position = projection * view * vec4(position, 1.0);
                    v_uv = uv;
                    v_world = position;
                    v_unseen = is_unseen;
                }
            """,
            fragment_shader="""#version 330
                uniform sampler2D image;
                uniform int use_srgb;
                in vec2 v_uv;
                in vec3 v_world;
                flat in float v_unseen;
                layout(location = 0) out vec4 out_color;
                layout(location = 1) out vec4 out_world;
                vec3 linear_to_srgb(vec3 c) {
                    vec3 lo = 12.92 * c;
                    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
                    return clamp(mix(lo, hi, step(vec3(0.0031308), c)), 0.0, 1.0);
                }
                void main() {
                    vec3 rgb = texture(image, v_uv).rgb;
                    if (use_srgb == 1) {
                        rgb = linear_to_srgb(rgb);
                    }
                    out_color = vec4(rgb, 1.0);
                    out_world = vec4(v_world, v_unseen);
                }
            """,
        )
        self.prog["image"].value = 0
        self.prog["use_srgb"].value = 0

        self.meta, self.arrs = _load_or_cache_obj(obj_path, cache_dir)
        textures: dict[str, Path] = {}
        for lib in self.meta["libraries"]:
            mp = obj_path.parent / lib
            if not mp.is_file():
                continue
            cur = None
            for line in mp.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("newmtl "):
                    cur = line.split(maxsplit=1)[1].strip()
                elif line.startswith("map_Kd ") and cur is not None:
                    textures[cur] = obj_path.parent / line.split(maxsplit=1)[1].strip()

        t0 = time.monotonic()
        max_aniso = float(getattr(self.ctx, "max_anisotropy", 1.0) or 1.0)
        aniso = min(16.0, max_aniso)
        v = self.arrs["v"]
        vt = self.arrs["vt"]
        fv = self.arrs["fv"]
        ft = self.arrs["ft"]
        mat = self.arrs["mat"]
        self.draws = []
        srgb_active = 0
        for i, mname in enumerate(self.meta["materials"]):
            ids = np.flatnonzero(mat == i)
            if len(ids) == 0 or mname not in textures:
                continue
            tp = textures[mname]
            if not tp.is_file():
                continue
            with Image.open(tp) as im:
                im = im.convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                tw, th = im.size
                raw_bytes = im.tobytes()
            try:
                tex = self.ctx.texture((tw, th), 3, raw_bytes, internal_format=self.GL_SRGB8)
                tex_srgb = 1
                srgb_active += 1
            except Exception:
                tex = self.ctx.texture((tw, th), 3, raw_bytes)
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

            uv_tri = vt[ft[ids]]
            du1 = (uv_tri[:, 1, 0] - uv_tri[:, 0, 0]) * float(tw)
            dv1 = (uv_tri[:, 1, 1] - uv_tri[:, 0, 1]) * float(th)
            du2 = (uv_tri[:, 2, 0] - uv_tri[:, 0, 0]) * float(tw)
            dv2 = (uv_tri[:, 2, 1] - uv_tri[:, 0, 1]) * float(th)
            uv_area_px = 0.5 * np.abs(du1 * dv2 - du2 * dv1)
            unseen_f = (uv_area_px <= 0.65).astype(np.float32)
            unseen_v = np.broadcast_to(unseen_f[:, None, None], (len(ids), 3, 1))
            data = np.concatenate([v[fv[ids]], uv_tri, unseen_v], axis=2).astype(np.float32)
            vbo = self.ctx.buffer(data.tobytes())
            vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 2f 1f", "position", "uv", "is_unseen")])
            self.draws.append((tex, vao, vbo, tex_srgb))

        self.fbo = None
        self.col_tex = None
        self.wld_tex = None
        self.dep_rb = None
        self._size = (0, 0)
        print(
            f"[flythrough] GPU MRT Renderer ready in {time.monotonic() - t0:.1f}s: "
            f"{self.ctx.info['GL_RENDERER']} | {len(self.draws)} materials "
            f"| aniso={aniso:.0f}x | srgb={srgb_active}/{len(self.draws)}",
            flush=True,
        )

    def render(self, R_w2c: np.ndarray, C: np.ndarray, K: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        if self._size != (w, h):
            if self.fbo is not None:
                self.fbo.release()
                self.col_tex.release()
                self.wld_tex.release()
                self.dep_rb.release()
            self.col_tex = self.ctx.texture((w, h), 4, dtype="f1")
            self.wld_tex = self.ctx.texture((w, h), 4, dtype="f4")
            self.dep_rb = self.ctx.depth_renderbuffer((w, h))
            self.fbo = self.ctx.framebuffer([self.col_tex, self.wld_tex], self.dep_rb)
            self._size = (w, h)

        self.fbo.use()
        self.ctx.viewport = (0, 0, w, h)
        self.ctx.enable(self.mgl.DEPTH_TEST)
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        near, far = 1.0, 2500.0
        P = np.array(
            [
                [2.0 * K[0, 0] / w, 0.0, 2.0 * K[0, 2] / w - 1.0, 0.0],
                [0.0, -2.0 * K[1, 1] / h, 1.0 - 2.0 * K[1, 2] / h, 0.0],
                [0.0, 0.0, (far + near) / (far - near), -2.0 * far * near / (far - near)],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = R_w2c.astype(np.float32)
        view[:3, 3] = (-R_w2c @ C).astype(np.float32)
        self.prog["view"].write(view.T.tobytes())
        self.prog["projection"].write(P.T.tobytes())

        for tex, vao, _, tex_srgb in self.draws:
            self.prog["use_srgb"].value = tex_srgb
            tex.use(0)
            vao.render(self.mgl.TRIANGLES)

        rgba = np.frombuffer(self.col_tex.read(), dtype=np.uint8).reshape(h, w, 4)[::-1].copy()
        wld = np.frombuffer(self.wld_tex.read(), dtype=np.float32).reshape(h, w, 4)[::-1].copy()
        return rgba, wld


def _classify_rendered_pixels(
    rgba: np.ndarray,
    wld: np.ndarray,
    dsm: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (hit_mask, ground_px_mask, canopy_px_mask) from GPU RGBA + world-XYZ buffers."""
    hit = rgba[:, :, 3] > 0
    gx = np.floor((wld[:, :, 0] - dsm["x0"]) / dsm["res"]).astype(np.int64)
    gy = np.floor((wld[:, :, 1] - dsm["y0"]) / dsm["res"]).astype(np.int64)
    in_b = hit & (gx >= 0) & (gx < dsm["nx"]) & (gy >= 0) & (gy < dsm["ny"])
    hag = np.full(hit.shape, np.nan, dtype=np.float32)
    hag[in_b] = wld[:, :, 2][in_b] - dsm["ground_z"][gy[in_b], gx[in_b]]
    ground_px = in_b & (hag > -2.0) & (hag < 1.2)
    canopy_px = in_b & (hag >= 2.0) & (hag < 40.0)
    return hit, ground_px, canopy_px


def _masked_sharpness(gray: np.ndarray, mask: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Compute (laplacian_var, tenengrad_mean, sobel_mag) strictly inside eroded `mask`."""
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    # Erode mask by 2 px so hole-border edges NEVER pollute sharpness!
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(inner.sum()) < 200:
        return float("nan"), float("nan"), mag
    return float(np.var(lap[inner])), float(np.mean((gx * gx + gy * gy)[inner])), mag


def _save_contact_sheet(
    out_png: Path,
    canopy_pairs: list[dict[str, Any]],
    worst_lowalt: list[dict[str, Any]],
) -> None:
    """Save 2x4 diagnostic visual contact sheet (Real-vs-Rendered trees + worst-hole low-alt frames)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 4
    fig, axes = plt.subplots(2, n_cols, figsize=(20, 9.5), dpi=130)
    fig.suptitle("Flythrough Visual Fidelity Probe — Top: Real (L) vs Rendered (R) Canopy | Bottom: Worst Low-Alt Holes (Magenta)", fontsize=13, fontweight="bold")

    for j in range(n_cols):
        ax = axes[0, j]
        if j < len(canopy_pairs):
            item = canopy_pairs[j]
            ax.imshow(item["split_rgb"])
            ax.set_title(
                f"{item['label']}\nCanopy Lap ret={item['can_ret']:.1f}% | Edge-NCC={item['can_encc']:.2f}",
                fontsize=9,
            )
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    for j in range(n_cols):
        ax = axes[1, j]
        if j < len(worst_lowalt):
            item = worst_lowalt[j]
            ax.imshow(item["vis_rgb"])
            ax.set_title(
                f"Low-Alt #{item['idx']} ({item['agl']:.0f}m AGL)\nInterior holes={item['hole_pct']:.2f}%",
                fontsize=9,
            )
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png)
    plt.close(fig)


def run_worker(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    odm_input = Path(args.odm_input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    obj_path = odm_input / "odm_texturing" / "odm_textured_model_geo.obj"
    nvm_path = odm_input / "opensfm" / "undistorted" / "reconstruction.nvm"
    undist_dir = odm_input / "opensfm" / "undistorted"
    if not obj_path.is_file():
        raise FileNotFoundError(f"Missing textured mesh: {obj_path}")

    renderer = _MRTRenderer(obj_path, out_dir / ".mesh_cache")
    dsm = _build_local_ground_and_core(renderer.arrs["v"], res=2.0)

    # Determine native image size & focal length
    w_img, h_img = 1920, 1080
    focal_px = 2163.0
    nvm_cams: list[dict[str, Any]] = []
    if nvm_path.is_file():
        nvm_cams = parse_nvm_cameras(nvm_path)
        if nvm_cams:
            focal_px = float(np.median([c["focal"] for c in nvm_cams]))
            sample_im = undist_dir / nvm_cams[0]["rel_path"]
            if sample_im.is_file():
                with Image.open(sample_im) as im:
                    w_img, h_img = im.size

    # ------------------------------------------------------------------
    # Probe 1: Real-vs-Rendered stratified keyframes
    # ------------------------------------------------------------------
    kf_results: dict[str, Any] = {"available": False}
    canopy_pairs: list[dict[str, Any]] = []

    if nvm_cams:
        # Filter to shots whose optical-axis ray hits inside core_mask and whose undistorted image exists
        elig = []
        for c in nvm_cams:
            im_p = undist_dir / c["rel_path"]
            if not im_p.is_file():
                continue
            fwd = c["R_w2c"][2]
            if fwd[2] >= -0.1:
                continue
            t_hit = (dsm["med_ground_z"] - c["C"][2]) / fwd[2]
            if t_hit <= 1.0 or t_hit > 1000.0:
                continue
            hx = c["C"][0] + t_hit * fwd[0]
            hy = c["C"][1] + t_hit * fwd[1]
            gx = int(math.floor((hx - dsm["x0"]) / dsm["res"]))
            gy = int(math.floor((hy - dsm["y0"]) / dsm["res"]))
            if 0 <= gx < dsm["nx"] and 0 <= gy < dsm["ny"] and dsm["core_mask"][gy, gx]:
                elig.append((c["name"], c, im_p))

        elig.sort(key=lambda x: x[0])
        n_pick = min(args.n_keyframes, len(elig))
        if n_pick > 0:
            idxs = np.linspace(0, len(elig) - 1, n_pick, dtype=int)
            picked = [elig[int(i)] for i in sorted(set(idxs.tolist()))]
            print(f"[flythrough] Rendering {len(picked)} Real-vs-Rendered keyframes at {w_img}x{h_img}...", flush=True)

            hole_pcts = []
            unseen_pcts = []
            g_lap_real, g_lap_rend, g_ten_real, g_ten_rend = [], [], [], []
            c_lap_real, c_lap_rend, c_ten_real, c_ten_rend = [], [], [], []
            g_nccs, c_nccs, g_enccs, c_enccs, psnrs = [], [], [], [], []

            for name, cam, im_p in picked:
                K = np.array(
                    [[cam["focal"], 0.0, w_img / 2.0], [0.0, cam["focal"], h_img / 2.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                rgba, wld = renderer.render(cam["R_w2c"], cam["C"], K, w_img, h_img)
                hit, g_px, c_px = _classify_rendered_pixels(rgba, wld, dsm)
                in_core = _compute_ray_in_core_mask(cam["R_w2c"], cam["C"], K, w_img, h_img, dsm)
                n_core_px = int(in_core.sum())
                if n_core_px < 1000:
                    continue
                int_holes = in_core & (~hit)
                hp = 100.0 * float(int_holes.sum()) / n_core_px
                hole_pcts.append(hp)
                vis_unseen = in_core & hit & (wld[:, :, 3] > 0.5)
                unseen_pcts.append(100.0 * float(vis_unseen.sum()) / n_core_px)

                real_bgr = cv2.imread(str(im_p), cv2.IMREAD_COLOR)
                if real_bgr is None or real_bgr.shape[:2] != (h_img, w_img):
                    continue
                real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
                rend_rgb = rgba[:, :, :3]
                real_gray = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                rend_gray = cv2.cvtColor(rend_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

                # Exclude pure-black undistortion border pixels (and their 4px step edge)
                # in the real photo from PSNR / sharpness comparison so a black border in
                # the reference undistorted frame does not artificially crush PSNR or bias
                # real-vs-rendered sharpness ratios.
                real_nz = (real_rgb.max(axis=2) > 2).astype(np.uint8)
                real_valid = cv2.erode(real_nz, np.ones((9, 9), np.uint8)) > 0

                # PSNR over valid core hits
                valid_cmp = in_core & hit & real_valid
                if int(valid_cmp.sum()) > 1000:
                    mse = float(np.mean((real_rgb[valid_cmp].astype(np.float32) - rend_rgb[valid_cmp].astype(np.float32)) ** 2))
                    psnrs.append(10.0 * math.log10((255.0 * 255.0) / max(1e-6, mse)))

                # Ground metrics
                g_m = g_px & in_core & real_valid
                gl_r, gt_r, gmag_r = _masked_sharpness(real_gray, g_m)
                gl_s, gt_s, gmag_s = _masked_sharpness(rend_gray, g_m)
                if np.isfinite(gl_r) and np.isfinite(gl_s) and gl_r > 1.0:
                    g_lap_real.append(gl_r)
                    g_lap_rend.append(gl_s)
                    g_ten_real.append(gt_r)
                    g_ten_rend.append(gt_s)
                    g_inner = cv2.erode(g_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    g_nccs.append(_ncc(real_gray[g_inner], rend_gray[g_inner]))
                    g_enccs.append(_ncc(gmag_r[g_inner], gmag_s[g_inner]))

                # Canopy metrics
                c_m = c_px & in_core & real_valid
                cl_r, ct_r, cmag_r = _masked_sharpness(real_gray, c_m)
                cl_s, ct_s, cmag_s = _masked_sharpness(rend_gray, c_m)
                if np.isfinite(cl_r) and np.isfinite(cl_s) and cl_r > 1.0:
                    c_lap_real.append(cl_r)
                    c_lap_rend.append(cl_s)
                    c_ten_real.append(ct_r)
                    c_ten_rend.append(ct_s)
                    c_inner = cv2.erode(c_m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    cn = _ncc(real_gray[c_inner], rend_gray[c_inner])
                    cen = _ncc(cmag_r[c_inner], cmag_s[c_inner])
                    c_nccs.append(cn)
                    c_enccs.append(cen)

                    # Save visual canopy crop candidate (choose frames with abundant canopy pixels)
                    if int(c_m.sum()) >= 35_000:
                        ys_c, xs_c = np.nonzero(c_m)
                        cy_c = int(np.clip(np.median(ys_c), 180, h_img - 180))
                        cx_c = int(np.clip(np.median(xs_c), 180, w_img - 180))
                        cr_real = real_rgb[cy_c - 180 : cy_c + 180, cx_c - 180 : cx_c + 180]
                        cr_rend = rend_rgb[cy_c - 180 : cy_c + 180, cx_c - 180 : cx_c + 180]
                        # Left half real, right half rendered with thin white divider
                        split = np.hstack([cr_real[:, :180], np.full((360, 4, 3), 255, dtype=np.uint8), cr_rend[:, :180]])
                        canopy_pairs.append(
                            {
                                "label": name[-22:].replace(".png.tif", ""),
                                "can_ret": 100.0 * cl_s / cl_r,
                                "can_encc": cen if np.isfinite(cen) else 0.0,
                                "can_px": int(c_m.sum()),
                                "split_rgb": split,
                            }
                        )

            def _med_finite(vals: list[float]) -> float | None:
                a = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
                return round(float(np.median(a)), 3) if len(a) else None

            def _ratio_pct(rend: list[float], real: list[float]) -> float | None:
                if not rend or not real:
                    return None
                r = np.asarray(rend, dtype=np.float64) / np.maximum(1e-6, np.asarray(real, dtype=np.float64))
                return round(100.0 * float(np.median(r)), 2)

            kf_results = {
                "available": True,
                "n_frames": len(hole_pcts),
                "interior_hole_pct_mean": round(float(np.mean(hole_pcts)), 4) if hole_pcts else None,
                "interior_hole_pct_p90": round(float(np.percentile(hole_pcts, 90)), 4) if hole_pcts else None,
                "interior_hole_pct_max": round(float(np.max(hole_pcts)), 4) if hole_pcts else None,
                "visible_unseen_pixel_pct_mean": round(float(np.mean(unseen_pcts)), 4) if unseen_pcts else None,
                "visible_unseen_pixel_pct_max": round(float(np.max(unseen_pcts)), 4) if unseen_pcts else None,
                "psnr_db_median": _med_finite(psnrs),
                "ground_lap_real_median": _med_finite(g_lap_real),
                "ground_lap_rendered_median": _med_finite(g_lap_rend),
                "ground_lap_retention_pct": _ratio_pct(g_lap_rend, g_lap_real),
                "ground_tenengrad_retention_pct": _ratio_pct(g_ten_rend, g_ten_real),
                "ground_ncc_median": _med_finite(g_nccs),
                "ground_edge_ncc_median": _med_finite(g_enccs),
                "canopy_lap_real_median": _med_finite(c_lap_real),
                "canopy_lap_rendered_median": _med_finite(c_lap_rend),
                "canopy_lap_retention_pct": _ratio_pct(c_lap_rend, c_lap_real),
                "canopy_tenengrad_retention_pct": _ratio_pct(c_ten_rend, c_ten_real),
                "canopy_ncc_median": _med_finite(c_nccs),
                "canopy_edge_ncc_median": _med_finite(c_enccs),
            }

    # ------------------------------------------------------------------
    # Probe 2: Low-Altitude Oblique Flythrough (~35 m AGL, -35 deg pitch)
    # ------------------------------------------------------------------
    n_la = max(8, int(args.n_lowalt))
    print(f"[flythrough] Rendering {n_la} low-altitude oblique flythrough viewpoints (~35m AGL)...", flush=True)
    cx0, cy0 = float(dsm["core_center"][0]), float(dsm["core_center"][1])
    rad = max(30.0, 0.55 * float(dsm["core_radius_m"]))
    K_la = np.array([[focal_px, 0.0, w_img / 2.0], [0.0, focal_px, h_img / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    la_holes: list[float] = []
    la_unseen: list[float] = []
    la_g_laps: list[float] = []
    la_c_laps: list[float] = []
    la_g_tens: list[float] = []
    la_c_tens: list[float] = []
    la_frames_vis: list[dict[str, Any]] = []

    for i in range(n_la):
        th = 2.0 * math.pi * (i / float(n_la))
        # Lissajous figure-8 sweep inside the dense core
        px = cx0 + rad * math.sin(th)
        py = cy0 + 0.65 * rad * math.sin(2.0 * th)
        # Forward tangent look direction + slight inward bias, pitched down ~35 deg
        tx = cx0 + rad * math.sin(th + 0.18) * 0.85
        ty = cy0 + 0.65 * rad * math.sin(2.0 * (th + 0.18)) * 0.85
        gx = int(np.clip(math.floor((px - dsm["x0"]) / dsm["res"]), 0, dsm["nx"] - 1))
        gy = int(np.clip(math.floor((py - dsm["y0"]) / dsm["res"]), 0, dsm["ny"] - 1))
        gz = float(dsm["ground_z"][gy, gx])
        cz = gz + 35.0
        # Target at ground level 50 m ahead -> ~-35 deg pitch
        dx = tx - px
        dy = ty - py
        dn = max(1e-6, math.hypot(dx, dy))
        target = np.array([px + 50.0 * dx / dn, py + 50.0 * dy / dn, gz], dtype=np.float64)
        C = np.array([px, py, cz], dtype=np.float64)
        R_w2c = look_at_w2c(C, target)

        rgba, wld = renderer.render(R_w2c, C, K_la, w_img, h_img)
        hit, g_px, c_px = _classify_rendered_pixels(rgba, wld, dsm)
        in_core = _compute_ray_in_core_mask(R_w2c, C, K_la, w_img, h_img, dsm)
        n_core_px = int(in_core.sum())
        if n_core_px < 1000:
            continue
        int_holes = in_core & (~hit)
        hp = 100.0 * float(int_holes.sum()) / n_core_px
        la_holes.append(hp)
        vis_unseen = in_core & hit & (wld[:, :, 3] > 0.5)
        la_unseen.append(100.0 * float(vis_unseen.sum()) / n_core_px)

        rend_rgb = rgba[:, :, :3]
        rend_gray = cv2.cvtColor(rend_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gl, gt, _ = _masked_sharpness(rend_gray, g_px & in_core)
        cl, ct, _ = _masked_sharpness(rend_gray, c_px & in_core)
        if np.isfinite(gl):
            la_g_laps.append(gl)
            la_g_tens.append(gt)
        if np.isfinite(cl):
            la_c_laps.append(cl)
            la_c_tens.append(ct)

        # Keep lightweight thumbnail for worst-hole contact sheet
        vis = rend_rgb.copy()
        vis[int_holes] = (255, 0, 220)  # bright magenta holes
        thumb = cv2.resize(vis, (480, 270), interpolation=cv2.INTER_AREA)
        la_frames_vis.append({"idx": i, "agl": 35.0, "hole_pct": hp, "vis_rgb": thumb})

    la_g_med = float(np.median(la_g_laps)) if la_g_laps else None
    la_c_med = float(np.median(la_c_laps)) if la_c_laps else None
    lowalt_results = {
        "n_frames": len(la_holes),
        "agl_m": 35.0,
        "interior_hole_pct_mean": round(float(np.mean(la_holes)), 4) if la_holes else None,
        "interior_hole_pct_median": round(float(np.median(la_holes)), 4) if la_holes else None,
        "interior_hole_pct_p90": round(float(np.percentile(la_holes, 90)), 4) if la_holes else None,
        "interior_hole_pct_max": round(float(np.max(la_holes)), 4) if la_holes else None,
        "frames_gt_1pct_holes_pct": round(100.0 * float(np.mean(np.asarray(la_holes) > 1.0)), 1) if la_holes else None,
        "frames_gt_5pct_holes_pct": round(100.0 * float(np.mean(np.asarray(la_holes) > 5.0)), 1) if la_holes else None,
        "visible_unseen_pixel_pct_mean": round(float(np.mean(la_unseen)), 4) if la_unseen else None,
        "visible_unseen_pixel_pct_max": round(float(np.max(la_unseen)), 4) if la_unseen else None,
        "ground_lap_median": round(la_g_med, 2) if la_g_med is not None else None,
        "canopy_lap_median": round(la_c_med, 2) if la_c_med is not None else None,
        "canopy_to_ground_lap_ratio": round(la_c_med / la_g_med, 3) if (la_g_med and la_c_med) else None,
        "ground_tenengrad_median": round(float(np.median(la_g_tens)), 2) if la_g_tens else None,
        "canopy_tenengrad_median": round(float(np.median(la_c_tens)), 2) if la_c_tens else None,
    }

    # Save contact sheet PNG
    contact_png = out_dir / "flythrough_quality_contact_sheet.png"
    canopy_pairs.sort(key=lambda x: x["can_px"], reverse=True)
    # Pick 4 well-spaced canopy pairs (by index across top 12)
    top_can = canopy_pairs[:12]
    chosen_can = [top_can[int(k)] for k in np.linspace(0, len(top_can) - 1, min(4, len(top_can)), dtype=int)] if top_can else []
    worst_la = sorted(la_frames_vis, key=lambda x: x["hole_pct"], reverse=True)[:4]
    _save_contact_sheet(contact_png, chosen_can, worst_la)

    report = {
        "runtime_sec": round(time.monotonic() - t0, 2),
        "render_resolution": [w_img, h_img],
        "keyframes_real_vs_rendered": kf_results,
        "low_alt_oblique": lowalt_results,
        "contact_sheet_png": str(contact_png),
    }
    out_json = out_dir / "flythrough_quality_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[flythrough] Done in {report['runtime_sec']}s -> {out_json}", flush=True)


# ---------------------------------------------------------------------------
# Host Launcher
# ---------------------------------------------------------------------------
def run_flythrough_probe(
    workspace: Path,
    *,
    out_dir: Path | None = None,
    n_keyframes: int = 48,
    n_lowalt: int = 48,
    docker_image: str = DEFAULT_RENDER_IMAGE,
) -> dict[str, Any]:
    """Launch the GPU ModernGL flythrough quality worker in Docker and return its JSON report."""
    ws = workspace.resolve()
    odm_input = ws / "odm_input" if (ws / "odm_input").is_dir() else ws
    if out_dir is None:
        out_dir = ws / "mesh_quality"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    this_file = Path(__file__).resolve()
    cmd = [
        "docker", "run", "--rm",
        "--gpus", "all",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--mount", f"type=bind,source={odm_input},target={odm_input},readonly",
        "--mount", f"type=bind,source={out_dir},target={out_dir}",
        "--mount", f"type=bind,source={this_file},target=/worker/flythrough_quality.py,readonly",
        "-e", "MPLCONFIGDIR=/tmp",
        "--entrypoint", "python3",
        docker_image,
        "/worker/flythrough_quality.py",
        "--worker",
        "--odm-input", str(odm_input),
        "--out-dir", str(out_dir),
        "--n-keyframes", str(n_keyframes),
        "--n-lowalt", str(n_lowalt),
    ]
    print(f"[flythrough] Launching GPU probe in {docker_image}...", flush=True)
    subprocess.run(cmd, check=True)
    return json.loads((out_dir / "flythrough_quality_report.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="GPU Real-vs-Rendered + Low-Altitude Flythrough Quality Probe")
    ap.add_argument("--worker", action="store_true", help="Internal worker entrypoint inside scene-recon-render container")
    ap.add_argument("--odm-input", type=Path, help="Path to odm_input directory (worker mode)")
    ap.add_argument("--workspace", type=Path, help="Path to workspace directory (host mode)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--n-keyframes", type=int, default=48)
    ap.add_argument("--n-lowalt", type=int, default=48)
    ap.add_argument("--docker-image", default=DEFAULT_RENDER_IMAGE)
    args = ap.parse_args(argv)

    if args.worker:
        run_worker(args)
    else:
        if args.workspace is None:
            ap.error("--workspace is required in host mode")
        rep = run_flythrough_probe(
            args.workspace,
            out_dir=args.out_dir,
            n_keyframes=args.n_keyframes,
            n_lowalt=args.n_lowalt,
            docker_image=args.docker_image,
        )
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

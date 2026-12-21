#!/usr/bin/env python3
"""Offline web-streaming asset packer for Recon Viewer v2.

Converts raw reconstruction outputs (read-only) into lean web-native streaming formats:
  1. Orthophoto GeoTIFF / Reference GPKG -> WebP-Q90 EPSG:3857 PMTiles (~45-75 MB/ortho, <1 ms Range serve)
  2. Textured OBJ + N x 4K PNG -> 3D Tiles 1.1 HLOD quadtree (tileset.json + Meshopt .glb + KTX2/UASTC textures)
     - L0 root tile (~1.5 MB GLB + 512px KTX2) -> <1 s first frame over SSH
     - L1 mid tiles (2x2, ~22% tris + 1024px KTX2) -> smooth mid-altitude pan
     - L2 leaf tiles (4x4, 100% native 4M tris + 4K KTX2 UASTC -> BC7/ASTC) -> crisp close-up, <350 MB VRAM
  3. Point cloud -> zero-copy link to existing Entwine EPT OR single-file COPC (.copc.laz)

Zero raw assets (.obj, .png, .tif, .laz, .mp4) are duplicated into the cache directory.
All temporary intermediates are written inside `--tmp-dir` (default: `/tmp/fast-viewer-tmp` or NVMe).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import io
import sqlite3
from PIL import Image
import numpy as np
import rasterio
from rasterio.windows import from_bounds as win_from_bounds
from rasterio.enums import Resampling


def _run(cmd: list[str], *, cwd: Optional[Path] = None) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )


def _sha256_head(path: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    st = path.stat()
    h.update(f"{st.st_size}:{int(st.st_mtime)}:".encode())
    with path.open("rb") as f:
        h.update(f.read(max_bytes))
    return h.hexdigest()[:16]


def read_utm_origin(coords_path: Path) -> Optional[list[float]]:
    """Read [origin_x, origin_y] from ODM coords.txt or odm_georeferencing_model_geo.txt."""
    if not coords_path.is_file():
        return None
    lines = [ln.strip() for ln in coords_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if len(lines) >= 2:
        parts = lines[1].split()
        if len(parts) >= 2:
            try:
                return [float(parts[0]), float(parts[1])]
            except ValueError:
                pass
    return None


def get_raster_wgs84_bounds(raster_path: Path) -> tuple[list[float], int, int]:
    """Return ([west, south, east, north], width, height) using gdalinfo -json."""
    proc = subprocess.run(["gdalinfo", "-json", str(raster_path)], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    w, h = info["size"]
    wgs = info.get("wgs84Extent")
    if wgs and wgs.get("coordinates"):
        ring = wgs["coordinates"][0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        return [min(lons), min(lats), max(lons), max(lats)], int(w), int(h)
    # Fallback to cornerCoordinates
    cc = info.get("cornerCoordinates", {})
    ul = cc.get("upperLeft", [0, 0])
    lr = cc.get("lowerRight", [0, 0])
    return [min(ul[0], lr[0]), min(ul[1], lr[1]), max(ul[0], lr[0]), max(ul[1], lr[1])], int(w), int(h)


_WEB_MERC_ORIGIN = 20037508.342789244


def _tile_xy_to_3857_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    n = 1 << z
    tile_m = (2.0 * _WEB_MERC_ORIGIN) / n
    minx = -_WEB_MERC_ORIGIN + x * tile_m
    maxx = minx + tile_m
    maxy = _WEB_MERC_ORIGIN - y * tile_m
    miny = maxy - tile_m
    return (minx, miny, maxx, maxy)


def _3857_to_tile_range(z: int, left: float, bottom: float, right: float, top: float) -> tuple[int, int, int, int]:
    n = 1 << z
    tile_m = (2.0 * _WEB_MERC_ORIGIN) / n
    x0 = max(0, min(n - 1, int(math.floor((left + _WEB_MERC_ORIGIN) / tile_m))))
    x1 = max(0, min(n - 1, int(math.floor((right + _WEB_MERC_ORIGIN) / tile_m))))
    y0 = max(0, min(n - 1, int(math.floor((_WEB_MERC_ORIGIN - top) / tile_m))))
    y1 = max(0, min(n - 1, int(math.floor((_WEB_MERC_ORIGIN - bottom) / tile_m))))
    return x0, x1, y0, y1


def _render_tile_batch(args: tuple[str, list[tuple[int, int, int]], int]) -> list[tuple[int, int, int, bytes]]:
    tif_path, coords, quality = args
    out: list[tuple[int, int, int, bytes]] = []
    with rasterio.open(tif_path) as ds:
        has_alpha = ds.count >= 4
        for z, x, y in coords:
            minx, miny, maxx, maxy = _tile_xy_to_3857_bounds(z, x, y)
            win = win_from_bounds(minx, miny, maxx, maxy, transform=ds.transform)
            data = ds.read(
                indexes=[1, 2, 3, 4] if has_alpha else [1, 2, 3],
                window=win,
                out_shape=(4 if has_alpha else 3, 256, 256),
                boundless=True,
                fill_value=0,
                resampling=Resampling.bilinear,
            )
            if has_alpha:
                alpha = data[3]
                if not alpha.any():
                    continue
                if alpha.all() and alpha.min() == 255:
                    pil = Image.fromarray(np.transpose(data[:3], (1, 2, 0)), mode="RGB")
                else:
                    pil = Image.fromarray(np.transpose(data, (1, 2, 0)), mode="RGBA")
            else:
                if not data.any():
                    continue
                pil = Image.fromarray(np.transpose(data, (1, 2, 0)), mode="RGB")
            buf = io.BytesIO()
            pil.save(buf, format="WEBP", quality=quality, method=1)
            tms_y = (1 << z) - 1 - y
            out.append((z, x, tms_y, buf.getvalue()))
    return out


def pack_ortho_pmtiles(
    src_raster: Path,
    out_pmtiles: Path,
    *,
    tmp_dir: Path,
    quality: int = 82,
    max_zoom: int = 21,
    min_zoom: int = 10,
    threads: int = 12,
    force: bool = False,
) -> dict[str, Any]:
    """Convert any GeoTIFF/GPKG raster -> WebP EPSG:3857 PMTiles v3 archive using 12-core parallel workers."""
    meta_path = out_pmtiles.with_suffix(".json")
    sig = _sha256_head(src_raster)
    if not force and out_pmtiles.is_file() and meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("source_sig") == sig:
                old["skipped"] = True
                return old
        except Exception:
            pass

    t0 = time.monotonic()
    out_pmtiles.parent.mkdir(parents=True, exist_ok=True)
    work = tmp_dir / f"ortho_{out_pmtiles.stem}_{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    try:
        bounds, src_w, src_h = get_raster_wgs84_bounds(src_raster)
        warped_tif = work / "warped_3857.tif"
        mbtiles_path = work / "tiles.mbtiles"

        # 1. Fast multi-threaded warp to EPSG:3857 on NVMe scratch (~3-6s)
        _run([
            "gdalwarp",
            "-t_srs", "EPSG:3857",
            "-r", "bilinear",
            "-dstalpha",
            "-multi",
            "-wo", f"NUM_THREADS={threads}",
            "-co", "TILED=YES",
            "-co", "BLOCKXSIZE=256",
            "-co", "BLOCKYSIZE=256",
            "-co", "COMPRESS=NONE",
            "-co", "BIGTIFF=YES",
            str(src_raster),
            str(warped_tif),
        ])

        # 2. Build fast internal overviews on NVMe (~2-4s) so lower zooms read instantly
        _run([
            "gdaladdo",
            "-r", "average",
            "--config", "GDAL_NUM_THREADS", str(threads),
            str(warped_tif),
            "2", "4", "8", "16", "32", "64",
        ])

        with rasterio.open(warped_tif) as ds:
            wb = ds.bounds
            res_m = min(abs(ds.transform.a), abs(ds.transform.e))
        # Exact native Web Mercator zoom without 2x upsampling bloat
        native_z = int(round(math.log2(156543.03392 / max(0.02, res_m))))
        eff_max_z = max(min_zoom, min(max_zoom, native_z))

        # 3. Enumerate all tile coordinates across min_zoom..eff_max_z
        all_coords: list[tuple[int, int, int]] = []
        for z in range(min_zoom, eff_max_z + 1):
            x0, x1, y0, y1 = _3857_to_tile_range(z, wb.left, wb.bottom, wb.right, wb.top)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    all_coords.append((z, x, y))

        # Partition into batches for ProcessPoolExecutor
        batch_size = max(32, min(256, len(all_coords) // max(1, threads * 4) + 1))
        batches = [
            (str(warped_tif), all_coords[i:i + batch_size], quality)
            for i in range(0, len(all_coords), batch_size)
        ]

        # 4. Create MBTiles SQLite and populate in parallel
        conn = sqlite3.connect(str(mbtiles_path))
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("CREATE TABLE metadata (name TEXT, value TEXT)")
        conn.execute("CREATE TABLE tiles (zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB)")
        conn.execute("CREATE UNIQUE INDEX tile_index ON tiles (zoom_level, tile_column, tile_row)")
        conn.executemany("INSERT INTO metadata VALUES (?, ?)", [
            ("name", out_pmtiles.stem),
            ("format", "webp"),
            ("type", "overlay"),
            ("bounds", ",".join(f"{v:.7f}" for v in bounds)),
            ("minzoom", str(min_zoom)),
            ("maxzoom", str(eff_max_z)),
        ])

        written_tiles = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=threads) as ex:
            for rows in ex.map(_render_tile_batch, batches):
                if rows:
                    conn.executemany("INSERT INTO tiles VALUES (?, ?, ?, ?)", rows)
                    written_tiles += len(rows)
        conn.commit()
        conn.close()

        # 5. Convert MBTiles -> single-file PMTiles v3 (~1s)
        tmp_out = out_pmtiles.with_suffix(".pmtiles.tmp")
        _run(["pmtiles", "convert", str(mbtiles_path), str(tmp_out)])
        tmp_out.replace(out_pmtiles)

        meta = {
            "source": str(src_raster),
            "source_sig": sig,
            "pmtiles": out_pmtiles.name,
            "bytes": out_pmtiles.stat().st_size,
            "tiles": written_tiles,
            "bounds": bounds,
            "src_width": src_w,
            "src_height": src_h,
            "minzoom": min_zoom,
            "maxzoom": eff_max_z,
            "format": "webp",
            "quality": quality,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _encode_one_ktx2(
    src_png: Path,
    dst_ktx2: Path,
    *,
    max_edge: int,
    tmp_dir: Path,
    ktx_mode: str = "etc1s",
    qlevel: int = 255,
    uastc_quality: int = 1,
    zcmp: int = 12,
) -> tuple[str, int]:
    """Resize (if max_edge > 0) and encode one PNG atlas -> KTX2 Basis Universal (ETC1S or UASTC) + mipmaps."""
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    if dst_ktx2.is_file() and dst_ktx2.stat().st_size > 0:
        return dst_ktx2.name, dst_ktx2.stat().st_size
    input_png = src_png
    resized_tmp: Optional[Path] = None
    if max_edge > 0:
        with Image.open(src_png) as im:
            if max(im.size) > max_edge:
                im = im.convert("RGB")
                im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                resized_tmp = tmp_dir / f"{src_png.stem}_{max_edge}_{os.getpid()}.png"
                im.save(resized_tmp, format="PNG", compress_level=1)
                input_png = resized_tmp
    try:
        tmp_ktx = dst_ktx2.with_suffix(".ktx2.tmp")
        if ktx_mode == "uastc":
            cmd = [
                "toktx", "--t2", "--encode", "uastc",
                "--uastc_quality", str(uastc_quality),
                "--uastc_rdo_l", "1.8",
                "--zcmp", str(zcmp),
                "--genmipmap", "--assign_oetf", "srgb",
                "--threads", "2",
                str(tmp_ktx), str(input_png),
            ]
        else:
            cmd = [
                "toktx", "--t2", "--encode", "etc1s",
                "--clevel", "1",
                "--qlevel", str(qlevel),
                "--genmipmap", "--assign_oetf", "srgb",
                "--threads", "2",
                str(tmp_ktx), str(input_png),
            ]
        _run(cmd)
        tmp_ktx.replace(dst_ktx2)
        return dst_ktx2.name, dst_ktx2.stat().st_size
    finally:
        if resized_tmp is not None:
            resized_tmp.unlink(missing_ok=True)


def _box_from_bounds(b: list[float]) -> list[float]:
    """Convert [minx, miny, minz, maxx, maxy, maxz] -> 3D Tiles boundingVolume.box (12 floats)."""
    cx = (b[0] + b[3]) * 0.5
    cy = (b[1] + b[4]) * 0.5
    cz = (b[2] + b[5]) * 0.5
    hx = max(0.5, (b[3] - b[0]) * 0.5)
    hy = max(0.5, (b[4] - b[1]) * 0.5)
    hz = max(0.5, (b[5] - b[2]) * 0.5)
    return [
        round(cx, 3), round(cy, 3), round(cz, 3),
        round(hx, 3), 0.0, 0.0,
        0.0, round(hy, 3), 0.0,
        0.0, 0.0, round(hz, 3),
    ]


def _patch_glb_textures_basisu(glb_path: Path) -> None:
    """Ensure gltfpack output retains KHR_texture_basisu on external .ktx2 image URIs."""
    data = glb_path.read_bytes()
    if len(data) < 28 or data[:4] != b"glTF":
        return
    json_len = int.from_bytes(data[12:16], "little")
    json_chunk = data[20:20 + json_len]
    bin_rest = data[20 + json_len:]
    gltf = json.loads(json_chunk.decode("utf-8"))

    images = gltf.get("images") or []
    has_ktx = any(str(im.get("uri", "")).endswith(".ktx2") for im in images)
    if has_ktx:
        ext_used = gltf.setdefault("extensionsUsed", [])
        ext_req = gltf.setdefault("extensionsRequired", [])
        if "KHR_texture_basisu" not in ext_used:
            ext_used.append("KHR_texture_basisu")
        if "KHR_texture_basisu" not in ext_req:
            ext_req.append("KHR_texture_basisu")
        for im in images:
            if str(im.get("uri", "")).endswith(".ktx2"):
                im["mimeType"] = "image/ktx2"
        for tex in gltf.get("textures") or []:
            src_idx = tex.pop("source", None)
            if src_idx is not None:
                tex.setdefault("extensions", {})["KHR_texture_basisu"] = {"source": src_idx}

    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(new_json) % 4 != 0:
        new_json += b" "
    total_len = 12 + 8 + len(new_json) + len(bin_rest)
    out = bytearray()
    out += b"glTF"
    out += (2).to_bytes(4, "little")
    out += total_len.to_bytes(4, "little")
    out += len(new_json).to_bytes(4, "little")
    out += b"JSON"
    out += new_json
    out += bin_rest
    glb_path.write_bytes(bytes(out))


def _gltfpack_one(
    src_glb: Path,
    dst_glb: Path,
    *,
    simplify: Optional[float] = None,
    aggressive: bool = False,
) -> tuple[str, int]:
    """Compress & optionally simplify one .glb using meshoptimizer gltfpack (-cc)."""
    dst_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_glb.with_name(f".{dst_glb.stem}.tmp.glb")
    cmd = ["gltfpack", "-i", str(src_glb), "-o", str(tmp_out), "-cc", "-tr", "-vpf", "-vt", "14", "-kn", "-km", "-ke"]
    # Note: -vpf keeps full float32 positions so adjacent spatial tiles have ZERO quantization cracks,
    # -tr keeps external textures/*.ktx2 URIs intact, and -cc applies full EXT_meshopt_compression!
    if simplify is not None:
        if aggressive:
            cmd += ["-si", f"{simplify:.4f}", "-sv", "-slb", "-se", "0.03"]
        else:
            cmd += ["-si", f"{simplify:.4f}", "-sv", "-slb", "-se", "0.02"]
    _run(cmd)
    _patch_glb_textures_basisu(tmp_out)
    tmp_out.replace(dst_glb)
    return dst_glb.name, dst_glb.stat().st_size


def pack_mesh_3dtiles(
    obj_path: Path,
    out_dir: Path,
    *,
    tmp_dir: Path,
    grid_n: int = 4,
    l2_tex_max: int = 4096,
    l1_tex_max: int = 1024,
    l0_tex_max: int = 512,
    workers: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    """Convert textured OBJ + N x PNG -> 3D Tiles 1.1 HLOD quadtree with Meshopt + KTX2/UASTC."""
    tileset_path = out_dir / "tileset.json"
    meta_path = out_dir / "mesh_meta.json"
    sig = _sha256_head(obj_path)
    if not force and tileset_path.is_file() and meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("source_sig") == sig:
                old["skipped"] = True
                return old
        except Exception:
            pass

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    work = tmp_dir / f"mesh_{out_dir.parent.name}_{out_dir.name}_{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    try:
        # 1. C++ obj2tiles splits OBJ into raw_l0.glb, raw_l1_*.glb, raw_l2_*.glb in ~1.5-3s
        _run([
            "obj2tiles",
            str(obj_path),
            str(work),
            str(grid_n),
            "textures/",
            "textures_l1/",
            "textures_l0/",
        ])
        split_man = json.loads((work / "split_manifest.json").read_text(encoding="utf-8"))
        tex_src_dir = obj_path.parent

        # 2. Encode KTX2/Basis UASTC textures at 3 resolutions in parallel:
        #    - textures/    (L2 leaf: native up to 4096px)
        #    - textures_l1/ (L1 mid: 1024px -> 16x smaller VRAM)
        #    - textures_l0/ (L0 root: 512px -> 64x smaller VRAM, ~2.5 MB total!)
        tex_jobs: list[tuple[Path, Path, int, int]] = []
        seen_pngs: set[str] = set()
        for mat in split_man.get("materials", []):
            png_name = mat.get("png", "")
            ktx_name = mat.get("ktx2", "")
            if not png_name or not ktx_name or png_name in seen_pngs:
                continue
            src_png = tex_src_dir / png_name
            if not src_png.is_file():
                continue
            seen_pngs.add(png_name)
            tex_jobs.append((src_png, out_dir / "textures" / ktx_name, l2_tex_max, 255))
            tex_jobs.append((src_png, out_dir / "textures_l1" / ktx_name, l1_tex_max, 220))
            tex_jobs.append((src_png, out_dir / "textures_l0" / ktx_name, l0_tex_max, 200))

        tex_bytes = {"l2": 0, "l1": 0, "l0": 0}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, min(6, workers))) as ex:
            futs = {}
            for src_png, dst_ktx, max_e, ql in tex_jobs:
                fut = ex.submit(_encode_one_ktx2, src_png, dst_ktx, max_edge=max_e, tmp_dir=work, ktx_mode="etc1s", qlevel=ql)
                tier = "l2" if dst_ktx.parent.name == "textures" else ("l1" if dst_ktx.parent.name == "textures_l1" else "l0")
                futs[fut] = tier
            for fut in concurrent.futures.as_completed(futs):
                _, sz = fut.result()
                tex_bytes[futs[fut]] += sz

        # 3. Meshopt-compress & simplify GLBs in parallel via gltfpack
        glb_jobs: list[tuple[Path, Path, Optional[float], str]] = []
        l0_info = split_man["l0"]
        glb_jobs.append((work / l0_info["file"], out_dir / "l0.glb", 0.12, "l0"))

        l1_items = split_man.get("l1", [])
        for it in l1_items:
            dst_name = f"l1_{it['mx']}_{it['my']}.glb"
            it["opt_file"] = dst_name
            glb_jobs.append((work / it["file"], out_dir / dst_name, 0.35, "l1"))

        l2_items = split_man.get("l2", [])
        for it in l2_items:
            dst_name = f"l2_{it['ix']}_{it['iy']}.glb"
            it["opt_file"] = dst_name
            glb_jobs.append((work / it["file"], out_dir / dst_name, None, "l2"))

        glb_bytes = {"l0": 0, "l1": 0, "l2": 0}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, workers)) as ex:
            futs = {
                ex.submit(_gltfpack_one, s, d, simplify=simp, aggressive=(tier == "l0")): tier
                for s, d, simp, tier in glb_jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                _, sz = fut.result()
                glb_bytes[futs[fut]] += sz

        # 4. Assemble OGC 3D Tiles 1.1 tileset.json (gltfUpAxis: Z, REPLACE refinement)
        gb = split_man["bounds"]
        diag = math.sqrt((gb[3] - gb[0]) ** 2 + (gb[4] - gb[1]) ** 2 + (gb[5] - gb[2]) ** 2)

        l1_children = []
        for it1 in l1_items:
            kids = []
            for it2 in l2_items:
                if it2["mx"] == it1["mx"] and it2["my"] == it1["my"]:
                    kids.append({
                        "boundingVolume": {"box": _box_from_bounds(it2["bounds"])},
                        "geometricError": 0.0,
                        "content": {"uri": it2["opt_file"]},
                    })
            l1_children.append({
                "boundingVolume": {"box": _box_from_bounds(it1["bounds"])},
                "geometricError": round(max(1.5, diag * 0.008), 3),
                "refine": "REPLACE",
                "content": {"uri": it1["opt_file"]},
                "children": kids,
            })

        tileset = {
            "asset": {
                "version": "1.1",
                "gltfUpAxis": "Z",
                "generator": "scene-recon-viewer-pack",
            },
            "geometricError": round(max(40.0, diag * 0.15), 3),
            "root": {
                "boundingVolume": {"box": _box_from_bounds(gb)},
                "geometricError": round(max(12.0, diag * 0.035), 3),
                "refine": "REPLACE",
                "content": {"uri": "l0.glb"},
                "children": l1_children,
            },
        }
        tmp_ts = tileset_path.with_suffix(".json.tmp")
        tmp_ts.write_text(json.dumps(tileset, indent=2) + "\n", encoding="utf-8")
        tmp_ts.replace(tileset_path)

        total_bytes = sum(tex_bytes.values()) + sum(glb_bytes.values()) + tileset_path.stat().st_size
        first_frame_bytes = glb_bytes["l0"] + tex_bytes["l0"]
        meta = {
            "source": str(obj_path),
            "source_sig": sig,
            "tileset": "tileset.json",
            "verts": split_man["verts"],
            "faces": split_man["faces"],
            "n_materials": len(seen_pngs),
            "bounds_local": gb,
            "grid_n": grid_n,
            "n_l1_tiles": len(l1_items),
            "n_l2_tiles": len(l2_items),
            "glb_bytes": glb_bytes,
            "tex_bytes": tex_bytes,
            "first_frame_bytes": first_frame_bytes,
            "total_bytes": total_bytes,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        shutil.rmtree(work, ignore_errors=True)


def pack_variant(
    *,
    site: str,
    variant: str,
    cache_root: Path,
    tmp_dir: Path,
    ortho_path: Optional[Path] = None,
    obj_path: Optional[Path] = None,
    coords_path: Optional[Path] = None,
    reference_raster: Optional[Path] = None,
    label: str = "",
    site_label: str = "",
    ept_url: Optional[str] = None,
    shots_path: Optional[Path] = None,
    mesh_sha256: str = "",
    threads: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    """Pack one site/variant (and optionally site reference ortho) into cache_root."""
    site_dir = cache_root / "sites" / site
    var_dir = site_dir / "variants" / variant
    var_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "site": site,
        "site_label": site_label or site.replace("_", " ").title(),
        "variant": variant,
        "label": label or variant,
        "mesh_sha256": mesh_sha256,
        "packed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if coords_path and coords_path.is_file():
        origin = read_utm_origin(coords_path)
        if origin:
            result["origin_utm"] = origin

    if reference_raster and reference_raster.is_file():
        ref_out = site_dir / "reference.pmtiles"
        print(f"[pack] {site}/reference -> {ref_out}", flush=True)
        result["reference"] = pack_ortho_pmtiles(
            reference_raster, ref_out, tmp_dir=tmp_dir, quality=80, max_zoom=18, threads=threads, force=force
        )

    if ortho_path and ortho_path.is_file():
        ortho_out = var_dir / "ortho.pmtiles"
        print(f"[pack] {site}/{variant}/ortho -> {ortho_out}", flush=True)
        result["ortho"] = pack_ortho_pmtiles(
            ortho_path, ortho_out, tmp_dir=tmp_dir, quality=82, max_zoom=21, threads=threads, force=force
        )

    if obj_path and obj_path.is_file():
        mesh_out = var_dir / "mesh"
        print(f"[pack] {site}/{variant}/mesh -> {mesh_out}", flush=True)
        result["mesh"] = pack_mesh_3dtiles(
            obj_path, mesh_out, tmp_dir=tmp_dir, grid_n=4, workers=threads, force=force
        )

    if ept_url:
        result["ept_url"] = ept_url
    if shots_path and shots_path.is_file():
        shots_dst = var_dir / "shots.geojson"
        if shots_path.resolve() != shots_dst.resolve():
            shutil.copy2(shots_path, shots_dst)
        result["shots_source"] = str(shots_dst)

    manifest_path = var_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)
    return result


def pack_from_webodm_catalog(
    webodm_media: Path,
    cache_root: Path,
    tmp_dir: Path,
    *,
    only_latest: bool = True,
    sites_filter: Optional[set[str]] = None,
    threads: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Pack sites discovered in WebODM's review-sites/sites.json without copying raw assets."""
    sites_json = webodm_media / "review-sites" / "sites.json"
    data = json.loads(sites_json.read_text(encoding="utf-8"))
    results = []
    for s in data.get("sites", []):
        sid = s["site"]
        if sites_filter and sid not in sites_filter:
            continue
        proj = s["project"]
        tasks = s.get("tasks", {})

        ref_raster = None
        if "reference" in tasks:
            cand = webodm_media / "project" / str(proj) / "task" / tasks["reference"]["id"] / "assets" / "odm_orthophoto" / "odm_orthophoto.tif"
            if cand.is_file():
                ref_raster = cand

        # Pick which variants to pack
        var_keys = [k for k in tasks.keys() if k != "reference"]
        if only_latest:
            chosen = None
            for pref in ("odm_v2_tier2_hardened", "odm_v2_tier2", "odm_v2_main", "scan"):
                if pref in var_keys:
                    chosen = pref
                    break
            var_keys = [chosen] if chosen else var_keys[-1:]

        for vk in var_keys:
            t = tasks[vk]
            tid = t["id"]
            adir = webodm_media / "project" / str(proj) / "task" / tid / "assets"
            ortho = adir / "odm_orthophoto" / "odm_orthophoto.tif"
            obj = adir / "odm_texturing" / "odm_textured_model_geo.obj"
            coords = adir / "odm_georeferencing" / "coords.txt"
            if not coords.is_file():
                coords = adir / "odm_georeferencing" / "odm_georeferencing_model_geo.txt"
            shots = adir / "odm_report" / "shots.geojson"
            ept = adir / "entwine_pointcloud" / "ept.json"
            ept_url = f"/webodm-assets/project/{proj}/task/{tid}/assets/entwine_pointcloud/ept.json" if ept.is_file() else None

            res = pack_variant(
                site=sid,
                variant=vk,
                cache_root=cache_root,
                tmp_dir=tmp_dir,
                ortho_path=ortho if ortho.is_file() else None,
                obj_path=obj if obj.is_file() else None,
                coords_path=coords if coords.is_file() else None,
                reference_raster=ref_raster,
                label=t.get("label") or t.get("name") or vk,
                site_label=s.get("label") or sid.title(),
                ept_url=ept_url,
                shots_path=shots if shots.is_file() else None,
                threads=threads,
                force=force,
            )
            results.append(res)
            ref_raster = None  # Pack reference once per site
    return results


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Pack reconstruction outputs into Recon Viewer v2 streaming cache")
    ap.add_argument("--cache-dir", default="/cache", help="Output streaming cache directory")
    ap.add_argument("--tmp-dir", default="/tmp-work", help="Temporary scratch directory (prefer NVMe)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force", action="store_true")

    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cat = sub.add_parser("catalog", help="Pack sites from WebODM sites.json")
    p_cat.add_argument("--webodm-media", default="/webodm-media")
    p_cat.add_argument("--all-variants", action="store_true", help="Pack all variants instead of latest per site")
    p_cat.add_argument("--sites", nargs="*", help="Optional subset of site slugs")

    p_ws = sub.add_parser("workspace", help="Pack a single odm_v2 workspace directly")
    p_ws.add_argument("--workspace", required=True)
    p_ws.add_argument("--site", required=True)
    p_ws.add_argument("--site-label", default="")
    p_ws.add_argument("--variant", default="odm_v2_main")
    p_ws.add_argument("--label", default="")
    p_ws.add_argument("--reference-ortho", default="")

    args = ap.parse_args(argv)
    cache_dir = Path(args.cache_dir)
    tmp_dir = Path(args.tmp_dir)

    if args.cmd == "catalog":
        res = pack_from_webodm_catalog(
            Path(args.webodm_media),
            cache_dir,
            tmp_dir,
            only_latest=not args.all_variants,
            sites_filter=set(args.sites) if args.sites else None,
            threads=args.threads,
            force=args.force,
        )
        print(json.dumps({"packed": len(res), "sites": [r["site"] + "/" + r["variant"] for r in res]}, indent=2))
    elif args.cmd == "workspace":
        ws = Path(args.workspace).resolve()
        odm = ws / "odm_input"
        prov_p = odm / "provenance.json"
        mesh_sha = json.loads(prov_p.read_text()).get("mesh_sha256", "") if prov_p.is_file() else ""
        coords = odm / "odm_georeferencing" / "coords.txt"
        if not coords.is_file():
            coords = odm / "odm_georeferencing" / "odm_georeferencing_model_geo.txt"
        res = pack_variant(
            site=args.site,
            variant=args.variant,
            cache_root=cache_dir,
            tmp_dir=tmp_dir,
            ortho_path=odm / "odm_orthophoto" / "odm_orthophoto.tif",
            obj_path=odm / "odm_texturing" / "odm_textured_model_geo.obj",
            coords_path=coords,
            reference_raster=Path(args.reference_ortho) if args.reference_ortho else None,
            label=args.label or args.variant,
            site_label=args.site_label or args.site.replace("_", " ").title(),
            shots_path=odm / "odm_report" / "shots.geojson",
            mesh_sha256=mesh_sha,
            threads=args.threads,
            force=args.force,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

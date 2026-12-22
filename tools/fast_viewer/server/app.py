#!/usr/bin/env python3
"""Lightweight FastAPI backend for Recon Viewer v2.

Nginx serves all hot-path static & Range assets directly (SPA, PMTiles, 3D Tiles GLBs,
KTX2 textures, Entwine EPT octrees, flight MP4/JPGs) at <1 ms and 0% Python CPU.

This micro-server handles only:
  - GET /api/catalog                                  -> Unified 7-site + all-variant catalog (in-memory cached)
  - GET /api/flights/{site}                           -> Rewritten synthetic flights video catalog
  - GET /api/tiles/{site}/{variant}/{z}/{x}/{y}.webp  -> Disk-cached rio-tiler fallback for any un-packed COG
  - GET /api/shots/{site}/{variant}                   -> Registered camera poses in local UTM Z-up coords
  - GET /api/camera-image/{site}/{variant}/{filename} -> Fast resized JPEG preview of original drone frame
  - GET /api/health                                   -> Health & cache summary
"""

from __future__ import annotations

import io
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from PIL import Image
import rasterio
from rasterio.warp import transform_bounds
from rio_tiler.errors import TileOutsideBounds
from rio_tiler.io import Reader as COGReader

CACHE_DIR = Path(os.environ.get("FAST_VIEWER_CACHE", "/cache"))
WEBODM_MEDIA = Path(os.environ.get("WEBODM_MEDIA", "/webodm-media"))
RECON_DATA = Path(os.environ.get("RECON_DATA", "/recon-data"))
EXPERIMENTS_DIR = Path(os.environ.get("EXPERIMENTS_DIR", "/webodm-experiments"))
TILE_CACHE_DIR = Path(os.environ.get("TILE_CACHE_DIR", "/tmp-work/tile-cache"))

TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Recon Viewer v2 API", docs_url=None, redoc_url=None)

_catalog_cache: dict[str, Any] = {"mtime": 0.0, "payload": None}


def _read_origin_utm(coords_path: Path) -> Optional[list[float]]:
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


@lru_cache(maxsize=256)
def _raster_wgs84_bounds(raster_path_str: str) -> Optional[list[float]]:
    p = Path(raster_path_str)
    if not p.is_file():
        return None
    try:
        with rasterio.open(p) as ds:
            b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=8)
            return [round(float(x), 7) for x in b]
    except Exception:
        return None


def _discover_catalog_mtime() -> float:
    m = 0.0
    for cand in [
        WEBODM_MEDIA / "review-sites" / "sites.json",
        CACHE_DIR / "sites",
    ]:
        if cand.exists():
            m = max(m, cand.stat().st_mtime)
    if (CACHE_DIR / "sites").is_dir():
        for mf in (CACHE_DIR / "sites").glob("*/variants/*/manifest.json"):
            m = max(m, mf.stat().st_mtime)
        for rf in (CACHE_DIR / "sites").glob("*/reference.json"):
            m = max(m, rf.stat().st_mtime)
    return m


def _build_catalog() -> dict[str, Any]:
    sites_map: dict[str, dict[str, Any]] = {}
    site_order: list[str] = []

    # 1. Load all sites & variants from WebODM sites.json (zero duplication, full historical parity)
    webodm_sites_file = WEBODM_MEDIA / "review-sites" / "sites.json"
    if webodm_sites_file.is_file():
        raw = json.loads(webodm_sites_file.read_text(encoding="utf-8"))
        for s in raw.get("sites", []):
            sid = s["site"]
            proj = s["project"]
            site_order.append(sid)
            s_entry: dict[str, Any] = {
                "site": sid,
                "label": s.get("label") or sid.replace("_", " ").title(),
                "project": proj,
                "has_flights": (CACHE_DIR / "videos" / sid / f"{sid}-videos.json").is_file()
                    or (WEBODM_MEDIA / "review-sites" / f"{sid}-videos.json").is_file(),
                "reference": None,
                "variants": {},
            }

            tasks = s.get("tasks", {})
            # Reference ortho
            if "reference" in tasks:
                rt = tasks["reference"]
                rid = rt["id"]
                ref_pm = CACHE_DIR / "sites" / sid / "reference.pmtiles"
                ref_meta_p = CACHE_DIR / "sites" / sid / "reference.json"
                ref_tif = WEBODM_MEDIA / "project" / str(proj) / "task" / rid / "assets" / "odm_orthophoto" / "odm_orthophoto.tif"
                if ref_pm.is_file() and ref_meta_p.is_file():
                    rm = json.loads(ref_meta_p.read_text(encoding="utf-8"))
                    s_entry["reference"] = {
                        "id": rid,
                        "name": rt.get("name", "Reference ortho"),
                        "mode": "pmtiles",
                        "pmtiles_url": f"/cache/sites/{sid}/reference.pmtiles?v={rm.get('bytes', 0)}",
                        "bounds": rm.get("bounds"),
                        "minzoom": rm.get("minzoom", 10),
                        "maxzoom": rm.get("maxzoom", 20),
                        "source_tif": str(ref_tif),
                    }
                elif ref_tif.is_file():
                    s_entry["reference"] = {
                        "id": rid,
                        "name": rt.get("name", "Reference ortho"),
                        "mode": "dynamic",
                        "tile_url": f"/api/tiles/{sid}/reference/{{z}}/{{x}}/{{y}}.webp",
                        "bounds": _raster_wgs84_bounds(str(ref_tif)),
                        "minzoom": 10,
                        "maxzoom": 21,
                        "source_tif": str(ref_tif),
                    }

            # All reconstruction variants
            for vk, t in tasks.items():
                if vk == "reference":
                    continue
                tid = t["id"]
                adir = WEBODM_MEDIA / "project" / str(proj) / "task" / tid / "assets"
                ortho_tif = adir / "odm_orthophoto" / "odm_orthophoto.tif"
                obj_file = adir / "odm_texturing" / "odm_textured_model_geo.obj"
                mtl_file = adir / "odm_texturing" / "odm_textured_model_geo.mtl"
                ept_file = adir / "entwine_pointcloud" / "ept.json"
                shots_file = adir / "odm_report" / "shots.geojson"
                coords_file = adir / "odm_georeferencing" / "coords.txt"
                if not coords_file.is_file():
                    coords_file = adir / "odm_georeferencing" / "odm_georeferencing_model_geo.txt"

                origin_utm = _read_origin_utm(coords_file)

                # Check if fast packed artifacts exist in /cache
                vdir = CACHE_DIR / "sites" / sid / "variants" / vk
                v_ortho_pm = vdir / "ortho.pmtiles"
                v_ortho_meta = vdir / "ortho.json"
                v_tileset = vdir / "mesh" / "tileset.json"
                v_mesh_meta = vdir / "mesh" / "mesh_meta.json"

                ortho_info: Optional[dict[str, Any]] = None
                if v_ortho_pm.is_file() and v_ortho_meta.is_file():
                    om = json.loads(v_ortho_meta.read_text(encoding="utf-8"))
                    ortho_info = {
                        "mode": "pmtiles",
                        "pmtiles_url": f"/cache/sites/{sid}/variants/{vk}/ortho.pmtiles?v={om.get('bytes', 0)}",
                        "bounds": om.get("bounds"),
                        "minzoom": om.get("minzoom", 11),
                        "maxzoom": om.get("maxzoom", 21),
                        "bytes": om.get("bytes", 0),
                    }
                elif ortho_tif.is_file():
                    ortho_info = {
                        "mode": "dynamic",
                        "tile_url": f"/api/tiles/{sid}/{vk}/{{z}}/{{x}}/{{y}}.webp",
                        "bounds": _raster_wgs84_bounds(str(ortho_tif)),
                        "minzoom": 11,
                        "maxzoom": 22,
                    }

                mesh_info: Optional[dict[str, Any]] = None
                if v_tileset.is_file() and v_mesh_meta.is_file():
                    mm = json.loads(v_mesh_meta.read_text(encoding="utf-8"))
                    mesh_info = {
                        "mode": "3dtiles",
                        "tileset_url": f"/cache/sites/{sid}/variants/{vk}/mesh/tileset.json?v={mm.get('total_bytes', 0)}",
                        "bounds_local": mm.get("bounds_local"),
                        "faces": mm.get("faces"),
                        "n_materials": mm.get("n_materials"),
                        "first_frame_bytes": mm.get("first_frame_bytes"),
                        "total_bytes": mm.get("total_bytes"),
                    }
                elif obj_file.is_file():
                    mesh_info = {
                        "mode": "obj_fallback",
                        "obj_url": f"/webodm-assets/project/{proj}/task/{tid}/assets/odm_texturing/odm_textured_model_geo.obj",
                        "mtl_url": f"/webodm-assets/project/{proj}/task/{tid}/assets/odm_texturing/odm_textured_model_geo.mtl" if mtl_file.is_file() else None,
                        "tex_base_url": f"/webodm-assets/project/{proj}/task/{tid}/assets/odm_texturing/",
                    }

                # Dvira native 4K material hot-swap parity
                native_4k_materials: list[dict[str, str]] = []
                if sid == "dvira" and vk in ("textureangle85", "componentreview85", "texturefillconfirmed"):
                    nat_dir = EXPERIMENTS_DIR / "dvira-texture-angle" / "native-source" / "odm_texturing"
                    if nat_dir.is_dir():
                        for i in range(11):
                            fname = f"odm_textured_model_geo_material{i:04d}_map_Kd.png"
                            if (nat_dir / fname).is_file():
                                native_4k_materials.append({
                                    "name": fname,
                                    "label": f"4K · Material {i}",
                                    "url": f"/experiments/dvira-texture-angle/native-source/odm_texturing/{fname}",
                                })

                ept_info = None
                if ept_file.is_file():
                    ept_info = {
                        "mode": "ept",
                        "ept_url": f"/webodm-assets/project/{proj}/task/{tid}/assets/entwine_pointcloud/ept.json",
                    }
                copc_file = vdir / "cloud.copc.laz"
                if copc_file.is_file():
                    ept_info = {
                        "mode": "copc",
                        "copc_url": f"/cache/sites/{sid}/variants/{vk}/cloud.copc.laz",
                    }

                s_entry["variants"][vk] = {
                    "key": vk,
                    "id": tid,
                    "name": t.get("name") or vk,
                    "label": t.get("label") or t.get("name") or vk,
                    "cloud_role": t.get("cloud_role"),
                    "packed": bool(v_ortho_pm.is_file() and v_tileset.is_file()),
                    "origin_utm": origin_utm,
                    "ortho": ortho_info,
                    "mesh": mesh_info,
                    "pointcloud": ept_info,
                    "has_shots": shots_file.is_file(),
                    "shots_url": f"/api/shots/{sid}/{vk}" if shots_file.is_file() else None,
                    "native_4k_materials": native_4k_materials,
                    "_ortho_tif": str(ortho_tif) if ortho_tif.is_file() else None,
                    "_shots_file": str(shots_file) if shots_file.is_file() else None,
                    "_task_dir": str(adir.parent),
                }

            # Choose sensible default variant (prefer packed Tier 2 Hardened / Tier 2 / scan)
            vkeys = list(s_entry["variants"].keys())
            default_var = vkeys[0] if vkeys else ""
            for pref in ("odm_v2_tier2_hardened", "odm_v2_tier2", "odm_v2_main", "scan"):
                if pref in s_entry["variants"]:
                    default_var = pref
                    break
            s_entry["default_variant"] = default_var
            sites_map[sid] = s_entry

    # 2. Also merge any standalone fast-viewer-only sites/variants packed directly into /cache/sites/
    cache_sites_dir = CACHE_DIR / "sites"
    if cache_sites_dir.is_dir():
        for sdir in sorted(cache_sites_dir.iterdir()):
            if not sdir.is_dir():
                continue
            sid = sdir.name
            vroot = sdir / "variants"
            if not vroot.is_dir():
                continue
            for vdir in sorted(vroot.iterdir()):
                mf = vdir / "manifest.json"
                if not mf.is_file():
                    continue
                man = json.loads(mf.read_text(encoding="utf-8"))
                vk = man.get("variant") or vdir.name
                if sid not in sites_map:
                    site_order.append(sid)
                    sites_map[sid] = {
                        "site": sid,
                        "label": man.get("site_label") or sid.replace("_", " ").title(),
                        "project": None,
                        "has_flights": (CACHE_DIR / "videos" / sid / f"{sid}-videos.json").is_file()
                            or (WEBODM_MEDIA / "review-sites" / f"{sid}-videos.json").is_file(),
                        "reference": None,
                        "variants": {},
                        "default_variant": vk,
                    }
                    ref_pm = sdir / "reference.pmtiles"
                    ref_meta = sdir / "reference.json"
                    if ref_pm.is_file() and ref_meta.is_file():
                        rm = json.loads(ref_meta.read_text(encoding="utf-8"))
                        sites_map[sid]["reference"] = {
                            "mode": "pmtiles",
                            "pmtiles_url": f"/cache/sites/{sid}/reference.pmtiles?v={rm.get('bytes', 0)}",
                            "bounds": rm.get("bounds"),
                            "minzoom": rm.get("minzoom", 10),
                            "maxzoom": rm.get("maxzoom", 20),
                        }
                if vk not in sites_map[sid]["variants"]:
                    om = man.get("ortho")
                    mm = man.get("mesh")
                    copc_file = vdir / "cloud.copc.laz"
                    pc_asset = None
                    if copc_file.is_file():
                        pc_asset = {
                            "mode": "copc",
                            "copc_url": f"/cache/sites/{sid}/variants/{vk}/cloud.copc.laz?v={copc_file.stat().st_size}",
                        }
                    elif man.get("ept_url"):
                        pc_asset = {"mode": "ept", "ept_url": man["ept_url"]}
                    sites_map[sid]["variants"][vk] = {
                        "key": vk,
                        "id": vk,
                        "name": man.get("label") or vk,
                        "label": man.get("label") or vk,
                        "packed": True,
                        "origin_utm": man.get("origin_utm"),
                        "ortho": {
                            "mode": "pmtiles",
                            "pmtiles_url": f"/cache/sites/{sid}/variants/{vk}/ortho.pmtiles?v={om.get('bytes', 0)}",
                            "bounds": om.get("bounds"),
                            "minzoom": om.get("minzoom", 11),
                            "maxzoom": om.get("maxzoom", 21),
                            "bytes": om.get("bytes", 0),
                        } if om else None,
                        "mesh": {
                            "mode": "3dtiles",
                            "tileset_url": f"/cache/sites/{sid}/variants/{vk}/mesh/tileset.json?v={mm.get('total_bytes', 0)}",
                            "bounds_local": mm.get("bounds_local"),
                            "faces": mm.get("faces"),
                            "n_materials": mm.get("n_materials"),
                            "first_frame_bytes": mm.get("first_frame_bytes"),
                            "total_bytes": mm.get("total_bytes"),
                        } if mm else None,
                        "pointcloud": pc_asset,
                        "has_shots": bool(man.get("shots_source") and Path(man["shots_source"]).is_file()),
                        "shots_url": f"/api/shots/{sid}/{vk}" if man.get("shots_source") else None,
                        "native_4k_materials": [],
                        "_shots_file": man.get("shots_source"),
                    }
                if (CACHE_DIR / "videos" / sid / f"{sid}-videos.json").is_file():
                    sites_map[sid]["has_flights"] = True

    for sid in site_order:
        s_entry = sites_map[sid]
        vkeys = list(s_entry["variants"].keys())
        default_var = s_entry.get("default_variant") or (vkeys[0] if vkeys else "")
        for pref in ("odm_v2_unified", "odm_v2_tier2_hardened", "odm_v2_tier2", "odm_v2_main", "scan"):
            if pref in s_entry["variants"]:
                default_var = pref
                break
        s_entry["default_variant"] = default_var

    return {"sites": [sites_map[sid] for sid in site_order if sites_map[sid]["variants"]]}


def _get_catalog_internal() -> dict[str, Any]:
    mtime = _discover_catalog_mtime()
    if _catalog_cache["payload"] is None or mtime > _catalog_cache["mtime"]:
        _catalog_cache["payload"] = _build_catalog()
        _catalog_cache["mtime"] = mtime
    return _catalog_cache["payload"]


def _strip_private(cat: dict[str, Any]) -> dict[str, Any]:
    out_sites = []
    for s in cat["sites"]:
        s_copy = {k: v for k, v in s.items() if k != "variants"}
        if s_copy.get("reference"):
            s_copy["reference"] = {k: v for k, v in s_copy["reference"].items() if not k.startswith("_") and k != "source_tif"}
        s_copy["variants"] = {
            vk: {k: v for k, v in vd.items() if not k.startswith("_")}
            for vk, vd in s["variants"].items()
        }
        out_sites.append(s_copy)
    return {"sites": out_sites}


def _find_variant(site: str, variant: str) -> tuple[dict[str, Any], dict[str, Any]]:
    cat = _get_catalog_internal()
    for s in cat["sites"]:
        if s["site"] == site:
            if variant == "reference" and s.get("reference"):
                return s, s["reference"]
            if variant in s["variants"]:
                return s, s["variants"][variant]
    raise HTTPException(status_code=404, detail=f"Unknown site/variant: {site}/{variant}")


@app.get("/api/health")
def health() -> dict[str, Any]:
    cat = _get_catalog_internal()
    packed_count = sum(1 for s in cat["sites"] for v in s["variants"].values() if v.get("packed"))
    total_vars = sum(len(s["variants"]) for s in cat["sites"])
    return {
        "status": "ok",
        "sites": len(cat["sites"]),
        "variants_total": total_vars,
        "variants_packed": packed_count,
    }


@app.get("/api/catalog")
def get_catalog() -> Response:
    payload = _strip_private(_get_catalog_internal())
    return JSONResponse(payload, headers={"Cache-Control": "no-cache"})


@app.get("/api/flights/{site}")
def get_flights(site: str) -> Response:
    candidates = [
        (CACHE_DIR / "videos" / site / f"{site}-videos.json", "/cache/"),
        (WEBODM_MEDIA / "review-sites" / f"{site}-videos.json", "/media/"),
    ]
    for cand, prefix in candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            # Rewrite relative `videos/<site>/...` paths to Nginx static prefix (`/cache/` or `/media/`)
            for clip in data.get("clips", []):
                for field in ("video", "poster"):
                    val = clip.get(field)
                    if isinstance(val, str) and not val.startswith("/"):
                        clip[field] = prefix + val.lstrip("./")
            return JSONResponse(data, headers={"Cache-Control": "no-cache"})
    raise HTTPException(status_code=404, detail=f"No synthetic flights for site {site}")


@app.get("/api/shots/{site}/{variant}")
def get_shots(site: str, variant: str) -> Response:
    _, var = _find_variant(site, variant)
    shots_p = Path(var.get("_shots_file") or "")
    if not shots_p.is_file():
        raise HTTPException(status_code=404, detail="shots.geojson not found")
    origin = var.get("origin_utm") or [0.0, 0.0]
    raw = json.loads(shots_p.read_text(encoding="utf-8"))
    cams = []
    for feat in raw.get("features", []):
        props = feat.get("properties") or {}
        tr = props.get("translation")
        rot = props.get("rotation")
        if not tr or not rot or len(tr) < 3 or len(rot) < 3:
            continue
        cams.append({
            "filename": props.get("filename", ""),
            "focal": props.get("focal", 1.0),
            "width": props.get("width", 1920),
            "height": props.get("height", 1080),
            "pos": [round(tr[0] - origin[0], 3), round(tr[1] - origin[1], 3), round(tr[2], 3)],
            "rot": [round(rot[0], 5), round(rot[1], 5), round(rot[2], 5)],
        })
    return JSONResponse(
        {"origin_utm": origin, "count": len(cams), "cameras": cams},
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/camera-image/{site}/{variant}/{filename}")
def get_camera_image(site: str, variant: str, filename: str) -> Response:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    _, var = _find_variant(site, variant)
    task_dir = Path(var.get("_task_dir") or "")
    img_path = task_dir / filename
    if not img_path.is_file():
        # Fallback to shared images cache if symlinked/stored there
        shared = WEBODM_MEDIA / "review-shared" / f"{site}-original-images" / filename
        if shared.is_file():
            img_path = shared
        else:
            raise HTTPException(status_code=404, detail="Camera image not available for this variant")
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return Response(
            content=buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )


@app.get("/api/tiles/{site}/{variant}/{z}/{x}/{y}.webp")
def get_dynamic_tile(site: str, variant: str, z: int, x: int, y: int) -> Response:
    """Cached rio-tiler fallback for any un-packed historical COG."""
    _, target = _find_variant(site, variant)
    tif_path = target.get("source_tif") or target.get("_ortho_tif")
    if not tif_path or not os.path.isfile(tif_path):
        raise HTTPException(status_code=404, detail="Raster not found")

    cache_file = TILE_CACHE_DIR / site / variant / str(z) / str(x) / f"{y}.webp"
    if cache_file.is_file():
        return Response(
            content=cache_file.read_bytes(),
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    try:
        with COGReader(tif_path) as src:
            img = src.tile(x, y, z, tilesize=256, resampling_method="bilinear")
            data = img.data
            mask = img.mask
            if data.shape[0] >= 3:
                rgb = data[:3].transpose(1, 2, 0)
            else:
                rgb = data[0]
            if mask is not None and not (mask == 255).all():
                import numpy as np
                rgba = np.dstack([rgb, mask])
                pil = Image.fromarray(rgba, mode="RGBA")
            else:
                pil = Image.fromarray(rgb, mode="RGB")
            buf = io.BytesIO()
            pil.save(buf, format="WEBP", quality=85, method=1)
            raw_bytes = buf.getvalue()
    except TileOutsideBounds:
        raise HTTPException(status_code=404, detail="Tile outside bounds")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_c = cache_file.with_suffix(".webp.tmp")
    tmp_c.write_bytes(raw_bytes)
    tmp_c.replace(cache_file)

    return Response(
        content=raw_bytes,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )

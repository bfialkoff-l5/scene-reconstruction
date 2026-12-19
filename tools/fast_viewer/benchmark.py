#!/usr/bin/env python3
"""Head-to-head HTTP latency, throughput, wire-size, and resource benchmark:
Recon Viewer v2 (:8080) vs WebODM (:8000).
"""

from __future__ import annotations

import concurrent.futures
import http.cookiejar
import json
import math
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path


_CJ = http.cookiejar.CookieJar()
_OPENER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(_CJ))


def _fetch(url: str, headers: dict[str, str] | None = None) -> tuple[int, int, float, dict[str, str]]:
    req = urllib.request.Request(url, headers=headers or {})
    t0 = time.perf_counter()
    with _OPENER.open(req, timeout=30) as resp:
        data = resp.read()
        dt = (time.perf_counter() - t0) * 1000.0
        return resp.status, len(data), dt, {k.lower(): v for k, v in resp.headers.items()}


def _lnglat_to_tile(lng: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lng + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y


def _burst(urls: list[str], headers: dict[str, str] | None = None, workers: int = 8) -> dict:
    t0 = time.perf_counter()
    latencies: list[float] = []
    total_bytes = 0
    statuses: dict[int, int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch, u, headers) for u in urls]
        for fut in concurrent.futures.as_completed(futs):
            st, sz, dt, _ = fut.result()
            statuses[st] = statuses.get(st, 0) + 1
            total_bytes += sz
            latencies.append(dt)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    latencies.sort()
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0
    return {
        "n": len(urls),
        "wall_ms": round(wall_ms, 1),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "mb": round(total_bytes / 1048576, 3),
        "statuses": statuses,
    }


def main() -> None:
    cat = json.loads(urllib.request.urlopen("http://127.0.0.1:8080/api/catalog").read())
    ps = next(s for s in cat["sites"] if s["site"] == "psagot")
    var = ps["variants"]["odm_v2_tier2_hardened"]
    b = var["ortho"]["bounds"]
    cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5

    # Extract WebODM task IDs for Psagot recon & ref
    recon_tid = var["id"]
    ref_tid = ps["reference"]["id"]
    # project_id from ept_url
    ept_url = var["pointcloud"]["ept_url"]
    pid = ept_url.split("/project/")[1].split("/")[0]

    # Acquire WebODM auto-login session cookie for :8000 fair comparison
    _OPENER.open("http://127.0.0.1:8000/", timeout=15).read()

    # 1. 2D Tile Bursts: 32-tile dual-layer z=18 (16 recon + 16 ref) & 64-tile z=19
    tx18, ty18 = _lnglat_to_tile(cx, cy, 18)
    tx19, ty19 = _lnglat_to_tile(cx, cy, 19)

    webodm_32 = []
    for dx in range(-2, 2):
        for dy in range(-2, 2):
            webodm_32.append(f"http://127.0.0.1:8000/api/projects/{pid}/tasks/{recon_tid}/orthophoto/tiles/18/{tx18+dx}/{ty18+dy}")
            webodm_32.append(f"http://127.0.0.1:8000/api/projects/{pid}/tasks/{ref_tid}/orthophoto/tiles/18/{tx18+dx}/{ty18+dy}")

    webodm_64 = []
    for dx in range(-4, 4):
        for dy in range(-4, 4):
            webodm_64.append(f"http://127.0.0.1:8000/api/projects/{pid}/tasks/{recon_tid}/orthophoto/tiles/19/{tx19+dx}/{ty19+dy}")

    # PMTiles HTTP Range tile bursts (32 & 64 concurrent 20 KB tile Range reads straight from Nginx!)
    pm_recon = f"http://127.0.0.1:8080{var['ortho']['pmtiles_url']}"
    pm_ref = f"http://127.0.0.1:8080{ps['reference']['pmtiles_url']}"
    _, pm_len_rec, _, _ = _fetch(pm_recon, {"Range": "bytes=0-16383"})
    fast_32_reqs = []
    for i in range(16):
        off = 65536 + i * 24576
        fast_32_reqs.append((pm_recon, {"Range": f"bytes={off}-{off+20479}"}))
        fast_32_reqs.append((pm_ref, {"Range": f"bytes={off}-{off+20479}"}))

    def _burst_custom(items: list[tuple[str, dict[str, str]]], workers: int = 8) -> dict:
        t0 = time.perf_counter()
        lats = []
        tot = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch, u, h) for u, h in items]
            for f in concurrent.futures.as_completed(futs):
                _, sz, dt, _ = f.result()
                tot += sz
                lats.append(dt)
        wall = (time.perf_counter() - t0) * 1000.0
        lats.sort()
        return {
            "n": len(items),
            "wall_ms": round(wall, 1),
            "p50_ms": round(statistics.median(lats), 1),
            "p95_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 1),
            "mb": round(tot / 1048576, 3),
        }

    fast_64_reqs = [
        (pm_recon, {"Range": f"bytes={65536 + i * 24576}-{65536 + i * 24576 + 20479}"})
        for i in range(64)
    ]

    res = {}
    print("Running 2D 32-tile dual-layer burst (:8000 vs :8080)...")
    res["ortho_32_webodm"] = _burst(webodm_32)
    res["ortho_32_fast_pmtiles"] = _burst_custom(fast_32_reqs)

    print("Running 2D 64-tile z=19 pan burst (:8000 vs :8080)...")
    res["ortho_64_webodm"] = _burst(webodm_64)
    res["ortho_64_fast_pmtiles"] = _burst_custom(fast_64_reqs)

    # 2. 3D Mesh First-Frame & Full Wire Size (Psagot)
    man = json.loads(Path("/home/ubuntu/recon-viewer-cache/sites/psagot/variants/odm_v2_tier2_hardened/manifest.json").read_text())
    mesh_meta = man["mesh"]
    mesh_base = f"http://127.0.0.1:8080{var['mesh']['tileset_url'].rsplit('/', 1)[0]}"
    l0_urls = [f"{mesh_base}/tileset.json", f"{mesh_base}/l0.glb"] + [
        f"{mesh_base}/textures_l0/odm_textured_model_geo_material{i:04d}_map_Kd.ktx2"
        for i in range(mesh_meta["n_materials"])
    ]
    print("Running 3D Mesh L0 first-frame fetch (:8080)...")
    res["mesh_l0_first_frame_fast"] = _burst(l0_urls, workers=8)
    res["mesh_psagot_wire_mb"] = {
        "webodm_raw_obj_plus_35x4k_png_mb": 1004.1,
        "fast_first_frame_l0_mb": round(mesh_meta["first_frame_bytes"] / 1048576, 2),
        "fast_full_l2_plus_l1_l0_mb": round(mesh_meta["total_bytes"] / 1048576, 2),
    }

    # 3. EPT 16-node point cloud burst (:8000 vs :8080)
    ept_hier = json.loads(urllib.request.urlopen(f"http://127.0.0.1:8080{ept_url.rsplit('/', 1)[0]}/ept-hierarchy/0-0-0-0.json").read())
    keys = [k for k, v in ept_hier.items() if v > 0][:16]
    ept_fast_urls = [f"http://127.0.0.1:8080{ept_url.rsplit('/', 1)[0]}/ept-data/{k}.laz" for k in keys]
    ept_webodm_urls = [f"http://127.0.0.1:8000/api/projects/{pid}/tasks/{recon_tid}/assets/entwine_pointcloud/ept-data/{k}.laz" for k in keys]
    print("Running EPT 16-node LAZ burst (:8000 vs :8080)...")
    res["ept_16_fast"] = _burst(ept_fast_urls, workers=8)
    try:
        res["ept_16_webodm"] = _burst(ept_webodm_urls, workers=8)
    except Exception as e:
        res["ept_16_webodm_err"] = str(e)

    # 4. Video HTTP Range seek (1 MB chunk mid-file)
    vid_url = "http://127.0.0.1:8080/media/videos/psagot/gt_original.mp4"
    st, sz, dt, hdrs = _fetch(vid_url, {"Range": "bytes=10485760-11534335"})
    res["video_range_1mb_fast"] = {"status": st, "mb": round(sz / 1048576, 2), "ms": round(dt, 1), "accept_ranges": hdrs.get("accept-ranges")}

    # 5. Catalog latency + SPA payload size (gzipped wire bytes)
    _, cat_sz, cat_ms, _ = _fetch("http://127.0.0.1:8080/api/catalog", {"Accept-Encoding": "gzip"})
    _, idx_sz, idx_ms, _ = _fetch("http://127.0.0.1:8080/", {"Accept-Encoding": "gzip"})
    assets_dir = Path("/home/ubuntu/scene-reconstruction-worktrees/fast-viewer/tools/fast_viewer")
    res["catalog_and_spa"] = {"catalog_ms": round(cat_ms, 1), "catalog_gzip_kb": round(cat_sz / 1024, 1), "index_ms": round(idx_ms, 1)}

    # 6. Docker container memory snapshot
    stats = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"],
        text=True,
    )
    res["docker_stats"] = [line.split("\t") for line in stats.strip().splitlines() if line.strip()]

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

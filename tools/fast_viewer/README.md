# Recon Viewer v2 (`tools/fast_viewer/`)

**Recon Viewer v2 is part of this repository and is the sole supported photogrammetry review viewer**
(legacy `tools/webodm_review/` is retired). It runs as a single self-contained Nginx + FastAPI
container serving both `http://localhost:8080/` and legacy bookmark `http://localhost:8000/`
from `/home/ubuntu/recon-viewer-cache/` with zero external runtime dependencies.

## Capabilities

- **2D Orthophotos (`MapLibre GL JS`)**: Pre-packed WebP `EPSG:3857` **PMTiles** (`ortho.pmtiles` + `reference.pmtiles`) served directly via Nginx HTTP `Range:` requests (0% server CPU). Includes Reference toggle, recon opacity slider, one-click Swipe divider, layer panel, and distance/area measurement.
- **Shared 3D WebGL Canvas (`Three.js r170+`)**: Single Z-up WebGL canvas hosting BOTH:
  - **3D Textured Mesh** — OGC 3D Tiles 1.1 HLOD (`tileset.json` + `meshoptimizer` GLB + Basis Universal KTX2 GPU-compressed textures).
  - **Native Streaming COPC Point Cloud** (`cloud.copc.laz`) — WASM `laz-perf` Web Workers + Eye-Dome Lighting (streams multi-hundred-million-point clouds smoothly in-browser).
  - Instant `0 ms` `Mesh` ↔ `Point cloud` toggle preserving exact camera pose, 3D camera frustums (`shots.geojson`), 3D distance / height / area / elevation profile / clipping box, and Orbit / WASD flight controls.
- **Synthetic Flights**: Native HTML5 `<video>` with HTTP Range scrubbing, `0.5×–2×` speed controls, synchronized 60 fps flight path minimap with click-on-path seek, and optional side-by-side dual clip comparison.

---

## Quick Start

```bash
# Build & start container (:8080 and :8000)
docker compose -f tools/fast_viewer/compose.yml up -d --build

# Verify health & live catalog
curl -sf http://127.0.0.1:8080/api/health
curl -sf http://127.0.0.1:8080/api/catalog | python3 -m json.tool | head -n 40
```

Deep-link format: `http://localhost:8080/#site=<site>&variant=<variant>&view=<ortho|pointcloud|mesh|flights>`.

---

## Packing & Publishing Workspaces

```bash
# Pack a workspace directly (PMTiles + 3D Tiles 1.1/KTX2 + COPC + shots.geojson + videos)
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.fast_viewer_cli \
  --threads 12 workspace \
  --site <site> --site-label "<Site Name>" \
  --workspace /path/to/ws \
  --variant odm_v2_unified \
  --label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)" \
  --reference-ortho /data/geo-resources/orthophoto/<Site>.gpkg

# Automatic Stage 13 publish inside scene-recon-odm-v2
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.runner \
  ... --review-variant odm_v2_unified \
  --review-label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)"
```

- Standalone `4K` in `--label` / `--review-label` automatically expands to `<N>×4K` from `odm_texturing/`.
- Publishing is idempotent via `mesh_sha256` from `odm_input/provenance.json` (pass `--force` to re-encode).
- When running one-off tools inside `recon-fast-viewer:latest` via `docker run`, always pass `--entrypoint ""`.

---

## Cache Layout (`/home/ubuntu/recon-viewer-cache`)

```text
/home/ubuntu/recon-viewer-cache/
├── sites/<site>/
│   ├── reference.pmtiles
│   └── variants/<variant>/
│       ├── manifest.json
│       ├── ortho.pmtiles
│       ├── cloud.copc.laz
│       ├── shots.geojson
│       └── mesh/ (tileset.json + *.glb)
└── videos/<site>/
    ├── <site>-videos.json
    ├── gt_original.mp4 (+ .jpg)
    └── novel_crosshatch.mp4 (+ .jpg)
```

---

## Headless E2E Verification

```bash
PLAYWRIGHT_BROWSERS_PATH=/opt/dlami/nvme/fast-viewer-tmp/pw-browsers \
  /opt/dlami/nvme/fast-viewer-tmp/pw-venv/bin/python tools/fast_viewer/verify_e2e.py
```

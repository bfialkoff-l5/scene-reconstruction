# Recon Viewer v2 (`:8080`)

High-performance photogrammetry review viewer with full feature parity to WebODM (`:8000`), designed to run side-by-side on `http://127.0.0.1:8080` while leaving WebODM (`:8000`) untouched.

## Architecture

- **2D Orthophotos (`MapLibre GL JS`)**: Pre-packed WebP `EPSG:3857` **PMTiles** (`ortho.pmtiles` + `reference.pmtiles`) served directly via Nginx HTTP `Range:` requests (0% server CPU, immutable caching), with disk-cached `rio-tiler` COG fallback for unpacked historical variants. Includes Reference toggle, recon-only opacity slider, one-click Swipe divider, layer panel, and metric/imperial distance & area measurement.
- **Shared 3D WebGL Canvas (`Three.js r170+`)**: Single Z-up WebGL canvas hosting BOTH **3D Textured Mesh** (OGC 3D Tiles 1.1 HLOD with `meshoptimizer` + Basis Universal KTX2 GPU-compressed textures + shared KTX2 GPU texture cache) and **Native EPT/COPC Point Cloud** (WASM `laz-perf` Web Workers + Eye-Dome Lighting). Toggling `Mesh` ↔ `Point cloud` is instantaneous (0 ms) and preserves exact camera pose. Includes 3D camera frustums + source image previews, 3D distance / height / area / elevation profile / clipping box, and Orbit / WASD Flight navigation.
- **Synthetic Flights**: Native HTML5 `<video>` with HTTP Range scrubbing, `0.5×–2×` speed controls, synchronized 60 fps flight path minimap with click-on-path seek, grouped clip cards, and optional side-by-side dual clip comparison.

## Quick Start

```bash
cd tools/fast_viewer
docker compose up -d --build
# Open http://localhost:8080/
```

## Packing Sites & Publishing

```bash
# Pack all 7 sites' latest variants + reference orthos from WebODM catalog
docker exec recon-fast-viewer python3 /app/packer/pack.py \
  --cache-dir /cache --tmp-dir /tmp-work --threads 12 catalog

# Or via standalone CLI:
scene-recon-viewer-pack catalog
scene-recon-viewer-pack workspace --site psagot --workspace /path/to/ws \
  --variant odm_v2_tier2_hardened --label "11 · Tier 2 Hardened + 4K"

# Stage 13 integration inside scene-recon-odm-v2:
scene-recon-odm-v2 ... --viewer-backend fast   # or webodm | both
```

## Verification & Benchmarks

```bash
python3 tools/fast_viewer/benchmark.py
python3 tools/fast_viewer/verify_e2e.py
```

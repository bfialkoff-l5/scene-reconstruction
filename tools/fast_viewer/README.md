# Recon Viewer v2 (`:8080` & `:8000`)

**Recon Viewer v2 is the sole supported photogrammetry review viewer moving forward.**
The legacy WebODM review wrapper (`tools/webodm_review/`) and WebODM Django publishing paths are **retired**; `recon-fast-viewer` binds both `http://127.0.0.1:8080/` and legacy `http://127.0.0.1:8000/` bookmarks.

## Architecture

- **2D Orthophotos (`MapLibre GL JS`)**: Pre-packed WebP `EPSG:3857` **PMTiles** (`ortho.pmtiles` + `reference.pmtiles`) served directly via Nginx HTTP `Range:` requests (0% server CPU, immutable caching), with disk-cached `rio-tiler` COG fallback for unpacked historical variants. Includes Reference toggle, recon-only opacity slider, one-click Swipe divider, layer panel, and metric/imperial distance & area measurement.
- **Shared 3D WebGL Canvas (`Three.js r170+`)**: Single Z-up WebGL canvas hosting BOTH **3D Textured Mesh** (OGC 3D Tiles 1.1 HLOD with `meshoptimizer` + Basis Universal KTX2 GPU-compressed textures + shared KTX2 GPU texture cache) and **Native EPT/COPC Point Cloud** (WASM `laz-perf` Web Workers + Eye-Dome Lighting). Toggling `Mesh` ↔ `Point cloud` is instantaneous (0 ms) and preserves exact camera pose. Includes 3D camera frustums + source image previews, 3D distance / height / area / elevation profile / clipping box, and Orbit / WASD Flight navigation.
- **Synthetic Flights**: Native HTML5 `<video>` with HTTP Range scrubbing, `0.5×–2×` speed controls, synchronized 60 fps flight path minimap with click-on-path seek, grouped clip cards, and optional side-by-side dual clip comparison.

## Quick Start

```bash
cd tools/fast_viewer
docker compose up -d --build
# Open http://localhost:8080/  (or legacy bookmark http://localhost:8000/)
```

## Packing Sites & Publishing

```bash
# Pack a single ODM v2 workspace directly into Recon Viewer v2:
scene-recon-viewer-pack workspace --site psagot --workspace /path/to/ws \
  --variant odm_v2_tier2_hardened --label "11 · Tier 2 Hardened + 4K"

# Or re-pack sites from the read-only historical media archive:
scene-recon-viewer-pack catalog

# Stage 13 integration inside scene-recon-odm-v2 (publishes exclusively to Recon Viewer v2):
scene-recon-odm-v2 ... --review-variant odm_v2_tier2_hardened --review-label "11 · Tier 2 Hardened + 4K"
```

## Verification

```bash
python3 tools/fast_viewer/verify_e2e.py
```

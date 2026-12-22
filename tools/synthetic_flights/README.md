# GPU Synthetic Flight & Real-vs-Synthetic Video Renderer (`tools/synthetic_flights/`)

Reusable GPU flight video renderer (`ModernGL 5.12 + EGL` inside `scene-recon-render`)
that renders textured 3D ODM meshes along refined GT telemetry and novel synthetic
trajectories, and writes `<site>-videos.json` catalogs served by **Recon Viewer v2**
(`tools/fast_viewer/` `Flights` tab).

Stage 12 of `scene-recon-odm-v2` invokes this automatically (default 2-clip suite:
`gt_original` + `novel_crosshatch`) and Stage 13 publishes clips into
`/home/ubuntu/recon-viewer-cache/videos/<site>/`.

## Supported Clip Modes

- **`gt_original`** *(default Stage 12)*: Unmodified refined GT trajectory (`calibrated_camera/gt_<stream>.refined.csv`). With `--gt-video /path/to/<stream>.mp4`, renders a frame-locked **side-by-side** (`1920×540`) comparison of Brown-undistorted **Original Drone Video** (left) vs **Synthetic 3D Mesh** (right).
- **`novel_crosshatch`** *(default Stage 12)*: 120 s `1080p` multi-angle 2D crosshatch across the dense mesh core with periodic Low–Med–High AGL cycling.
- **`gt_lower` / `novel_figure8` / `novel_orbit` / `custom_waypoints`**: Optional lowered terrain-safe GT tracks (`--alt-deltas`, `--min-agl`) and custom banked trajectories.

## Standalone Usage

```bash
# Default Stage 12 2-clip suite into Recon Viewer v2 cache
PYTHONPATH=src .venv/bin/python3 tools/synthetic_flights/synthetic_flights.py \
  --site eitan --site-label Eitan \
  --odm-dir /home/ubuntu/recon-data/odm-v2-unified/eitan \
  --gt-csv /path/to/calibrated_camera/gt_AvatarS0095.refined.csv \
  --gt-video /path/to/0090_20260122_eitan_3/AvatarS0095.mp4 \
  --output-dir /home/ubuntu/recon-viewer-cache/videos/eitan \
  --catalog-out /home/ubuntu/recon-viewer-cache/videos/eitan/eitan-videos.json \
  --contact-sheet /home/ubuntu/recon-data/odm-v2-unified/eitan/synthetic_flights/contact-eitan.png

# Re-render a single clip and merge-update the existing catalog
PYTHONPATH=src .venv/bin/python3 tools/synthetic_flights/synthetic_flights.py \
  --site eitan --site-label Eitan \
  --odm-dir /home/ubuntu/recon-data/odm-v2-unified/eitan \
  --gt-csv /path/to/calibrated_camera/gt_AvatarS0095.refined.csv \
  --gt-video /path/to/0090_20260122_eitan_3/AvatarS0095.mp4 \
  --start-s 90.0 --only-clips gt_original \
  --output-dir /home/ubuntu/recon-viewer-cache/videos/eitan \
  --catalog-out /home/ubuntu/recon-viewer-cache/videos/eitan/eitan-videos.json
```

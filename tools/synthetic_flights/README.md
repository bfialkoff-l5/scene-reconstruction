# GPU Synthetic Flight & Real-vs-Synthetic Video CLI

Reusable GPU flight video renderer (`ModernGL 5.12 + EGL` inside `scene-recon-render`)
that renders textured 3D ODM meshes along original GT telemetry, terrain-safe lowered
GT trajectories, and novel synthetic trajectories, and writes `<site>-videos.json`
catalogs consumed by the WebODM review wrapper's `Flights` tab (`tools/webodm_review/`).

## Supported Modes
- `gt_original`: Unmodified GT trajectory from `_derived_v2/gt_*.csv`. Pass `--gt-video /path/to/AvatarS*.mp4` to render a frame-locked **side-by-side** (`1920x540`, `960x540` per panel) comparison of **Original Drone Video** (left) vs **Synthetic 3D Mesh** (right).
- `gt_lower`: Same GT track lowered by `--alt-deltas` with Gaussian-smoothed 2 m local DSM & canopy clearance clamping (`--min-agl`).
- `novel_figure8` / `novel_orbit` / `custom_waypoints`: Banked synthetic trajectories centered on the dense 3D mesh core.

## Usage

```bash
# Full 4-clip suite (with side-by-side Real vs Synthetic for gt_original)
python3 tools/synthetic_flights/synthetic_flights.py \
  --site eitan --site-label Eitan \
  --odm-dir /path/to/repaired-odm-v2/eitan/odm_input \
  --gt-csv /path/to/0090_20260122_eitan_3/_derived_v2/gt_AvatarS0095.csv \
  --gt-video /path/to/0090_20260122_eitan_3/AvatarS0095.mp4 \
  --output-dir /path/to/recon-review/data/media/review-videos/eitan \
  --catalog-out /path/to/recon-review/data/media/review-sites/eitan-videos.json \
  --contact-sheet /path/to/contact-eitan.png

# Re-render only one clip (e.g. gt_original) and merge-update the existing catalog
python3 tools/synthetic_flights/synthetic_flights.py \
  --site eitan --site-label Eitan \
  --odm-dir /path/to/repaired-odm-v2/eitan/odm_input \
  --gt-csv /path/to/0090_20260122_eitan_3/_derived_v2/gt_AvatarS0095.csv \
  --gt-video /path/to/0090_20260122_eitan_3/AvatarS0095.mp4 \
  --start-s 90.0 --only-clips gt_original \
  --output-dir /path/to/recon-review/data/media/review-videos/eitan \
  --catalog-out /path/to/recon-review/data/media/review-sites/eitan-videos.json
```

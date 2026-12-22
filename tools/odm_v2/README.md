# Region ODM v2 (`tools/odm_v2/`)

Thin host CLI wrapper around the canonical **Single Unified Recipe** package at
`src/scene_recon/region/odm_v2/` (zero logic duplication; verified **7-for-7** from scratch
across Kfar Saba, Psagot, Raba, Kokav, Dvira, Bislah, and Eitan).

Docker stages mount `src/scene_recon/region/odm_v2/` directly into stock
`opendronemap/odm:3.6.1-gpu` as `/runner`.

## Usage

```bash
# Preferred entrypoint
PYTHONPATH=src .venv/bin/python3 -m scene_recon.region.odm_v2.runner \
  --site eitan \
  --workspace /opt/dlami/nvme/eitan \
  --images-dir /opt/dlami/nvme/eitan/selection_run/sparse/odm_input/images \
  --geo-txt /opt/dlami/nvme/eitan/selection_run/sparse/odm_input/geo.txt \
  --cameras-json /opt/dlami/nvme/eitan/selection_run/sparse/odm_input/cameras.json \
  --raw-flights-dir /opt/dlami/nvme/raw/eitan \
  --reference-ortho-gpkg /data/geo-resources/orthophoto/Eitan.gpkg \
  --reference-dtm-gpkg /data/geo-resources/DSM/israelDTM.gpkg \
  --review-variant odm_v2_unified \
  --review-label "12 · Unified Recipe (Adaptive SfM + 1280px + 4K)"

# Equivalent installed console script or thin wrapper
scene-recon-odm-v2 --site eitan ...
python3 tools/odm_v2/run_odm_v2.py --site eitan ...
```

Resume or isolate any stage with `--from-stage` and `--stop-after`:
`prep`, `sparse`, `selfcal`, `gate`, `geolock`, `undistort`, `dense`, `mesh_ortho`,
`calibrate_outputs`, `provenance`, `quality`, `synthetic_flights`, `publish_viewer`.

See `docs/REGION_ODM_V2.md` and `.cursor/skills/scene-reconstruction/SKILL.md` for full
architecture, quality gates, and 7-site verified metrics.

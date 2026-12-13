# Repaired ODM v2 (`region-odm-v2`)

Site-agnostic, strictly from-scratch multi-flight aerial photogrammetry runner
verified 3-for-3 across **Dvira**, **Eitan**, and **Bislah**.

Canonical implementation: `src/scene_recon/region/odm_v2/`.
This directory provides thin host CLI wrappers only (zero logic duplication).
Docker stages mount the package directory as `/runner`.

## Stock image

Default Docker image is stock **`opendronemap/odm:3.6.1-gpu`**
(`opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1`).

> Note: `opendronemap/odm:3.6.0-gpu` was never published on Docker Hub; 3.6.1
> is the superseding release. The custom `odm-osfm:rotprior` / `third_party/opensfm`
> fork is retired from the repo (host image may still exist locally).

## Key Changes vs. `region-odm-v1`
- **Explicitly disables rotation priors** (`bundle_use_rotation_prior: false`, never passes `SCENE_RECON_ROTATION_PRIORS`).
- **Principal-point seed convention**: OpenSfM Brown seeds use `((w-1)/2, (h-1)/2)`.
  `scene_recon.region.odm.camera_seed()` emits that convention. Legacy `w/2` seeds can
  opt into `--half-pixel-pp-fix` (`+0.5/max(w,h)`); do **not** combine both.
- **Stronger cross-flight matching**: `1920 px` RootSIFT + deterministic 64-center `float32` SIFT-VLAD codebook (`matching_gps_neighbors: 64`, `matching_order_neighbors: 10`, `matching_vlad_neighbors: 64`, `matching_vlad_gps_distance: 350`).
- **Full-SO(3) roll-flip & continuity repair guard** (`repair_rolled_shots.py`): relative-to-median orientation outlier detection (works for nadir and oblique), sequential jump dilation, sky prune, P3P re-resection.
- **Two-stage self-calibrated Brown BA** (`run_selfcal_full_ba.py`) + topocentric ↔ UTM swap.
- **High-res OpenMVS dense + OOM-safe meshing/texturing** (`run_openmvs_dense.py`): `960 px` GPU depthmaps (no `REGION_ODM_DEPTH_CAP=640`), `--sub-scene-area 120000` with single-scene fallback, `-20` visibility filter, `5 cm` ortho.

## Usage

```bash
# Preferred entrypoints
scene-recon-odm-v2 \
  --site eitan \
  --workspace /opt/dlami/nvme/eitan-odm-v2 \
  --images-dir /path/to/odm_input/images \
  --geo-txt /path/to/odm_input/geo.txt \
  --cameras-json /path/to/lab/cameras.json

# Or via region CLI
python -m scene_recon.region.cli odm-v2 --site eitan ...

# Thin tools wrapper (same runner)
python3 tools/odm_v2/run_odm_v2.py --site eitan ...
```

Individual stages (`prep`, `sparse`, `selfcal`, `gate`, `undistort`, `dense`, `mesh_ortho`, `provenance`) can be resumed via `--from-stage` and `--stop-after`.

See `docs/REGION_ODM_V2.md` for full cross-site verification metrics.

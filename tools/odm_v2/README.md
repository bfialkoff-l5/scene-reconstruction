# Repaired ODM v2 (`region-odm-v2`)

Site-agnostic, strictly from-scratch multi-flight aerial photogrammetry runner
verified 3-for-3 across **Dvira**, **Eitan**, and **Bislah**.

## Key Changes vs. `region-odm-v1`
- **Explicitly disables rotation priors** (`bundle_use_rotation_prior: false`, never passes `SCENE_RECON_ROTATION_PRIORS`).
- **Principal-point seed fix**: applies exact `(w-1)/2, (h-1)/2` (`+0.5 / max(w, h)`) principal-point offset to lab `cameras.json`.
- **Stronger cross-flight matching**: `1920 px` RootSIFT + deterministic 64-center `float32` SIFT-VLAD codebook (`matching_gps_neighbors: 64`, `matching_order_neighbors: 10`, `matching_vlad_neighbors: 64`, `matching_vlad_gps_distance: 350`).
- **Full-SO(3) roll-flip & continuity repair guard** (`repair_rolled_shots.py`): detects upside-down/rolled shots (`R[2,2] >= 0` or `R[1,2] > -0.2`) and close-frame orientation jumps, prunes sky points, and re-resects via P3P RANSAC (short-circuits cleanly when 0 bad shots are present).
- **Two-stage self-calibrated Brown BA** (`run_selfcal_full_ba.py`): Stage 1 (`<=80k` tracks `>=6` obs, `ITERATIVE_SCHUR`, `gps_sd=1.5 m`, `SoftLOneLoss(1.0)`) -> Stage 2 (re-triangulate all tracks, filter `<1 deg` / `>3.5 px`, full-graph `SPARSE_SCHUR` with weight-matched `gps_sd_s2`, final `<3.0 px` filter), followed by proper topocentric <-> UTM swap before undistortion.
- **High-res OpenMVS dense + OOM-safe meshing/texturing** (`run_openmvs_dense.py`): `960 px` GPU depthmaps, `--sub-scene-area 120000` tile fusion, `-20` visibility filter, `--mesh-octree-depth 12`, `--mesh-size 2000000`, `6`-thread `mvs_texturing` under `--memory 54g`, `5 cm` GeoTIFF orthophoto.

## Usage

```bash
python3 tools/odm_v2/run_odm_v2.py \
  --site eitan \
  --workspace /opt/dlami/nvme/eitan-odm-v2 \
  --images-dir /path/to/odm_input/images \
  --geo-txt /path/to/odm_input/geo.txt \
  --cameras-json /path/to/lab/cameras.json \
  --docker-image odm-osfm:rotprior
```

Individual stages (`prep`, `sparse`, `selfcal`, `gate`, `undistort`, `dense`, `mesh_ortho`, `provenance`) can be resumed via `--from-stage` and `--stop-after`.

See `docs/REGION_ODM_V2.md` for full cross-site verification metrics.

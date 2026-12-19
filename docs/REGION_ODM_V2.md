# Region ODM v2 (`region-odm-v2`) — Cross-Site Verification & Tooling

`src/scene_recon/region/odm_v2/` (with thin wrappers in `tools/odm_v2/` and the
`scene-recon-odm-v2` console script) implements the site-agnostic, strictly from-scratch
**Repaired ODM v2** pipeline verified across three distinct five-flight Israeli aerial
sites (**Dvira**, **Eitan**, and **Bislah**) with zero rotation priors, zero SCAN
constraints, and zero site-specific parameter tuning.

**Runtime image:** stock `opendronemap/odm:3.6.1-gpu`
(`@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1`).
`opendronemap/odm:3.6.0-gpu` was never published; the custom `odm-osfm:rotprior` /
`third_party/opensfm` fork is retired from the repository.

## Verified Cross-Site Scoreboard (From Scratch)

| Metric | Dvira (5F, 1,494f, Cam A) | Eitan (5F, 1,588f, Cam B) | Bislah (5F, 1,770f, Cam B) |
|---|---|---|---|
| Registered shots / comps | `1,494 / 1,494` (`100%`, 1 comp) | `1,578 / 1,588` (`99.4%`, 1 comp) | `1,756 / 1,770` (`99.2%`, 1 comp) |
| Sparse 3D pts / cross-flight | `1.73M` / `505k` (`0` neg) | `2.15M` / `241k` (`0` neg) | `1.70M` / `365k` (`0` neg) |
| Reproj `med / p90` (px) | `0.470 / 1.110` | `0.544 / 1.244` *(Base `1.07 / 3.68`)* | `0.591 / 1.377` *(Base `1.21 / 4.00`)* |
| GPS `dZ_std` / dome | `0.30 m` / `+0.09 m` | `0.48 m` / `+0.10 m` *(SCAN `5.08 m`)* | `0.29 m` / `+0.04 m` *(SCAN `3.00 m` / `-2.25 m`)* |
| Self-Cal `fx` / `(cx, cy)` (px) | `2151.7` / `(966.3, 564.7)` | **`2162.4`** / `(971.0, 561.7)` | **`2162.8`** / `(973.7, 555.2)` *(`0.018%` match)* |
| Dense LAZ (`-20` retention) | `75.6M` (`85.5%`) | `79.8M` (`72.1%`, `2.5x` Base) | `100.7M` (`82.3%`, `2.4x` Base) |
| Open-ground `>3 m` spread | `0.28%` *(Base `9.96%`)* | `0.84%` *(Base `1.87%`)* | `0.000%` *(Base `0.43%`, SCAN `0.50%`, `p95=0.81 m`)* |
| 3D floating faces `>25 m AG` | `0` | `0` *(SCAN `179`)* | `0` *(SCAN `3,408`)* |
| 2.5D `>60 deg` open-ground cliffs | `910 m^2` *(3D `0.0 m^2`)* | `23,132 m^2` *(Base `29,800`, SCAN `24,903`)* | `7,137 m^2` *(Base `20,821`, SCAN `13,527`)* |
| 5 cm Ortho coverage & warp | `0.00 / 0.00 / 0.62%` grove holes | `1.45 km^2` (`+49%`), `0%` holes, `p90=2.06 m` | `0.533 km^2` (`+10–14%`), `RMSE=0.559 m` |

## Key Technical Findings
1. **Focus breathing in lab `intrinsicK.csv`**: close-target lab calibration overstated infinity focal length by ~5–6% (`-4.9%` on Camera B, `-5.95%` on Camera A). Independent two-stage self-calibration on Eitan and Bislah converged to virtually identical Camera B intrinsics (`fx = 2162.44` vs `2162.83 px`, `0.018%` delta) while eliminating Baseline's `+113 / +125 px` `c_y` drift.
2. **Full-SO(3) roll-flip & continuity guard (`repair_rolled_shots.py`)**: on repetitive desert terrain (Bislah), incremental OpenSfM occasionally admitted orientation outliers or sequentially discontinuous frames, which generated `72,705` floating 3D mesh faces. Relative-to-median orientation gates + sky prune + P3P re-resection dropped floating faces from `72,705 -> 0` and open-ground `>3 m` spread to `0.000%` (works for nadir and oblique Avatar flights).
3. **Included companion tools**:
   - `src/scene_recon/region/odm_v2/` — end-to-end `region-odm-v2` pipeline (tools/ wrappers + `scene-recon-odm-v2`).
   - `tools/synthetic_flights/` — reusable GPU ModernGL/EGL synthetic flight video generator (including frame-locked `--gt-video` Real vs. Synthetic side-by-side rendering).
   - `tools/fast_viewer/` — **Recon Viewer v2** (sole supported viewer on `:8080` & `:8000`: PMTiles Ortho, 3D Tiles 1.1 + KTX2 Mesh, Native EPT/COPC Point Cloud, and `Flights` tab with synced 2D minimap; replaces the retired `tools/webodm_review/` stack).

## Stock Parity (2026-12-13)

Eitan 36-frame contiguous subset on NVMe (`/opt/dlami/nvme/stock-odm-parity-check/parity_receipt.json`):
stock `3.6.1-gpu` and legacy `odm-osfm:rotprior` both registered **36/36** shots with
comparable reprojection (~0.89–1.07 px med) and dense clouds (~1.2–1.4M filtered points).
Stock completed full mesh + 5 cm ortho end-to-end.

## Lossless GPU & C++ OpenMP Accelerators (2026-12-13)

`scene-recon-odm-v2` enables strictly lossless accelerators by default (disable with
`--no-fast-mode`), compatible directly with stock `opendronemap/odm:3.6.1-gpu`:

- **`fast_match_features.py`** — Exact exhaustive IEEE-754 FP32 squared-L2 GPU matcher
  (`libcublas.so.12` with `CUBLAS_DEFAULT_MATH`, TF32 disabled + NVRTC Top-2 kernel via `ctypes`)
  pipelined with OpenSfM's exact parallel geometric verification (`_match_robust_impl`); auto CPU
  fallback if no GPU is present.
- **`fast_create_tracks.py`** — Bit-exact C++17 Union-Find track builder (`311,101 / 311,101` exact).
- **`fast_reconstruct.py` & `fast_triangulate.py`** — Parallel C++17 OpenMP midpoint triangulation
  + LM refinement + 11-try RANSAC, exact Brown projection & `BrownFastOutlierEngine` (`24,585/24,585`
  outliers, `symdiff=0`), and O(1) swap-pop `IncrementalErrorTable`.
- **`run_selfcal_full_ba.py`** — C++17 OpenMP Brown projection/retriangulation/final filter
  (`max diff 5.17e-13 px`).
- **Stock container compatibility:** `runner.py` prebuilds the two C++ `.so` kernels on the host
  into `<workspace>/.tmp` (mounted as `/datasets/.tmp` = `TMPDIR`), so compiler-less stock
  `opendronemap/odm:3.6.1-gpu` loads them directly via forward-compatible GLIBC/libstdc++/libgomp.

On a 5-flight, 160-image Eitan slice (16 vCPU, 1× NVIDIA L4), `prep -> undistort` dropped from
**1,109.2 s → 591.4 s (`1.88×` faster, -47%)**, including `2c_match_features` **259.1 s → 60.0 s
(`4.31×`)**, `2d_create_tracks` **17.6 s → 9.0 s (`1.96×`)**, `2e_reconstruct` **590.3 s → 336.7 s
(`1.75×`)**, and `3a_selfcal_full_ba` **88.4 s → 37.6 s (`2.35×`)** with matched Stage 4 gate
accuracy (`reproj_med 0.4559 vs 0.4550 px`, `gps_dZ_std 0.629 vs 0.627 m`). End-to-end execution
inside stock `opendronemap/odm:3.6.1-gpu` verified (`36/36` shots, `66,121` 3D points, `0.860 px`
selfcal reproj median).

## Unified 3-Pillar Architecture: Single-Pass Pre-Calibration, 4-DOF Geo-Lock & Per-Frame GT Refinement

`scene-recon-odm-v2` now runs a unified 10-stage pipeline (`STAGES`):

```
prep -> sparse -> selfcal -> gate -> geolock -> undistort -> dense -> mesh_ortho -> calibrate_outputs -> provenance
```

### Pillar 1 — Internal Single-Pass Intrinsics Pre-Pass (`2b5_precal_intrinsics`, `precal_intrinsics.py`)
- Eliminates close-target lab focus-breathing drift (~5–6% focal overstatement) inside a **single** CLI invocation without modifying raw input files (`cameras.lab_seed.json` and `cameras.seed_raw.json` remain untouched).
- Runs inside Stage 2 (`sparse`) immediately after `2b_build_vlad_codebook` and before full `2c_match_features` whenever `n_images > --precal-min-images` (default `220`) or `--force-precal-pass` is passed (disable with `--no-precal-pass`).
- Deterministically stratifies up to `--precal-max-images` (default `180`) frames across flights, **hardlinks** raw PNGs, already-extracted `.features.npz`, `.exif`, `sift_vlad_64.npz`, and prebuilt `.so` kernels into `<workspace>/.precal_tmp` (zero feature re-extraction), runs GPU/C++ `2c -> 2d -> 2e -> (2f) -> 3a -> 4_sparse_gate`, and promotes `K_precal` into `opensfm/camera_models.json` & `camera_models_overrides.json` only if all safety gates pass (`reg_frac >= 0.80`, `neg_depth == 0`, `reproj_med_px <= 1.0`, `|dfx/y| <= 12%`, `|dcx/y| <= 120 px`) and the shift is non-trivial (`|df| >= 1%` or `|dc| >= 5 px`).
- Artifacts: `<workspace>/precal_intrinsics_report.json`, `<workspace>/cameras.precal.json`.

### Pillar 2 — Rigid 4-DOF Global Geo-Lock (`geolock`, `geolock_4dof.py`)
- Enabled via `--reference-ortho-gpkg <path.gpkg>` (plus optional `--reference-dtm-gpkg <dtm.gpkg>` for 1-DOF vertical ground snap). Runs between Stage 4 (`gate`) and Stage 6 (`undistort`) so dense clouds, meshes, orthophotos, and calibrated camera outputs all share the geo-locked frame.
- Solves a strictly rigid **4-DOF** transform (`dE, dN, dZ, yaw`; `roll = 0, pitch = 0, scale = 1.0`) via multi-scale coarse+fine cross-correlation + RANSAC against the reference orthophoto, applying exact $SE(3)$ rigid transforms to `reconstruction.json`, `reconstruction.geocoords.json`, and `reconstruction.topocentric.json` with machine-precision reprojection invariance (`< 1e-9 px`). Fails loudly if any of its 7 safety gates fail.
- Artifacts: `<workspace>/geolock_4dof_report.json`, `<workspace>/geolock_4dof_verification.png`.

### Pillar 3 — Calibrated Camera Artifacts & Per-Frame Video GT Pose Refinement (`calibrate_outputs`, `pose_io.py`, `brown_pose_ba.py`, `refine_gt_poses.py`)
- Runs after `mesh_ortho` (and can be run standalone via `--from-stage calibrate_outputs --stop-after provenance`).
- Always exports unified calibrated camera & keyframe extrinsics artifacts into `<workspace>/calibrated_camera/`:
  - `cameras.refined.json` (OpenSfM Brown camera + pixel `fx, fy, cx, cy`),
  - `intrinsicK.refined.csv` (3×3 OpenCV/pixel `K` + Brown distortion),
  - `refined_extrinsics.csv` (geo-locked global UTM + OpenSfM local camera poses per registered keyframe),
  - `camera_calibration_report.json` (consolidated intrinsics delta, geo-lock summary, and per-flight GT refinement summaries).
- When `--flight-records <dir ...>` or `--raw-flights-dir <parent_dir>` is supplied (and `--skip-gt-refinement` is not set), matches registered flight slugs to `<dir>/<stream>.mp4` + `gt_<stream>.csv` and runs GPU/C++ optical-flow + Brown LM BA (`brown_pose_ba`) + VI smoothing to produce per-frame:
  - `gt_<stream>.refined.csv` (drop-in replacement matching input GT CSV schema),
  - `gt_<stream>.refinement_audit.csv`,
  - `gt_<stream>.refinement_report.json`.
- Supports both plain-text OpenSfM `tracks.csv` (`v0`–`v2`) and ODM 3.6+ binary `OPENSFM_TRACKS_VERSION_v102` `tracks.csv`.
- **Stage 9 CUDA GPU + C++17 OpenMP acceleration (`fast_lk_engine.py`, 2026-12-15):**
  - Warp-per-point CUDA GPU 4-level pyramidal Lucas-Kanade (`22×22` shared-memory tile, automatic C++17 OpenMP CPU fallback) tracking 100% of verified OpenSfM tracks, C++17 O(N) hash-table correspondence merger (`merge_fwd_bwd_fast`), C++17 binary `tracks.csv` parser (`parse_tracks_v102_fast`) hoisted once per site in `runner.py`, LPT bracket scheduling with zero H.264 backward seeks, coarse-to-fine strided RootSIFT probing + GPU LK propagation, vectorized VI polish & CSV export.
  - Verified on full flights (NVIDIA L4 + 16 vCPU): **Dvira F1** (`AvatarS0054`, 16,394 rows) **1,526.1 s → 91.4 s (`16.7×`)**, lock `87.40% → 87.69%`, med reproj `0.673 → 0.660 px`, med pose delta `0.015 m / 0.006°`; **Eitan F1** (`AvatarS0093`, 13,856 rows) **599.5 s → 76.2 s (`7.9×`)**, lock `99.34% → 99.38%`, med reproj `0.788 → 0.788 px`, med pose delta `0.027 m / 0.011°`.
- **Dense / Mesh / Texturing Defaults & 3D Quality Metrics (`run_openmvs_dense.py`, `openmvs_mesh.py`, `texrecon_datacost.py`, `mesh_quality.py`, `flythrough_quality.py`):**
  - Default Stage 7 uses 3-view OpenMVS fusion (`--number-views-fuse 3`) and skips the destructive per-tile `-20` visibility filter (`--openmvs-filter-th 0`) in favor of ODM `FPCFilter --pc-filter 3.0`.
  - Default Stage 8 (`--mesh-method openmvs_graphcut`) runs ODM `--skip-3dmodel` for `odm_filterpoints` + `odm_25dmesh`, builds the 3D surface via OpenMVS cached-depthmap fusion + Delaunay Graph-Cut `ReconstructMesh` (`--min-point-distance 2.5 --smooth 1 --target-face-num 3500000`) + GPU `RefineMesh` (`--resolution-level 1`, `--refine-mesh`) + hole-free full-footprint outer-skirt trim (`--trim-outer-skirt`), textures it via GPU ModernGL Face-ID Z-Buffer custom `-D .spt` (`--custom-texrecon-datacost`, `85°` incidence, TL/TR prop & bottom-margin soft-fallback mask, 3.5σ/55-RGB photometric consensus, oblique bottom-unpenalized GSD+sharpness ranking, `--texturing-skip-global-seam-leveling`, `--texturing-keep-unseen-faces`), and runs ODM `--rerun-from mvs_texturing --skip-3dmodel` for 2.5D texturing, georeferenced LAZ, and 5 cm GeoTIFF orthophoto. Legacy `--mesh-method poisson` and `--no-custom-texrecon-datacost` remain supported.
- Stage 10 (`provenance`) embeds `precal_intrinsics`, `geolock_4dof`, and `calibrated_camera` summaries into `odm_input/provenance.json`.
- **Stage 11–13 Unified Quality Audit, Synthetic Flights & Direct Viewer Publish (`viewer_publish.py`):**
  - Stage 11 (`quality`): runs `mesh_quality.evaluate_workspace` + GPU `flythrough_quality.run_flythrough_probe` into `<workspace>/mesh_quality/` (skip with `--skip-mesh-quality`).
  - Stage 12 (`synthetic_flights`): auto-selects the highest-lock refined flight (`calibrated_camera/gt_<stream>.refined.csv` + `<stream>.mp4`) and renders the 2-clip GPU video suite (`gt_original` 30 s Brown-undistorted side-by-side Real vs Synthetic + `novel_crosshatch` 120 s 1080p full-core multi-angle 2D crosshatch with periodic Low–Med–High AGL cycling) into `<workspace>/synthetic_flights/` (skip with `--skip-synthetic-flights`).
  - Stage 13 (`publish_viewer`): idempotently packs and publishes the orthophoto (PMTiles + optional reference ortho), textured 3D mesh (3D Tiles 1.1 + Meshopt + KTX2), camera shots, and synthetic flight videos directly into **Recon Viewer v2** (`--fast-viewer-cache /home/ubuntu/recon-viewer-cache`, `--review-variant`, `--review-label`; skip with `--skip-publish-viewer`). The legacy WebODM review wrapper (`tools/webodm_review/`) is retired.

### New CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--no-precal-pass` | `False` | Disable Stage 2 `2b5_precal_intrinsics` |
| `--force-precal-pass` | `False` | Run `2b5_precal_intrinsics` even when `n_images <= --precal-min-images` |
| `--precal-max-images` | `180` | Max stratified subset size for `2b5_precal_intrinsics` |
| `--precal-min-images` | `220` | Minimum dataset size to auto-enable `2b5_precal_intrinsics` |
| `--reference-ortho-gpkg` | `""` | Enable Stage `geolock` rigid 4-DOF snap to reference orthophoto `.gpkg` |
| `--reference-dtm-gpkg` | `""` | Optional reference DTM `.gpkg` for 1-DOF vertical `dZ` snap in `geolock` |
| `--flight-records` | `[]` | Explicit raw flight directory paths (`<stream>.mp4` + `gt_<stream>.csv`) |
| `--raw-flights-dir` | `""` | Parent directory containing `<flight_slug>/` subdirs auto-matched to registered flights |
| `--skip-gt-refinement` | `False` | Export `cameras.refined.json`, `intrinsicK.refined.csv`, and `refined_extrinsics.csv` only |
| `--skip-mesh-quality` | `False` | Skip Stage 11 (`quality`) 3D mesh & GPU flythrough audit |
| `--skip-synthetic-flights` | `False` | Skip Stage 12 (`synthetic_flights`) GPU video suite |
| `--fast-viewer-cache` | `/home/ubuntu/recon-viewer-cache` | Recon Viewer v2 streaming cache directory for Stage 13 (`publish_viewer`) |
| `--fast-viewer-tmp` | `/opt/dlami/nvme/fast-viewer-tmp` | NVMe scratch directory for Recon Viewer v2 packer |
| `--review-variant` | `odm_v2_main` | Variant key in Recon Viewer v2 catalog |
| `--skip-publish-viewer` | `False` | Skip Stage 13 (`publish_viewer`) |
| `--mesh-method` | `openmvs_graphcut` | 3D meshing backend (`openmvs_graphcut` or legacy `poisson`) |
| `--mesh-target-faces` | `3500000` | Target triangle count for OpenMVS `ReconstructMesh` |
| `--mesh-min-point-distance` | `2.5` | OpenMVS `ReconstructMesh --min-point-distance` (memory-safe on 60 GB RAM) |
| `--mesh-smooth` | `1` | OpenMVS `ReconstructMesh --smooth` iterations |
| `--refine-mesh` / `--no-refine-mesh` | `True` | Run GPU OpenMVS `RefineMesh --resolution-level 1` |
| `--trim-outer-skirt` / `--no-trim-outer-skirt` | `True` | Run hole-free full-footprint outer-skirt & underground-plunge trim |
| `--custom-texrecon-datacost` / `--no-custom-texrecon-datacost` | `True` | Build GPU Face-ID Z-Buffer + Photometric Consensus `-D .spt` for 3D `texrecon` |
| `--texrecon-max-angle-deg` | `85.0` | Max view-to-normal incidence angle (deg) admitted in custom `-D` datacost |
| `--texturing-skip-global-seam-leveling` | `True` | Pass `--skip_global_seam_leveling` to 3D `texrecon` |

### Verified 5-Flight Eitan E2E Integration (Stock `opendronemap/odm:3.6.1-gpu`, 2026-12-13)

Executed end-to-end on a 200-image 5-flight Eitan slice (`0088..0092`, `40` images/flight) with
`--half-pixel-pp-fix --force-precal-pass --precal-max-images 90 --reference-ortho-gpkg Eitan.gpkg --reference-dtm-gpkg israelDTM.gpkg --flight-records .../0090_20260122_eitan_3`:

| Pillar / Stage | Verified Metric |
|---|---|
| **Pillar 1 (`2b5_precal_intrinsics`)** | **`status = "promoted"`**, `90 / 90` (`100%`) single component, `153,286` 3D pts, `0` neg-depth, `reproj_med = 0.4727 px`, **`fx: 2274.32 → 2162.17 px (-4.93%)`**, `dcx = +9.52 px, dcy = +77.55 px`, zero feature re-extraction (`308.06 s`) |
| **Pillar 2 (`4b_geolock_4dof`)** | **`gates.passed = true`** (`7/7`), `44` inliers, `49.1%` hull, **`RMSE 2.013 → 0.949 m`**, shift `dE = -0.348 m, dN = -1.023 m, dZ = -0.963 m, yaw = -0.261°`, DTM `abs_p50: 1.285 → 0.851 m`, **`max_reproj_delta = 7.93e-12 px`** (`17.37 s`) |
| **Pillar 3 (`7c_calibrate_outputs`)** | Final `fx = 2160.41 px, fy = 2162.21 px`; Flight 3 (`AvatarS0095`, `13,346` rows, `0` NaNs): **`100.00%` airborne visual lock (`1,936 / 1,936`)**, **`med reproj = 0.8578 px`**, `117.08 s` |
| **Total (`prep → undistort` + `calibrate_outputs → provenance`)** | **`1,086.32 s` (`18.11 min`)** on stock `opendronemap/odm:3.6.1-gpu`, `provenance.json` populated cleanly |

## Queued Future Improvements
- Ashkelon single-flight (Camera C) regression test.

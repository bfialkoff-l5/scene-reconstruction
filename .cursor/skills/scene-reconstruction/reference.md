# Scene Reconstruction — Architecture, E2E Profile & Learned Lessons

## Single Unified Recipe (Stages 0 → 13)

| Stage | Key Modules | Unified Defaults & Invariants |
|---|---|---|
| **0. Selection + Prep** | `region/selection.py`, `region/consolidation.py`, `region/odm.py` | Closed-loop `ORB(1000)+Lowe(0.80)+FMat(2.0px) @ 640px` lookahead (`prev_safe`), `d_min = max(1.8, 0.025*AGL)`, `d_max = min(6.5, 0.085*AGL)`, `Δθ_max = 8.0°`, propeller + top-20% horizon ROI mask, `N_orb >= 65` & `Grid_4x3 >= 5/12`. Tracking-verified consolidation never drops `tracking_bridge`/`turn_bridge` frames or opens gaps `> d_max`; cruise-only budget cap `max_images = 2400`. `--stop-after prepare` writes `sparse/odm_input/{images,geo.txt,cameras.json}`. |
| **1. `prep`** | `odm_v2/runner.py`, `init_opensfm_metadata.py` | OpenSfM `(w-1)/2` principal-point convention, `bundle_use_rotation_prior: false`, `sift_peak_threshold: 0.035`, `feature_min_frames: 12000`, `matching_order_neighbors: 20`, `matching_gps_neighbors: 80`, `matching_vlad_neighbors: 64`. |
| **2. `sparse`** | `build_vlad_codebook.py`, `precal_intrinsics.py`, `fast_match_features.py`, `fast_create_tracks.py`, `fast_reconstruct.py`, `repair_rolled_shots.py` | `1920 px` RootSIFT + parallel post-detect `.features.npz` filter (drops TL/TR propeller corners + top 12% horizon, bypassing stock ODM's `opensfm/masking.py:63` no-op) → 64-center VLAD → internal `2b5_precal_intrinsics` → GPU cuBLAS matcher + cross-flight footprint pair injection + guided epipolar rescue (`Lowe 0.88`, `1.5 px` RANSAC) → C++17 tracks & incremental SfM → SO(3) roll-flip & sky-shot pruning (with orphaned 3D point cleanup). |
| **3. `selfcal`** | `run_selfcal_full_ba.py` | Two-stage Brown BA anchored on `precal`/sensor center with scaled physical priors (`focal_sd=0.05`, `cx/cy_sd=0.0005`, `p1/p2` tightened), 2× multi-flight track weight, automatic post-BA sanity fallback to `precal`, and per-flight `Z - DTM` coherence auto-tighten (`< 1.5 m`). |
| **4. `gate`** | `check_sparse_gate.py` | Hard registration, orientation, intrinsics drift, and per-flight vertical coherence gate (`stage1_sparse_gate.json`). |
| **5. `geolock`** | `geolock_4dof.py` | Strict rigid 4-DOF (`dE, dN, dZ, yaw`) multi-scale structure-tensor NCC snap against `--reference-ortho-gpkg` + `--reference-dtm-gpkg` (`< 1e-9 px` reproj invariance; graceful GPS fallback if optional safety gate fails). |
| **6. `undistort`** | `runner.py` | `1920 px` undistorted TIF export + VisualSfM / OpenMVS scene export. |
| **7. `dense`** | `run_openmvs_dense.py` | Unified monolithic `1280 px` GPU depthmaps & fusion (`--sub-scene-area 0`, RAM-safe fallback if `n_shots*(res/1280)^2 > 2200`), `--number-views-fuse 3`, `--openmvs-filter-th 0`, ceiling/far-horizon XY speck filter, `--pc-filter 15.0`. |
| **8. `mesh_ortho`** | `openmvs_mesh.py`, `radiometric_norm.py`, `texrecon_datacost.py` | Reuses Stage 7 `scene_dense_full.mvs` → Delaunay Graph-Cut `ReconstructMesh` (`4M` faces, `min_point_distance=2.8`, `Taubin 2 iters`, `close_holes=60`) → locked monolithic GPU `RefineMesh L1` (`--refine-mode l1`) → `scene_dense.ply` outer-skirt trim → radiometric normalization + exact 2D curved undistort valid mask (`10 px` erosion) + 4-edge distance-transform feather ramp + grazing downweight (`< 12°`) + Pass-4 neighbor-label unseen-face fill → `texrecon` + lossless `4K` atlas repack → Stage 8d border-masked `5 cm` GeoTIFF ortho & georeferenced LAZ. |
| **9. `calibrate_outputs`** | `fast_lk_engine.py`, `brown_pose_ba.py`, `refine_gt_poses.py` | Exports `calibrated_camera/{cameras.refined.json,intrinsicK.refined.csv,refined_extrinsics.csv}` and CUDA GPU pyramidal LK + Brown LM BA per-frame `gt_<stream>.refined.csv`. |
| **10. `provenance`** | `runner.py` | Writes `odm_input/provenance.json` (`mesh_sha256`, precal/geolock/calibration receipts) and `benchmark.txt`. |
| **11. `quality`** | `mesh_quality.py`, `flythrough_quality.py` | Full attrition, 3D hole, canopy, DTM slope-stratified QA, GPU flythrough PSNR/NCC/Tenengrad/low-alt unseen probe, and 5 automated regression gates (`mesh_quality_report.json`). |
| **12. `synthetic_flights`** | `tools/synthetic_flights/synthetic_flights.py` | ModernGL/EGL 2-clip GPU suite (`gt_original` 30 s Real-vs-Synthetic side-by-side + `novel_crosshatch` 120 s Low–Med–High AGL crosshatch) + `<site>-videos.json` + contact sheet. |
| **13. `publish_viewer`** | `viewer_publish.py`, `tools/fast_viewer/packer/pack.py` | Idempotent (`mesh_sha256`) packing into `/home/ubuntu/recon-viewer-cache`: WebP `EPSG:3857` PMTiles, OGC 3D Tiles 1.1 (`obj2tiles` + `gltfpack` Meshopt + `toktx` Basis Universal KTX2), PDAL 2.9 streaming `cloud.copc.laz`, persisted `shots.geojson`, and hardlinked synthetic flight videos. |

---

## What a Healthy E2E Run Looks Like (`g6.4xlarge`: 16 vCPU, 1× L4, 121 GB RAM)

| Phase | Typical Wall-Clock | Peak RAM | Disk Footprint |
|---|---:|---:|---|
| **Stage 0 (`selection` + `prepare`)** | `5–10 min` | `4–8 GB` | `~2–4 GB` selected PNGs (`1,100–1,800` frames) |
| **Stages 1–6 (`prep` → `undistort`)** | `10–20 min` | `12–25 GB` | `~8–15 GB` (`.features.npz`, undistorted TIFs) |
| **Stage 7 (`dense` monolithic `1280 px`)** | `15–25 min` | **`46–97 GB`** | `~25–45 GB` (`.dmap` + `scene_dense_full.mvs`) |
| **Stage 8 (`mesh_ortho` + `RefineMesh L1` + `4K` tex + `5 cm` ortho)** | `10–20 min` | `18–35 GB` | `~4–8 GB` (OBJ + `14–32×4K` PNGs + GeoTIFF + LAZ) |
| **Stages 9–13 (GT LK + QA + Flights + Viewer Pack + COPC)** | `5–10 min` | `6–14 GB` | `~1.0–1.5 GB` packed viewer cache per site |
| **Total E2E / Compact EBS Promotion** | **`45–75 min`** | `<= 97 GB` | NVMe peak `~35–60 GB` → EBS deliverable **`1.5–2.6 GB`** |

---

## Valuable Learned Lessons & Dead Ends Never to Repeat

1. **Close-target lab focus breathing (`+5–6%` focal error):** Lab `intrinsicK.csv` calibrated at close range systematically overstates infinity `fx`/`fy` by `5–6%`. Running internal `2b5_precal_intrinsics` + regularized Stage 3 BA priors anchored to `precal`/sensor center (with tightened `p1`/`p2` and `precal` fallback) eliminates both focal error and oblique `cx`/`cy` gauge drift (`-113/+125 px` → `2.8–21.7 px`).
2. **Never enable rotation priors or SCAN constraints:** Both `bundle_use_rotation_prior: true` and SCAN constraints degraded multi-flight geometry (up to `5 m` vertical domes and `3,400+` floating faces). Always keep `bundle_use_rotation_prior: false` and zero SCAN constraints.
3. **Stock ODM `opensfm/masking.py:63` is a silent no-op:** Inside `opendronemap/odm:3.6.1-gpu`, OpenSfM's mask hook returns `True` unconditionally. Never rely on OpenSfM `masks/` — always use the Stage 2 parallel post-detection `.features.npz` filter (TL/TR propeller corners + top 12% horizon).
4. **Adaptive ORB+FMat lookahead beats fixed-distance spacing:** Fixed 4 m spacing dropped visual continuity on turns and low-AGL legs (causing component splits on Kfar Saba & Psagot). Closed-loop Stage 0 tracking (`prev_safe` hysteresis) + tracking-verified consolidation lifted all 7 sites to `98.7–100.0%` single-component registration.
5. **Monolithic `1280 px` (`--sub-scene-area 0`) + `--openmvs-filter-th 0` + `--pc-filter 15.0`:** Sub-scene tiling caused boundary seams and double-sheet Z-bimodality; OpenMVS `-20` visibility filtering stripped tree canopies. Monolithic 3-view fusion with `--openmvs-filter-th 0` and ODM `--pc-filter 15.0` keeps canopies intact with `< 0.71%` bimodality across all 7 sites.
6. **Monolithic GPU `RefineMesh L1` beats tiled `L0`:** Head-to-head benchmarking proved `--refine-mode l1` beats `tiled_l0`, which introduced tile-boundary seam creases and regressed ground NCC/PSNR.
7. **2D curved undistortion border masking must run in BOTH `texrecon_datacost.py` and `radiometric_norm.py`:** 1D box margins still leaked black undistortion triangles into oblique faces ("shingle" stripes). Exact 2D curved undistort masks (`10 px` erosion + 4-edge distance-transform feather) eliminated leaks to `0 px` across all 7 sites.
8. **Full-SO(3) roll-flip pruning + per-flight DTM Z-coherence:** Repetitive terrain (Bislah) can admit flipped shots producing `70k+` floating faces; multi-flight vertical splits create floating ghost sheets. `repair_rolled_shots.py` + Stage 3 per-flight `Z - DTM < 1.5 m` auto-rescue keep floating faces at `0` and Z-spread `0.08–0.62 m`.

---

## Verified 7-Site Unified Scoreboard (`odm-v2-unified`, 2026-12-21)

All 7 sites built from scratch on one identical recipe (zero site-specific flags), 7-for-7 passing all 5 automated regression gates:

| Site | Registration | PSNR (dB) | Ground NCC | PP Drift (px) | Per-Flight Z Spread (m) | Dense Bimodality | Border Leak | Low-Alt Unseen Max | Atlases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kfar Saba** | `1790/1794` (99.8%) | 20.25 | 0.443 | 21.7 | 0.081 | 0.027% | 0 px | 0.007% | 20×4K |
| **Psagot** | `1771/1786` (99.2%) | 18.04 | 0.545 | 3.2 | 0.355 | 0.707% | 0 px | 0.006% | 32×4K |
| **Raba** | `1112/1127` (98.7%) | 19.57 | 0.736 | 5.5 | 0.174 | 0.102% | 0 px | 0.173% | 30×4K |
| **Kokav** | `1417/1433` (98.9%) | 22.62 | 0.807 | 2.8 | 0.167 | 0.399% | 0 px | 0.064% | 27×4K |
| **Dvira** | `1567/1567` (100.0%) | 19.32 | 0.651 | 6.8 | 0.463 | 0.413% | 0 px | 1.364% | 14×4K |
| **Bislah** | `1727/1748` (98.8%) | 24.92 | 0.719 | 4.7 | 0.127 | 0.010% | 0 px | 0.001% | 29×4K |
| **Eitan** | `1533/1538` (99.7%) | 17.35 | 0.837 | 4.4 | 0.620 | 0.191% | 0 px | 0.965% | 23×4K |

---

## Troubleshooting & Operational Gotchas

- **Running one-off tools inside `recon-fast-viewer:latest`:** Always pass `--entrypoint ""` to `docker run`; otherwise `/app/entrypoint.sh` starts Nginx+Uvicorn and blocks forever.
- **PDAL path inside `opendronemap/odm:3.6.1-gpu`:** PDAL 2.9 lives at `/code/SuperBuild/install/bin/pdal` (not on default `PATH` when overriding entrypoint).
- **Never run two ODM containers concurrently:** Monolithic `1280 px` fusion peaks up to `97 GB` RAM (`--docker-memory 110g`).
- **Building `scene-recon-render` on a fresh EC2 box:**
  ```bash
  docker build -f scripts/Dockerfile.region-render -t scene-recon-render:c270950ee59a3ffabeac51a8 scripts/
  ```
- **Manual COPC build (if needed outside Stage 13):**
  ```bash
  docker run --rm --entrypoint "" \
    -v /home/ubuntu/recon-data/odm-v2-unified:/unified:ro \
    -v /home/ubuntu/recon-viewer-cache:/cache \
    opendronemap/odm:3.6.1-gpu \
    /code/SuperBuild/install/bin/pdal translate \
      /unified/<site>/odm_filterpoints/point_cloud.laz \
      /cache/sites/<site>/variants/odm_v2_unified/cloud.copc.laz \
      --writers.copc.threads=12
  ```

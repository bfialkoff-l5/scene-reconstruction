# Region ODM v2 (`region-odm-v2`) — Single Unified Recipe & Verification

`src/scene_recon/region/odm_v2/` (console script `scene-recon-odm-v2`, plus `scene-recon-region`
for Stage 0 selection and `scene-recon-viewer-pack` for Recon Viewer v2) implements the
site-agnostic, strictly from-scratch **Single Unified Recipe** verified **7-for-7** across
**Kfar Saba, Psagot, Raba, Kokav, Dvira, Bislah, and Eitan** with one identical code path,
zero site-specific parameter overrides, zero rotation priors, and zero SCAN constraints.

**Active Docker images (fresh EC2 bootstrap):**
- `opendronemap/odm:3.6.1-gpu` (`@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1`) — `docker pull opendronemap/odm:3.6.1-gpu`. Custom `odm-osfm:rotprior` / `third_party/opensfm` fork is retired.
- `scene-recon-render:c270950ee59a3ffabeac51a8` — `docker build -f scripts/Dockerfile.region-render -t scene-recon-render:c270950ee59a3ffabeac51a8 scripts/`.
- `recon-fast-viewer:latest` (`tools/fast_viewer/`) — `docker compose -f tools/fast_viewer/compose.yml up -d --build`. Legacy `tools/webodm_review/` is retired.

**Typical E2E runtime & footprint (`g6.4xlarge`: 16 vCPU, 1× L4, 121 GB RAM):** `45–75 min` total wall-clock per site (`Stage 0` `5–10 min`, `Stages 1–6` `10–20 min`, `Stage 7` monolithic `1280 px` fusion `15–25 min` peaking `46–97 GB` RAM, `Stage 8` `10–20 min`, `Stages 9–13` `5–10 min`), NVMe scratch peak `~35–60 GB/site`, compact EBS deliverable `1.5–2.6 GB/site`.

---

## Valuable Learned Lessons & Dead Ends Never to Repeat

1. **Close-target lab focus breathing (`+5–6%` focal error):** Lab `intrinsicK.csv` overstates infinity focal length by ~5–6%. Internal `2b5_precal_intrinsics` + regularized Stage 3 BA priors anchored to `precal`/sensor center (with tightened `p1`/`p2` and `precal` fallback) eliminate focal bias and oblique `cx`/`cy` drift (`-113/+125 px` → `2.8–21.7 px`).
2. **Never enable rotation priors or SCAN constraints:** Both caused vertical domes (`3–5 m`) and thousands of floating faces. Always keep `bundle_use_rotation_prior: false` and zero SCAN constraints.
3. **Stock ODM `opensfm/masking.py:63` no-op bug:** OpenSfM's built-in mask check returns `True` unconditionally in `opendronemap/odm:3.6.1-gpu`; feature filtering must happen post-detection on `.features.npz` (TL/TR propeller corners + top 12% horizon).
4. **Adaptive ORB+FMat lookahead beats fixed-distance spacing:** Fixed 4 m spacing starved turns and low-AGL legs; closed-loop tracking (`prev_safe` hysteresis) + tracking-verified consolidation lifted all 7 sites to `98.7–100%` single-component registration. Use `--stop-after prepare` so Stage 0 also writes `sparse/odm_input/{images,geo.txt,cameras.json}` (template: `docs/profiles/eitan-odm-v1.json`).
5. **Monolithic `1280 px` (`--sub-scene-area 0`) + `--openmvs-filter-th 0` + `--pc-filter 15.0`:** Sub-scene tiling caused seams and double-sheet Z-bimodality; OpenMVS `-20` visibility filtering stripped tree canopies. Monolithic 3-view fusion keeps canopies intact with `< 0.71%` bimodality across all 7 sites.
6. **Locked monolithic GPU `RefineMesh L1`:** Head-to-head testing showed `--refine-mode l1` outperforms `tiled_l0`, which created seam creases and degraded ground NCC/PSNR.
7. **2D curved undistort border masks in BOTH `texrecon_datacost.py` and `radiometric_norm.py`:** Exact 2D curved undistortion valid masks (`10 px` erosion + 4-edge distance-transform feather) eliminated black-bar texture shingles (`0 px` border leak 7/7).
8. **Full-SO(3) roll-flip pruning + per-flight DTM Z-coherence:** Eliminated `70k+` floating faces on repetitive desert terrain (Bislah) and multi-flight vertical splits (`0.08–0.62 m` spread across all 7 sites).

---

## Verified 7-Site Unified Scoreboard (From Scratch, 2026-12-21)

Every site below was reconstructed from raw multi-flight video with the exact same CLI recipe
and passed **5/5 automated regression QA gates (`unified_regression_gates.passed == true`)**:

| Site | Registration | PSNR (dB) | Ground NCC | PP Drift (px) | Per-Flight Z-Spread (m) | Dense Bimodality | Undistort Leak | Low-Alt Unseen Max | Atlases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kfar Saba** | `1790/1794` (99.8%) | 20.25 | 0.443 | 21.7 | 0.081 | 0.027% | 0 px | 0.007% | 20×4K |
| **Psagot** | `1771/1786` (99.2%) | 18.04 | 0.545 | 3.2 | 0.355 | 0.707% | 0 px | 0.006% | 32×4K |
| **Raba** | `1112/1127` (98.7%) | 19.57 | 0.736 | 5.5 | 0.174 | 0.102% | 0 px | 0.173% | 30×4K |
| **Kokav** | `1417/1433` (98.9%) | 22.62 | 0.807 | 2.8 | 0.167 | 0.399% | 0 px | 0.064% | 27×4K |
| **Dvira** | `1567/1567` (100.0%) | 19.32 | 0.651 | 6.8 | 0.463 | 0.413% | 0 px | 1.364% | 14×4K |
| **Bislah** | `1727/1748` (98.8%) | 24.92 | 0.719 | 4.7 | 0.127 | 0.010% | 0 px | 0.001% | 29×4K |
| **Eitan** | `1533/1538` (99.7%) | 17.35 | 0.837 | 4.4 | 0.620 | 0.191% | 0 px | 0.965% | 23×4K |

---

## Pipeline Architecture (Stage 0 + Stages 1–13)

```
Stage 0: selection + tracking-verified consolidation (scene-recon-region)
   │
   ▼
prep → sparse → selfcal → gate → geolock → undistort → dense → mesh_ortho
  → calibrate_outputs → provenance → quality → synthetic_flights → publish_viewer
```

### Stage 0 — Adaptive Visual-Tracking Selection (`selection.py`, `consolidation.py`)
- Closed-loop `ORB(1000) + Lowe(0.80) + FMat(2.0 px) @ 640 px` lookahead hysteresis (`prev_safe`) replaces fixed-distance spacing:
  - AGL-scaled distance bounds: `d_min = max(1.8, 0.025 * H_AGL)`, `d_max = min(6.5, 0.085 * H_AGL)`, `Δθ_max = 8.0°`.
  - ROI mask excluding TL/TR propeller corners and top 20% horizon; triggers `tracking_bridge` whenever inliers `< 65` or `4×3` grid coverage `< 5/12`.
- Tracking-verified consolidation never drops `tracking_bridge`/`turn_bridge` frames or opens inter-frame gaps `> d_max`, with a cruise-only `max_images = 2400` budget guard.

### Stages 1–4 — Hardened SfM, Pre-Calibration & Self-Calibrated BA
- **Stage 1 (`prep`)**: OpenSfM `(w-1)/2` principal-point convention, `bundle_use_rotation_prior: false`, `sift_peak_threshold: 0.035`, `feature_min_frames: 12000`, `matching_order_neighbors: 20`, `matching_gps_neighbors: 80`, `matching_vlad_neighbors: 64`.
- **Stage 2 (`sparse`)**:
  - `1920 px` RootSIFT + parallel post-detection `.features.npz` filter (drops TL/TR propeller corners + top 12% horizon, bypassing stock ODM's `opensfm/masking.py:63` no-op).
  - Deterministic 64-center SIFT-VLAD codebook (`build_vlad_codebook.py`).
  - Internal single-pass `2b5_precal_intrinsics` (`precal_intrinsics.py`): stratifies up to 180 frames across flights via zero-copy hardlinks to resolve close-target lab focus breathing (~5–6% focal overstatement) before full matching.
  - Lossless GPU cuBLAS/NVRTC exhaustive FP32 matcher (`fast_match_features.py`) + cross-flight footprint-overlap pair injection + guided epipolar rescue (`Lowe 0.88`, `1.5 px` RANSAC) → bit-exact C++17 Union-Find tracks (`fast_create_tracks.py`) → parallel C++17 OpenMP incremental reconstruction (`fast_reconstruct.py`, `fast_triangulate.py`).
  - Full-SO(3) roll-flip & sky-shot repair guard (`repair_rolled_shots.py`) with orphaned 3D point pruning.
- **Stage 3 (`selfcal`, `run_selfcal_full_ba.py`)**: Two-stage Brown BA anchored on `precal`/sensor center with scaled physical priors (`focal_sd=0.05`, `cx/cy_sd=0.0005`, tightened `p1/p2`), 2× multi-flight track weighting, automatic post-BA sanity fallback to `precal`, and per-flight `Z - DTM` coherence check (`< 1.5 m`) with automatic Stage 2 vertical-GPS rescue re-BA if any flight drifts vertically.
- **Stage 4 (`gate`, `check_sparse_gate.py`)**: Verifies registration, component count (`1`), orientation (`0` sky shots), intrinsics drift, and per-flight DTM vertical coherence (`stage1_sparse_gate.json`).

### Stage 5 — Rigid 4-DOF Global Geo-Lock (`geolock_4dof.py`)
- Enabled via `--reference-ortho-gpkg` + `--reference-dtm-gpkg`.
- Solves a strict rigid 4-DOF transform (`dE, dN, dZ, yaw`; `roll=0, pitch=0, scale=1`) via multi-scale structure-tensor NCC (including `0.25×`/`0.5×` macro tier) + RANSAC, applying exact $SE(3)$ transforms with `< 1e-9 px` reprojection invariance (graceful GPS fallback if optional safety gates fail).

### Stages 6–8 — Monolithic `1280 px` Dense, Graph-Cut Mesh + GPU `RefineMesh L1` & Border-Masked `4K` Texturing
- **Stage 6 (`undistort`)**: `1920 px` undistorted TIF export + OpenMVS scene export.
- **Stage 7 (`dense`, `run_openmvs_dense.py`)**: Monolithic `1280 px` GPU depthmaps & single-pass fusion (`--sub-scene-area 0`, RAM-safe fallback if `n_shots * (res/1280)^2 > 2200`), `--number-views-fuse 3`, `--openmvs-filter-th 0`, ceiling + far-horizon XY speck stripping, ODM `--pc-filter 15.0`.
- **Stage 8 (`mesh_ortho`, `openmvs_mesh.py`, `radiometric_norm.py`, `texrecon_datacost.py`)**:
  - Reuses Stage 7 `scene_dense_full.mvs` directly (no duplicate fusion).
  - Delaunay Graph-Cut `ReconstructMesh` (`--mesh-target-faces 4000000`, `--mesh-min-point-distance 2.8`, `--mesh-smooth 0`, `--mesh-taubin-iters 2`, `--mesh-close-holes 60`) + locked monolithic GPU **`RefineMesh L1`** (`--refine-mode l1`; tiled L0 was benchmarked and retired due to seam creases and worse PSNR/NCC) + 12 m conforming bisection + `scene_dense.ply` outer-skirt trim.
  - Cross-flight radiometric normalization (`--radiometric-norm`) + exact 2D curved undistortion valid-pixel mask (`10 px` erosion + 4-edge distance-transform feather ramp) in both `texrecon_datacost.py` and `radiometric_norm.py` → eliminates undistortion border leaks (`0 px` across all 7 sites).
  - GPU ModernGL Face-ID Z-Buffer custom `-D .spt` datacost (`85°` incidence, grazing `< 12°` downweight, Pass-4 neighbor-label unseen-face fill) → `texrecon` → lossless `4K` UV atlas repack (`--repack-atlases`).
  - Stage 8d border-masked `5 cm` GeoTIFF orthophoto + georeferenced LAZ.

### Stages 9–10 — Calibrated Camera Exports, Per-Frame GT Refinement & Provenance
- **Stage 9 (`calibrate_outputs`, `fast_lk_engine.py`, `brown_pose_ba.py`, `refine_gt_poses.py`)**:
  - Exports `<workspace>/calibrated_camera/{cameras.refined.json, intrinsicK.refined.csv, refined_extrinsics.csv, camera_calibration_report.json}`.
  - When `--raw-flights-dir` or `--flight-records` is provided, runs CUDA GPU 4-level pyramidal Lucas-Kanade + Brown LM BA + VI polish to emit per-frame `gt_<stream>.refined.csv` (`8–17×` faster than CPU, `98–100%` visual lock).
- **Stage 10 (`provenance`)**: Embeds `mesh_sha256`, precal, geo-lock, and calibration receipts into `odm_input/provenance.json`.

### Stages 11–13 — Quality QA Gates, GPU Synthetic Flights & Recon Viewer v2 Publish
- **Stage 11 (`quality`, `mesh_quality.py`, `flythrough_quality.py`)**: Writes `<workspace>/mesh_quality/mesh_quality_report.json`, diagnostic maps, and GPU flythrough contact sheet, enforcing **5 automated regression gates (`unified_regression_gates`)**:
  1. `undistort_border_leak_px == 0`
  2. `intrinsics_pp_drift_px <= 30.0` AND `max_abs_tangential <= 0.003`
  3. `per_flight_dtm_z_spread_m < 1.5`
  4. `dense_z_bimodality_frac < 0.01` (`1.0%`)
  5. `fake_edge_shingle_ratio` uncorrelated alarm false
- **Stage 12 (`synthetic_flights`)**: Renders 2-clip GPU video suite (`gt_original.mp4` 30 s side-by-side Real vs Synthetic + `novel_crosshatch.mp4` 120 s multi-angle Low–Med–High AGL) + `<site>-videos.json` + `contact-<site>.png`.
- **Stage 13 (`publish_viewer`, `viewer_publish.py`)**: Idempotently (`mesh_sha256`) packs PMTiles (ortho + optional reference), OGC 3D Tiles 1.1 (`Meshopt + KTX2`), streaming PDAL COPC point cloud (`cloud.copc.laz`), persisted `shots.geojson`, and hardlinked synthetic flight videos directly into `/home/ubuntu/recon-viewer-cache`.

---

## Key CLI Flags (`scene-recon-odm-v2`)

| Flag | Default | Description |
|---|---|---|
| `--docker-memory` | `110g` | Container memory limit for monolithic `1280 px` fusion |
| `--sift-peak-threshold` | `0.035` | RootSIFT peak threshold (`feature_min_frames=12000`) |
| `--no-precal-pass` / `--force-precal-pass` | auto (`>220` imgs) | Control internal Stage 2 `2b5_precal_intrinsics` subset (`--precal-max-images 180`) |
| `--reference-ortho-gpkg` / `--reference-dtm-gpkg` | `""` | Reference maps for Stage 5 Geo-Lock and Stage 3/11 DTM checks |
| `--depthmap-resolution` | `1280` | GPU OpenMVS depthmap resolution (px) |
| `--sub-scene-area` | `0` | `0` = unified monolithic fusion (auto-splits only above RAM safety threshold) |
| `--number-views-fuse` / `--openmvs-filter-th` | `3` / `0` | OpenMVS fusion views & filter threshold (`0` skips `-20` canopy loss) |
| `--pc-filter` | `15.0` | ODM `FPCFilter` statistical outlier threshold |
| `--mesh-method` | `openmvs_graphcut` | 3D meshing backend (`openmvs_graphcut` or legacy `poisson`) |
| `--mesh-target-faces` / `--mesh-min-point-distance` | `4000000` / `2.8` | OpenMVS `ReconstructMesh` density & decimation |
| `--mesh-smooth` / `--mesh-taubin-iters` / `--mesh-close-holes` | `0` / `2` / `60` | Laplacian smooth, volume-preserving Taubin iterations, hole-close threshold |
| `--refine-mesh` / `--refine-mode` | `True` / `l1` | Locked monolithic GPU `RefineMesh L1` (`l1`, optional `tiled_l0`) |
| `--radiometric-norm` / `--repack-atlases` | `True` / `True` | Cross-flight exposure balance & lossless `4K` UV atlas repacking |
| `--custom-texrecon-datacost` / `--texrecon-max-angle-deg` | `True` / `85.0` | GPU Face-ID Z-Buffer + 2D curved undistort mask + Pass-4 unseen fill |
| `--raw-flights-dir` / `--flight-records` | `""` / `[]` | Raw video & GT CSV inputs for Stage 9 per-frame refinement & Stage 12 side-by-side video |
| `--fast-viewer-cache` / `--fast-viewer-tmp` | `/home/ubuntu/recon-viewer-cache` / `/opt/dlami/nvme/fast-viewer-tmp` | Recon Viewer v2 Stage 13 publish paths |
| `--review-variant` / `--review-label` | `odm_v2_main` / `""` | Variant key & display label (standalone `4K` auto-expands to `<N>×4K`) |
| `--from-stage` / `--stop-after` | `prep` / `publish_viewer` | Resume or isolate any stage in `STAGES` |

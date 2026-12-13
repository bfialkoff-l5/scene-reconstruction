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
   - `tools/webodm_review/` — private WebODM 4.0.1 static review wrapper (Ortho, Point cloud, Mesh, and `Flights` tab with synced 2D flight-path minimap).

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

## Queued Future Improvements
- Optional post-BA rigid 4-DOF (`dE, dN, dZ, yaw`) snap to reference `.gpkg` to remove the `1.8–4.5 m` GPS datum offset without introducing vertical tilt.
- Internal single-pass camera calibration refinement (no manual edits to raw inputs or second CLI invocation).
- Ashkelon single-flight (Camera C) regression test.

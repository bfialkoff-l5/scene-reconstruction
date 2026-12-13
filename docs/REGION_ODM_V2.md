# Region ODM v2 (`region-odm-v2`) — Cross-Site Verification & Tooling

`tools/odm_v2/` implements the site-agnostic, strictly from-scratch **Repaired ODM v2**
pipeline verified across three distinct five-flight Israeli aerial sites (**Dvira**,
**Eitan**, and **Bislah**) with zero rotation priors, zero SCAN constraints, and zero
site-specific parameter tuning.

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
2. **Full-SO(3) roll-flip & continuity guard (`tools/odm_v2/repair_rolled_shots.py`)**: on repetitive desert terrain (Bislah), incremental OpenSfM occasionally admitted rolled (`R[1,2] > 0`) or sequentially discontinuous frames, which generated `72,705` floating 3D mesh faces. Pruning those frames + sky points and re-resecting with explicit `R[2,2] < 0`, `R[1,2] < -0.3`, GPS, and close-frame continuity checks dropped floating faces from `72,705 -> 0` and open-ground `>3 m` spread to `0.000%`.
3. **Included companion tools**:
   - `tools/odm_v2/` — end-to-end `region-odm-v2` pipeline runner and stage scripts.
   - `tools/synthetic_flights/` — reusable GPU ModernGL/EGL synthetic flight video generator (including frame-locked `--gt-video` Real vs. Synthetic side-by-side rendering).
   - `tools/webodm_review/` — private WebODM 4.0.1 static review wrapper (Ortho, Point cloud, Mesh, and `Flights` tab with synced 2D flight-path minimap).

## Queued Future Improvements
- Optional post-BA rigid 4-DOF (`dE, dN, dZ, yaw`) snap to reference `.gpkg` to remove the `1.8–4.5 m` GPS datum offset without introducing vertical tilt.
- Per-camera infinity-focus calibration seeds (`Cam A: fx=2151.7`, `Cam B: fx=2162.6`).
- Stage-1 sparse/self-cal runtime optimization.
- Parity check against stock `opendronemap/odm:3.6.0-gpu` to retire `third_party/opensfm` (`Line5-ai/OpenSfM`) and `odm-osfm:rotprior`.
- Ashkelon single-flight (Camera C) regression test.

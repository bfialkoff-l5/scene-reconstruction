# Eitan recovery experiment, 2026-10-17

These scripts are a single-run recovery/comparison harness, not the consolidated
region pipeline entry point. Paths and container identities are explicit.

The original run and SHA256-verified persistent backup are frozen. New work is on
NVMe under `eitan_recon/recovery-20261017`; published products go to a separate
persistent `~/eitan-results/20261017-recovery/` directory.

- `audit_calibration.py`: review saved rejected candidates against fixed validation
  populations, including the native active FIT graph.
- `refine_calibration.py`: condition landmarks using FIT only; compare fixed-camera
  and shared Brown calibration from the same starting graph. Freeze SCREEN before
  candidate evaluation. No terrain/reference fitting. Preserve all cameras and
  require positive depth plus local and aggregate validation gates.
- `tiled_ortho.py`: clip a derived rendering copy of textured triangles with UV
  interpolation, render at most 4096px per side, timeout native children, resume
  by hashes, and assemble a fixed AOI GeoTIFF by windows. Originals are unchanged.
- `finish_baseline_25d.py`: texture the saved baseline terrain surface and tile it.
- `build_calibrated_products.py`: only after accepted calibration and final refit,
  create fresh 640px depth maps in a 40GiB capped container. This is an explicit
  bounded experiment, not an accepted new-camera probe. Keep the full LAZ; budget
  graph-cut separately; skip previously failing optional RefineMesh; produce both
  3D and terrain orthos.
- `publish_baseline.py`: validate and copy finished baseline products to persistent
  storage without changing the verified recovery backup.
- `overnight.py`: wait for validation/refit, additionally require the calibration
  to beat the fixed-camera control, run the capped product worker, verify checksums
  and ZIP CRC, and publish. Failures remain explicit in `overnight-status.json`.

Worker environment uses the pinned native image, native OpenSfM overlay and LP64
BLAS shim from the original run. Logs retain native commands and measured RSS.
Output pixel spacing is not source resolution or independently surveyed accuracy.

## Regional scope review

The conditioned full-Brown trial passed physical, positive-depth and per-camera
checks and reduced frozen SCREEN median/p90 from 1.350/3.059px to 0.989/2.285px.
Its original global verdict remains rejected: native 20m tile `-32,-8` regressed
in median from 0.981 to 1.365px (p90 improved 2.307 to 2.223px).
`audit_local_tile.py` located all 33 observations on 12 tracks outside the frozen
AOI in both reconstructions. `prepare_scoped_candidate.py` records an explicit,
post-hoc AOI-scoped comparison approval; it does not overwrite the original
verdict or claim fresh independent validation. `finalize_sparse.py` performs the
fixed-camera refit in a fresh process to free calibration graph memory first.

Terrain texturing of the original 3.94M-face mesh reached the 24GiB container cap.
The retry derives an AOI+20m terrain surface from the same full cloud with a
900,000-vertex cap (approximately 1.8M faces), recording that choice. The original
cloud, saved 3D mesh and original terrain mesh remain unchanged. Heavy terrain
texturing finishes before calibrated dense reconstruction is allowed to start.
The installed CPU mesher still links libcuda, so workers use the pinned image
with driver libraries exposed via `--gpus all`.

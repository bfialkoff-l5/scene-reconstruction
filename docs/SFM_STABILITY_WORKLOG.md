# SfM Stability Worklog

This is an untracked, branch-portable grounding document for the multi-branch SfM
stabilization effort. Keep it out of commits until the direction is validated.

## Current Branch Context

- `main` at `02b95e8`: recovered stock baseline, position-only `geo.txt`, stock
  `opendronemap/odm:gpu`.
- `investigate/flip-determinism`: investigation branch with variance harnesses and
  non-determinism notes.
- `betzalel/improve_keyframe_selection`: experimental explicit co-visibility pair-list
  matching with `EXPLICIT_PAIRS=1`.
- `experiment/rotation-prior`: experimental OpenSfM rotation-prior integration using
  `rotation_priors.json` and the `Line5-ai/OpenSfM` fork.
- `Line5-ai/OpenSfM rotation-prior-patch`: OpenSfM-side `RotationPriorError` /
  `AddRotationPrior` implementation.

## Working Hypothesis

The project is not blocked by ODM being fundamentally incapable of oblique aerial
reconstruction. The issue is a brittle SfM optimization problem with multiple plausible
basins.

The serious root-cause levers are:

- Better and less stochastic match-pair selection through explicit co-visible pairs.
- Stronger world-frame/orientation constraints through real rotation priors or control
  points.
- Less dangerous calibration freedom during fragile solves.
- Selection and matching that create redundant loops, not just coverage.

Gating and run QA are useful as guardrails, but they do not by themselves improve root
cause stability.

## Durable Findings So Far

- Bad runs often still reconstruct nearly all images, so "lost hundreds of cameras" is
  not the dominant explanation for the observed failures on the current 475-frame input.
- Good and bad runs can have similar shot counts and sparse point counts, while CE90,
  optimized intrinsics, robust sparse support, and orthophoto extent diverge.
- Stock position-only `geo.txt` means existing successful runs do not prove that ODM is
  consuming yaw/pitch/roll as reconstruction priors.
- ODM documentation says `geo.txt` yaw/pitch/roll are currently used only for radiometric
  calibration, so orientation stabilization probably requires deeper OpenSfM integration
  or a verified alternate metadata path.
- The two existing experimental branches map well to the two main root causes:
  explicit pairs address match graph instability; rotation priors address missing
  orientation/world-frame constraints.

## Current Action

Validate root-cause branches as isolated interventions before combining them. Initial
read-only branch inspection has started from `investigate/flip-determinism` without
switching the dirty worktree.

Priority order:

1. Inspect and understand `betzalel/improve_keyframe_selection`.
2. Inspect and understand `experiment/rotation-prior` and the OpenSfM fork wiring.
3. Define frozen-input experiments that compare:
   - stock baseline,
   - explicit pairs only,
   - rotation priors only,
   - explicit pairs plus rotation priors if both are individually promising.
4. Use the same metrics across all branches:
   - CE90 and LE90,
   - reprojection error,
   - reconstructed shots,
   - sparse point count,
   - track length,
   - match graph connectivity and cross-track links,
   - final camera intrinsics,
   - robust sparse XY support,
   - fast-orthophoto extent after full validation.

## Branch Inspection Notes

### Explicit pairs branch

Branch: `origin/betzalel/improve_keyframe_selection`

What is implemented:

- `ExplicitPairListBackend` writes `covis_pairs.json`.
- Pair list is `co-visibility edges ∪ sequential window`.
- `EXPLICIT_PAIRS=1` in `run_odm.sh` sets `COVIS_PAIRS_FILE`.
- `docker/covis_shim/covis_pairs_shim.py` patches
  `opensfm.pairs_selection.match_candidates_from_metadata` inside the ODM container.
- The shim hard-fails instead of silently falling back to GPS k-NN when the pair list is
  unusable.
- Tests cover pair generation, backend artifacts, shim behavior, and matching coverage.

Current interpretation:

- This is real infrastructure and should be preserved.
- It attacks match-candidate stochasticity and graph conditioning.
- Existing `docs/FINDINGS.md` on the rotation-prior branch says explicit pairs were
  matching-clean but CE90-neutral on this flight in earlier tests. Treat it as a useful
  ingredient, not as the main proven fix.

### Rotation-prior branch

Branch: `origin/experiment/rotation-prior`

What is implemented:

- `write_rotation_priors()` exports per-image OPK degrees to `rotation_priors.json`.
- `geo.txt` remains position-only by design.
- `run_odm.sh` exports `SCENE_RECON_ROTATION_PRIORS` and `SCENE_RECON_GPS_DOP`.
- `docker/opensfm-build.Dockerfile` rebuilds OpenSfM inside a derived ODM image.
- `third_party/opensfm` is a submodule pinned to `3b44c559`.
- Tests verify OPK round-trip back to the expected world-to-camera rotation and verify
  that `geo.txt` remains position-only.

Current interpretation:

- This is the most direct root-cause branch for the global rotation flip.
- It intentionally bypasses ODM `geo.txt` yaw/pitch/roll because that path was found lossy
  and harmful for this strapdown/oblique camera.
- It still needs end-to-end validation on the current EC2/data state before being trusted.

### Calibration stability axis

`docs/FINDINGS.md` on `origin/experiment/rotation-prior` documents a separate problem:
self-calibration can be unreliable because EXIF-less frames leave OpenSfM's focal prior at
`0.85`, while `cameras.json` supplies an initial value rather than a tight prior. Bad
self-cal runs can push focal/principal point into implausible values while keeping
reprojection deceptively low.

Current interpretation:

- Rotation priors and explicit pairs should be tested with fixed intrinsics first, then
  with seeded self-cal as a second axis.
- A later "focal pin" / prior-tightening patch may be needed if self-cal is still desired.

## Near-Term Experiment Design

Use a frozen `odm_input` source when possible so branch changes are tested against the
same selected frames, `geo.txt`, and `cameras.json`.

For each candidate recipe:

- Run OpenSfM-only variance first, not full orthophoto.
- Use at least 5 repeated runs before trusting a conclusion.
- Do not classify success from CE90 alone; require sane intrinsics and robust sparse
  support.
- Only run full fast-orthophoto after OpenSfM metrics are stable.

Candidate matrix:

- Stock baseline with current known-good options.
- Explicit pair list matching with `EXPLICIT_PAIRS=1`.
- Rotation-prior pipeline with the OpenSfM fork.
- Fixed intrinsics versus seeded self-calibration as a diagnostic axis.
- Combined explicit pairs plus rotation priors if branch integration is tractable.

## Questions To Resolve

- Does explicit pair-list matching reduce bad-basin frequency without orientation priors?
- Does the rotation-prior branch stabilize CE90 on the same frozen input?
- Do rotation priors still help when the match graph is explicit and well-conditioned?
- Is self-calibration still beneficial once the pose graph is stabilized, or should
  reconstruction first use fixed intrinsics and only refine later?
- Would a small set of GCPs or pseudo-control points from the reference orthophoto
  outperform rotation priors as a simpler world-frame constraint?

## Branch Workflow Notes

- Keep this file untracked while moving between branches.
- Before switching branches, check for unrelated dirty files and avoid overwriting them.
- Use this document as the handoff state rather than committing branch-specific notes
  prematurely.
- When an experiment produces a validated conclusion, promote the relevant section into
  a tracked doc on the branch where that conclusion belongs.

## Local Worktrees

Created to avoid switching the dirty primary checkout:

- `/home/ubuntu/scene-reconstruction-worktrees/explicit-pairs`
  - branch `wt-explicit-pairs`
  - tracks `origin/betzalel/improve_keyframe_selection`
  - tip `eb5a36a`
- `/home/ubuntu/scene-reconstruction-worktrees/rotation-prior`
  - branch `wt-rotation-prior`
  - tracks `origin/experiment/rotation-prior`
  - tip `6e52ff5`

The primary checkout remains on `investigate/flip-determinism` with existing dirty files
untouched.

## Checks Completed

- Explicit-pairs worktree:
  - `uv sync --all-extras`
  - `pytest tests/test_explicit_pairs.py tests/test_covis_shim.py tests/test_matching_coverage.py -q`
  - result: `9 passed`
- Explicit-pairs ODM input:
  - command: `DATA_ROOT=/data GEO_RESOURCES=/data/geo-resources ./scripts/build.sh 0088_20260122_eitan_1 --select-only --terrain-gpkg /geo/DSM/israelDTM.gpkg --ray-grid 48 27`
  - run: `/data/odm-results/0088_20260122_eitan_1/runs/20260629094204`
  - emitted `covis_pairs.json`
  - pair count: `13798`
- Rotation-prior worktree:
  - `uv sync --all-extras`
  - `pytest tests/test_export.py tests/test_covisibility.py -q`
  - result: `5 passed`
- Rotation-prior setup:
  - initialized `third_party/opensfm` at `3b44c559`
  - built patched image `odm-osfm:rotprior`
  - image id: `6540018edf64`
- Rotation-prior ODM input:
  - command: `DATA_ROOT=/data GEO_RESOURCES=/data/geo-resources ./scripts/build.sh 0088_20260122_eitan_1 --select-only --terrain-gpkg /geo/DSM/israelDTM.gpkg --ray-grid 48 27`
  - run: `/data/odm-results/0088_20260122_eitan_1/runs/20260629094517`
  - emitted `rotation_priors.json`
  - prior count: `475`

The first test attempt in each worktree failed because `uv run pytest` created an
incomplete `.venv`; explicit `uv sync --all-extras` fixed it.

## Validation Runs

### Rotation prior, OpenSfM only, fixed intrinsics

Run:

- worktree: `/home/ubuntu/scene-reconstruction-worktrees/rotation-prior`
- input run: `/data/odm-results/0088_20260122_eitan_1/runs/20260629094517`
- image: `odm-osfm:rotprior`
- command: `ODM_IMAGE=odm-osfm:rotprior DATA_ROOT=/data GEO_RESOURCES=/data/geo-resources ./scripts/run_odm.sh 0088_20260122_eitan_1 --run 20260629094517 -- --auto-boundary --fast-orthophoto --end-with opensfm`
- camera mode: fixed intrinsics (`OPTIMIZE_CAMERAS` unset)

OpenSfM stats:

- CE90: `17.78 m`
- LE90: `25.08 m`
- reprojection error: `1.419 px`
- reconstructed shots: `469 / 475`
- components: `1`
- average track length: `7.31`

Rotation residual against `rotation_priors.json`:

- compared shots: `469`
- median: `3.40 deg`
- p90: `8.57 deg`
- p95: `10.28 deg`
- max: `19.49 deg`
- shots over `15 deg`: `3`
- shots over `30 deg`: `0`

Interpretation:

- The global flip appears prevented in this run.
- The attitude prior is binding at the right order of magnitude.
- This run is still not a georeferencing win over the known good locked baseline, so the
  next question is whether residual CE90/LE90 comes from prior weight, alignment method,
  GPS weighting, or the fixed-intrinsics solve.

### Rotation prior + triangulation, OpenSfM only, fixed intrinsics

Run:

- worktree: `/home/ubuntu/scene-reconstruction-worktrees/rotation-prior`
- input run: `/data/odm-results/0088_20260122_eitan_1/runs/20260629095548`
- image: `odm-osfm:rotprior`
- command: `ODM_IMAGE=odm-osfm:rotprior DATA_ROOT=/data GEO_RESOURCES=/data/geo-resources ./scripts/run_odm.sh 0088_20260122_eitan_1 --run 20260629095548 -- --auto-boundary --fast-orthophoto --end-with opensfm --sfm-algorithm triangulation`
- camera mode: fixed intrinsics (`OPTIMIZE_CAMERAS` unset)

OpenSfM stats:

- CE90: `12.03 m`
- LE90: `21.59 m`
- reprojection error: `1.392 px`
- reconstructed shots: `470 / 475`
- components: `1`
- average track length: `7.26`

Rotation residual against `rotation_priors.json`:

- compared shots: `470`
- median: `3.59 deg`
- p90: `8.04 deg`
- p95: `10.56 deg`
- max: `20.54 deg`
- shots over `15 deg`: `3`

Interpretation:

- Better than incremental rotation-prior run on CE90 (`12.03 m` vs `17.78 m`), but still
  not the historical single-digit target.
- Again, no global flip signature in attitude residuals.
- This makes `triangulation + rotation priors` a promising branch to repeat, not a
  validated fix yet.

### Locked repeat: rotation prior + triangulation, OpenSfM only, fixed intrinsics

Date: 2026-06-29.

Recipe:

- worktree: `/home/ubuntu/scene-reconstruction-worktrees/rotation-prior`
- image: `odm-osfm:rotprior`
- camera mode: fixed intrinsics (`OPTIMIZE_CAMERAS` unset)
- command shape: `ODM_IMAGE=odm-osfm:rotprior DATA_ROOT=/data GEO_RESOURCES=/data/geo-resources ./scripts/run_odm.sh 0088_20260122_eitan_1 --run <run> -- --auto-boundary --fast-orthophoto --end-with opensfm --sfm-algorithm triangulation`
- input policy: fresh `build.sh --select-only` ODM input for each repeat; cached scoring and
  footprints reused.

Per-run OpenSfM results:

| sample | run | CE90 m | LE90 m | reproj px | shots | components | avg track | rot median deg | rot p90 deg | rot >15 deg |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `20260629095548` | 12.03 | 21.59 | 1.392 | 470 / 475 | 1 | 7.26 | 3.59 | 8.04 | 3 |
| 2 | `20260629104658` | 11.66 | 24.09 | 1.432 | 470 / 475 | 1 | 7.27 | 3.43 | 8.69 | 5 |
| 3 | `20260629105544` | 17.55 | 23.90 | 1.419 | 470 / 475 | 1 | 7.25 | 3.35 | 8.36 | 1 |
| 4 | `20260629110433` | 12.45 | 23.49 | 1.437 | 470 / 475 | 1 | 7.27 | 3.32 | 8.20 | 4 |
| 5 | `20260629111338` | 12.61 | 24.99 | 1.419 | 470 / 475 | 1 | 7.31 | 3.77 | 9.02 | 6 |

Aggregate:

- CE90: min `11.66 m`, median `12.45 m`, mean `13.26 m`, max `17.55 m`, stdev
  `2.42 m`.
- LE90: min `21.59 m`, median `23.90 m`, mean `23.61 m`, max `24.99 m`, stdev
  `1.25 m`.
- Reprojection: median `1.419 px`, range `1.392-1.437 px`.
- Reconstructed shots: exactly `470 / 475` for all five repeats.
- Components: exactly `1` for all five repeats.
- Rotation residual median: range `3.32-3.77 deg`; p90 range `8.04-9.02 deg`; no
  `>30 deg` outliers observed.

Interpretation:

- The catastrophic global rotation flip did not recur in 5/5 triangulation repeats.
- The attitude prior is consistently binding and the sparse graph is stable by shot count,
  components, track length, and reprojection.
- This recipe is therefore a stability improvement, but not yet an accuracy win. It locks
  CE90 into a low-teens band rather than the desired single-digit band, and LE90 remains
  around `22-25 m`.
- The next problem is no longer "coin toss between good and catastrophic" for this recipe;
  it is residual georeferencing accuracy under fixed intrinsics / current GPS weighting /
  current rotation-prior weight.

### GPS weighting sweep on stabilized rotation-prior recipe

Date: 2026-06-29.

Recipe held constant:

- rotation priors enabled via `rotation_priors.json`
- patched image `odm-osfm:rotprior`
- `--sfm-algorithm triangulation`
- fixed intrinsics (`OPTIMIZE_CAMERAS` unset)
- OpenSfM-only (`--end-with opensfm`)
- fresh ODM input per run, cached scoring/footprints reused

Only `gps_accuracy` was changed in `odm_options.json`, which makes `run_odm.sh` pass both
ODM `--gps-accuracy` and patched OpenSfM `SCENE_RECON_GPS_DOP` consistently.

Aggregate by GPS accuracy:

| GPS accuracy m | repeats | CE90 median m | CE90 range m | LE90 median m | reproj median px | shots | components | interpretation |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.5 | 3 | 4.20 | 4.13-4.22 | 2.98 | 1.482 | 470 / 475 | 1 | current best |
| 1.0 | 3 | 7.47 | 6.97-7.74 | 6.24 | 1.430 | 469-470 / 475 | 1 | stable, acceptable fallback |
| 2.0 | 2 usable | 11.06 | 10.67-11.45 | 14.18 | 1.426 | 470 / 475 | 1 | worse; third repeat hung/stale before OpenSfM artifacts |
| 3.0 | 5 | 12.45 | 11.66-17.55 | 23.90 | 1.419 | 470 / 475 | 1 | too loose |
| 5.0 | 3 | 18.50 | 16.75-18.89 | 22.47 | 1.389 | 470 / 475 | 1 | clearly too loose |

Best observed runs:

| GPS accuracy m | run | CE90 m | LE90 m | reproj px | rot median deg | rot p90 deg |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | `20260629125051` | 4.22 | 2.84 | 1.482 | 4.05 | 9.58 |
| 0.5 | `20260629125935` | 4.13 | 3.05 | 1.478 | 4.12 | 9.45 |
| 0.5 | `20260629130815` | 4.20 | 2.98 | 1.482 | 4.13 | 9.75 |

Interpretation:

- Rotation priors solved the catastrophic-flip stability problem; GPS weighting solved the
  remaining low-teens accuracy problem on this dataset.
- `gps_accuracy=0.5` is now the current best machine recipe for the 475-frame fixed-intrinsic
  OpenSfM validation: CE90 is not just single-digit, it is tightly repeatable around `4.2 m`.
- Tighter GPS weighting increases reprojection and rotation-prior residuals slightly, but not
  enough to break the sparse reconstruction: all best runs stay at `470 / 475` shots, one
  component, and track length around `7.2-7.3`.
- Very loose GPS weighting is now falsified for this stabilized recipe. It keeps the sparse
  graph healthy but lets the georeferenced solution drift.
- The stale `gps_accuracy=2` third repeat (`20260629133458`) produced no OpenSfM artifacts and
  was treated as an infrastructure/container issue rather than a reconstruction result.

### Fast-orthophoto validation of current best

Date: 2026-06-29.

Continued one current-best run through ODM fast orthophoto:

- run: `20260629125935`
- recipe: `rotation priors + triangulation + fixed intrinsics + gps_accuracy=0.5`
- command shape: `ODM_IMAGE=odm-osfm:rotprior DATA_ROOT=/data GEO_RESOURCES=/data/geo-resources ./scripts/run_odm.sh 0088_20260122_eitan_1 --run 20260629125935 -- --auto-boundary --fast-orthophoto --sfm-algorithm triangulation`
- note: removing `--end-with opensfm` caused ODM to rerun from dataset because options changed
  from the prior validation run, but it used the same input tree and recipe.

Outputs:

- orthophoto: `/data/odm-results/0088_20260122_eitan_1/runs/20260629125935/odm_input/odm_orthophoto/odm_orthophoto.tif`
- report: `/data/odm-results/0088_20260122_eitan_1/runs/20260629125935/odm_input/odm_report/report.pdf`
- CRS: `EPSG:32636`
- GeoTIFF size: `13793 x 12882`, 4 bands
- bounds: `(664260.084, 3492461.633, 664949.711, 3493105.710)`
- pixel size: `0.05 m`

Post-run OpenSfM stats:

- CE90: `4.40 m`
- LE90: `3.09 m`
- GPS average error: `2.90 m`
- reprojection error: `1.464 px`
- reconstructed shots: `470 / 475`
- components: `1`
- average track length: `7.26`

Interpretation:

- The best OpenSfM recipe survives through the fast-orthophoto product path.
- Re-running the same input tree changed CE90 slightly (`4.13 m` in the earlier
  OpenSfM-only sample to `4.40 m` here), but it stayed in the same good band and did not
  reintroduce the flip/low-teens failure mode.
- This is the first current recipe that is both stable at SfM level and validated through
  the actual fast-orthophoto QA artifact.

## Immediate Next Experiments

1. Promote `rotation priors + triangulation + fixed intrinsics + gps_accuracy=0.5` to the
   current OpenSfM validation baseline.
2. Re-test seeded self-calibration on top of the new stable recipe (`OPTIMIZE_CAMERAS=1`,
   `gps_accuracy=0.5`) as a controlled axis. Success requires CE90/LE90 staying stable and
   intrinsics staying plausible.
3. Test rotation-prior weight sensitivity in the OpenSfM fork if the config is easy to
   expose (`rotation_prior_std_deg`). Current solved rotations sit several degrees from the
   priors despite a nominal tight prior, so confirm whether the weight is actually
   controlling the intended residual.
4. Only after the above, reintroduce explicit pairs as a combined
   experiment (`rotation priors + explicit pairs`) to see whether it improves graph
   consistency without changing the core orientation conclusion.


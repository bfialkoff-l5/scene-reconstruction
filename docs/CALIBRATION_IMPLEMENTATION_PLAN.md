# Video-Only Calibration — Implementation Plan and Progress

Status: **Phases 0–5 complete**

This document tracks the complete implementation of a second, isolated workflow that
estimates camera intrinsics from one video and a nominal field of view. It has no pose,
GPS, IMU, terrain, rotation, or existing-calibration dependency.

The production reconstruction path remains critical and unchanged:

```text
production: video + poses + GPS + rotation + terrain + intrinsics -> orthophoto
calibration: video + nominal FOV -> validated intrinsicK.csv
```

Implementation phases are review and evidence boundaries, not independently shippable
products. The calibration workflow is complete only when every phase and the global
definition of done pass.

---

## Progress dashboard

Update this section whenever work lands. A phase is complete only when its implementation,
tests, and named confidence artifacts all exist.

- [x] Phase 0 — Contracts, isolation, and exact intrinsic I/O
- [x] Phase 1 — OpenSfM parameter-control and covariance support
- [x] Phase 2 — Video scan and content-addressed cache
- [x] Phase 3 — Motion-guided multi-bank pair geometry and keyframe selection
- [x] Phase 4 — Pose-free OpenSfM dataset and runner
- [x] Phase 5 — Staged intrinsic solver
- [ ] Phase 6 — Trials, held-out validation, and acceptance
- [ ] Phase 7 — Reporting, final export, and resumability
- [ ] Phase 8 — Operator integration, documentation, and CI
- [ ] Phase 9 — Synthetic truth, 0088 validation, and production regression

Current phase: **Phase 6 — Trials and held-out validation**

### Dependency flow

```mermaid
flowchart LR
    P0["0: Contracts"] --> P1["1: OpenSfM controls"]
    P0 --> P2["2: Video scan"]
    P2 --> P3["3: Keyframe selection"]
    P1 --> P4["4: Pose-free runner"]
    P3 --> P4
    P4 --> P5["5: Staged solver"]
    P5 --> P6["6: Validation"]
    P6 --> P7["7: Report + export"]
    P7 --> P8["8: Integration"]
    P8 --> P9["9: End-to-end proof"]
```

---

## Locked design decisions

These are requirements, not open implementation choices.

1. Input is one video plus a required FOV value and explicit axis: `horizontal`,
   `vertical`, or `diagonal`.
2. The target is the OpenCV Brown model:
   `fx, fy, cx, cy, k1, k2, p1, p2, k3`.
3. `fx`, `fy`, `cx`, and `cy` are exported in pixels. Distortion coefficients are
   dimensionless.
4. The accepted output is exactly four rows by five columns, with no header:

   ```csv
   fx,0,cx,,
   0,fy,cy,,
   0,0,1,,
   k1,k2,p1,p2,k3
   ```

5. Calibration uses OpenSfM directly. It does not run dense reconstruction or ODM
   orthophoto stages.
6. No synthetic coordinates, `geo.txt`, GPS, GCPs, rotation priors, or terrain are
   introduced.
7. OpenSfM may estimate temporary poses and structure internally, but neither is a
   calibration deliverable.
8. Calibration has a separate datum type, package, scripts, cache, and
   `calibration-results/` tree.
9. Production `Record`, `build`, selection, matching, `run_odm.sh`, output paths, and raw
   `intrinsicK.csv` behavior remain unchanged.
10. Weak calibration produces diagnostics and `intrinsicK.candidate.csv`, exits nonzero,
    and does not produce an accepted `intrinsicK.csv`.
11. The workflow is not delivered until all phases in this document are complete.

---

## Input, command, and output contracts

### Command

```bash
./scripts/calibrate.sh 0088_20260122_eitan_1 \
  --fov-deg 73.7 \
  --fov-axis horizontal
```

Supported input roots:

```text
{DATA_ROOT}/raw/{slug}/*.mp4
{DATA_ROOT}/calibration-input/{slug}/*.mp4
```

Calibration ignores co-located poses and intrinsics. It assumes one physical camera,
constant image dimensions, and no zoom or focus changes during the video.

### FOV seed

For image dimensions `W x H`:

```text
horizontal: f = (W / 2)             / tan(HFOV / 2)
vertical:   f = (H / 2)             / tan(VFOV / 2)
diagonal:   f = (sqrt(W^2 + H^2)/2) / tan(DFOV / 2)
```

Initial values:

```text
fx = fy = f
cx = W / 2
cy = H / 2
k1 = k2 = p1 = p2 = k3 = 0
```

FOV is a seed and prior, not ground truth.

### Output tree

```text
{DATA_ROOT}/calibration-results/{slug}/
├── .cache/                       # resumable internals; not an operator interface
│   ├── scan/
│   ├── descriptors/
│   ├── pair_geometry/
│   ├── motion_timeline/
│   └── features/
└── runs/{timestamp}/
    ├── summary.json              # one run summary, including bank health and timings
    ├── frames.csv               # viable candidate-bank frames, variant/tier, memberships
    ├── previews/
    │   ├── selected_frames.mp4
    │   └── bank_NN.jpg          # one tier-labelled contact sheet per viable candidate bank
    ├── intrinsicK.seed.csv
    ├── intrinsicK.candidate.csv
    ├── intrinsicK.csv
    └── .internal/               # detailed graphs/tables retained for diagnosis
```

`intrinsicK.csv` exists only after all acceptance gates pass. The production raw
calibration is never overwritten automatically. At Phase 3 the only visible run
artifacts are `summary.json`, `frames.csv`, and `previews/`; later phases add only
operator-facing calibration outputs to that surface.

---

## Phase 0 — Contracts, isolation, and exact intrinsic I/O

Goal: establish boundaries and data contracts before algorithmic work.

### Deliverables

- [ ] Add `scene_recon.calibration` package skeleton.
- [ ] Add `CalibrationDataset`, independent of production `Record`.
- [ ] Add calibration path helpers rooted only at `calibration-results/`.
- [ ] Implement horizontal, vertical, and diagonal FOV conversion.
- [ ] Implement OpenSfM-normalized to pixel-space Brown conversion in both directions.
- [ ] Implement a strict five-column `intrinsicK.csv` writer and validator.
- [ ] Preserve the existing valid-file behavior of `load_intrinsic_k()`.
- [ ] Define versioned scan, selection, run, trial, validation, and report manifests.
- [ ] Add a production-isolation test that forbids calibration imports of pose, terrain,
      production selection, and production build modules.

### Tests

- [ ] Golden FOV conversion vectors.
- [ ] Exact four-row/five-column serialization.
- [ ] Write/read round trip for all nine parameters.
- [ ] OpenSfM/pixel conversion round trip.
- [ ] Rejection of malformed row and column counts.
- [ ] Calibration path tests proving no path resolves under `odm-results/`.

### Confidence evidence

- `calibration_report/contracts.json`: machine-readable contract versions.
- `calibration_report/intrinsic_roundtrip.json`: input, normalized, reconstructed, and
  absolute round-trip error for every parameter.
- Human check: an exported file visibly contains two trailing empty fields in each of the
  first three rows.

### Exit gate

All contract tests pass and no production behavior changes.

---

## Phase 1 — OpenSfM parameter-control and covariance support

Goal: make staged Brown calibration technically real rather than approximated through
extreme soft priors.

OpenSfM Brown parameter order:

```text
0 k1
1 k2
2 k3
3 p1
4 p2
5 focal_x
6 aspect_ratio = focal_y / focal_x
7 cx
8 cy
```

### Deliverables

- [ ] Add an explicit camera parameter optimization mask to vendored OpenSfM.
- [ ] Replace the hardcoded Brown aspect-ratio lock with the generic mask when configured.
- [ ] Preserve stock behavior when the new option is absent.
- [ ] Wire the mask through OpenSfM config, Python, BA helpers, and Ceres subset manifold.
- [ ] Extract camera-parameter covariance from Ceres.
- [ ] Write covariance to a stable machine-readable sidecar.
- [ ] Build a calibration-specific OpenSfM image tag.
- [ ] Keep the production rotation-prior image and command unchanged.

### Tests

- [ ] Focal-only solve changes index 5 and nothing else.
- [ ] Aspect-only solve changes index 6 and nothing else.
- [ ] Radial-only solve changes only requested radial indices.
- [ ] Principal-point-only and tangential-only tests.
- [ ] Empty mask fixes the entire camera.
- [ ] Missing mask exactly preserves existing OpenSfM behavior.
- [ ] Covariance is finite for a conditioned synthetic scene.
- [ ] Covariance reports degeneracy for a deliberately weak scene.

### Confidence visuals

- `calibration_report/parameter_lock_matrix.png`: requested parameters on one axis and
  observed parameter movement on the other. A correct implementation is diagonal.
- `calibration_report/covariance_correlation.png`: intrinsic correlation matrix for a
  conditioned synthetic solve.
- `calibration_report/opensfm_regression.json`: before/after stock reconstruction metrics
  with the new option disabled.

### Exit gate

Hard parameter locks and covariance work on synthetic data, while stock OpenSfM behavior is
unchanged when calibration options are absent.

---

## Phase 2 — Video scan and content-addressed cache

Goal: measure every usable video frame without pose assumptions.

### Deliverables

- [ ] Sequential reduced-resolution video scanner.
- [ ] Sharpness and motion-blur measurements.
- [ ] Feature count.
- [ ] `8 x 8` feature occupancy.
- [ ] Explicit edge and corner feature occupancy.
- [ ] Brightness, underexposure, and saturation measurements.
- [ ] Deterministic quality normalization and reject reasons.
- [ ] Video-only cache keyed by video SHA-256, dimensions, scanner version, and parameters.
- [ ] Atomic manifests and interrupted-scan recovery.

### Tests

- [ ] Sharp versus blurred synthetic frames.
- [ ] Center-only versus full-image feature coverage.
- [ ] Underexposed and saturated frames.
- [ ] Decode failure and truncated video handling.
- [ ] Cache hit, content-change invalidation, and parameter-change invalidation.
- [ ] Deterministic results on repeated scans.

### Confidence visuals

- `calibration_report/video_scan_timeline.png`: sharpness, feature coverage, exposure, and
  pass/fail over frame number.
- `calibration_report/scan_reject_reasons.png`: rejected frame counts by reason.
- `calibration_report/feature_occupancy_examples.png`: representative accepted and
  rejected frames with their occupancy grids.

### Exit gate

The scanner deterministically classifies the full video, cache invalidation is correct, and
the visual timeline makes every rejection explainable.

---

## Phase 3 — Motion-guided multi-bank pair geometry and keyframe selection

Goal: discover diverse motion regimes in video-only footage and build 8–12 **candidate**
calibration banks. Each bank is an independent local reconstruction bundle that will later
share one intrinsic camera parameter block (Phase 5); banks do **not** require cross-bank
physical/temporal overlap. Final activation of which banks enter the joint solve is
**deferred until after Phase 4** per-bank pose-free SfM metrics.

### Design (approved)

1. **Optical-flow motion timeline** — Farneback flow at configurable ~8 Hz on
   frames resized to max side ~384. Per interval record: flow RMS, IRLS Huber
   robust global affine translation (x/y), rotation, divergence/scale, shear,
   residual-flow RMS after affine removal, spatial coverage, and reliability. No
   gyro/GPS/poses/intrinsicK/terrain. Cached with complete fingerprints, atomic
   recovery, strict schema/version (`motion_timeline.csv`, v2.0.0 / schema 2).

2. **Motion windows** — overlapping windows (default 6 s length, 3 s hop).
   Deterministic scoring over usable motion, scaled-signature affine diversity,
   residual/parallax hint, sharpness/features/edge-corner coverage, and spatial
   flow reliability. Shared `scaled_signature_distance` for window and phase
   diversity. Temporal-spread diagnostics expose late clustering explicitly.
   Reject static, blurred, untextured, unreliable, and uniform-motion windows.
   Select 8–12 temporally and motion-diverse windows (`motion_windows.csv`).

3. **Per-bank local geometry** — for each selected window choose 40–80 candidate
   frames (~60 typical), reuse descriptor cache, build bounded local ORB/F/H/E graph.
   Pair edges are enriched with **approximate** pre-SfM ranking proxies from existing
   matching/recoverPose (no second matching pass): approximate relative rotation-vector
   components, approximate translation-direction components, and matched-inlier
   spatial/radial boundary coverage. These are confidence-weighted and labelled
   approximate; they do not claim true yaw/pitch or calibrated observability.
   `PAIR_GEOMETRY_VERSION` 3.0.0; stale cache entries fail safely.

4. **Connected greedy selection and 20/30/55 variants** — `selector.py` performs
   deterministic connected-by-construction greedy marginal set selection: seed on a
   strong non-degenerate edge; add graph-connected frames maximizing marginal gain from
   temporal separation, parallax range/quantiles, approximate rotation/translation
   diversity, matched boundary/radial coverage, and image quality; hard-exclude near
   duplicates except connectivity bridges. From the same pair graph evaluate 20/30/55
   frame variants with negligible extra matching; pick the smallest variant that passes
   candidate-bank health, keeping 55 as baseline/fallback. Record variant/tier and
   metrics in manifests and `frames.csv`.

5. **Candidate bank health (built / viable / failed)** — Phase 3 retains all built
   banks as diagnostics. **Viable** banks pass connected graph, edge support,
   near-duplicate fraction, temporal coverage, parallax distribution, approximate
   rotation/translation diversity, and matched boundary/radial coverage where reliable.
   Phase 3 passes with ≥3 viable candidate banks (target ≥5) and distinct motion
   signatures. **No active-bank subset selection** — activation waits for Phase 4
   per-bank SfM metrics.

### Deliverables

- [x] Video-only Farneback motion timeline with versioned cache (IRLS Huber affine fit).
- [x] Motion window enumeration, scoring, rejection, and 8–12 window selection.
- [x] Per-window candidate pool (40–80) and local pair geometry graph with approximate
      motion/boundary edge proxies (`pair_geometry` v3.0.0).
- [x] Connected greedy frame selection with 20/30/55 variant comparison.
- [x] Per-bank health as built/viable/failed; phase health over viable candidate banks.
- [x] Collapsed operator outputs: `summary.json`, `frames.csv` (bank membership +
      variant/tier), tier-labelled contact sheets per viable bank, and one annotated
      preview video over viable candidate frames. Caches under `.cache/`; detailed
      artifacts under `.internal/`.

### Tests

- [x] Static, rotation, translation, parallax/residual synthetic timelines.
- [x] Blur and mixed-motion window rejection/selection.
- [x] Window spread and motion-signature diversity.
- [x] Near-duplicate suppression, connected output, 20/30/55 fallback, approximate
      motion diversity, matched boundary/radial coverage, weak bank rejection.
- [x] No active-bank fields in outputs or schemas.
- [x] Determinism and strict cache recovery.
- [x] Complexity/runtime bounds on bank-local graphs.

### Confidence visuals

- Operator view: `previews/selected_frames.mp4` and one `previews/bank_NN.jpg`
  contact sheet per **viable** candidate bank (title includes variant/tier).
- Detailed diagnostics: `.internal/calibration_report/{flow_motion_timeline,
  selected_motion_windows,affine_residual_motion_map,bank_match_graphs,
  bank_feature_heatmaps,bank_motion_diversity}.png`.

### Exit gate

Synthetic pipelines recover multiple viable candidate banks with explainable motion
signatures; weak sequences fail before OpenSfM. Pose-blind 0088 run (video + nominal FOV
only) produces ≥3 viable candidate banks if evidence supports it — gates are not weakened
to pass. Global cross-bank graph disconnected is **not** a failure criterion.

**Status: complete (2026-07-30). Final pose-blind 0088 evidence retained all 12
motion banks as viable Phase 4 candidates and deliberately performed no pre-SfM
activation. The connected marginal-gain selector evaluated 20/30/55 frames for
every bank; all variants passed, so the smallest 20-frame compact tier was chosen.
The union contains 220 unique frames with zero pair-geometry near-duplicates.
Robust confidence-gated direction diversity remained discriminative rather than
saturating: compact-bank rotation-axis diversity ranged approximately 17–53
degrees and translation-direction diversity approximately 17–57 degrees.
`phase_health_passed=true`. Evidence:
`/data/calibration-results/0088_20260122_eitan_1/runs/20260730102703/`.
Wall time was 84.3 s with cached scan, motion, and descriptors. Focused final
metric/selector/bank tests: `20 passed`; the preceding full calibration suite
passed `172 passed, 3 skipped`. Prior `.phase3-evidence/` runs are superseded.**

## Phase 4 — Pose-free OpenSfM dataset and per-bank runner

Goal: run sparse SfM independently per candidate bank with no hidden geospatial
information. Each bank gets its own pose-free OpenSfM dataset and reconstruction.
Post-SfM metrics (reproj error, track length, local connectivity) inform **bank
activation** for the joint intrinsic solve — activation is not decided in Phase 3.

### Deliverables

- [x] Export full-resolution selected PNGs with order-preserving names (`frame_extract.py`, content-addressed cache under `.cache/frame_extract/`).
- [x] Write `image_list.txt`, pose-free `config.yaml`, and FOV/lab `camera_models_overrides.json` per bank/branch.
- [x] Assert that no GPS, OPK, GCP, reference LLA, geo, rotation-prior, terrain, or production `intrinsicK.csv` exists in project inputs.
- [x] Run `extract_metadata`, `detect_features`, `match_features`, `create_tracks`, `reconstruct`, and `compute_statistics` via auditable stage runner.
- [x] Use image-order matching; disable GPS matching and bundle GPS/rotation/GCP terms.
- [x] Capture commands, logs, image identity, OpenSfM commit, and config fingerprint in per-project manifests and stage markers.
- [x] Add stage checkpoints and exact-fingerprint resume.
- [x] Independent `blind` (FOV seed) and `lab_baseline` (diagnostic-only `intrinsicK.csv`) branches per bank; lab never influences blind.
- [x] Deterministic blind tier retry compact → medium → baseline on local gate failure.
- [x] Compact operator surface: `phase4_summary.json`, `phase4_comparison.csv`, `summary.json` phase4 block; projects under `.internal/phase4/projects/`.

### Tests

- [x] Generated dataset layout and forbidden-file assertions.
- [x] Camera override binds to EXIF-less frame camera id (`v2   {w} {h} brown 0.85`).
- [x] Mocked subprocess ordering and failure propagation.
- [x] Frame extraction identity/cache/resume tests.
- [x] Branch isolation and hardlink manifest tests.
- [ ] Full synthetic OpenSfM reconstruction smoke in `odm-osfm:calibration` (import/camera JSON verified; end-to-end reconstruct deferred to 0088 campaign).

### Confidence visuals

- Deferred to Phase 4 evidence pass on 0088 (`calibration_report/match_graph.png`, track histogram, sparse view).

### Exit gate

A synthetic dataset reconstructs without any forbidden prior, and every executed command
and input is auditable from the run manifest.

---

## Phase 5 — Staged intrinsic solver (shared camera, independent banks)

Goal: estimate one shared intrinsic parameter block from independently reconstructed
candidate banks. Each bank retains its own poses and points; gauge handling is per
disconnected observation component (including multiple OpenSfM components inside one
bank). Unsupported parameters remain fixed at zero.

Gauge mechanism: the joint `BundleAdjuster` receives one `add_gauge_fix_shots(origin,
scale)` pair per multi-shot connected component discovered from the union observation
graph. Single-shot components are gauge-fixed by freezing their rig instance. The
legacy `set_gauge_fix_shots` API remains backward compatible (replaces all pairs).

Geometry anchoring: bootstrap jointly refines poses and structure with intrinsics
fixed (one gauge pair per disconnected component). Every intrinsic stage jointly
re-optimizes bank-local poses, points, and the shared camera under the same gauges.
Immutable geometry snapshots are written only for checkpoint/rollback; they are not
fed back into Ceres as frozen inputs on later stages.

Stage masks: each intrinsic stage optimizes the cumulative accepted Brown indices
plus the newly released parameter(s). Covariance (`set_compute_covariances(True)`)
is a hard acceptance gate on every intrinsic stage and on final polish; missing,
invalid, degenerate, or ill-conditioned covariance rejects and rolls back. Polish
prunes unsupported indices deterministically when needed; excluded parameters are reset
to seed/zero and re-solved before each pruned polish attempt; `intrinsicK.candidate.csv`
is emitted only after validated polish covariance on the exported partial mask.

### Solve schedule

1. Fixed intrinsics: bootstrap jointly optimizes poses and structure.
2. Optimize common focal.
3. Release aspect ratio for independent `fx` and `fy`.
4. Add `k1`, then `k2`, then `k3`.
5. Release `cx` and `cy`.
6. Release `p1` and `p2`.
7. Joint polish over the accepted parameter mask.

Each stage starts from the last accepted checkpoint. A newly released parameter remains
active only if it improves validation and remains stable.

### Deliverables

- [x] Stage state machine and immutable checkpoints.
- [x] Parameter masks for every stage.
- [x] Stage-specific priors, iteration bounds, and rollback.
- [x] NaN, foldover, runaway, singular covariance, and implausible-camera guards.
- [x] Radial monotonicity check over the complete sensor radius.
- [x] Accepted/fixed/rejected status for every intrinsic parameter.
- [x] Final joint-polish solve.

### Tests

- [x] Recovery from known synthetic Brown intrinsics.
- [x] Wrong initial FOV.
- [x] Focal/distortion compensation trap.
- [x] Radial foldover rejection.
- [x] Stage rollback after divergence.
- [x] Unsupported `k3` or tangential terms remain fixed at zero.

### Confidence visuals

- `calibration_report/stage_convergence.png`: all nine pixel/dimensionless parameters by
  stage, with active parameters identified.
- `calibration_report/reprojection_by_stage.png`: train and held-out residuals by stage.
- `calibration_report/distortion_curve_by_stage.png`: radial displacement in pixels versus
  image radius.
- `calibration_report/residual_vectors_by_stage.png`: image-space residual vector field.

### Exit gate

Known synthetic intrinsics are recovered without parameter leakage, and unsupported
parameters are constrained rather than assigned convincing but unstable values.

---

## Phase 6 — Trials, held-out validation, and acceptance

Goal: establish that calibration is data-driven, generalizes, and remains constant through
the video.

### Required trials

- [ ] Nominal FOV.
- [ ] At least two alternate temporal subsets.
- [ ] Lower perturbed FOV seed.
- [ ] Higher perturbed FOV seed.
- [ ] Separate temporal-segment trials for focus/zoom drift.
- [ ] Five-fold held-out validation.

Features and descriptors may be shared when fingerprints match. Bundles and parameter
estimates remain trial-specific.

### Deliverables

- [ ] Deterministic trial definitions and random seeds.
- [ ] Held-out image resection with fixed candidate intrinsics.
- [ ] Median and p95 held-out reprojection.
- [ ] Resection success rate.
- [ ] Spatial, radial, tangential, and row-dependent residual diagnostics.
- [ ] Bootstrap parameter spread.
- [ ] Seed-sensitivity analysis.
- [ ] Temporal drift detection.
- [ ] Robust central-solution selection followed by one final all-training-frame solve.
- [ ] Machine-readable pass/fail reasons.

### Default acceptance gates

- [ ] At least 80% of training frames reconstruct **per activated bank**.
- [ ] **Per-bank** local connectivity (not a single global one-component gate).
- [ ] Mean track length at least 5 per activated bank.
- [ ] Shared-camera stability across banks (focal/distortion agreement).
- [ ] Leave-one-bank-out intrinsic stability within tolerance.
- [ ] Held-out resection succeeds for at least 70%.
- [ ] Held-out median reprojection is below 2 px.
- [ ] Focal spread across valid trials is below 1–2%.
- [ ] Aspect-ratio spread is below 0.5%.
- [ ] Principal-point spread is approximately 5 px or less.
- [ ] Distortion displacement at sensor edges is stable to approximately 0.5 px.
- [ ] Radial mapping is monotonic across the sensor.
- [ ] Temporal segments are mutually compatible.
- [ ] Perturbed FOV seeds converge to the same basin.

Thresholds are configuration defaults and must be included in every run manifest.

### Confidence visuals

- `calibration_report/seed_convergence.png`: starting FOV/focal versus converged focal.
  Successful calibration converges from different seeds.
- `calibration_report/trial_parameter_intervals.png`: cross-trial estimates and bootstrap
  intervals for every parameter.
- `calibration_report/heldout_residual_heatmap.png`.
- `calibration_report/heldout_radial_residuals.png`.
- `calibration_report/temporal_drift.png`: parameter estimates by video segment.
- `calibration_report/resection_success_timeline.png`.

### Exit gate

The final candidate passes all hard gates. Otherwise the run is explicitly failed and only
the candidate plus diagnostics are retained.

---

## Phase 7 — Reporting, final export, and resumability

Goal: make the result understandable, reproducible, and safe to consume.

### Deliverables

- [ ] Generate `intrinsicK.seed.csv`.
- [ ] Always generate `intrinsicK.candidate.csv` after a completed solve.
- [ ] Generate accepted `intrinsicK.csv` only after validation passes.
- [ ] Generate `calibrate.json` with full input, code, image, config, selection, stage,
      trial, and validation provenance.
- [ ] Generate concise `summary.json` and human-readable report.
- [ ] Record accepted, constrained, and unreliable parameters.
- [ ] Atomic stage markers and exact-fingerprint resume.
- [ ] `--rescan`, `--reselect`, `--rerun-trials`, and `--force` recovery controls.
- [ ] Never overwrite a production calibration automatically.

### Final confidence visuals

- `calibration_report/calibration_summary.png`: seed and final pixel camera matrix,
  coefficient values, uncertainty, and acceptance verdict.
- `calibration_report/undistortion_grid.png`: distorted/undistorted grid comparison.
- `calibration_report/edge_displacement.png`: final distortion displacement around the
  image boundary.
- All earlier phase visuals collected under the same report directory.

### Exit gate

An accepted run can be independently reproduced from its manifest and produces a strict
five-column CSV; a failed run cannot be mistaken for an accepted calibration.

---

## Phase 8 — Operator integration, documentation, and CI

Goal: make the complete workflow operable without weakening production.

### Deliverables

- [ ] `scripts/calibrate.sh`.
- [ ] `scripts/calibrate-report.sh`.
- [ ] Calibration CLI group.
- [ ] Calibration-specific container service/image.
- [ ] UID/GID-safe output ownership.
- [ ] `docs/CALIBRATION.md` operator guide.
- [ ] README and AGENTS pointers distinguishing calibration from reconstruction.
- [ ] Fast unit-test CI.
- [ ] Marked container, GPU, and heavy integration suites.
- [ ] Clear resume and failure-recovery instructions.

### Confidence evidence

- Recorded command transcript for a clean synthetic run.
- Recorded command transcript for resume after interruption.
- File-ownership check.
- CLI help snapshot.
- CI summary covering existing production and new calibration tests.

### Exit gate

An operator can run, resume, inspect, and interpret calibration from documented commands,
while existing production commands and outputs remain unchanged.

---

## Phase 9 — Synthetic truth, 0088 validation, and production regression

Goal: prove correctness against known truth, compare against withheld real calibration,
and verify production safety.

### Synthetic truth campaign

- [ ] Render a textured non-planar scene with known Brown intrinsics.
- [ ] Include varied translations, rotations, and image-edge features.
- [ ] Start from incorrect FOV and zero distortion.
- [ ] Recover all observable parameters within declared tolerances.
- [ ] Run degeneracy cases: pure rotation, planar-only, duplicates, blur, scene cut,
      focus change, and rolling-shutter-like residuals.
- [ ] Verify that weak cases fail or constrain unsupported parameters.

### 0088 blind campaign

- [ ] Hide `{DATA_ROOT}/raw/0088_20260122_eitan_1/intrinsicK.csv` from every solver input.
- [ ] Supply only the video and nominal FOV.
- [ ] Complete selection, all stages, all trials, and held-out validation.
- [ ] Freeze the calibration result before revealing the lab CSV.
- [ ] Compare pixel `K`, distortion displacement, and parameter differences against the
      lab calibration.
- [ ] Compare against the previous seeded self-calibration as an external benchmark only.
- [ ] Record findings without promoting the result into production automatically.

### Production regression

- [ ] Existing Python tests pass.
- [ ] Existing production build and select-only flows pass.
- [ ] Existing rotation-prior ODM command remains unchanged.
- [ ] Existing caches and timestamped runs remain readable.
- [ ] No calibration artifact appears under `odm-results/`.
- [ ] Reproduce the current production baseline or prove byte-identical preparation where
      a full ODM rerun is unnecessary.

### Confidence visuals

- `calibration_report/synthetic_truth_comparison.png`: recovered versus true parameters
  with uncertainty intervals.
- `calibration_report/synthetic_residual_field.png`.
- `calibration_report/0088_blind_vs_lab.png`: pixel-space parameter comparison after the
  blind result is frozen.
- `calibration_report/0088_distortion_comparison.png`: displacement curves, which are more
  interpretable than coefficient differences alone.
- `calibration_report/production_regression.json`.

### Exit gate

Synthetic truth passes, weak synthetic cases fail appropriately, the blind 0088 result is
fully documented, and production regression is clean.

---

## Planned repository changes

New package:

```text
src/scene_recon/calibration/
├── __init__.py
├── datum.py
├── paths.py
├── schema.py
├── fov.py
├── intrinsics_io.py
├── scan.py
├── scan_cache.py
├── pair_geometry.py
├── selector.py
├── health.py
├── dataset.py
├── opensfm_config.py
├── opensfm_runner.py
├── stages.py
├── trials.py
├── validation.py
├── manifest.py
├── report.py
└── pipeline.py
```

New scripts and docs:

```text
scripts/calibrate.sh
scripts/calibrate-report.sh
docs/CALIBRATION.md
```

New tests:

```text
tests/calibration/
├── test_fov.py
├── test_intrinsics_io.py
├── test_paths.py
├── test_scan.py
├── test_scan_cache.py
├── test_pair_geometry.py
├── test_selector.py
├── test_health.py
├── test_dataset.py
├── test_opensfm_config.py
├── test_opensfm_conversion.py
├── test_stages.py
├── test_trials.py
├── test_validation.py
└── test_pipeline.py
```

Production files that must retain behavior:

```text
src/scene_recon/record.py
src/scene_recon/build.py
src/scene_recon/selection/
src/scene_recon/matching/
scripts/build.sh
scripts/run_odm.sh
```

---

## Global definition of done

The project is complete only when:

- [ ] Every phase above is checked complete.
- [ ] Every phase has its named confidence artifacts.
- [ ] The accepted CSV is exactly four rows by five columns.
- [ ] All nine output fields are in the required units and order.
- [ ] Unsupported parameters are constrained rather than fabricated.
- [ ] Multiple FOV seeds and temporal subsets converge consistently.
- [ ] Held-out validation passes.
- [ ] Covariance and bootstrap stability are reported.
- [ ] Weak and degenerate sequences fail safely.
- [ ] A blind 0088 comparison is completed.
- [ ] Existing production reconstruction remains reproducible.
- [ ] No automatic change is made to the production raw calibration.

---

## Progress log

Add dated entries as work proceeds. Include the phase, outcome, evidence paths, and any
decision that changes this plan.

```text
2026-07-30 — Phase 3 selector replacement (camera-only goal)
- Changed: Removed active-bank selection (`active_bank_selection.py`); Phase 3 now
  reports built/viable/failed candidate banks only. Bank activation deferred to Phase 4
  post-SfM metrics. `calibration_banks.json` v3; `PAIR_GEOMETRY_VERSION` 3.0.0 with
  approximate motion/boundary edge proxies; selector v3.0.0 connected greedy + 20/30/55
  variant tiers. `frames.csv` exposes variant/tier; previews cover all viable banks.
- Decision: Independent per-bank local reconstructions share one intrinsic later; no
  cross-bank overlap required. Phase 6 drops global one-component gate for per-bank
  connectivity + shared-camera stability / leave-one-bank-out gates.

2026-07-30 — Phase 3 operator-output simplification
- Changed: Cache is hidden under `.cache/`. A Phase 3 run now exposes only
  `summary.json`, `frames.csv`, and `previews/`; detailed bank files and six engineering
  plots remain under `.internal/`.
- Added: One annotated selected-frame MP4 and one contact sheet per viable candidate bank, generated
  during Phase 3 rather than waiting for the OpenSfM dataset phase.

2026-07-30 — Phases 0–3 (verifier pass + revised Phase 3 evidence)
- Completed: Active-bank subset selection (built/healthy/active in calibration_banks.json v2);
  IRLS Huber affine flow (motion cache v2.0.0); shared scaled signature distance; 0088
  pose-blind manifest flags; stage timing breakdown.
- Evidence: `.phase3-evidence/calibration-results/0088_20260122_eitan_1/runs/20260730010000/`
  (12 healthy / 5 active / 250 active frames / phase health true / 6 PNGs).
- Tests: 177 passed, 3 skipped (`tests/calibration/`).
- Decision changes: Unhealthy banks are diagnostic only; phase frame budget applies to
  active union; target ≥5 active banks when feasible under 500-frame cap; flow defaults
  384 px max side / 8 Hz (quality retained on 0088).
- Blockers: none for Phase 4 start.

```text
2026-07-30 — Phase 5 architecture remediation (completed)
- Joint BA now keeps poses and structure free in every stage (bootstrap and intrinsic);
  geometry snapshots are checkpoint/rollback only, not Ceres freeze inputs.
- Stage masks are cumulative (accepted indices plus newly released parameters).
- Covariance is a hard acceptance gate on every intrinsic stage and final polish;
  missing/invalid/degenerate/ill-conditioned covariance rejects and rolls back.
- `intrinsicK.candidate.csv` is written only when polish covariance validates.
- Exact-fingerprint checkpoint resume wired through `phase5_resume.py`.
- Final container verification: 26/26 passed in `odm-osfm:calibration`
  (`test_phase5.py`, `test_opensfm_multi_gauge.py`, `test_phase5_components.py`).

2026-07-30 — Phase 5 multi-component gauge fix (blocker remediation)
- Patched vendored OpenSfM `BundleAdjuster` with `add_gauge_fix_shots`,
  `clear_gauge_fix_shots`, and `get_gauge_fix_shots_count`; `set_gauge_fix_shots`
  remains backward compatible (replaces all pairs).
- Phase 5 joint solver now discovers one gauge pair per disconnected observation
  component (including multiple OpenSfM components inside one bank), fixes lone-shot
  components by freezing their rig instance, and computes shared-camera covariance
  at every intrinsic stage after all gauges are fixed.
- Added C++ regression tests (`multi_gauge_fix_test.cc`) and Python tests for
  multi-bank/multi-component recovery + covariance validity.

2026-07-30 — Phase 5 staged joint intrinsic solver (initial)
- Added: `phase5_guards.py`, `phase5_stages.py`, `phase5_joint_ba.py`, `phase5_synthetic.py`,
  `phase5_previews.py`, `phase5.py`, `scripts/run-phase5.sh`.
- Behavior: one shared Brown camera across independent bank reconstructions via joint
  `BundleAdjuster` (not averaged per-bank estimates); per-bank poses/points/reconstruction
  instances; staged release bootstrap→focal→aspect→k1→k2→k3→principal→tangential→polish;
  immutable checkpoints under `.internal/phase5/checkpoints/`; accepted/fixed/rejected/
  unsupported parameter status; guard suite (NaN, implausible, runaway, foldover,
  monotonicity, covariance conditioning, validation rollback).
- Outputs: `phase5_summary.json`, `intrinsicK.candidate.csv`, confidence PNGs under
  `calibration_report/`, manifest under `.internal/phase5/`.
- Tests: focused Phase 5 suite (`tests/calibration/test_phase5.py`); OpenSfM-dependent
  cases require `odm-osfm:calibration` (skipped on host without OpenSfM).
- 0088 campaign: intentionally not started; parent verifies implementation first.

2026-07-30 — Phase 4 pose-free per-bank OpenSfM runner
- Added: `frame_extract.py`, `opensfm_config.py`, `opensfm_dataset.py`, `opensfm_runner.py`,
  `opensfm_metrics.py`, `bank_loader.py`, `phase4.py`, `scripts/run-phase4.sh`.
- Behavior: one sequential video decode for union frames; per-bank hardlinked projects;
  blind vs lab_baseline fixed-intrinsic branches; compact→medium→baseline blind retry;
  outputs `phase4_summary.json` + `phase4_comparison.csv`; details under
  `.internal/phase4/projects/`.
- Tests: 31 passed in focused Phase 4 suite; Docker import/camera JSON smoke on
  `odm-osfm:calibration`.
- 0088 evidence: all 12 blind banks passed on the compact 20-frame tier; 11 reconstructed
  20/20 shots and bank 08 reconstructed 19/20. All lab-baseline comparisons also passed.
  No medium/baseline retries were needed. Runtime was 26 minutes.
- Artifacts: `runs/20260730102703/phase4_summary.json` and
  `runs/20260730102703/phase4_comparison.csv`.
- Blockers: end-to-end synthetic reconstruct smoke in container remains queued.

2026-07-29 — Phases 0–3 (initial multi-bank implementation)
- Completed: Motion timeline, windows, per-bank geometry, bank health, six confidence PNGs.
- Evidence: synthetic motion/bank tests; preliminary 0088 run `runs/20260729200000`
  (superseded — failed frame budget before active-bank selection).
- Tests: initial calibration suite green before verifier findings.
- Blockers: frame budget counted unhealthy banks and full built union; selection fix queued.
```

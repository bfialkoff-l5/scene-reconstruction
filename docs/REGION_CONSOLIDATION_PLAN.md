# Consolidation plan: one executable regional reconstruction

> Historical experimental-engine documentation. For the integrated accepted
> recipe, use [the native procedure](PROVEN_REGION_PIPELINE.md) and
> `profiles/eitan-odm-v1.json`. The older `eitan-region-v1.json` still selects
> the experimental engine described below. New one/N-flight validation is
> recorded separately; these historical results do not certify the new path.

Status, 2026-10-18: historical implementation and smoke/resume proofs passed,
but the default regional reconstruction adapter failed the later baseline
comparison. The user-accepted result uses the consolidated selector and proven
stock ODM recipe through separate recorded launchers. The remaining integration
work and preserved checkpoint are documented in
[Accepted Eitan baseline](ACCEPTED_EITAN_BASELINE.md). Current execution limits are
documented in [regional execution](REGION_EXECUTION.md); actual completion is
recorded in each run's manifests.

The behavior to implement is [Region reconstruction procedure v1](REGION_RECONSTRUCTION_PROCEDURE.md), with [the Eitan profile](profiles/eitan-region-v1.json) as the initial mission contract. The goal is one cold end-to-end run over all five raw Eitan flights, followed by download and human inspection of full products. This is consolidation of a defined recipe, not another matcher/depth/calibration experiment sweep.

## Scope for the first executable version

Required: shared camera; multi-flight initial selection; native sparse reconstruction and genuine global shared-camera refinement; whole-region sparse/depth metrics; automatic deficit-driven proposals, bridges and track growth; bounded reselection; final dense cloud; complete textured 3D mesh; full 3D/2.5D ortho exports; confidence/provenance; resumable execution.

Excluded: SCAN, learned depth, learned matchers, per-flight intrinsics, distributed reconstruction, automatic hyperparameter tournaments, general cloud scheduling, and rebuilding the historical calibration-bank/SCAN workflows. The two final ortho surface exports are fixed products from the same scene, not a new model search.

The first version targets a region that fits this machine's declared resources. It must estimate image/pair/storage costs and fail clearly if they exceed the supported budget. Automatic distributed/block processing is not a prerequisite for the first five-flight run. Never silently reduce coverage to fit a budget. Larger-region blocking can follow after this path is certified.

## Source and runtime decisions

- Create one isolated integration worktree/branch based on `rotation-prior` HEAD (`42856ed` at planning time). Preserve the existing dirty worktree. Bring in this plan/procedure/profile and review/port only required changes; do not wholesale merge unrelated calibration edits or switch branches mid-run.
- Port the working explicit-pair implementation/shim and relevant tests from `explicit-pairs`; the similarly named class in `rotation-prior` is still a stub. Adapt it to region image identities rather than retaining integer-only image naming.
- Extract reusable functions from the experiments into normal modules. Production code cannot import `experiments`, depend on saved corpus frame lists, use the old manual bridge seed, or carry fixed `BASE`, `BULK`, ROI IDs, UTM offsets or a hardcoded rectified focal.
- Keep native OpenSfM/OpenMVS/ODM as the engines. Do not reimplement full global BA with the regional SciPy test solver.
- Pin the known native image digest, source snapshot and application dependencies. Prefer the existing native base with a small pinned Python dependency layer on NVMe, mounted by one launcher, rather than rebuilding a large engine image on the full root disk. Test actual imports/API availability first; do not assume the native Python already has the builder's pandas/pyarrow dependencies.
- Expose one launcher that manages paths/runtime automatically. No user-maintained PYTHONPATH, environment toggles or Docker command changes between stages.

## Proposed public interface

The original interface sketch below is superseded by [the executable launcher](REGION_EXECUTION.md), which provides `run`, `status`, `--resume`, and `--stop-after` checkpoints:

```bash
./scripts/run_region.sh plan --mission configs/regions/eitan.json
./scripts/run_region.sh run --mission configs/regions/eitan.json --cold
./scripts/run_region.sh status --run /path/to/region-run
./scripts/run_region.sh resume --run /path/to/region-run
```

The launcher invokes the corresponding `scene-recon region` commands in the pinned environment. The design profile moves into an executable, strictly validated mission schema only after the capabilities it requests exist. Unknown/unsupported options are errors, not ignored promises.

`plan` validates inputs and estimates resources without reconstruction. `run` writes a new immutable run directory. `status` reports actual stages/checkpoints. `resume` only accepts matching input/code/runtime/config dependencies. Changing those creates a new run or explicitly invalidates dependent products; it cannot reuse stale camera/depth output.

## Small set of shared contracts

| Contract | Essential contents |
|---|---|
| RegionSpec | Flights/streams, shared physical camera, AOI policy, datum/prior policy, profile version, budgets, runtime identities |
| FrameKey / FrameRecord | Flight + stream + source frame, timestamp, raw pixel domain, source hash, camera group, quality, proposal/selection role |
| WorldFrame | CRS, numeric height convention, local origin, metric scale and complete native-to-export transform |
| SparseCheckpoint | Canonical image list, camera model, poses, landmarks, observation identities, feature/pair/track fingerprints, component/quality state |
| DeficitMap / RefinementDecision | Frozen grid, potential versus measured support, deficit type, candidates/bridges, accepted/rejected evidence, before/after gain and stop reason |
| StageRecord / ProductManifest | Dependency hashes, native command/log, output identities, success/failure, coordinate/pixel domains and asset completeness |

Use JSON/NPZ/CSV and ordinary files; no database or workflow service is needed. Use one coordinate/pixel conversion library. OpenSfM native coordinates and exported UTM-local coordinates must not be mixed even when they look nearly aligned.

Suggested code layout, kept small:

```text
src/scene_recon/region/
  schema.py          contracts and mission validation
  runner.py          bounded state machine, checkpoints, status/resume
  runtime.py         pinned native execution and resource accounting
  selection.py       per-flight backbone, pooled selection and image identity
  sfm.py             explicit pairs, native reconstruction, shared global BA
  metrics.py         sparse/probe metrics, deficits, calibration gates
  refinement.py      proposals, automatic bridges, verification and track growth
  products.py        rectification, depth, mesh/texture/ortho and packaging
```

Keep large native operations behind tested adapters. These files may delegate to existing modules; this is not a requirement to duplicate working geometry/scoring code.

## M0 — Prove the runtime and native contracts first

Before building orchestration around assumptions, run a tiny native capability test that proves:

1. One Brown camera object is shared by images from multiple flight IDs.
2. Staged camera-parameter masks are actually honored by the installed optimizer.
3. Global BA can move old and new cameras/points with a minimal gauge and the declared weak-prior policy. A nontrivial case must require movement outside a small ROI, catching accidental reuse of the frozen-baseline solver.
4. Stable fitting/screening/audit observation masks can be applied before native triangulation/resection/BA; the final all-observation refit is separately labeled.
5. Native load/save preserves raw-pixel projection, frame transforms and updated poses without stale rig overrides.
6. Full 3D meshing/texturing and both ortho paths are callable in this runtime; required package imports and writable NVMe paths work.

The existing `matching/runner.py:rerun_sfm` raises `NotImplementedError`; it is not the runner to wire blindly. `calibration/opensfm_runner.py` calls a guard that deliberately forbids GPS/attitude/GCP-related inputs for its pose-free workflow. Reuse suitable low-level helpers, but create the region runner's own explicit prior policy; do not disable those guards globally or route this mission through the SCAN phase pipeline.

Exit condition: a passing native capability report, one reproducible launcher/runtime identity, and resolved API/mask/gauge behavior. A missing capability is fixed here, before the full pipeline depends on it.

## M1 — Mission ingestion, identities and initial selection

Reuse `record.py`, scoring/video/cache code, `camera.py`, `geometry/*` and the current distance-based selector. Add a region wrapper that indexes all flights, namespaces images and pools selection/coverage without losing flight/time identity.

Freeze the AOI, camera group, coordinate/height policy and resource plan before selection. Score quality once and cache by raw identity; compute detailed footprints only where needed. Export source paths and selection roles, not copied legacy frame IDs. Do not replace the backbone with an untested global greedy coverage optimizer.

Fix metadata assumptions in pair/scoreboard code: `_frame_rank` and explicit-pair naming currently assume numeric single-flight filenames. Temporal neighbors must be per flight/stream, and inter-flight links must be measured independently of capture-order rank.

Exit condition: `plan` and selection run over all five raw folders and emit a deterministic S0 manifest, quality inventory and pair proposal graph. Tests include two flights with the same frame number, different streams, conflicting camera mode, ground trimming and preservation of useful wide-baseline coverage.

## M2 — Initial native sparse reconstruction and shared calibration

Implement the real native stage sequence: metadata → features → explicit-pair matching/verification → tracks → reconstruction → global shared-camera BA → metrics. Preserve native DSPSIFT/FLANN defaults from the frozen profile rather than enabling a tuning sweep.

Native state export must include the complete updated camera/pose/landmark model and its WorldFrame. Use one shared lab-seeded camera, progressive parameter release, whole-image ray/conditioning checks and the procedure's preservation gates. Keep a valid simpler checkpoint if a release fails.

Apply observation partitions through the actual track/objective inputs; a report claiming holdout separation is insufficient. Store observation identity independently of evolving track IDs. The later all-observation pass must not inherit an untouched-audit claim.

Exit condition: a small overlapping multi-flight raw subset reconstructs without manual engine commands, produces one shared camera and spatial/flight metrics, and passes native projection/transform/gauge checks. Disconnected flights are explicitly reported. This is the first complete selection-to-sparse vertical slice.

## M3 — Probe, deficits and automatic refinement

First parameterize the already-tested rectification/depth adapters and run the coarse probe. Metrics produce typed deficits over the frozen full AOI, not the five hand-marked Eitan windows.

Port useful proposal/verification/growth functions from `20261016-multiflight` and earlier adapters. Replace manual frame quotas/seed files with the fixed budget and evidence gates. Implement both new-to-old localization and new-to-new tracking/triangulation. Discover connecting frames automatically and preserve the explicit secondary geometric-verification path for robust poses rejected by the primary consensus test.

After each accepted batch, run global shared-camera BA and refresh metrics/probe. The runner owns the two-round limit, internal growth limit, budget accounting, rollback and saturation/exhaustion stop reasons. Preserve rejected candidate evidence so a later run does not rediscover the same failed branch indefinitely.

Exit condition: a focused fixture contains a target view that cannot register using existing landmarks alone; the automatic bridge/new-track path connects it and produces measurable support. The fixture may be designed to exercise that behavior, but production code cannot contain its frame IDs. A no-gain fixture stops cleanly and a bad batch rolls back without overwriting its parent.

## M4 — Full products and coordinate-safe delivery

Port/generalize the proven expanded-canvas, validity-mask, scene serialization and depth-audit helpers. Final rectification is regenerated after camera refinement and keeps near-native source sampling. Final depth uses the full selected scene and the final camera/poses/points.

Build a genuine full 3D mesh and texture it, then render both fixed full-AOI orthos. Keep measured cloud/support separate from interpolated or median-aggregated surfaces. Remove all region-specific bounds/offsets from reusable rendering code. Audit dense points/depth maps, not sparse MVSI seeds. Bound confidence auditing by cells and eligible views rather than all points × all cameras.

Package full colored LAZ, mesh ZIP with every referenced texture/material and coordinate transform, orthos with overviews, support/confidence layers, calibration/frame manifests and checksums. Write directly to NVMe; never stage the full bundle on root.

Exit condition: products open in standard readers, all OBJ/MTL/texture references resolve, coordinates align through the declared transform, both ortho grids match, unsupported areas are identifiable and the bundle is complete. Reopen exported assets in the integration check; file existence alone is insufficient.

## M5 — One raw-data end-to-end smoke run, including resume

Run the complete implemented procedure on a small overlapping multi-flight subset derived from raw inputs, with the same schemas/runtime/commands as the full mission. Unit fixtures separately exercise accepted refinement, no-gain stop and rejected-calibration fallback so the smoke test cannot pass by permanently skipping difficult stages.

Interrupt and resume during a meaningful native stage. Verify no partial output is accepted as complete. Change camera configuration in a separate test and verify rectification/depth/mesh invalidation; changing matching or image identity must invalidate the appropriate upstream state too. Preserve immutable parent checkpoints.

Exit condition: one command reaches a complete, reopenable bundle; resume works; no hand-edited scripts, environment changes, imported experiment geometry or manual inter-stage steps are required. Freeze the executable Eitan profile, code revision/diff, runtime/dependency identities and budgets at this point. The current JSON's design-only status is removed only after schema/capability validation passes.

## M6 — Cold full Eitan run and handoff

Start a new run on all five raw folders. Recompute scores, selection, features, matches, poses, shared calibration, probes and final depth. Do not import historical frame lists, geometry, calibration or intermediate experiment caches. Resuming this same run after interruption is allowed when its dependencies match.

Report S0 versus final image counts per flight, why frames were added, bridges/verified inter-flight links, calibration changes, support gains/regressions, remaining deficits and stop reasons. Run the historical Eitan windows/reference only as regression/evaluation checks, not selection or fitting inputs.

After validating full product structure and checksums, provide one download command and local import instructions. Distinguish `execution complete / ready for review` from `quality accepted`. The user validates the full cloud, full textured mesh and full orthos; only then does this become the accepted recipe/result.

## Dependency order and useful parallel work

```text
M0 runtime proof
  → M1 input/selection
  → M2 native sparse + global shared camera
  → M3 metrics/probe/refinement ─┐
                              ├→ M5 complete smoke + resume → M6 full Eitan
  → M4 dense/full products ────┘
```

M3's extraction/pure geometry work and M4's product adapter work can proceed independently once M2's SparseCheckpoint/WorldFrame contract is fixed. M5 waits for both. Avoid parallel rewrites of the shared camera/frame/coordinate contracts or multiple competing runners.

## Cache/dependency rules that prevent stale results

| Artifact | Required identity inputs |
|---|---|
| Quality/raw features | Raw video/frame/mask identity, scoring/extractor parameters and runtime |
| Tentative matches | Pair identities, feature hashes, descriptor matcher parameters |
| Verified matches/tracks | Tentative matches, camera model and verification policy |
| Sparse checkpoint | Track graph/partitions, initial state, priors/gauge, camera-release policy |
| Rectified images/masks | Raw images, final K/D, canvas and pixel convention |
| Probe/final depth | Rectified inputs, poses, landmarks, neighbor graph, settings/runtime |
| Mesh/texture/ortho | Dense geometry, chosen surface settings, cameras/images, output WorldFrame/grid |

Calibration changes need a bounded re-verification/refit policy inside the sparse adapter; they must not reuse incompatible geometric verification or launch an unbounded invalidation loop. Raw descriptor caches can remain valid when their raw-image/extractor inputs are unchanged.

## Definition of consolidated

- One maintained integration branch and one mission/profile input; no runtime branch switching.
- All N flights pass through the same stages with one physical camera group for Eitan.
- Selection/refinement/calibration decisions are automatic, bounded and documented.
- No code path requires saved experimental geometry, known-good frame numbers, hardcoded ROI/UTM constants or manual stage execution.
- A complete full-region cloud/mesh/ortho bundle is produced, checked and downloadable.
- Failures, unregistered flights and unsupported regions remain explicit; a completed process is not mislabeled as validated quality.

The stopping point for consolidation is M6's handoff. New research branches wait until the user reviews those full products and identifies the next actual limitation.

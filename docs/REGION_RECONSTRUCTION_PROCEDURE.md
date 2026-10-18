# Region reconstruction procedure v1

> Historical experimental-engine documentation. For the integrated accepted
> recipe, use [the native procedure](PROVEN_REGION_PIPELINE.md) and
> `profiles/eitan-odm-v1.json`. The older `eitan-region-v1.json` still selects
> the experimental engine described below. New one/N-flight validation is
> recorded separately; these historical results do not certify the new path.

Status, 2026-10-18: this describes the experimental regional orchestrator, whose
smoke run completed on `feat/region-pipeline`. Its full reconstruction adapter
subsequently failed the baseline comparison. The user-accepted result uses the
consolidated selector with a different, proven stock ODM reconstruction recipe
through recorded audit launchers. See the [accepted baseline](ACCEPTED_EITAN_BASELINE.md)
for what is preserved and the integration work still required. Smoke completion
does not promote the default regional reconstruction path. See also
[execution instructions](REGION_EXECUTION.md) and each run's actual manifests.

Mission profile: [profiles/eitan-region-v1.json](profiles/eitan-region-v1.json). This is the runnable contract for `scripts/run-region.sh`. Parameter values are initial operating defaults frozen for the certification run, not claimed universal optima.

Implementation sequence and end-to-end execution gates: [Region consolidation plan](REGION_CONSOLIDATION_PLAN.md).

## Objective and fixed decisions

Given N raw flights over one region, automatically select useful images, reconstruct their shared scene, detect deficient coverage, retrieve additional views and connecting frames, jointly refine the scene/camera, and export a full colored point cloud, full textured 3D mesh and full-region orthophotos for human validation.

1. **One physical camera, one shared calibration.** Eitan uses one Brown model across all five flights. Image poses are independent per frame. A different flight ID does not create another intrinsic model. Separate camera groups require evidence of a different physical camera or imaging mode/crop/resolution; manifest inconsistencies fail preflight rather than silently creating per-flight calibration.
2. Native **DSPSIFT + FLANN + geometric verification** is the default reconstruction backend. ORB counts used for cheap quality scoring are not the reconstruction features. Learned matchers, SCAN and learned depth are disabled in this version. They can later implement explicit stage interfaces, not change the recipe silently.
3. Telemetry is a noisy proposal/initialization/georeferencing source, not ground truth. Coarse DTM is a retrieval aid. Neither nominal footprint counts nor a textured/inpainted mesh establishes measured geometry.
4. No saved experiment image list, accepted pose, landmark, corrected calibration or regional patch is an input to the cold run. Historical products are evaluation-only references.
5. One bounded refinement loop replaces manual branches. Every addition, rejection, camera update, stop decision and output has a manifest and metrics. The final scene is reconstructed as a whole; no hand-selected patch compositing.

## What the experiments established

- The 380-image single-flight baseline imported frame IDs from a saved external corpus result. It used raw CSV poses/lab calibration seeds rather than SCAN corrections, but its selection was not a standalone multi-flight selector. We must replace that manifest dependency.
- Adding isolated frames registered only against old landmarks did not solve the holes. New-new tracks, new triangulation and temporal bridge frames did: 59 added cameras recovered dense coverage in both empty windows.
- Grazing views can advertise huge nominal coverage while providing poor stereo and texture. Useful ground resolution, interior visibility and actual triangulation matter.
- Expanded undistortion/masks are necessary; they did not alone fix absent geometry. The last bounded camera-refinement tests did not give a convincing ortho improvement. Their fixed surrounding geometry prevented an exhaustive global calibration test.
- Much of the recent meshing was regional 2.5D meshing. The next validation must include a full textured 3D mesh and full-region products, not only regional orthos or derived surface samples.

Evidence: `experiments/20261016-multiflight/README.md`, `ANCHORED-GROWTH.md`, `experiments/20261016-camera-refinement/README.md`, and `experiments/20261015-corpus-frames/prepare.py`, relative to the workspace parent of this repository.

## Stage 0 — Freeze the region and inputs

Discover video/CSV pairs in every supplied flight folder, check frame indexing and timestamp correspondence, inspect calibration/mode consistency and hash the complete inputs. Use `(flight_id, stream_id, frame_number)` as image identity everywhere, including graph metrics and filenames. Do not infer temporal neighbors or cross-track edges by sorting globally colliding frame numbers.

Freeze the code revision **and working diff**, container image digest, normalized parameters, random seeds, CRS, origin and height convention in `run.json`. Do not resolve inputs or checkpoint parents through a mutable `latest` directory.

Use an explicit AOI if supplied; otherwise derive it from the robust union of all eligible non-grazing candidate footprints before selection. Save the full potential-coverage fringe separately. Once frozen, the AOI cannot shrink to make coverage scores improve. Report unknown/unobservable cells instead of deleting them from the denominator.

Check height conventions before projecting ground footprints. Apply only documented datum transformations; do not import the approximately 18.7 m difference observed in old SCAN metadata as a correction. If absolute height remains unresolved, record it as unverified, weaken/omit vertical pose constraints accordingly, and do not advertise survey/AMSL accuracy. Use one coherent world transform for cameras, points, depth, meshes and rasters.

Output: immutable input manifest, camera-group definition, AOI, datum/prior policy and resource plan. Input inconsistencies fail here.

## Stage 1 — Index and score all flights

Index all telemetry rows and build reusable raw-input-keyed quality/pose caches. Decode video once for reduced-resolution sharpness, texture, exposure and masking scores; extract reconstruction features only for selected/proposed images. Retain all frame IDs so later refinement can revisit discarded frames.

Quality should be compared within similar source scale/exposure conditions. Do not rank different flights solely by independently min-max-normalized scores. Preserve cheap feature richness, sharpness, exposure and scale terms separately in the audit.

Use cheap vectorized pose projections for the full index and hierarchical footprints: coarse temporal/pose samples first, detailed DTM ray marching for the backbone and shortlisted proposals. Refine temporal sampling near weak regions when needed. Avoid detailed ray marching or full feature extraction on every video frame just to propose a few images.

Output: `frame_index`, `quality_scores`, candidate footprints and a coverage/quality inventory per flight and region.

## Stage 2 — Initial selection S0, across the region

Create a spatially distributed backbone for **every eligible flight**, using 4 m camera-position spacing as the Eitan starting point and selecting sharper representatives in local neighborhoods. This is the current code's distance policy, not the obsolete footprint-Jaccard policy described in older planning documents.

Treat the per-flight backbones as proposals, then consolidate their union before extracting full-resolution images or generating matching pairs. The same deterministic regional consolidation runs for a single flight or N flights; there are no flight quotas or a mandatory anchor flight. See [regional selection](REGIONAL_SELECTION.md) for the exact geometric preservation contract and audit artifacts.

Remove lower-quality redundant proposals only when all attainable per-cell view-count, angular independence, viewing-direction, source-sampling and useful-angle tiers remain supported, and the potential overlap graph stays connected within each original component. Evaluate every declared retrieval-height scenario separately. Frames with unqualified geometry/context remain explicit and conservatively retained. This is predicted support from uncertain telemetry, not measured visibility or a guarantee of matching. Geometric matching, sparse registration and the existing deficit-driven refinement loop must verify it.

Projected coverage counts only qualified views: plausible visibility, an interior image margin, reasonable weakest-axis ground sampling and non-grazing incidence. Context/bridge images can exceed the direct-surface incidence limit but must be labeled accordingly. These remain potential visibility estimates until image registration and geometry confirm them.

Use a resource budget as a limit, not a target image count. If a scene exceeds it, partition the region with overlapping, globally linked blocks or raise the declared budget; never silently drop unique coverage or entire flights. Empty/nonoverlapping flights are reported explicitly.

Output: S0 image manifest, selection/rejection reasons, predicted coverage and within-/cross-flight pair proposals. The historical 380-image list is not consulted.

## Stage 3 — Initial sparse reconstruction R0 and shared calibration

Build an explicit candidate pair graph from temporal neighbors, predicted co-visibility and inter-flight overlaps. Metadata uncertainty must broaden retrieval rather than exclude plausible matches. A fixed GPS-neighbor count is insufficient as image count and N increase. Match/cache native features, geometrically verify pairs, and reject tracks containing incompatible landmark identities or multiple observations in one image.

Initialize one connected regional model where evidence permits. Register components using real image ties, not merely nearby GPS coordinates. Disconnected components remain separately labeled; do not merge them by assumption.

Use the supplied lab camera as a seed, not the previous optimized camera as a hidden warm start. Run seeded shared Brown self-calibration with robust image residuals and conservative priors. Release parameters in a recorded order: focal/poses/points, principal point and low radial terms, then remaining Brown terms only if conditioning and validation justify them. There is never an automatic per-flight intrinsic split.

**Global means global:** joint optimization can move all registered camera poses and landmarks, with a minimal gauge and weak coherent georeferencing/scale constraints. Do not fix hundreds of old poses and tens of thousands of old points while claiming to estimate a new global camera. Surrounding good regions are preservation controls and may have soft stability priors, not a frozen shape that predetermines shared K.

Record effective GPS/attitude weights and their contribution. Do not trust near-zero CSV covariance as precision. Check whole-image distortion invertibility, edge rays, principal point, focal/aspect stability, and calibration/pose correlation. If a more complex calibration is unstable or fails preservation checks, retain the simpler valid checkpoint and report the limitation.

The Eitan starting uncertainty floors are 3 m horizontal position, 10 m vertical position when that convention is usable, and 5° attitude, with robust losses. These are conservative weighting choices, not measured sensor accuracy. Unresolved absolute-height conventions disable the vertical constraint rather than forcing a mismatched height system.

Output: R0, shared camera C0, feature/pair/track graph, rejected observations, registration/component report and calibration diagnostics.

Native outlier removal is authoritative for the fitting edges of reconstructed landmarks. Preserve that accepted-observation membership before flattening or serializing the scene, hash it with the checkpoint, and carry it through growth and later fitting. The original descriptor track graph is not an inlier graph: re-adding every putative observation can restore rejected edges and destroy calibration. The final all-observation refit must also handle grossly inconsistent edges explicitly; admitting screening/audit observations as training does not make rejected correspondences valid.

## Stage 4 — Measure actual weaknesses

Compute metrics over the **whole frozen AOI**, stratified by flight, spatial tile and viewing conditions. The original five marked Eitan windows remain regression/evaluation windows only; they do not define where the algorithm is allowed to improve.

| Level | Required measurements | What they do not prove |
|---|---|---|
| Input/selection | Source quality, duplicate/baseline distribution, potential views, weakest-axis GSD, view angle, predicted cross-flight links | Observed terrain or correct pose |
| Sparse | Registered/rejected cameras, connected components, verified inter-flight ties, per-tile landmarks and track lengths, triangulation angles, raw-pixel residual median/p90 by tile/flight/image radius | Dense coverage or geographic accuracy |
| Calibration | Shared parameter changes, whole-image ray validity, conditioning, consistency and good-area regressions | Physical calibration truth from internal error alone |
| Coarse depth probe | Measured occupied cells, multiview support, signed occlusion/free-space conflicts, height dispersion, unsupported regions | Fine geometry or independent survey accuracy |
| Render | Valid source-image coverage, source sampling/angle, seams, stretched texture, interpolated-versus-measured mask | Correct geometry merely because a pixel is colored |

Run a low-resolution depth probe across the region after R0. Sparse points alone can miss a dense failure or flag a feature-poor area that stereo still reconstructs. Use its measured support map together with sparse metrics to create a reproducible deficit map.

Classify deficits: missing usable views; missing connecting tracks; insufficient baseline; inaccurate/inconsistent pose; poor source sampling; conflicting depth layers/occlusion; or surface/texturing artifacts. Different classes trigger different actions—adding images is not a universal repair.

Output: `metrics_r0`, spatial support/confidence layers, typed deficits and probe cloud. No mesh interpolation is counted as measured support.

## Stage 5 — Targeted selection, registration and track growth

For each repairable deficit, query **all flights**, including unregistered flights and previously rejected frames. Use solved cameras/geometry to improve approximate retrieval poses and ground heights, with uncertainty intervals. Retain raw-telemetry alternatives where an interpolated trajectory correction is unreliable.

Rank by marginal supported coverage, useful ground resolution, parallax/direction diversity, source quality, and ability to connect to the existing graph. Suppress near-duplicates. Direct target views and connecting frames are separate roles, both selected automatically.

1. Localize proposals against accepted 3D landmarks where possible.
2. Match proposed images to each other and to registered views; triangulate new tracks.
3. Grow registration through the new landmarks, iterating within the batch.
4. Where a promising view cannot directly register, retrieve intervening temporal/spatial bridge frames and repeat. This replaces the manual insertion around flight-0090 frame 6484; no frame number is hardcoded.
5. A pose with weak overall descriptor consensus can pass an explicit secondary verification path using geometrically consistent, spatially spread matches to at least two registered views. These validation features must be disjoint from the pose-fitting correspondences. Report the original rejection and secondary evidence; do not silently lower the normal gate.
6. Temporarily fixing the current model during resection is acceptable. After accepting the batch, jointly optimize old and new poses/points with **one shared camera**, as in stage 3. No permanent fixed-baseline growth restriction remains.

Accept images for measured geometric/connectivity gain, not just because a frame's nominal footprint touches a hole. Rejected and exhausted proposals remain in the manifest, with reasons.

Output: S1/R1/C1, added/removed image decisions, bridge/track-growth evidence, before/after deficit maps and identical-population comparisons where possible.

## Stage 6 — Bounded feedback and final sparse checkpoint

Recompute stage-4 metrics after each accepted batch and refresh the depth probe before declaring the deficits repaired. Reselect only while there is actual gain. Version 1 allows at most two outer reselection rounds and ten internal growth iterations per batch; budgets and any exhaustion are explicit.

Stop when no qualified proposals remain, no new cameras/consistent points are accepted, measured support gains saturate, or a resource/iteration limit is reached. Stop reasons include unresolved deficit maps. Do not produce an endless search or declare success just because a budget expired.

Checkpoint decisions prioritize: numerical/model validity; connectedness and coverage; preservation of good regions; then conditional reprojection/appearance improvements. A lower global median cannot hide a regressing weak tile. Use fixed fitting/screening/audit populations for checkpoint comparisons where available, and clearly label initialization leakage/shared-point dependence. They are not independent geographic ground truth. Any final all-observation refit is separately labeled and does not inherit an untouched-audit claim.

Finish with one global shared-camera BA and outlier/conditioning checks, then freeze the final sparse scene and camera. If the final refit fails the checks, use the preceding accepted checkpoint rather than silently expanding calibration freedom. Record the result as partial if deficits remain.

Output: final image list, full sparse reconstruction, final shared calibration, quality report and stop decision.

### Initial operating gates to freeze for v1

These are explicit starting thresholds for implementation/certification, not retroactively measured performance guarantees. Changes create a new recipe version, not a silent retry.

- Pose acceptance: at least 35 fitting inliers within 5 raw pixels, fit median ≤2.5 px and image hull ≥1.5%; at least eight screening inliers within 5 px and full screening median ≤4 px. The secondary verification path may replace the full-screen-median test, while retaining all fitting/minimum-screen-inlier gates: it requires at least 25% screening consensus and two disjoint-feature reference pairs, each with ≥40 geometrically consistent matches, ≥80% pair consensus, ≥5% image hull and median epipolar error ≤1.5 px. No independent geographic accuracy is inferred.
- New high-confidence triangulated points: ≥3 registered views, positive depths, maximum ray separation ≥2° and ≤3 px retained-observation reprojection. Two-view points can participate in initialization but do not satisfy this high-confidence metric.
- Qualified probe support at a 1 m cell: ≥3 measured points in the cell and a sampled point agreeing with at least two valid depth maps with ≥2° ray separation. Depth tolerance is `max(0.5 m, 0.01 × positive camera Z)`. Missing depth, foreground occlusion and possible free-space conflict are different states. Agreement is correlated consistency, not ground truth.
- A completed refinement batch must pass numerical/preservation gates and recover ≥20 qualified cells, create a verified graph/component bridge, or add ≥25 high-confidence points supporting a documented bridge toward a deficit. A bridge-only batch is not reported as repaired surface coverage. Zero such gain stops reselection; the two-round limit still applies.
- Preservation checks: full-AOI supported coverage must not fall by more than 0.5 percentage points; in sufficiently populated evaluation tiles (≥30 observations), median/p90 error cannot worsen by more than `max(10%, 0.25 px)` / `max(10%, 0.5 px)`. Whole-image ray failures or nonfinite/invalid geometry reject a checkpoint. Small-sample tiles are reported rather than silently passing or failing statistical quality.
- Release another shared calibration parameter group only when screening median improves ≥1% or p90 improves ≥2%, preservation checks pass, and conditioning/ray/bound checks pass. Otherwise retain the previous valid camera. This avoids automatically fitting every available distortion coefficient.

For comparisons, assign stable observation keys `(flight, stream, frame, feature_id, extractor_hash)` to 80% fitting / 10% screening / 10% final audit before geometry fitting, using a fixed SHA256 rule. Screen/audit observations cannot enter triangulation/resection/BA objectives used to compare calibration checkpoints. Track identities may grow without changing observation partitions. Shared images, match discovery and common landmarks still make this conditional evidence, not an independent scene test. The final production pass may re-triangulate/refit the chosen model using all verified observations; that pass has no untouched-audit claim and must preserve coverage/model validity. Implementing this distinction is part of the orchestrator work, not something the existing stock CLI already guarantees.

## Stage 7 — Full dense reconstruction, mesh and orthos

Regenerate undistorted images and validity masks using the final shared calibration. Use a centered expanded canvas that preserves valid boundary rays and near-native sampling; derive its focal/canvas from the final camera rather than carrying over a hardcoded experimental 1800 px focal or stale undistorted images.

Run full native multiview depth reconstruction with geometric consistency, using the final poses/points. If memory requires blocks, retain overlap and global poses and deduplicate merged geometry; block boundaries are not independent re-georeferencing boundaries. Use dense native-resolution processing for the final run; the low-resolution probe is not the final cloud.

Keep measured cloud/support data separate from any derived surface samples. Conservative outlier filtering must preserve legitimate 3D layers; do not apply the regional 0.5 m XY-median collapse to the whole primary cloud or full 3D mesh. View count is not an original list of fusion cameras. Audit actual dense PLY/depth output, not sparse vertices in a saved MVSI scene archive.

Create and texture a **full 3D mesh**, with all texture assets. Generate two fixed full-region ortho exports from the same final reconstruction: native 3D-mesh ortho and native 2.5D ortho. This is a fixed delivery comparison, not another calibration/matcher search. The first cold Eitan validation will determine the preferred rendering default; until then neither surface method is declared universally superior. `--fast-orthophoto` cannot be used for this final stage: the installed ODM turns it into a skipped full-3D-model run.

Both orthos use one common georeferenced output grid, declared resolution and extent. Record actual source GSD and raster resolution. At a 5 cm target, native orthophoto binary resolution is 20 pixels/metre, whereas the ODM CLI option is 5 cm/pixel. Test that unit conversion explicitly. A 5 cm grid is not 5 cm source detail or accuracy.

Publish measured-support/interpolation/confidence masks. Unsupported extrapolated regions remain identifiable, preferably transparent/nodata in the supported ortho, rather than being presented as a fully reconstructed colored patch. Inspect bounded tiles/overviews, never load the full large raster just for visual review.

Output: full dense colored cloud, full textured 3D mesh, both full-region orthos, support/confidence layers and final spatial QA.

## Stage 8 — One complete validation/download package

```text
deliverables/
  cloud.laz                         full colored measured/filtered dense cloud
  mesh.zip                          OBJ + MTL + every texture + transform.json
  ortho_3d.tif                      full AOI, georeferenced, tiled + overviews
  ortho_25d.tif                     same AOI/grid, alternative native surface
  support.tif                       measured/interpolated/nodata support
  confidence.tif                    documented sampled confidence/GSD layers
  camera.json                       one final Brown camera + units/seed/history
  selected_frames.csv                flight/frame IDs and selection reasons
  report.html                       full-region overview + bounded QA tiles
  run.json                          input/code/runtime/config/checkpoint provenance
  checksums.sha256
```

The cloud/raster CRS is explicit. A local-coordinate OBJ has a tested local-to-CRS transform, metre units and documented origin; do not silently mix it with full-UTM cloud coordinates. Include a simple import/readme so the user can overlay the products locally.

The package contains the full region, not only the five diagnostic crops. Report unsupported areas, camera registration failures and source-resolution limits. Keep prior accepted outputs unchanged until the user validates the new full products.

## Determinism, resume and cost limits

The first Eitan certification is cold: recompute selection, scores, features, matches, poses, calibration and depth from raw files. No old geometry, external corpus selection or experiment cache is imported. Restarting that same interrupted run is allowed from checkpoints whose complete dependency hashes match. Subsequent routine missions may reuse immutable raw-derived caches by input/config/runtime hashes.

Every stage writes a completion record only after successful output validation. Parameter/camera changes invalidate affected downstream rectification, depth, mesh and raster products. Save native commands/logs and explicitly mark failed/partial stages; never call an unfinished dense pass a completed reconstruction.

Avoid full-cloud × all-camera depth audits. Stream cloud occupancy over the region, then sample a bounded number of points per cell and query only spatially eligible depth maps. Confidence is explicitly sampled. Budget/coverage-limited cells remain unverified rather than inheriting a success flag.

Large files stay on NVMe, not the almost-full root filesystem. Check space before each stage, limit concurrent workers, and write the final archive directly there. The download package is checksummed; raw originals remain unchanged on their source server. NVMe is ephemeral, so the final user download precedes any cleanup/instance retirement.

## Implementation inventory and execution gates

| Stage | Reusable now | Work required for a single region command |
|---|---|---|
| Input/quality/initial selection | `record.py`, `video.py`, `scoring_cache.py`, `selection/*`, terrain/pose geometry | Region manifest; namespaced IDs; shared camera group; common AOI/quality pooling; hierarchical footprint cache |
| Matching/sparse metrics | Native OpenSfM; `matching/covisibility.py`, `scoreboard.py`, `run_audit.py`; working explicit-pair writer/shim in the sibling `explicit-pairs` worktree | Consolidate the actual backend (the rotation-prior counterpart is still a stub); namespaced multi-flight pairs; replace single-number temporal ranking; complete per-tile metrics and checkpoints |
| Coverage refinement | `experiments/20261016-multiflight/{coverage,anchored_growth,export_growth}.py` and earlier refinement adapter | Remove fixed paths/ROI IDs, quotas and manual bridge seed; automatic deficits, secondary verification, iterative proposals and joint BA |
| Calibration | Native seeded Brown BA; projection/ray/parity tests from camera experiments | True shared global BA with minimal gauge/soft priors; remove regional hard-freeze assumptions; stability and promotion gates |
| Depth/rectification | Native OpenMVS; tested expanded-canvas/mask and depth-audit helpers | Whole-region probe/final stages; bounded support audit; dependency invalidation and resource-aware blocks |
| Mesh/ortho | Installed native 3D tools and ODM `--use-3dmesh` verified available; tested native regional rendering | Whole-region 3D mesh/textures, both ortho exports, support masking, coordinate-safe packaging; no fixed region/UTM constants in reusable code |
| Orchestration | Existing single-flight build/run scripts and manifests | One persistent region state machine, deterministic resume, stage reports and complete final bundle |

Implementation gate: consolidate these stages into normal modules and a region entry point, with synthetic/tiny-data tests for frame identity collisions, bridge discovery, shared-camera/global-BA behavior, transforms/masks, resume invalidation and final asset completeness. Do not launch the full cold run through hand-edited experiment scripts.

Use one isolated integration branch/worktree as the executable source of truth. Preserve existing dirty work and import reviewed pieces from the rotation-prior, explicit-pairs and experiment implementations; do not switch whole branches during a mission or assume similarly named backend classes have the same implementation. Record the resulting source revision/diff and built runtime digest in the certification manifest.

Execution gate: freeze this mission profile and actual runtime/code hash, run the implemented procedure on all five raw Eitan folders, and report stage counts/coverage/calibration changes as it proceeds. The earlier small-window results are regression references, not ingredients. The final acceptance step is the user's local inspection of the **full cloud, full textured mesh and full orthos**.

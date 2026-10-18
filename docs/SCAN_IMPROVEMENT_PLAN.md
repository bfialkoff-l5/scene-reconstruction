# SCAN after the consolidated baseline

Status: read-only assessment; no SCAN correction has been applied to the accepted
reconstruction or the new pipeline. Native single/five-flight E2E validation is
complete. Correction remains a separate experiment; begin with the 94 exact
registered reference-provider overlaps audited below. Frame mismatch does not
prevent use of SCAN, and nearby frames must not inherit another capture’s constraints.

## What is actually available

VizNav moved under `~/line5/services/landlock/viznav`. Its
`code/BackgroundScan/BackgroundScanTypes.h` defines capture-time frame identity,
solved absolute pose, pose uncertainty, inlier spread, residual bias, solver
convergence and cluster consistency. The numeric six-vector correction is for
logging; `relativeDelta` is the proper SE(3) correction. Neither should be added
directly to a reconstructed trajectory.

`docs/SCAN_DEBUG_VIEWER_CONTRACT.md` describes `scan_matches.csv`: camera/virtual
pixels, lifted map-world XYZ, uncertainties, stage flags and final inliers.
`scan_application_events.jsonl` distinguishes background success from actual
main-thread acceptance. `VizNav_API.cpp::exportScanAttemptSidecar` also exports
pose covariance and acceptance/rejection metadata. Its `timestamp` can be the
completion time, so frame mapping must use capture-frame identity and the
capture timestamp from the attempt metadata.

The saved local exploratory sample
`../experiments/20261015-diagnosis/scan-samples.json` has only three Eitan-1
frames: 3715, 4281 and 10019, with 687/772/657 saved final-inlier flags. These are
not a region-wide validated control network. None is an exact selected frame
in the accepted five-flight run; their nearest retained Eitan-1 frames are
3775, 4306 and 10011 (1.0, 0.417 and 0.133 seconds away). Reuse the actual SCAN
frames or explicitly localize them into the solved model; do not attach their
measurements to those nearest cameras as if the captures were identical. Source server evidence folders are
recorded in that file; the complete original exports are not presently in the
local raw-flight folders inspected here.

The old coordinate audit reproduced working↔raw pixel conversion to ~1e-13
pixels, but reported median solved-pose residuals of 7.5–10.7 working pixels and
some large map-lifting uncertainty. Thus coordinate round-trip parity does not
prove those matches are accurate anchors. Saved seed height differed from raw
CSV by ~18.7 m, while the sample labels its height WGS84 ellipsoid. This is a
datum investigation, not permission to subtract a constant from the cameras.

## Verified server inventory, 2026-10-18

Read-only SSH access confirmed the complete V7 corpus on
`betzalel-geoloc-gpu:/home/ubuntu/geo_loc/artifacts/v7/corpus_20261014/flights`.
The metadata inventory is saved in
[diagnostics/20261018-scan-inventory.json](diagnostics/20261018-scan-inventory.json).
No source files or reconstructions were changed.

| Flight | Reference jobs | Saved pose frames | Exact accepted-selection frame overlap |
|---|---:|---:|---:|
| Eitan 1 | 6 | 380 | 20 |
| Eitan 2 | 6 | 346 | 12 |
| Eitan 3 | 6 | 347 | 18 |
| Eitan 4 | 7 | 402 | 27 |
| Eitan 5 | 8 | 477 | 21 |

Total: 1,952 frame identities, 1,947 solver-success rows, 98 exact selection
overlaps, 66 compressed match CSV files (~148 MiB). Saved pose success is not a
control-quality certificate. The inspected first-job summary uses `PROD_SCAN`
but accepts four matches/four inliers and an 82.5-pixel solve threshold; the first
jobs' median reported RMSEs are about 12–14 pixels. These residuals are not
necessarily in the same domain as native SfM residuals. They require an audited
coordinate/calibration conversion and stricter geometric screening, rather than
comparison or weighting by the labels alone.

The corpus distinguishes `CSV_SEED` and `REFINED_RENDER` match exports.
Attempt metadata has both the original `frame_number` and a job-local
`sourceFrameIndex` (for example original frame 1792 is local index 0). Join using
flight + stream + original frame, never job-local index or completion timestamp.
The viewer explicitly labels this corpus "solver success is not dataset approval".
The newest service code's richer diagnostics describe available interfaces;
verify which fields the historical corpus actually populated before using them.

The canonical results contain 1,870 `verified_candidate` frames: 1,796 select
the reference map, while 74 select Bing/Yandex. Keep providers separate because
they can have different georeferencing errors. Of the reference candidates,
**94 exactly coincide with registered accepted cameras**, by flight 18/11/17/27/21.
This verifies the source pose identity/provider selection, not control accuracy.

Start the control audit on those 94 exact registered reference candidates,
checking each pose against the canonical selected export and screening its actual
correspondences. This avoids introducing
new images just to establish whether map constraints agree with the good solve.
Use the remaining actual SCAN frames only if additional spatial coverage is
needed; localize them into the accepted geometry rather than assigning their
constraints to nearby captures.

## Support in the existing weak-area windows

A second read-only pass counted canonical reference-provider `CSV_SEED` final
inlier flags whose lifted XY lies inside the five historical 20 m diagnostic
windows. Each saved pose was checked against the canonical selected solution.
No camera, match, depth map or reconstruction was changed. Evidence and script:
[regional counts](diagnostics/20261018-scan-region-support.json),
[read-only inventory script](../audits/odm-integrated-20261018/scan_region_inventory.py).

| Historical window | Saved match observations inside window | Distinct flight/frame captures |
|---|---:|---:|
| 1 | 533 | 77 |
| 2 | 372 | 83 |
| 3 | 1,826 | 172 |
| 4 | 734 | 116 |
| 5 | 564 | 109 |

These counts include actual SCAN frames beyond the 94 exact registered overlaps;
using those additional frames would require proper localization. Observations
are correlated and may repeat the same map features. Per-flight median reported
3D lifting uncertainties in these windows are roughly 1.1–3.1 m. This establishes
available local evidence, not sub-metre accuracy or a promised visual gain.
The existing imagery is now strong enough that blindly imposing metre-level
map points could make its local geometry worse. Start by measuring agreement on
the exact overlapping frames and preserve stable areas as regression controls.

Restricting the inventory to the 94 exact registered reference candidates leaves
43/33/2/33/49 observations inside windows 1–5, from 4/3/2/5/5 flight/frame
captures respectively. See
[registered-only counts](diagnostics/20261018-scan-registered-region-support.json).
The 94-frame set is useful for a first global consistency audit, but it is not a
dense local control network, particularly in window 3. If a local correction is
justified, selectively localize additional low-uncertainty SCAN frames for that
window and its surrounding bridge area; do not merge all 1,952 frames by default.

## Recommended order

1. **Control audit, without changing the recon.** Obtain per-attempt metadata,
   correspondences, calibration/rectification provenance, map/DSM identity,
   acceptance events and frame mappings for all five flights. Project lifted
   points into the accepted solved cameras using the correct coordinate and
   image conventions. Check residuals versus image radius, map slope, flight,
   time and location. Select spatially distributed, low-uncertainty controls;
   keep complete geographic patches and scan attempts for evaluation only.
   Multiple matches lifted from the same reference tile share map error and
   must not be counted as hundreds of independent surveyed observations.

2. **Global alignment trial.** If residuals indicate mainly a rigid offset or
   rotation, robustly estimate one global transform using training controls,
   holding scale at one initially. If the vertical datum is still unresolved,
   restrict the trial to horizontal translation/yaw and keep Z/roll/pitch fixed;
   a full 3D rigid trial requires compatible height conventions. Fit audited
   correspondences or their reconstructed counterparts, rather than blindly
   aligning the old solved SCAN camera poses. Evaluate on the held-out locations. This
   can improve map alignment while preserving the accepted local shape and
   appearance. It cannot remove an internal fork seam or change missing
   geometry. Investigate scale separately only if distributed controls show
   evidence for it. Do not fit an unconstrained 2D warp to make screenshots
   agree.

3. **Anchored bundle-adjustment trial, only if warranted.** If geographically
   structured residuals remain after the rigid trial, use audited image→map
   correspondences as soft control observations with uncertainty floors and
   robust losses, alongside the existing image tracks. Start with the shared
   accepted intrinsics held fixed; adjust poses/landmarks. Only reconsider
   that one shared calibration if independent residuals show an image-radius
   signature. Pose-only SCAN exports are a weaker fallback because their
   solution already embeds a calibration and map-depth model. They are not
   independent ground truth.

The preferred first approved experiment is the control audit, then the rigid
trial if supported. Anchored BA needs a separately reviewed adapter; the new
baseline runner intentionally has no hidden SCAN path.

## Calibration and distortion contract

Existing sample match coordinates are in the old 960×540 rectified working
image made with the lab model. Reusing them with the refined Brown model needs
an explicit chain: old working pixel → old undistorted ray → raw distorted
pixel via old K/D → undistorted bearing via the accepted refined Brown camera.
A simple 2× pixel scale does not perform that conversion. Recheck the actual
capture/resize/rectification metadata before using the chain for the full corpus.
For a fresh SCAN pass, use the accepted shared calibration consistently for
live-image rectification, virtual rendering, lifting and uncertainty; never
undistort an already rectified image a second time. World XYZ must also use the
verified UTM/height convention, with native ENU and UTM-local exports converted
explicitly. An unresolved vertical datum calls for omitting/weakening vertical
constraints until resolved, rather than applying the old ~18.7 m delta.

## How improvement would be decided

Preserve the accepted run and branch all trials. Report training and held-out
map residual p50/p90, native image-track residuals, registration/components,
shared calibration movement, and local pairwise-camera/landmark deformation.
Use the same bounded ortho windows at the fork, previous coverage gap and stable
control areas, with identical extents/resolution. Describe before viewing:
metadata first, ≤600-pixel overviews and small fixed windows, never reading an
entire huge raster into an array. Inspect matched-frame perspective overlays
as well as the ortho, to separate geometry from meshing/seam artifacts.

Accept a correction only if held-out geographic errors improve without
material local alignment/sharpness regression or loss of supported geometry.
The numerical tradeoffs must be chosen from the control audit's measured error
and map accuracy before fitting, not retrofitted to a pleasing result. Dense
products must be recomputed after any camera/geometry adjustment; pure rigid
alignment can instead consistently transform all products and camera metadata.
SCAN cannot create photographic evidence where no useful imagery exists, and
it may offer little visual improvement if the remaining defects are dense
matching, moving vegetation or orthomosaic seam selection.

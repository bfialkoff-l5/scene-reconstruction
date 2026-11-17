# Reconstruction-guided SCAN recovery and dense-view refinement

Experimental workflow, 2026-11-17. No accepted recipe/default or published best
reconstruction has been replaced. The comparison site is Dvira; implementations
consume explicit frame/camera/terrain inputs and contain no Dvira coordinates,
hand-selected cleanup regions, semantic labels or acquisition-flight quotas.

## Procedure and separation of effects

1. Start from the shared calibrated-camera reconstruction and its native depth
   baseline. Freeze input frame identities, camera model, reference-map provider
   and original control partitions.
2. `region.scan_recovery` retries every registered frame whose original SCAN
   status is unresolved or absent. Use solved rectified images and calibration;
   replace render-seed rotation and same-UTM XY, retaining VizNav's native
   original-CSV ellipsoidal height conversion. Reconstruction Z has an unverified
   datum and is never silently substituted. Keep the native spatial-holdout and
   fresh-rematch checks unchanged. Record complete native match/pose evidence.
3. `region.recovery_controls` converts fresh rectified pixels through the refined
   perspective bearing and raw Brown projection. Require <=.01 px numerical
   roundtrip. Keep all original control records and indices unchanged, including
   geographic/capture holdouts. Apply deterministic 4×4 image bins,25 m map density
   cap 16 on the new pool, with combined 20k cap; use equal X/Y uncertainty and
   separate altitude policy. No matcher-score or semantic weighting.
4. Compare two adjustments from the same frozen observation graph: original
   controls versus original plus recovered controls. Same fixed shared camera,
   weak terrain height prior, gauge and latent anchor recipe. Evaluate both on
   exactly the original holdouts and separately on the new cohort. No direct
   comparison between mixtures with different held-out populations.
5. Re-export consistent camera/point/rectified/NVM data and compute fresh native
   automatic-neighbor depth for both camera arms. Use private rectified caches:
   ODM may revisit undistortion even after a fixed-camera export. The optional
   `scan_fast --private-rectified-images` copies the cache, then checks source
   bytes and decoded output pixels. Bind source datasets read-only too.
6. Independently test `region.depth_neighbors` on the original solved cameras.
   Whole-scene mesh probes propose overlapping views with 1–45 degree convergence,
   shared visibility and bounded range ratio. Preserve native neighbors and add
   up to four complementary directions. Interleave them into the first eight
   positions; do not merely append them. Refine copies of valid baseline depths.
7. Compare whole-site meshes at the same 2 M face budget and constant unit weights.
   Evaluate ground coverage, false layers and photographic consistency together.
   Keep the accepted refined 85 degree result as context, and the old unrefined
   graph-cut as the matched surface control.
8. Test `region.depth_contradictions` using independent-direction free-space
   evidence on every lattice surface. Unknown, occluded, rough and insufficient
   evidence retain geometry. Any raw point subset must retain cameras, original
   per-point view IDs, confidence, normals and colors. `scripts/mvs-subset.cpp`
   applies an ordered mask through the installed native MVSI-v7 serialization;
   its synthetic test checks retained bytes, including normals/colors.
9. Run independent COLMAP stereo/fusion with the same frozen solved cameras and
   source pixels. `region.colmap_fixed` exports a complete tracked sparse model,
   manually specified dense neighbors and the explicit +.5 pixel measurement
   convention. It does not perform SfM or camera adjustment. Compare before
   selecting any new mesh/texturing result.

## Exact native integration findings

The pinned engine reports OpenMVS 2.2 but is the OpenDroneMap fork 355, with native
interface serialization 7; the original OpenSfM sparse export uses interface 6.
Relevant fork source was inspected and preserved with SHA 256s in the experiment.

* `--output-view-neighbors-file` exports and returns early. Use it in a separate
  parser smoke check, never in the actual depth command.
* `LoadViewNeighbors` bypasses `SelectNeighborViews`, which ordinarily populates
  `depthData.points`. A cold custom-neighbor run therefore initializes an empty
  sparse depth support list and a 0.1–100 m search range. Our first explicit-list
  trial produced only 54,739 points and is invalid as a view-quality comparison.
  This bug was introduced into that test path; the accepted automatic-neighbor
  baseline did not take it. `dense_resolution.validate_initialization` now refuses
  custom lists without verified initial depth maps.
* Native depth filtering consults its first eight neighbors, regardless of a
  larger photometric view budget. The proposal ordering must account for this.
* Warm-depth refinement copies valid maps, verifies their pose/resolution and
  checks original inputs afterward. Requested IDs must roundtrip through the
  native parser and appear in actual output depth headers. Missing references
  retain native automatic eligibility; proposed supports need valid initial maps.
* The installed OpenSfM fork's `undistort.add_subshot_tracks` copies non-panorama
  observations verbatim into `undistorted/tracks.csv`: their coordinates still
  use the raw camera. The initial COLMAP adapter incorrectly treated them as
  rectified. Its actual sparse projection residual was about 90 px even though
  the algebraic projection-convention test passed. The corrected adapter reads
  raw tracks, maps Brown bearings into the rectified perspective camera, excludes
  observations outside the resulting image canvas, and writes actual point-error
  metadata rather than zero placeholders. A Brown principal-point/distortion
  regression test covers this failure. No independent dense run used the bad
  export. This is a new adapter correction, not an identified cause of the
  accepted native mesh artifacts.
* Actual image pixels were checked separately from track metadata: eight
  distributed frames, four SHA-ranked tracks each, 17×17 source/rectified patches.
  All 31 valid current lens-map comparisons exceeded .9 correlation (median
  .9924); the legacy track locations had median .0293. The rectified image cache
  agrees with the current Brown model. An independent TXT decoder checked stored
  errors and quaternion/pose projection on the final COLMAP export: maximum error
  disagreement 2.4e-12 px; mean stored point reprojection error 1.2525 px. These
  are interface/image-consistency checks, not surveyed accuracy measurements.

## Measurements so far

Of 1,696 registered frames,326 had no verified old SCAN result:123 unresolved and
203 absent. Retrying them recovered 281 verified frames in 144 seconds. Deterministic
thinning appended 4,066 controls, of which 2,445 are training controls; all 13,951
original controls remain unchanged.

Both matched camera adjustments converged. Original held-out bearing errors are
roughly unchanged. On the new geographic-heldout cohort, P95 fell 11.64→10.34 m;
new capture-heldout P95 fell 11.75→10.91 m. Photographic mean reprojection increased
slightly,1.379→1.388 px. These are mixed sparse-stage results, not proof that dense
surfaces or orthophotos improved.

The whole-site neighbor proposal added 6,784 views,5,667 from different flights
without a flight-count requirement. The eight artifact-supporting reference
frames obtained additional 11–33 degree proposals. The corrected warm-depth test
completed with 48.19 M points versus 48.88 M in the original raw cloud; actual requested
neighbor IDs were verified. Similar point count is not a quality verdict.

The accepted mesh, ortho and viewer assets were not targets of these runs. An
interrupted experimental fast stage revisited its shared rectified image cache;
all 326 saved pre-run recovery inputs still matched decoded source pixels exactly
at 960×540. Subsequent camera-product runs use private caches and read-only source
mounts. A full-cache check found two interrupted derived TIFFs outside that saved
cohort. They were restored from earlier cache copies after exact rectified-camera
agreement; the damaged bytes and repair identities were retained. No raw imagery
or calibration was lost. Both private fast arms subsequently checked all 1,696
source/output image byte identities. The interrupted output is retained separately
for diagnosis.

Both fresh automatic-neighbor camera depth arms are complete. Preliminary raw
cloud diagnostics are more promising than the sparse bearing scores: occupied
5 m cells increased from 59,242 in the matched control to 59,349 with recovered
SCAN. In the fixed historical artifact window enlarged by 25 m on every side,
points more than 40 m above the old lower surface decreased from 6,050 to 447.
The old lower surface is only a relative diagnostic, not ground truth. These are
point-population measurements, not a mesh acceptance result; shifted artifacts,
missing coverage and new errors elsewhere still need checking. The matched mesh,
photographic, held-out surface and 85-degree texture comparisons are running.

The original native visibility-filtered cloud still supports 86 of 96 historical
false-layer probes within 1 m, exactly as the original raw cloud does. Simply
switching that existing graph-cut input does not remove the known artifact.
The complementary-neighbor warm run supports 82 of 96, so its raw-cloud evidence
does not yet show a material repair.

Its completed unrefined mesh also keeps the upper layer at all 18 historical
5 m lattice probes. It retains 98.36% of baseline covered cells, losing 997 and
adding 721 (60,654 covered versus 60,930). Its common held-out surface-ray check
does not materially improve. This neighbor policy is not an accepted replacement.

The known false layer is outside the original six geographic ortho windows.
An additional evaluation window is frozen from the historical layer-audit
bounding box, enlarged to 160 m context, with 80 m and 25.6 m detail views. These
coordinates never feed frame selection, controls, fusion or meshing. Ten points
in the unchanged 265-point photographic sample fall in that context window;
regional summaries can label their existing scores without resampling points or
changing source/target photographs. Sparse diagnostic support must be reported.

All 18 fixed-window automatic registrations to the reference failed descriptor
or local-fit guards. Their image crops remain usable for review; the missing
registration scores cannot establish an alignment improvement. Do not substitute
the number of failed fits for an accuracy metric.

## Reproduction artifacts and remaining acceptance

Actual specs, source snapshots, pinned-image IDs, command logs and receipts:
`scan-improvements-20261116/dvira-recovery-neighbors-20261117`. Bulk reproducible
caches use `/opt/dlami/nvme/dvira-recovery-neighbors-20261117`; compact SCAN evidence,
code and receipts remain on EBS. Current best assets remain separately preserved.

The independent image is official COLMAP 20261109.9263, pinned by digest
`sha256:4ffca49467bed9f1aef6944c5822d3da3b9257b3253fb4f0e22c012673185d98`.
It reports 4.3.0.dev 0 with CUDA. Fixed-camera export verifies projection convention
error below 1e-8 pixels. Runtime preparation is not a completed dense comparison.

None of these measurements yet establishes a generally improved replacement.
Finish the paired depth/surface/appearance comparisons, retain coverage and valid
ground islands, and use the separately validated 85 degree full 3D texturing when
presenting a candidate. Report missing coverage alongside conditional accuracy.

## Visible-image coverage and matched products

The original-controls and recovered-controls unrefined surfaces are complete.
Historical upper-layer probes fall from4 to0 against the matched control (the
original unrefined baseline had18). Covered5m mesh cells increase61,072→61,348,
with683lost and959added. Shared held-out surface-ray XY P90 falls22.26→20.46m;
photographic correlation does not broadly improve. These remain coarse surfaces,
not a replacement for the preserved photographically refined result.

Use actual ortho visibility separately from mesh footprint. On a common1m grid
inside the fixed cutline, recovered-SCAN unrefined85 visible coverage is98.95%
versus98.66% in its matched control; preserved refined/nadir ortho coverage is
99.85% and is contextual. At the historical defect160m window the matched change
is90.95%→93.13%, still below the preserved refined context99.11%.

An initial new overview audit incorrectly specified `dstNodata=0` while warping
alpha as data. GDAL changed valid zeros to1, producing false100% coverage. That
diagnostic was corrected and archived; source orthos were unchanged, with all four
renderer-receipt hashes rechecked. The pre-existing per-window alpha review
already honored the source alpha. Reviews now explicitly exclude exact-zero RGB
background as well, retain nonzero dark pixels, and record script/manifest SHA256s.
This is visible-image validity, not a geometric correctness or survey metric.

The detached northern ground component is outside the fixed ortho cutline:
uncut native textured coverage exists there while the cut product is blank.
Its mesh/point evidence and footprint changes must be evaluated separately from
ortho coverage. No cutline was changed in the paired reconstruction comparisons.

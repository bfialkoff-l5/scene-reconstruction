# Consolidated native reconstruction procedure

The `region-odm-v1` profile routes the normal regional runner through the recipe
that produced the accepted Eitan result. The older `region-mission-v1` profile
remains an experimental engine; it is not an equivalent recipe.

## Run one or N flights

```bash
./scripts/run-region.sh --mission docs/profiles/eitan-odm-v1.json \
  --run /opt/dlami/nvme/eitan_recon/region-runs/MY_NEW_RUN --detach
```

For one flight use `docs/profiles/eitan-odm-single-v1.json`, or list any nonempty
set of flight directory names in a copy of the mission. There is no separate
single-flight selection algorithm and no per-flight camera calibration. Paths,
UTM CRS and physical camera identity are explicit mission inputs. Raw frame
numbers identify video frames; telemetry timestamps are not assumed to equal
video time. Different camera modes/calibration files fail validation.

Stages: raw inventory → quality/distance proposals → pooled geometric redundancy
removal → seeded shared-camera native SfM → sparse screen → fast ortho → bounded
dense cloud → native mesh/texturing/ortho → portable delivery. Automatic growth,
DA3, learned matches and SCAN corrections are not part of this recipe version.
Selection's proposed pair graph is diagnostic; actual matching uses the native
64 GPS-neighbour policy.

```bash
# A checkpoint stops cleanly; resume with precisely the same mission/source.
./scripts/run-region.sh --mission docs/profiles/eitan-odm-v1.json \
  --run /opt/dlami/nvme/eitan_recon/region-runs/MY_NEW_RUN \
  --stop-after fast-ortho --detach
./scripts/run-region.sh --mission docs/profiles/eitan-odm-v1.json \
  --run /opt/dlami/nvme/eitan_recon/region-runs/MY_NEW_RUN --resume --detach
./scripts/run-region.sh status --run /opt/dlami/nvme/eitan_recon/region-runs/MY_NEW_RUN
```

Other checkpoints: `preflight`, `selection`, `sparse`, `depth`. `--smoke` selects
an automatically derived spatial window of at most 30 raw frames; it is an
integration test, never a substitute for a whole-flight quality run.

## Recipe and validation

The pinned native engine runs without the experimental mask/BLAS overlay.
DSPSIFT/high means 960-pixel features in this engine, FLANN matching, 64 GPS
neighbours, incremental reconstruction and optimization of a single Brown camera.
The lab seed is derived from the supplied `intrinsicK.csv`, saved separately and
checked against native `camera_models.json` to prove it actually bound. The
recipe preserves the accepted 0.5 m GPS weighting; this is an engine setting,
not a claim that telemetry has surveyed accuracy. Absolute height is unverified.

The sparse screen checks registration, original native component connectivity,
mean native reprojection and shared-camera binding. Default thresholds are 95%
registration, 95% in the largest native component and mean residual ≤3 pixels.
These are failure screens, not proof of geographic accuracy or local visual
quality. A failed screen stops the pipeline and leaves evidence for review.

Fast and dense datasets have independent mutable metadata and copied camera
files. Immutable image/feature/match assets may be linked inside a run. Four
solved geometry/camera exports must retain exactly the same SHA256 through all
product stages. Do not interpret native topocentric and exported UTM-local
coordinates interchangeably.

Dense depth uses the exact four capped OpenMVS flag substitutions from the
accepted run, guarded by the pinned stage-source SHA256. Actual depth-map
headers must confirm a maximum dimension of 640 pixels. Rectified textures
remain at their native size. Dense workers=12, RAM cap=40 GiB/no swap, Poisson
depth=11 and vertex budget=1 million; no RefineMesh. No silent resolution retry.

All bulk files, source snapshots, temporary files and caches live on the chosen
bulk volume. Storage planning defaults to 20 GiB +40 MiB per selected image,
plus a 30 GiB free reserve. This is a conservative estimate from the accepted
recipe, not a hard disk quota. Resource budgets fail explicitly; they never
trim frames to make the run fit.

## Resume and delivery

Each stage records input identity, required outputs and SHA256s. Resume verifies
raw input contents, mission, pinned image and immutable source snapshot, then
checks completed-stage outputs. A changed camera/input/source requires a new
run; incompatible depth is never reused. Failed native stages may reuse native
intermediate computation inside their own dataset. A stopped launcher container
can be removed on explicit `--resume`; an active container is refused.

Final `deliverables/` contains `fast-ortho.tif`, `dense-ortho.tif`, `cloud.laz`,
`mesh.zip`, `transform.json`, seed, frame provenance, sparse metrics and hash
manifest. Files are real files/hardlinks, not delivery symlinks. OBJ cleanup
removes only unused position vertices; every face, UV, normal and texture is
preserved, and the archive/material references are verified. Transform origin
comes from native output metadata, never a historical Eitan constant.

The accepted baseline and its persistent snapshot remain separate and unchanged.
See `ACCEPTED_EITAN_BASELINE.md` for their identities.

## Completed validation, 2026-10-18

64 regional/product tests passed in the pinned runtime. A 24-image raw-input
smoke completed all products and resumed with every stage skipped. The full
single-flight run recovered from an actual selection-stage interruption,
selected the same 416 frames/PNG hashes as the earlier selector, completed every
product, and passed completed-run resume. The five-flight run selected exactly
the accepted 1,588 frames/PNG hashes, resumed its selection checkpoint, completed
all products and passed completed-run resume. All native containers exited zero
without a recorded OOM. Dense stages preserved their own four solved geometry
hashes; all 1,581 five-flight depth maps measured 640×360.

Five-flight output: 1,586 registered cameras, native components 1,578+8, 239,606
landmarks, mean reprojection 1.136 px, 31,333,871 cloud points and 1,726,034 visible
textured faces. Against the preserved five-flight solve, median horizontal
camera disagreement is 0.087 m, p90 0.299 m, max 3.134 m. Diagnostic similarity
comparison gives median 3D residual 0.111 m. These are agreement measurements,
not independent geographic accuracy.

This validates the engineering procedure; it does not establish pixel-identical
outputs or full-map visual acceptance. Two fixed 20 m windows look broadly
consistent. Automatic crop outlines vary: the new fast outline intersects 88.8%
of the old outline and the new dense outline intersects 98.0% of the old outline.
Those are vector outline areas, not verified photographic support. Retain the
accepted baseline and review full products before promoting this particular
rerun. Making automatic crop extents more stable would be a separately assessed
change to the frozen recipe.

Detailed evidence: `diagnostics/20261018-odm-integration.json` and
`diagnostics/20261018-odm-geometry-agreement.json`. The recommended subsequent
SCAN control audit is in `SCAN_IMPROVEMENT_PLAN.md`; no corrections were applied.

## Broader baseline comparison

A subsequent fixed-patch and streamed mask/cloud audit found that the camera
network and dense products reproduce broadly, while the fast ortho has a
substantial automatic-crop change and some local texture variation. All measured
old-fast area is present in the new saved pre-crop raster, so the coverage loss
can be addressed at export without another reconstruction. Do not promote the
new fast export over the preferred accepted map merely from camera agreement.
See [the full measured comparison](BASELINE_COMPARISON_20261018.md).

## Main release consolidation

The supported renderer, reproducible test environment and durable product/camera
checkpoint command are now part of the repository. The accepted path no longer
uses the experiment runtime package site. Full-suite validation: 341 passed,
22 skipped, zero failures; fresh input selection/resume and preview/reuse passed
under the final implementation source. See [release receipt](MAIN_CONSOLIDATION_20261018.md)
and [supported commands/recovery](MAIN_WORKFLOW.md). SCAN remains unapplied.

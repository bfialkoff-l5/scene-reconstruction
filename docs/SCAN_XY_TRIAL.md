# Fixed-camera SCAN XY trial, 2026-10-19

This is an isolated experiment on `experiment/scan-controls-20261019`. The
supported main workflow and accepted Eitan/Bislah products are unchanged.

## What was actually solved

Each site has an image-only BA control and a SCAN-XY BA arm. Both start from
the accepted reconstruction, with the same training-only rigid horizontal
alignment, original landmark/image observations, fixed shared refined Brown
camera, SoftLOne image loss, 100 m baseline-center gauge stabilization, solver
and iteration limit. Camera poses and existing landmarks can move. Raw telemetry
GPS/rotation priors are not reapplied. Minor native components are preserved
but not optimized.

The original active observation graph was not serialized in the native JSON.
We therefore reapply the native AUTO outlier threshold to baseline projections,
then freeze that graph identically in both arms. This is a controlled derivative,
not an exact replay of the original BA. Image residuals below refer to this
frozen population, not independently held-out image observations.

SCAN uses the frozen audit's training partition only: native-verified reference
provider, CSV_SEED, valid lifted inliers, deterministic image/map grid thinning,
unit base weights, and no semantic labels, human point selection or baseline
SCAN-residual rejection. Each retained SCAN observation adds an independent
latent 3D point, a raw-pixel image measurement (4 px standard deviation), and
equal 1 m X/Y priors. Native `use_altitude=False` genuinely omits the Z prior;
the nominal separate Z uncertainty is 10 m and is unused. These are trial
weights, not measured accuracy estimates. The pixel conversion accounts for
nominal SCAN undistortion, resize, original raw distortion and the refined camera.

No SCAN elevations, assumed geoid offset or per-flight calibration are used.
Omitting a map-Z prior does not freeze heights: BA may change heights and tilt
through image geometry and horizontal constraints. Absolute height remains
unverified.

## Numerical results

The spatial-and-capture heldout metric is perpendicular horizontal distance
between a reference XY point and the reconstructed viewing ray, with point
height free. It is not full XY position error or surveyed ground accuracy.

| Site | Image-only median / p90 | SCAN median / p90 | Image mean, control → SCAN |
|---|---:|---:|---:|
| Eitan | 1.758 / 5.022 m | 1.084 / 3.078 m | 1.132 → 1.145 px |
| Bislah | 1.560 / 3.669 m | 0.509 / 1.476 m | 1.349 → 1.356 px |

Both median and p90 improve for every flight's pooled heldout observations.
Registered images and camera parameters are unchanged. Eitan uses 1,620,005
image observations and 8,913 training SCAN controls; Bislah uses 1,299,702 and
6,371. Both solvers converge. The earlier global rigid-only fits gave heldout
medians 1.542 m and 0.957 m respectively, so the SCAN BA gains exceed that fit.

Eitan's camera-center similarity fit indicates scale ratio 0.998695 and 1.861°
tilt; Bislah's ratio is 0.998043 and tilt 1.137°. These require visual/height
review before promotion. Exploratory numerical screening passes for both sites;
the screens were not preregistered acceptance criteria.

## Fast orthophoto derivatives

`scan_fast.py` clones metadata into a separate dataset, rebuilds a consistent
candidate ENU snapshot, rectified camera poses/landmarks, NVM and sparse PLY,
and runs native fast products. Fixed calibration permits read-only reuse of
the baseline rectified image pixels. Raw/rectified pose equality and camera
parameters are verified. Geometry hashes must remain unchanged through native
products, and baseline geometry hashes are rechecked.

The native automatic crop changed the displayed coverage substantially in the
first Eitan export. A tested edge window has 100% nonblack imagery in the
pre-crop SCAN render and only 23% after automatic cropping. This is an export
mask change, not absence of reconstructed imagery. For paired comparisons,
`clip-scan-comparison.py` clips each original render to the accepted baseline's
same boundary and exact raster grid, preserving the native automatic-crop
product separately. It does not fit image alignment, alter geometry or fill
unobserved pixels.

Review uses small, deterministic, geographically spread windows within baseline
coverage: at most six 80 m crops at 360 pixels per panel, with no fitted image
registration. Whole-site overviews are capped at 600 pixels per dimension.
No whole-resolution raster is loaded into a Python array.

## Entry points

```bash
bash scripts/bundle-scan-controls.sh eitan image-only /absolute/output/eitan/image-only
bash scripts/bundle-scan-controls.sh eitan scan-xy /absolute/output/eitan/scan-xy
bash scripts/fast-scan-candidate.sh eitan /absolute/output/eitan/scan-xy /absolute/output/eitan/fast-scan-xy
```

Use `bislah` for the second site. Completed outputs are checked and reused;
partial outputs are rejected for inspection. The pinned native runtime is used
without dependency installation or solver/library overlays. BA is capped at
12 GiB/8 CPUs (initial Eitan and Bislah-control launches used a 40 GiB cap);
fast products at 40 GiB/8 CPUs, with GPU libraries exposed as in the supported
launcher. Do not run two 40 GiB product jobs simultaneously.

Run `scripts/summarize-scan-bundle.py SITE_DIRECTORY BASELINE_RUN` for the full
per-flight comparison, then use `clip-scan-comparison.py` and
`review-scan-orthos.py` in the same pinned image. The metadata, GDAL byte-buffer
reads and native nonlinear optimizer do not require GDAL's incompatible NumPy
array extension or host SciPy/pytest.

Three native regression checks cover omission of arbitrary map Z, rigid XY
initialization, and pose-center preservation during inverse/forward coordinate
conversion. Neither site is automatically promoted by numerical screening.

## Saved outputs

All new experiment data is on persistent EBS under
`/home/ubuntu/scene-reconstruction-worktrees/scan-ba-20261019/{eitan,bislah}`.
Each site has `image-only/result.json`, `scan-xy/result.json`, `comparison.json`,
native fast derivatives and `deliverables/{image-only,scan-xy}-fast-ortho.tif`.
`review/index.html` contains deterministic side-by-side crops; `manifest.json`
also records approximate nonblack coverage on a common 600×600 thumbnail.
That check is not a full-resolution pixel or sharpness audit. The TIFF sidecars
record hashes of the pre-crop render, accepted boundary and final preview.

Review/clip receipts created with Docker aliases use `/results` for the new
experiment root and `/baseline` for
`/home/ubuntu/eitan-results/20261019-current-full`. Reconstruction/fast receipts
use their original absolute host paths. `SCAN_EXPERIMENTS.json` in the workspace
root is the experiment catalog. Partial failed Eitan exports are explicitly
listed as invalid there and must not be used as results.

## Dense continuation

After review of the fast previews, regenerate dense products from the same
frozen SCAN checkpoint:

```bash
bash scripts/dense-scan-candidates.sh /absolute/persistent/output
```

The launcher archives committed source into the output, then runs Eitan and
Bislah sequentially in one detached pinned container, with 12 CPUs, 40 GiB RAM,
GPU access and temporary files on EBS. It needs 210 GiB free at launch (160 GiB
work allowance plus 50 GiB reserve). Original depth maps and meshes are never
reused. Rectified input images remain read-only and at native texture size.
Depth dimensions are checked from every new map header, with maximum 640 pixels.
Mesh settings, fusion, image selection and calibration match the accepted dense
recipe; RefineMesh is not enabled. Solved geometry hashes are checked after
depth, after products and after packaging.

Each site records depth/products/completion checkpoints. A partial run can
resume only with the same source and input identity; remove the stopped launcher
container before relaunching. Existing native intermediates belong only to this
candidate. A changed source/input requires a different output directory. The
launcher refuses an existing container name so it cannot silently start a second
worker. The current name is `scan-dense-eitan-bislah-20261019`.

Outputs per site: `deliverables/dense-ortho-fixed-aoi.tif` (baseline dense boundary
and exact pixel grid), `dense-ortho.tif` (native crop), `cloud.laz`, `mesh.zip`,
coordinate metadata, camera/frame provenance and hash manifests. The final
`result.json` verifies all deliverables on reuse. `status.json` in the output
root records the active site/stage or failure. Native logs live under each
site's `dense/` folder. This is a dense derivative of the reviewed solve, not
another sparse reconstruction or another application of the SCAN controls.

### Completed dense comparison, 2026-10-19

Both sites completed with native exit zero and no recorded OOM. Eitan produced
36,111,730 cloud points and 1,733,896 visible mesh faces; Bislah produced
44,460,040 points and 1,777,695 visible faces. All 1,581 Eitan and 1,765 Bislah
depth maps measured 640×360. Frozen camera/geometry exports remained unchanged.
The completed-run reuse path reverified every delivered asset hash and skipped
reconstruction for both sites. Mesh/material references and archive contents
passed the portable-package checks.

Outputs and SHA256/MD5 identification are cataloged in
`/home/ubuntu/scene-reconstruction-worktrees/scan-dense-20261019/RESULTS.json`.
The native execution snapshot is commit `38932f2`; the checked-in launcher
stages verified fast TIFF copies so portable packaging works across the separate
read-only input and writable output mounts. Review runs separately from native
reconstruction, with bounded GDAL cache, identical full-resolution bilinear
sampling (overview level NONE), and aspect-preserving panels. Five exact prior
Eitan review windows were also reused: former gaps 1/2, region 3, fork context
and the good-road control. Their source bounds and source-document SHA256 are
saved in `eitan/historical-windows.json`.

On common 600×600 nonblack-pixel thumbnails, baseline coverage loss was about
0.043% for Eitan and 0.038% for Bislah. These are coarse footprint diagnostics,
not photographic-support or sharpness scores. Six spread windows per site and
five historical Eitan windows remain broadly comparable to the accepted dense
products. Local canopy smear and seams persist; no universal sharpness gain is
established. The preceding BA heldout alignment improvement remains valid, but
the dense pass does not constitute a new surveyed-accuracy or height result.
The accepted baselines and main remain unchanged; promotion awaits user review.

Served comparison/download page: `http://localhost:8765/scan-dense-review.html`.

### Reusing the derivative on a new site

The control audit accepts a corpus site identifier instead of limiting the input
names to Eitan/Bislah. For a new site, dense execution requires an explicit
baseline and SCAN trial; historical defaults cannot silently select its inputs:

```bash
python -m scene_recon.region.scan_dense --sites dvira --output /persistent/dense \
  --baseline-run /persistent/region-runs/dvira-baseline-v1 \
  --trial-root /persistent/trials/dvira \
  --fast-checkpoint /persistent/trials/dvira/fast-scan-xy
```

The baseline must be complete, and the candidate and fast checkpoint must pass
all existing SHA256/frozen-camera checks. The reconstruction recipe and SCAN
weighting are unchanged. Dvira uses its own identical-within-site calibration
files, rather than Eitan's calibration. The first Dvira run and SCAN orchestration
are recorded separately under `dvira-e2e-20261019` on persistent EBS. Regional and
SCAN native regression tests pass (78 tests); the native tests require the
OpenSfM import paths from the pinned image as well as the test-only packages.

### Ashkelon selector recovery

The first Ashkelon run registered every image but failed the native connectivity
screen (components 444/379). No frames were proposed between source frames 9238
and 10712: the flight-wide fifth-percentile altitude was 133.79m, while retrieval
terrain was 69.24m. Using only the former as ground rejected good images below
148.79m and created a 24.57s/319m break. The candidate gate now excludes a low
view only if every existing plausible numeric ground reference agrees. Image
matching and all reconstruction screens remain unchanged; no height correction
is applied. Cached metadata predicts 928 proposals, including 83 in the omitted
interval. The single-reference behavior, grazing-angle check and strict 15m
clearance are preserved. Native regional/SCAN contracts pass (80 tests). The
original failed run is retained; recovery uses a new source snapshot/run.

### Render quality tradeoffs for review

Numerical quality screens remain visible in the reports and guide comparison
and promotion. A quality-only miss must not by itself withhold renderable SCAN
outputs from visual review. Ashkelon is the concrete example: held-out horizontal
map-to-ray median improves 17.124m→3.287m and p90 improves 44.015m→10.206m, while
image mean rises 1.296px→1.400px (+8.02%) and p90 rises 2.655px→2.857px (+7.58%).
The full dense candidate is rendered alongside the baseline for user assessment,
with the original failed 5% flags retained. Finite geometry, correct coordinate
exports, source/candidate identities, hashes and bounded execution remain required.
A rendered candidate is not automatically promoted to the accepted baseline.

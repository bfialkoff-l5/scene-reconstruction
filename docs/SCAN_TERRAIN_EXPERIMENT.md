# Experimental terrain and fitted-export checks

These optional diagnostic adapters do not change `region-odm-v1`, the accepted
SCAN results, or the supported reconstruction entrypoint. Do not promote them
based on terrain agreement alone. Evidence and source manifests for the first
Dvira trial are in `/home/ubuntu/scene-reconstruction-worktrees/scan-terrain-prior-20261115`.

`scene_recon.region.scan_bundle` accepts `--terrain-gpkg PATH` together with
`--terrain-sigma-z-m 10` and an explicit common `--terrain-height-offset-m 0`.
The raster must match the reconstruction's projected metric CRS. It is sampled
at training SCAN XY locations and landmark-anchor XY locations. XY standard
deviations remain equal and unchanged. Z comes exclusively from the independent
terrain raster plus the common offset, never from original SCAN altitude. All
training controls receive the same Z uncertainty; held-out controls receive no
priors. No visual feature classification or per-flight calibration is used.
The source raster/adapter hashes, resolution, metadata and uncertainty are
recorded. Missing terrain values fail closed rather than silently selecting a
favorable subset.

The offset is an explicit datum/gauge convention, not a measured conversion.
A bare-earth DTM does not measure canopy tops. Ten metres is the first trial's
prespecified weak uncertainty, not a proven universal accuracy model. If this
path is ever packaged, its height metadata must describe the added terrain
information; it must not claim verified telemetry or surveyed height accuracy.

`scene_recon.region.scan_fast --export-fitted-graph` reconstructs the exact
frozen photographic observation membership from the immutable baseline and
checks it against the completed BA graph report. It exports only those
observations with positive final camera depth and points with supporting rays
that meet the existing native `triangulation_min_ray_angle` setting. Cameras
and retained coordinates are verified unchanged. The derivative's raw and
rectified tracks, NVM and sparse PLY are rebuilt. The baseline is never edited.
This is an export ablation, not a second BA or a claim to recover native
outlier membership that was never serialized. A dedicated receipt records
counts and the geometric rule. This flag is off by default.

The dense adapter accepts a fitted-export derivative only through an explicit
point-subset contract: parent BA receipt, export receipt, unchanged shared camera
and poses, identical retained-point parameters, consistent subset counts and
frozen raw/rectified track hashes. Both parent and derived identities are recorded
and checked through dense processing. Legacy unchanged-geometry inputs retain
their exact-hash requirement. Do not bypass these guards or falsify a BA receipt.

For comparison, hold images, shared camera, fitting observation graph, source
pixels and mesh recipe fixed. Compare FAST to FAST before a dense trial. Track
actual held-out surface intersections, failures, per-flight results, original
fixed visual windows and coverage. DTM agreement is a fitting diagnostic when
DTM priors were used; it is not an independent accuracy test. A global rigid
terrain alignment alone does not establish an improved ortho.

Inspect delivered and pre-cutline TIFFs separately. An automatic crop can hide
available but imperfect imagery. Restoring it is a coverage-policy change, not
proof of reliable geometry. Use the existing recorded-boundary interface for a
controlled product-boundary experiment; do not introduce hand-drawn patches.

## Optional DSM residual regularization

`python -m scene_recon.region.terrain_surface` is an experimental surface-stage
adapter, disabled in the supported workflow. It reads a native Float32 DSM,
independent bare-earth terrain and the recorded mesh-to-UTM translation. On a
one-metre processing lattice it fits local affine DSM-minus-terrain residuals,
then streams bounded corrections onto the original native grid. Constant slopes
are retained, strong residual edges partition fitting, and corrections taper at
edges and missing cells. It does not fit cameras or alter source cloud points.

```bash
python -m scene_recon.region.terrain_surface \
  --dsm native/mesh_dsm.tif --terrain-gpkg /terrain/israelDTM.gpkg \
  --transform-json deliverables/transform.json --crs EPSG:32636 \
  --output trial/mesh_dsm.tif --receipt trial/regularization.json \
  --spacing-m 1 --sigma-xy-m 10 --sigma-residual-m 3 \
  --max-correction-m 3 --edge-jump-m 3 --taper-m 5 --workers 2
```

Use the pinned native image and a separate output directory. A completed receipt
binds input and adapter hashes, numerical/runtime versions, parameters, output
hash, mask checks and correction statistics. Exact repeat calls reuse a verified
output; changed identities or unreceipted outputs fail rather than overwrite.
Native grid, extent, projection, mask and missing values are preserved. Range-bin
interpolation approximates the nonlinear range kernel. Tests cover affine
invariance, holes, steps, numerical caps and receipt integrity.

This can flatten legitimate low structures or canopy and does not establish
surveyed accuracy. The first Dvira trial fixes all parameters before evaluation
and rebuilds native gridded meshes, textures and cutlines for both the regenerated
DSM control and its regularized derivative. Compare both against the preserved
good product: a native rebuild can itself change geometry. Report paired held-out
surface intersections, missingness, per-flight/window changes and exact
source-patch comparisons on each product's own surface. Inspect the frozen visual
windows before promotion. Terrain agreement alone is insufficient. This stage
changes the 2.5D ortho surface; it does not improve the original cloud or full 3D
mesh by construction.

Native DSM regeneration must run in a writable working directory as well as
use a writable output directory. GDAL FillNodata creates temporary work files
relative to the working directory. The pinned native `create_dem` ignores that
helper's failure return, so an existing output and a zero process exit are not
sufficient validation. Capture GDAL failures as fatal and preserve the intermediate
DSM with its receipt. The first standalone Dvira trial hit this failure and was
rejected; its corrected repeat restored all 550 preserved surface intersections.
The supported production runners already use writable working directories.

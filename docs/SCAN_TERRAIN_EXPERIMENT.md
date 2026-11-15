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

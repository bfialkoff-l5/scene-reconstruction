# Optional dense geometry confidence comparison

This is an experimental stage, not a promoted recipe or a guarantee of ghost
removal. Dvira has a detached dense-depth surface supported mainly by one flight;
the accepted 85-degree textured result remains the comparison asset.

`region.surface_reconstruction` accepts `mesh_constant_weight: false` to retain
native point-view weights. Its default remains true. The value must be a JSON
boolean. Native confidence availability must be checked before claiming benefit.

The additional `region.confidence_scene` stage softly changes point-view weights
in a complete native MVSI-v7 export. It never deletes or moves points/cameras or
changes supporting view IDs, colors or normals. It has no site coordinates,
review windows, flight-count requirement, object-height cutoff or terrain input.

For each point it computes the exact maximum pairwise angle between its recorded
supporting camera rays. Quality is `max(.05, min(1, sin(angle)/sin(12deg))**2)`.
The sine ratio saturates at the reference angle. Rays are greedily clustered
within 3 degrees in stable source-view-ID order. Each group's total native
confidence is capped at its strongest member's confidence, so near-duplicate
views do not accumulate unrestricted weight. Each view receives its native
confidence divided by a deterministic source confidence median, times geometric
quality, times its cluster's maximum/sum confidence.

The median uses every view on every 10,000th input point; its actual value is
recorded. This normalizes small native weight units to roughly unit scale before
using the original graph-cut quality settings. It is not calibrated uncertainty.
The 12-degree reference and 3-degree grouping are fixed generic geometric
settings, not selected using Dvira's output scores. Parameters are explicit in
the configuration and receipt.

The positive floor deliberately avoids a hard single-flight or low-angle veto.
Strong wide-baseline support from one flight can retain full geometric quality,
including real elevated structures. Absence of another flight is not a negative
measurement. A subsequent graph-cut may still trade coverage against confidence;
only downstream paired evaluation can establish whether that trade is useful.

This soft adapter does not yet implement an explicit depth contradiction veto.
The previous source-depth audit found many unknown projections and uncertain
lower-surface hypotheses, so absence of depth must not be converted into a veto.

## Invocation

Build the tracked standalone adapter with a C++17 compiler and OpenSSL3 development
headers; record compiler version and resulting binary SHA256. It is independent
of OpenMVS/CV headers and accepts only the verified version7 serialization layout.

```bash
g++ -O2 -std=c++17 scripts/mvs-view-confidence.cpp -lcrypto -o /path/to/adapter
python3 scripts/test-mvs-view-confidence.py
```

Use the pinned native DensifyPointCloud's `--export-number-views -1 --archive-type
-1` to export an existing valid dense scene. This takes its export/early-return
path and must not estimate new depths. Check exported point count and XYZ against
the original cloud. Keep this derived interface on scratch if the original
native scene and reproducible export instructions are persistent.

Run the Python stage in the native environment:

```bash
python -m scene_recon.region.confidence_scene --spec confidence.json --output receipts
```

Configuration contains `input_interface`, `output_interface`, `helper`, and
optional `reference_angle_deg`, `cluster_angle_deg`, `quality_floor`. Provide
`rectified` pointing to the frozen rectified reconstruction JSON to check every
exported image identity, intrinsic matrix and camera pose before processing.
The Dvira export passed this check for all 1,696 images, with zero normalized
intrinsic discrepancy and maximum center discrepancy below 1e-12 m (serialization
consistency, not physical accuracy). Output must
be a different file beside its input: byte-identical relative image paths then
keep their meaning. Do not relocate the interface without rewriting those paths.

The stage inspects the input, requires positive nonuniform available native
weights, writes a partial output, independently inspects it, and compares a
SHA256 of the complete serialization with confidence values zeroed. This proves
that geometry, cameras, original supporting IDs and all other serialized bytes
are unchanged. It then atomically publishes the candidate. Input/helper/source
identities and outputs are recorded. Repeating a completed invocation verifies
identities; incompatible reuse fails.

Mesh the output with `mesh_constant_weight: false`. Freeze the original camera,
depth estimates, mesh point-distance and target face budget. Keep native-weight
only and geometry-weighted comparisons distinct. Evaluate ghost overlap, valid
ground islands, the frozen source-frame suite and coverage before texturing a
winner. If that passes, retain the separately validated 85-degree texture setting.
Never promote based only on triangle/point count or disappearance of black pixels.

## Dvira evaluation, 2026-11-17: global weighting rejected

The two completed native runs failed acceptance. Raw native weights produced an
empty cleaned mesh. Normalized soft geometric weights produced a mesh and removed
the known floating layer, but retained only 20,794 of 60,930 previously covered 5 m
cells (40,136 lost, none added). Every sampled cell on a valid detached ground
island disappeared. Conditional held-out error improved while coverage collapsed;
this is exactly why accuracy must always be reported alongside evaluated coverage.
Neither arm may replace the accepted refined85-degree result or become a default.
The adapter serialization and all 1,696 cameras passed preservation checks; that
establishes input fidelity, not reconstruction quality.

## Conservative detached-surface evidence

`region.component_visibility` audits connected mesh components. It never edits
the dominant component. A detached component is eligible only when every vertex
and triangle centroid has an alternative dominant surface more than 5 m beneath
it, and broadly distributed strong photographic evidence contradicts its depth.
Unique coverage and unknown evidence remain. These are explicit engineering
thresholds, not calibrated confidence probabilities.

Sparse landmarks require 6 inlier views, median reprojection<=2px, each accepted
observation<=4px, and>=1 degree triangulation. Depth margins propagate pixel and
angle sensitivity with a 10 m floor. A veto requires>=10 distinct landmarks (or 2 m
worldXY cells when SCAN is included),>=2 direction groups, witness hull>=25% of
component hull,<=2 endorsing landmarks/cells, and>=95% contradictions. Same-flight
support is neither automatic approval nor automatic rejection.

Optional verified SCAN training observations supply equal-uncertainty X and Y.
Their Z is never used for range evidence. Ray range is inferred from XY; nearly
vertical rays and cross-track-incompatible observations remain unknown. Original
capture/geographic holdouts are excluded. `region.scan_training_rays` expands the
original verified raw native matches without pose-budget thinning and checks
all 8,515 established training pixel conversions exactly. It produced 302,030
training rays, but only two distinct map cells contradicted the known redundant
floating component; that is insufficient evidence for whole-component removal.

```bash
python -m scene_recon.region.scan_training_rays --spec rays.json --output rays
python -m scene_recon.region.component_visibility --spec visibility.json --output audit
# Only after reviewing the evidence, --apply writes a separate candidate.
# Retained vertices/faces are checked bit-for-bit; source assets remain intact.
```

Specs and receipts for the actual tests are under the persistent experiment root
`scan-improvements-20261116/dvira-geometry-confidence-20261117`. The veto is a
standalone experimental stage. No invocation has been added to the default recipe.

## Recover missing SCAN evidence using solved cameras

All eight depth maps that supported the elevated artifact used only same-flight
neighbors; absence of cross-flight support alone does not prove an error. All
eight source frames had failed the original CSV-seeded SCAN verification.
The isolated retry used the reconstruction's rectified calibration, rotation and
horizontal position. It preserved VizNav's original CSV-to-ellipsoidal-height
conversion because the reconstruction's absolute height datum is not established.
It did not silently pass reconstruction Z to an ellipsoidal pose constructor.

`scripts/build-scan-seed-adapter.py` builds an isolated adapter against the pinned
offline runtime. It preserves the original executable and libraries, validates
rotation, homogeneous row, frame presence and native UTM strip, and records the
source/compiler commands/executable hashes. A `reconstruction-seeds.yml` explicitly
names the coordinate and height policies. This is a bounded diagnostic adapter,
not yet an integrated automatic SCAN recovery stage. Input poses are render seeds,
never accepted matches or groundtruth by themselves.

All eight frames passed the unchanged existing spatial-holdout and fresh-rematch
checks. Example11132's median seed residual fell from roughly 617 px to 21 px.
Fresh rectified pixels must be converted via the refined perspective bearing
and raw Brown camera projection, never confused with nominal-undistorted or raw
pixels. Conversion roundtrips and original train/holdout partitions are checked
before admitting fresh XY evidence. Passing SCAN verification is not yet proof
that the full mesh or reconstruction improved.

Fresh verification did not establish a safe whole-component deletion. With the
1,777 additional training rays, only three distinct 2 m cells contradicted it,
covering 8.33% of its XY hull; the configured requirements remain ten cells and
25% hull coverage. Zero endorsing cells does not turn unknown regions into
negative evidence. No mesh was deleted, retextured, published as better, or
promoted. The next justified pipeline change is automatic reconstruction-seeded
SCAN recovery for unresolved registered frames followed by a paired pose/depth
reconstruction test; this 8-frame diagnostic has not validated that full change.
Nine focused Python tests and four standalone confidence-adapter tests passed.

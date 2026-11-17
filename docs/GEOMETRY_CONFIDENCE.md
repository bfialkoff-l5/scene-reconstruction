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

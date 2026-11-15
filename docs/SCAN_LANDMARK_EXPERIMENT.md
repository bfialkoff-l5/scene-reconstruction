# Training-only multi-view SCAN landmark experiment

This opt-in experiment tests a geometric change to SCAN bundle adjustment. It is
not a production recipe change. Preserve the accepted reconstruction and use new
output directories. The supported regional workflow is unchanged.

Audit qualification: the SCAN BA adapter uses one configured photographic SD
(7.68 raw pixels here), whereas the native engine uses each observation's stored
`scale` as its standard deviation. On the frozen Dvira graph the native median
is 5.48px and p90 13.04px. Both trial arms share the uniform setting, so their
comparison is matched, but it does not replay the original native photographic
weighting. Restoring those per-observation weights is a pending pipeline-fidelity
experiment, not a demonstrated cause or a change to the running dense pair.

The current SCAN model gives each map correspondence its own free-height latent
point, constrained in XY and observed in one image. That does not directly tie
that point's map position to an existing landmark observed across several images.
This experiment tests that link, keeping one shared camera fixed and Z free.

`scene_recon.region.scan_landmark_join` consumes a reconstruction, its original
SCAN audit, the checksum-manifested full corpus, and `scan-controls-v1.json`.
It reapplies the native AUTO image-observation rule and freezes the same graph
for both arms; original SfM rejected-observation membership is not serialized.
It reads native-final-inlier, finite lifted correspondences from already verified
frames. It checks the original full-corpus checksums and repeats the original
geographic/capture partition and 10m boundary guard before using any match.
Held-out data never choose anchors or verify their map coordinates.

Each association must lie within 2 raw pixels of an unambiguous native tracked
feature, with at least three retained native observations. Pixel proximity alone
is insufficient. A landmark needs SCAN matches in at least two different images,
all agreeing pairwise within 2m in XY, and an image pair with at least a 5m camera
baseline and 2-degree native-landmark convergence angle. Multiple matches in one
image count once. Conflicting independent map coordinates reject the landmark;
there is no semantic choice of roads, orchards or particular review regions.

One prior is created per accepted landmark at the coordinatewise median XY,
with the same 1m sigma for X and Y and no Z prior. Additional supporting SCAN
matches do not multiply the prior confidence. These thresholds are explicit
pilot settings, not measured survey accuracy. Geometric corroboration can still
admit systematic SCAN errors or wrong repeated-texture associations; the <=2px
native/SCAN feature offset is also a residual uncertainty.

For an isolated comparison, both arms start from the same preserved geographic
reconstruction, camera, tracks and original controls. They receive the identical
extra accepted XY measurements. The `latent` arm assigns each extra measurement
to a separate point seen in one reference image at that native feature pixel;
the `linked` arm assigns it to the existing multi-view landmark. Both use one XY
prior with identical sigma, loss and solver settings. Original thinned controls
that are the exact same source matches used by accepted anchors are removed in
both arms. No extra image observation is added to the linked landmark.

Native commands (run in the pinned engine, mount original inputs read-only):

```bash
python -m scene_recon.region.scan_landmark_join \
  --run PRESERVED_RUN --audit ORIGINAL_AUDIT --corpus FULL_CORPUS \
  --site SITE --policy /experiment/docs/profiles/scan-controls-v1.json \
  --output /output/anchors.json

python -m scene_recon.region.scan_bundle \
  --run PRESERVED_RUN --audit ORIGINAL_AUDIT --output /output/control \
  --mode scan-xy --warm-start --iterations 200 \
  --landmark-anchors /output/anchors.json --anchor-representation latent

python -m scene_recon.region.scan_bundle \
  --run PRESERVED_RUN --audit ORIGINAL_AUDIT --output /output/candidate \
  --mode scan-xy --warm-start --iterations 200 \
  --landmark-anchors /output/anchors.json --anchor-representation linked
```

The host `scripts/run-scan-bundle.py` forwards these optional flags and mounts
anchor inputs read-only. A preserved run must expose a real complete native
checkpoint at `sparse/odm_input`, with rows, mission and transform; if it links to
other immutable assets, those must also be visible to the container. Do not fake
baseline hashes to run product adapters. Repeating completed BA checks its input
and output hashes; partial outputs require explicit inspection and a new output.

Require convergence, identical graph receipts and unchanged shared calibration
before products. Generate both native fast orthos with the same default product
policy, then run `surface_check` against the actual native `odm_25dmesh.ply` used
for each ortho. Compare common held-out full XY intersections, missed hits,
per-flight outcomes and geographic-block uncertainty. Use the same bounded map
windows without fitting away shifts or warps. Compare against preserved fast as
well as the matched control; preserved dense is contextual until a candidate
has passed a corresponding dense product evaluation. No centimetre-only
promotion rule and no automatic production promotion apply.

Dvira pilot artifacts, inputs, source copies, launch receipts and review live at
`../scan-landmark-validation-20261115/`. A preliminary interpolation audit found
no verified anchors under its error limits; it was rejected before optimization.
That audit's code and outputs are preserved with the experiment rather than
included in the production pipeline.

## Surface audit and matched dense product experiment

`scene_recon.region.scan_surface_audit` traces a frozen diagnostic sample through
source CSV/frame identities, actual decoded video pixels, nominal undistortion,
archived query JPEGs, native Brown rays and both preserved product meshes. It
writes <=384px map crops, raw-frame chips, first-hit triangle support, additional
intersections and reference-XY occlusion diagnostics. It changes no fitting
observations. Source identity is a different claim from physical map-feature
identity; ambiguous seasonal/repetitive features must remain explicitly unresolved.

The Dvira sample and source/coverage/visual evidence are preserved in
`../scan-surface-audit-20261115/`. Its gate authorizes only one matched dense
product experiment: exact frame checks pass, coarse recognizable features span
all five flights, and surface/coverage changes materially affect the full-XY
score. It does **not** certify precise SCAN correspondence accuracy. The visual
labels are diagnostics and are never used to filter production anchors/holdouts.

The reusable `scene_recon.region.scan_dense_pair` consumes an already-converged
arm, its comparison arm, that arm's frozen fast checkpoint, the original baseline
for mission/packaging metadata, an explicit audit gate and a new output directory.
It verifies equal input controls/anchors, photographic graph and fixed shared
camera, hashes both solved geometries, and rejects altitude priors. Native depth
and products use the preserved 640px/medium/12-thread/40GiB/no-RefineMesh recipe;
actual depth headers and four geometry exports are checked. No new BA is run.
Products include native fast/dense orthos, LAZ, textured mesh ZIP and transforms.

```bash
python -m scene_recon.region.scan_dense_pair \
  --arm CONTROL_OR_CANDIDATE --other OTHER_ARM \
  --fast THAT_ARMS_FAST_CHECKPOINT --baseline ORIGINAL_REGION_RUN \
  --audit-gate /audit/gate.json --output /output/ARM
```

Run the two arms sequentially in the pinned GPU image with memory/swap capped at
40GiB, inputs mounted read-only and output on persistent EBS. Resume verifies
identity and completed checkpoints. Preserve the old dense product as a third
comparison; native product coverage failures and ambiguous correspondences remain
reported even when presenting a common-coverage diagnostic stratum.

## Native photographic uncertainty experiment

`scan_bundle --photo-weighting native-feature` passes the frozen photographic
track's `Observation.scale` as the projection standard deviation, matching the
pinned native `ba_helpers.cc` convention. It does not change graph membership,
SCAN projections, synthetic single-view anchor projections, XY priors, altitude
handling, gauge, camera parameters or loss function. The default `uniform`
preserves the historical experimental objective. The supported regional native
workflow already uses native weights and is unchanged.

The BA receipt records the policy, ordered observation/uncertainty SHA256,
count and normalized sigma quantiles. Invalid/missing native uncertainty fails
explicitly. Never infer improvement from a lower objective value across these
policies: the objective itself changes. Evaluate fixed observations, actual dense
surfaces, per-flight outcomes and fixed-coordinate image windows. A completed
unchanged uniform control may be reused with its original source/input receipts;
verify every other solve setting, input, graph and camera matches before products.

`scene_recon.region.surface_track_check` is a read-only diagnostic for the actual
product surface against the original frozen photographic correspondences. It
chooses at most 40 SHA256-ranked tracks with at least three observations per
original fixed window (first six), and at most eight deterministic views per
track. A sample receipt is frozen from baseline geometry before reading product
geometry. The measured feature ray in one view intersects the actual surface;
the hit is projected into the other views and compared to their measured feature
positions. Ordinary SfM landmark reprojection and the additional surface-induced
shift are reported separately, in raw pixels. Surface misses, behind-camera
projections and cross-view first-hit visibility discrepancies remain recorded.
This diagnoses internal camera/surface consistency without SCAN or raster reads;
it is not held-out accuracy, a visibility-certified score, or a new fitting term.

# Dvira surface and appearance quality ladder

This is an experimental evaluation workflow. The supported regional recipe and
accepted Eitan/Bislah/Dvira products remain independently preserved. Do not
promote an arm because it completes, has more points, or improves one residual.

## Fixed inputs and isolated changes

All arms use the same 1,696 registered Dvira frames and one already-refined,
shared camera. Sparse poses, intrinsic calibration, rectification, source
photographs and SCAN controls are fixed. The whole-project surface output
footprint is the existing input-cloud XY envelope plus 40 m context; there is
no height cutoff or hand-drawn correction area.

1. **Surface detail:** compare native graph-cut at two and six million target
   faces, with the same 640-pixel native depth maps and 2.5-pixel insertion
   distance. The previous two-million-face refined graph-cut output is an
   additional context product. Keeping refinement separate avoids attributing
   its effects to the face budget.
2. **Depth detail:** independently compute native depth at a 960-pixel maximum
   dimension, preserving calibration and poses. Reconstruct and texture a
   separate surface. Increasing point count alone does not establish a gain.
3. **Texture sources:** keep the existing refined graph-cut surface fixed and
   reweight the native eligible face/view costs by relative projected
   resolution and local, contrast-normalized image sharpness. Use texrecon's
   existing SPT 0.2 external-cost interface; do not patch the native engine.

The native texture policy retains every eligible pair and the original
visibility/angular preference. Each quality term has a floor and is normalized
within each face's available views. Sharpness can respond to noise/aliasing;
only actual delivered renders can establish whether this policy helps.

## Native commands

Run inside the pinned native engine with the repository on `PYTHONPATH`:

```sh
python -m scene_recon.region.surface_reconstruction graphcut --spec surface.json --output CASE
python -m scene_recon.region.surface_products render --spec products.json --output CASE
python -m scene_recon.region.surface_products evaluate --spec products.json --output CASE
python -m scene_recon.region.dense_resolution --spec depth.json --output DEPTH_CASE
python -m scene_recon.region.texture_selection --spec texture.json --output TEXTURE_CASE
```

The input specifications, immutable source snapshots, exact container commands,
checksums, stage receipts, native logs and resource failures for this evaluation
live under `scan-improvements-20261116/dvira-quality-ladder/`. Historical input
paths in those specifications identify the experiment; they are not new
production defaults. Surface reconstruction requires `scene`, `geometry`,
`native_working_folder`, `target_faces`, `min_point_distance_px` and `threads`.
Product configuration identifies the frozen fast/dense datasets, transform,
mission, controls, review windows and explicit comparison products. Texture
configuration adds `texture_base` and a separate `texture_scratch` directory.

Depth specifications contain `source_dense`, `max_resolution` (960 or 1280),
`threads`, and isolated `cache`. An explicit `fusion_roi` recovery adds
`depth_source_cache`: previously completed native depth maps are verified
against solved cameras, copied, and masked only outside the same whole-project
XY domain. Every retained depth value is unchanged. Original maps stay intact;
after native fusion all source and derived hashes must still match. This
recovery is recorded separately from the failed full-domain attempt.

## Validation that addresses visible quality

Use the same fixed orthophoto windows, source-flight renders, and ten unused
flight frames across candidates. Never fit image shifts to improve the score.

`heldout_frames` chooses unused frames by a frozen temporal-neighbor rule,
extracts and rectifies them with the existing camera, and localizes only their
new poses against frozen 3D tracks. These frames did not contribute to the
surface or its texture. Their PnP poses are conditional on the existing sparse
reconstruction; they are not independent surveyed geographic truth.

```sh
python -m scene_recon.region.surface_frame_review --spec heldout-products.json --output REVIEW
python -m scene_recon.region.rendered_appearance --frames REVIEW/heldout-review --output appearance.json
```

The appearance check scores actual textured renders on a fixed 32-pixel grid at
512 x 288. Source-only texture/border eligibility is fixed. It reports source
eligible patches, coverage for each product, paired correlation gains, losses,
and results by frame. Missing coverage is counted, even when the common-patch
score improves. Pure surface-warp correlation cannot validate a texture-only
change, because its geometry and images are identical.

Surface/SCAN residuals and photo-consistency checks remain useful secondary
measurements. SCAN is not independent survey truth. Reference-ortho alignment
must report missing evidence when feature fits fail. It must not substitute
training residuals or point count for visible quality and coverage.

## Resources, durability and review

Run one heavy native job at a time. Containers have explicit RAM/CPU limits,
no swap, and read-only original datasets; resource failures remain failures.
The 960-pixel full-domain fusion exhausted a 40 GiB container. The recorded
48 GiB whole-project-domain retry completed; it did not lower depth resolution.
Never silently retry lower quality, alter calibration or remove weak areas.

Regenerable depth/texture caches use NVMe. Source snapshots, camera proofs,
receipts and deliverables use persistent EBS. The completed native 960-pixel
fused scene also has a checksum-verified EBS copy. Maintain at least 35 GiB EBS
headroom for these experiments. Preserve every accepted output independently.

The review wrapper discovers explicitly labeled experimental variants from the
site task manifest. Import with `scripts/webodm-import-experiment.py` inside
WebODM using `REVIEW_IMPORT_SPEC`; never replace an accepted task. The reused
640-pixel input point cloud must remain labeled as such. It does not become a
new or refined cloud merely because its surface or texture was improved.

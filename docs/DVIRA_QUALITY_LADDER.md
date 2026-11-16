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
   separate two-million-face surface against the matched 640-pixel control.
   Do not combine a depth change with a face-budget change when attributing gains. Increasing point count alone does not establish a gain.
3. **Texture sources:** keep the existing refined graph-cut surface fixed and
   reweight the native eligible face/view costs by relative projected
   resolution and local, contrast-normalized image sharpness. Use texrecon's
   existing SPT 0.2 external-cost interface; do not patch the native engine.

The texture policy retains every physically valid native pair and its original
visibility/angular preference. It uniformly excludes behind-camera projections
and projections outside the image (with a one-original-pixel boundary tolerance). Each quality term has a floor and is normalized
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

## First completed detail result

The six-million-face full3D texture completed, but its nadir texture exhausted
the 48 GiB container; no six-million-face ortho is claimed. On ten unused frames
against the pure two-million-face control, coverage was 888 versus 890 eligible
patches (1,262 source-eligible overall). Median paired correlation gain was
-0.01353 across 886 common patches, with 161 improvements and 379 degradations
larger than 0.02. This does not support promoting the larger mesh. The earlier
graph-cut change itself had a much larger positive appearance effect. The
960-pixel depth arm therefore uses the matched two-million-face budget.

The native nadir special case skips frustum/backface culling on near-vertical
triangles. The prepared Dvira costs contained 109,497 behind-camera pairs out
of 305,687,680 entries, all on such triangles (3,642 affected faces). None was
selected by the native control labeling. This is a physical-validity guard,
not an established explanation for the visible defects. The new texture arm
bundles that guard with resolution/sharpness weighting; attribute gains only
after actual delivered-render evaluation. Original costs and geometry remain
unchanged.

## Native-resolution detail check

An overview comparison can hide small-detail changes. Set
`native_detail_crop: true` with the frozen `heldout_poses` manifest and
`frame_output: "detail-review"` to render a fixed 512 x 512 bottom-center crop
at native source-pixel resolution. Every frame uses the same crop rule, fixed
before candidate scoring. Rectification uses the shared solved camera; the
saved raw-frame checksum must match. The virtual camera shifts its principal
point for the crop while preserving its native focal length and pose.

The six-million-face detail check was mixed: 2,370 common patches, median gain
-0.00085, mean +0.01118, 855 improvements versus 834 degradations over 0.02.
Coverage was 2,376 versus 2,372 patches out of 2,560 source-eligible patches.
This supports neither a consistent detail gain nor replacing the smaller
control. These neighboring video frames are correlated; patch counts are not
independent survey samples. Keep per-frame results and actual images visible.

## Completed comparison batch (2026-11-16)

All cases retained the same 1,696 selected images and shared solved camera/poses.
These are experimental post-SfM stages, not changes to the supported regional
recipe. The previous graph-cut 2M plus refinement product remains selectable.

| Change | Evidence on ten unused frames | Decision |
| --- | --- | --- |
| 6M instead of 2M faces | Native-detail median paired ZNCC -0.00085; overview -0.01353. Nadir texturing exhausted 48 GiB, so no completed 6M ortho. | Mixed detail; no promotion. |
| 960 instead of 640 depth, matched 2M faces | Native-detail median +0.00486, mean +0.02736; overview median +0.00583. Coverage essentially unchanged; one flight regressed. | Modest candidate improvement, not parity with other sites. |
| Resolution/sharpness texture weighting | Native-detail median -0.00004; overview -0.00023. Exact exported-ortho patches median +0.00017, mean -0.02163. | No consistent gain; no promotion. |
| Ortho from the completed full 3D texture | More missing coverage around vegetation/field edges; exact-ortho median -0.00318. | Reject for this dataset. |

The exported-ortho check samples 150 source-eligible 17 x 17 patches from the
same native-detail frames. Each source pixel is intersected with one fixed
surface and sampled in bounded GeoTIFF windows: no image alignment, flat-plane
approximation or candidate-specific surface fit. There are 138 common patches
for texture weighting and 133 for the full-3D ortho. These correlated samples
are appearance evidence, not independent accuracy measurements.

Native texture atlas packing is not bitwise repeatable. Repeating unchanged
controls produced small mixed appearance changes; tiny scores alone are not
grounds to change the recipe. Preserve repeatability images and per-frame
results alongside candidate comparisons.

## Confidence subset follow-up

The fused 960 scene contains 109,380,174 points; 51,990,262 have exactly two
supporting depth-map observations. The isolated follow-up uses the pinned native
`DensifyPointCloud --export-number-views -3` early-return export, retaining
57,389,912 points with at least three observations. It recomputes no depth,
changes no cameras and applies no hand-selected spatial exclusions. Supporting
observations are not necessarily distinct flights.

`scene_recon.region.confidence_subset` records parent/camera identities, validates
the retained support counts and expected total, and refuses changed completed
inputs. Its downstream graph-cut and texture settings match the two-view 960
control. Assess both visible coverage and actual rendered appearance before
accepting the stronger support threshold. The full parent MVS scene is preserved
on EBS, so the subset can be regenerated if its NVMe cache is lost.

The three-view candidate completed its 2M mesh, textures, ortho and viewer
import. Against the ordinary two-view-minimum 960 control, unused-frame
overview median paired ZNCC was -0.00246 (205 gains / 261 losses over 0.02);
native-detail median was -0.00235, mean -0.02265 (726 gains / 863 losses).
Detail coverage was 2,372 patches for both, with 2,368 common patches. Fixed
ortho windows still show torn vegetation textures. Do not promote the filter.

A direct comparison of ordinary 960 depth against the previous **refined** good
surface also used matching saved native-detail plans and source-image hashes.
Median paired gain was +0.00812, mean +0.03765, with 1,017 gains / 720 losses
over 0.02 across 2,367 common patches. Coverage was 2,372 versus 2,380. This is a
modest, mixed candidate gain; it does not resolve distorted tree crowns.

The additional exported-ortho diagnostic sampled all three final rasters through
the previous good surface: ordinary 960 median +0.00121 versus that control;
three-view median -0.00804 versus ordinary 960. All covered 138 patches. These
samples are conditioned on the previous surface and cannot independently judge
which candidate height is correct. Keep candidate-own-surface 3D render checks
separate. None of these results establishes parity with Eitan or Bislah.

## Browser verification

WebODM mounts map task groups progressively. The wrapper waits for all listed
ortho groups before changing layers, and includes the current task IDs in its
map cache key so importing a candidate cannot silently reuse an obsolete map.
Browser checks cover ortho/mesh loading, exactly the selected reconstruction
plus reference ortho, and opacity changes affecting only the reconstruction.

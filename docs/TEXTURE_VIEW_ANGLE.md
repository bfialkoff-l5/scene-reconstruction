# Configurable full3D texture viewing angle

The pinned ODM engine builds OpenDroneMap/mvs-texturing at
`c5a4d0c9a434553533c6e39d426e349fcfa5f48d`. In
`libs/tex/calculate_data_costs.cpp` it rejects face/view pairs above 75 degrees
from the face normal for full3D texturing; nadir mode uses 90 degrees and also
has other visibility/quality differences. The upstream source does not explain
why the full3D constant is exactly 75. It is an eligibility rule, not a direct
measurement of usable image detail or a SCAN constraint.

The Dvira last-two-frame audit identified actual texture-stage coverage loss:
all 192 sampled missing-face observations had whole-triangle photographic
coverage but no view below 75 degrees; every sample had a view below 90.
Existing nadir textures recover most of this coverage but are blurrier.

`docker/texture-angle/max-view-angle.patch` exposes `--max_view_angle` for the
full3D pass, retains the default 75, validates a finite value in (0,90], and
leaves native backface/occlusion, GMI, photometric rejection and seam processing
unchanged. Nadir mode retains its original behavior. This is an isolated native
image, not a runtime overlay or a change to the supported regional default.

```sh
python3 scripts/build-texture-angle.py --cache /PATH/TO/BULK/texture-angle \
  --output /PATH/TO/PERSISTENT/build-receipt
```

The builder verifies exact source-archive checksums and applies the tracked patch
with zero fuzz. Dependency revisions, builder package versions, binary checksum
and resulting image ID are recorded. Builder package repositories may change;
retain the resulting image for exact runtime reproduction. Only the rebuilt
texture binary and its build provenance are copied into the pinned runtime.
All other reconstruction executables remain from the base image.

Run `scripts/test-texture-angle.py` inside that image. Its synthetic native scene
requires default/explicit75 selection costs to be identical, recovers known
grazing faces at 85, continues rejecting occluded/back-facing faces, and rejects
invalid parameter values.

`scene_recon.region.texture_angle --spec SPEC --output CASE` runs a recorded
full3D texture command on a frozen surface. Specifications contain `base`
(completed surface product directory), `scratch`, `max_view_angle`, and the
expected `binary_sha256`. Receipts guard the source mesh, NVM, solved camera,
binary and Python execution source, and verify completed outputs on resume.
Native candidate costs and labels are retained for attribution.

Use a matched 75/85 comparison from the same rebuilt binary before attributing
changes to the angle. Compare actual rendered coverage, common-visible detail,
and quality of newly covered pixels against held-out source images. Increasing
coverage alone is insufficient. Orthophotos use the separate nadir pass, so this
full3D change specifically addresses mesh/source-frame render coverage.

The appearance report includes `newly_covered` and `lost_coverage` patch counts
and their source-image correlation, alongside the unchanged common-visible
paired scores. Per-product source correlation is also retained for all covered
patches. These scores use each product's visible pixels; they are descriptive
quality checks, not a replacement for paired comparisons or independent survey
accuracy. The reporting extension was checked against the saved current-best
comparison: prior coverage, per-frame and paired measurements remain identical.

The initial Dvira experiment uses the same 1,696-frame refined graph-cut 2M
surface, cameras and calibration, with original assets mounted read-only. It
does not rerun SfM, depth, geometry or SCAN. Bulk texture/array caches use NVMe;
source/build receipts, test images and any delivered candidate use EBS. Its
explicit storage reserve is 30 GiB; the prior quality-ladder reserve remains
unchanged. Accepted outputs are preserved and no global recipe is promoted
without the completed comparison evidence.

## Completed Dvira comparison, 2026-11-17

The controlled 75/85 run completed on the frozen refined graph-cut surface.
Accepted-view faces increased from 1,238,121 to 1,787,604 out of 1,817,337;
unseen faces decreased from 579,216 to 29,733. The matched rebuilt75 control
reproduces the original observed-face population; tiny numerical differences
in individual costs make the matched rebuilt-binary comparison necessary.

On ten unused frames, overview coverage rose 887→1,087 patches and native-detail
coverage 2,380→2,528. No previously covered patches were lost in those samples.
Common-detail median paired ZNCC gain was +0.00116 against the matched75 control
and +0.00035 against the original good product: little change to existing detail.
The 148 newly covered detail patches had median correlation 0.470 (7 nonpositive);
the 200 new overview patches had median 0.770 (6 nonpositive). These nearby video
frames are correlated and poses depend on frozen SfM, not surveyed truth.

The two user-identified flight5 crops improved rendered coverage from80.87%→100%
and63.85%→89.84%. Large field holes are recovered; some new texture is visibly
soft/stretched and a far-field geometry gap remains. This establishes a texture
coverage improvement, not a complete fix for Dvira geometry or ortho alignment.

The review variant `textureangle85` is labeled mesh-only/same-ortho. Full-resolution
candidate OBJ/MTL/textures, exact compiled binary, small source archives, camera
and model proofs, source snapshots and review images are on EBS. Large native
cost matrices, labels and reconstructible array caches use NVMe. Original
accepted tasks and the supported default75 remain preserved. Broader cross-site
validation is required before promoting a new global default.

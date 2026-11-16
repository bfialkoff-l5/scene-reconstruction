# Experimental camera-aware surface reconstruction

This optional route reuses a verified native pre-visibility-filter dense MVS
scene. It does not change the production runner, source cameras or depth maps.
It is not a filter bypass into the existing Poisson/DSM pipeline.

Run `scene_recon.region.surface_reconstruction graphcut|refine --spec SPEC
--output OUTPUT` inside the pinned native image. The specification supplies the
scene, frozen reconstruction JSON, native image-path working folder, minimum
projected point separation, target faces, refinement image level/views and
threads. Saved MVS image paths are relative to their original working folder;
passing the scene file's directory is not sufficient. Inputs are hashed before
and after execution; completed stages verify their source/config/output identity.

The native ReconstructMesh receives an MVS scene containing points and cameras,
not an existing mesh. It performs Delaunay/visibility graph-cut reconstruction.
Native default constant view weights are retained for this first controlled
route; this is not a claim of fully calibrated per-ray uncertainty. RefineMesh
then uses photographic consistency and surface regularization with the same
fixed cameras. Two-scale refinement at level 1 reaches approximately 960-pixel
images for the current 1920-pixel frames. Depth remains the original 640-pixel
native depth; no new depth estimation is hidden in these stages.

Resource orchestration must impose a no-swap memory cap and disk reserve. Dvira
first attempts the whole scene under 40 GiB to avoid partition seams. If that
fails, genuine camera-aware subscene partitioning and seam handling are needed;
`ReconstructMesh --split-max-area` alone is not such partitioning.

`scene_recon.region.surface_products render|evaluate` clones immutable fitted
metadata into an isolated dataset, supplies the SAME refined mesh to the full
3D texture and orthophoto renderers, and preserves source geometry hashes. The
previous filtered cloud is reused only for coordinate/boundary metadata and is
delivered as `input-filtered-cloud.laz`, explicitly not a refined output cloud.
No meshing or depth stage is silently rerun by this product path.

Evaluation compares the actual full 3D surfaces before graph-cut, after graph-cut
and after photographic refinement, plus the accepted terrain-prior control.
Reused development SCAN ray checks, frozen source-photo patches and the original
18 bounded ortho windows remain separate evidence. Sparse landmarks and repeated
SCAN matches are not independent surveyed truth. Count every missing ray/patch,
inspect common and recovered coverage, and report local regressions. Product
acceptance requires actual visible improvement; no automatic promotion follows
from point count, lower reprojection error, or surface smoothness alone.

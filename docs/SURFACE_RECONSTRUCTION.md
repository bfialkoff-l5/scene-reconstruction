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

The shared input surface does not guarantee identical delivered face sets.
Native full-3D and nadir-mode texturing can retain different visible subsets;
record their OBJ face counts alongside the untextured source mesh. Surface-ray
checks measure that source geometry. They do not establish textured coverage,
which must also be inspected in the actual ortho and flight-camera renders.

Evaluation compares the actual full 3D surfaces before graph-cut, after graph-cut
and after photographic refinement, plus the accepted terrain-prior control.
Reused development SCAN ray checks, frozen source-photo patches and the original
18 bounded ortho windows remain separate evidence. Sparse landmarks and repeated
SCAN matches are not independent surveyed truth. Count every missing ray/patch,
inspect common and recovered coverage, and report local regressions. Product
acceptance requires actual visible improvement; no automatic promotion follows
from point count, lower reprojection error, or surface smoothness alone.

For the pre-carving scene, distant observations may extend far outside the
existing project. `surface_aoi` derives the entire project's XY envelope from
its input filtered cloud and adds40m context. It applies no Z bound/correction
and does not select individual review regions. Finished graph-cut and refined
meshes are cropped consistently before texturing and ortho rendering. The
original global meshes are preserved. This keeps far-field geometry from
creating multi-gigapixel orthos. The crop is after photographic refinement in
the current run; its global refinement is allowed to finish uninterrupted.

`surface_camera_check` independently exports both native surface scenes and
compares all calibrated camera centers/rotations with frozen rectified SfM.
The pinned MLP exporter prints poses to6significant digits; calibration/viewport
fields in this exporter are malformed and must not be treated as valid camera
measurements. Only extrinsics are checked through MLP. Intrinsic input files
remain frozen and native refinement changes mesh vertices, not camera models.

Optional `surface_frame_review` uses the existing certified EGL renderer at
512x288 output. Frame identities are frozen before final results: within each
flight, choose the frame with the greatest frozen-photo-sample support and a
stable SHA256 tie-break. Source rectified photographs are compared with the
previous expanded, accepted and candidate textured meshes. Each product uses
its own fitted camera; previous/candidate cameras are identical. No telemetry
pose substitution, image alignment or warp is applied. All source photographs
were used in fitting, so these are diagnostic views, not independent accuracy.

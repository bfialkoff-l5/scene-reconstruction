# Product-based reconstruction validation

Sparse reprojection and free-height SCAN bearing residuals are diagnostics. They
do not measure the surface intersection in the viewing direction and cannot
alone decide whether an orthophoto improved.

## Reproducible evaluation

1. Preserve the initial native products, shared camera, control identities,
   original automatic region boundary and exact native engine/source.
2. Render fast-versus-fast products from frozen geometry. Keep the existing dense
   result as context, not an equivalent fast control. A camera change requires
   its own freshly rectified source pixels.
3. Use `scripts/review-ortho-products.py` with recorded geographic windows.
   Inspect metadata first; display at most 512 pixels per crop. Reference-scale
   feature displacement diagnostics are never applied as a fitted correction.
   Report failed matches; do not loosen thresholds until a score appears.
4. Run `python -m scene_recon.region.surface_check --manifest INPUT --output JSON`
   in the pinned native runtime. The input names immutable control, geometry,
   transform and mesh paths. Use the actual 2.5D mesh that generated each ortho,
   rather than confusing it with the separate full 3D mesh.
5. Intersect the raw calibrated held-out image bearing with the nearest positive
   mesh surface and compare the hit in full reference-map XY. No SCAN height is
   used. Report along-view and cross-view components, raw-pixel round trips,
   missed intersections, paired populations, flight strata and spatial-block
   uncertainty. This tests camera-plus-surface consistency, not surveyed truth.
6. Assess seams, stretching and coverage in the same windows. A good median with
   worse flight strata, lost surface hits or unstable tail errors is not general
   improvement. Reserve fresh evaluation blocks before production promotion.

## Isolated boundary experiment

Native automatic boundaries are a buffered convex hull of camera centers. Their
buffer is normally computed from GSD and affects point filtering before meshing.
Final cropping is a separate mechanism: the default crop is derived from the
point cloud (sparse for fast ortho, dense for dense products). When that crop is
disabled, the automatic boundary can instead become the final cutline. Changing
poses/calibration or cloud density can therefore change delivered coverage even
when flight/frame selection remains fixed.

`scripts/run-scan-fast.py --preserve-initial-boundary` reads the initial native
boundary from the supplied baseline run. In projected coordinates it computes
the maximum distance of that polygon's vertices outside the current GPS-valid
camera hull, rounds upward and adds one metre for numerical discretization. It
verifies containment with the actual native OGR buffer and increases the margin
if curve approximation requires it.
The supported native `--auto-boundary-distance` option then makes the buffered
current hull contain the initial automatic region. The derived value is not a
site-specific hand setting. Source hash, polygon vertices, buffer and policy are
recorded in `initial-region-boundary.json`.

This preserves the initial region during point filtering, not final raster
coverage or an exact fixed polygon: exterior area can grow, the later cloud crop
can still remove imagery, and apparent coverage can include poor surface.
Keep standard point filtering, resource limits and image/geometry checks.
Inspect newly exposed geometry and evaluate only common initial territory when
comparing quality. An initially inadequate boundary still needs a future
terrain/view-footprint policy; this option does not solve that problem.

The standard regional recipe is unchanged. Compare the policy with native
defaults on the same geometry, then validate on other sites before promotion.

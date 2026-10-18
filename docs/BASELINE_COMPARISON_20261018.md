# End-to-end rerun versus the accepted five-flight baseline

Verdict: the reconstruction and dense products are broadly comparable. The new
fast ortho is not yet an equivalent replacement for the accepted fast map.
Its automatic crop removes rendered area and some local texture differs.
Keep the accepted fast map as the preferred reference while assessing those
export differences. No reconstruction or SCAN correction was run for this audit.

The comparison is against the accepted pre-integration five-flight run,
`eitan-consolidated-five-proven-20261018`, and its accepted dense continuation.
Baseline fast MD5 remains `9f6de55be15a2046fef3e4735d5d22d5`; dense MD5 remains
`301576b2f261de4aca168bae1fee2f12`. The originals were read, never altered.

## What reproduced

- All 1,588 selected frame identities and PNG hashes match. Both solves register
  1,586 images and have exactly the same main-component membership: 1,578 views,
  plus the small eight-view component.
- Horizontal camera disagreement: median 0.087 m, p90 0.299 m, maximum 3.134 m.
  Vertical absolute disagreement: median 0.047 m, p90 0.202 m. The outlier is
  in the main component, not explained away by the secondary component.
- Diagnostic whole-scene camera-centre similarity: scale 0.999999462,
  rotation 0.002775 degrees. No transform was applied. These are relative
  agreement measurements, not independent geographic accuracy.
- Shared focal length changed 0.00459%; principal point moved -0.48/+1.64 raw
  pixels. Camera-coordinate rays at 117 interior image positions differ by
  about 0.045 degrees; pose and intrinsic changes can compensate each other.
- Both dense products used the same policy. All 1,581 new depth maps are
  640x360; the new solve's four geometry exports remain unchanged through
  product generation.

## Coverage: measure alpha validity, not raster bounding boxes

1 m world-grid nearest samples were read in bounded native alpha windows,
never as full-resolution RGB raster arrays. Alpha validity means a rendered,
nontransparent pixel; it does not certify photographic detail or triangulation.
Areas below are approximate at this grid spacing.

| Product | Earlier valid area | New valid area | Earlier area retained | Lost / gained |
|---|---:|---:|---:|---:|
| Fast | 68.857 ha | 66.778 ha | 88.76% | 7.738 / 5.659 ha |
| Dense | 96.794 ha | 97.568 ha | 97.98% | 1.951 / 2.724 ha |

The new dense outline contains 99.89% of the old fast outline. The new dense
outline also retains all of the old dense outline more than 50 m inside its
boundary. This is an outline-area measurement; it is not a new support guarantee.
The analogous fast interior retains 94.85% at a 50 m inset: its change should
not be dismissed as a few pixels at the edge.

**The saved new fast `odm_orthophoto.original.tif`, before automatic cropping,
contains every old-valid sample in the 1 m test grid. All 77,380 m2 lost from the
cropped fast output are present in that existing pre-crop raster.** The measured
coverage loss is attributable to the automatic crop, rather than absent selected
frames or absent rendered mesh. Restoring a consistent footprint can be an
export-only change; no new sparse or dense reconstruction is necessary for that.
This audit did not create a replacement export.

Two inspected changed-boundary locations were already heavily stretched fringe
imagery in the baseline. They do not establish that every lost area was poor.
All five historical problem-window patches remain alpha-valid in both old and
new products.

## Local image alignment and texture

35 fixed 16 m locations per product: a regular grid in the old fast footprint
plus all five historical problem windows. Each patch was only 320x320 pixels on
a common 5 cm grid. Small RGB arrays were discarded between patches. The regular
grid was frozen before inspecting new texture. Robust SIFT/affine comparison
requires >=12 mutual ratio/inlier matches, >=50% inliers and >=5% image hull.
Local transforms are diagnostics only; no output image or geometry was corrected.

| Product | Reliably matched sites | Median / p90 local feature displacement |
|---|---:|---:|
| Fast | 22 / 35 | 0.54 / 1.08 m |
| Dense | 20 / 35 | 0.29 / 0.76 m |

The remainder are inconclusive because of transparency or insufficient reliable
feature geometry; they are not treated as passing. Local image displacement is
not the same measurement as camera-centre displacement. Alternate source-image
seams, vegetation, surface-height and meshing changes can alter raster features.

An additional native-pixel check avoided comparison-warp interpolation bias:
320x320 native windows, averaged Sobel gradient energy after Gaussian sigma
0/1/2 pixels. At sigma=1, new/old median energy ratio is 0.957 over 31 usable fast
sites and 0.998 over 35 dense sites. This is a texture proxy, not a percentage
change in perceptual sharpness or resolution. In fast problem window 2 the ratio
is 0.756 and the inspected crop is visibly softer; some other windows have more
texture energy. There is no uniform dense-detail regression in this sample.

The six inspected weak/worst pairs were selected from predefined problem sites
and largest measured displacement/detail differences. The sheets contain small
crops, not whole-map views:

- [Weak/worst comparisons: old left, new right in each pair](diagnostics/20261018-baseline-comparison/worst-and-weak-comparisons.png)
- [Changed coverage: four products at two fixed locations](diagnostics/20261018-baseline-comparison/coverage-loss-comparisons.png)

## Dense surface consistency

Every point in each LAZ was streamed into the same global 4 m cells, without
interpolation or fitted alignment. Compare the exact cell-mean Z only where both
clouds have >=100 points. Across 37,899 shared cells, median absolute difference
is 0.195 m, p90 0.726 m, and 97.12% are below 1 m. There are local outliers up to
6.07 m. Cells can mix canopy and terrain, and changes in point visibility/density
also affect means. These numbers do not establish surveyed height accuracy or
point-for-point equivalence. An initial every-100th-point median check is retained
in the evidence, but the all-point statistics avoid its decimation noise.

## Consequence

The earlier accepted reconstruction remains the control for future SCAN work.
The end-to-end path has reproduced the camera network and comparable dense
geometry, while fast output cropping and local appearance remain separate
stability issues. A camera-only comparison was insufficient to certify the map.
Do not label this rerun a pixel-identical reproduction or a demonstrated quality
improvement, and do not silently replace the preferred accepted fast ortho.

Full measurements and method limitations are in
[the evidence directory](diagnostics/20261018-baseline-comparison/measurements.json).
Audit source is under `audits/odm-baseline-comparison-20261018/`.

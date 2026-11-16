# Experimental image-driven height diagnostic

This optional diagnostic leaves cameras, reconstruction, cloud, surfaces and
products unchanged. It requires at least three flights observing a location.
It is conditional on cameras and SfM observations already estimated using all
flights; withholding a flight here means withholding its image scores from
height selection, not claiming that its poses or tracks are new independent data.

Run `python -m scene_recon.region.photo_height_probe prepare` with `--baseline`,
`--geometry`, `--rectified`, `--mesh`, `--transform`, `--terrain`, `--windows`,
`--images`, `--crs` and a separate `--output`. The `probe` stage needs only that
`--output`. Use the pinned native image with inputs read-only and a writable
output directory. Preparation freezes SHA-ranked locations in 40m cells (up to
200), plus up to20 eligible points in each of the six archived review windows.
All locations must have at least three eligible flights. One view per flight is
chosen geometrically by elevation, with the highest-elevation view as reference.
Missing multi-flight track coverage is reported, not silently filled or extrapolated.

At each point, intersect the reference ray with the preserved actual mesh. Sweep
local planes with the coarse DTM slope through vertical offsets -20..+20m in .5m
steps, conservatively restricting heights to DTM-15..DTM+35m. The DTM's absolute
datum and canopy relevance remain unverified. Warps preserve every reference
pixel ray and use the native undistorted perspective geometry; no lateral image
alignment or camera fitting occurs. Compare17x17 original source patches using
normalized correlation. Raster reads are bounded to512px; full images are never
loaded for scoring. Image hashes and rejected/missing cases are retained.

For every nonreference flight, fit the height using the other target flights,
then measure that withheld flight at the chosen height. Training gates require
correlation>=.3, an interior peak, margin>=.05 over alternatives at least2m away,
and a connected peak basin no wider than4m. Withheld data never select the
training height or determine training acceptance. Independently unambiguous
withheld optima are compared with the selected height, using a2m agreement bound.
Compare held-out scores against both the zero-offset terrain-slope plane and
exact289-ray native-mesh reprojections. Report native visibility discrepancies;
they can indicate occlusion or erroneous geometry, not necessarily pose error.

No confidence threshold or location may be tuned using the withheld results in
this run. Inspect all-point, per-flight and per-window results and retain missing
validation cases. A negative or ambiguous photo result does not establish a
calibration fault: repeating texture, nonplanarity, occlusion, photometric changes
and insufficient baseline can also prevent a useful height measurement. Success
at selected feature tracks does not prove dense recovery in untracked fields.

Before Dvira scoring, batch acceptance is recorded separately in the experiment's
`protocol.json`. Any surface optimization and dense rendering are separate steps,
conditional on sufficient, geographically relevant withheld-flight support.

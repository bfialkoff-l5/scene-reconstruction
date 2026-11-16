# Reconstruction-guided keyframe probe (experimental)

This optional diagnostic searches original frames after a first reconstruction.
It does not replace the supported regional recipe, change accepted outputs, or
interpret projected footprints as reconstructed terrain.

The same algorithm supports one or N flights. It samples the union of the frozen selection
AOI and optional current mesh footprint on a 40 m grid; three-flight sparse track density supplies extra priority to
weak cells. In a single flight this density is zero everywhere and the grid is
weighted uniformly. Candidate terrain height comes from vertical intersections with the current mesh,
falling back to the median of five nearby SfM landmarks, for retrieval only. This
union matters: a historical selection AOI can have holes inside a later surface. No reference orthophoto, hand-selected window or
land-cover label affects selection. Occlusion is not modeled in retrieval.

Every quality-eligible cached raw frame is projected with the frozen shared
Brown camera, using interpolated solved-minus-telemetry trajectory corrections.
Existing selected frames are excluded. Viewing rays within 2 degrees of an
existing visible ray from the same flight add no gain. Missing-flight views
receive higher gain. Greedy selection discounts already-covered targets, limits
the batch to 24 frames, and suppresses same-flight proposals closer than 2 seconds
or 5 m. At most 200 ranked proposals per flight enter this bounded greedy stage;
this is a shortlist heuristic, not an exhaustive optimum.

New images use the same native DSPSIFT/high extraction and native FLANN + robust
pair verification as existing features. Anchors are retrieved from multiple
flights plus temporal neighbors. Unambiguous feature-to-existing-landmark links
supply frozen-camera PnP; one third of landmarks, selected by a stable hash, are
excluded from pose fitting. Acceptance requires at least 30 training inliers,
6 of 16 image bins, anchor support from at least two flights (one for a single-flight input), and held-out
median/p90 reprojection no worse than 4/8 original-image pixels. A one-flight input cannot claim cross-flight validation. Native pair geometry sees all matches; only pose
fitting excludes hashed landmarks. All poses/landmarks still derive from the
previous all-flight map, so this is conditional localization, not independent
accuracy validation.

The plan, source/index identities, extracted image hashes, explicit pairs,
native match arrays and localization result are saved separately. A completed
plan or verification is reused only when its input/source identity matches.
Interrupted feature extraction can resume into the same experiment. Reconstruction
and dense stages remain a separate decision after assessing *verified local*
viewing-angle and track-support gains. A successful global camera localization
alone does not establish a useful observation in a weak terrain cell.

Example (inside the pinned native runtime):

```bash
python -m scene_recon.region.keyframe_probe plan \
  --run /runs/region-baseline --baseline /runs/preserved-native-map \
  --reconstruction /runs/current-good/reconstruction.json \
  --transform /runs/current-good/deliverables/transform.json \
  --mesh /runs/current-good/odm_meshing/odm_25dmesh.ply \
  --output /experiments/keyframes
python -m scene_recon.region.keyframe_probe verify --output /experiments/keyframes
```

Original video/telemetry hashes are inherited from the quality index manifest;
the original videos are not rehashed during the plan stage. Their contents must
remain immutable. Extraction records the new PNG hashes.

## Dvira development result, 2026-11-16

The full-surface search considered 79,259 indexed raw frames from five flights,
865 target cells and a 24-frame candidate batch. Nine passed the frozen pose
screen. They supplied 2,187 verified observations of old landmarks, including
198 distinct landmarks observed with at least 2 degrees of new same-flight ray
angle and 58 observations adding a third flight to an existing track. These are
conditional geometric gains; no reconstructed surface improvement was measured.

An earlier AOI-only pass missed holes in the historical AOI, motivating the
current-mesh union. The final batch still did not directly target two of six
archived review windows. Global greedy gain can starve a small deficient area;
a follow-up algorithm should reserve candidate slots per deficient spatial
block and verify candidate-to-candidate new tracks, rather than infer missing
raw evidence from failed localization into an old map. No dense run followed
this diagnostic and no accepted reconstruction was modified.

Exact sources, manifests, native match arrays, image hashes and local evidence
are preserved under the persistent workspace's
`scan-improvements-20261116/dvira-keyframe-refinement-surface/`. The static
review is served at `/static/review/experiments/dvira-keyframe-refinement/`.

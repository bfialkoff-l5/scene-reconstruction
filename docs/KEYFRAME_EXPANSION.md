# Experimental reconstruction-guided keyframe expansion

This optional workflow preserves a solved regional map and tests a complete
local candidate catalogue before selecting an augmentation. It does not change
the production runner or accepted reconstruction directories.

Inputs are explicit paths in a JSON specification: the per-cell raw-frame
catalogue, original selection/index manifest, current shared-camera geometry,
current fitted native dataset and the preserved native feature graph. The
product specification additionally names existing SCAN controls, landmark
anchors, transform, initial boundary and review manifest. The same operations
accept one or multiple flights; camera localization does not require crossing
flights. Calibration remains the single fixed refined camera from the current
best reconstruction throughout this experiment.

Stages:

1. `keyframe_expansion prepare` extracts the entire local shortlist and
   quality-selected half-second bridges to established source-time neighbors.
   Proposals have no global frame budget. Exact native source-frame identity and
   PNG hashes are recorded. Solved-minus-telemetry corrections retrieve targets;
   raw telemetry is never labeled pose truth.
2. `match` uses native DSPSIFT/high, FLANN and robust pair geometry. Explicit
   old/new and new/new pairs are checkpointed in 256-pair chunks. Existing
   features and old pair matches are never recomputed or crowded out by a new
   GPS-neighbor ranking.
3. `build_tracks` preserves every original fitted observation and landmark ID.
   Compatible new tracklets can attach to one established landmark; a merge
   joining two different established landmarks or conflicting features from
   one image is rejected.
4. `grow` starts at the current fitted geometry. It localizes candidates using
   two-thirds of landmark IDs selected by a stable hash and tests the remaining
   third before pose-only refinement. Gates: 30 training inliers, 10 held-out
   correspondences, median held-out error at most 4 original pixels, at least
   60% held-out support within 8 pixels, six occupied 4x4 image bins, and a
   50 m sanity bound relative to retrieval. These are pose failure screens, not
   surface improvement metrics. Native robust triangulation adds new points,
   allowing more candidates to localize in subsequent passes. Established
   poses and the shared camera stay fixed until the final joint solve.
5. `select` examines actual positive-depth observations within 4 pixels. It
   retrieves their weak cells and actual new viewing directions or newly
   triangulated points, then fills up to three available new view families per
   cell without a global frame cap. Five-degree bins approximate directional
   grouping; a two-degree same-flight novelty check prevents adjacent-ray
   duplicates from claiming new geometry. Scores reward verified track support;
   low-texture cells retain their scarce verified evidence. Additional cameras
   are kept only to close the selected frames' landmark support. The original
   map and fitted observations are preserved for the initial joint solve.
6. `keyframe_expansion_products exports` creates consistent native metadata,
   geocoordinate/ENU round trips, rectified geometry, NVM and sparse PLY.
   Existing rectified pixels are reused only after an exact rectified-camera
   comparison. Only new pixels are rectified using the native implementation.
7. `bundle` uses the existing robust joint photographic + SCAN XY solve and
   weak terrain Z priors. SCAN altitude is unused. Existing verified anchor
   coordinates/observations are unchanged; their input geometry identity is
   explicitly rebound to the augmented dataset. No per-flight calibration or
   manual spatial correction is introduced.
8. `fast`, `dense` and `evaluate` produce a new fast ortho, bounded 640-pixel
   native dense cloud/mesh/ortho and portable products. They use existing
   native adapters and faithful fitted-graph export; no RefineMesh or runtime
   overlay. The dense result is compared with the actual current-best dense
   surface using reused development SCAN holdouts and bounded ortho previews.

Dvira's initial catalogue contains 1,627 locally retrieved views. Searching
bridges for the complete catalogue adds 668 proposals, yielding 2,295 frames
and 92,323 explicit pair tests (43,330 new/new). Those are verification counts;
selected additions are reported only after growth and measured contribution.
The prior 670-view/226-bridge sizing case was not an acceptance decision.

Native tests cover established-landmark and feature conflicts, stable track
identity and a camera recovery chain: a first candidate triangulates 24 hidden
landmarks, enabling a second camera that initially lacked enough map support.

All evidence remains conditional on the current map, calibration, candidate
retrieval and source imagery. A missing candidate supply is not proof that the
raw videos contain no photographs of a region. Direction bins are a retrieval
and selection approximation, not a depth covariance estimate. More verified
tracks/cameras alone never establish a better reconstructed surface. Review
common coverage and newly recovered areas separately; do not silently promote
an experiment to the accepted viewer.

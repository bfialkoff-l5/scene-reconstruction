# Global BA observation-membership defect — 2026-10-16

## Finding

The first full cold run's global calibration failures were caused by an observation-adapter defect. They do **not** establish that global calibration is intrinsically unidentifiable or that telemetry alone forced the observed collapse.

Native `remove_outliers` deletes offending `(shot, landmark)` observations from `reconstruction.map`, while leaving the original FIT `TracksManager` unchanged. Native BA uses `shot.GetLandmarkObservations()`. The original global adapter instead added every original FIT-track link for each reconstructed landmark. JSON flattening also lost native observation membership: `io.point_to_json` saves only coordinates and color.

Consequently, native-rejected putative correspondences re-entered the global objective. Exact native membership was not preserved in the first run's JSON/tracks artifacts and cannot be recovered exactly from those files.

## Quantitative evidence

Read-only evaluation of the safely retained native model reconstructed the adapter's projection-only Ceres SoftLOne(a=2) objective:

- Measured projection cost: **263,437,462,012,720.88**.
- Ceres printed initial total cost: **2.634375e14**, matching to its printed precision.
- Four FIT observations above 1e12 raw pixels contributed approximately **98.6%** of that cost.
- Twenty-nine observations above 1e6 pixels contributed approximately **99.99997%**.
- At least **46,002** links exceeded native's final fixed outlier threshold, 0.006 normalized units = **11.52 raw pixels** at the 1920-pixel maximum dimension. This is a lower bound on inactive native FIT links, not an exact reconstruction of the historical active graph.
- Population: 4,872,948 candidate FIT observations on 836,840 reconstructed landmarks in 2,146 registered shots.

The fixed-camera global candidate reduced this huge objective but moved cameras by a median 32.15 m and worsened ordinary SCREEN residuals. Camera-release candidates then diverged into implausible calibration. The acceptance gates correctly rejected them and preserved the valid native/lab model.

The diagnostic script performs no fitting or image loading and writes no run files: `audit_global_objective.py`. Its numerical result is `20261016-global-objective-audit.json`.

## Objective differences and interpretation

The custom global BA deliberately retains its existing one-raw-pixel observation scale and SoftLOne(a=2) loss. Native BA uses each accepted observation's feature scale. Those objectives are not identical even after membership is corrected. No observation weights, calibration acceptance thresholds, camera priors, or physical gates were tuned during this fix. The enormous starting objective is nevertheless explained directly by the reintroduced image-observation tails; it is not a hidden prior/gauge cost.

## Implemented correction and proofs

- Capture exact native membership using `Map.to_tracks_manager()` before any JSON flattening.
- Carry this graph through clones and require it for global BA; reject missing/incomplete membership before solving.
- Save accepted graph and cumulative rejected `(shot, feature ID, extractor hash)` evidence with hashes in every checkpoint. Preserve unrelated/new/unregistered candidate tracks separately.
- Restore accepted old observations during growth; do not revive native-rejected FIT links after track-ID remapping.
- Admit valid SCREEN/AUD observations only during final refit, using the existing native fixed outlier threshold and explicit robust cleanup. Final active errors are fitted and have no untouched-audit claim.

An adversarial 1.92e15-pixel FIT edge remains excluded through flattening, checkpoint restoration, global BA and final refit. Initial training contains 317 FIT-only edges; distinct valid SCREEN and AUD edges become eligible only at final refit, producing 319 final training edges. The raw candidate graph still contains all 320 observations for provenance/evaluation.

A small native cold-geometry smoke, final refit, and eight-frame growth integration test all passed after the fix. These tests reuse raw feature/match caches, never historical geometry. Production calibration gates and weights remain unchanged.

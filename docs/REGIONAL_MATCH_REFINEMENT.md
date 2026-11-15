# Regional matching refinement trial

This is a versioned experiment on `region-odm-v1`, not a promoted default.
The initial regional selection, DSPSIFT/high features, FLANN verifier, shared
lab-seeded camera, GPS weighting and native engine remain the proven recipe.
The change is a bounded set of additional cross-flight correspondences selected
after initial geometry is available. No manual geographic patch is applied.

## Algorithm

1. Inventory actual native attempted/verified pairs and selector-proposed pairs.
   Do not assume every selector connection reached matching.
2. Retrieve missing cross-flight proposals. Prioritize sampled reconstructed
   overlap and useful parallax, low existing verified cross-flight degree and
   partner-flight diversity. Cap additions at eight neighbors per image, with
   at most two selector-only proposals per image so weak geometry is not excluded
   merely because few points reconstructed there. One-flight input is a no-op.
3. Match cached native features on those explicit pairs with the existing
   descriptor/epipolar verifier. A proposal is never an accepted correspondence.
4. In the first controlled trial, retain bridges between existing good feature
   tracks. Reject redundant same-track links and conflicting links that would
   assign two different features from the same image to one track. Pair-level
   rollback prevents rejected pairs affecting later decisions. Require the native
   minimum inlier count after filtering. This deliberately defers new-feature
   growth and two-view-only new geometry to a separate ablation.
5. Rebuild native tracks and verify every old match array, every good feature
   observation and every old track's internal membership survives. Track IDs and
   total count may change when duplicate tracks join; counts alone are not quality.
6. Run native sparse reconstruction for unchanged-matching control and augmented
   candidate from the same cached features and seed. Geometry is reconstructed
   anew, not copied from the retrieval solution. Keep other recipe settings fixed.
7. Compare the same SCAN policy/heldout populations and common photographic
   observations; regenerate full products only for a credible improvement.

## Reusable interface

The manifest contains `sites` entries with `site`, `run`, `geometry` and optional
`audit` paths, plus `maximum_new_neighbors`. Site names are labels only.

```bash
sudo python3 scripts/run-pair-refinement.py --manifest MANIFEST --output OUTPUT --stage plan
sudo python3 scripts/run-pair-refinement.py --manifest MANIFEST --output OUTPUT --stage match
sudo python3 scripts/run-pair-refinement.py --manifest MANIFEST --output OUTPUT --stage sparse-control
sudo python3 scripts/run-pair-refinement.py --manifest MANIFEST --output OUTPUT --stage sparse-candidate
sudo python3 scripts/run-pair-refinement.py --manifest MANIFEST --output OUTPUT --stage audit
sudo python3 scripts/run-pair-refinement.py --manifest MANIFEST --output OUTPUT --stage quality-native
```

`--site LABEL` permits a staged checkpoint without changing the manifest/policy.
Inputs/source are mounted read-only; output is separate on persistent storage.
Completed stages check identity/output hashes before reuse. Plan, matching and
sparse stages have 12/24/40 GiB memory limits and a 50 GiB free-space reserve.
Do not run simultaneous stages whose measured/allowed resource use exceeds the
host budget. Plan/match and sparse logs/receipts remain per dataset and stage.

After matching, `scripts/run-crossflight-suite.py --manifest MANIFEST --output
OUTPUT` runs the sparse controls/candidates, common SCAN audits, photographic
comparison, equal-policy SCAN-XY bundle adjustments and final sparse comparisons
sequentially. It checks source identity before every stage, waits for an existing
sparse checkpoint lock, records `suite-status.json`, and stops on failure. The
diagnostic BA budget defaults to 200 iterations for both arms; reaching the cap
does not qualify as convergence. It never promotes or starts dense production.

Common photographic measurements are joined by immutable image/feature index;
candidate errors are not independently filtered to make them look smaller.
Missing reconstructed observations and controls are reported. Map-ray residuals
retain the established control coordinates/splits and use training-only rigid XY
seeds for each geometry. A paired geographic-block bootstrap reports uncertainty
for the primary p90 change. This is still a free-height bearing-line metric,
not full XY/height or surface/orthophoto validation.

## Quality decision

The trial must show a meaningful weak-region improvement, not merely more pairs,
tracks or registered cameras. In response to the user's centimetre-tolerance
clarification, a geographic regression means exceeding both 5% and 0.25 m in a
heldout median/p90 stratum; a few centimetres alone do not reject a candidate.
Image regressions should exceed both 5% and 0.1 raw pixel to trigger rejection.
These are development guardrails, not surveyed accuracy claims. Seek at least
15% and 0.5 m improvement in Dvira heldout p90, assessed on common controls and
reported per flight/ground block, before calling a numerical gain substantial.

Report spatial/capture-block uncertainty, lost observations/coverage, native
components, shared camera stability and local geometry. Holdouts already used
for prior experiments are development data. Before promotion, compare identical
native-grid windows and actual dense surface/seam/coverage behavior against the
preserved products, and reserve fresh final evaluation blocks. More inliers or
lower training residual is not sufficient evidence of a better orthophoto.

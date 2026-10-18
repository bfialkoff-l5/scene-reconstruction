# Regional keyframe consolidation

The regional entry point uses one algorithm for one flight or N flights. All
Eitan inputs still require a single physical Brown camera model. Flight IDs
identify acquisition sequences, not separate calibrations.

## Selection sequence

1. Index and score raw candidates; keep the existing quality-aware per-flight
   distance backbones as proposals.
2. Project proposals onto a fixed regional grid at all declared retrieval-height
   scenarios. Use each camera's raw Brown projection and interior valid domain.
   Qualify non-grazing rays, and estimate weakest-axis ground sampling using a
   finite-difference projection Jacobian.
3. Consolidate regionally, considering low-quality redundant proposals first.
4. Extract only the survivors and build their temporal/cross-flight matching
   pairs. No removed image can remain as an endpoint in the pair manifest.
5. Native matching/sparse reconstruction and the existing bounded deficit-driven
   refinement loop verify and correct this metadata-based selection.

This stage is not a guarantee of useful actual matches or visible ground. It is
not a camera optimization, geometric correction, reference alignment, scan/depth
network integration, or a claim of improved orthophoto quality.

## Removal contract

Constraints are computed separately for each (world cell, retrieval-height
scenario). A proposal is removed only if its survivors retain:

- Up to `target_independent_views` qualified observations, limited to what the
  original candidate pool could actually provide.
- Up to that same count of pairwise angularly separated viewpoints, using
  `minimum_triangulation_angle_deg`. The implemented bounded witness search
  supports targets 2..4 (default 3).
- Up to that same count of fixed world-ray direction groups. Cartesian unit-ray
  bins avoid the azimuth singularity of near-vertical views; default bin size is
  derived from 10 degrees.
- At least one observation in the original best source-sampling band. Bands are
  fixed half-octave steps by default, not a percentage that can compound on rerun.
- An achievable useful ray-angle tier: minimum, half-desired, or desired angle
  (default 2, 5, 10 degrees), capped by what the input pool supplies.
- Connectivity of the surviving potential-overlap graph inside each original
  component. An edge means qualified common grid coverage in a height scenario;
  it does not mean a verified image match. Disconnected components remain explicit.

Context/proposals with no qualified projected cells are conservatively retained
with `unqualified_context`; the selector cannot prove them redundant. Never
silently discard unknown geometry to satisfy a target image count.

There is no per-flight quota, mandatory anchor flight, or hard image-count target.
A wholly redundant flight can contribute zero survivors. Sampling bands, ray
bins and angle tiers are fixed; all attainable requirements are preserved.
Removal repeats to a fixed point to account for changes in graph articulation.
For fixed inputs, order, rerunning and consolidating the survivor set do not
progressively thin the selection. Constraints alone do not make the resulting
set a globally minimum-cardinality set.

## Configuration and outputs

`selection.regional_consolidation` defaults to:

```json
{
  "enabled": true,
  "direction_bin_deg": 10.0,
  "sampling_bin_stops": 0.5,
  "max_cell_observations": 10000000
}
```

Projection buffers are row-blocked. A cell with more than 4,096 candidate views
fails before quadratic angular checks and requires a proposal-spacing or mission
partition replan. Exceeding the declared observation budget
fails before extraction and requires an explicit budget/grid adjustment. There
is no silent random subsampling or truncated coverage. `enabled: false` is an
explicit comparison mode that preserves the proposal pool.

- `selection/backbone-candidates.json`: all original proposal rows.
- `selection/consolidation.json`: version, input hash, settings, prediction-only
  qualification, counts per flight, potential components, and every decision.
- `selection.json`: selected rows, regenerated matching pairs and consolidation
  report; inventory separates backbone candidate counts from selected counts.
  A retention reason is the first blocking preservation constraint, not an
  exhaustive list of every constraint that camera supports.

The stage reports are required, SHA256-checked outputs in the normal run/resume
contract. Changed source/settings invalidate resume rather than mixing recipes.
The CLI accepts the same mission file shape for N=1 and N>1. A single-stream
smoke selects an automatic spatial source window; multi-stream smoke retains its
existing overlapping-window policy.

`scripts/audit-regional-selection.py` can evaluate a saved candidate manifest
without decoding pixels, extracting features, fitting geometry or writing to its
source run. Use `--flight ID` to restrict the pool, and `--check-fixed-point` to
check idempotence. Its output is a selection audit, not a reconstruction result.
The older `scripts/build.sh` remains the legacy single-flight builder; use
`scripts/run-region.sh` for the unified one/N-flight procedure.

## Validation on cached Eitan proposals

The metadata-only audit retained 1,588 of the five-flight pool's 2,149 proposals
(561 removed, 26.1%). Restricting the same cached pool to Eitan 1 retained 416 of
417 proposals. This is the cold-run proposal pool, not the verified historical
380-frame baseline. Both real-data cases passed reapplication to their survivors
with no further removals. Synthetic tests also cover input-order independence,
complementary/unique views, graph connectors and uncached-reference equivalence.
The pinned-runtime regional/product regression suite passed 57 tests.

See `diagnostics/20261018-regional-consolidation.json` for source hashes, effective
settings, per-flight counts and decision summaries. These checks establish
selection behavior only; no new sparse/dense reconstruction or ortho was run,
and no improvement in geographic alignment or image quality is claimed.

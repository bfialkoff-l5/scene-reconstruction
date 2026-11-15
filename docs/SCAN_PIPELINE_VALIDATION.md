# Pipeline quality validation

These changes extend the experimental SCAN workflow, not the supported no-SCAN
`region-odm-v1` recipe. Existing products and `main` remain unchanged until the
development and product checks pass.

## Convergence policy

The default SCAN bundle iteration budget remains 40 for every site and every arm.
The explicit 200-iteration development trial did not converge on Dvira or improve
its heldout scores, so that budget change was not adopted as the default recipe.
Only the native Ceres `CONVERGENCE` termination passes the convergence gate.
An iteration cap, failure, unknown or missing termination leaves a diagnostic
candidate but makes it ineligible for the numerical quality screen. The paired
summary checks both image-only and SCAN convergence, including for legacy runs
whose result JSON did not record structured solver status. Raising the budget
does not change tolerances or imply that every problem will converge.
Full dense continuation enforces this gate before staging a dense dataset; it
checks the native reports for both arms even when an older summary passed.

The site-independent launcher accepts explicit run/audit paths. It uses the
pinned native engine, read-only source/input mounts, a separate output directory,
12 GiB RAM, eight CPUs, no network, and a 50 GiB storage reserve:

```bash
sudo python3 scripts/run-scan-bundle.py \
  --run /absolute/preserved-regional-run \
  --audit /absolute/controls \
  --mode scan-xy --output /absolute/new-candidate
```

Completed results resume only if their recorded inputs and candidate hash match.
A partial solve is not silently reused. Use a new directory after an input or
source change. The default is identical for a one-flight or N-flight regional run;
the launcher has no site-name switch or frame-specific correction.

## Multi-site development suite

The suite manifest lists `site`, `run`, `audit`, and `previous` paired-output
directories for each dataset; `iterations`; and a common `policy` with
`maximum_heldout_median_or_p90_regression_fraction` and
`maximum_image_mean_or_p90_regression_fraction`. Dataset names label evidence,
not algorithm branches. `previous` contains `image-only` and `scan-xy` results.

```bash
sudo python3 scripts/validate-scan-pipeline.py \
  --manifest /absolute/suite-manifest.json --output /absolute/suite-results
```

Both arms run serially on every listed dataset. Validation requires identical
baseline, control/audit hashes, engine and frozen graph against previous results.
It records native convergence, image mean/p90 and both-holdout and **each flight's**
ray median/p90. A pooled improvement cannot hide a flight regression. Missing
convergence fails closed; old nonconverged outputs remain visible as controls.

The initial suite uses Dvira, Eitan and Bislah under the same 200-iteration policy
and 5% no-regression limits. Existing holdouts are development data, not an
untouched final accuracy test. Passing these sparse checks does not promote a
product or prove local ortho/surface quality. A candidate must also pass fixed-grid
surface/seam/coverage evaluation before dense output replaces any accepted result.
The audit's 10% Dvira heldout-improvement target remains an explicit practical
benefit target, separate from reaching convergence or passing no-regression checks.

## Calibration boundary

The current pinned production engine does not expose selective camera-parameter
optimization masks. Historical experimental native overlays are not a supported
dependency. Staged shared-calibration refinement requires a separately versioned
engine extension with capability and held-parameter tests, or an explicitly
different regularized model. This convergence trial holds calibration fixed and
does not claim to test calibration refinement.

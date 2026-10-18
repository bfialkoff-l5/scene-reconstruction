# Executable regional reconstruction

> Historical experimental-engine documentation. For the integrated accepted
> recipe, use [the native procedure](PROVEN_REGION_PIPELINE.md) and
> `profiles/eitan-odm-v1.json`. The older `eitan-region-v1.json` still selects
> the experimental engine described below. New one/N-flight validation is
> recorded separately; these historical results do not certify the new path.

For the current user-accepted result and the precise consolidation status, start
with [Accepted Eitan baseline](ACCEPTED_EITAN_BASELINE.md). Its successful recipe
is preserved, but the public runner has not yet been rewired to that recipe.

The regional workflow supports one or N flights through the same entry point, independently of the older manual single-flight commands. Regional consolidation is implemented on `feat/regional-keyframe-consolidation`. The recipe is defined in [the procedure](REGION_RECONSTRUCTION_PROCEDURE.md); the integration rationale is in [the consolidation plan](REGION_CONSOLIDATION_PLAN.md).

**Execution status, 2026-10-18:** the consolidated selector is validated, but the
regional native SfM adapter has failed a real single-flight baseline comparison
and is not promoted for production or five-flight processing. Its fixed-camera
initialization and later gated calibration are not equivalent to the proven ODM
recipe. Holding all 416 selected image files fixed and restoring stock ODM with
960-pixel DSPSIFT, 64-neighbor matching, the exact historical camera seed and
self-calibration throughout reconstruction restored close camera agreement and
produced a completed fast ortho. See
[the failed control](diagnostics/20261018-single-flight-regression.json) and
[the proven-recipe rerun](diagnostics/20261018-single-flight-proven-recipe.json).
The regional commands below still exercise the experimental native adapter;
they do not yet route reconstruction through the proven ODM recipe. Integrate
that recipe before treating this entry point as an accepted end-to-end procedure.
The new ortho still has weak-area defects and awaits full user review.

The subsequent five-flight proven-recipe check selected 1,588 images and registered
1,586, with 1,578 in one native component. Both historical empty windows acquired
sparse landmarks. It passed 13 of 14 predeclared promotion checks, but median 3D
camera disagreement against the single-flight control after an evaluation-only
similarity was 0.66 m, above the 0.50 m screen. It initially stopped at sparse.
The user then explicitly authorized continuation, clarifying that perfect
preservation is not required. The fast ortho completed on 2026-10-18 at 09:52 UTC,
with the solved reconstruction unchanged. Bounded comparisons show detailed
texture in both previously weak holes and less stretching in the fork, while
the user subsequently downloaded it and reported that it looks really solid.
They authorized dense continuation from this accepted solution. The isolated run
`eitan-consolidated-five-proven-dense-20261018` reuses the same selected frames,
poses, shared camera and rectified images; the source run is mounted read-only.
It uses ODM dense stereo with an explicit 640-pixel maximum depth width and the
existing 1920-pixel texture images, a 40 GiB memory cap, and Poisson meshing at
octree depth 11 without `RefineMesh`. The runner verifies four sparse/rectified
solution hashes before processing, after depth estimation and after products.
Actual completion and deliverable checksums are recorded in that run directory;
launching it does not establish that dense geometry improves the accepted ortho.
The initial stock settings produced measured 960-pixel maps because the native
pyramid rounded up against a 640-pixel minimum. That attempt was stopped before
fusion without an OOM. A recorded stage override explicitly caps depth width at
640, with level 0 and minimum 320; it changes no camera or texture inputs.
The capped run completed at 10:33 UTC without an OOM. It produced a 31,519,911-point
colored cloud, a textured 3D mesh with 1,708,095 visible faces, and a dense-surface
ortho. All four frozen solution hashes remained unchanged; observed peak cgroup
memory was 28.3 GiB. The download mesh removes only 91,338 unreferenced vertices,
preserving visible faces and textures, and includes the UTM transform. Bounded
comparisons do not establish a clear ortho improvement: roads remain coherent,
but some canopy edges are more stretched. Keep the user-accepted fast ortho as the
preferred map pending their dense comparison. See
[dense evidence and download checksums](diagnostics/20261018-five-flight-dense.json).
Camera disagreement is a review flag rather than an absolute-error measurement
or a requirement to freeze the single-flight estimate: additional observations
may legitimately refine poses, calibration and geometry. See the
[five-flight evidence](diagnostics/20261018-five-flight-proven-recipe.json) and
[camera drift plot](diagnostics/20261018-five-flight-camera-drift.png).

The launcher requires Docker and the pinned native engine image. On first use, it builds and numerically proves the small native calibration overlay on the bulk volume. A separately hashed LP64 BLAS bridge forwards three factorization kernels to the image's pinned SciPy OpenBLAS library; kernel, SuiteSparse and paired native numerical proofs gate activation. It supplies the Python environment, mounts raw inputs read-only, freezes the execution source into a content-addressed snapshot, and places generated data on the bulk output volume. It never imports an experimental reconstruction or saved frame list.

```bash
./scripts/run-region.sh --mission docs/profiles/eitan-region-v1.json \
  --run /opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v1
```

A run directory must be new. To continue an interrupted run, repeat the same command with `--resume`. Input content hashes, effective mission, execution source and proven native runtime must match. A failed stage can retry; completed stages are reused only after checking their declared output files and hashes.

When an adapter correction requires a new run identity, `--match-cache-run /path/to/prior-attempt` can validate and reuse only raw feature and verified-match artifacts. The new run recomputes selection and checks exact image bytes, camera, extractor, matching configuration and pair graph before importing those artifacts. Their original producer provenance is retained; this is recorded cache reuse, not a claim that descriptors were computed again. Tracks, poses, calibration and geometry are rebuilt. A mismatch fails explicitly.

```bash
./scripts/run-region.sh status \
  --run /opt/dlami/nvme/eitan_recon/region-runs/eitan-cold-v1
```

Use `--detach` for a Docker job that survives terminal disconnects. Its container name is printed by the launcher; `docker logs -f NAME` follows its output. A stopped detached container must be removed before resuming that run (`docker rm NAME`); its data remains on the bulk volume.

A separate `--smoke` run exercises the same stages on an automatically chosen small overlapping source scope (or a single-stream spatial window for one input stream) and explicitly reduced dense/ortho settings. Its mission fingerprint and products are marked as smoke, so they cannot stand in for full-region certification. `--stop-after sparse` deliberately stops at a recoverable checkpoint for a resume proof.

Sparse initialization screens native two-view seeds for gross relative-attitude or motion-sign contradictions, retries within declared budgets, and explicitly aligns the resulting arbitrary SfM gauge to metric ENU before bundle adjustment. Separate pre/post checks validate metric camera scale, position and orientation against uncertain telemetry; low reprojection error alone cannot certify a world frame.

The stages are raw-content/resource preflight, all-flight quality scoring and initial selection, native explicit-pair sparse reconstruction, staged shared-camera global bundle adjustment, probe dense coverage/support, bounded automatic cross-flight frame refinement, final dense reconstruction, full 3D and 2.5D surfaces, texturing, and common-grid orthos. Proposed growth must pass pose/geometry checks and a measured-coverage guard; rejected proposals leave the previous accepted checkpoint intact.

`report.json`, `status.json` and `stages/*.json` describe actual outcomes. `deliverables/` contains a georeferenced colored `cloud.laz`, complete `mesh.zip` with OBJ/MTL/textures and transform metadata, `ortho_3d.tif`, `ortho_25d.tif`, support/confidence layers, camera/frame/provenance records and a small HTML report. Delivery completion does not assert survey accuracy or visual perfection. Absolute height is labeled unverified until the raw telemetry datum is established; the supplied terrain is retrieval-only.

The Eitan mission declares at most 3,000 initial images and 200,000 pairs. The telemetry-only estimate is 2,430 images / 176,742 pairs / approximately 340 GB peak storage; actual quality selection and measured runtime quantities are recorded by the run. Exceeding these limits stops explicitly before silently dropping coverage. Full cloud points are retained; a recorded native projected-separation policy can thin mesh triangulation to fit RAM, up to the declared limit, without cropping the region or collapsing XY layers.

Final stereo density is a declared resource decision based on the completed full-region probe. The engine retains every depth map during fusion; native-width stereo over about 2,430 images requires more than 120 GiB for map buffers alone. The mission therefore tries declared maximum widths from 2,048 down to 512 pixels and selects the highest predicted to fit 75% of available physical RAM, including the recorded allocation margin. It preserves every selected camera and the region extent, and keeps image rectification/texturing near the original sampling. The chosen depth dimensions and estimates are part of the product provenance; a 5 cm ortho grid does not imply 5 cm stereo geometry. If none fits, execution stops for an explicit resource replan.


Regional consolidation is enabled by default, before image extraction and pair generation. Supply one or N entries in `flight_ids`; the algorithm and commands are identical. `selection/backbone-candidates.json` records the original per-flight proposals; `selection/consolidation.json` records counts, settings, prediction-only support and every retention/removal reason. Both are hash-checked selection-stage outputs during resume. See [regional selection](REGIONAL_SELECTION.md).

For selection-only review, use a new run directory with `--stop-after selection`; this intentionally pauses before sparse reconstruction. Repeat with `--resume` to reuse verified selection outputs. A source/configuration change needs a new run identity, not reuse of an earlier run's completed selection. The existing known-good baseline reconstructions are not modified by this feature.

# Main consolidation — 2026-10-18

The supported procedure is `region-odm-v1`: same-camera one/N-flight regional
selection, lab-seeded shared-camera refinement, fast ortho, bounded dense cloud,
textured mesh and dense ortho, verified portable delivery and resumable stages.
No SCAN constraints, learned matcher or depth-network corrections are applied.

Release implementation commit: `b7b019496bd05b78af0679476fb45bf6e2586489`.
The bulk product checkpoint records its earlier packaging source `c065bd1`;
the final release source and preview are preserved separately without duplicating
that checkpoint’s bulk artifacts.
Main checkout: `/home/ubuntu/scene-reconstruction-worktrees/regional-selection`.
The directory retains its historical worktree name; check the branch rather
than infer it from that folder name. Other experiment worktrees remain separate.

[Supported commands and fresh-machine recovery](MAIN_WORKFLOW.md).

## What was consolidated

- The certified reconstruction runs through repository modules and a frozen
  native image. The accidental `region-runtime/site` search path was removed;
  all accepted-path dependencies are already inside that image.
- Frame/video comparison now has a supported containerized entrypoint with
  explicit flight, stream, frame and times. It derives calibration and mesh
  origin from the run, verifies source/input/output identities, atomically
  publishes complete products, and checks full MP4 decoding. Repeating the
  command verifies completed results without rerendering.
- Test dependencies have a separate pinned image and supported command. Full
  test collection now resolves repository helpers and duplicate test filenames
  correctly. The synthetic scene-cut fixture was corrected: changing random
  seeds had retained common checkerboard/corner features between its scenes.
  Full-suite validation also found a legacy calibration pair-budget reset across
  expansion rounds; the global cap is now enforced and its cache version bumped.
  That calibration engine is separate from the accepted ODM recipe.
- Persistent product/camera checkpoints have a supported copying/verification
  command, a disk-space reserve and an optional exact renderer image archive.
- The README and agent instructions identify this procedure and distinguish
  historical experimental recipes from the current supported path.

The maintained OpenMVS depth adapter remains explicit: four source-hash-guarded
flag substitutions bound depth to 640 pixels while keeping native textures.
There are no untracked edits to a running reconstruction container. A different
engine requires adapter revalidation. The native engine is locally built, not
available from a public registry; its exact archive is preserved separately.

## Validation and artifacts

Whole single-flight and five-flight E2E completion, interruption/resume and
completed-run reuse were previously certified. Consolidation does not rerun or
change those dense reconstructions. The additional cold selector check used the
native image without the experiment package site, selected 23 smoke frames and
exited zero at its requested checkpoint, then reused preflight/selection on
exact-input resume. This is a bootstrap check, not a new
whole-flight quality claim.

The supported renderer was exercised on the E2E mesh at Eitan-4 frame 6890 and
109–121 seconds. Native rectification exactly matches the saved undistorted
still; 1,239 observations have median projection residual 0.973 pixels. The
12-second 360-frame MP4 fully decoded, and repeating the command verified reuse.
Regional and delivery tests: 67 passed. The complete repository suite then
finished with **341 passed, 22 skipped, zero failures** (920.22 seconds). Skips
cover optional native calibration capabilities and environment-dependent checks.
Final source digest: `b24655f7842b2589aa7e3b871bac0541b5bb58b86d3d6375f8a92d2946692e87`;
it matches both the final raw-input smoke/resume and preview generation/reuse.

Verified persistent checkpoint:
`/home/ubuntu/eitan-results/20261018-main-e2e-v1`.
It contains 53 files totaling 6,125,078,841 bytes, including portable products,
preview media, source, solved cameras/tracks, pre-crop fast ortho and the exact
render image. All copied files match source SHA256s; the render image's 28 OCI
blobs were also verified. Preservation used an explicit 32 GiB reserve after the
default 35 GiB reserve stopped the optional image copy. The old accepted baseline
checkpoint is unchanged. Raw videos, selected PNGs, feature caches and depth
caches are not duplicated here; this is not a full execution-resume directory.

The final release source, current supported preview and full test log are kept in
`/home/ubuntu/eitan-results/20261018-main-release-v1`, referencing the unchanged
bulk checkpoint above. Its `RELEASE.json` records source/archive identities and
file SHA256s. The exact render image is shared with the bulk checkpoint.
Release tag: `eitan-region-odm-v1-20261018`.

## Remaining quality issues and SCAN

The fast-export automatic crop difference and some local texture variation remain
as documented in [the measured baseline comparison](BASELINE_COMPARISON_20261018.md).
Main consolidation does not silently promote that fast export over the preserved
accepted visual baseline, or claim surveyed accuracy.

Frame mismatch does not rule SCAN out. The first three exploratory captures did
not exactly match selected frames, but the complete reference-provider inventory
contains **94 exact registered camera overlaps**. Audit those controls first:
original capture identity, pixel-domain/calibration conversion, datum and actual
correspondence quality. Additional captures must be localized independently;
never transfer observations to a merely nearby frame. No actual SCAN correction
was run during consolidation. [Inventory and proposed experiment](SCAN_IMPROVEMENT_PLAN.md).

Evidence: [main consolidation receipt](diagnostics/20261018-main-consolidation.json).

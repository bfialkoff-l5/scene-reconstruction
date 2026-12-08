# Optional learned feature matching

This backend replaces feature extraction and descriptor matching. OpenSfM still
verifies camera geometry, creates tracks, reconstructs cameras and landmarks, and
performs bundle adjustment. Dense stereo and orthophoto rendering are separate.
Existing builder and ODM defaults are unchanged.

The first implementation supports LoMa-B and LoMa-R. Both use their compatible
DaD/DeDoDe features; they do not consume cached DSP-SIFT or SuperPoint descriptors.
The neutral interchange contract in `common.py` is independent of LoMa and
OpenSfM, allowing another backend to produce the same artifacts later.

## Contract

The optional `infer_lightglue.py` backend also produces this neutral contract
using the official SuperPoint extractor and LightGlue matcher. It takes
`--lightglue-source` and `--source-commit` instead of the LoMa source/model flags;
defaults are 2,048 keypoints, 1,024-pixel longest-side extraction and match
threshold 0.1. Upstream extraction already restores original pixel coordinates;
the adapter does not apply a second coordinate conversion. Source, model weight
hashes, preprocessing and adaptive matcher settings are recorded in its own
cache. The targeted experiment and runnable invocation are in
`experiments/20261015-targeted-sp-lightglue/`; this does not change pipeline
defaults or promote its reconstruction.

- One immutable feature table per image, with stable indices across all pairs.
- Keypoints use original-image, zero-index pixel-centre coordinates. Model-native
  normalized coordinates are retained separately for matching.
- Pair artifacts contain integer feature-index pairs and model confidence.
  Confidence is not a geometric inlier probability or comparable across models.
- Cache manifests fingerprint the source revision, model, and processing settings;
  features and pairs carry source-image hashes. Weight hashes are recorded.
- Compressed neutral descriptors are float16, restored to float32 before matching
  and OpenSfM serialization. This is part of the recorded experiment configuration.
- Resuming with incompatible source images or settings fails instead of combining
  stale artifacts. Each backend/configuration requires its own cache.

## Stages

Run inference with an isolated GPU environment containing PyTorch, torchvision,
the pinned official LoMa source, and its inference dependencies. The installed
OpenSfM environment need not contain PyTorch. Direct script invocation keeps the
model runner independent of builder dependencies:

```bash
python /path/to/learned/infer.py \
  --images /path/to/images --pairs /path/to/pairs.txt \
  --cache /path/to/cache --loma-source /path/to/LoMa \
  --source-commit EXACT_COMMIT --model loma-b
```

`pairs.txt` contains two whitespace-separated image filenames per line. Supply
candidate pairs from the existing selection policy, including pairs that failed
classical matching. Inference supports `--stage extract` and `--stage match` for
separate scheduling. Default preprocessing is LoMa's detector longest side 1024
and descriptor 784 by 784; the baseline DSP-SIFT configuration used 960. This is
a comparison of feature pipelines, not a matcher-only ablation.

Prepare a fresh OpenSfM dataset with correct image paths, EXIF, camera models,
reference coordinates, and configuration. Then, in the native OpenSfM environment:

```bash
python /path/to/learned/export_opensfm.py \
  --dataset /path/to/opensfm --cache /path/to/cache \
  --pairs /path/to/pairs.txt --observation-sigma-pixels SIGMA
```

The adapter applies native camera-aware robust matching, including Brown camera
distortion. It records `learned-matching.json` and refuses datasets with existing
tracks or reconstruction. The SIFT serialization flag selects float32 storage
only; it does not run SIFT. Native feature extraction/matching must be skipped
after import. Resume from OpenSfM `create_tracks` and `reconstruct`, then use the
normal downstream stages if desired. Never reuse tracks, reconstructions, or
dense caches belonging to a different feature table.

`--verification-camera-models PATH` optionally supplies camera models solely for
pairwise geometric verification, without changing reconstruction calibration.
The first experiment uses the original lab models here because the cached
classical matches were verified with those models; both fresh reconstructions
then use the same fixed refined calibration. The adapter records both hashes.

Observation scale affects bundle-adjustment residual weights. The adapter
therefore requires an explicit positive pixel sigma rather than treating learned
keypoints as having a measured detector scale. The first experiment uses
5.5593417585 pixels, the median scale of the original saved observations, and
reconstructs a classical control with exactly the same constant sigma. This is
an explicit weighting assumption, not measured LoMa localization uncertainty.

## Optional multiview track policy

The first LoMa flight run exposed a separate integration issue. Native OpenSfM
unions all accepted pairwise links, then discards any resulting track containing
multiple features from one image. Inconsistent bridges in a dense match graph
can therefore discard many otherwise usable observations. The initial native
track run is preserved as a comparison.

`build_tracks.py` provides the explicit `confidence_image_disjoint_v1` policy:

```bash
python /path/to/learned/build_tracks.py \
  --dataset /path/to/fresh/opensfm --cache /path/to/cache \
  --pairs /path/to/pairs.txt
```

Prepare this fresh dataset with the exported native features and matching
metadata, but no tracks or reconstruction. This builder consumes geometrically
verified edges in descending model-confidence order and rejects merges whose
components share an image. Ties use global feature IDs for deterministic order.
It writes native tracks and `learned-tracks.json`, preserving observation
coordinates, pixel sigma, colours and feature IDs. It uses no reference camera
poses. Resume directly from `reconstruct`; do not run native `create_tracks`
over these tracks.

This is a greedy consistency policy, not a guarantee that accepted matches are
correct. Its effect must be evaluated with a new reconstruction. A comparison
using this policy tests the learned backend plus track construction, while the
initial native-track run remains the direct backend ablation.

Native configuration files in these experiments retain the original DSP-SIFT /
FLANN settings as baseline provenance; those two stages are bypassed. The actual
executed backend and track policy are recorded in `learned-matching.json` and
`learned-tracks.json`.

## Validation

`python test_contract.py` checks pixel-centre conversion and correspondence
indices. `python test_opensfm.py` additionally requires native OpenSfM and checks
Brown-camera geometric verification, feature serialization, and track creation
with deliberate mismatches. A real-image GPU smoke test is still required before
processing a flight.

The first flight experiment and exact runtime/provenance records are under
`experiments/20261015-loma/` in the shared workspace. Its fixed-calibration LoMa
run has a classical control with the same calibration, frames, telemetry, and
pose priors. Sparse residuals alone do not establish absolute accuracy or a
better dense orthophoto.

#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ( "$1" != eitan && "$1" != bislah ) ]]; then
  echo "Usage: $0 {eitan|bislah} ABSOLUTE_OUTPUT_DIRECTORY" >&2
  exit 2
fi
SCAN_SITE=$1
SCAN_OUTPUT=$(realpath -m -- "$2")
SCAN_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SCAN_BASE=/home/ubuntu/eitan-results/20261019-current-full
SCAN_CORPUS=/home/ubuntu/eitan-results/20261019-keyframe-scan-v1
SCAN_IMAGE=sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121
mkdir -p -- "$SCAN_OUTPUT"
docker run --rm --network none --memory 12g --memory-swap 12g --cpus 4 \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$SCAN_REPO,target=/experiment,readonly" \
  --mount "type=bind,source=$SCAN_BASE,target=$SCAN_BASE,readonly" \
  --mount "type=bind,source=$SCAN_CORPUS,target=$SCAN_CORPUS,readonly" \
  --mount "type=bind,source=$SCAN_OUTPUT,target=$SCAN_OUTPUT" \
  -e PYTHONPATH=/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages \
  -e SCAN_NATIVE_IMAGE="$SCAN_IMAGE" -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONHASHSEED=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=4 \
  --entrypoint /code/venv/bin/python "$SCAN_IMAGE" \
  -m scene_recon.region.scan_controls \
  --run "$SCAN_BASE/eitan_recon/region-runs/$SCAN_SITE-integrated-five-20261018-v1" \
  --corpus "$SCAN_CORPUS" --site "$SCAN_SITE" --output "$SCAN_OUTPUT" \
  --policy /experiment/docs/profiles/scan-controls-v1.json

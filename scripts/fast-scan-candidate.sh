#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ( "$1" != eitan && "$1" != bislah ) ]]; then
  echo "Usage: $0 {eitan|bislah} CANDIDATE_DIRECTORY OUTPUT_DIRECTORY" >&2
  exit 2
fi
SCAN_SITE=$1
SCAN_CANDIDATE=$(realpath -- "$2")
SCAN_OUTPUT=$(realpath -m -- "$3")
SCAN_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SCAN_BASE=/home/ubuntu/eitan-results/20261019-current-full
SCAN_IMAGE=sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121
mkdir -p -- "$SCAN_OUTPUT"
if [[ -n ${SUDO_UID:-} ]]; then chown "$SUDO_UID:$SUDO_GID" -- "$SCAN_OUTPUT"; fi
docker run --rm --gpus all --init --network none --memory 40g --memory-swap 40g --cpus 8 \
  --name "scan-fast-$SCAN_SITE-$(basename "$SCAN_CANDIDATE")" --user "${SUDO_UID:-$(id -u)}:${SUDO_GID:-$(id -g)}" \
  --mount "type=bind,source=$SCAN_REPO,target=/experiment,readonly" \
  --mount "type=bind,source=$SCAN_BASE,target=$SCAN_BASE,readonly" \
  --mount "type=bind,source=$SCAN_CANDIDATE,target=$SCAN_CANDIDATE,readonly" \
  --mount "type=bind,source=$SCAN_OUTPUT,target=$SCAN_OUTPUT" \
  -e PYTHONPATH=/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages \
  -e SCAN_NATIVE_IMAGE="$SCAN_IMAGE" -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONHASHSEED=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=8 \
  --entrypoint /code/venv/bin/python "$SCAN_IMAGE" \
  -m scene_recon.region.scan_fast \
  --run "$SCAN_BASE/eitan_recon/region-runs/$SCAN_SITE-integrated-five-20261018-v1" \
  --candidate "$SCAN_CANDIDATE" --output "$SCAN_OUTPUT"

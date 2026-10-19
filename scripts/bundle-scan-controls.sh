#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ( "$1" != eitan && "$1" != bislah ) || ( "$2" != image-only && "$2" != scan-xy ) ]]; then
  echo "Usage: $0 {eitan|bislah} {image-only|scan-xy} ABSOLUTE_OUTPUT_DIRECTORY" >&2
  exit 2
fi
SCAN_SITE=$1
SCAN_MODE=$2
SCAN_OUTPUT=$(realpath -m -- "$3")
SCAN_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SCAN_BASE=/home/ubuntu/eitan-results/20261019-current-full
SCAN_AUDIT=/home/ubuntu/scene-reconstruction-worktrees/scan-control-audit-20261019
SCAN_IMAGE=sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121
mkdir -p -- "$SCAN_OUTPUT"
if [[ -n ${SUDO_UID:-} ]]; then chown "$SUDO_UID:$SUDO_GID" -- "$SCAN_OUTPUT"; fi
if (( $(df --output=avail -B1 "$SCAN_OUTPUT" | tail -1) < 53687091200 )); then
  echo 'Refusing to consume the 50 GiB EBS reserve' >&2
  exit 1
fi
docker run --rm --network none --memory 12g --memory-swap 12g --cpus 8 \
  --name "scan-ba-$SCAN_SITE-$SCAN_MODE" --user "${SUDO_UID:-$(id -u)}:${SUDO_GID:-$(id -g)}" \
  --mount "type=bind,source=$SCAN_REPO,target=/experiment,readonly" \
  --mount "type=bind,source=$SCAN_BASE,target=$SCAN_BASE,readonly" \
  --mount "type=bind,source=$SCAN_AUDIT,target=$SCAN_AUDIT,readonly" \
  --mount "type=bind,source=$SCAN_OUTPUT,target=$SCAN_OUTPUT" \
  -e PYTHONPATH=/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages \
  -e SCAN_NATIVE_IMAGE="$SCAN_IMAGE" -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONHASHSEED=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=8 \
  --entrypoint /code/venv/bin/python "$SCAN_IMAGE" \
  -m scene_recon.region.scan_bundle \
  --run "$SCAN_BASE/eitan_recon/region-runs/$SCAN_SITE-integrated-five-20261018-v1" \
  --audit "$SCAN_AUDIT/$SCAN_SITE" --mode "$SCAN_MODE" --output "$SCAN_OUTPUT"

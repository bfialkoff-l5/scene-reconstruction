#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: $0 ABSOLUTE_OUTPUT_DIRECTORY" >&2; exit 2; fi
SCAN_OUTPUT=$(realpath -m -- "$1")
SCAN_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SCAN_BASE=/home/ubuntu/eitan-results/20261019-current-full
SCAN_TRIAL=/home/ubuntu/scene-reconstruction-worktrees/scan-ba-20261019
SCAN_IMAGE=sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121
mkdir -p -- "$SCAN_OUTPUT/tmp"
if (( $(df --output=avail -B1 "$SCAN_OUTPUT" | tail -1) < 225485783040 )); then
  echo 'Need 210 GiB free: 160 GiB work budget plus 50 GiB reserve' >&2; exit 1
fi
python3 "$SCAN_REPO/scripts/stage-scan-dense-inputs.py" "$SCAN_OUTPUT"
SCAN_SNAPSHOT="$SCAN_OUTPUT/source"
if [[ ! -d "$SCAN_SNAPSHOT" ]]; then
  mkdir -p -- "$SCAN_SNAPSHOT"
  git -C "$SCAN_REPO" archive HEAD src scripts docs/profiles docs/SCAN_XY_TRIAL.md | tar -x -C "$SCAN_SNAPSHOT"
  git -C "$SCAN_REPO" rev-parse HEAD > "$SCAN_OUTPUT/source-commit.txt"
fi
docker run -d --gpus all --init --network none --memory 40g --memory-swap 40g --cpus 12 \
  --name scan-dense-eitan-bislah-20261019 --user "$(id -u):$(id -g)" \
  --log-driver local --log-opt max-size=10m --log-opt max-file=3 \
  --mount "type=bind,source=$SCAN_SNAPSHOT,target=/experiment,readonly" \
  --mount "type=bind,source=$SCAN_BASE,target=$SCAN_BASE,readonly" \
  --mount "type=bind,source=$SCAN_TRIAL,target=$SCAN_TRIAL,readonly" \
  --mount "type=bind,source=$SCAN_OUTPUT,target=$SCAN_OUTPUT" \
  --mount "type=bind,source=$SCAN_OUTPUT/tmp,target=/tmp" \
  -e PYTHONPATH=/experiment/src:/code/SuperBuild/install/bin/opensfm:/code:/code/SuperBuild/install/local/lib/python3.12/dist-packages:/code/SuperBuild/install/lib/python3.12/dist-packages \
  -e SCAN_NATIVE_IMAGE="$SCAN_IMAGE" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=0 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=12 -e MKL_NUM_THREADS=1 \
  --entrypoint /code/venv/bin/python "$SCAN_IMAGE" \
  -m scene_recon.region.scan_dense --output "$SCAN_OUTPUT" --sites eitan bislah

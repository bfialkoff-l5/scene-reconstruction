#!/usr/bin/env bash
# Version/GPU A-B-C harness: run ODM on an existing selection with a chosen image
# and GPU mode, in an isolated run dir, WITHOUT re-running keyframe selection.
#
# It seeds <slug>/runs/<label>/odm_input from a pristine selection (images + geo.txt
# + cameras.json) and invokes ODM exactly like run_odm.sh (bind cameras.json,
# --use-fixed-camera-params, explicit --matcher-neighbors) but with a controllable
# image and GPU mode. Keep one image+mode per run; never split SfM/densify across
# versions.
#
# Usage:
#   run_odm_experiment.sh <slug> <label> <image> <gpu_mode> <src_run_ts> [--matcher-neighbors N] -- <odm args...>
#     gpu_mode: gpu   = attach --gpus all, GPU enabled (popsift)
#               nogpu = attach --gpus all but pass --no-gpu (CPU dspsift, libcuda still present)
#               cpu   = no GPU attached at all (for the CPU-only 3.5.1 image)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_common.sh"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${DATA_ROOT:?Set DATA_ROOT in .env}"

SLUG="${1:?slug}"; LABEL="${2:?label}"; IMAGE="${3:?image}"; GPU_MODE="${4:?gpu_mode}"; SRC_TS="${5:?src_run_ts}"
shift 5

MN=16
if [[ "${1:-}" == "--matcher-neighbors" ]]; then MN="$2"; shift 2; fi
[[ "${1:-}" == "--" ]] && shift
ODM_ARGS=("$@")

SLUG_RUNS="$DATA_ROOT/odm-results/$SLUG/runs"
SRC="$SLUG_RUNS/$SRC_TS/odm_input"
RUN_DIR="$SLUG_RUNS/$LABEL"
DST="$RUN_DIR/odm_input"

for f in images geo.txt cameras.json; do
  [[ -e "$SRC/$f" ]] || { echo "ERROR: missing pristine input $SRC/$f" >&2; exit 1; }
done

echo "== seeding isolated run dir =="
echo "  src:   $SRC"
echo "  dst:   $DST"
rm -rf "$RUN_DIR"
mkdir -p "$DST"
cp -al "$SRC/images" "$DST/images"            # hardlink the 475 keyframes (same fs, instant)
cp -p "$SRC/geo.txt" "$SRC/cameras.json" "$DST/"
[[ -e "$SRC/odm_options.json" ]] && cp -p "$SRC/odm_options.json" "$DST/"
echo "  images: $(ls "$DST/images" | wc -l)"

GPU_FLAGS=()
EXTRA=()
case "$GPU_MODE" in
  gpu)   GPU_FLAGS=(--gpus all) ;;
  nogpu) GPU_FLAGS=(--gpus all); EXTRA=(--no-gpu) ;;
  cpu)   GPU_FLAGS=() ;;
  *) echo "ERROR: gpu_mode must be gpu|nogpu|cpu" >&2; exit 1 ;;
esac

# DATA_ROOT is /data on this box, so host path == container path.
echo "== running ODM: image=$IMAGE gpu_mode=$GPU_MODE matcher-neighbors=$MN =="
echo "   odm args: ${ODM_ARGS[*]} ${EXTRA[*]}"
set -x
docker run --rm \
  --user "$HOST_UID:$HOST_GID" \
  "${GPU_FLAGS[@]}" \
  -e HOME=/tmp -e TMPDIR=/tmp \
  -v "$DATA_ROOT:/data" \
  "$IMAGE" \
  --project-path "$RUN_DIR" odm_input \
  --cameras "$DST/cameras.json" \
  --use-fixed-camera-params \
  --matcher-neighbors "$MN" \
  "${ODM_ARGS[@]}" "${EXTRA[@]}"
set +x
echo "== done: $RUN_DIR =="

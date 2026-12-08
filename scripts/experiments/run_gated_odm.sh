#!/usr/bin/env bash
# CE90 gate experiment: try FLANN (opensfm-only), retry with bruteforce if CE90 >= threshold.
#
#   SRC=.../odm_input ./scripts/experiments/run_gated_odm.sh <label> <N>
#
# Logs per-attempt CE90 and whether bruteforce retry was needed.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_common.sh"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${DATA_ROOT:?}"

SLUG="$DATA_ROOT/odm-results/0088_20260122_eitan_1"
RECORD=0088_20260122_eitan_1
SRC="${SRC:?set SRC=.../odm_input}"
LABEL="${1:?label}"; N="${2:?N}"
CE90_MAX="${CE90_MAX:-15}"
export OPTIMIZE_CAMERAS=1

LOG="/tmp/gated_${LABEL}.log"; : > "$LOG"
echo "gated label=$LABEL N=$N CE90_MAX=$CE90_MAX src=$SRC" | tee -a "$LOG"

read_ce90() {
  python3 - "$1" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
ce = s.get("gps_errors", {}).get("ce90")
print(ce if isinstance(ce, (int, float)) else float("nan"))
PY
}

for trial in $(seq 1 "$N"); do
  TS="$(date -u -d "+$((trial * 2)) minute" +%Y%m%d%H%M%S)"
  DST="$SLUG/runs/${LABEL}_${TS}/odm_input"
  mkdir -p "$DST"
  for f in cameras.json geo.txt images.json img_list.txt matching_profile.json odm_options.json; do
    [[ -f "$SRC/$f" ]] && cp -a "$SRC/$f" "$DST/$f"
  done
  cp -al "$SRC/images" "$DST/images"

  attempt=1
  ce90=""
  while [[ $attempt -le 2 ]]; do
    if [[ $attempt -eq 1 ]]; then
      MATCHER_ARGS=()
      tag="flann"
    else
      MATCHER_ARGS=(--matcher-type bruteforce)
      tag="bruteforce_retry"
      # Clear opensfm from failed FLANN attempt before retry.
      rm -rf "$DST/opensfm" "$DST/odm_georeferencing" "$DST/log.json" "$DST/benchmark.txt"
    fi
    echo "===== [$LABEL] trial $trial/$N TS=${LABEL}_${TS} attempt=$attempt ($tag) =====" | tee -a "$LOG"
    ./scripts/run_odm.sh "$RECORD" --run "${LABEL}_${TS}" -- \
      --auto-boundary --gps-accuracy 3 --fast-orthophoto --end-with opensfm \
      "${MATCHER_ARGS[@]}" \
      > "/tmp/gated_${LABEL}_${TS}_${tag}.log" 2>&1
    ST="$DST/opensfm/stats/stats.json"
    if [[ ! -f "$ST" ]]; then
      echo "RESULT [$LABEL] trial $trial FAILED (no stats)" | tee -a "$LOG"
      break
    fi
    ce90="$(read_ce90 "$ST")"
    python3 - "$ST" "$LABEL" "$trial" "$tag" "$ce90" <<'PY' | tee -a "$LOG"
import json, sys
s = json.load(open(sys.argv[1]))
g, rs = s.get("gps_errors", {}), s.get("reconstruction_statistics", {})
ce = float(sys.argv[5])
print("RESULT [%s] trial %s tag=%s  ce90=%.2f  le90=%.2f  reproj=%.3f  shots=%s/%s  %s" % (
  sys.argv[2], sys.argv[3], sys.argv[4], ce, g.get("le90", float("nan")),
  rs.get("reprojection_error_normalized", float("nan")),
  rs.get("reconstructed_shots_count"), rs.get("initial_shots_count"),
  "PASS" if ce < 15 else "FLIP"))
PY
    if [[ "$(python3 - "$ce90" "$CE90_MAX" <<'PY'
import sys
print("ok" if float(sys.argv[1]) < float(sys.argv[2]) else "retry")
PY
)" == "ok" ]]; then
      echo "GATE trial $trial: PASS on $tag (CE90=$ce90)" | tee -a "$LOG"
      break
    fi
    if [[ $attempt -eq 1 ]]; then
      echo "GATE trial $trial: FLIP CE90=$ce90 -> bruteforce retry" | tee -a "$LOG"
    else
      echo "GATE trial $trial: still FLIP after bruteforce CE90=$ce90" | tee -a "$LOG"
    fi
    attempt=$((attempt + 1))
  done
done
echo "===== [$LABEL] DONE =====" | tee -a "$LOG"
grep -E '^RESULT|^GATE' "$LOG"

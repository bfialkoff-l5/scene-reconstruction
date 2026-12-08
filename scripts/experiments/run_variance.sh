#!/usr/bin/env bash
# Variance / determinism experiment runner.
#
# Runs the SAME byte-identical input through OpenSfM N times with a given set of extra ODM
# flags, then reports the CE90 distribution. Use it to test determinism levers:
#
#   run_variance.sh flann       3 --                                          # baseline (FLANN)
#   run_variance.sh bruteforce  3 -- --matcher-type bruteforce
#   run_variance.sh single      2 -- --matcher-type bruteforce --max-concurrency 1 --no-gpu
#   run_variance.sh triangulate 3 -- --sfm-algorithm triangulation
#
# CE90 comes from opensfm/stats/stats.json (we --end-with opensfm to save time).
# A "flip" = low reprojection error but high CE90 (internally consistent, globally rotated).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_common.sh"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
: "${DATA_ROOT:?Set DATA_ROOT in .env or environment}"
export DATA_ROOT HOST_UID HOST_GID AWS_CREDENTIALS_MOUNT

SLUG="$DATA_ROOT/odm-results/0088_20260122_eitan_1"
RECORD=0088_20260122_eitan_1

# Source input dir. Override with SRC=... (must contain images/ + metadata).
SRC="${SRC:-}"

LABEL="${1:?usage: run_variance.sh <label> <N> -- <extra odm args>}"; shift
N="${1:?need N}"; shift
[[ "${1:-}" == "--" ]] && shift
EXTRA=("$@")

unset ODM_IMAGE  # compose hardcodes opendronemap/odm:gpu; no-op on stock setup, kept for safety
export OPTIMIZE_CAMERAS=1

ODM_DIGEST="$(docker inspect opendronemap/odm:gpu --format '{{.Id}}' 2>/dev/null || echo unknown)"

LOG="/tmp/var_${LABEL}.log"
MANIFEST="/tmp/flip_repro_manifest_${LABEL}.txt"
: > "$LOG"

if [[ -z "$SRC" || ! -d "$SRC/images" ]]; then
  echo "SRC missing or unset ($SRC). Build first, then: SRC=<run>/odm_input $0 ..." | tee -a "$LOG"
  exit 1
fi

_fingerprint() {
  local dir="$1"
  python3 - "$dir" <<'PY'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
imgs = sorted((d / "images").glob("*.png")) + sorted((d / "images").glob("*.jpg"))
print(f"frames={len(imgs)}")
for name in ("geo.txt", "cameras.json", "img_list.txt", "odm_options.json", "matching_profile.json"):
    p = d / name
    print(f"{name}={md5(p)}")
opts = d / "odm_options.json"
if opts.exists():
    o = json.loads(opts.read_text())
    print(f"matcher_neighbors={o.get('matcher_neighbors')}")
cam = d / "cameras.json"
if cam.exists():
    c = json.loads(cam.read_text())
    print(f"focal_x={next(iter(c.values())).get('focal_x')}")
PY
}

echo "label=$LABEL N=$N image=opendronemap/odm:gpu digest=$ODM_DIGEST" | tee -a "$LOG"
echo "src=$SRC optimize_cameras=$OPTIMIZE_CAMERAS extra='${EXTRA[*]}'" | tee -a "$LOG"
echo "===== SRC fingerprint =====" | tee -a "$LOG"
_fingerprint "$SRC" | tee -a "$LOG" | tee "$MANIFEST"

for i in $(seq 1 "$N"); do
  TS="$(date -u -d "+$((i * 3)) minute" +%Y%m%d%H%M%S)"
  DST="$SLUG/runs/$TS/odm_input"
  mkdir -p "$DST"
  for f in cameras.json geo.txt images.json img_list.txt matching_profile.json odm_options.json; do
    [[ -f "$SRC/$f" ]] && cp -a "$SRC/$f" "$DST/$f"
  done
  cp -al "$SRC/images" "$DST/images"

  # Verify copy matches SRC before spending GPU time.
  if ! diff -qr "$SRC" "$DST" >/tmp/var_copy_check_$$.txt 2>&1; then
    # diff -qr flags only opensfm/ etc. if present in SRC; we copy a subset, so compare fingerprints.
    SRC_FP="$(_fingerprint "$SRC")"
    DST_FP="$(_fingerprint "$DST")"
    if [[ "$SRC_FP" != "$DST_FP" ]]; then
      echo "COPY MISMATCH run $i: SRC vs $DST" | tee -a "$LOG"
      echo "$SRC_FP" | tee -a "$LOG"
      echo "$DST_FP" | tee -a "$LOG"
      exit 1
    fi
  fi

  echo "===== [$LABEL] run $i/$N TS=$TS $(date -u +%H:%M:%SZ) =====" | tee -a "$LOG"
  ./scripts/run_odm.sh "$RECORD" --run "$TS" -- \
      --auto-boundary --gps-accuracy 3 --fast-orthophoto --end-with opensfm "${EXTRA[@]}" \
      > "/tmp/var_${LABEL}_${TS}.log" 2>&1
  ST="$DST/opensfm/stats/stats.json"
  if [[ -f "$ST" ]]; then
    python3 - "$ST" "$LABEL" "$i" "$TS" <<'PY' | tee -a "$LOG"
import json, sys
s = json.load(open(sys.argv[1]))
g = s.get("gps_errors", {})
rs = s.get("reconstruction_statistics", {})
ce = g.get("ce90")
ce = ce if isinstance(ce, (int, float)) else float("nan")
print(
    "RESULT [%s] run %s TS=%s  ce90=%.2f  le90=%.2f  reproj=%.3f  shots=%s/%s  %s"
    % (
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        ce,
        g.get("le90", float("nan")),
        rs.get("reprojection_error_normalized", float("nan")),
        rs.get("reconstructed_shots_count"),
        rs.get("initial_shots_count"),
        "GOOD" if ce < 15 else "FLIP",
    )
)
PY
  else
    echo "RESULT [$LABEL] run $i TS=$TS FAILED (no stats) -- see /tmp/var_${LABEL}_${TS}.log" | tee -a "$LOG"
  fi
done
echo "===== [$LABEL] DONE =====" | tee -a "$LOG"
grep -E "^RESULT" "$LOG"

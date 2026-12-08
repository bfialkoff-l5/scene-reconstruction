#!/usr/bin/env bash
# Launch the three proportionate experiments (sequential).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$ROOT/scripts/_common.sh"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${DATA_ROOT:?}"

SRC="${SRC:-$DATA_ROOT/odm-results/0088_20260122_eitan_1/runs/20260628075248/odm_input}"
SLUG="$DATA_ROOT/odm-results/0088_20260122_eitan_1"
LOG="/tmp/proportionate.log"
exec > >(tee "$LOG") 2>&1

builder_py() {
  docker compose run --rm -T \
    -v "$ROOT/scripts:/scripts:ro" \
    --entrypoint python3 \
    builder "$@"
}

echo "=== Proportionate experiments $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "SRC=$SRC"

# --- Exp 2: apples-to-apples scoreboard (instant) ---
echo ""
echo "=== Exp 2: scoreboard vs documented best run ==="
GOOD_RUN="$SLUG/runs/20260628085450"
builder_py /scripts/experiments/compare_to_baseline.py \
  "/data/odm-results/0088_20260122_eitan_1/runs/20260628085450"
builder_py /scripts/analyze_matching.py \
  "/data/odm-results/0088_20260122_eitan_1/runs/20260628085450"

# --- Exp 3 prep: geo.txt with yaw/pitch/roll (degrees) ---
echo ""
echo "=== Exp 3 prep: geo with angles ==="
ANGLES_GEO="$SLUG/experiments/geo_with_angles.txt"
mkdir -p "$SLUG/experiments"
builder_py /scripts/experiments/write_geo_with_angles.py \
  "/data/odm-results/0088_20260122_eitan_1/candidates_scored.csv" \
  "/data/odm-results/0088_20260122_eitan_1/runs/20260628075248/odm_input/geo.txt" \
  "/data/odm-results/0088_20260122_eitan_1/experiments/geo_with_angles.txt"
head -3 "$ANGLES_GEO"

ANGLES_SRC="/tmp/odm_input_angles_src"
rm -rf "$ANGLES_SRC"
mkdir -p "$ANGLES_SRC"
for f in cameras.json images.json img_list.txt matching_profile.json odm_options.json; do
  cp -a "$SRC/$f" "$ANGLES_SRC/$f"
done
cp -a "$ANGLES_GEO" "$ANGLES_SRC/geo.txt"
cp -al "$SRC/images" "$ANGLES_SRC/images"
echo "angles SRC=$ANGLES_SRC"

# --- Exp 1: CE90 gate (FLANN -> bruteforce retry), 4 trials ---
echo ""
echo "=== Exp 1: CE90 gate x4 ==="
SRC="$SRC" "$ROOT/scripts/experiments/run_gated_odm.sh" gated 4

# --- Exp 3: triangulation + angles, 3 variance runs ---
echo ""
echo "=== Exp 3: triangulation + angles x3 ==="
SRC="$ANGLES_SRC" "$ROOT/scripts/experiments/run_variance.sh" angles_tri 3 -- \
  --sfm-algorithm triangulation

# --- Exp 3 control: triangulation position-only (from canonical SRC) ---
echo ""
echo "=== Exp 3 control: triangulation position-only x3 ==="
SRC="$SRC" "$ROOT/scripts/experiments/run_variance.sh" tri_pos_only 3 -- \
  --sfm-algorithm triangulation

echo ""
echo "=== ALL PROPORTIONATE EXPERIMENTS DONE ==="
grep -hE '^RESULT|^GATE' /tmp/gated_gated.log /tmp/var_angles_tri.log /tmp/var_tri_pos_only.log 2>/dev/null || true

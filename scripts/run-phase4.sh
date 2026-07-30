#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  # shellcheck disable=SC1091
  source .env
fi

DATA_ROOT="${DATA_ROOT:-/data}"
SLUG="${1:-}"
PHASE3_RUN_TS="${2:-}"

if [[ -z "$SLUG" ]]; then
  echo "usage: $0 <slug> [phase3_run_ts]" >&2
  exit 2
fi

export DATA_ROOT SLUG PHASE3_RUN_TS

run_phase4() {
  PYTHONPATH="$ROOT/src" python3 - "$@" <<'PY'
import os
import sys
from pathlib import Path

from scene_recon.calibration.phase4 import Phase4Params, run_phase4

data_root = Path(os.environ["DATA_ROOT"])
slug = os.environ["SLUG"]
run_ts = os.environ.get("PHASE3_RUN_TS") or ""
phase3_runs = data_root / "calibration-results" / slug / "runs"
if run_ts:
    run_dir = phase3_runs / run_ts
else:
    run_dir = sorted(path for path in phase3_runs.iterdir() if path.is_dir())[-1]

lab_path = data_root / "raw" / slug / "intrinsicK.csv"
result = run_phase4(
    data_root=data_root,
    slug=slug,
    phase3_run_dir=run_dir,
    params=Phase4Params(lab_intrinsics_path=lab_path if lab_path.is_file() else None),
)
print(result.summary_path)
print(result.comparison_path)
PY
}

if command -v docker >/dev/null 2>&1 && docker image inspect odm-osfm:calibration >/dev/null 2>&1; then
  docker run --rm --entrypoint bash \
    --user "$(id -u):$(id -g)" \
    -e DATA_ROOT -e SLUG -e PHASE3_RUN_TS \
    -e HOME=/tmp -e TMPDIR=/tmp \
    -v "$DATA_ROOT:$DATA_ROOT" \
    -v "$ROOT:/work" \
    -w /work \
    odm-osfm:calibration \
    -lc 'PYTHONPATH=/work/src:/code/SuperBuild/install/bin/opensfm python3 - <<'"'"'PY'"'"'
import os
from pathlib import Path
from scene_recon.calibration.phase4 import Phase4Params, run_phase4
data_root = Path(os.environ["DATA_ROOT"])
slug = os.environ["SLUG"]
run_ts = os.environ.get("PHASE3_RUN_TS") or ""
phase3_runs = data_root / "calibration-results" / slug / "runs"
run_dir = phase3_runs / run_ts if run_ts else sorted(p for p in phase3_runs.iterdir() if p.is_dir())[-1]
lab_path = data_root / "raw" / slug / "intrinsicK.csv"
result = run_phase4(
    data_root=data_root,
    slug=slug,
    phase3_run_dir=run_dir,
    params=Phase4Params(lab_intrinsics_path=lab_path if lab_path.is_file() else None),
)
print(result.summary_path)
print(result.comparison_path)
PY'
else
  run_phase4
fi

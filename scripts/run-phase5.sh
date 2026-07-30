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
PHASE4_RUN_TS="${2:-}"
MAX_BANKS="${MAX_BANKS:-}"

if [[ -z "$SLUG" ]]; then
  echo "usage: $0 <slug> [phase4_run_ts]" >&2
  echo "optional env: MAX_BANKS=<n> to cap banks for smoke tests" >&2
  exit 2
fi

export DATA_ROOT SLUG PHASE4_RUN_TS MAX_BANKS

run_phase5() {
  PYTHONPATH="$ROOT/src" python3 - "$@" <<'PY'
import os
from pathlib import Path

from scene_recon.calibration.phase5 import Phase5Params, run_phase5

data_root = Path(os.environ["DATA_ROOT"])
slug = os.environ["SLUG"]
run_ts = os.environ.get("PHASE4_RUN_TS") or ""
max_banks_raw = os.environ.get("MAX_BANKS") or ""
max_banks = int(max_banks_raw) if max_banks_raw else None
run_dir = data_root / "calibration-results" / slug / "runs"
if run_ts:
    phase4_run = run_dir / run_ts
else:
    phase4_run = sorted(path for path in run_dir.iterdir() if path.is_dir())[-1]

result = run_phase5(
    run_dir=phase4_run,
    params=Phase5Params(max_banks=max_banks),
)
print(result.summary_path)
print(result.candidate_intrinsics_path)
PY
}

if command -v docker >/dev/null 2>&1 && docker image inspect odm-osfm:calibration >/dev/null 2>&1; then
  docker run --rm --entrypoint bash \
    --user "$(id -u):$(id -g)" \
    -e DATA_ROOT -e SLUG -e PHASE4_RUN_TS -e MAX_BANKS \
    -e HOME=/tmp -e TMPDIR=/tmp \
    -v "$DATA_ROOT:$DATA_ROOT" \
    -v "$ROOT:/work" \
    -w /work \
    odm-osfm:calibration \
    -lc 'PYTHONPATH=/work/src:/code/SuperBuild/install/bin/opensfm python3 - <<'"'"'PY'"'"'
import os
from pathlib import Path
from scene_recon.calibration.phase5 import Phase5Params, run_phase5
data_root = Path(os.environ["DATA_ROOT"])
slug = os.environ["SLUG"]
run_ts = os.environ.get("PHASE4_RUN_TS") or ""
max_banks_raw = os.environ.get("MAX_BANKS") or ""
max_banks = int(max_banks_raw) if max_banks_raw else None
run_dir = data_root / "calibration-results" / slug / "runs"
phase4_run = run_dir / run_ts if run_ts else sorted(p for p in run_dir.iterdir() if p.is_dir())[-1]
result = run_phase5(run_dir=phase4_run, params=Phase5Params(max_banks=max_banks))
print(result.summary_path)
print(result.candidate_intrinsics_path)
PY'
else
  run_phase5
fi

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/data}"

if [[ -f "${ROOT}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
fi

PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" python3 - <<'PY'
import os
from pathlib import Path

from scene_recon.calibration.opensfm_evidence import generate_phase1_opensfm_evidence
from scene_recon.calibration.paths import calibration_report_dir, phase1_evidence_run_dir

data_root = Path(os.environ.get("DATA_ROOT", "/data"))
artifacts = generate_phase1_opensfm_evidence(data_root=data_root)
run_dir = artifacts["parameter_lock_matrix_png"].parents[2]
report_dir = calibration_report_dir(run_dir)
print(f"phase1 evidence run: {run_dir}")
print(f"calibration_report: {report_dir}")
for name, path in sorted(artifacts.items()):
    print(f"  {name}: {path}")
PY

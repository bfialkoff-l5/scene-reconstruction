#!/usr/bin/env bash
set -euo pipefail
REGION_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REGION_REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
REGION_COMMAND=run
if [[ "${1:-}" == run || "${1:-}" == status ]]; then
  REGION_COMMAND="$1"
  shift
fi
exec python3 -m scene_recon.region.cli "$REGION_COMMAND" "$@"

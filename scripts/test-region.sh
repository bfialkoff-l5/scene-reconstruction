#!/usr/bin/env bash
set -euo pipefail
REGION_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REGION_NATIVE_IMAGE=opendronemap/odm@sha256:b53124846c00846fb05cc484fb61a314e55b19ae498e596446f4b82e02abb6d1
REGION_TEST_KEY="$(python3 - "$REGION_REPO_ROOT" <<'PY'
import hashlib,sys
from pathlib import Path
root=Path(sys.argv[1])/'scripts'
print(hashlib.sha256((root/'Dockerfile.region-test').read_bytes()+(root/'requirements-test.txt').read_bytes()).hexdigest()[:24])
PY
)"
REGION_TEST_IMAGE="scene-recon-test:$REGION_TEST_KEY"
if ! docker image inspect "$REGION_TEST_IMAGE" >/dev/null 2>&1; then
  docker tag "$REGION_NATIVE_IMAGE" scene-recon-test-base:6540018edf6468ba9f2cedc6
  docker build --pull=false --build-arg BASE_IMAGE=scene-recon-test-base:6540018edf6468ba9f2cedc6 \
    -t "$REGION_TEST_IMAGE" -f "$REGION_REPO_ROOT/scripts/Dockerfile.region-test" "$REGION_REPO_ROOT/scripts"
fi
REGION_TEST_TARGETS=(tests/region tests/test_region_products.py)
if [[ "${1:-}" == --all ]]; then
  REGION_TEST_TARGETS=(tests)
  shift
fi
exec docker run --rm --cpus 4 --memory 12g --memory-swap 12g \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$REGION_REPO_ROOT,target=/workspace,readonly" \
  --workdir /workspace -e PYTHONPATH=/workspace/src:/workspace \
  -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=4 -e OPENCV_FOR_THREADS_NUM=4 \
  --entrypoint /code/venv/bin/python "$REGION_TEST_IMAGE" \
  -m pytest "${REGION_TEST_TARGETS[@]}" -q -p no:cacheprovider "$@"

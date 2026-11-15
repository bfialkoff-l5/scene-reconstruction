#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base=sha256:6540018edf6468ba9f2cedc6ef73876e179123f803d603b1de3dada413ccc121
[[ $(docker image inspect --format '{{.Id}}' "$base") == "$base" ]]
docker tag "$base" scene-recon-native:6540018edf6468ba9
DOCKER_BUILDKIT=0 docker build --network none -f "$repo/docker/scan-camera-mask.Dockerfile" \
  -t scene-recon:scan-camera-mask-20261115 "$repo"

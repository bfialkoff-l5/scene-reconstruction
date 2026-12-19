#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp-work/tile-cache /cache/sites

# Start lightweight uvicorn workers on loopback :8081 (Nginx fronts :8080)
uvicorn app:app \
  --app-dir /app/server \
  --host 127.0.0.1 \
  --port 8081 \
  --workers "${UVICORN_WORKERS:-4}" \
  --log-level warning &

UVICORN_PID=$!
trap 'kill $UVICORN_PID 2>/dev/null || true' EXIT

exec nginx -g 'daemon off;' -c /etc/nginx/nginx.conf

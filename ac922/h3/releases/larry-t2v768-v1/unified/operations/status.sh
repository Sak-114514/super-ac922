#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(cd -- "$HERE/.." && pwd)
PY=${H3_SERVICE_PYTHON:-/home/user1/ac922-video-a14b-research-20261024/venv/bin/python}
if [[ ! -x "$PY" ]]; then
  PY=python3
fi
exec "$PY" "$ROOT/service/operations.py" status --root "$ROOT" "$@"

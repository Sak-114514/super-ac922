#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=/home/user1/ac922-video-a14b-research-20261024/venv/bin/python
GUARD=$ROOT/control/fleet_guard.py
LOAD=/home/debian/research/resident-sampler-20261101/scripts/load_exclusive.py
mkdir -p "$ROOT/var" "$ROOT/logs" "$ROOT/guards"
if "$PY" - "$ROOT" <<'PY'
import json,os,sys
from pathlib import Path
p=Path(sys.argv[1])/'var/gpu2-service.json'
if not p.exists():raise SystemExit(1)
j=json.loads(p.read_text());pid=j.get('pid')
try:cmd=Path('/proc/%s/cmdline'%pid).read_bytes()
except OSError:raise SystemExit(1)
raise SystemExit(0 if j.get('state')=='ready' and b'h3-fleet-20261102/control/gpu2_supervisor.py' in cmd else 1)
PY
then echo 'GPU2 private service already ready'; exit 0; fi
if pgrep -f 'scripts/supervisor_gpu2_v3.sh' >/dev/null; then
  echo 'GPU2 legacy service still owns this card; use the documented takeover stop first' >&2
  exit 2
fi
RUN="$ROOT/guards/gpu2-$(date +%Y%m%d-%H%M%S)"
rm -f "$ROOT/var/gpu2-ready"
exec "$PY" "$LOAD" --ready-file "$ROOT/var/gpu2-ready" --gpu 2 -- \
  "$PY" "$GUARD" --gpu 2 --out "$RUN" --timeout 0 --daemon \
  --no-kill-on-job-fault --ddr-launch-window-s 0 --orphan-tolerance-mib 1024 \
  --defer-bound-raise-on-load-window -- \
  env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 \
  PYTHONPATH="$ROOT/control:/home/debian/ac922-vllm/venv/lib/python3.11/site-packages" \
  "$PY" "$ROOT/control/gpu2_supervisor.py" --root "$ROOT"

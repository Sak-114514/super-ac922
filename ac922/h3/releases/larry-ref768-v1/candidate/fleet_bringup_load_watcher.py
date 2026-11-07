#!/usr/bin/env python3
"""Private adapter for the shared load watcher using fleet DDR accounting.

Only its DDR measurement function is replaced. The shared watcher keeps its
global load lock, dispatch/steady floors and settle policy unchanged.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path("/home/debian/research/h3-fleet-20261102")
CONTROL = ROOT / "control"
ORIGINAL = Path("/home/debian/research/prod-launch-phase2-20261101/watcher/bringup_load_watcher.py")
if str(CONTROL) not in sys.path:
    sys.path.insert(0, str(CONTROL))

from ddr_available import available_mib  # noqa: E402

spec = importlib.util.spec_from_file_location("h3_original_bringup_load_watcher", ORIGINAL)
if spec is None or spec.loader is None:
    raise ImportError(f"cannot load original load watcher from {ORIGINAL}")
watcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = watcher
spec.loader.exec_module(watcher)
# Keep the original lock, threshold values and settle state machine. Only the
# function used by gate/watch/hold/settle now matches the sampler and guard.
watcher.ddr_mib = available_mib


def main() -> int:
    result = watcher.main()
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())

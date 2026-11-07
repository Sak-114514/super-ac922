"""Bind the existing live physical-DDR admission measure to the sampler."""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
import time
from typing import Any


FLOOR_MIB = 8192


def bind_live_ddr(base_module: Any, control_root: Path) -> None:
    control = Path(control_root).resolve(strict=True)
    if str(control) not in sys.path:
        sys.path.insert(0, str(control))
    measure = importlib.import_module("ddr_available")
    available_mib = measure.available_mib
    node_values = measure.node_values

    def live_snapshot() -> dict[str, Any]:
        return {
            "nodes": [0, 8],
            "available_bound_mib": float(available_mib()),
            "floor_mib": FLOOR_MIB,
            "mode": "free_plus_clean_active_inactive_file_cache",
            "meminfo_kib": [node_values(0), node_values(8)],
            "hbm_nodes_counted": False,
            "measurement_unix": time.time(),
            "measurement_source": "live sysfs DDR nodes 0+8; dirty/shared excluded",
            "legacy_reclaim_proof_used": False,
        }

    live_snapshot._h3_fleet_ddr_mode = "free_plus_clean_active_inactive_file_cache"
    base_module._ddr_gate_snapshot = live_snapshot

#!/usr/bin/env python3
"""1s DDR availability monitor (diagnostic, read-only sysfs)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/debian/research/h3-fleet-20261102/control")
from ddr_available import available_mib as fleet_available_mib  # noqa: E402

sys.path.insert(0, "/home/user1/ac922-video-benchmark-v52-20261024/framework/scripts")
from ddr_gate import availability, node_memory_kib  # noqa: E402

PROFILE = "/home/debian/h3-clipproj-interop-20261028/ddr-validation-20261028/ddr-profile.json"
OUT = Path(sys.argv[1])
p = json.loads(Path(PROFILE).read_text())
with OUT.open("w") as stream:
    start = time.monotonic()
    while True:
        rows = [node_memory_kib(0), node_memory_kib(8)]
        conservative_bound = availability(rows, p)
        bound = fleet_available_mib()
        memfree = sum(r["MemFree"] for r in rows) / 1024
        clean = sum(max(0, r.get("FilePages", 0) - r.get("Shmem", 0)
                        - r.get("Dirty", 0) - r.get("Writeback", 0)) for r in rows) / 1024
        shmem = sum(r.get("Shmem", 0) for r in rows) / 1024
        stream.write(json.dumps({
            "t": round(time.monotonic() - start, 1), "bound_mib": round(bound, 1),
            "conservative_bound_mib": round(conservative_bound, 1),
            "mode": "free_plus_clean_active_inactive_file_cache",
            "memfree_mib": round(memfree, 1), "clean_mib": round(clean, 1),
            "shmem_mib": round(shmem, 1)}) + "\n")
        stream.flush()
        time.sleep(1)

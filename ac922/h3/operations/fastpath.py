#!/usr/bin/env python3
"""Read or switch the per-job production Larry fastpath policy."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from service.operations import operations_lock, read_json, write_json_atomic
from service.worker_runtime import profile_fastpath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "enable", "disable"))
    action = parser.parse_args().command
    path = ROOT / profile_fastpath.POLICY
    if action == "status":
        policy = read_json(path)
    else:
        with operations_lock(ROOT, f"fastpath-{action}"):
            policy = read_json(path)
            policy["enabled"] = action == "enable"
            if policy["enabled"]:
                profile_fastpath.verify_release(ROOT, policy)
            write_json_atomic(path, policy)
    print(json.dumps(policy, indent=2))


if __name__ == "__main__":
    main()

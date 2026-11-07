"""Invoke one canonical bundle refiner request on the existing Python actor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from client import load_enabled_backend, preflight, refine


def run(service_root: Path, legacy_root: Path, profile_id: str,
        bundle: Path, output_dir: Path) -> dict:
    policy, runtime, profile = load_enabled_backend(service_root, legacy_root, profile_id)
    preflight(policy, runtime, profile)
    return refine(policy, profile_id, bundle, output_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True,
                        help="existing h3-fleet-20261102 runtime root")
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    response = run(args.service_root, args.root, args.profile_id,
                   args.bundle, args.output_dir)
    print(json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""CPU-only recovery for a request whose guarded GPU stages already passed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import request_executor
import prepare_condition as api


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path,
                        help="existing request directory with request-state.json")
    parser.add_argument("--catalog", type=Path, default=api.default_catalog_path())
    parser.add_argument("--assets", type=Path, default=api.ASSETS_PATH)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--execute", action="store_true",
                      help="resume only CPU sampler capture, bundle finalization, and result.json")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.validate_only:
        state, request, profile, refs, _prepared = request_executor._validate_resume(
            out, args.catalog, args.assets)
        print(json.dumps({"status": "RESUME_PREFLIGHT_PASS_CPU_ONLY",
                          "request_id": request["request_id"],
                          "profile_id": profile["id"],
                          "condition_fingerprint": request["condition_fingerprint"],
                          "reference_count": len(refs),
                          "prior_gpu_stages": [row["name"] for row in state["stages"]
                                                if row.get("status") == "PASS" and row.get("log")],
                          "failed_capture_log": next(row["log"] for row in state["stages"]
                                                      if row.get("name") == "cpu_capture_seed_specific_noise")},
                         indent=2, ensure_ascii=False))
        return 0
    result = request_executor.resume_finalize(out, args.catalog, args.assets)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

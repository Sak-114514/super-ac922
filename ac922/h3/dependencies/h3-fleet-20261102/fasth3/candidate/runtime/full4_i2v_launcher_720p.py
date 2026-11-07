#!/usr/bin/env python3
"""Guarded entry point for the independent FastH3 Dense4 Ref2VA experiment.

The adapter is officially trained for T2VA only. This IMAGE-conditioned run is
an unsupported Ref2VA quality experiment; the launcher records four complete
sampler calls separately from first-block smoke runs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
from typing import Any

HERE = Path(__file__).resolve().parent
EXPECTED_GPU_UUID = "GPU-ac5b33c1-276d-c1ae-15a6-46f7894daefb"
EXPECTED_GPU_BDF = "00000004:05:00.0"
EXPECTED_POWER_CAP_W = 300
EXPECTED_FULL_CALLS = 4 * 50
EXPECTED_FOLD_BRANCHES = {name: 200 for name in ("q", "k", "v", "out", "fc1", "fc2")}


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load runtime module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _require_parent_guard() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible != EXPECTED_GPU_UUID:
        raise RuntimeError(
            f"Fast4 launcher requires the parent guard to expose only physical GPU1 UUID {EXPECTED_GPU_UUID}; "
            f"CUDA_VISIBLE_DEVICES={visible!r}"
        )
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("Fast4 launcher requires the parent guard's PCI_BUS_ID device ordering")


def _expected_fa_calls(args: argparse.Namespace) -> int:
    index = json.loads((args.input_bundle / "ref-latents.json").read_text())
    refs = index.get("references", [])
    cond_tokens = sum((int(item["latent_h"]) // 2) * (int(item["latent_w"]) // 2)
                      for item in refs)
    text_tokens = (args.input_bundle / "text_tags.bin").stat().st_size // 4
    manifest = json.loads((args.input_bundle / "sampler-manifest.json").read_text())
    latent_w, latent_h, latent_t = (int(manifest[key]) for key in ("latent_w", "latent_h", "latent_t"))
    sequence_tokens = (text_tokens + cond_tokens + 2 * 207
                       + latent_t * (latent_h // 2) * (latent_w // 2))
    chunks = (sequence_tokens + args.chunk_tokens - 1) // args.chunk_tokens
    model_calls = 1 if args.first_block_smoke_only else 4
    layers = 1 if args.first_block_smoke_only else 50
    return model_calls * layers * chunks


def _install_full4_intercept(candidate: Any) -> dict[str, Any]:
    """Route the real H3 block call to folded weights and count bypasses."""
    ordered = [Path(path).resolve() for path in candidate._module_paths()]
    if not ordered or ordered[0] != HERE.resolve():
        raise RuntimeError(f"candidate runtime path order is invalid: {ordered}")
    ordered_strings = [str(path) for path in ordered]
    sys.path[:] = ordered_strings + [item for item in sys.path if item not in set(ordered_strings)]
    import fold_fa1_support as support
    if Path(support.__file__).resolve() != (HERE / "fold_fa1_support.py").resolve():
        raise RuntimeError("Fast4 fold support resolved outside the candidate runtime")
    if support.ROUTE != "A":
        raise RuntimeError("Fast4 route must start from neutral route A before guarded activation")
    support.reset_trial_stats()
    support.set_route("B")
    pdmd2_calls = {"count": 0}
    import pdmd2_runtime
    original_pdmd2 = pdmd2_runtime.add_projection_delta

    def count_pdmd2(*args: Any, **kwargs: Any) -> Any:
        pdmd2_calls["count"] += 1
        return original_pdmd2(*args, **kwargs)

    count_pdmd2.__wrapped_original__ = original_pdmd2
    pdmd2_runtime.add_projection_delta = count_pdmd2
    original_run_path = candidate.runpy.run_path
    stats: dict[str, Any] = {
        "forward_h3_block0_calls": 0,
        "pdmd2_lora_dropped": 0,
        "lora_none_violations": 0,
        "route_at_sampler_end": None,
    }

    def run_path(path: Any, *, run_name: str | None = None,
                 init_globals: dict[str, Any] | None = None) -> dict[str, Any]:
        if run_name != "__main__" or Path(path).resolve() != Path(candidate.PROBE).resolve():
            return original_run_path(path, run_name=run_name, init_globals=init_globals)
        import h3_block0
        original_forward = h3_block0.forward_h3_block0

        def route_b_forward(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("lora") is not None:
                stats["lora_none_violations"] += 1
                raise RuntimeError("Fast4 main runtime unexpectedly supplied the legacy `lora` branch")
            if kwargs.get("pdmd2_lora") is None:
                raise RuntimeError("Fast4 real H3 block call did not carry its six-branch adapter")
            kwargs["pdmd2_lora"] = None
            stats["forward_h3_block0_calls"] += 1
            stats["pdmd2_lora_dropped"] += 1
            return original_forward(*args, **kwargs)

        h3_block0.forward_h3_block0 = route_b_forward
        try:
            return original_run_path(path, run_name=run_name, init_globals=init_globals)
        finally:
            stats["route_at_sampler_end"] = support.ROUTE
            h3_block0.forward_h3_block0 = original_forward

    candidate.runpy.run_path = run_path
    return {"support": support, "stats": stats, "pdmd2_calls": pdmd2_calls,
            "original_run_path": original_run_path, "original_pdmd2": original_pdmd2}


def _run(args: argparse.Namespace) -> int:
    _require_parent_guard()
    for path in (args.input_bundle / "sampler-manifest.json", args.refined_context,
                 args.refiner_manifest, args.fast4_prepared):
        if not path.exists():
            raise FileNotFoundError(path)
    os.environ.update(
        H3_I2V_BUNDLE=str(args.input_bundle.resolve()),
        H3_I2V_REFINED=str(args.refined_context.resolve()),
        H3_I2V_REFINER_MANIFEST=str(args.refiner_manifest.resolve()),
        FAST4_PREPARED=str(args.fast4_prepared.resolve()),
    )
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    candidate = _load_module(HERE / "i2v_sampler_launcher_720p.py",
                              "fasth3_fast4_i2v_sampler_launcher")
    registry = _install_full4_intercept(candidate)
    original_argv = sys.argv
    sys.argv = [str(candidate.__file__), "--output-dir", str(args.output_dir.resolve()),
                "--chunk-tokens", str(args.chunk_tokens), "--decode-rows", str(args.decode_rows),
                "--h3-query-tile", str(args.h3_query_tile), "--fast4-prepared",
                str(args.fast4_prepared.resolve())]
    if args.first_block_smoke_only:
        sys.argv.append("--first-block-smoke-only")
    sampler_failed = False
    try:
        return_code = int(candidate._main())
    except BaseException:
        sampler_failed = True
        return_code = 1
        traceback.print_exc()
    finally:
        sys.argv = original_argv
        candidate.runpy.run_path = registry["original_run_path"]
        registry["support"].bind_current_adapter(None)
        registry["support"].set_route("A")
        import pdmd2_runtime
        pdmd2_runtime.add_projection_delta = registry["original_pdmd2"]

    import torch
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    support = registry["support"]
    combo = support.harvest_trial_stats()
    support.FA_EVENT_PAIRS.clear()
    support.FOLD_EVENT_PAIRS.clear()
    calls = int(registry["stats"]["forward_h3_block0_calls"])
    expected_calls = 1 if args.first_block_smoke_only else EXPECTED_FULL_CALLS
    expected_fa_calls = _expected_fa_calls(args)
    expected_fold = {name: (1 if args.first_block_smoke_only else 200)
                     for name in EXPECTED_FOLD_BRANCHES}
    sampler_manifest_path = args.output_dir / "manifest.json"
    sampler_manifest = (json.loads(sampler_manifest_path.read_text())
                        if sampler_manifest_path.is_file() else {})
    expected_manifest_status = ("FAST4_FIRST_BLOCK_SMOKE_COMPLETE_STOPPED"
                                if args.first_block_smoke_only
                                else "REAL_FAST4_SAMPLER_FOUR_CALLS_COMPLETE_QUALITY_UNVERIFIED")
    checks = {
        "sampler_returncode": return_code,
        "sampler_failed": sampler_failed,
        "forward_h3_block0_calls": calls,
        "expected_forward_calls": expected_calls,
        "sampler_manifest_status": sampler_manifest.get("status"),
        "expected_sampler_manifest_status": expected_manifest_status,
        "sampler_manifest_model_calls": sampler_manifest.get("model_calls_started") if args.first_block_smoke_only
            else sampler_manifest.get("schedule", {}).get("model_calls"),
        "all_pdmd2_lora_branches_dropped": registry["stats"]["pdmd2_lora_dropped"] == calls,
        "pdmd2_runtime_calls": int(registry["pdmd2_calls"]["count"]),
        "no_legacy_lora_argument": registry["stats"]["lora_none_violations"] == 0,
        "route_at_sampler_end": registry["stats"]["route_at_sampler_end"],
        "fa1_available": combo["fa1_available"],
        "fa1_fallback_calls": combo["fa1_fallback_calls"],
        "fa_calls": combo["fa_calls"],
        "expected_fa1_calls": expected_fa_calls,
        "fold_branch_counts": combo["fold_branch_counts"],
        "expected_fold_branch_counts": expected_fold,
    }
    checks["verified"] = (
        return_code == 0 and not sampler_failed and calls == expected_calls
        and sampler_manifest.get("status") == expected_manifest_status
        and checks["sampler_manifest_model_calls"] == (1 if args.first_block_smoke_only else 4)
        and registry["stats"]["pdmd2_lora_dropped"] == calls
        and registry["pdmd2_calls"]["count"] == 0
        and registry["stats"]["lora_none_violations"] == 0
        and registry["stats"]["route_at_sampler_end"] == "B"
        and combo["fa1_available"] and combo["fa1_fallback_calls"] == 0
        and int(combo["fa_calls"].get("B", 0)) == expected_fa_calls
        and all(int(combo["fold_branch_counts"].get(key, 0)) == value
                for key, value in expected_fold.items())
    )
    report = {
        "schema": "h3-fast4-i2v-full-route-b-evidence-v1",
        "status": ("FAST4_FIRST_BLOCK_SMOKE_ROUTE_B_PASS" if checks["verified"] and args.first_block_smoke_only
                   else "FAST4_ROUTE_B_COMPLETE_QUALITY_UNVERIFIED" if checks["verified"]
                   else "FAST4_ROUTE_B_FAILED"),
        "official_scope": "FastH3 Preview v1 is T2VA only; Ref2VA IMAGE path remains unsupported",
        "parent_guard_contract": {"physical_gpu_index": 1, "uuid": EXPECTED_GPU_UUID,
                                  "pci_bus_id": EXPECTED_GPU_BDF,
                                  "power_limit_w": EXPECTED_POWER_CAP_W,
                                  "maximum_temperature_c": 65,
                                  "minimum_free_vram_mib": 256,
                                  "provider_reserve_mib": 512,
                                  "joint_qcache_reserve_mib": 448,
                                  "runtime_enforcement": "parent gpu1_guard_h3.py UUID/BDF/ECC/power/temp/VRAM/DDR monitor"},
        "sampler_manifest": str(args.output_dir / "manifest.json"),
        "four_step_first_block_smoke_only": args.first_block_smoke_only,
        "checks": checks,
        "route_b_runtime": combo,
    }
    report_path = args.output_dir.parent / (args.output_dir.name + "-fast4-route-b.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "report": str(report_path), "checks": checks}, indent=2), flush=True)
    return 0 if checks["verified"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", type=Path, required=True)
    parser.add_argument("--refined-context", type=Path, required=True)
    parser.add_argument("--refiner-manifest", type=Path, required=True)
    parser.add_argument("--fast4-prepared", type=Path,
                        default=Path(os.environ.get("FAST4_PREPARED", str(HERE.parent / "prepared" / "manifest.json"))))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-tokens", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--decode-rows", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--h3-query-tile", type=int, choices=(64, 128), default=64)
    parser.add_argument("--first-block-smoke-only", action="store_true")
    return _run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

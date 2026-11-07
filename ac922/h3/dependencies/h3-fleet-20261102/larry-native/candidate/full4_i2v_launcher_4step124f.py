#!/usr/bin/env python3
"""Run the complete same-seed 4-step x 50-layer 960x544x243f i2v sample (10.125 s) on combo route B.

Four-step 124f twin of ``full6_i2v_launcher_6step124f.py`` (2026-11-01): identical
machinery/env/argv (chunk-128, qt-64, reserve-448 as-run parity), only the
four-NFE gate trio replaces the six-call schedule and the adapter file is the
lightx2v ref2v_turbo_4step_v1.0_768p LoRA.

Private i2v fork: identical route-B machinery (LoRA fold, per-chunk PDMD2
bypass, private fa1-prefetch FA) driving the Ref2VA i2v sampler probe whose
input bundle carries encoder-v3 IMAGE condition latents.

B = LoRA folded once per matrix into the freshly decoded FP16 weights, every
per-chunk PDMD2 call bypassed (``pdmd2_lora=None`` rewritten at the real
``forward_h3_block0`` call site), and flash attention dispatched to the
private fa1-prefetch extension. The candidate launcher/probe are used exactly
as in the accepted first-block ABBA harness; the only difference is that the
interception rewrites kwargs for *every* block call and the sampler is allowed
to run to completion. The shared runtime tree, the canon flash-attention
install, and every ``*_original.py`` baseline stay untouched; route flags
return to A and the ``pdmd2_runtime`` symbol is restored afterwards. The
caller remains responsible for the approved single-GPU guard (GPU2 only).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CANDIDATE_LAUNCHER = HERE / "i2v_sampler_launcher_4step124f.py"
BASELINE_PROBE_COPY = HERE / "real_h3_native_1024x576_8step_sampler_gpu_probe_original.py"
SIDECAR_SUFFIX = "-native1024-i2v-qcache-sm70-sidecar.json"
ROUTE_REPORT_NAME = "full4-124f-i2v-route-b.json"

EXPECTED_FORWARD_CALLS = 4 * 50          # four-step 124f: 4 denoiser calls x 50 layers


def _expected_fa_calls_b() -> int:
    """4*50*ceil(total_sequence_tokens/128) from the active i2v bundle."""
    import math
    bundle = Path(os.environ["H3_I2V_BUNDLE"])
    index = json.loads((bundle / "ref-latents.json").read_text())
    cond = sum((int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2)
               for r in index["references"])
    text = (bundle / "text_tags.bin").stat().st_size // 4
    manifest = json.loads((bundle / "sampler-manifest.json").read_text())
    lw, lh, lt = int(manifest["latent_w"]), int(manifest["latent_h"]), int(manifest["latent_t"])
    audio = 2 * int(manifest["audio_length"])  # 10s-544p: 2*405 = 810 (124f twin hardcoded 2*207)
    video = lt * (lh // 2) * (lw // 2)
    total = text + cond + audio + video
    chunks = math.ceil(total / 512)  # r2 ref bundle (60x34 refs): total = 25,624 tok (4,449 text + 1,891 ref + 414 audio + 18,870 video);
    # ceil(25624/512) = 51 — was 53 with the 84x48 refs (27,118 tok; film2 as-run fa_calls B = 10,600); B = 51*50*4 = 10,200.
    # 243f-geometry twin of the same -1,494 ref-token delta: 45,364 -> 43,870 tok, divisor 89 -> 86 (see negctl_10s544p.py).
    return 4 * 50 * chunks
EXPECTED_FOLD_COUNTS = {"fc1": 200, "fc2": 200, "k": 200, "out": 200, "q": 200, "v": 200}

for path in (HERE,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import h3_fold_fa1_ab_runtime as ab_runtime


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _force_candidate_module_paths(candidate_launcher: Any) -> list[Path]:
    ordered = [Path(path).resolve() for path in candidate_launcher._module_paths()]
    if not ordered or ordered[0] != HERE.resolve():
        raise RuntimeError(f"candidate directory is not first in module search order: {ordered}")
    ordered_strings = [str(path) for path in ordered]
    sys.path[:] = ordered_strings + [item for item in sys.path if item not in set(ordered_strings)]
    return ordered


def _install_full8_intercept(candidate_launcher: Any, output_dir: Path) -> dict[str, Any]:
    """Patch runpy so the probe's whole run executes on route B with the
    per-chunk PDMD2 branch bypassed and counted."""
    module_path_order = _force_candidate_module_paths(candidate_launcher)
    import fold_fa1_support as support
    if Path(support.__file__).resolve() != (HERE / "fold_fa1_support.py").resolve():
        raise RuntimeError("combo support module did not resolve to this candidate directory")
    if support.ROUTE != "A":
        raise RuntimeError("combo support module must start on the default A route")
    import h3_attention_query_cache as qcache
    if Path(qcache.__file__).resolve() != (HERE / "h3_attention_query_cache.py").resolve():
        raise RuntimeError("combo run did not resolve its candidate-local chunk1024 Q-cache module")
    pdmd2_counter = ab_runtime._install_pdmd2_counter()

    real_run_path = candidate_launcher.runpy.run_path
    stats: dict[str, Any] = {"forward_h3_block0_calls": 0, "pdmd2_lora_dropped": 0,
                             "lora_none_violations": 0, "route_at_sampler_end": None}

    def full8_run_path(path: Any, *, run_name: str | None = None,
                       init_globals: dict[str, Any] | None = None) -> dict[str, Any]:
        if run_name == "h3_native1024_manifest_source_preflight":
            result = real_run_path(path, run_name=run_name, init_globals=init_globals)
            ab_runtime.configure_sampler_guard(result["_BASE"])
            return result
        if run_name != "__main__" or Path(path).resolve() != Path(candidate_launcher.PROBE).resolve():
            return real_run_path(path, run_name=run_name, init_globals=init_globals)

        import h3_block0
        original_forward = h3_block0.forward_h3_block0
        support_local = support

        def intercept_every_block(*forward_args: Any, **forward_kwargs: Any) -> Any:
            if forward_kwargs.get("lora") is not None:
                stats["lora_none_violations"] += 1
                raise RuntimeError("nativekeys lora unexpectedly non-None at interception")
            adapter = forward_kwargs.get("pdmd2_lora")
            if adapter is None:
                raise RuntimeError("official 8-step adapter (pdmd2_lora) missing from the real call")
            # Authoritative adapter binding for the decode-time fold (the probe
            # also binds in its layer loop; keep both in sync as in the ABBA).
            support_local.bind_current_adapter(adapter)
            forward_kwargs["pdmd2_lora"] = None
            stats["forward_h3_block0_calls"] += 1
            stats["pdmd2_lora_dropped"] += 1
            return original_forward(*forward_args, **forward_kwargs)

        h3_block0.forward_h3_block0 = intercept_every_block
        try:
            support_local.set_route("B")
            try:
                return real_run_path(path, run_name=run_name, init_globals=init_globals)
            finally:
                stats["route_at_sampler_end"] = support_local.ROUTE
        finally:
            h3_block0.forward_h3_block0 = original_forward
            support_local.set_route("A")
            support_local.bind_current_adapter(None)
            ab_runtime.restore_pdmd2_runtime()

    candidate_launcher.runpy.run_path = full8_run_path
    return {"support_module": support, "module_path_order": module_path_order,
            "real_run_path": real_run_path, "pdmd2_counter": pdmd2_counter,
            "intercept_stats": stats}


def _run(output_dir: Path) -> int:
    if not output_dir.is_absolute():
        raise ValueError("--output-dir must be an absolute fresh path")
    if not CANDIDATE_LAUNCHER.is_file() or not BASELINE_PROBE_COPY.is_file():
        raise FileNotFoundError("the combo candidate launcher or pristine baseline probe copy is missing")
    candidate = _load_module(CANDIDATE_LAUNCHER, "h3_native1024_fold_fa1_candidate_launcher_for_full8b")
    if "H3_I2V_BUNDLE" not in os.environ or "H3_I2V_REFINED" not in os.environ or "H3_I2V_REFINER_MANIFEST" not in os.environ:
        raise RuntimeError("H3_I2V_BUNDLE/H3_I2V_REFINED/H3_I2V_REFINER_MANIFEST must be exported")
    registry = _install_full8_intercept(candidate, output_dir)
    support = registry["support_module"]
    pdmd2_counter = registry["pdmd2_counter"]
    stats = registry["intercept_stats"]

    original_argv = sys.argv
    sys.argv = [str(CANDIDATE_LAUNCHER), "--output-dir", str(output_dir),
                "--chunk-tokens", "512"]
    sampler_failed = False
    try:
        result_code = int(candidate._main())
    except BaseException:
        sampler_failed = True
        result_code = 1
        traceback.print_exc()
    finally:
        sys.argv = original_argv
        candidate.runpy.run_path = registry["real_run_path"]
        support.set_route("A")
        support.bind_current_adapter(None)
        ab_runtime.restore_pdmd2_runtime()

    # --- route-B runtime evidence (single process, post-sampler) ----------
    import torch
    combo_stats: dict[str, Any] = {}
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    combo_stats = support.harvest_trial_stats()
    # Release the accumulated CUDA events; the JSON keeps the sums only.
    support.FA_EVENT_PAIRS.clear()
    support.FOLD_EVENT_PAIRS.clear()

    pdmd2_total = int(pdmd2_counter["count"])
    fa_calls = dict(combo_stats.get("fa_calls", {}))
    fold_counts = dict(combo_stats.get("fold_branch_counts", {}))
    checks = {
        "sampler_returncode": result_code,
        "pdmd2_calls_total": pdmd2_total,
        "pdmd2_calls_expected_B": 0,
        "pdmd2_bypass_ok": pdmd2_total == 0,
        "forward_h3_block0_calls": stats["forward_h3_block0_calls"],
        "forward_calls_expected": EXPECTED_FORWARD_CALLS,
        "forward_calls_ok": stats["forward_h3_block0_calls"] == EXPECTED_FORWARD_CALLS,
        "lora_none_violations": stats["lora_none_violations"],
        "pdmd2_lora_dropped": stats["pdmd2_lora_dropped"],
        "route_at_sampler_end": stats["route_at_sampler_end"],
        "route_flipped_back_to_A": support.ROUTE == "A",
        "fa_calls": fa_calls,
        "fa_calls_B_expected": _expected_fa_calls_b(),
        "fa_canon_calls_on_B": int(fa_calls.get("A", 0)),
        "fa1_fallback_calls": int(combo_stats.get("fa1_fallback_calls", -1)),
        "fa1_available": bool(combo_stats.get("fa1_available")),
        "fa1_load_error": support.FA1_LOAD_ERROR,
        "fold_branch_counts": fold_counts,
        "fold_counts_expected": EXPECTED_FOLD_COUNTS,
        "fold_counts_ok": fold_counts == EXPECTED_FOLD_COUNTS,
    }
    checks["all_route_b_gates_ok"] = bool(
        (not sampler_failed) and checks["pdmd2_bypass_ok"] and checks["forward_calls_ok"]
        and checks["lora_none_violations"] == 0 and checks["route_at_sampler_end"] == "B"
        and checks["fa_canon_calls_on_B"] == 0 and checks["fa1_fallback_calls"] == 0
        and checks["fa1_available"] and checks["fold_counts_ok"])

    route_report = {
        "schema": "h3-native1024-i2v-fold-fa1-combo-full4-124f-route-b-v1",
        "status": "FULL4_124F_ROUTE_B_OK" if checks["all_route_b_gates_ok"] else "FULL4_124F_ROUTE_B_FAILED",
        "route": "B (LoRA fold into decoded FP16 + per-chunk PDMD2 bypass via pdmd2_lora=None + private fa1-prefetch FA)",
        "checks": checks,
        "combo_stats": combo_stats,
        "harness_sources": {
            "launcher": {"path": str(Path(__file__).resolve()),
                         "sha256": sha256_file(Path(__file__).resolve())},
            "runtime": {"path": str(Path(ab_runtime.__file__).resolve()),
                        "sha256": sha256_file(Path(ab_runtime.__file__).resolve())},
            "combo_support": {"path": str(Path(support.__file__).resolve()),
                              "sha256": sha256_file(Path(support.__file__).resolve())},
            "lora_fold_core": {"path": str(HERE / "lora_fold_core.py"),
                               "sha256": sha256_file(HERE / "lora_fold_core.py")},
        },
    }
    (output_dir / ROUTE_REPORT_NAME).write_text(
        json.dumps(route_report, indent=2, allow_nan=False) + "\n")

    sidecar = output_dir.parent / (output_dir.name + SIDECAR_SUFFIX)
    if sidecar.is_file():
        report = json.loads(sidecar.read_text())
        report["full4_route_b"] = {
            "status": route_report["status"], "checks": checks,
            "route_report": str(output_dir / ROUTE_REPORT_NAME),
            "route_report_sha256": sha256_file(output_dir / ROUTE_REPORT_NAME),
        }
        with sidecar.open("w") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")

    print(json.dumps(route_report, indent=2), flush=True)
    return 0 if checks["all_route_b_gates_ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        return _run(args.output_dir)
    except BaseException:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    raise SystemExit(main())

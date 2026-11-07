"""Runtime helpers for the guarded fold+fa1 combo first-real-block ABBA.

Both routes share the exact same chunk1024 fused-QKV Q-cache code path, the
same model load, and the same real first-step first-layer input. The route
switch lives in ``fold_fa1_support`` (module-level flags, default A):

* A: current fastest path unchanged — per-chunk PDMD2 LoRA (the official
  8-step rank-128 adapter, effective_scale 1/16) plus the canon
  flash-attention extension.
* B: merged candidate — LoRA deltas folded once per matrix into the freshly
  decoded FP16 weights (``lora_fold_core.apply_fold_to_dense16``, adaptive
  tile rows bounded by ``fold_fa1_support.FOLD_TILE_BUDGET_BYTES``), every
  per-chunk PDMD2 call bypassed (this harness passes ``pdmd2_lora=None``;
  the /128 operation_scale cancels analytically inside the fold), and flash
  attention dispatched to the private fa1-prefetch extension (explicit
  fallback to canon if that .so could not be loaded — reported as a
  degraded fold-only B route).

This module is deliberately inert on import. The parent launcher binds the
validated sampler guard before the probe begins; it never selects a CUDA
device or launches work itself.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

MIB = 1 << 20
HIDDEN_SIZE = 5376
HEADS = 56
HEAD_DIM = 128
INNER_SIZE = HEADS * HEAD_DIM
TOKENS = 21881
CHUNK_TOKENS = 1024
EXPECTED_PDMD2_CALLS_A = 132  # 22 chunks * (q,k,v,out,fc1,fc2)
MIN_FREE_BYTES = 256 * MIB
MIN_DDR_BOUND_MIB = 8192
FOLD_K_BY_MATRIX = {"attn.qkv_proj": 5376, "attn.out_proj": 7168,
                    "mlp.fc1": 5376, "mlp.fc2": 14336}


class ABOnlyComplete(BaseException):
    """Private sentinel: stop the full sampler after the first-block ABBA."""


_CONFIG: dict[str, Any] = {}


def configure_sampler_guard(base_module: Any) -> None:
    required = ("_gpu_free", "_guard_free", "_ddr_gate_snapshot")
    if any(not callable(getattr(base_module, name, None)) for name in required):
        raise TypeError("sampler guard module does not expose the validated memory/DDR checks")
    _CONFIG["base_guard"] = base_module


def configure_dispatchers(*, launcher_module: Any, qcache_module: Any,
                          support_module: Any, output_dir: Path) -> None:
    """Bind the launcher (for preflight records), the shared Q-cache module,
    and the route-flag support module before the probe starts."""
    base_guard = _CONFIG.get("base_guard")
    _CONFIG.clear()
    if base_guard is not None:
        _CONFIG["base_guard"] = base_guard
    if not callable(getattr(qcache_module, "h3_attention_query_chunked_qcache", None)):
        raise TypeError("chunk1024 fused-QKV Q-cache entrypoint is missing")
    for counter in ("QKV_FUSED_BASE_CALLS", "NORM_ADALN_CALLS", "QUERY_CACHE_CALLS"):
        if not hasattr(qcache_module, counter):
            raise TypeError(f"Q-cache module counter {counter} is missing")
    if getattr(support_module, "ROUTE", None) != "A":
        raise RuntimeError("combo support module must be left on default route A")
    pdmd2_calls = _install_pdmd2_counter()
    _CONFIG.update({
        "launcher_module": launcher_module,
        "qcache_module": qcache_module,
        "support_module": support_module,
        "pdmd2_counter": pdmd2_calls,
        "output_dir": Path(output_dir).resolve(),
    })


def _install_pdmd2_counter() -> dict[str, int]:
    """Count pdmd2_runtime.add_projection_delta calls at runtime.

    QCACHE, h3_mlp_chunk, and h3_block0 all import the symbol inside their
    call bodies, so the wrap is effective for every per-chunk LoRA branch.
    The count is direct runtime evidence that route B skips them all.
    """
    import pdmd2_runtime
    original = pdmd2_runtime.add_projection_delta
    calls = {"count": 0}

    def counting_add_projection_delta(base: Any, x: Any, projection: Any,
                                      operation_scale: float = 1.0) -> Any:
        calls["count"] += 1
        return original(base, x, projection, operation_scale)

    counting_add_projection_delta.__wrapped_original__ = original
    pdmd2_runtime.add_projection_delta = counting_add_projection_delta
    return calls


def restore_pdmd2_runtime() -> None:
    import pdmd2_runtime
    wrapped = pdmd2_runtime.add_projection_delta
    original = getattr(wrapped, "__wrapped_original__", None)
    if original is not None:
        pdmd2_runtime.add_projection_delta = original


def _sha256_tensor_cpu(tensor: Any) -> str:
    digest = hashlib.sha256()
    for start in range(0, int(tensor.numel()), 1 << 20):
        part = tensor.reshape(-1)[start:start + (1 << 20)].contiguous()
        digest.update(memoryview(part.numpy()).cast("B"))
    return digest.hexdigest()


def compare_f32_outputs(reference_cpu: Any, candidate: Any, *, chunk_elements: int = 1 << 20) -> dict[str, Any]:
    """Compare complete FP32 outputs while moving only bounded slices to CPU."""
    import torch

    if reference_cpu.device.type != "cpu" or reference_cpu.dtype != torch.float32:
        raise TypeError("reference must be a CPU FP32 tensor")
    if candidate.device.type not in ("cpu", "cuda") or candidate.dtype != torch.float32:
        raise TypeError("candidate must be a CPU or CUDA FP32 tensor")
    if tuple(reference_cpu.shape) != tuple(candidate.shape):
        raise ValueError("A/B block output shapes differ")
    ref_flat = reference_cpu.reshape(-1)
    got_flat = candidate.detach().reshape(-1)
    ref_sq = 0.0
    diff_sq = 0.0
    max_abs = 0.0
    finite = True
    bitwise = True
    for start in range(0, int(ref_flat.numel()), int(chunk_elements)):
        stop = min(start + int(chunk_elements), int(ref_flat.numel()))
        ref = ref_flat[start:stop]
        got = got_flat[start:stop]
        if got.device.type == "cuda":
            got = got.to(device="cpu", non_blocking=False)
        if not bool(torch.isfinite(got).all()):
            finite = False
        delta = got - ref
        if delta.numel():
            max_abs = max(max_abs, float(delta.abs().max()))
        diff_sq += float(delta.double().square().sum())
        ref_sq += float(ref.double().square().sum())
        bitwise = bitwise and bool(torch.equal(ref.view(torch.int32), got.view(torch.int32)))
        del got, delta, ref
    rel_l2 = math.sqrt(diff_sq / ref_sq) if ref_sq > 0 else (0.0 if diff_sq == 0 else math.inf)
    return {"finite": finite, "bitwise_equal": bitwise,
            "relative_l2": rel_l2, "max_abs": max_abs,
            "elements": int(ref_flat.numel()),
            "reference_sha256": _sha256_tensor_cpu(reference_cpu)}


def _closure_value(fn: Callable[..., Any], variable_name: str) -> Any:
    code = getattr(fn, "__code__", None)
    closure = getattr(fn, "__closure__", None)
    if code is None or closure is None:
        raise TypeError("Q4 provider must retain its cache dictionaries in a Python closure")
    cells = dict(zip(code.co_freevars, closure))
    if variable_name not in cells:
        raise RuntimeError(f"Q4 provider closure has no {variable_name!r} cache")
    return cells[variable_name].cell_contents


def _counting_q4_provider(original: Callable[..., Any], counts: dict[str, Any]) -> Callable[..., Any]:
    def wrapped(x: Any, weight: Any, name: str, contract: Any) -> Any:
        logical_shape = getattr(weight, "logical_shape_nk", None)
        if logical_shape is None:
            logical_shape = tuple(weight.shape)
        rows = int(logical_shape[0])
        entry = counts.setdefault(name, {"calls": 0, "rows_by_call": []})
        entry["calls"] += 1
        entry["rows_by_call"].append(rows)
        return original(x, weight, name, contract)
    return wrapped


def _preflight_list() -> list[Any] | None:
    preflights = getattr(_CONFIG["launcher_module"], "qcache_preflights", None)
    return preflights if isinstance(preflights, list) else None


def _read_preflight_delta(start_length: int) -> int:
    preflights = _preflight_list()
    if preflights is None:
        return -1
    return len(preflights) - start_length


def _execute_trial(original: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any],
                   *, route: str, hidden_cpu: Any,
                   reference_cpu: Any | None, label: str,
                   output_dir: Path) -> tuple[Any, dict[str, Any]]:
    import torch
    import fold_fa1_support as support

    base_guard = _CONFIG["base_guard"]
    support.set_route(route)
    support.reset_trial_stats()
    # Authoritative adapter for this intercepted call: the real per-layer
    # pdmd2_lora argument feeds the fold in B trials (the probe also keeps
    # its layer-loop binding in sync for completeness).
    support.bind_current_adapter(kwargs.get("pdmd2_lora"))
    pdmd2_calls = _CONFIG["pdmd2_counter"]
    pdmd2_before = int(pdmd2_calls["count"])
    inputs = args[0]
    hidden = inputs.hidden
    if tuple(hidden.shape) != tuple(hidden_cpu.shape):
        raise ValueError("saved initial hidden shape changed between A/B trials")

    # The probe normally releases all Q4 projection tiles after one block.
    # Recreate that layer boundary for every repeated trial, including MLP tiles.
    provider = args[2]
    cache = _closure_value(provider, "weight_cache")
    cache_names = _closure_value(provider, "weight_cache_names")
    decode_checks = _closure_value(provider, "first_step_first_layer_checks")
    if not isinstance(cache, dict) or not isinstance(cache_names, dict):
        raise TypeError("unexpected real-sampler Q4 cache closure type")
    cache.clear()
    cache_names.clear()
    torch.cuda.empty_cache()

    restore_start = time.perf_counter()
    hidden.copy_(hidden_cpu)
    torch.cuda.synchronize(hidden.device)
    restore_seconds = time.perf_counter() - restore_start
    ddr_before = base_guard._ddr_gate_snapshot()
    if int(ddr_before["available_bound_mib"]) < MIN_DDR_BOUND_MIB:
        raise MemoryError("host DDR bound crossed the retained 8GiB floor before A/B trial")
    free_before = int(base_guard._guard_free(hidden.device, MIN_FREE_BYTES,
                                             f"{label} entry"))

    trial_args = list(args)
    trial_args[0] = replace(inputs, hidden=hidden)
    q4_counts: dict[str, Any] = {}
    trial_args[2] = _counting_q4_provider(provider, q4_counts)
    trial_kwargs = dict(kwargs)
    trial_kwargs["mlp_chunk_tokens"] = CHUNK_TOKENS
    trial_kwargs["attn_chunk_tokens"] = CHUNK_TOKENS
    trial_kwargs["attn_cache_layout"] = "bthd"
    if route == "B":
        # LoRA bypass: with pdmd2_lora None, QCACHE/h3_mlp_chunk/h3_block0 skip
        # every per-chunk adapter branch; the folded dense16 carries the delta.
        trial_kwargs["pdmd2_lora"] = None

    module = _CONFIG["qcache_module"]
    qkv_calls_before = int(getattr(module, "QKV_FUSED_BASE_CALLS", 0))
    norm_calls_before = int(getattr(module, "NORM_ADALN_CALLS", 0))
    cache_calls_before = int(getattr(module, "QUERY_CACHE_CALLS", 0))
    preflights = _preflight_list()
    preflight_start = len(preflights) if preflights is not None else -1

    event_start = torch.cuda.Event(enable_timing=True)
    event_stop = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(hidden.device)
    wall_start = time.perf_counter()
    event_start.record()
    output = original(*trial_args, **trial_kwargs)
    event_stop.record()
    torch.cuda.synchronize(hidden.device)
    wall_seconds = time.perf_counter() - wall_start
    event_ms = float(event_start.elapsed_time(event_stop))
    support.set_route("A")

    pdmd2_delta = int(pdmd2_calls["count"]) - pdmd2_before
    if route == "B" and pdmd2_delta != 0:
        raise RuntimeError(f"B route executed {pdmd2_delta} per-chunk PDMD2 calls; bypass failed")
    if route == "A" and pdmd2_delta != EXPECTED_PDMD2_CALLS_A:
        raise RuntimeError(f"A route executed {pdmd2_delta} PDMD2 calls, expected {EXPECTED_PDMD2_CALLS_A}")
    combo_stats = support.harvest_trial_stats()
    if route == "A" and (combo_stats["fold_branch_counts"]
                         or combo_stats["fa_calls"].get("B")
                         or combo_stats["fa1_fallback_calls"]):
        raise RuntimeError("A route unexpectedly folded LoRA or touched the fa1 path")
    if route == "B" and sorted(combo_stats["fold_branch_counts"]) != ["fc1", "fc2", "k", "out", "q", "v"]:
        raise RuntimeError(f"B route fold branch set wrong: {combo_stats['fold_branch_counts']}")
    if route == "B" and combo_stats["fa_calls"].get("A"):
        raise RuntimeError("B route unexpectedly dispatched canon flash attention")

    if not isinstance(output, torch.Tensor) or tuple(output.shape) != tuple(hidden.shape):
        raise ValueError(f"{label} returned invalid block output shape")
    if output.dtype != torch.float32 or not bool(torch.isfinite(output).all()):
        raise FloatingPointError(f"{label} block output is not finite FP32")
    free_after = int(base_guard._guard_free(hidden.device, MIN_FREE_BYTES,
                                            f"{label} exit"))
    ddr_after = base_guard._ddr_gate_snapshot()
    if int(ddr_after["available_bound_mib"]) < MIN_DDR_BOUND_MIB:
        raise MemoryError("host DDR bound crossed the retained 8GiB floor after A/B trial")
    if reference_cpu is None:
        comparison = {"finite": True, "bitwise_equal": None, "relative_l2": None,
                      "max_abs": None, "elements": int(output.numel()),
                      "reference_sha256": None}
    else:
        comparison = compare_f32_outputs(reference_cpu, output, chunk_elements=1 << 20)
    output_cpu = output.detach().to(device="cpu", non_blocking=False).contiguous()
    row = {
        "label": label, "route": route, "chunk_tokens": CHUNK_TOKENS,
        "cuda_event_ms": event_ms, "call_wall_seconds": wall_seconds,
        "restore_wall_seconds": restore_seconds,
        "output_finite_fp32": True, **comparison,
        "q4_projection_calls": q4_counts,
        "pdmd2_per_chunk_calls_delta": pdmd2_delta,
        "fold_fa1_stats": combo_stats,
        "qkv_fused_base_calls_delta": int(getattr(module, "QKV_FUSED_BASE_CALLS", 0)) - qkv_calls_before,
        "norm_adaln_calls_delta": int(getattr(module, "NORM_ADALN_CALLS", 0)) - norm_calls_before,
        "qcache_calls_delta": int(getattr(module, "QUERY_CACHE_CALLS", 0)) - cache_calls_before,
        "qcache_preflight_delta": _read_preflight_delta(preflight_start),
        "direct_q4_first_step_first_layer_row_checks": [dict(value) for value in decode_checks.values()],
        "gpu_free_before_bytes": free_before,
        "gpu_free_after_bytes": free_after,
        "host_ddr_bound_before_mib": int(ddr_before["available_bound_mib"]),
        "host_ddr_bound_after_mib": int(ddr_after["available_bound_mib"]),
    }
    return output_cpu, row


def run_abba_or_raise(original: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run warm A/B plus measured A/B/B/A/A/B/B/A on the real first-layer hidden."""
    import torch
    import fold_fa1_support as support

    if _CONFIG.get("finished"):
        return original(*args, **kwargs)
    if not _CONFIG.get("support_module"):
        raise RuntimeError("combo dispatchers were not installed before the sampler")
    if not args:
        raise ValueError("expected H3BlockInputs as the first argument")
    inputs = args[0]
    hidden = getattr(inputs, "hidden", None)
    if not isinstance(hidden, torch.Tensor) or hidden.device.type != "cuda":
        raise TypeError("A/B interception requires the real CUDA block-boundary hidden")
    if tuple(hidden.shape) != (TOKENS, HIDDEN_SIZE) or hidden.dtype != torch.float32:
        raise ValueError(f"unexpected first-step hidden shape/dtype: {tuple(hidden.shape)} {hidden.dtype}")
    if not hidden.is_contiguous() or not bool(torch.isfinite(hidden).all()):
        raise ValueError("real first-step hidden must be finite contiguous FP32")
    if tuple(getattr(args[1].qkv_q4, "logical_shape_nk", ())) != (3 * INNER_SIZE, HIDDEN_SIZE):
        raise ValueError("first transformer layer has unexpected contiguous QKV descriptor shape")
    if kwargs.get("lora") is not None:
        raise RuntimeError("nativekeys/Turbo runtime LoRA unexpectedly active in this path")
    if kwargs.get("pdmd2_lora") is None:
        raise RuntimeError("official 8-step adapter (pdmd2_lora) missing from the real call")

    base_guard = _CONFIG.get("base_guard")
    if base_guard is None:
        raise RuntimeError("validated sampler memory guard was not bound")
    ddr_snapshot = base_guard._ddr_gate_snapshot()
    if int(ddr_snapshot["available_bound_mib"]) < MIN_DDR_BOUND_MIB:
        raise MemoryError("host DDR bound below retained 8GiB floor before saving hidden")
    hidden_cpu = hidden.detach().to(device="cpu", non_blocking=False).contiguous()
    if int(hidden_cpu.numel() * hidden_cpu.element_size()) > 512 * MIB:
        raise MemoryError("real block-boundary CPU snapshot exceeded its 512MiB bound")

    output_dir = Path(_CONFIG.get("output_dir", "."))
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    reference_cpu = None
    candidate_cpu = None
    results_path = output_dir / "first-block-abba.json"

    # Warm both routes once; excluded from timing stats.
    for route, label in (("A", "warm_A"), ("B", "warm_B")):
        output_cpu, warm_row = _execute_trial(
            original, args, kwargs, route=route, hidden_cpu=hidden_cpu,
            reference_cpu=None, label=label, output_dir=output_dir)
        warm_row["excluded_from_summary"] = True
        rows.append(warm_row)
        del output_cpu
        results_path.write_text(json.dumps({"status": "RUNNING", "trials": rows}, indent=2) + "\n")

    # Measured order: ABBA x2 (8 measured trials), same CPU snapshot each time.
    measured_order = (("A", "A1"), ("B", "B1"), ("B", "B2"), ("A", "A2"),
                      ("A", "A3"), ("B", "B3"), ("B", "B4"), ("A", "A4"))
    for route, label in measured_order:
        output_cpu, row = _execute_trial(
            original, args, kwargs, route=route, hidden_cpu=hidden_cpu,
            reference_cpu=reference_cpu, label=label, output_dir=output_dir)
        if label == "A1":
            reference_cpu = output_cpu
            row["comparison_to_A1"] = {"bitwise_equal": True, "relative_l2": 0.0,
                                       "max_abs": 0.0, "reference_sha256": _sha256_tensor_cpu(reference_cpu)}
        else:
            row["comparison_to_A1"] = {
                "finite": row["finite"],
                "bitwise_equal": row["bitwise_equal"],
                "relative_l2": row["relative_l2"],
                "max_abs": row["max_abs"],
                "reference_sha256": row["reference_sha256"],
            }
        if label == "B1":
            candidate_cpu = output_cpu
        elif label.startswith("B") and candidate_cpu is not None:
            row["comparison_to_B1"] = compare_f32_outputs(candidate_cpu, output_cpu,
                                                          chunk_elements=1 << 20)
        rows.append(row)
        results_path.write_text(json.dumps({"status": "RUNNING", "trials": rows}, indent=2) + "\n")
        if label not in ("A1", "B1"):
            del output_cpu

    measured = [row for row in rows if not row.get("excluded_from_summary")]
    times_a = [float(row["cuda_event_ms"]) for row in measured if row["route"] == "A"]
    times_b = [float(row["cuda_event_ms"]) for row in measured if row["route"] == "B"]
    median_a = statistics.median(times_a)
    median_b = statistics.median(times_b)
    fold_by_branch: dict[str, list[float]] = {}
    for row in measured:
        if row["route"] != "B":
            continue
        for branch, ms in row["fold_fa1_stats"]["fold_event_ms_by_branch"].items():
            fold_by_branch.setdefault(branch, []).append(float(ms))
    fa_a_ms = [row["fold_fa1_stats"]["fa_event_ms_by_route"].get("A", 0.0)
               for row in measured if row["route"] == "A"]
    fa_b_ms = [row["fold_fa1_stats"]["fa_event_ms_by_route"].get("B", 0.0)
               for row in measured if row["route"] == "B"]
    b_equiv = [row for row in measured if row["route"] == "B"]
    fallback_total = sum(row["fold_fa1_stats"]["fa1_fallback_calls"] for row in measured)
    fa1_available = all(row["fold_fa1_stats"]["fa1_available"] for row in rows)
    summary = {
        "status": "AB_ONLY_COMPLETE",
        "scope": "one real first-step transformer block; no remaining layers, FinalLayer, Euler, VAE, or full 8-step run",
        "routes": {
            "A": "chunk1024 fused-QKV + per-chunk PDMD2 LoRA (official 8-step adapter, effective_scale 1/16) + canon _h3_flashattn_C",
            "B": "chunk1024 fused-QKV + LoRA folded into decoded FP16 weights (adaptive tile, budget 84MiB) + per-chunk PDMD2 bypass (pdmd2_lora=None) + private fa1-prefetch FA",
        },
        "same_hidden_snapshot": True,
        "hidden_shape": list(hidden.shape), "hidden_dtype": str(hidden.dtype),
        "hidden_sha256": _sha256_tensor_cpu(hidden_cpu),
        "hidden_snapshot_bytes": int(hidden_cpu.numel() * hidden_cpu.element_size()),
        "layer_qkv_rows": 3 * INNER_SIZE, "layer_hidden_width": HIDDEN_SIZE,
        "nativekeys_turbo_rank64_active": False,
        "nativekeys_evidence": "forward_h3_block0 called with lora=None (asserted at interception); only the official 8-step rank-128 adapter (pdmd2_lora path) is active, so no nativekeys fold is required",
        "pdmd2_per_chunk_calls": {"A": EXPECTED_PDMD2_CALLS_A, "B": 0},
        "fold_tile": {"budget_bytes": int(support.FOLD_TILE_BUDGET_BYTES),
                      "rows_min": int(support.FOLD_TILE_ROWS_MIN),
                      "rows_max": int(support.FOLD_TILE_ROWS_MAX),
                      "rows_by_matrix_K": {name: support.fold_tile_rows_for(k)
                                           for name, k in sorted(FOLD_K_BY_MATRIX.items())}},
        "fold_workspace_preflight_bytes_by_matrix": {
            name: support.fold_workspace_bytes(k) for name, k in sorted(FOLD_K_BY_MATRIX.items())},
        "fa1_status": {"available": bool(fa1_available),
                       "path": support.FA1_PATH, "sha256": support.FA1_SHA256,
                       "load_error": support.FA1_LOAD_ERROR,
                       "canon_fallback_calls_across_trials": int(fallback_total),
                       "degraded_to_fold_only": bool(fallback_total or not fa1_available)},
        "minimum_gpu_free_floor_bytes": MIN_FREE_BYTES,
        "minimum_host_ddr_bound_mib": MIN_DDR_BOUND_MIB,
        "median_cuda_event_ms": {"A_chunk1024_perchunk_lora_canon_fa": median_a,
                                 "B_chunk1024_fold_bypass_fa1": median_b},
        "speedup_A_over_B": median_a / median_b if median_b else None,
        "delta_ms_A_minus_B": median_a - median_b,
        "fold_event_ms_by_branch_median": {branch: statistics.median(values)
                                           for branch, values in sorted(fold_by_branch.items())},
        "fold_event_ms_total_median": statistics.median(
            [sum(row["fold_fa1_stats"]["fold_event_ms_by_branch"].values())
             for row in measured if row["route"] == "B"]),
        "fa_event_ms_median": {"A_canon": statistics.median(fa_a_ms) if fa_a_ms else None,
                               "B_fa1": statistics.median(fa_b_ms) if fa_b_ms else None},
        "fa_calls_per_trial": {"A": measured[0]["fold_fa1_stats"]["fa_calls"].get("A"),
                               "B": measured[1]["fold_fa1_stats"]["fa_calls"].get("B")},
        "b_output_vs_a1_relative_l2": [row["comparison_to_A1"]["relative_l2"] for row in b_equiv],
        "b_output_vs_a1_max_abs": [row["comparison_to_A1"]["max_abs"] for row in b_equiv],
        "b_output_all_finite": all(row["finite"] for row in b_equiv),
        "a_output_bitwise_reproducible": all(
            row["comparison_to_A1"]["bitwise_equal"] for row in measured
            if row["route"] == "A" and row["label"] != "A1"),
        "b_output_bitwise_reproducible": all(
            row.get("comparison_to_B1", {}).get("bitwise_equal", True) for row in b_equiv
            if row["label"] != "B1"),
        "trials": rows,
        "q4_projection_cache_reset_each_trial": True,
        "postrun_minimum_free_checked": True,
        "complete_block_output_reference_sha256": _sha256_tensor_cpu(reference_cpu),
        "candidate_first_output_sha256": _sha256_tensor_cpu(candidate_cpu) if candidate_cpu is not None else None,
    }
    results_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    provider = args[2]
    cache = _closure_value(provider, "weight_cache")
    cache_names = _closure_value(provider, "weight_cache_names")
    cache.clear()
    cache_names.clear()
    torch.cuda.empty_cache()
    hidden.copy_(hidden_cpu)
    torch.cuda.synchronize(hidden.device)
    support.set_route("A")
    support.bind_current_adapter(None)
    summary["cleanup"] = {
        "restored_initial_hidden": True,
        "q4_tile_cache_cleared": not cache and not cache_names,
        "route_flags_reset_to_A": not (support.FOLD_LORA or support.USE_FA1),
        "gpu_free_after_cleanup_bytes": int(_CONFIG["base_guard"]._guard_free(
            hidden.device, MIN_FREE_BYTES, "first-block ABBA cleanup")),
        "host_ddr_bound_after_mib": int(_CONFIG["base_guard"]._ddr_gate_snapshot()["available_bound_mib"]),
    }
    if summary["cleanup"]["host_ddr_bound_after_mib"] < MIN_DDR_BOUND_MIB:
        raise MemoryError("host DDR bound crossed the retained 8GiB floor during A/B cleanup")
    results_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _CONFIG["finished"] = True
    # The probe's 8-step loop must stop here by design.
    raise ABOnlyComplete(str(results_path))


def cpu_contract_smoke() -> dict[str, Any]:
    """CPU-only contract checks for the combo harness ordering and counters."""
    import torch
    from types import SimpleNamespace

    import fold_fa1_support as support
    import lora_fold_core

    order = ("A", "B", "B", "A", "A", "B", "B", "A")
    if len(order) != 8 or order[:4] != ("A", "B", "B", "A") or order[4:] != ("A", "B", "B", "A"):
        raise AssertionError("measured trial order is not ABBA x2")
    if EXPECTED_PDMD2_CALLS_A != 132:
        raise AssertionError("A-route PDMD2 per-chunk call count changed")
    support.set_route("A")
    if support.FOLD_LORA or support.USE_FA1 or support.ROUTE != "A":
        raise AssertionError("route A must leave both B flags off")
    support.set_route("B")
    if not (support.FOLD_LORA and support.USE_FA1 and support.ROUTE == "B"):
        raise AssertionError("route B must enable fold and fa1 flags")
    support.set_route("A")

    # Adaptive fold tile: every matrix keeps its delta temporaries in budget.
    for name, k in FOLD_K_BY_MATRIX.items():
        tile = support.fold_tile_rows_for(k)
        if not (support.FOLD_TILE_ROWS_MIN <= tile <= support.FOLD_TILE_ROWS_MAX):
            raise AssertionError(f"tile rows out of clamp for {name} K={k}: {tile}")
        workspace = support.fold_workspace_bytes(k)
        if workspace > support.FOLD_TILE_BUDGET_BYTES + 20 * (1 << 20):
            raise AssertionError(f"fold workspace too large for {name} K={k}: {workspace}")
    if support.fold_tile_rows_for(28672) >= 4096:
        raise AssertionError("wide-K mlp.fc2 must shrink its fold tile below the 4096 default")

    # CPU fold-vs-reference numerics: the fold must reproduce the per-chunk
    # PDMD2 delta (pdmd2_runtime arithmetic mirrored by
    # lora_fold_core.reference_delta_output) within F16 weight rounding.
    generator = torch.Generator().manual_seed(20261030)
    rows, k_dim, rank, tokens = 96, 64, 8, 24
    dense16 = (torch.randn((rows, k_dim), generator=generator) * 0.05).to(torch.float16)
    dense16_a = dense16.clone()
    dense16_b = dense16.clone()
    up = (torch.randn((rows, rank), generator=generator) * 0.05).to(torch.bfloat16)
    down = (torch.randn((rank, k_dim), generator=generator) * 0.05).to(torch.bfloat16)
    x = torch.randn((tokens, k_dim), generator=generator)
    strength = 0.0625
    scale = 1.0 / 128.0
    reference = lora_fold_core.reference_delta_output(x, up, down, strength, scale)
    lora_fold_core.apply_fold_to_dense16(dense16_b, up, down, strength, tile_rows=32)
    # Compose the expected result tile-by-tile with the same partitioning the
    # fold uses, so BLAS summation order matches and F16 rounding is exact.
    expected_b = dense16_a.clone()
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        tile_delta = lora_fold_core.fold_delta(up[start:end], down, strength)
        expected_b[start:end] += tile_delta.to(torch.float16)
    if not torch.equal(dense16_b, expected_b):
        raise AssertionError("apply_fold_to_dense16 disagrees with tile-matched fold_delta composition")
    out_a = (x @ dense16_a.float().t()) + reference
    out_b = (x @ dense16_b.float().t())
    rel = lora_fold_core.relative_l2(out_b, out_a)
    if not math.isfinite(rel) or rel > 1e-3:
        raise AssertionError(f"folded-vs-per-chunk relative L2 too large on CPU: {rel}")
    if lora_fold_core.relative_l2(out_b, out_a) <= 0.0:
        raise AssertionError("folded and reference outputs unexpectedly identical")

    # Segment mapping: a fake qkv adapter folds exactly its q/k/v row windows.
    inner = 32
    fake_qkv = SimpleNamespace(
        q=SimpleNamespace(up=torch.randn((inner, rank), generator=generator).to(torch.bfloat16),
                          down=down, effective_scale=strength, module="q"),
        k=SimpleNamespace(up=torch.randn((inner, rank), generator=generator).to(torch.bfloat16),
                          down=down, effective_scale=strength, module="k"),
        v=SimpleNamespace(up=torch.randn((inner, rank), generator=generator).to(torch.bfloat16),
                          down=down, effective_scale=strength, module="v"),
        out=SimpleNamespace(up=torch.randn((4, rank), generator=generator).to(torch.bfloat16),
                            down=torch.randn((rank, rows), generator=generator).to(torch.bfloat16),
                            effective_scale=strength, module="out"),
        fc1=SimpleNamespace(up=torch.randn((8, rank), generator=generator).to(torch.bfloat16),
                            down=down, effective_scale=strength, module="fc1"),
        fc2=SimpleNamespace(up=torch.randn((4, rank), generator=generator).to(torch.bfloat16),
                            down=torch.randn((rank, 8), generator=generator).to(torch.bfloat16),
                            effective_scale=strength, module="fc2"))
    qkv_dense = torch.zeros((3 * inner, k_dim), dtype=torch.float16)
    support.set_route("B")
    support.bind_current_adapter(fake_qkv)
    folded = support.fold_dense16_branches(qkv_dense, "attn.qkv_proj", 0, 3 * inner)
    support.bind_current_adapter(None)
    support.set_route("A")
    if folded != ["q", "k", "v"]:
        raise AssertionError(f"qkv fold branch order wrong: {folded}")
    manual = torch.cat([
        lora_fold_core.fold_delta(fake_qkv.q.up, fake_qkv.q.down, strength).to(torch.float16),
        lora_fold_core.fold_delta(fake_qkv.k.up, fake_qkv.k.down, strength).to(torch.float16),
        lora_fold_core.fold_delta(fake_qkv.v.up, fake_qkv.v.down, strength).to(torch.float16),
    ], dim=0)
    if not torch.equal(qkv_dense, manual):
        raise AssertionError("qkv segment fold does not match manual per-branch fold")
    if support.fold_dense16_branches(qkv_dense, "attn.qkv_proj", 0, 3 * inner) is not None:
        raise AssertionError("fold must be a no-op (None) on route A")
    if torch.cuda.is_initialized():
        raise AssertionError("CPU contract smoke initialized CUDA")
    return {"status": "CPU_CONTRACT_PASS", "gpu_used": False,
            "measured_order": list(order),
            "expected_pdmd2_calls_A": EXPECTED_PDMD2_CALLS_A,
            "expected_pdmd2_calls_B": 0,
            "fold_tile_rows_by_matrix_K": {name: support.fold_tile_rows_for(k)
                                           for name, k in sorted(FOLD_K_BY_MATRIX.items())},
            "fold_workspace_bytes_by_matrix": {name: support.fold_workspace_bytes(k)
                                               for name, k in sorted(FOLD_K_BY_MATRIX.items())},
            "fold_vs_perchunk_cpu_relative_l2": float(rel)}

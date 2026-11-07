"""Opt-in bindings and paired block screening for the isolated launcher."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import math
from pathlib import Path
from statistics import median


# Activation reuse, FP32 writeback, K/V store, MLP input store, early release,
# and the number of projection chunks in a single FlashAttention window.
VARIANTS = {
    "baseline": (False, False, False, False, False, 1),
    "reuse": (True, False, False, False, False, 1),
    "writeback": (False, True, False, False, False, 1),
    "kv-store": (False, False, True, False, False, 1),
    "combined": (True, True, True, False, False, 1),
    "mlp-input": (False, False, False, True, False, 1),
    "early-release": (False, False, False, False, True, 1),
    "combined-v2": (True, True, True, True, True, 1),
    "fa-window": (False, False, False, False, False, 4),
    "combined-v2-fa-window": (True, True, True, True, True, 4),
}
HERE = Path(__file__).resolve().parent


def expected_fa_calls_per_block(tokens, projection_chunk, variant):
    """Count real FA launches for the isolated trial's route receipt."""
    if tokens <= 0 or projection_chunk <= 0:
        raise ValueError("positive token and projection chunk counts required")
    width = projection_chunk * VARIANTS[variant][-1]
    return (tokens + width - 1) // width


def _load_trial(name):
    spec = importlib.util.spec_from_file_location(f"_h3_trial_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _invoke(trial, live, name, counters, args, kwargs):
    for counter in counters:
        setattr(trial, counter, getattr(live, counter))
    try:
        return getattr(trial, name)(*args, **kwargs)
    finally:
        for counter in counters:
            setattr(live, counter, getattr(trial, counter))


@contextmanager
def bind_variant(mlp, qcache, norm_adaln, variant, *, writeback_op=None, kv_store_op=None,
                 window_receipt=None, projection_scale=None):
    """Bind after the original launcher verifies sources and installs its guards.

    Use in one private worker with serialized block calls. The approved qcache
    wrapper continues to supply preflight and norm callbacks. The MLP binding
    receives the same counted norm used by that worker's original launcher.
    """
    reuse, writeback, kv_store, mlp_input, early_release, fa_windows = VARIANTS[variant]
    if (writeback and writeback_op is None) or ((kv_store or mlp_input) and kv_store_op is None):
        raise ValueError("this variant requires the trial native library")
    if variant == "baseline":
        yield
        return

    mlp_name = "h3_swiglu_mlp_chunked"
    qcache_name = "h3_attention_query_chunked_qcache"
    original_mlp = getattr(mlp, mlp_name)
    original_qcache = getattr(qcache, qcache_name)
    trial_mlp = _load_trial("h3_mlp_chunk") if reuse or writeback or mlp_input or early_release else None
    trial_qcache = _load_trial("h3_attention_query_cache") if writeback or kv_store or fa_windows != 1 else None

    def mlp_call(*args, **kwargs):
        kwargs.update(norm_adaln_fn=norm_adaln, reuse_activation=reuse,
                      writeback=writeback_op if writeback else None,
                      input_scale_store=kv_store_op if mlp_input else None,
                      release_fc1_early=early_release)
        return _invoke(trial_mlp, mlp, mlp_name, ("_SM70_SILU_CALLS",), args, kwargs)

    def qcache_call(*args, **kwargs):
        kwargs.update(writeback=writeback_op if writeback else None,
                      kv_scale_store=kv_store_op if kv_store else None,
                      fa_window_chunks=fa_windows, projection_scale=projection_scale)
        counters = ("QUERY_CACHE_CALLS", "NORM_ADALN_CALLS", "QKV_FUSED_BASE_CALLS")
        if window_receipt is None:
            return _invoke(trial_qcache, qcache, qcache_name, counters, args, kwargs)

        class WideWindowUnavailable(Exception):
            pass

        preflight = kwargs["q_cache_preflight"]

        def checked_preflight(q_bytes, *, additional_workspace_bytes=0):
            if not additional_workspace_bytes:
                return preflight(q_bytes)
            try:
                return preflight(q_bytes, additional_workspace_bytes=additional_workspace_bytes)
            except MemoryError as error:
                # This callback is reached before any Q/K/V allocation. A CUDA
                # or later allocation failure still propagates without retry.
                raise WideWindowUnavailable from error

        if fa_windows == 4:
            kwargs["q_cache_preflight"] = checked_preflight
        try:
            result = _invoke(trial_qcache, qcache, qcache_name, counters, args, kwargs)
        except WideWindowUnavailable:
            kwargs.update(fa_window_chunks=1, q_cache_preflight=preflight)
            result = _invoke(trial_qcache, qcache, qcache_name, counters, args, kwargs)
        tokens = int(kwargs["hidden"].shape[0])
        if window_receipt.setdefault("sequence_tokens", tokens) != tokens:
            raise RuntimeError("fastpath received inconsistent sequence lengths across layers")
        group = str(kwargs["fa_window_chunks"])
        counts = window_receipt.setdefault("window_layers", {})
        counts[group] = counts.get(group, 0) + 1
        return result

    if trial_qcache is not None:
        trial_qcache.SM70_RMSROPE = qcache.SM70_RMSROPE
    try:
        if trial_mlp is not None:
            setattr(mlp, mlp_name, mlp_call)
        if trial_qcache is not None:
            setattr(qcache, qcache_name, qcache_call)
        yield
    finally:
        setattr(mlp, mlp_name, original_mlp)
        setattr(qcache, qcache_name, original_qcache)


def paired_block_screen(run_case, variant="combined", *, baseline_variant="baseline",
                        minimum_gain=0.02, minimum_fa_gain=None):
    """Run two warmups and one ABBA round via an existing guarded block replay.

    run_case(name) restores the same hidden input and per-layer cache state,
    times only the synchronized block, and returns a mapping with seconds,
    output_sha256, finite and guards_passed. Host transfers and hashing are
    outside its timing. This helper never starts a sampler or a device.
    An FA gate also requires the callback to supply synchronized fa_seconds.
    """
    if variant not in VARIANTS or baseline_variant not in VARIANTS or variant == baseline_variant:
        raise ValueError("choose two distinct trial variants")
    if not 0 < minimum_gain < 1:
        raise ValueError("minimum_gain must be a fraction between zero and one")
    if minimum_fa_gain is not None and not 0 < minimum_fa_gain < 1:
        raise ValueError("minimum_fa_gain must be a fraction between zero and one")
    rows = []
    expected = None
    order = (baseline_variant, variant, baseline_variant, variant, variant, baseline_variant)
    for index, name in enumerate(order):
        row = dict(run_case(name), variant=name, warmup=index < 2)
        rows.append(row)
        duration = float(row["seconds"])
        digest = row["output_sha256"]
        if (not row["guards_passed"] or not row["finite"] or not math.isfinite(duration)
                or duration <= 0 or not isinstance(digest, str) or len(digest) != 64):
            return {"status": "stop_guard_or_invalid_result", "trials": rows}
        row["seconds"] = duration
        if minimum_fa_gain is not None:
            fa_duration = float(row.get("fa_seconds", math.nan))
            if not math.isfinite(fa_duration) or fa_duration <= 0:
                return {"status": "stop_invalid_fa_timing", "trials": rows}
            row["fa_seconds"] = fa_duration
        if expected is None:
            expected = digest
        if digest != expected:
            return {"status": "stop_bitwise_mismatch", "trials": rows}

    measured = rows[2:]
    baseline = median(row["seconds"] for row in measured if row["variant"] == baseline_variant)
    trial = median(row["seconds"] for row in measured if row["variant"] == variant)
    gain = 1.0 - trial / baseline
    result = {"status": "block_gate_pass" if gain >= minimum_gain else "stop_small_gain",
              "trials": rows, "baseline_s": baseline, "trial_s": trial,
              "fraction_saved": gain, "minimum_gain": minimum_gain}
    if minimum_fa_gain is not None:
        base_fa = median(row["fa_seconds"] for row in measured if row["variant"] == baseline_variant)
        trial_fa = median(row["fa_seconds"] for row in measured if row["variant"] == variant)
        fa_gain = 1.0 - trial_fa / base_fa
        result.update(baseline_fa_s=base_fa, trial_fa_s=trial_fa, fa_fraction_saved=fa_gain,
                      minimum_fa_gain=minimum_fa_gain)
        if fa_gain < minimum_fa_gain:
            result["status"] = "stop_small_fa_gain"
    return result

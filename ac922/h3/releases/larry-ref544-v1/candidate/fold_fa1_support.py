"""Route flags and instrumentation shared by the fold+fa1 combo probe and its ABBA harness.

Route "A" (default) leaves the current fastest path completely unchanged:
per-chunk PDMD2 LoRA plus the canon flash-attention extension. Route "B"
selects the merged candidate behaviour inside the probe's own closures:

  * LoRA deltas folded once per matrix into the freshly decoded FP16 weights
    (``lora_fold_core.apply_fold_to_dense16``, tile rows clamped so the F32
    delta tile stays inside ``FOLD_TILE_BUDGET_BYTES`` even for the wide
    ``mlp.fc2`` K=28672 matrix), and
  * flash attention dispatched to the private fa1-prefetch extension, with an
    explicit fallback to canon if that extension could not be loaded.

The LoRA bypass itself is enforced one level up: the ABBA runtime passes
``pdmd2_lora=None`` for B trials, so every per-chunk ``pdmd2_runtime`` call in
QCACHE/``h3_mlp_chunk`` is skipped (the /128 operation_scale cancels
analytically inside the fold; no full-width scale temporaries remain).

This module is inert on import: no GPU, no CUDA, no extension loading.
"""
from __future__ import annotations

import threading
import time as _time
from typing import Any

_LOCK = threading.Lock()

# --- route flags (module-level switch, default A) --------------------------
ROUTE = "A"
FOLD_LORA = False
USE_FA1 = False
FOLD_TILE_ROWS_MAX = 4096
FOLD_TILE_ROWS_MIN = 256
FOLD_TILE_BUDGET_BYTES = 88_080_384  # 84 MiB peak F32+F16 delta temporaries

FA1_SHA256_EXPECTED = "9d4263f5496fb2f7ab1f84a19709ba2d9039456b5035f812231046e32cf830bd"
FA1_MODULE_NAME = "_h3_flashattn_fa1_prefetch"

# --- bound by the probe after both extensions are loaded -------------------
FA1_MODULE: Any = None
FA1_PATH: str | None = None
FA1_SHA256: str | None = None
FA1_LOAD_ERROR: str | None = None
CANON_FA_MODULE: Any = None

# --- current-layer adapter for the fold (bound by the probe layer loop) ----
CURRENT_ADAPTER: Any = None

# --- per-trial instrumentation ---------------------------------------------
FA_CALLS: dict[str, int] = {"A": 0, "B": 0}
FA_FALLBACKS = {"count": 0}
FA_EVENT_PAIRS: list[tuple[str, Any, Any]] = []   # (route, start event, stop event)
FOLD_EVENT_PAIRS: list[tuple[str, Any, Any]] = []  # (branch, ev0, ev1)
FOLD_CPU_MS: dict[str, float] = {}
FOLD_COUNTS: dict[str, int] = {}
FOLD_BRANCH_META: dict[str, dict[str, Any]] = {}

# name -> ordered branch list; row segments derive from each up.shape[0]
BRANCH_ORDER: dict[str, tuple[str, ...]] = {
    "attn.qkv_proj": ("q", "k", "v"),
    "attn.out_proj": ("out",),
    "mlp.fc1": ("fc1",),
    "mlp.fc2": ("fc2",),
}


def set_route(route: str) -> None:
    """Flip the module-level route flags. Default/neutral route is A."""
    global ROUTE, FOLD_LORA, USE_FA1
    if route not in ("A", "B"):
        raise ValueError(f"unknown combo route {route!r}")
    ROUTE = route
    FOLD_LORA = route == "B"
    USE_FA1 = route == "B"


def bind_current_adapter(adapter: Any) -> None:
    global CURRENT_ADAPTER
    CURRENT_ADAPTER = adapter


def reset_trial_stats() -> None:
    """Clear per-trial instrumentation. Called before every A/B trial."""
    with _LOCK:
        FA_EVENT_PAIRS.clear()
        FOLD_EVENT_PAIRS.clear()
        FOLD_CPU_MS.clear()
        FOLD_COUNTS.clear()
        FOLD_BRANCH_META.clear()
        FA_CALLS["A"] = 0
        FA_CALLS["B"] = 0
        FA_FALLBACKS["count"] = 0


def bind_extensions(canon_module: Any, fa1_module: Any, fa1_path: str,
                    fa1_sha256: str) -> None:
    global FA1_MODULE, FA1_PATH, FA1_SHA256, CANON_FA_MODULE
    if not callable(getattr(fa1_module, "forward", None)):
        raise TypeError("fa1 extension does not expose forward()")
    if not callable(getattr(canon_module, "forward", None)):
        raise TypeError("canon flash-attention extension does not expose forward()")
    FA1_MODULE = fa1_module
    FA1_PATH = fa1_path
    FA1_SHA256 = fa1_sha256
    CANON_FA_MODULE = canon_module


def fold_tile_rows_for(k: int) -> int:
    """Row-tile clamp: keep the F32/F16 delta temporaries inside the budget.

    ``lora_fold_core.fold_delta`` materialises the [tile,K] F32 mm output, a
    second scaled F32 copy, and one [tile,K] F16 cast (10 bytes/element
    peak), so the tile shrinks for wide-K matrices such as mlp.fc2 (K=28672).
    """
    k = int(k)
    if k <= 0:
        raise ValueError("fold K must be positive")
    tile = FOLD_TILE_BUDGET_BYTES // (k * 10)
    return int(max(FOLD_TILE_ROWS_MIN, min(FOLD_TILE_ROWS_MAX, tile)))


def fold_workspace_bytes(k: int, tile_rows: int | None = None) -> int:
    """Conservative fold temporary peak for one fold application at width K.

    Two [tile,K] F32 temporaries plus one [tile,K] F16 tile inside
    ``apply_fold_to_dense16``, plus the [rank,K] F32 down-factor cast and a
    small margin. The [tile,rank] up casts are covered by the margin.
    """
    k = int(k)
    tile = int(tile_rows if tile_rows is not None else fold_tile_rows_for(k))
    if tile <= 0 or k <= 0:
        raise ValueError("fold tile rows and K must be positive")
    return tile * k * 10 + 128 * k * 4 + (2 << 20)


def fold_preflight_extra_bytes(name: str, rows: int, k: int) -> int:
    """Extra decode-time preflight bytes when the fold is active (route B)."""
    if not FOLD_LORA:
        return 0
    if name not in BRANCH_ORDER:
        return 0
    if CURRENT_ADAPTER is None:
        raise RuntimeError("route B fold is active but no layer adapter was bound")
    return fold_workspace_bytes(k)


def branch_segments(name: str, adapter: Any) -> tuple[list[tuple[int, int, str, Any]], int]:
    """Ordered (row_lo, row_hi, branch, projection) segments for one matrix."""
    segments: list[tuple[int, int, str, Any]] = []
    offset = 0
    for branch in BRANCH_ORDER[name]:
        projection = getattr(adapter, branch, None)
        if projection is None:
            raise ValueError(f"adapter has no {branch!r} projection for {name}")
        rows = int(projection.up.shape[0])
        segments.append((offset, offset + rows, branch, projection))
        offset += rows
    return segments, offset


def fold_dense16_branches(dense16: Any, name: str, row_start: int, row_stop: int) -> list[str] | None:
    """Fold the current adapter's LoRA delta into a freshly decoded FP16 weight.

    ``dense16`` is the [rows,K] FP16 decode destination (modified in place),
    ``[row_start,row_stop)`` the decoded row window. Each branch segment
    intersecting the window is folded with
    ``lora_fold_core.apply_fold_to_dense16`` at ``fold_tile_rows_for(K)`` rows
    per tile, with strength = projection.effective_scale (BF16 factors, F32
    fold arithmetic, result added into the F16 weight). Returns the folded
    branch names, or None when the fold is inactive (route A).
    """
    import torch

    import lora_fold_core

    if not FOLD_LORA:
        return None
    if name not in BRANCH_ORDER:
        raise ValueError(f"no fold branch mapping for weight {name!r}")
    if CURRENT_ADAPTER is None:
        raise RuntimeError("route B fold is active but no layer adapter was bound")
    rows_total, k = int(dense16.shape[0]), int(dense16.shape[1])
    start, stop = int(row_start), int(row_stop)
    if not (0 <= start < stop <= rows_total + start):
        raise ValueError(f"fold row window [{start},{stop}) invalid for {rows_total} decoded rows")
    if stop - start != rows_total:
        raise ValueError(f"dense16 rows {rows_total} must equal the decoded window [{start},{stop})")
    segments, covered = branch_segments(name, CURRENT_ADAPTER)
    if covered < stop:
        raise ValueError(f"fold branch rows {covered} do not cover the decoded row window [{start},{stop}) for {name}")
    on_cuda = dense16.device.type == "cuda"
    folded: list[str] = []
    with _LOCK:
        route_snapshot = ROUTE
    for seg_lo, seg_hi, branch, projection in segments:
        lo, hi = max(start, seg_lo), min(stop, seg_hi)
        if lo >= hi:
            continue
        strength = float(projection.effective_scale)
        up_segment = projection.up[lo - seg_lo:hi - seg_lo]
        tile = fold_tile_rows_for(k)
        ev0 = ev1 = None
        cpu_start = None
        if on_cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        else:
            cpu_start = _time.perf_counter()
        lora_fold_core.apply_fold_to_dense16(
            dense16[lo:hi], up_segment, projection.down, strength, tile_rows=tile)
        key = branch
        if on_cuda:
            ev1.record()
            with _LOCK:
                FOLD_EVENT_PAIRS.append((key, ev0, ev1))
                FOLD_COUNTS[key] = FOLD_COUNTS.get(key, 0) + 1
                FOLD_BRANCH_META[key] = {
                    "weight": name, "rows": [lo, hi], "K": k,
                    "rank": int(projection.up.shape[1]),
                    "effective_scale": strength, "tile_rows": tile,
                    "up_shape": [int(v) for v in up_segment.shape],
                    "down_shape": [int(v) for v in projection.down.shape],
                }
        else:
            elapsed_ms = (_time.perf_counter() - cpu_start) * 1000.0
            with _LOCK:
                FOLD_CPU_MS[key] = FOLD_CPU_MS.get(key, 0.0) + elapsed_ms
                FOLD_COUNTS[key] = FOLD_COUNTS.get(key, 0) + 1
                FOLD_BRANCH_META[key] = {
                    "weight": name, "rows": [lo, hi], "K": k,
                    "rank": int(projection.up.shape[1]),
                    "effective_scale": strength, "tile_rows": tile,
                    "up_shape": [int(v) for v in up_segment.shape],
                    "down_shape": [int(v) for v in projection.down.shape],
                    "cpu_ms": round(elapsed_ms, 6),
                }
        folded.append(key)
    if route_snapshot != "B":
        raise RuntimeError("fold ran while the support module was not on route B")
    return folded


def dispatch_flash(canon_module: Any, q: Any, k: Any, v: Any, scale: float,
                   key_tile: int, query_tile: int) -> Any:
    """Flash-attention dispatch honouring the route flag, with event timing.

    Route B uses the private fa1-prefetch extension. If it failed to load the
    call falls back to canon, increments the explicit fallback counter, and
    the harness reports the degraded B route instead of failing the run.
    """
    import torch

    with _LOCK:
        route = ROUTE
        FA_CALLS[route] = FA_CALLS.get(route, 0) + 1
        if route == "B":
            module = FA1_MODULE
            if module is None:
                FA_FALLBACKS["count"] += 1
                module = canon_module
        else:
            module = canon_module
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    output = module.forward(q, k, v, float(scale), int(key_tile), int(query_tile))
    ev1.record()
    with _LOCK:
        FA_EVENT_PAIRS.append((route, ev0, ev1))
    return output


def harvest_trial_stats() -> dict[str, Any]:
    """Sum CUDA-event ms per branch. Caller must have synchronized the device."""
    fa_ms: dict[str, float] = {}
    for route, ev0, ev1 in FA_EVENT_PAIRS:
        fa_ms[route] = fa_ms.get(route, 0.0) + float(ev0.elapsed_time(ev1))
    fold_ms: dict[str, float] = dict(FOLD_CPU_MS)
    for branch, ev0, ev1 in FOLD_EVENT_PAIRS:
        fold_ms[branch] = fold_ms.get(branch, 0.0) + float(ev0.elapsed_time(ev1))
    return {
        "route": ROUTE,
        "fa_event_ms_by_route": {key: round(value, 6) for key, value in sorted(fa_ms.items())},
        "fa_calls": dict(FA_CALLS),
        "fa1_fallback_calls": int(FA_FALLBACKS["count"]),
        "fa1_available": FA1_MODULE is not None,
        "fold_event_ms_by_branch": {key: round(value, 6) for key, value in sorted(fold_ms.items())},
        "fold_total_event_ms": round(sum(fold_ms.values()), 6),
        "fold_branch_counts": dict(sorted(FOLD_COUNTS.items())),
        "fold_branch_meta": {key: dict(value) for key, value in sorted(FOLD_BRANCH_META.items())},
    }

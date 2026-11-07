"""Isolated Q4-pair2 + Q-resident FA composition and CPU contract helpers.

The module is inert on import. A private worker may install its Q4 provider
into the verified ``sample_once -> model_call -> q4_linear`` closure chain;
the production sampler files and live workers are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable


BRANCH_ORDER: dict[str, tuple[str, ...]] = {
    "attn.qkv_proj": ("q", "k", "v"),
    "attn.out_proj": ("out",),
    "mlp.fc1": ("fc1",),
    "mlp.fc2": ("fc2",),
}


@dataclass(frozen=True)
class FoldSegment:
    """Mapping from one packed weight-view segment to its LoRA factor rows."""

    branch: str
    packed_rows: tuple[int, int]
    adapter_up_rows: tuple[int, int]
    dense_output_rows: tuple[int, int]
    effective_scale: float
    rank: int
    tile_rows: tuple[tuple[int, int], ...]
    projection: Any


def fold_tile_rows_for(columns: int, *, budget_bytes: int = 88_080_384,
                       minimum: int = 256, maximum: int = 4096) -> int:
    """Mirror fold_fa1_support.py's established per-projection GEMM tile rule."""
    if type(columns) is not int or columns <= 0:
        raise ValueError("columns must be a positive integer")
    tile = int(budget_bytes) // (columns * 10)
    return max(minimum, min(maximum, tile))


def _rows(shape: Any, name: str) -> tuple[int, ...]:
    try:
        result = tuple(int(x) for x in shape)
    except Exception as exc:
        raise ValueError(f"{name} has no readable shape") from exc
    if len(result) != 2 or min(result) <= 0:
        raise ValueError(f"{name} must be a nonempty matrix")
    return result


def plan_fold_segments(*, matrix_name: str, row_start: int, row_stop: int,
                       columns: int, adapter: Any, tile_rows: int | None = None,
                       branch_segments: Callable[[str, Any], tuple[list[tuple[int, int, str, Any]], int]] | None = None
                       ) -> tuple[FoldSegment, ...]:
    """Plan every LoRA branch touching a packed Q4 view before any kernel launch.

    ``row_start``/``row_stop`` use the full matrix's logical row coordinates.
    Each returned ``packed_rows`` and ``dense_output_rows`` range is relative to
    that selected view; ``adapter_up_rows`` is relative to the branch's up
    factor. This distinction preserves Q/K/V factor boundaries when one fused
    Q4 QKV matrix is represented by three independent LoRA projections.
    """
    if matrix_name not in BRANCH_ORDER:
        raise ValueError(f"no pair2 branch mapping for {matrix_name!r}")
    if type(row_start) is not int or type(row_stop) is not int or row_start < 0 or row_stop <= row_start:
        raise ValueError("packed row view must be a nonempty [start, stop) interval")
    if type(columns) is not int or columns <= 0 or columns % 256:
        raise ValueError("Q4_K input width must be a positive multiple of 256")
    tile_rows = fold_tile_rows_for(columns) if tile_rows is None else tile_rows
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError("tile_rows must be a positive integer")
    if branch_segments is None:
        raise ValueError("branch_segments must be the existing route-B helper")

    segments, covered = branch_segments(matrix_name, adapter)
    if int(covered) < row_stop:
        raise ValueError("LoRA branches do not cover the requested packed Q4 row view")
    mapped: list[FoldSegment] = []
    cursor = row_start
    for branch_start, branch_stop, branch, projection in segments:
        lo, hi = max(row_start, int(branch_start)), min(row_stop, int(branch_stop))
        if lo >= hi:
            continue
        # Refuse overlap/gaps rather than partially mixing output paths.
        if lo != cursor:
            raise ValueError(f"LoRA branch map has a gap or overlap at matrix row {cursor}")
        up_shape = _rows(projection.up.shape, f"{branch}.up")
        down_shape = _rows(projection.down.shape, f"{branch}.down")
        if up_shape[0] != int(branch_stop) - int(branch_start):
            raise ValueError(f"{branch}.up rows do not match its fused-matrix branch range")
        if up_shape[1] != down_shape[0] or down_shape[1] != columns:
            raise ValueError(f"{branch} factor dimensions do not match the Q4_K projection")
        strength = float(projection.effective_scale)
        if not math.isfinite(strength):
            raise ValueError(f"{branch}.effective_scale is not finite")
        segment_rows = hi - lo
        mapped.append(FoldSegment(
            branch=branch,
            packed_rows=(lo - row_start, hi - row_start),
            adapter_up_rows=(lo - int(branch_start), hi - int(branch_start)),
            dense_output_rows=(lo - row_start, hi - row_start),
            effective_scale=strength,
            rank=up_shape[1],
            tile_rows=tuple((s, min(s + tile_rows, segment_rows))
                            for s in range(0, segment_rows, tile_rows)),
            projection=projection,
        ))
        cursor = hi
    if cursor != row_stop:
        raise ValueError(f"LoRA branch map covers through row {cursor}, requested {row_stop}")
    return tuple(mapped)


@dataclass(frozen=True)
class Pair2BranchCall:
    """Actual per-branch views passed to the already-validated pair2 adapter."""

    branch: str
    packed: Any
    up: Any
    down: Any
    output: Any
    columns: int
    q4_row_stride_bytes: int
    strength: float
    tile_rows: int
    rows: int
    global_rows: tuple[int, int]


def prepare_pair2_branch_calls(*, packed_full: Any, view: Any, dense16: Any,
                               segments: tuple[FoldSegment, ...],
                               torch_module: Any) -> tuple[Pair2BranchCall, ...]:
    """Bind planned branch rows to packed Q4 bytes, LoRA factors and output.

    The sampler's Q4 owner is contiguous, and Q4_K has a fixed per-row byte
    stride. For each branch intersection, this creates a packed byte slice
    beginning at the absolute matrix row, a branch-local ``up`` slice, and a
    destination slice relative to the decoded view. No cross-branch factor or
    scale can be reused accidentally.
    """
    rows, columns = (int(value) for value in view.logical_shape_nk)
    row_start, row_stop = int(view.row_start), int(view.row_stop)
    row_bytes = int(view.row_bytes)
    if rows != row_stop - row_start or tuple(dense16.shape) != (rows, columns):
        raise ValueError("Q4 view and FP16 destination dimensions disagree")
    if columns <= 0 or columns % 256:
        raise ValueError("Q4_K column count must be a positive multiple of 256")
    expected_row_bytes = (columns // 256) * 144
    if row_bytes != expected_row_bytes:
        raise ValueError("Q4 view row stride differs from compact Q4_K row bytes")
    if packed_full.dtype != torch_module.uint8 or packed_full.ndim != 1:
        raise ValueError("resident Q4 owner must be a uint8 vector")
    if not packed_full.is_contiguous():
        raise ValueError("resident Q4 owner must be contiguous")
    if row_start < 0 or row_stop <= row_start or row_stop * row_bytes > packed_full.numel():
        raise ValueError("Q4 view rows are outside the resident owner")
    if dense16.dtype != torch_module.float16 or dense16.ndim != 2:
        raise ValueError("pair2 destination must be an FP16 matrix")

    calls: list[Pair2BranchCall] = []
    for segment in segments:
        local_lo, local_hi = segment.packed_rows
        up_lo, up_hi = segment.adapter_up_rows
        out_lo, out_hi = segment.dense_output_rows
        segment_rows = local_hi - local_lo
        if (segment_rows <= 0 or out_hi - out_lo != segment_rows
                or up_hi - up_lo != segment_rows):
            raise ValueError(f"{segment.branch} row mappings are inconsistent")
        absolute_lo = row_start + local_lo
        absolute_hi = row_start + local_hi
        packed_lo = absolute_lo * row_bytes
        packed_hi = absolute_hi * row_bytes
        projection = segment.projection
        up = projection.up[up_lo:up_hi]
        down = projection.down
        output = dense16[out_lo:out_hi]
        if (tuple(up.shape) != (segment_rows, segment.rank)
                or int(down.shape[0]) != segment.rank
                or int(down.shape[1]) != columns
                or tuple(output.shape) != (segment_rows, columns)):
            raise ValueError(f"{segment.branch} prepared tensor shapes disagree")
        calls.append(Pair2BranchCall(
            branch=segment.branch,
            packed=packed_full[packed_lo:packed_hi],
            up=up,
            down=down,
            output=output,
            columns=columns,
            q4_row_stride_bytes=row_bytes,
            strength=segment.effective_scale,
            tile_rows=fold_tile_rows_for(columns),
            rows=segment_rows,
            global_rows=(absolute_lo, absolute_hi),
        ))
    if sum(call.rows for call in calls) != rows:
        raise ValueError("prepared pair2 branches do not cover the full Q4 view")
    return tuple(calls)


def whole_view_pair2_preflight(*, calls: tuple[Pair2BranchCall, ...],
                               pair2_adapter: Any, torch_module: Any,
                               stream: Any) -> str | None:
    """Check every branch before permitting the first pair2 launch.

    This is deliberately separate from execution. Callers must choose the
    original full-view Q4 path if it returns a reason. Once execution begins,
    errors propagate and the baseline must never be replayed over partial
    output.
    """
    if not calls:
        return "no_pair2_branches"
    try:
        for call in calls:
            reason = pair2_adapter._unsupported_reason(
                torch_module,
                packed_full=call.packed,
                up=call.up,
                down=call.down,
                row_start=0,
                row_stop=call.rows,
                columns=call.columns,
                q4_row_stride_bytes=call.q4_row_stride_bytes,
                tile_rows=call.tile_rows,
                strength=call.strength,
                output_f16=call.output,
                output_row_stride=None,
                stream=stream,
            )
            if reason is not None:
                return f"{call.branch}:{reason}"
        # Resolve and hash-check the shared object while the decision is still
        # whole-view and before any output row can be written. Reuse that one
        # immutable verified handle for all Q/K/V branches and later layers in
        # this private worker instead of rereading/hashing it per branch.
        _cache_pair2_loader(pair2_adapter)
        pair2_adapter._load_pair2(pair2_adapter.DEFAULT_PAIR2_LIBRARY)
    except Exception as exc:
        return f"preflight:{type(exc).__name__}"
    return None


def _cache_pair2_loader(pair2_adapter: Any) -> None:
    if getattr(pair2_adapter, "_combined_load_pair2_cached", False):
        return
    loader = pair2_adapter._load_pair2
    cache: dict[tuple[str, str], Any] = {}

    def load(path: Any, *, expected_sha256: str = pair2_adapter.PAIR2_LIBRARY_SHA256) -> Any:
        from pathlib import Path
        key = (str(Path(path).resolve()), str(expected_sha256))
        if key not in cache:
            cache[key] = loader(Path(path), expected_sha256=expected_sha256)
        return cache[key]

    pair2_adapter._load_pair2 = load
    pair2_adapter._combined_load_pair2_cached = True


def launch_pair2_branches(*, calls: tuple[Pair2BranchCall, ...],
                          pair2_adapter: Any, torch_module: Any,
                          stream: Any, support: Any | None = None,
                          weight_name: str | None = None) -> tuple[str, ...]:
    """Launch already-preflighted segments using the pinned pair2 adapter.

    The per-segment fallback intentionally raises. It is only a last-resort
    assertion: full-view fallback must have been decided before entering this
    function. The adapter propagates any post-launch error unchanged.
    """
    launched: list[str] = []
    for call in calls:
        def forbidden_fallback(branch: str = call.branch) -> Any:
            raise RuntimeError(f"unexpected post-preflight fallback for {branch}")

        event_start = event_stop = None
        if support is not None:
            event_start = torch_module.cuda.Event(enable_timing=True)
            event_stop = torch_module.cuda.Event(enable_timing=True)
            event_start.record(stream)
        outcome = pair2_adapter.apply_pair2_or_fallback(
            packed_full=call.packed,
            up=call.up,
            down=call.down,
            row_start=0,
            row_stop=call.rows,
            columns=call.columns,
            q4_row_stride_bytes=call.q4_row_stride_bytes,
            strength=call.strength,
            tile_rows=call.tile_rows,
            fallback=forbidden_fallback,
            enabled=True,
            output_f16=call.output,
            stream=stream,
            torch_module=torch_module,
        )
        if not outcome.used_pair2 or outcome.output is not call.output:
            raise RuntimeError(f"pair2 did not write the planned {call.branch} destination")
        if support is not None:
            event_stop.record(stream)
            with support._LOCK:
                support.FOLD_EVENT_PAIRS.append((call.branch, event_start, event_stop))
                support.FOLD_COUNTS[call.branch] = support.FOLD_COUNTS.get(call.branch, 0) + 1
                support.FOLD_BRANCH_META[call.branch] = {
                    "weight": weight_name,
                    "rows": [call.global_rows[0], call.global_rows[1]],
                    "K": call.columns,
                    "rank": int(call.up.shape[1]),
                    "effective_scale": call.strength,
                    "tile_rows": call.tile_rows,
                    "up_shape": [int(value) for value in call.up.shape],
                    "down_shape": [int(value) for value in call.down.shape],
                    "producer": "q4k_pair2_fused_decode_fold",
                }
        launched.append(call.branch)
    return tuple(launched)


@dataclass
class Q4ClosureInstallation:
    """Reversible replacement of the real resident sampler's q4_linear cell."""

    cell: Any
    original: Callable[..., Any]
    installed: Callable[..., Any]
    sampler_fingerprint: str

    def rollback(self) -> None:
        if self.cell.cell_contents is not self.installed:
            raise RuntimeError("q4_linear closure changed after injection; refusing unsafe rollback")
        self.cell.cell_contents = self.original
        if self.cell.cell_contents is not self.original:
            raise RuntimeError("q4_linear closure rollback did not restore the original provider")


def _named_cell(function: Callable[..., Any], name: str) -> Any:
    code = getattr(function, "__code__", None)
    closure = getattr(function, "__closure__", None)
    if code is None or closure is None:
        raise TypeError(f"{getattr(function, '__name__', 'object')} is not a Python closure")
    cells = dict(zip(code.co_freevars, closure))
    if name not in cells:
        raise RuntimeError(f"{function.__name__} closure has no {name!r} cell")
    return cells[name]


def install_q4_provider_on_resident_service(service: dict[str, Any],
                                           provider_factory: Callable[[Callable[..., Any], dict[str, Any]],
                                                                      Callable[..., Any]],
                                           *, sampler_fingerprint: str) -> Q4ClosureInstallation:
    """Replace only ``sample_once -> model_call -> q4_linear`` in a private worker.

    The source release remains untouched. The expected closure chain is
    deliberately checked by name and identity so a changed sampler layout
    fails before any request is run instead of patching an arbitrary provider.
    The returned installation must be rolled back in the worker's ``finally``.
    """
    sample_once = service.get("sample_once")
    if not callable(sample_once) or getattr(sample_once, "__name__", None) != "sample_once":
        raise TypeError("resident service lacks the expected sample_once closure")
    model_cell = _named_cell(sample_once, "model_call")
    model_call = model_cell.cell_contents
    if not callable(model_call) or getattr(model_call, "__name__", None) != "model_call":
        raise RuntimeError("sample_once.model_call closure is not the expected sampler function")
    q4_cell = _named_cell(model_call, "q4_linear")
    original = q4_cell.cell_contents
    if not callable(original) or getattr(original, "__name__", None) != "q4_linear":
        raise RuntimeError("model_call.q4_linear closure is not the expected production provider")
    if getattr(original, "__h3_combined_candidate__", False):
        raise RuntimeError("combined q4 provider is already installed")
    model_cells = dict(zip(model_call.__code__.co_freevars, model_call.__closure__ or ()))
    q4_cells = dict(zip(original.__code__.co_freevars, original.__closure__ or ()))
    environment: dict[str, Any] = {}
    for scope_cells in (model_cells, q4_cells):
        for name, cell in scope_cells.items():
            if name in environment and name in model_cells and name in q4_cells:
                if model_cells[name] is not q4_cells[name]:
                    raise RuntimeError(f"nested sampler closures disagree on shared {name!r} cell")
            environment[name] = cell.cell_contents
    environment["__cells__"] = q4_cells
    environment["__model_cells__"] = model_cells
    environment["__q4_cells__"] = q4_cells
    provider = provider_factory(original, environment)
    if not callable(provider):
        raise TypeError("provider_factory must return a callable q4_linear replacement")
    provider.__h3_combined_candidate__ = True
    provider.__h3_original_q4_linear__ = original
    q4_cell.cell_contents = provider
    if q4_cell.cell_contents is not provider:
        q4_cell.cell_contents = original
        raise RuntimeError("q4_linear closure injection did not take effect")
    return Q4ClosureInstallation(q4_cell, original, provider, str(sampler_fingerprint))


class ResidentPair2Q4Provider:
    """Pair2 implementation for the actual resident sampler's q4_linear seam.

    It uses the original callback for disabled/route-A/cache-hit and any
    whole-view prelaunch rejection. Candidate weights are cached only after
    every planned branch has completed, and a candidate exception is never
    caught or replayed through the baseline.
    """

    def __init__(self, original: Callable[..., Any], closure_env: dict[str, Any],
                 pair2_adapter: Any, *, enabled: bool = False,
                 pair2_preflight: Callable[..., str | None] | None = None):
        self.original = original
        self.env = closure_env
        self.pair2_adapter = pair2_adapter
        self.enabled = bool(enabled)
        self.pair2_preflight = pair2_preflight or whole_view_pair2_preflight
        self.decisions: list[dict[str, Any]] = []
        self.pair2_decode_counts: dict[str, Any] = {
            "views": 0, "branches": 0, "tiles": 0, "rows": 0,
            "elements": 0, "by_matrix": {},
        }

        globals_map = getattr(original, "__globals__", {})
        self.torch = globals_map.get("torch")
        self.combo = globals_map.get("_combo")
        self.base = globals_map.get("_BASE")
        if self.torch is None or self.combo is None or self.base is None:
            raise RuntimeError("q4_linear globals do not match the pinned resident sampler")
        required = ("q4_views_gpu", "weight_cache", "weight_cache_names", "args",
                    "device", "reserve", "minimum_free", "active_call",
                    "first_step_first_layer_checks", "record_trace", "direct_f16_decode",
                    "direct_decode_counts", "ggml_helper", "q4_type")
        missing = [name for name in required if name not in closure_env]
        if missing:
            raise RuntimeError(f"q4_linear closure is missing expected values: {missing}")
        self._cells = closure_env.get("__cells__", {})

    def _update_minimum(self, free_bytes: int) -> None:
        cell = self._cells.get("minimum_seen")
        if cell is None:
            raise RuntimeError("q4_linear closure lacks mutable minimum_seen cell")
        cell.cell_contents = min(int(cell.cell_contents), int(free_bytes))

    def __call__(self, x: Any, view: Any, name: str, contract: Any) -> Any:
        if (not self.enabled or getattr(self.combo, "ROUTE", None) != "B"
                or not getattr(self.combo, "FOLD_LORA", False)
                or name not in BRANCH_ORDER):
            self.decisions.append({"name": name, "route": "baseline", "reason": "disabled_or_route_a"})
            return self.original(x, view, name, contract)

        owner = getattr(view, "owner_key", None)
        if owner is None:
            self.decisions.append({"name": name, "route": "baseline", "reason": "owner_key_missing"})
            return self.original(x, view, name, contract)
        packed_full = self.env["q4_views_gpu"].get(int(owner))
        if packed_full is None:
            # Match the original callback's hard failure before cache lookup
            # or any allocation when the resident Q4 owner is absent.
            return self.original(x, view, name, contract)
        row_start, row_stop = int(view.row_start), int(view.row_stop)
        rows, columns = (int(value) for value in view.logical_shape_nk)
        key = (int(owner), row_start, row_stop)
        weight_cache = self.env["weight_cache"]
        if row_start != 0:
            self.decisions.append({"name": name, "route": "baseline",
                                   "reason": "partial_q4_row_view_legacy_fallback",
                                   "row_range": [row_start, row_stop]})
            return self.original(x, view, name, contract)
        if key in weight_cache:
            self.decisions.append({"name": name, "route": "baseline", "reason": "resident_weight_cache_hit"})
            return self.original(x, view, name, contract)

        adapter = getattr(self.combo, "CURRENT_ADAPTER", None)
        if adapter is None:
            self.decisions.append({"name": name, "route": "baseline", "reason": "adapter_missing"})
            return self.original(x, view, name, contract)
        try:
            segments = plan_fold_segments(
                matrix_name=name, row_start=row_start, row_stop=row_stop,
                columns=columns, adapter=adapter,
                tile_rows=self.combo.fold_tile_rows_for(columns),
                branch_segments=self.combo.branch_segments)
        except Exception as exc:
            self.decisions.append({"name": name, "route": "baseline",
                                   "reason": f"branch_plan_invalid:{type(exc).__name__}"})
            return self.original(x, view, name, contract)

        # Match the existing sampler's cache-miss reservation and eviction
        # before allocating the full folded FP16 weight.
        stage_rows = min(int(self.env["args"].decode_rows), rows)
        needed = rows * columns * 2 + stage_rows * columns * 4 + int(x.shape[0]) * rows * 4
        needed += self.combo.fold_preflight_extra_bytes(name, rows, columns)
        free = int(self.base._gpu_free(self.env["device"]))
        reserve = int(self.env["reserve"])
        if free < needed + reserve and weight_cache:
            evicted = []
            for evict_key in [item for item in weight_cache if item != key]:
                evicted.append(evict_key)
                del weight_cache[evict_key]
            self.torch.cuda.empty_cache()
            free = int(self.base._gpu_free(self.env["device"]))
            self.env["record_trace"]({"event": "q4_weight_cache_evict", "matrix": name,
                                      "evicted": len(evicted), "free_after_evict_bytes": free,
                                      "path": "pair2-preflight"})
        self._update_minimum(free)
        self.base.require_preflight_bytes(free, needed, reserve,
                                          f"Q4 pair2 {name} full-view allocation")

        dense16 = self.torch.empty((rows, columns), dtype=self.torch.float16,
                                   device=self.env["device"])
        try:
            calls = prepare_pair2_branch_calls(
                packed_full=packed_full, view=view, dense16=dense16,
                segments=segments, torch_module=self.torch)
            stream = self.torch.cuda.current_stream(self.env["device"])
            reason = self.pair2_preflight(
                calls=calls, pair2_adapter=self.pair2_adapter,
                torch_module=self.torch, stream=stream)
        except Exception as exc:
            reason = f"pair2_preflight_error:{type(exc).__name__}"
            calls = ()
        if reason:
            del calls
            del dense16
            self.decisions.append({"name": name, "route": "baseline", "reason": reason,
                                   "planned_branches": [part.branch for part in segments]})
            return self.original(x, view, name, contract)

        # Retain the original first-step first-layer check: directly decode a
        # small Q4 sample into scratch rows and compare against the local GGUF
        # oracle. Pair2 has already passed full-view static preflight, but no
        # pair2 tile has launched yet.
        check_rows = min(64, rows) if (
            self.env["active_call"]["step"] == 1 and self.env["active_call"]["layer"] == 0
            and key not in self.env["first_step_first_layer_checks"]
        ) else 0
        if check_rows:
            row_bytes = int(view.row_bytes)
            view_packed = packed_full[row_start * row_bytes:row_stop * row_bytes]
            # Call the same C ABI as the resident provider using its current
            # stream handle; the sample rows are overwritten by pair2 below.
            direct_f16_decode = self.env["direct_f16_decode"]
            stream_handle = self.torch.cuda.current_stream(self.env["device"]).cuda_stream
            import ctypes
            status = direct_f16_decode(
                ctypes.c_void_p(view_packed.data_ptr()),
                ctypes.c_void_p(dense16[:check_rows].data_ptr()),
                ctypes.c_int64(check_rows), ctypes.c_int64(columns),
                ctypes.c_void_p(stream_handle))
            if status:
                raise RuntimeError(f"direct Q4_K->FP16 sample check launch failed: {status} ({name})")
            counts = self.env["direct_decode_counts"]
            counts["calls"] += 1
            counts["elements"] += check_rows * columns
            counts["rows"] += check_rows
            q4_chunk = self.env["ggml_helper"].GGMLTensor(
                data=view_packed[:check_rows * row_bytes],
                orig_shape=self.torch.Size((check_rows, columns)),
                gguf_type=self.env["q4_type"], aligned=True)
            expected16 = self.env["ggml_helper"].dequantize_tensor(
                q4_chunk, dtype=self.torch.float32).to(self.torch.float16)
            self.torch.cuda.synchronize(self.env["device"])
            actual16 = dense16[:check_rows]
            if not self.torch.equal(actual16.view(self.torch.int16), expected16.view(self.torch.int16)):
                difference = (actual16.float() - expected16.float()).abs()
                raise ValueError(
                    f"direct Q4_K->FP16 mismatch at first-step first-layer view {name}: "
                    f"rows={check_rows}, K={columns}, max_abs={float(difference.max())}")
            self.env["first_step_first_layer_checks"][key] = {
                "name": name, "owner_key": int(owner),
                "row_range": [row_start, row_stop], "rows_compared": check_rows,
                "K": columns, "fp16_bitwise_equal": True,
                "path": "pair2 preflight direct-Q4 sample"}

        # No error from this point is converted into a baseline fallback. An
        # exception is logged below and re-raised; pair2 may have modified
        # dense16, so the original callback must never be replayed here.
        fold_counts_before = {segment.branch: int(self.combo.FOLD_COUNTS.get(segment.branch, 0))
                              for segment in segments}
        try:
            launched = launch_pair2_branches(
                calls=calls, pair2_adapter=self.pair2_adapter,
                torch_module=self.torch, stream=stream, support=self.combo,
                weight_name=name)
        except BaseException as exc:
            self.env["record_trace"]({
                "event": "pair2_q4_fused_decode_failed",
                "matrix": name, "owner_key": int(owner),
                "row_range": [row_start, row_stop],
                "rows": rows, "columns": columns,
                "completed_branches": [branch for branch, prior in fold_counts_before.items()
                                       if int(self.combo.FOLD_COUNTS.get(branch, 0)) > prior],
                "error_type": type(exc).__name__, "error": str(exc),
            })
            raise
        weight_cache[key] = dense16
        self.env["weight_cache_names"][key] = name
        counts = self.pair2_decode_counts
        counts["views"] += 1
        counts["branches"] += len(launched)
        counts["tiles"] += sum((call.rows + call.tile_rows - 1) // call.tile_rows for call in calls)
        counts["rows"] += rows
        counts["elements"] += rows * columns
        matrix_counts = counts["by_matrix"].setdefault(name, {
            "views": 0, "branches": 0, "tiles": 0, "rows": 0, "elements": 0})
        matrix_counts["views"] += 1
        matrix_counts["branches"] += len(launched)
        matrix_counts["tiles"] += sum((call.rows + call.tile_rows - 1) // call.tile_rows for call in calls)
        matrix_counts["rows"] += rows
        matrix_counts["elements"] += rows * columns
        tile_count = sum((call.rows + call.tile_rows - 1) // call.tile_rows for call in calls)
        branch_records = [{
            "branch": call.branch,
            "rows": list(call.global_rows),
            "rank": int(call.up.shape[1]),
            "effective_scale": call.strength,
            "tile_rows": call.tile_rows,
            "tiles": (call.rows + call.tile_rows - 1) // call.tile_rows,
        } for call in calls]
        self.env["record_trace"]({
            "event": "pair2_q4_fused_decode",
            "matrix": name, "owner_key": int(owner),
            "row_range": [row_start, row_stop],
            "rows": rows, "columns": columns,
            "elements": rows * columns,
            "pair2_branches": branch_records,
            "pair2_tiles": tile_count,
        })
        self._update_minimum(int(self.base._gpu_free(self.env["device"])))
        output = self.torch.mm(x.to(self.torch.float16), dense16.T,
                               out_dtype=self.torch.float32)
        self.decisions.append({"name": name, "route": "pair2", "branches": list(launched),
                               "cache_key": list(key), "rows": rows,
                               "columns": columns, "pair2_tiles": tile_count})
        free_after = int(self.base._gpu_free(self.env["device"]))
        self._update_minimum(free_after)
        if int(self._cells["minimum_seen"].cell_contents) < int(self.env["minimum_free"]):
            raise MemoryError("GPU free memory fell below the retained 256MiB floor")
        return output

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "pair2_calls": sum(row["route"] == "pair2" for row in self.decisions),
            "baseline_calls": sum(row["route"] == "baseline" for row in self.decisions),
            "pair2_fused_decode_counts": self.pair2_decode_counts,
            "decisions": list(self.decisions),
        }


def make_resident_pair2_q4_provider(original: Callable[..., Any],
                                    closure_env: dict[str, Any],
                                    pair2_adapter: Any, *,
                                    enabled: bool = False,
                                    pair2_preflight: Callable[..., str | None] | None = None
                                    ) -> ResidentPair2Q4Provider:
    """Factory accepted by ``install_q4_provider_on_resident_service``."""
    return ResidentPair2Q4Provider(original, closure_env, pair2_adapter,
                                   enabled=enabled, pair2_preflight=pair2_preflight)


class CombinedCallbacks:
    """Compose Q4 and Attention callback choices for one private H3 block probe.

    Existing H3 code still owns Q4 weight caching and the attention/cache
    ordering. ``pair2_q4_linear`` is expected to return the same FP32 projection
    output as its production callback, using Q4 decode/fold only on a cache
    miss. This selector records each callback, while the caller retains the
    production fallback and binds qresident inside its own scoped route-B
    context. Both feature switches are disabled by default.
    """

    def __init__(self, *, baseline_q4_linear: Callable[..., Any],
                 pair2_q4_linear: Callable[..., Any],
                 baseline_flash_attention: Callable[..., Any],
                 qresident_flash_attention: Callable[..., Any],
                 q4_enabled: bool = False, qresident_enabled: bool = False):
        for name, callback in (
            ("baseline_q4_linear", baseline_q4_linear),
            ("pair2_q4_linear", pair2_q4_linear),
            ("baseline_flash_attention", baseline_flash_attention),
            ("qresident_flash_attention", qresident_flash_attention),
        ):
            if not callable(callback):
                raise TypeError(f"{name} must be callable")
        self.baseline_q4_linear = baseline_q4_linear
        self.pair2_q4_linear = pair2_q4_linear
        self.baseline_flash_attention = baseline_flash_attention
        self.qresident_flash_attention = qresident_flash_attention
        self.q4_enabled = bool(q4_enabled)
        self.qresident_enabled = bool(qresident_enabled)
        self.calls: list[dict[str, Any]] = []

    def q4_linear(self, x: Any, view: Any, name: str, contract: Any) -> Any:
        route = "pair2" if self.q4_enabled else "baseline"
        self.calls.append({"op": "q4_linear", "name": str(name), "route": route})
        callback = self.pair2_q4_linear if self.q4_enabled else self.baseline_q4_linear
        return callback(x, view, name, contract)

    def flash_attention(self, q: Any, k: Any, v: Any, **kwargs: Any) -> Any:
        route = "qresident" if self.qresident_enabled else "baseline"
        self.calls.append({
            "op": "flash_attention", "route": route,
            "q_shape": tuple(int(x) for x in q.shape),
            "k_shape": tuple(int(x) for x in k.shape),
            "v_shape": tuple(int(x) for x in v.shape),
        })
        callback = (self.qresident_flash_attention if self.qresident_enabled
                    else self.baseline_flash_attention)
        return callback(q, k, v, **kwargs)

    def callbacks(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """Return the two arguments consumed by h3_attention_query_chunked_qcache."""
        return self.q4_linear, self.flash_attention

    def summary(self) -> dict[str, Any]:
        q4_calls = [row for row in self.calls if row["op"] == "q4_linear"]
        fa_calls = [row for row in self.calls if row["op"] == "flash_attention"]
        return {
            "q4_pair2_enabled": self.q4_enabled,
            "qresident_enabled": self.qresident_enabled,
            "q4_linear_call_count": len(q4_calls),
            "q4_pair2_call_count": sum(row["route"] == "pair2" for row in q4_calls),
            "flash_attention_call_count": len(fa_calls),
            "qresident_dispatch_count": sum(row["route"] == "qresident" for row in fa_calls),
            "calls": list(self.calls),
        }


class Q4Pair2LinearDispatch:
    """Route one H3 Q4 projection through pair2 only after a whole-view gate.

    ``candidate_pair2_linear`` is the caller's block-weight-cache-miss
    implementation; it receives the complete segment plan and returns the
    FP32 projected activation output. It must build/validate every branch
    before its first launch, retain the original production tile M sizes and
    LoRA scales, cache only a completed FP16 folded weight, and propagate any
    error after launching. The router never catches such an error and never
    re-runs the baseline after a candidate may have written a partial weight.
    A cache hit stays with the existing baseline provider, which owns the
    resident cache and its usual output GEMM.
    """

    def __init__(self, *, baseline_q4_linear: Callable[..., Any],
                 candidate_pair2_linear: Callable[..., Any],
                 branch_segments: Callable[..., Any],
                 adapter_getter: Callable[[], Any],
                 cache_contains: Callable[[Any, str, int, int], bool],
                 packed_range: Callable[[Any], tuple[int, int]],
                 prepare_pair2_calls: Callable[[Any, tuple[FoldSegment, ...]],
                                               tuple[Pair2BranchCall, ...]],
                 pair2_preflight: Callable[[Any, tuple[FoldSegment, ...],
                                            tuple[Pair2BranchCall, ...], Any], str | None],
                 enabled: bool = False):
        for name, callback in (
            ("baseline_q4_linear", baseline_q4_linear),
            ("candidate_pair2_linear", candidate_pair2_linear),
            ("branch_segments", branch_segments),
            ("adapter_getter", adapter_getter),
            ("cache_contains", cache_contains),
            ("packed_range", packed_range),
            ("prepare_pair2_calls", prepare_pair2_calls),
            ("pair2_preflight", pair2_preflight),
        ):
            if not callable(callback):
                raise TypeError(f"{name} must be callable")
        self.baseline_q4_linear = baseline_q4_linear
        self.candidate_pair2_linear = candidate_pair2_linear
        self.branch_segments = branch_segments
        self.adapter_getter = adapter_getter
        self.cache_contains = cache_contains
        self.packed_range = packed_range
        self.prepare_pair2_calls = prepare_pair2_calls
        self.pair2_preflight = pair2_preflight
        self.enabled = bool(enabled)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, x: Any, view: Any, name: str, contract: Any) -> Any:
        if not self.enabled:
            self.calls.append({"name": name, "route": "baseline", "reason": "disabled"})
            return self.baseline_q4_linear(x, view, name, contract)

        owner = getattr(view, "owner_key", None)
        if owner is None:
            self.calls.append({"name": name, "route": "baseline", "reason": "owner_key_missing"})
            return self.baseline_q4_linear(x, view, name, contract)
        try:
            row_start, row_stop = self.packed_range(view)
        except Exception as exc:
            self.calls.append({"name": name, "route": "baseline",
                               "reason": f"packed_range_invalid:{type(exc).__name__}"})
            return self.baseline_q4_linear(x, view, name, contract)
        if int(row_start) != 0:
            self.calls.append({"name": name, "route": "baseline",
                               "reason": "partial_q4_row_view_legacy_fallback",
                               "row_range": [int(row_start), int(row_stop)]})
            return self.baseline_q4_linear(x, view, name, contract)
        key = (owner, int(row_start), int(row_stop))
        if self.cache_contains(key, name, int(row_start), int(row_stop)):
            self.calls.append({"name": name, "route": "baseline", "reason": "resident_weight_cache_hit"})
            return self.baseline_q4_linear(x, view, name, contract)

        adapter = self.adapter_getter()
        try:
            segments = plan_fold_segments(
                matrix_name=name, row_start=int(row_start), row_stop=int(row_stop),
                columns=int(view.logical_shape_nk[1]), adapter=adapter,
                tile_rows=fold_tile_rows_for(int(view.logical_shape_nk[1])),
                branch_segments=self.branch_segments,
            )
        except Exception as exc:
            self.calls.append({"name": name, "route": "baseline",
                               "reason": f"branch_plan_invalid:{type(exc).__name__}"})
            return self.baseline_q4_linear(x, view, name, contract)

        # The complete Q/K/V segment set is checked before the candidate
        # callback can launch any tile. If one part cannot use pair2, delegate
        # the whole view to the original Q4 decoder/fold path.
        try:
            calls = self.prepare_pair2_calls(view, segments)
            reason = self.pair2_preflight(view, segments, calls, adapter)
        except Exception as exc:
            calls = ()
            reason = f"pair2_preflight_error:{type(exc).__name__}"
        if reason:
            self.calls.append({"name": name, "route": "baseline", "reason": reason,
                               "planned_segments": [segment.branch for segment in segments]})
            return self.baseline_q4_linear(x, view, name, contract)

        call = {
            "name": name,
            "route": "pair2",
            "cache_key": [int(owner), int(row_start), int(row_stop)],
            "segments": [{
                "branch": segment.branch,
                "packed_rows_relative": list(segment.packed_rows),
                "adapter_up_rows_relative": list(segment.adapter_up_rows),
                "dense_output_rows_relative": list(segment.dense_output_rows),
                "effective_scale": segment.effective_scale,
                "rank": segment.rank,
                "gemm_tile_rows": [list(tile) for tile in segment.tile_rows],
            } for segment in segments],
        }
        self.calls.append(call)
        # Never catch this call. It may have launched pair2 tiles and written
        # part of the folded weight; retrying the original route would hide the
        # error and could use a partially modified output.
        return self.candidate_pair2_linear(x, view, name, contract, segments, calls)

    def summary(self) -> dict[str, Any]:
        return {"enabled": self.enabled,
                "pair2_calls": sum(row["route"] == "pair2" for row in self.calls),
                "baseline_calls": sum(row["route"] == "baseline" for row in self.calls),
                "calls": list(self.calls)}


def dispatch_plan(*, route: str, q4_enabled: bool,
                  qresident_enabled: bool) -> dict[str, Any]:
    """Resolve route-specific switches without changing sampler parameters."""
    if route not in ("A", "B"):
        raise ValueError("H3 route must be the existing 'A' or 'B'")
    return {
        "route": route,
        "q4_pair2_enabled": bool(route == "B" and q4_enabled),
        "qresident_enabled": bool(route == "B" and qresident_enabled),
    }

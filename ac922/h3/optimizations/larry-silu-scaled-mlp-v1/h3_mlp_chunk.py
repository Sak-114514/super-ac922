"""Sequence-chunked H3 SwiGLU MLP candidate for memory-bounded execution.

The caller supplies already-produced block hidden states and captured/recomputed
AdaLN modulation rows. Q4 weights may be resident row views; the supplied linear
callback controls their decode and GEMM policy. This helper never expands the
complete dense projection output across all tokens.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from h3_block0 import (
    Q4LinearContract,
    RuntimeLora,
    _gated_residual_segmented,
    _linear,
    _normalize_modulation_segments,
    rms_norm,
)
_SM70_SILU_CALLS = 0
_MLP_SCALE = 1.0 / 128.0


def _slice_modulation_spans(
    spans: list[tuple[int, int, int]], start: int, stop: int
) -> list[tuple[int, int, int]]:
    """Clip token modulation spans to `[start, stop)` and rebase to zero."""
    result: list[tuple[int, int, int]] = []
    for span_start, span_stop, row_id in spans:
        lo = max(start, span_start)
        hi = min(stop, span_stop)
        if lo < hi:
            result.append((lo - start, hi - start, row_id))
    return result


def _sm70_silu_and_mul(fc1_output: Any, *, out: Any = None) -> Any:
    """Apply the existing fused SM70 SiLU-and-multiply op to gate-first FC1."""
    global _SM70_SILU_CALLS
    import torch

    if fc1_output.ndim != 2 or fc1_output.shape[-1] % 2:
        raise ValueError("fused H3 SiLU input must be [tokens, 2*ffn]")
    value = fc1_output if fc1_output.is_contiguous() else fc1_output.contiguous()
    if out is None:
        out = torch.empty((value.shape[0], value.shape[-1] // 2),
                          device=value.device, dtype=value.dtype)
    torch.ops._C.silu_and_mul(out, value)
    _SM70_SILU_CALLS += 1
    return out


def sm70_silu_call_count() -> int:
    return _SM70_SILU_CALLS


def _raw_scaled_projection(q4_linear, value, weight, name, precision, scale_store):
    import torch

    value = value.float()
    if scale_store is None or not value.is_contiguous():
        operand = (value * _MLP_SCALE).to(dtype=precision.activation_dtype)
    else:
        operand = torch.empty(value.shape, device=value.device, dtype=precision.activation_dtype)
        # The existing native K/V store accepts [tokens, heads, width]. A
        # single head is one complete MLP operand row with the same rounding.
        scale_store(value.unsqueeze(1), operand.unsqueeze(1), _MLP_SCALE)
    result = q4_linear(operand, weight, name, precision)
    if result.dtype != precision.output_dtype:
        raise TypeError(f"{name} returned {result.dtype}, expected {precision.output_dtype}")
    return result


def h3_swiglu_mlp_chunked(
    hidden: Any,
    norm2_weight: Any,
    modulation_rows: Any,
    modulation_row_ids: Any,
    modulation_segments: Any,
    fc1_weight: Any,
    fc2_weight: Any,
    q4_linear: Callable[[Any, Any, str, Q4LinearContract], Any],
    precision: Q4LinearContract,
    *,
    chunk_tokens: int,
    fused_silu_and_mul: Callable[[Any, Any], None] | None = None,
    norm_adaln_fn: Callable[..., tuple[Any, Any]] | None = None,
    lora: Mapping[str, RuntimeLora] | None = None,
    pdmd2_adapter: Any | None = None,
    hidden_size: int | None = None,
    ffn_size: int | None = None,
    eps: float = 1e-5,
    inplace_residual: bool = False,
    reuse_activation: bool = False,
    writeback: Callable[[Any, Any, Any, Any, float], None] | None = None,
    input_scale_store: Callable[[Any, Any, float], None] | None = None,
    release_fc1_early: bool = False,
    silu_scale_op: Callable[[Any], Any] | None = None,
) -> Any:
    """Apply H3 norm2/modulation, SwiGLU FC1/FC2 and gated residual by tokens.

    Each token's K reduction and operation order match `forward_h3_block0`:
    norm2, `x + x*scale + shift`, FC1 with source `/128` scale, source
    gate-before-value split, `value * silu(gate)`, FC2 with `/128` scale,
    then the token's gated residual. Only `chunk_tokens` worth of FC1,
    SwiGLU, and FC2 activations are live at a time. The output itself remains
    a full `[tokens, hidden]` F32 tensor for the following attention residual.

    The Q4 linear callback is called once per projection per token chunk. A
    callback that decodes weights on each call will repeat decode work; a
    resident Q4 provider can reuse its packed weight view. Tile-M changes can
    select a different GEMM algorithm, so callers must compare the resulting
    outputs against their unchunked provider before using a candidate.

    The trial scratch lives for one MLP call. All callbacks consume it on the
    current stream before its next use. The writeback callback accepts one
    contiguous span, the raw FC2 result, and the original reciprocal scale.
    It applies only when FC2 has no separate runtime adapter contribution.
    """
    import torch

    if norm_adaln_fn is None:
        from h3_norm_adaln_triton import rmsnorm_adaln_f32 as norm_adaln_fn

    if inplace_residual and (torch.is_grad_enabled() or hidden.requires_grad):
        raise RuntimeError("in-place chunked MLP requires exclusive inference tensors with autograd disabled")
    if (reuse_activation or writeback is not None or input_scale_store is not None or release_fc1_early) and (
            torch.is_grad_enabled() or hidden.requires_grad):
        raise RuntimeError("trial scratch and writeback require inference tensors")

    if not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be a positive integer")
    if hidden.ndim != 2:
        raise ValueError(f"hidden must be [tokens,hidden], got {tuple(hidden.shape)}")
    tokens, actual_hidden = map(int, hidden.shape)
    hidden_size = actual_hidden if hidden_size is None else int(hidden_size)
    if actual_hidden != hidden_size:
        raise ValueError(f"hidden width {actual_hidden} != hidden_size {hidden_size}")
    if ffn_size is None:
        if fc1_weight is None or len(fc1_weight.logical_shape_nk) != 2:
            raise ValueError("ffn_size is required when FC1 weight has no row-view shape")
        fc1_rows = int(fc1_weight.logical_shape_nk[0])
        if fc1_rows % 2:
            raise ValueError("FC1 output rows must split evenly into gate and value")
        ffn_size = fc1_rows // 2
    ffn_size = int(ffn_size)
    if ffn_size <= 0:
        raise ValueError("ffn_size must be positive")
    if tuple(norm2_weight.shape) != (hidden_size,):
        raise ValueError("norm2 weight shape must match hidden width")
    if modulation_rows.ndim != 3 or tuple(modulation_rows.shape[1:]) != (6, hidden_size):
        raise ValueError("modulation_rows must be [unique_rows,6,hidden]")
    normalized_spans = _normalize_modulation_segments(
        modulation_segments, modulation_row_ids, tokens
    )
    row_ids = [int(v) for v in modulation_row_ids.tolist()]
    row_index = {row_id: i for i, row_id in enumerate(row_ids)}
    expected_fc1 = (ffn_size * 2, hidden_size)
    expected_fc2 = (hidden_size, ffn_size)
    for name, weight, expected in (("fc1", fc1_weight, expected_fc1),
                                   ("fc2", fc2_weight, expected_fc2)):
        shape = tuple(map(int, weight.logical_shape_nk)) if hasattr(weight, "logical_shape_nk") else tuple(map(int, weight.shape))
        if shape != expected:
            raise ValueError(f"{name} weight shape {shape} != {expected}")

    output = hidden if inplace_residual else torch.empty(
        (tokens, hidden_size), device=hidden.device, dtype=torch.float32
    )
    lora = {} if lora is None else lora
    if pdmd2_adapter is not None and lora:
        raise ValueError("PDMD2 and nativekeys/Turbo adapters are distinct modes")
    use_writeback = writeback is not None and pdmd2_adapter is None and "mlp.fc2" not in lora
    scale_store = (input_scale_store if pdmd2_adapter is None and not lora
                   and precision.activation_dtype == torch.float16
                   and precision.output_dtype == torch.float32 else None)
    use_silu_scale = (silu_scale_op is not None and pdmd2_adapter is None and not lora
                      and scale_store is not None and use_writeback)
    if silu_scale_op is not None and not use_silu_scale:
        raise RuntimeError(
            "fused SiLU/scale candidate requires the folded, scale-store FC2 writeback path"
        )
    activation_scratch = None
    for start in range(0, tokens, chunk_tokens):
        stop = min(start + chunk_tokens, tokens)
        residual = hidden[start:stop].float()
        spans = _slice_modulation_spans(normalized_spans, start, stop)
        normed, _row_index = norm_adaln_fn(
            residual, norm2_weight, modulation_rows, row_indexes=row_index,
            spans=spans, shift_index=3, scale_index=4, eps=eps)
        if scale_store is None:
            fc1 = _linear(q4_linear, normed, fc1_weight, "mlp.fc1", None if pdmd2_adapter is not None else lora,
                          precision, scale=_MLP_SCALE)
        else:
            fc1 = _raw_scaled_projection(q4_linear, normed, fc1_weight, "mlp.fc1",
                                         precision, scale_store) / _MLP_SCALE
        if pdmd2_adapter is not None:
            from pdmd2_runtime import add_projection_delta
            fc1 = add_projection_delta(fc1, normed, pdmd2_adapter.fc1, operation_scale=1.0 / 128.0)
        if tuple(fc1.shape) != (stop - start, ffn_size * 2):
            raise ValueError(f"FC1 callback returned {tuple(fc1.shape)}")
        activated = None
        scaled_activated = None
        if reuse_activation:
            if activation_scratch is None:
                activation_scratch = torch.empty((min(tokens, chunk_tokens), ffn_size),
                                                 device=fc1.device, dtype=fc1.dtype)
            activated = activation_scratch[:stop - start]
        if use_silu_scale:
            fc1_input = fc1 if fc1.is_contiguous() else fc1.contiguous()
            scaled_activated = silu_scale_op(fc1_input)
            del fc1_input
            if (scaled_activated.device != fc1.device
                    or scaled_activated.dtype != precision.activation_dtype
                    or tuple(scaled_activated.shape) != (stop - start, ffn_size)
                    or not scaled_activated.is_contiguous()):
                raise TypeError("fused SiLU/scale op returned the wrong FC2 operand ABI")
            # Preserve the existing per-chunk SiLU counter contract even though
            # the candidate replaces the native op with one fused operation.
            global _SM70_SILU_CALLS
            _SM70_SILU_CALLS += 1
        elif fused_silu_and_mul is None:
            activated = _sm70_silu_and_mul(fc1, out=activated)
        else:
            if activated is None:
                activated = torch.empty((stop - start, ffn_size), device=hidden.device,
                                        dtype=fc1.dtype)
            fused_silu_and_mul(activated,
                               fc1 if fc1.is_contiguous() else fc1.contiguous())
        if release_fc1_early:
            # FC1 and the normalized input have no further consumers after
            # SwiGLU is queued. The trial callbacks all use the current stream.
            del fc1, normed
        if use_writeback:
            # Same scale-before-cast boundary as _linear. The fused consumer
            # restores the scale on the completed FP32 GEMM result.
            if use_silu_scale:
                raw_fc2 = q4_linear(scaled_activated, fc2_weight, "mlp.fc2", precision)
                if raw_fc2.dtype != precision.output_dtype:
                    raise TypeError(
                        f"mlp.fc2 returned {raw_fc2.dtype}, expected {precision.output_dtype}"
                    )
            else:
                raw_fc2 = _raw_scaled_projection(q4_linear, activated, fc2_weight, "mlp.fc2",
                                                 precision, scale_store)
            if raw_fc2.dtype != torch.float32:
                raise TypeError("trial writeback requires the original FP32 FC2 output")
            if tuple(raw_fc2.shape) != (stop - start, hidden_size):
                raise ValueError(f"FC2 callback returned {tuple(raw_fc2.shape)}")
            for lo, hi, row_id in spans:
                gate = modulation_rows[row_index[row_id], 5].float()
                writeback(residual[lo:hi], raw_fc2[lo:hi], gate,
                          output[start + lo:start + hi], 1.0 / _MLP_SCALE)
            del residual, activated, scaled_activated, raw_fc2
            if not release_fc1_early:
                del normed, fc1
            continue
        if scale_store is None:
            fc2 = _linear(q4_linear, activated, fc2_weight, "mlp.fc2", None if pdmd2_adapter is not None else lora,
                          precision, scale=_MLP_SCALE).float()
        else:
            fc2 = _raw_scaled_projection(q4_linear, activated, fc2_weight, "mlp.fc2",
                                         precision, scale_store) / _MLP_SCALE
        if pdmd2_adapter is not None:
            from pdmd2_runtime import add_projection_delta
            fc2 = add_projection_delta(fc2, activated, pdmd2_adapter.fc2, operation_scale=1.0 / 128.0).float()
        result = _gated_residual_segmented(
            residual, fc2, modulation_rows, row_index, spans, 5
        )
        if tuple(result.shape) != (stop - start, hidden_size):
            raise ValueError(f"MLP residual callback path returned {tuple(result.shape)}")
        output[start:stop].copy_(result)
        del residual, activated, fc2, result
        if not release_fc1_early:
            del normed, fc1
    return output

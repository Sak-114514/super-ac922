"""Query-chunk H3 attention that retains the complete K/V key range.

This helper chunks projections on the sequence axis but builds a global K/V
cache before attention. Every query chunk therefore attends to every key in
the source sequence. It does not implement tiled/local attention.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from h3_block0 import (
    Q4LinearContract,
    RuntimeLora,
    _gated_residual_segmented,
    _linear,
    _normalize_modulation_segments,
)

SM70_RMSROPE = None  # Parent may bind the validated private F32 kernel.
QUERY_CACHE_CALLS = 0
NORM_ADALN_CALLS = 0
QKV_FUSED_BASE_CALLS = 0


def _clip_spans(spans: list[tuple[int, int, int]], start: int, stop: int) -> list[tuple[int, int, int]]:
    clipped = []
    for lo, hi, row_id in spans:
        begin, end = max(lo, start), min(hi, stop)
        if begin < end:
            clipped.append((begin - start, end - start, row_id))
    return clipped


def _shape_nk(weight: Any) -> tuple[int, int]:
    shape = getattr(weight, "logical_shape_nk", None)
    if shape is None:
        shape = tuple(int(v) for v in weight.shape)
    return tuple(int(v) for v in shape)


def h3_attention_query_chunked_qcache(
    hidden: Any,
    norm1_weight: Any,
    norm_q_weight: Any,
    norm_k_weight: Any,
    modulation_rows: Any,
    modulation_row_ids: Any,
    modulation_segments: Any,
    rope_cos: Any,
    rope_sin: Any,
    qkv_weight: Any,
    out_weight: Any,
    q4_linear: Callable[[Any, Any, str, Q4LinearContract], Any],
    flash_attention: Callable[..., Any],
    precision: Q4LinearContract,
    *,
    query_chunk_tokens: int,
    heads: int,
    head_dim: int,
    rotary_dim: int,
    qkv_lora: RuntimeLora | None = None,
    out_lora: RuntimeLora | None = None,
    qkv_pdmd2_lora: Any | None = None,
    out_pdmd2_lora: Any | None = None,
    reuse_qkv_lora_down: bool = False,
    eps: float = 1e-5,
    kv_scale: float = 1.0 / 128.0,
    attention_query_dtype: Any | None = None,
    cache_layout: str = "bthd",
    inplace_residual: bool = False,
    q_cache_preflight: Callable[..., None] | None = None,
    norm_adaln_fn: Callable[..., tuple[Any, Any]] | None = None,
    writeback: Callable[..., None] | None = None,
    kv_scale_store: Callable[..., None] | None = None,
    fa_window_chunks: int = 1,
    projection_scale: Callable[[Any], bool] | None = None,
) -> Any:
    """Private q-cache candidate with unchanged full-global-K/V attention.

    Q/K/V base rows are projected in one full-row GEMM while the same
    normed/modulated input chunk is live, then split into aliased strided views.
    Q is stored in an additional FP16 [1,T,H,D] cache; a required caller
    preflight receives its exact byte count before any cache is allocated.
    The second pass reads Q from that cache and attends to the full K/V range.
    The cache is local to this call and is released at return.

    The added Q4/FA work preserves global attention visibility but can change
    cuBLAS batching and FP16 rounding. Validate numerics on a model capture.
    """
    import math
    global QUERY_CACHE_CALLS, NORM_ADALN_CALLS, QKV_FUSED_BASE_CALLS
    import torch
    import torch.nn.functional as F

    if norm_adaln_fn is None:
        from h3_norm_adaln_triton import rmsnorm_adaln_f32 as norm_adaln_fn

    if inplace_residual and (torch.is_grad_enabled() or hidden.requires_grad):
        raise RuntimeError("in-place streamed attention requires exclusive inference tensors with autograd disabled")

    if not isinstance(query_chunk_tokens, int) or query_chunk_tokens <= 0:
        raise ValueError("query_chunk_tokens must be a positive integer")
    if hidden.ndim != 2:
        raise ValueError(f"hidden must be [tokens,hidden], got {tuple(hidden.shape)}")
    tokens, hidden_size = map(int, hidden.shape)
    if heads <= 0 or head_dim <= 0:
        raise ValueError("H3 attention heads and head_dim must be positive")
    inner_size = heads * head_dim
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and no greater than head_dim")
    if rope_cos.shape != (tokens, rotary_dim) or rope_sin.shape != (tokens, rotary_dim):
        raise ValueError("rope_cos and rope_sin must have shape [tokens, rotary_dim]")
    if not math.isfinite(kv_scale) or kv_scale <= 0:
        raise ValueError("kv_scale must be finite and positive")
    if attention_query_dtype is None or attention_query_dtype != torch.float16:
        raise ValueError("Q-cache candidate currently supports the H3 FP16 attention query contract")
    if cache_layout != "bthd":
        raise ValueError("the integrated H3 Q-cache path is validated only for BTHD")
    if q_cache_preflight is None:
        raise ValueError("Q-cache candidate requires a caller-supplied memory preflight")
    if fa_window_chunks not in (1, 4):
        raise ValueError("trial FlashAttention window groups must be one or four")
    if fa_window_chunks == 4 and (query_chunk_tokens % 128 or heads == 14):
        raise ValueError("trial FA windows require aligned M128 chunks and the non-fixed kernel route")
    if (writeback is not None or kv_scale_store is not None or fa_window_chunks != 1) and (
        torch.is_grad_enabled() or hidden.requires_grad
    ):
        raise RuntimeError("trial attention writeback and scale-store require inference tensors")
    if tuple(norm1_weight.shape) != (hidden_size,):
        raise ValueError("norm1 weight must match hidden width")
    if tuple(norm_q_weight.shape) != (head_dim,) or tuple(norm_k_weight.shape) != (head_dim,):
        raise ValueError("Q/K norm weights must match head_dim")
    if modulation_rows.ndim != 3 or tuple(modulation_rows.shape[1:]) != (6, hidden_size):
        raise ValueError("modulation rows must have shape [rows,6,hidden]")
    spans = _normalize_modulation_segments(modulation_segments, modulation_row_ids, tokens)
    if (qkv_pdmd2_lora is not None or out_pdmd2_lora is not None) and (qkv_lora is not None or out_lora is not None):
        raise ValueError("PDMD2 and nativekeys/Turbo LoRA cannot be mixed")
    if reuse_qkv_lora_down and qkv_pdmd2_lora is not None:
        raise ValueError("PDMD2 Q/K/V shards use independent down factors and cannot share a QKV LoRA down result")
    if reuse_qkv_lora_down and qkv_lora is not None and (
        torch.is_grad_enabled() or hidden.requires_grad or qkv_lora.down.requires_grad or qkv_lora.up.requires_grad
    ):
        raise RuntimeError("shared QKV LoRA down reuse requires autograd-disabled inference tensors")
    row_ids = [int(v) for v in modulation_row_ids.tolist()]
    row_index = {row_id: i for i, row_id in enumerate(row_ids)}
    if _shape_nk(qkv_weight) != (3 * inner_size, hidden_size):
        raise ValueError(f"QKV weight shape {_shape_nk(qkv_weight)} does not match H3")
    if _shape_nk(out_weight) != (hidden_size, inner_size):
        raise ValueError(f"out projection shape {_shape_nk(out_weight)} does not match H3")
    if qkv_lora is not None:
        if tuple(qkv_lora.down.shape[1:]) != (hidden_size,) or tuple(qkv_lora.up.shape) != (3 * inner_size, qkv_lora.down.shape[0]):
            raise ValueError("QKV LoRA must have shared down and fused three-part up factors")
    if out_lora is not None:
        if tuple(out_lora.down.shape[1:]) != (inner_size,) or tuple(out_lora.up.shape) != (hidden_size, out_lora.down.shape[0]):
            raise ValueError("out projection LoRA shapes do not match H3")

    qkv_rows = _shape_nk(qkv_weight)[0]
    if qkv_rows != 3 * inner_size:
        raise ValueError(f"fused QKV row count {qkv_rows} != {3 * inner_size}")
    # The candidate adds one global F16 Q cache alongside the normal K/V cache.
    cache_shape = (1, tokens, heads, head_dim)
    q_cache_bytes = tokens * inner_size * torch.empty((), dtype=torch.float16).element_size()
    # P0 (qcache-preflight-audit-20261101 §3): the two F32 Q staging rows this
    # candidate adds per chunk (projected Q + RMSNorm+RoPE output) are already
    # inside the joint gate attention workspace rate (2*INNER component of
    # WS_ATTN_BYTES_PER_TOKEN). Passing them again as candidate extra
    # double-counted that transient (56 MiB @ chunk 1024 / 28 MiB @ 512).
    window_rows = query_chunk_tokens * fa_window_chunks
    if fa_window_chunks == 4 and tokens > query_chunk_tokens:
        # The wider FP16 result stays live during out_proj of its subchunks.
        # Count the whole result in addition to the existing workspace budget.
        q_cache_preflight(int(q_cache_bytes), additional_workspace_bytes=min(tokens, window_rows) * inner_size * 2)
    else:
        q_cache_preflight(int(q_cache_bytes))
    q_cache = torch.empty(cache_shape, device=hidden.device, dtype=torch.float16)
    QUERY_CACHE_CALLS += 1
    k_cache = torch.empty(cache_shape, device=hidden.device, dtype=torch.float16)
    v_cache = torch.empty_like(k_cache)
    # The nativekeys Q/K/V branches share the same F32 down projection because
    # each chunk's normed/modulated input is unchanged between the K/V cache
    # pass and the later Q pass. PDMD2 has independent down factors per shard
    # and intentionally does not use this cache.
    shared_lora_down = None
    if qkv_lora is not None and reuse_qkv_lora_down:
        shared_lora_down = torch.empty(
            (tokens, qkv_lora.down.shape[0]), device=hidden.device, dtype=torch.float32
        )
    for start in range(0, tokens, query_chunk_tokens):
        stop = min(start + query_chunk_tokens, tokens)
        chunk_spans = _clip_spans(spans, start, stop)
        residual = hidden[start:stop].float()
        x, _row_index = norm_adaln_fn(
            residual, norm1_weight, modulation_rows,
            row_indexes=row_index, spans=chunk_spans,
            shift_index=0, scale_index=1, eps=eps)
        NORM_ADALN_CALLS += 1
        # Reuse this exact norm/modulation result for Q and K/V projections.
        # The original Q/K/V rows are contiguous in one GGUF tensor. One base
        # GEMM reduces launch/setup overhead; keep the exact cache key expected
        # by release_attention_projection_cache so its layer-boundary lifetime
        # remains unchanged.
        qkv_base = _linear(q4_linear, x, qkv_weight, "attn.qkv_proj", None, precision)
        if tuple(qkv_base.shape) != (stop - start, 3 * inner_size):
            raise ValueError("combined QKV base projection returned unexpected dimensions")
        if not qkv_base.is_contiguous():
            raise ValueError("combined QKV base projection must return contiguous row-major output")
        QKV_FUSED_BASE_CALLS += 1
        q, k, v = qkv_base.split(inner_size, dim=-1)
        expected_view_stride = (3 * inner_size, 1)
        if any(tuple(part.stride()) != expected_view_stride for part in (q, k, v)):
            raise ValueError("combined Q/K/V split views have unexpected strides")
        del qkv_base
        if qkv_pdmd2_lora is not None:
            from pdmd2_runtime import add_projection_delta
            q = add_projection_delta(q, x, qkv_pdmd2_lora.q)
            k = add_projection_delta(k, x, qkv_pdmd2_lora.k)
            v = add_projection_delta(v, x, qkv_pdmd2_lora.v)
        elif qkv_lora is not None:
            down = F.linear(x.float(), qkv_lora.down.float())
            if shared_lora_down is not None:
                shared_lora_down[start:stop].copy_(down)
            q_up = qkv_lora.up[:inner_size]
            k_up = qkv_lora.up[inner_size:2 * inner_size]
            v_up = qkv_lora.up[2 * inner_size:]
            q = q.float() + qkv_lora.strength * F.linear(down, q_up.float())
            k = k.float() + qkv_lora.strength * F.linear(down, k_up.float())
            v = v.float() + qkv_lora.strength * F.linear(down, v_up.float())
            del down, q_up, k_up, v_up
        del x, residual
        projected_shape = (stop - start, inner_size)
        if tuple(q.shape) != projected_shape or tuple(k.shape) != projected_shape or tuple(v.shape) != projected_shape:
            raise ValueError("Q4 Q/K/V provider returned unexpected H3 dimensions")
        shape = (stop - start, heads, head_dim)
        q = q.reshape(*shape)
        k = k.reshape(*shape)
        v = v.reshape(*shape)
        if SM70_RMSROPE is None:
            raise RuntimeError("private SM70 fused RMSNorm+RoPE kernel was not bound")
        q = SM70_RMSROPE(q, norm_q_weight, rope_cos[start:stop], rope_sin[start:stop], eps)
        k = SM70_RMSROPE(k, norm_k_weight, rope_cos[start:stop], rope_sin[start:stop], eps)
        # Match encoder-v3: K/V are scaled before their FP16 conversion.
        q_value = q if attention_query_dtype is None else q.to(dtype=attention_query_dtype)
        if kv_scale_store is None:
            k_f16 = (k.float() * float(kv_scale)).to(torch.float16)
            v_f16 = (v.float() * float(kv_scale)).to(torch.float16)
            q_cache[0, start:stop].copy_(q_value)
            k_cache[0, start:stop].copy_(k_f16)
            v_cache[0, start:stop].copy_(v_f16)
            del k_f16, v_f16
        else:
            q_cache[0, start:stop].copy_(q_value)
            kv_scale_store(k, k_cache[0, start:stop], float(kv_scale))
            kv_scale_store(v, v_cache[0, start:stop], float(kv_scale))
        del q, q_value, k, v

    output = hidden if inplace_residual else torch.empty(
        (tokens, hidden_size), device=hidden.device, dtype=torch.float32
    )
    use_projection_fp16 = (
        projection_scale is not None and out_lora is None and out_pdmd2_lora is None
        and heads == 56 and head_dim == 128 and kv_scale == 1.0 / 128.0
        and precision.name == "sm70_fp16_tc" and precision.activation_dtype == torch.float16
        and precision.output_dtype == torch.float32
    )
    window_result = None
    for start in range(0, tokens, query_chunk_tokens):
        stop = min(start + query_chunk_tokens, tokens)
        chunk_spans = _clip_spans(spans, start, stop)
        if window_result is None:
            window_start, window_stop = start, min(start + window_rows, tokens)
            q = q_cache[0, window_start:window_stop].unsqueeze(0).contiguous()
            window_result = flash_attention(
                q, k_cache, v_cache,
                dropout_p=0.0,
                softmax_scale=(head_dim ** -0.5) / float(kv_scale),
                causal=False,
                window_size=(-1, -1),
                softcap=0.0,
            )
            expected_output = (1, window_stop - window_start, heads, head_dim)
            if not isinstance(window_result, torch.Tensor) or tuple(window_result.shape) != expected_output:
                raise ValueError("FlashAttention backend returned unexpected query-window shape")
            if fa_window_chunks == 4 and window_result.dtype != torch.float16:
                raise TypeError("trial FA window budget requires the original FP16 output")
            projection_ready = use_projection_fp16 and projection_scale(window_result)
            del q
        result = (window_result if start == window_start and stop == window_stop
                  else window_result[:, start - window_start:stop - window_start])
        if stop == window_stop:
            window_result = None
        if projection_ready:
            # The scratch window is already rounded to the Q4 provider's
            # FP16 operand. A second _linear staging pass would widen it again.
            out_in = result.reshape(stop - start, inner_size)
            out_base = q4_linear(out_in, out_weight, "attn.out_proj", precision)
            if out_base.dtype != precision.output_dtype:
                raise TypeError("attn.out_proj did not return FP32")
        else:
            result = result.float().mul_(1.0 / float(kv_scale)).squeeze(0)
            out_in = result.reshape(stop - start, inner_size)
            out_base = _linear(q4_linear, out_in, out_weight, "attn.out_proj", None, precision)
        if out_pdmd2_lora is not None:
            from pdmd2_runtime import add_projection_delta
            out_base = add_projection_delta(out_base, out_in, out_pdmd2_lora)
        elif out_lora is not None:
            delta = F.linear(F.linear(out_in.float(), out_lora.down.float()), out_lora.up.float())
            out_base = out_base.float() + float(out_lora.strength) * delta
        out_update = out_base.float()
        base = hidden[start:stop].float()
        if writeback is None:
            gated = _gated_residual_segmented(base, out_update, modulation_rows, row_index,
                                               chunk_spans, gate_index=2)
            output[start:stop].copy_(gated)
            del gated
        else:
            for lo, hi, row_id in chunk_spans:
                gate = modulation_rows[row_index[row_id], 2].float()
                writeback(base[lo:hi], out_update[lo:hi], gate,
                          output[start + lo:start + hi], 1.0)
        del result, out_in, out_base, out_update, base
    del shared_lora_down
    del q_cache
    return output

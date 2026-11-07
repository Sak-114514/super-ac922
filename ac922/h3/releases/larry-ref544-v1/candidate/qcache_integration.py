"""Install the private q-cache helper at H3Block0's dynamic import seam."""
from __future__ import annotations

from typing import Any, Callable

from qcache_memory import RESERVE_BYTES, qcache_budget, require_qcache_budget


def install_qcache_attention(
    attention_module: Any,
    qcache_module: Any,
    torch_module: Any,
    norm_adaln_fn: Callable[..., tuple[Any, Any]],
    *,
    free_bytes_provider: Callable[[Any], int] | None = None,
    cache_reclaimer: Callable[[], None] | None = None,
    preflight_observer: Callable[[dict[str, int]], None] | None = None,
    reserve_bytes: int = RESERVE_BYTES,
) -> Callable[..., Any]:
    """Replace `h3_attention_stream.h3_attention_query_chunked` safely.

    `forward_h3_block0` imports that exact symbol inside the function. The
    installed wrapper injects the required Q-cache callback and checks the
    attention-phase peak Q + full K/V + attention workspace (incl. fold rows
    and F32 Q staging) + dequantized fused-QKV tile + attention-phase
    allocator reserve + free floor before the first cache allocation
    (P1 phase-honest contract; MLP phase gated per-matrix downstream).
    """
    if free_bytes_provider is None:
        def free_bytes_provider(device: Any) -> int:
            return int(torch_module.cuda.mem_get_info(device)[0])
    if cache_reclaimer is None:
        # PyTorch empty_cache releases only unused allocator blocks; active
        # resident weights, inputs, and tensors held by the current layer stay live.
        cache_reclaimer = torch_module.cuda.empty_cache

    def qcache_attention(*positional: Any, **kwargs: Any) -> Any:
        hidden = kwargs.get("hidden")
        if hidden is None or hidden.ndim != 2:
            raise ValueError("Q-cache integration requires [tokens,hidden] input")
        if kwargs.get("cache_layout") != "bthd":
            raise ValueError("integrated H3 candidate is restricted to BTHD")
        if kwargs.get("attention_query_dtype") != torch_module.float16:
            raise ValueError("integrated H3 candidate requires FP16 attention queries")

        tokens = int(hidden.shape[0])
        heads = int(kwargs["heads"])
        head_dim = int(kwargs["head_dim"])
        chunk_tokens = int(kwargs["query_chunk_tokens"])

        def preflight(requested_q_bytes: int, *, additional_workspace_bytes: int = 0) -> None:
            budget = qcache_budget(tokens, heads, head_dim, chunk_tokens,
                                   reserve_bytes=reserve_bytes,
                                   additional_workspace_bytes=additional_workspace_bytes)
            if int(requested_q_bytes) != budget.query_cache_bytes:
                raise MemoryError("Q-cache request differs from exact FP16 BTHD byte count")
            free_initial = int(free_bytes_provider(hidden.device))
            reclaim_calls = 0
            free_after_reclaim = free_initial
            try:
                require_qcache_budget(free_initial, budget,
                                      "Q-cache + global K/V + attention workspace + qkv tile")
            except MemoryError:
                cache_reclaimer()
                reclaim_calls = 1
                free_after_reclaim = int(free_bytes_provider(hidden.device))
                details = {
                    "free_before_bytes": free_initial,
                    "free_after_cache_reclaim_bytes": free_after_reclaim,
                    "empty_cache_calls": reclaim_calls,
                    "query_cache_bytes": budget.query_cache_bytes,
                    "global_kv_bytes": budget.global_kv_bytes,
                    "chunk_workspace_bytes": budget.chunk_workspace_bytes,
                    "qkv_dense16_tile_bytes": budget.qkv_dense16_tile_bytes,
                    "additional_workspace_bytes": budget.additional_workspace_bytes,
                    "allocator_reserve_bytes": budget.reserve_bytes,
                    "minimum_free_bytes": budget.minimum_free_bytes,
                    "required_free_bytes": budget.required_free_bytes,
                    "preflight_passed": int(free_after_reclaim >= budget.required_free_bytes),
                }
                if preflight_observer is not None:
                    preflight_observer(details)
                try:
                    require_qcache_budget(
                        free_after_reclaim, budget,
                        "Q-cache + global K/V + attention workspace + qkv tile after empty_cache")
                except MemoryError as exc:
                    raise MemoryError(
                        f"Q-cache joint preflight still insufficient after one empty_cache: "
                        f"initial_free={free_initial}, post_reclaim_free={free_after_reclaim}, "
                        f"required_free={budget.required_free_bytes}; protections unchanged"
                    ) from exc
                return

            if preflight_observer is not None:
                preflight_observer({
                    "free_before_bytes": free_initial,
                    "free_after_cache_reclaim_bytes": free_after_reclaim,
                    "empty_cache_calls": reclaim_calls,
                    "query_cache_bytes": budget.query_cache_bytes,
                    "global_kv_bytes": budget.global_kv_bytes,
                    "chunk_workspace_bytes": budget.chunk_workspace_bytes,
                    "qkv_dense16_tile_bytes": budget.qkv_dense16_tile_bytes,
                    "additional_workspace_bytes": budget.additional_workspace_bytes,
                    "allocator_reserve_bytes": budget.reserve_bytes,
                    "minimum_free_bytes": budget.minimum_free_bytes,
                    "required_free_bytes": budget.required_free_bytes,
                    "preflight_passed": 1,
                })

        return qcache_module.h3_attention_query_chunked_qcache(
            *positional, **kwargs,
            q_cache_preflight=preflight,
            norm_adaln_fn=norm_adaln_fn,
        )

    attention_module.h3_attention_query_chunked = qcache_attention
    return qcache_attention

"""Pure byte accounting for the temporary full-sequence H3 Q cache.

P1 phase-honest contract (qcache-preflight-audit-20261101 §7.2; chunk512 lane
2026-11-01): the joint Q-cache preflight guards the ATTENTION phase only.
The MLP decode train has its own per-matrix gate (probe ``q4_linear``:
448 MiB resident reserve + fold term, unchanged), so MLP-phase workspace no
longer cross-sums into this budget (h3_block0 runs the MLP train after the
attention call returns and the Q/K/V caches are released; the true peak is
the max of the two phases, not their sum). The allocator reserve is the
attention-phase reserve, 192 MiB (operator authorization 2026-11-01: with the
qkv tile and fold rows now explicitly inside the physical terms, the
reserve's remaining duty is allocator fragmentation only; measured worst
fragmentation 114-123 MiB at chunk-128, diluting as chunk grows - the
fasth3@1024 valley sat 0.4 MiB from the model); the 256 MiB free floor
stays the hard runtime invariant enforced continuously by the probe.
"""
from __future__ import annotations

from dataclasses import dataclass

MIB = 1 << 20
Q4_MIN_RESERVE_BYTES = 192 * MIB
Q4_MIN_FREE_BYTES = 256 * MIB
RESERVE_BYTES = Q4_MIN_RESERVE_BYTES

# Attention-phase transient peak per chunk token, measured calibration from
# the fasth3@1024 PASS judgment (AUDIT §5: pass-1 peak 261,472,256 B over a
# 1024-token chunk = 255,344 B/token, bit-exact valley decomposition).
# Per-token decomposition:
#   fold tile rows (F32)       4*HIDDEN*4 =  86,016 B   (fold_fa1_support
#                              FOLD_TILE_BUDGET_BYTES = 88,080,384 = 1024 * 86,016)
#   fused-qkv base rows (F32)  3*INNER*4   =  86,016 B
#   RoPE F32 q,k rows          2*INNER*4   =  57,344 B   (the two F32 Q
#                              staging tensors; P0 removed their duplicate
#                              count as the pre-P1 "candidate extra" term)
#   F16 staging/conversions    measured remainder  25,968 B
# This replaces the pre-P1 cross-phase formula
#   chunk_tokens * (4*INNER + 2*FFN + 4*HIDDEN) * 4
# whose 2*FFN term summed in MLP-phase fc1-out rows never co-resident with
# Q/K/V. The fold temporaries that ARE live at the attention-phase valley are
# inside this rate (86,016 B/token); the fold decode-time workspace keeps its
# own explicit per-matrix gate term (probe ``fold_preflight_extra_bytes``).
WS_ATTN_BYTES_PER_TOKEN = 255_344


@dataclass(frozen=True)
class QCacheBudget:
    query_cache_bytes: int
    global_kv_bytes: int
    chunk_workspace_bytes: int
    reserve_bytes: int
    minimum_free_bytes: int
    qkv_dense16_tile_bytes: int = 0
    additional_workspace_bytes: int = 0

    @property
    def allocation_bytes(self) -> int:
        return (self.query_cache_bytes + self.global_kv_bytes +
                self.chunk_workspace_bytes + self.qkv_dense16_tile_bytes +
                self.additional_workspace_bytes)

    @property
    def required_free_bytes(self) -> int:
        return self.allocation_bytes + self.reserve_bytes + self.minimum_free_bytes


def qkv_dense16_tile_bytes(inner: int, hidden_size: int) -> int:
    """Dequantized fused-QKV weight tile (Q4_K -> FP16) live at the
    attention-phase valley: full 3*inner x hidden F16 matrix = 231,211,008 B
    (220.5 MiB) for the H3 geometry. Measured resident in the fasth3@1024
    judgment run (AUDIT §5) and previously only covered implicitly by the
    allocator reserve; now explicitly accounted (P1)."""
    return 3 * inner * hidden_size * 2


def qcache_budget(
    tokens: int,
    heads: int,
    head_dim: int,
    chunk_tokens: int,
    *,
    hidden_size: int = 5376,
    ffn_size: int = 14336,
    reserve_bytes: int = Q4_MIN_RESERVE_BYTES,
    minimum_free_bytes: int = Q4_MIN_FREE_BYTES,
    additional_workspace_bytes: int = 0,
) -> QCacheBudget:
    values = (tokens, heads, head_dim, chunk_tokens, hidden_size, ffn_size,
              reserve_bytes, minimum_free_bytes, additional_workspace_bytes)
    if any(not isinstance(value, int) or value < 0 for value in values):
        raise ValueError("Q-cache budget dimensions and limits must be non-negative integers")
    if min(tokens, heads, head_dim, chunk_tokens, hidden_size, ffn_size) <= 0:
        raise ValueError("Q-cache budget dimensions must be positive")
    if reserve_bytes < Q4_MIN_RESERVE_BYTES:
        raise ValueError("Q-cache budget must retain at least the 192 MiB attention-phase allocation reserve (operator-authorized 2026-11-01)")
    if minimum_free_bytes < Q4_MIN_FREE_BYTES:
        raise ValueError("Q-cache budget must retain at least the 256 MiB free-memory floor")

    inner = heads * head_dim
    query_cache = tokens * inner * 2  # FP16, BTHD
    global_kv = 2 * tokens * inner * 2  # FP16 K and V, BTHD
    # Attention-phase transient (see WS_ATTN_BYTES_PER_TOKEN): fold tile rows
    # + fused-QKV base staging + the two F32 Q staging tensors + F16
    # conversions. The pre-P1 candidate-extra term is no longer added on top:
    # those two F32 Q staging rows are the 2*INNER component inside this rate.
    workspace = chunk_tokens * WS_ATTN_BYTES_PER_TOKEN
    tile = qkv_dense16_tile_bytes(inner, hidden_size)
    return QCacheBudget(query_cache, global_kv, workspace,
                        reserve_bytes, minimum_free_bytes,
                        qkv_dense16_tile_bytes=tile,
                        additional_workspace_bytes=additional_workspace_bytes)


def require_qcache_budget(free_bytes: int, budget: QCacheBudget, phase: str) -> None:
    if free_bytes < 0:
        raise ValueError("free GPU memory cannot be negative")
    if free_bytes < budget.required_free_bytes:
        raise MemoryError(
            f"{phase}: GPU free {free_bytes} < attention-phase "
            f"Q+K/V+workspace+qkv-tile+reserve "
            f"{budget.required_free_bytes} (Q={budget.query_cache_bytes}, "
            f"K/V={budget.global_kv_bytes}, workspace={budget.chunk_workspace_bytes}, "
            f"qkv_dense16_tile={budget.qkv_dense16_tile_bytes}, "
            f"candidate_extra={budget.additional_workspace_bytes}, "
            f"reserve={budget.reserve_bytes}, floor={budget.minimum_free_bytes})"
        )

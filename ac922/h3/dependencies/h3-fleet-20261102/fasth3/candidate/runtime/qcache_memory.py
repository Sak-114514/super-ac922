"""Pure byte accounting for the temporary full-sequence H3 Q cache."""
from __future__ import annotations

from dataclasses import dataclass

MIB = 1 << 20
Q4_MIN_RESERVE_BYTES = 448 * MIB  # explicitly authorized joint-cache admission relaxation
Q4_MIN_FREE_BYTES = 256 * MIB
RESERVE_BYTES = 512 * MIB  # default/provider reserve remains unchanged


@dataclass(frozen=True)
class QCacheBudget:
    query_cache_bytes: int
    global_kv_bytes: int
    chunk_workspace_bytes: int
    reserve_bytes: int
    minimum_free_bytes: int
    additional_workspace_bytes: int = 0

    @property
    def allocation_bytes(self) -> int:
        return (self.query_cache_bytes + self.global_kv_bytes +
                self.chunk_workspace_bytes + self.additional_workspace_bytes)

    @property
    def required_free_bytes(self) -> int:
        return self.allocation_bytes + self.reserve_bytes + self.minimum_free_bytes


def qcache_budget(
    tokens: int,
    heads: int,
    head_dim: int,
    chunk_tokens: int,
    *,
    hidden_size: int = 5376,
    ffn_size: int = 14336,
    reserve_bytes: int = RESERVE_BYTES,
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
        raise ValueError("Q-cache budget must retain at least the authorized 448 MiB joint-cache reserve")
    if minimum_free_bytes < Q4_MIN_FREE_BYTES:
        raise ValueError("Q-cache budget must retain at least the 256 MiB free-memory floor")

    inner = heads * head_dim
    query_cache = tokens * inner * 2  # FP16, BTHD
    global_kv = 2 * tokens * inner * 2  # FP16 K and V, BTHD
    # Retain the existing per-layer workspace estimate and add two F32 Q
    # staging tensors: the projected Q and the simultaneous RMSNorm+RoPE
    # output. The later FP16 conversion is smaller than this peak.
    workspace = chunk_tokens * (4 * inner + 2 * ffn_size + 4 * hidden_size) * 4
    return QCacheBudget(query_cache, global_kv, workspace,
                        reserve_bytes, minimum_free_bytes,
                        additional_workspace_bytes)


def require_qcache_budget(free_bytes: int, budget: QCacheBudget, phase: str) -> None:
    if free_bytes < 0:
        raise ValueError("free GPU memory cannot be negative")
    if free_bytes < budget.required_free_bytes:
        raise MemoryError(
            f"{phase}: GPU free {free_bytes} < Q+K/V+workspace+reserve "
            f"{budget.required_free_bytes} (Q={budget.query_cache_bytes}, "
            f"K/V={budget.global_kv_bytes}, workspace={budget.chunk_workspace_bytes}, "
            f"candidate_extra={budget.additional_workspace_bytes}, "
            f"reserve={budget.reserve_bytes}, floor={budget.minimum_free_bytes})"
        )


def direct_q4_allocation_bytes(rows: int, k: int, input_rows: int,
                               fold_workspace_bytes: int, check_rows: int = 0) -> int:
    """Peak live bytes on a direct-Q4 cache miss, excluding caller reserve.

    FP16 dense output persists. Verification, LoRA folding, and GEMM are
    sequential phases; they do not hold their temporary tensors together.
    The direct CUDA decoder has no FP32 decoded-weight staging allocation.
    GEMM includes the actual FP16 activation conversion and FP32 result.
    """
    if min(rows, k, input_rows) <= 0 or min(fold_workspace_bytes, check_rows) < 0 or check_rows > rows:
        raise ValueError('invalid direct Q4 allocation dimensions')
    dense16 = rows * k * 2
    verification = check_rows * k * 8  # reference F32/F16 + bounded check slack
    gemm = input_rows * k * 2 + input_rows * rows * 4
    return dense16 + max(verification, fold_workspace_bytes, gemm)

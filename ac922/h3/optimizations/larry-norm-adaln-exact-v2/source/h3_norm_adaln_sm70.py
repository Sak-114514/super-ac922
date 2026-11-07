"""No-Triton H3 F32 RMSNorm+segmented-AdaLN path using the installed SM70 op."""
from __future__ import annotations

from typing import Any, Mapping


def rmsnorm_adaln_f32(
    x: Any,
    norm_weight: Any,
    modulation_rows: Any,
    *,
    row_indexes: Mapping[int, int],
    spans: list[tuple[int, int, int]],
    shift_index: int,
    scale_index: int,
    eps: float = 1e-5,
) -> tuple[Any, None]:
    """Preserve F32 arithmetic while using the existing fused SM70 RMSNorm op."""
    import torch

    if x.dtype != torch.float32 or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("SM70 RMSNorm+AdaLN expects contiguous F32 [tokens,hidden]")
    if norm_weight.shape != (x.shape[1],):
        raise ValueError("SM70 RMSNorm weight must match hidden width")
    if modulation_rows.ndim != 3 or tuple(modulation_rows.shape[1:]) != (6, x.shape[1]):
        raise ValueError("modulation rows must have shape [rows,6,hidden]")
    if not (0 <= shift_index < 6 and 0 <= scale_index < 6):
        raise ValueError("shift and scale indices must be in [0,6)")
    if not hasattr(torch.ops, "_C") or not hasattr(torch.ops._C, "rms_norm"):
        raise RuntimeError("the validated SM70 torch.ops._C.rms_norm operator is unavailable")

    weight32 = norm_weight.to(device=x.device, dtype=torch.float32).contiguous()
    normalized = torch.empty_like(x)
    torch.ops._C.rms_norm(normalized, x, weight32, float(eps))
    output = torch.empty_like(x)
    cursor = 0
    for start, stop, row_id in spans:
        start, stop, row_id = int(start), int(stop), int(row_id)
        if start != cursor or stop <= start or stop > x.shape[0]:
            raise ValueError("modulation spans must cover input rows in order without gaps")
        if row_id not in row_indexes:
            raise ValueError(f"missing modulation row for ID {row_id}")
        mod = modulation_rows[int(row_indexes[row_id])]
        base = normalized[start:stop]
        output[start:stop].copy_(base + base * mod[scale_index].float() + mod[shift_index].float())
        cursor = stop
    if cursor != x.shape[0]:
        raise ValueError("modulation spans do not cover the full input")
    return output, None

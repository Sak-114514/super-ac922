#!/usr/bin/env python3
"""LoRA fold core: W_eff = W + strength * (U @ D) applied at Q4 decode time.

Purpose: eliminate the per-chunk PDMD2 LoRA path (264 skinny F32 SGEMM per
layer plus repeated BF16->F32 factor casts and full-width scale temporaries)
by folding the LoRA delta once per layer per step into the freshly decoded
FP16 base weights.

The reference implementation mirrors the exact current-path arithmetic of
``pdmd2_runtime._factor_output`` (scaled F.linear pairs) so the CPU test
measures only the fold's numerical deviation, not unrelated changes.

CPU-only. No GPU, no shared-runtime edits.
"""
from __future__ import annotations

import math
from typing import Any


def fold_delta(up: Any, down: Any, strength: float, *, out_dtype: Any = None) -> Any:
    """Compute the folded LoRA delta weight [N, K] for y = x @ W.T semantics.

    up:   [N, rank]   (LoRA up factor, rows = output channels)
    down: [rank, K]   (LoRA down factor, cols = input channels)
    strength: effective_scale (e.g. 1/16 for the Turbo rank-128 adapter)

    Returns strength * (up.float() @ down.float()), optionally cast to
    out_dtype (FP16 in the production path).
    """
    import torch

    if up.ndim != 2 or down.ndim != 2 or up.shape[1] != down.shape[0]:
        raise ValueError(f"fold factor shape mismatch: {tuple(up.shape)} @ {tuple(down.shape)}")
    if not math.isfinite(float(strength)):
        raise ValueError("fold strength must be finite")
    delta = torch.mm(up.float(), down.float()) * float(strength)
    if out_dtype is not None:
        delta = delta.to(out_dtype)
    return delta


def apply_fold_to_dense16(dense16: Any, up: Any, down: Any, strength: float,
                          *, tile_rows: int = 4096) -> Any:
    """Fold LoRA into a decoded FP16 base weight, tile-by-tile, in place-safe.

    dense16: [N, K] FP16 decoded base weight (destination, modified in place).
    Computes delta in FP32 per [tile_rows, K] slice and adds it into dense16
    so peak extra memory is one tile, matching the decode arena pattern.
    """
    import torch

    if dense16.ndim != 2:
        raise ValueError("dense16 must be a 2-D [N, K] weight")
    n = dense16.shape[0]
    for start in range(0, n, tile_rows):
        end = min(start + tile_rows, n)
        delta_tile = fold_delta(up[start:end], down, strength)
        dense16[start:end] += delta_tile.to(dense16.dtype)
    return dense16


def reference_delta_output(x: Any, up: Any, down: Any, strength: float,
                           operation_scale: float = 1.0) -> Any:
    """Exactly mirror pdmd2_runtime._factor_output arithmetic (scaled pairs).

    value = ((x*s) @ down.T / s * s) @ up.T / s * strength
    """
    import torch.nn.functional as F

    scale = float(operation_scale)
    value = F.linear(x.float() * scale, down.float())
    if scale != 1.0:
        value = value / scale
    value = F.linear(value.float() * scale, up.float())
    if scale != 1.0:
        value = value / scale
    return value * float(strength)


def folded_delta_output(x: Any, up: Any, down: Any, strength: float,
                        operation_scale: float = 1.0, *, weight_dtype: Any = None) -> Any:
    """Production-shaped folded path: delta pre-rounded at weight level.

    delta_w = fold_delta(up, down, strength) cast to weight_dtype (FP16 in
    production), then output = x.float() @ delta_w.T. operation_scale cancels
    analytically in the fold, so the scaled pair is skipped entirely.
    """
    import torch

    delta_w = fold_delta(up, down, strength, out_dtype=weight_dtype)
    return torch.mm(x.float(), delta_w.float().t())


def relative_l2(a: Any, b: Any) -> float:
    import torch

    diff = (a.float() - b.float())
    denom = b.float().norm()
    if float(denom) == 0.0:
        return float(diff.norm())
    return float(diff.norm() / denom)

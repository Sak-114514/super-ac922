"""Strictly gated H3 LightVAE SwiGLU fusion with the measured allocator shape."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any


TARGET_SHAPE = (1, 1797, 16384)
OUTPUT_SHAPE = (1, 1797, 8192)
STABLE_LIBRARY = Path(
    "/home/debian/ac922-vllm/latest-build/verify-site/vllm/"
    "_C_stable_libtorch.abi3.so"
)
STABLE_LIBRARY_SHA256 = "46493e766086cfd146ef9382ae3e8d1f8d9448ecc24cb6b7d6b9552aaad55733"
SCRATCH_BYTES_PER_FUSED_CALL = 1 * 1797 * 8192 * 2

_INSTALLED_STATS: dict[str, Any] | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _operator_registered(torch: Any) -> bool:
    try:
        torch._C._dispatch_find_schema_or_throw("_C::mul_and_silu", "")
        return True
    except (AttributeError, RuntimeError):
        return False


def _load_stable_library(torch: Any) -> str:
    if not STABLE_LIBRARY.is_file():
        raise FileNotFoundError(f"pinned stable libtorch library is missing: {STABLE_LIBRARY}")
    actual = _sha256(STABLE_LIBRARY)
    if actual != STABLE_LIBRARY_SHA256:
        raise RuntimeError(
            "pinned stable libtorch library digest differs: "
            f"expected {STABLE_LIBRARY_SHA256}, got {actual}"
        )
    if not _operator_registered(torch):
        torch.ops.load_library(str(STABLE_LIBRARY))
    if not _operator_registered(torch):
        raise RuntimeError("stable libtorch library did not register _C::mul_and_silu")
    return actual


def _fallback_reason(z: Any, torch: Any) -> str | None:
    if tuple(z.shape) != TARGET_SHAPE:
        return "shape"
    device = z.device
    if getattr(device, "type", None) != "cuda" or getattr(device, "index", None) not in (None, 0):
        return "device"
    if z.dtype != torch.float16:
        return "dtype"
    if not z.is_contiguous():
        return "layout"
    if z.data_ptr() % 16:
        return "alignment"
    return None


def _patch_swiglu(swiglu_class: type, torch: Any, functional: Any,
                  stats: dict[str, Any]) -> None:
    original_forward = swiglu_class.forward

    def forward(module: Any, x: Any) -> Any:
        # Keep projection count and z materialization identical to the original path.
        z = module.proj(x)
        stats["projection_calls"] += 1
        reason = _fallback_reason(z, torch)
        if reason is not None:
            stats["fallback_calls"] += 1
            reasons = stats["fallback_reasons"]
            reasons[reason] = reasons.get(reason, 0) + 1
            value, gate = z.chunk(2, dim=-1)
            return value * functional.silu(gate)

        stats["fused_calls"] += 1
        # This same-sized F.silu intermediate is intentional. The measured full-RGB
        # bitwise match depends on this allocation preceding the fused output.
        scratch = torch.empty(OUTPUT_SHAPE, device=z.device, dtype=z.dtype)
        out = torch.empty(OUTPUT_SHAPE, device=z.device, dtype=z.dtype)
        torch.ops._C.mul_and_silu(out, z)
        # Retain scratch through the synchronous operator launch call, then release it.
        del scratch
        return out

    forward.__name__ = original_forward.__name__
    forward.__doc__ = original_forward.__doc__
    swiglu_class.forward = forward


def install() -> dict[str, Any]:
    """Install the decoder hook and return its JSON-serializable live counters."""
    global _INSTALLED_STATS, _PATCHED_CLASS
    if _INSTALLED_STATS is not None:
        return _INSTALLED_STATS

    import torch
    import torch.nn.functional as functional
    from lightvae.base_vae.h3_vae_decoder import _SwiGLU

    library_sha256 = _load_stable_library(torch)
    stats: dict[str, Any] = {
        "hook": "value-first-gate-second",
        "target_shape": list(TARGET_SHAPE),
        "required_device": "cuda:0",
        "required_dtype": "float16",
        "required_contiguous": True,
        "required_data_ptr_alignment_bytes": 16,
        "operator": "torch.ops._C.mul_and_silu(out, z)",
        "stable_library": str(STABLE_LIBRARY),
        "stable_library_sha256": library_sha256,
        "scratch_shape": list(OUTPUT_SHAPE),
        "scratch_bytes_per_fused_call": SCRATCH_BYTES_PER_FUSED_CALL,
        "projection_calls": 0,
        "fused_calls": 0,
        "fallback_calls": 0,
        "fallback_reasons": {},
    }
    _patch_swiglu(_SwiGLU, torch, functional, stats)
    _INSTALLED_STATS = stats
    return stats


def reset_stats(stats: dict[str, Any]) -> None:
    """Reset per-decode counters while preserving pinned hook metadata."""
    stats["projection_calls"] = 0
    stats["fused_calls"] = 0
    stats["fallback_calls"] = 0
    stats["fallback_reasons"] = {}


def snapshot_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """Return an independent, JSON-serializable counter snapshot."""
    return copy.deepcopy(stats)

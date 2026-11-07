"""Per-model routing to the pinned H3 SM70 D128 FlashAttention extension.

No import-time Torch, ComfyUI, or CUDA dependency: the dispatch contract can
be inspected and checked on a CPU host.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable

_LOG = logging.getLogger("H3V100FlashAttention")
_EXPECTED_SHA256 = "9d4263f5496fb2f7ab1f84a19709ba2d9039456b5035f812231046e32cf830bd"
_SO_NAME = "_h3_flashattn_fa1_prefetch.cpython-311-powerpc64le-linux-gnu.so"
_DEFAULT_SO = Path(__file__).resolve().parent / "lib" / _SO_NAME
_lock = threading.Lock()
_module: Any = None
_counters = {"fa1": 0, "fallback": 0}
_fallback_reasons: set[str] = set()
_logged_shapes: set[tuple[int, ...]] = set()


class UnsupportedH3Attention(RuntimeError):
    """The target H3 D128 path does not satisfy the proven SM70 ABI."""


def route_decision(
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    heads: int,
    *,
    mask_present: bool,
    skip_reshape: bool,
) -> str:
    """Return fa1 or fallback; reject unsupported target-H3 variants.

    The pinned H3 DiT calls its wrapper with BHSD tensors, skip_reshape=True,
    56 MHA heads, and D=128. The kernel ABI is BSND, D=128, equal Q/K/V heads,
    unmasked, and inference-only.
    """
    h3_d128 = (
        len(q_shape) == 4
        and len(k_shape) == 4
        and len(v_shape) == 4
        and q_shape[-3] in (42, 56)
        and q_shape[-1] == 128
    )
    if not h3_d128:
        return "fallback"
    if heads != q_shape[-3]:
        raise UnsupportedH3Attention("H3 D128 attention head count does not match its tensor")
    if not skip_reshape:
        raise UnsupportedH3Attention("H3 D128 attention changed skip_reshape contract")
    if mask_present:
        raise UnsupportedH3Attention("SM70 D128 FA1 route does not support masks")
    if q_shape != k_shape or k_shape != v_shape:
        raise UnsupportedH3Attention(
            "SM70 D128 FA1 requires equal Q/K/V shapes and MHA; GQA or "
            "rectangular attention is unsupported"
        )
    return "fa1"


def _load_fa1(path: str | os.PathLike[str] | None = None) -> Any:
    global _module
    with _lock:
        if _module is not None:
            return _module
        selected = Path(path or os.environ.get("H3_LARRY_FA1_SO", _DEFAULT_SO))
        if not selected.is_file():
            raise RuntimeError(f"pinned H3 SM70 FlashAttention library is missing: {selected}")
        digest = hashlib.sha256(selected.read_bytes()).hexdigest()
        if digest != _EXPECTED_SHA256:
            raise RuntimeError(f"pinned H3 SM70 FlashAttention SHA-256 mismatch: {selected}")
        spec = importlib.util.spec_from_file_location("_h3_flashattn_fa1_prefetch", selected)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load H3 SM70 FlashAttention extension: {selected}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not callable(getattr(module, "forward", None)):
            raise RuntimeError("pinned H3 SM70 FlashAttention extension lacks forward()")
        _module = module
        _LOG.info("loaded pinned H3 SM70 D128 FA1 kernel sha256=%s", digest)
        return module


def make_attention_override(
    fallback: Callable[..., Any],
    *,
    fa1_module: Any | None = None,
) -> Callable[..., Any]:
    """Build Comfy's optimized_attention_override callback."""
    def attention_override(q: Any, k: Any, v: Any, heads: int, *args: Any,
                           **kwargs: Any) -> Any:
        q_shape = tuple(int(x) for x in q.shape)
        k_shape = tuple(int(x) for x in k.shape)
        v_shape = tuple(int(x) for x in v.shape)
        decision = route_decision(
            q_shape, k_shape, v_shape, int(heads),
            mask_present=kwargs.get("mask") is not None,
            skip_reshape=bool(kwargs.get("skip_reshape", False)),
        )
        if decision == "fallback":
            reason = "non_h3_d128_shape"
            with _lock:
                _counters["fallback"] += 1
                first = reason not in _fallback_reasons
                _fallback_reasons.add(reason)
            if first:
                _LOG.info("FA1 bypassed for non-H3 attention shape %s; using Comfy backend", q_shape)
            return fallback(q, k, v, heads, *args, **kwargs)

        import torch

        if not (q.is_cuda and k.is_cuda and v.is_cuda):
            raise UnsupportedH3Attention("H3 D128 FA1 requires CUDA tensors")
        if q.dtype is not torch.float16 or k.dtype is not q.dtype or v.dtype is not q.dtype:
            raise UnsupportedH3Attention("H3 D128 FA1 requires FP16 Q/K/V tensors")
        if q.device != k.device or k.device != v.device:
            raise UnsupportedH3Attention("H3 D128 FA1 requires Q/K/V on one device")
        if q.requires_grad or k.requires_grad or v.requires_grad:
            raise UnsupportedH3Attention("H3 D128 FA1 is inference-only")
        if tuple(torch.cuda.get_device_capability(q.device)) != (7, 0):
            raise UnsupportedH3Attention("H3 D128 FA1 requires an NVIDIA SM70 device")
        if kwargs.get("attn_precision") is torch.float32:
            raise UnsupportedH3Attention(
                "H3 D128 FA1 cannot honor a force-FP32 attention-score request"
            )

        scale = kwargs.get("scale", q_shape[-1] ** -0.5)
        if scale is None:
            scale = q_shape[-1] ** -0.5
        try:
            scale = float(scale)
        except (TypeError, ValueError) as exc:
            raise UnsupportedH3Attention("H3 D128 FA1 requires a numeric attention scale") from exc

        module = fa1_module if fa1_module is not None else _load_fa1()
        # Comfy H3 passes BHSD with skip_reshape=True; the extension consumes BSND.
        out = module.forward(
            q.permute(0, 2, 1, 3),
            k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3),
            scale,
            0,   # proven extension chooses K64/K128 from sequence length
            64,  # proven query tile
        )
        expected = (q_shape[0], q_shape[2], q_shape[1], q_shape[3])
        if tuple(out.shape) != expected:
            raise RuntimeError(f"SM70 D128 FA1 returned shape {tuple(out.shape)}, expected {expected}")
        if out.dtype is not q.dtype or out.device != q.device:
            raise RuntimeError("SM70 D128 FA1 returned the wrong dtype or device")
        out = out.reshape(q_shape[0], q_shape[2], q_shape[1] * q_shape[3])
        with _lock:
            _counters["fa1"] += 1
            calls = _counters["fa1"]
            first_shape = q_shape not in _logged_shapes
            _logged_shapes.add(q_shape)
        if first_shape or calls % 128 == 0:
            _LOG.info(
                "SM70 FA1 active calls=%d shape=%s key_tile=auto query_tile=64",
                calls, q_shape,
            )
        return out

    return attention_override


def patch_model(model: Any) -> Any:
    """Return a Comfy model clone with this route applied only to that model."""
    from comfy.ldm.modules.attention import optimized_attention

    clone = model.clone()
    transformer_options = clone.model_options.get("transformer_options", {})
    previous = transformer_options.get("optimized_attention_override")

    def fallback(q: Any, k: Any, v: Any, heads: int, *args: Any,
                 **kwargs: Any) -> Any:
        if previous is not None:
            return previous(optimized_attention, q, k, v, heads, *args, **kwargs)
        return optimized_attention(q, k, v, heads, *args, **kwargs)

    override = make_attention_override(fallback)
    clone.set_model_optimized_attention(override)
    # Native H3 prepares its text refiner outside the denoiser forward and
    # does not pass transformer_options there. Scope the same backend to those
    # two private refiner Attention instances without changing global classes.
    diffusion = getattr(clone.model, "diffusion_model", None)
    refiner = getattr(diffusion, "token_refiner", None)
    if refiner is not None:
        count = 0
        for module in refiner.modules():
            if getattr(module, "heads", None) in (42, 56) and getattr(module, "head_dim", None) == 128:
                module._larry_v100_attention = override
                count += 1
        _LOG.info("scoped SM70 FA1 to %d native H3 text-refiner Attention instances", count)
    return clone


def stats() -> dict[str, Any]:
    with _lock:
        return {
            **_counters,
            "fallback_reasons": sorted(_fallback_reasons),
            "fa1_sha256": _EXPECTED_SHA256,
        }

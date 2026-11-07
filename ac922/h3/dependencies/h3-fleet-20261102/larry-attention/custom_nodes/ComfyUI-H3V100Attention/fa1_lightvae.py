"""Instance-scoped LightVAE D64 FA1 route for ComfyUI's H3 video decoder."""
from __future__ import annotations

import hashlib
import importlib
import logging
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable

_LOG = logging.getLogger("H3LightVAE-D64-FA1")
_ROOT = Path("/home/debian/ac922-vllm/1Cat-vLLM/flash-attention-v100")
_EXPECTED = {
    "flash_attn_v100/__init__.py":
        "3f290446558020ff9c35888d0693b557ab48f7782531b598429772cf30d87a74",
    "flash_attn_v100/flash_attn_interface.py":
        "211d1e5e16de8b6e1b2a5d66812349034eff943f25f0ffd11ec6db7c93c601c8",
    "flash_attn_v100/legacy_policy.py":
        "dcafcc8d655522ffb0cc4a98bdfb9461f3d9a603aa6dcb8fdd572c9b7dea8e4d",
    "flash_attn_v100_cuda.cpython-311-powerpc64le-linux-gnu.so":
        "ca97bc0dadf89fdeeef87f84c2990894de522cc2960652349b09fdfaef7bb75c",
}
_lock = threading.Lock()
_flash_function: Callable[..., Any] | None = None
_calls = 0
_patched_blocks = 0
_ORIGINAL_ATTENTION = "_h3_v100_d64_fa1_original_attention"
_PATCHED_ATTENTION = "_h3_v100_d64_fa1_patched_attention"


class UnsupportedLightVAEAttention(RuntimeError):
    """A decoder attention call does not match the verified V100 D64 ABI."""


def validate_d64_shape(
    q_shape: tuple[int, ...],
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    heads: int,
    dim_head: int,
    causal: bool = False,
) -> None:
    """Validate the self-attention geometry accepted by the D64 path."""
    if causal:
        raise UnsupportedLightVAEAttention("V100 D64 path is configured noncausal")
    if heads != 32 or dim_head != 64:
        raise UnsupportedLightVAEAttention("V100 D64 path requires 32 heads of width 64")
    if len(q_shape) != 4 or q_shape[-3:] != (32, q_shape[-2], 64):
        raise UnsupportedLightVAEAttention("expected BHSD input [B,32,S,64]")
    if q_shape != k_shape or k_shape != v_shape:
        raise UnsupportedLightVAEAttention(
            "LightVAE D64 route expects equal Q/K/V self-attention shapes"
        )
    if min(q_shape[0], q_shape[2]) <= 0:
        raise UnsupportedLightVAEAttention("attention batch and sequence must be non-empty")


def bhmd_to_comfy_output(out: Any) -> Any:
    """Match Comfy Attention.attention: BHSD -> B,S,H*D."""
    if len(out.shape) != 4:
        raise RuntimeError(f"V100 D64 output must be BHSD, got {tuple(out.shape)}")
    batch, heads, sequence, dim_head = (int(x) for x in out.shape)
    return out.transpose(1, 2).reshape(batch, sequence, heads * dim_head)


def _checked_attention():
    """Load the existing POWER9 extension only after verifying its package pins."""
    global _flash_function
    with _lock:
        if _flash_function is not None:
            return _flash_function
        root = Path(os.environ.get("H3_V100_FA_ROOT", _ROOT))
        for relative, expected in _EXPECTED.items():
            path = root / relative
            if not path.is_file():
                raise RuntimeError(f"pinned V100 D64 attention asset is missing: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                raise RuntimeError(f"pinned V100 D64 attention SHA-256 mismatch: {path}")

        package_file = root / "flash_attn_v100" / "__init__.py"
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            module = importlib.import_module("flash_attn_v100")
        finally:
            try:
                sys.path.remove(str(root))
            except ValueError:
                pass
        if Path(module.__file__).resolve() != package_file.resolve():
            raise RuntimeError("loaded flash_attn_v100 package from an unexpected path")
        func = getattr(module, "flash_attn_bhmd_func", None)
        if not callable(func):
            raise RuntimeError("pinned flash_attn_v100 package lacks flash_attn_bhmd_func")
        _flash_function = func
        return func


def validate_decoder(model: Any) -> list[tuple[int, Any]]:
    """Validate every D64 decoder attention before modifying any instance."""
    if bool(getattr(model, "noncausal", False)):
        raise UnsupportedLightVAEAttention(
            "noncausal block decoder has a separate direct optimized_attention path"
        )
    decoder = getattr(model, "decoder", None)
    blocks = getattr(decoder, "transformer_blocks", None)
    if blocks is None or len(blocks) == 0:
        raise UnsupportedLightVAEAttention("LightVAE requires a ViT3DDecoder transformer block list")

    attention_modules = []
    for index, block in enumerate(blocks):
        attention = getattr(block, "attn", None)
        if attention is None:
            raise UnsupportedLightVAEAttention(f"decoder block {index} has no Attention module")
        heads = int(getattr(attention, "heads", -1))
        dim_head = int(getattr(attention, "dim_head", -1))
        if heads != 32 or dim_head != 64:
            raise UnsupportedLightVAEAttention(
                f"decoder block {index} is heads={heads}, dim_head={dim_head}; expected 32x64"
            )
        if not callable(getattr(attention, "attention", None)):
            raise UnsupportedLightVAEAttention(
                f"decoder block {index} has no callable Attention.attention method"
            )
        if getattr(attention, _PATCHED_ATTENTION, False):
            raise UnsupportedLightVAEAttention(
                f"decoder block {index} has an FA1 method but the LightVAE patch marker is missing"
            )
        attention_modules.append((index, attention))
    return attention_modules


def _make_attention_method(
    flash_attention: Callable[..., Any], heads: int, dim_head: int, index: int
) -> Callable[..., Any]:
    def route(query, key, value):
        global _calls
        validate_d64_shape(
            tuple(int(x) for x in query.shape),
            tuple(int(x) for x in key.shape),
            tuple(int(x) for x in value.shape),
            heads,
            dim_head,
            causal=False,
        )
        import torch

        if not (query.is_cuda and key.is_cuda and value.is_cuda):
            raise UnsupportedLightVAEAttention("V100 D64 route requires CUDA inputs")
        if query.dtype is not torch.float16 or key.dtype is not query.dtype or value.dtype is not query.dtype:
            raise UnsupportedLightVAEAttention("V100 D64 route requires existing FP16 inputs")
        if query.device != key.device or key.device != value.device:
            raise UnsupportedLightVAEAttention("Q/K/V must share a device")
        if query.requires_grad or key.requires_grad or value.requires_grad:
            raise UnsupportedLightVAEAttention("V100 D64 route is inference-only")
        if tuple(torch.cuda.get_device_capability(query.device)) != (7, 0):
            raise UnsupportedLightVAEAttention("V100 D64 route requires NVIDIA SM70")

        out = flash_attention(query, key, value, causal=False)
        if tuple(out.shape) != tuple(query.shape):
            raise RuntimeError(
                f"V100 D64 attention block {index} returned {tuple(out.shape)} "
                f"for input {tuple(query.shape)}"
            )
        if out.dtype is not query.dtype or out.device != query.device:
            raise RuntimeError(f"V100 D64 attention block {index} changed dtype or device")
        out = bhmd_to_comfy_output(out)
        expected = (query.shape[0], query.shape[2], query.shape[1] * query.shape[3])
        if tuple(out.shape) != tuple(expected):
            raise RuntimeError(
                f"V100 D64 attention block {index} returned Comfy shape {tuple(out.shape)}, "
                f"expected {tuple(expected)}"
            )
        with _lock:
            _calls += 1
            calls = _calls
        if calls == 1 or calls % 128 == 0:
            _LOG.info("V100 D64 FA1 active calls=%d shape=%s", calls, tuple(query.shape))
        # Match the original Attention.attention postprocessing exactly.
        return torch.nan_to_num(out)

    return route


def patch_decoder_attention(
    model: Any,
    attention_modules: list[tuple[int, Any]],
    flash_attention: Callable[..., Any],
) -> int:
    """Patch the selected LightVAE decoder instance and roll back on failure."""
    changed = []
    try:
        for index, attention in attention_modules:
            original = attention.attention
            route = _make_attention_method(
                flash_attention,
                int(attention.heads),
                int(attention.dim_head),
                index,
            )
            changed.append((attention, original))
            setattr(attention, _ORIGINAL_ATTENTION, original)
            setattr(attention, _PATCHED_ATTENTION, True)
            attention.attention = route
        count = len(changed)
        setattr(model, "_h3_v100_d64_fa1", True)
        setattr(model, "_h3_v100_d64_fa1_blocks", count)
        return count
    except Exception:
        for attention, original in reversed(changed):
            attention.attention = original
            for marker in (_ORIGINAL_ATTENTION, _PATCHED_ATTENTION):
                if hasattr(attention, marker):
                    delattr(attention, marker)
        for marker in ("_h3_v100_d64_fa1", "_h3_v100_d64_fa1_blocks"):
            if hasattr(model, marker):
                delattr(model, marker)
        raise


def patch_lightvae(vae: Any) -> Any:
    """Patch this private LightVAE loader instance's D64 methods for its lifetime."""
    global _patched_blocks
    if getattr(vae, "_h3_v100_d64_fa1", False):
        return vae
    if not bool(getattr(vae, "use_decoder", False)):
        raise UnsupportedLightVAEAttention(
            "select a LightVAE decoder before adding the V100 D64 attention node"
        )
    if not hasattr(vae, "base_vae"):
        raise UnsupportedLightVAEAttention(
            "input must come from the H3 LightVAELoader, not the original VAE loader"
        )
    if bool(getattr(vae, "use_encoder", False)):
        raise UnsupportedLightVAEAttention(
            "the V100 D64 node expects LightVAE encoder=none and the original H3 encoder"
        )
    model = getattr(vae, "first_stage_model", None)
    if model is None:
        raise UnsupportedLightVAEAttention("LightVAE has no first_stage_model")
    if getattr(model, "_h3_v100_d64_fa1", False):
        raise UnsupportedLightVAEAttention(
            "decoder was patched outside this LightVAE instance; refusing ambiguous cache state"
        )

    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

    if not isinstance(model, MiniMaxH3VideoVAE):
        raise UnsupportedLightVAEAttention("input LightVAE does not wrap MiniMaxH3VideoVAE")

    attention_modules = validate_decoder(model)
    flash_attention = _checked_attention()
    count = patch_decoder_attention(model, attention_modules, flash_attention)
    if count <= 0:
        raise UnsupportedLightVAEAttention("no decoder D64 attention instances were patched")
    vae._h3_v100_d64_fa1 = True
    vae._h3_v100_d64_fa1_blocks = count
    with _lock:
        _patched_blocks = count
    return vae


def stats() -> dict[str, Any]:
    with _lock:
        return {
            "calls": _calls,
            "patched_decoder_blocks": _patched_blocks,
            "package_root": str(Path(os.environ.get("H3_V100_FA_ROOT", _ROOT))),
            "extension_sha256": _EXPECTED["flash_attn_v100_cuda.cpython-311-powerpc64le-linux-gnu.so"],
        }

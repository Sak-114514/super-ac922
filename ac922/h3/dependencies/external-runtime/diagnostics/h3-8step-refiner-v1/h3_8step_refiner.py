"""Isolated H3 8-step TokenRefiner candidate and schedule contract.

This module consumes the original Q4 H3 TokenRefiner weights and the official
LightX2V H3 Turbo 8-step adapter's two TokenRefiner LoRA blocks. It never
loads PDMD2 weights or a previously generated refiner tensor. CUDA execution
is caller-owned; this module does not initialize or select a device.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

NFE = 8
RANK = 128
ALPHA = 8
EFFECTIVE_SCALE = ALPHA / RANK
VIDEO_SHIFT = 6.0
AUDIO_SHIFT = 3.0
EXPECTED_SEED = 42
EXPECTED_SIZE = (1280, 736, 124, 24)
EXPECTED_ADAPTER_SIZE = 1_383_677_808
EXPECTED_ADAPTER_SHA256 = "9b0efe3613b43a84e30febaa43af27432ea9d0711eac7bba904b2556b175f6d4"
EXPECTED_Q4_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
EXPECTED_CONTEXT_SHA256 = "4ce039c72c77d7c4295876c1e55dc1e52e98ae96a2f9c215d754492ff6bbea11"
EXPECTED_TAGS_SHA256 = "2453dd330378576656f1f0303023080b57c9136609716e77518d2ab294dd8f22"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shift_sigma(q: float, shift: float) -> float:
    q, shift = float(q), float(shift)
    if not (math.isfinite(q) and 0.0 <= q <= 1.0 and math.isfinite(shift) and shift > 0.0):
        raise ValueError("flow sigma requires q in [0,1] and positive finite shift")
    return shift * q / (1.0 + (shift - 1.0) * q)


def official_simple_q_grid(nfe: int = NFE) -> tuple[float, ...]:
    """Return ModelTC's q_i=(NFE-i)/NFE grid (terminal zero is not an NFE)."""
    if nfe != 8:
        raise ValueError("this candidate is pinned to the official 8-NFE adapter")
    return tuple((nfe - i) / nfe for i in range(nfe))


def simple_scheduler_q_grid(nfe: int = NFE, timestep_count: int = 1000) -> tuple[float, ...]:
    """Mirror sd.cpp SimpleScheduler integer indexing for the 8-step case."""
    if nfe != 8 or timestep_count != 1000:
        raise ValueError("expected the pinned 8-NFE, 1000-step SimpleScheduler contract")
    factor = float(timestep_count) / float(nfe)
    return tuple(float(timestep_count - 1 - int(i * factor) + 1) / timestep_count
                 for i in range(nfe))


def build_schedule_contract() -> dict[str, Any]:
    q_official = official_simple_q_grid()
    q_simple = simple_scheduler_q_grid()
    if q_official != q_simple:
        raise AssertionError("official ModelTC and local SimpleScheduler q grids differ")
    video = tuple(shift_sigma(q, VIDEO_SHIFT) for q in q_simple) + (0.0,)
    audio = tuple(shift_sigma(q, AUDIO_SHIFT) for q in q_simple) + (0.0,)
    return {
        "scheduler": "SimpleScheduler",
        "nfe": NFE,
        "modeltc_q": list(q_official),
        "simple_scheduler_q": list(q_simple),
        "video_shift": VIDEO_SHIFT,
        "audio_shift": AUDIO_SHIFT,
        "video_sigmas": list(video),
        "audio_sigmas": list(audio),
        "terminal_zero_is_not_an_extra_nfe": True,
        "first_call": {
            "sigma_video": video[0],
            "sigma_audio": audio[0],
            "video_t": 1.0 - video[0],
            "audio_t": 1.0 - audio[0],
            "audio_model_input_scale": audio[0] / video[0],
        },
    }


def validate_real_seed42_input_bundle(bundle_dir: Path, *, strict_known_hashes: bool = True) -> dict[str, Any]:
    """Validate existing source-seed assets; preserve their original provenance.

    The saved bundle was captured with video/audio shifts 12/3. Its first state
    has sigma=1, so the initial x_t and audio_model_input_scale=1 are unchanged
    for the target 8-step 6/3 schedule. This deliberately does not reuse the
    old schedule for calls 2-8.
    """
    import numpy as np

    root = Path(bundle_dir)
    sampler_path = root / "sampler-manifest.json"
    if not sampler_path.is_file():
        raise FileNotFoundError(sampler_path)
    sampler = json.loads(sampler_path.read_text())
    if sampler.get("schema") != "H3_FIRST_STEP_INPUT_CAPTURE_CPU_V3":
        raise ValueError("unexpected H3 sampler input schema")
    if sampler.get("model_forward") is not False or sampler.get("vae_forward") is not False:
        raise ValueError("seed bundle must stop before the DiT and VAE")
    if int(sampler.get("seed", -1)) != EXPECTED_SEED:
        raise ValueError("expected source Philox seed 42")
    if (int(sampler.get("width", -1)), int(sampler.get("height", -1)),
        int(sampler.get("frames", -1)), int(sampler.get("fps", -1))) != EXPECTED_SIZE:
        raise ValueError("expected the captured 1280x736x124@24 input")
    if sampler.get("rng") != "encoder-v3 PhiloxRNG/CUDA_RNG":
        raise ValueError("sampler bundle does not identify the source Philox RNG")
    if float(sampler.get("sigma0", -1.0)) != 1.0 or float(sampler.get("timestep", -1.0)) != 1000.0:
        raise ValueError("the reused source input is not the sigma=1 first-call state")
    if float(sampler.get("flow_shift", -1.0)) != 12.0 or float(sampler.get("audio_shift", -1.0)) != 3.0:
        raise ValueError("unexpected original capture shifts; preserve source provenance and re-evaluate first-call invariance")
    if not math.isclose(shift_sigma(1.0, VIDEO_SHIFT), float(sampler["sigma0"]), abs_tol=0.0):
        raise AssertionError("8-step video shift changed initial sigma")
    if not math.isclose(shift_sigma(1.0, AUDIO_SHIFT), float(sampler["sigma0"]), abs_tol=0.0):
        raise AssertionError("8-step audio shift changed initial sigma")

    required = ("packed_input.bin", "model_input.bin", "context.bin", "text_tags.bin",
                "encoder_token_ids.i32")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"seed bundle missing required files: {missing}")
    packed_meta = json.loads((root / "packed_input.json").read_text())
    context_meta = json.loads((root / "context.json").read_text())
    tags_meta = json.loads((root / "text_tags.json").read_text())
    if packed_meta.get("shape") != [80, 46, 37, 25, 1] or packed_meta.get("dtype") != "float32":
        raise ValueError("seed-42 packed latent shape/dtype mismatch")
    if int(packed_meta.get("bytes", -1)) != 13_616_000:
        raise ValueError("seed-42 packed latent byte count mismatch")
    if context_meta.get("shape") != [5120, 155] or context_meta.get("dtype") != "float32":
        raise ValueError("real Qwen3-VL/ClipProj context metadata mismatch")
    if tags_meta.get("shape") != [155]:
        raise ValueError("condition tag/token-ID count mismatch")
    if (root / "packed_input.bin").stat().st_size != 13_616_000:
        raise ValueError("packed input has the wrong size")
    if (root / "model_input.bin").stat().st_size != 13_616_000:
        raise ValueError("model input has the wrong size")
    if sha256_file(root / "packed_input.bin") != sha256_file(root / "model_input.bin"):
        raise ValueError("initial packed latent and model input must be byte-identical at sigma=1")
    context_sha = sha256_file(root / "context.bin")
    tags_sha = sha256_file(root / "text_tags.bin")
    if strict_known_hashes and (context_sha != EXPECTED_CONTEXT_SHA256 or tags_sha != EXPECTED_TAGS_SHA256):
        raise ValueError("real condition/tag hashes do not match the frozen seed-42 capture")
    context = np.memmap(root / "context.bin", dtype="<f4", mode="r", shape=(155, 5120))
    if not np.isfinite(context).all():
        raise FloatingPointError("captured text condition is non-finite")
    tags = np.fromfile(root / "text_tags.bin", dtype="<i4")
    token_ids = np.fromfile(root / "encoder_token_ids.i32", dtype="<i4")
    if tags.shape != (155,) or token_ids.shape != (155,) or np.any((tags < 0) | (tags > 2)):
        raise ValueError("real 155-token text metadata is invalid")
    schedule = build_schedule_contract()
    return {
        "status": "REAL_SEED42_BUNDLE_VALIDATED_CPU_ONLY",
        "bundle": str(root),
        "seed": EXPECTED_SEED,
        "shape": [1280, 736, 124],
        "source_capture_shifts": {"video": 12.0, "audio": 3.0},
        "target_8step_shifts": {"video": VIDEO_SHIFT, "audio": AUDIO_SHIFT},
        "source_initial_sigma": 1.0,
        "target_first_sigma_video": schedule["first_call"]["sigma_video"],
        "target_first_sigma_audio": schedule["first_call"]["sigma_audio"],
        "first_call_audio_model_input_scale": schedule["first_call"]["audio_model_input_scale"],
        "packed_input_sha256": sha256_file(root / "packed_input.bin"),
        "context_sha256": context_sha,
        "tags_sha256": tags_sha,
        "token_ids_sha256": sha256_file(root / "encoder_token_ids.i32"),
        "target_schedule": schedule,
        "gpu_used": False,
        "dit_forward": False,
        "vae_forward": False,
    }


def validate_adapter_refiner_blocks(adapter_blocks: Sequence[Any], *, hidden_size: int = 5376,
                                    inner: int = 7168, ffn_size: int = 14336,
                                    expected_count: int = 2) -> None:
    """Reject wrong adapter family/rank/scale or incomplete TokenRefiner coverage."""
    projections = {
        "q": (hidden_size, inner), "k": (hidden_size, inner), "v": (hidden_size, inner),
        "out": (inner, hidden_size), "fc1": (hidden_size, 2 * ffn_size),
        "fc2": (ffn_size, hidden_size),
    }
    if len(adapter_blocks) != expected_count:
        raise ValueError(f"expected {expected_count} official 8-step TokenRefiner LoRA blocks")
    if [int(block.index) for block in adapter_blocks] != list(range(expected_count)):
        raise ValueError("8-step TokenRefiner LoRA blocks must be loaded in source order")
    for block in adapter_blocks:
        for name, (in_width, out_width) in projections.items():
            projection = getattr(block, name, None)
            if projection is None:
                raise ValueError(f"8-step refiner block {block.index} lacks {name}")
            if int(projection.rank) != RANK or not math.isclose(
                float(projection.effective_scale), EFFECTIVE_SCALE, rel_tol=0.0, abs_tol=0.0
            ):
                raise ValueError(f"{name} must use official alpha/rank=8/128=0.0625")
            if tuple(projection.down.shape) != (RANK, in_width):
                raise ValueError(f"{name} A factor has unexpected shape {tuple(projection.down.shape)}")
            if tuple(projection.up.shape) != (out_width, RANK):
                raise ValueError(f"{name} B factor has unexpected shape {tuple(projection.up.shape)}")


def _source_scaled_projection_delta(x: Any, projection: Any, operation_scale: float) -> Any:
    """Apply one 8-step LoRA A/B branch after the base projection in F32."""
    import torch.nn.functional as F

    if projection.down.ndim != 2 or projection.up.ndim != 2:
        raise ValueError("8-step LoRA factors must be matrices")
    if projection.down.shape[1] != x.shape[-1] or projection.up.shape[1] != projection.down.shape[0]:
        raise ValueError(f"8-step {projection.module} factor shape mismatch")
    scale = float(operation_scale)
    strength = float(projection.effective_scale)
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(strength):
        raise ValueError("LoRA operation scale and strength must be positive/finite")
    # The source Q4 FC1/FC2 path scales the activation before each factor call
    # and rescales the completed factor result. Q/K/V and out use unit scale.
    value = F.linear(x.float() * scale, projection.down.float())
    if scale != 1.0:
        value = value / scale
    value = F.linear(value.float() * scale, projection.up.float())
    if scale != 1.0:
        value = value / scale
    return value * strength


def _add_qkv_deltas(base_qkv: Any, x: Any, adapter_block: Any) -> Any:
    import torch

    if base_qkv.ndim != 2 or x.ndim != 2 or base_qkv.shape[0] != x.shape[0] or base_qkv.shape[1] % 3:
        raise ValueError("expected token-major fused QKV and input matrices")
    inner = int(base_qkv.shape[1]) // 3
    outputs = []
    for index, name in enumerate(("q", "k", "v")):
        base = base_qkv[:, index * inner:(index + 1) * inner]
        projection = getattr(adapter_block, name)
        if projection.up.shape[0] != inner:
            raise ValueError(f"8-step {name} LoRA output rows do not match fused QKV shard")
        outputs.append(base.float() + _source_scaled_projection_delta(x, projection, 1.0))
    return torch.cat(outputs, dim=-1)


def _add_projection_delta(base: Any, x: Any, projection: Any, operation_scale: float = 1.0) -> Any:
    if base.ndim != 2 or x.ndim != 2 or base.shape[0] != x.shape[0]:
        raise ValueError("LoRA input/base output must be token-major matrices")
    if projection.up.shape[0] != base.shape[-1]:
        raise ValueError("8-step LoRA output rows do not match base projection")
    return base.float() + _source_scaled_projection_delta(x, projection, operation_scale)


def refine_h3_context_with_8step_lora(
    context: Any,
    base_weights: Any,
    adapter_blocks: Sequence[Any],
    q4_linear: Callable[[Any, Any, str, Any], Any],
    flash_attention: Callable[..., Any],
    *,
    runtime_root: Path,
    heads: int = 56,
    head_dim: int = 128,
    hidden_size: int = 5376,
    ffn_size: int = 14336,
    eps: float = 1e-5,
    qk_eps: float = 1e-5,
    kv_scale: float = 1.0 / 128.0,
    precision: Any | None = None,
    apply_lora: bool = True,
) -> Any:
    """Run the Q4 base TokenRefiner plus only the official 8-step LoRA.

    This mirrors the existing H3 source-order TokenRefiner, but keeps the
    official separate Q/K/V factors separate and avoids the legacy PDMD2
    argument/path entirely. The caller supplies the Q4 operator and FA kernel.
    """
    import sys
    import torch

    root = str(Path(runtime_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from h3_block0 import (  # type: ignore[import-not-found]
        _linear,
        encoder_v3_h3_attention,
        fp32_reference_contract,
        rms_norm,
    )
    from h3_token_refiner import _linear_with_bias  # type: ignore[import-not-found]

    inner = heads * head_dim
    validate_adapter_refiner_blocks(adapter_blocks, hidden_size=hidden_size, inner=inner,
                                    ffn_size=ffn_size, expected_count=len(base_weights.blocks))
    if len(base_weights.blocks) != 2:
        raise ValueError("the pinned H3 base has two TokenRefiner blocks")
    if precision is None:
        precision = fp32_reference_contract(torch)
    if context.ndim != 2 or context.shape[1] != base_weights.condition_proj.shape[1]:
        raise ValueError("context must be token-major [tokens,5120]")
    if tuple(base_weights.condition_proj.shape) != (hidden_size, int(context.shape[1])):
        raise ValueError("Q4 base condition projection shape mismatch")
    if tuple(base_weights.final_norm.shape) != (hidden_size,):
        raise ValueError("Q4 base final RMSNorm shape mismatch")
    if not torch.isfinite(context).all():
        raise FloatingPointError("real text condition contains NaN/Inf")

    # Official 8-step release contains no condition_proj LoRA.
    h = _linear_with_bias(context.float(), base_weights.condition_proj,
                          base_weights.condition_bias, "condition_proj", q4_linear,
                          precision, None)
    if tuple(h.shape) != (context.shape[0], hidden_size):
        raise ValueError("Q4 condition projection produced the wrong shape")

    for index, (block, adapter_block) in enumerate(zip(base_weights.blocks, adapter_blocks)):
        for name in ("norm1", "norm2", "norm_q", "norm_k"):
            expected = (head_dim,) if name in ("norm_q", "norm_k") else (hidden_size,)
            if tuple(getattr(block, name).shape) != expected:
                raise ValueError(f"Q4 TokenRefiner block {index} {name} shape mismatch")
        x = h
        normed = rms_norm(x, block.norm1, eps)
        prefix = f"token_refiner.blocks.{index}"
        qkv = _linear(q4_linear, normed, block.qkv, prefix + ".attn.qkv_proj", None, precision)
        if apply_lora:
            qkv = _add_qkv_deltas(qkv, normed, adapter_block)
        if tuple(qkv.shape) != (context.shape[0], 3 * inner):
            raise ValueError("QKV plus 8-step LoRA has unexpected shape")
        q, k, v = qkv.chunk(3, dim=-1)
        q = rms_norm(q.reshape(-1, heads, head_dim), block.norm_q, qk_eps)
        k = rms_norm(k.reshape(-1, heads, head_dim), block.norm_k, qk_eps)
        # H3 TokenRefiner source has no positional-encoding/RoPE operation.
        q = q.permute(1, 0, 2).unsqueeze(0).contiguous()
        k = k.permute(1, 0, 2).unsqueeze(0).contiguous()
        v = v.reshape(-1, heads, head_dim).permute(1, 0, 2).unsqueeze(0).contiguous()
        attention = encoder_v3_h3_attention(q, k, v, flash_attention, kv_scale=kv_scale)
        attention = attention.squeeze(0).permute(1, 0, 2).reshape(-1, inner)
        attended = _linear(q4_linear, attention, block.attention_out,
                           prefix + ".attn.out_proj", None, precision).float()
        if apply_lora:
            attended = _add_projection_delta(attended, attention, adapter_block.out)
        h = x.float() + attended

        normed = rms_norm(h, block.norm2, eps)
        fc1 = _linear(q4_linear, normed, block.fc1, prefix + ".mlp.fc1",
                      None, precision, scale=1.0 / 128.0)
        if apply_lora:
            fc1 = _add_projection_delta(fc1, normed, adapter_block.fc1, operation_scale=1.0 / 128.0)
        if fc1.shape[-1] % 2:
            raise ValueError("Q4 base FC1 output does not split into gate/value halves")
        gate, value = fc1.chunk(2, dim=-1)
        activated = value.float() * torch.nn.functional.silu(gate.float())
        mlp = _linear(q4_linear, activated, block.fc2, prefix + ".mlp.fc2",
                      None, precision, scale=1.0 / 128.0).float()
        if apply_lora:
            mlp = _add_projection_delta(mlp, activated, adapter_block.fc2,
                                        operation_scale=1.0 / 128.0).float()
        h = h.float() + mlp

    output = rms_norm(h, base_weights.final_norm, eps)
    if not torch.isfinite(output).all():
        raise FloatingPointError("8-step TokenRefiner output contains NaN/Inf")
    return output


def prepare_eight_step_first_call_sequence(
    refined_context: Any,
    packed_input: Any,
    text_tags: Any,
    inv_freq: Any,
    video_patch_weight: Any,
    audio_patch_weight: Any,
    *,
    runtime_root: Path,
    video_patch_bias: Any | None = None,
    audio_patch_bias: Any | None = None,
) -> Any:
    """Build the true step-1 H3 sequence using q=1 for both modalities.

    The source seed-42 x_t is valid here because both source and target schedules
    start at sigma=1; no later source schedule values are consumed.
    """
    import sys

    root = str(Path(runtime_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from h3_input_sequence import prepare_h3_unconditional_input  # type: ignore[import-not-found]

    schedule = build_schedule_contract()
    first = schedule["first_call"]
    if first["sigma_video"] != 1.0 or first["sigma_audio"] != 1.0:
        raise AssertionError("official 8-step first call must begin at sigma=1 for both modalities")
    return prepare_h3_unconditional_input(
        refined_context=refined_context,
        packed_input=packed_input,
        text_tags=text_tags,
        inv_freq=inv_freq,
        video_patch_weight=video_patch_weight,
        audio_patch_weight=audio_patch_weight,
        latent_shape_wht=(80, 46, 37),
        audio_length=207,
        video_t=first["video_t"],
        audio_t=first["audio_t"],
        video_channels=24,
        audio_channels=32,
        patch=(1, 2, 2),
        video_patch_bias=video_patch_bias,
        audio_patch_bias=audio_patch_bias,
    )


def load_q4_base_token_refiner(gguf_path: Path, gguf_map_path: Path,
                               *, runtime_root: Path, device: Any = "cpu") -> Any:
    """Load only the two Q4 base TokenRefiner blocks; no old adapter is read."""
    import sys

    root = str(Path(runtime_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from real_block0_torch_runner import GGUFFile  # type: ignore[import-not-found]
    from h3_token_refiner import H3TokenRefinerBlockWeights, H3TokenRefinerWeights  # type: ignore[import-not-found]

    q4_map = json.loads(Path(gguf_map_path).read_text())
    items = q4_map.get("tensors")
    if not isinstance(items, list) or len(items) != int(q4_map.get("tensor_count", -1)):
        raise ValueError("invalid Q4 H3 GGUF type map")
    expected = {item["source"]: {"qtype": item["qtype"], "shape_kn": item["shape_kn"],
                                  "bytes": int(item["bytes"])} for item in items}
    if len(expected) != len(items):
        raise ValueError("duplicate tensors in Q4 H3 GGUF map")
    expected["__tensor_count__"] = int(q4_map["tensor_count"])
    gguf = GGUFFile(Path(gguf_path), expected)

    def dense(name: str, qtype: str, shape: tuple[int, ...]):
        entry = gguf.entries.get(name)
        if entry is None or entry.type_name != qtype:
            raise ValueError(f"Q4 base tensor type mismatch: {name}")
        shape_kn = tuple(reversed(shape)) if len(shape) == 2 else shape
        if tuple(entry.shape_kn) != shape_kn:
            raise ValueError(f"Q4 base tensor shape mismatch: {name}")
        return gguf.tensor_torch(name, device=device)

    def q4(name: str, shape: tuple[int, int]):
        entry = gguf.entries.get(name)
        if entry is None or entry.type_name != "Q4_K":
            raise ValueError(f"Q4 base matrix missing/not Q4_K: {name}")
        if tuple(entry.shape_kn) != tuple(reversed(shape)):
            raise ValueError(f"Q4 base matrix shape mismatch: {name}")
        return gguf.tensor_q4_view(name)

    blocks = []
    for index in range(2):
        prefix = f"token_refiner.blocks.{index}."
        blocks.append(H3TokenRefinerBlockWeights(
            norm1=dense(prefix + "norm1.weight", "BF16", (5376,)),
            norm2=dense(prefix + "norm2.weight", "BF16", (5376,)),
            norm_q=dense(prefix + "attn.q_norm.weight", "BF16", (128,)),
            norm_k=dense(prefix + "attn.k_norm.weight", "BF16", (128,)),
            qkv=q4(prefix + "attn.qkv_proj.weight", (3 * 7168, 5376)),
            attention_out=q4(prefix + "attn.out_proj.weight", (5376, 7168)),
            fc1=q4(prefix + "mlp.fc1.weight", (2 * 14336, 5376)),
            fc2=q4(prefix + "mlp.fc2.weight", (5376, 14336)),
        ))
    condition_proj = dense("condition_proj.weight", "BF16", (5376, 5120))
    condition_bias = dense("condition_proj.bias", "BF16", (5376,))
    final_norm = dense("token_refiner.final_norm.weight", "BF16", (5376,))
    # The underlying GGUF mmap is retained by the tensor views; keep an explicit
    # owner reference so the Q4 bytes remain valid for the candidate lifetime.
    result = H3TokenRefinerWeights(condition_proj, condition_bias, tuple(blocks), final_norm)
    return Q4BaseTokenRefinerBinding(weights=result, gguf_owner=gguf)


class Q4BaseTokenRefinerBinding:
    """Keep the GGUF mmap owner alive beside the immutable source weight bundle."""

    def __init__(self, weights: Any, gguf_owner: Any):
        self.weights = weights
        self.gguf_owner = gguf_owner


def load_eight_step_refiner_adapters(adapter_weights_path: Path, loader_module_path: Path,
                                     *, device: Any = "cpu", verify_sha: bool = True):
    """Use the isolated `h3_8step_torch` loader; do not convert or pre-scale factors."""
    import importlib.util
    import sys

    module_path = Path(loader_module_path)
    spec = importlib.util.spec_from_file_location("h3_8step_torch_adapter", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    loader = module.EightStepLoraLoader(Path(adapter_weights_path), verify_sha=verify_sha)
    blocks = tuple(loader.load_refiner_block(index, device=device) for index in range(2))
    validate_adapter_refiner_blocks(blocks)
    if int(loader.rank) != RANK or int(loader.alpha) != ALPHA or not math.isclose(
        float(loader.effective_scale), EFFECTIVE_SCALE, rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError("loader did not preserve official alpha=8/rank=128 scale")
    return loader, blocks

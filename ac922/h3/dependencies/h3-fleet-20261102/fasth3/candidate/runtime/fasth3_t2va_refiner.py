#!/usr/bin/env python3
"""Apply the official FastH3 Dense4 T2VA TokenRefiner to a pure-text context.

This runs after the Qwen3-VL-4B text/ClipProj stage. It applies the two exact
`context_embedder` dense deltas, then the 24 rank-64 FastH3 refiner factors to
the two FL2VA GGUF TokenRefiner blocks. IMAGE references are forbidden.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

EXPECTED_BASE_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
EXPECTED_ADAPTER_SHA256 = "4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12"
EXPECTED_ADAPTER_BASE_REVISION = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
EXPECTED_GPU2_UUID = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"
HIDDEN = 5376
CONDITION_WIDTH = 5120
REFINER_BLOCKS = 2
REFINER_MODULES = ("q", "k", "v", "out", "fc1", "fc2")
REFINER_ADAPTER_MODULES = {
    "q": "attn.to_q", "k": "attn.to_k", "v": "attn.to_v",
    "out": "attn.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_ggml_helper(path: Path) -> Any:
    if importlib.util.find_spec("loguru") is None:
        module = ModuleType("loguru")
        module.logger = SimpleNamespace(warning=lambda *_a, **_kw: None)
        sys.modules["loguru"] = module
    spec = importlib.util.spec_from_file_location("fasth3_t2va_ggml_reference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load GGML dequant helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_key(adapter: Any, target: str) -> str:
    keys = [key for key, value in adapter.dense_delta_target_map.items() if value == target]
    if len(keys) != 1:
        raise ValueError(f"expected one FastH3 delta for {target}; got {keys}")
    return keys[0]


def _validate_refiner_blocks(blocks: tuple[Any, ...]) -> None:
    if len(blocks) != REFINER_BLOCKS or [int(block.index) for block in blocks] != [0, 1]:
        raise ValueError("FastH3 T2VA TokenRefiner must have exactly two source-ordered blocks")
    specs = {
        "q": (5376, 7168), "k": (5376, 7168), "v": (5376, 7168),
        "out": (7168, 5376), "fc1": (5376, 28672), "fc2": (14336, 5376),
    }
    for block in blocks:
        for name, (in_width, out_width) in specs.items():
            projection = getattr(block, name)
            if (projection.family != "token_refiner"
                    or int(projection.block_index) != int(block.index)
                    or int(projection.rank) != 64
                    or float(projection.effective_scale) != 1.0
                    or tuple(projection.down.shape) != (64, in_width)
                    or tuple(projection.up.shape) != (out_width, 64)
                    or str(projection.down.dtype) != "torch.bfloat16"
                    or str(projection.up.dtype) != "torch.bfloat16"):
                raise ValueError(f"FastH3 T2VA block {block.index} {name} is not rank64/scale1 BF16")


def _mark_refiner_factor_ledger(adapter: Any) -> None:
    """Record the official safetensors module names after numeric execution.

    The refiner math uses the local q/k/v/out/fc1/fc2 attributes, while the
    adapter ledger is keyed by the original producer projection names.
    """
    for index in range(REFINER_BLOCKS):
        for module in REFINER_MODULES:
            adapter.mark_factor_applied(
                "token_refiner", index, REFINER_ADAPTER_MODULES[module])


def _scaled_factor_delta(x: Any, projection: Any, operation_scale: float = 1.0) -> Any:
    """Run B@A as two source-ordered FP32 projections, strength 1.0."""
    import torch.nn.functional as F

    scale = float(operation_scale)
    if (not math.isfinite(scale) or scale <= 0.0
            or projection.down.ndim != 2 or projection.up.ndim != 2
            or int(projection.down.shape[1]) != int(x.shape[-1])
            or int(projection.up.shape[1]) != int(projection.down.shape[0])
            or float(projection.effective_scale) != 1.0):
        raise ValueError("invalid FastH3 rank-64 TokenRefiner factor contract")
    value = F.linear(x.float() * scale, projection.down.float())
    if scale != 1.0:
        value = value / scale
    value = F.linear(value.float() * scale, projection.up.float())
    if scale != 1.0:
        value = value / scale
    return value


def _refine_context_fast4(context: Any, base_weights: Any, adapter_blocks: tuple[Any, ...],
                          q4_linear: Any, flash_attention: Any, runtime_root: Path) -> Any:
    import torch
    import torch.nn.functional as F

    root = str(Path(runtime_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from h3_block0 import (_linear, encoder_v3_h3_attention,
                           rms_norm, sm70_fp16_tc_contract)
    from h3_token_refiner import _linear_with_bias

    _validate_refiner_blocks(adapter_blocks)
    if context.ndim != 2 or int(context.shape[1]) != CONDITION_WIDTH:
        raise ValueError("ClipProj context must be [tokens,5120]")
    if tuple(base_weights.condition_proj.shape) != (HIDDEN, CONDITION_WIDTH):
        raise ValueError("FL2VA condition projection shape mismatch")
    if tuple(base_weights.condition_bias.shape) != (HIDDEN,):
        raise ValueError("FL2VA condition bias shape mismatch")
    if len(base_weights.blocks) != REFINER_BLOCKS:
        raise ValueError("FL2VA base must supply exactly two TokenRefiner blocks")

    precision = replace(sm70_fp16_tc_contract(torch),
                        name="sm70_f32-condition-interface-q4-tokenrefiner",
                        activation_dtype=torch.float32)
    hidden = _linear_with_bias(context.float(), base_weights.condition_proj,
                               base_weights.condition_bias, "condition_proj",
                               q4_linear, precision, None)
    for index, (block, adapter_block) in enumerate(zip(base_weights.blocks, adapter_blocks)):
        x = hidden
        normed = rms_norm(x, block.norm1, 1e-5)
        prefix = f"token_refiner.blocks.{index}"
        qkv = _linear(q4_linear, normed, block.qkv,
                      prefix + ".attn.qkv_proj", None, precision).float()
        inner = 56 * 128
        if tuple(qkv.shape) != (int(context.shape[0]), 3 * inner):
            raise ValueError("FL2VA TokenRefiner QKV shape mismatch")
        shards = []
        for shard, name in enumerate(("q", "k", "v")):
            base = qkv[:, shard * inner:(shard + 1) * inner]
            shards.append(base + _scaled_factor_delta(normed, getattr(adapter_block, name)))
        qkv = torch.cat(shards, dim=-1)
        q, k, v = qkv.chunk(3, dim=-1)
        q = rms_norm(q.reshape(-1, 56, 128), block.norm_q, 1e-5)
        k = rms_norm(k.reshape(-1, 56, 128), block.norm_k, 1e-5)
        q = q.permute(1, 0, 2).unsqueeze(0).contiguous()
        k = k.permute(1, 0, 2).unsqueeze(0).contiguous()
        v = v.reshape(-1, 56, 128).permute(1, 0, 2).unsqueeze(0).contiguous()
        attention = encoder_v3_h3_attention(q, k, v, flash_attention, kv_scale=1.0 / 128.0)
        attention = attention.squeeze(0).permute(1, 0, 2).reshape(-1, inner)
        attended = _linear(q4_linear, attention, block.attention_out,
                            prefix + ".attn.out_proj", None, precision).float()
        attended = attended + _scaled_factor_delta(attention, adapter_block.out)
        hidden = x.float() + attended

        normed = rms_norm(hidden, block.norm2, 1e-5)
        fc1 = _linear(q4_linear, normed, block.fc1,
                      prefix + ".mlp.fc1", None, precision, scale=1.0 / 128.0).float()
        fc1 = fc1 + _scaled_factor_delta(normed, adapter_block.fc1, operation_scale=1.0 / 128.0)
        if fc1.shape[-1] % 2:
            raise ValueError("FastH3 TokenRefiner FC1 output must split evenly")
        gate, value = fc1.chunk(2, dim=-1)
        activated = value.float() * F.silu(gate.float())
        fc2 = _linear(q4_linear, activated, block.fc2,
                      prefix + ".mlp.fc2", None, precision, scale=1.0 / 128.0).float()
        fc2 = fc2 + _scaled_factor_delta(activated, adapter_block.fc2,
                                         operation_scale=1.0 / 128.0)
        hidden = hidden.float() + fc2
    output = rms_norm(hidden, base_weights.final_norm, 1e-5)
    if output.shape != (int(context.shape[0]), HIDDEN) or not bool(torch.isfinite(output).all()):
        raise FloatingPointError("FastH3 T2VA TokenRefiner output has wrong shape or non-finite values")
    return output


def _guard_contract() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible != EXPECTED_GPU2_UUID or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("FastH3 T2VA refiner must run under the parent GPU2 UUID/PCI_BUS_ID guard")


def _read_t2va_condition_inputs(input_dir: Path) -> dict[str, Any]:
    """Read the real Qwen/ClipProj sidecar contract without dropping RoPE axes.

    The dual-probe emits four Qwen position integers per token. They are
    provenance only in this private TokenRefiner path, but their four-axis
    shape and original bytes must be preserved for downstream bundle checks.
    """
    import numpy as np

    inputs = {
        "context": Path(input_dir) / "fa-0-condition.f32",
        "tags": Path(input_dir) / "fa-0-tags.i32",
        "token_ids": Path(input_dir) / "fa-0-token-ids.i32",
        "positions": Path(input_dir) / "fa-0-qwen-positions.i32",
    }
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    tag_bytes = inputs["tags"].stat().st_size
    if tag_bytes == 0 or tag_bytes % 4:
        raise ValueError("Qwen tag sidecar must be a non-empty int32 vector")
    tokens = tag_bytes // 4
    if inputs["context"].stat().st_size != tokens * CONDITION_WIDTH * 4:
        raise ValueError("Qwen3-VL/ClipProj context must be token-major FP32 [tokens,5120]")
    if inputs["token_ids"].stat().st_size != tokens * 4:
        raise ValueError("token_ids sidecar token count mismatch")
    # This matches the working Ref2VA condition contract: each token retains
    # its four position axes (tokens * 4 int32 values), not one collapsed int.
    if inputs["positions"].stat().st_size != tokens * 4 * 4:
        raise ValueError("positions sidecar token count/axis mismatch; expected 4 int32 axes per token")

    tags = np.fromfile(inputs["tags"], dtype="<i4")
    token_ids = np.fromfile(inputs["token_ids"], dtype="<i4")
    # Keep every source int32 position value. The producer/Ref2VA contract is
    # four values per text token; this refiner validates and hashes them but
    # does not consume or rewrite their numeric contents.
    qwen_positions = np.fromfile(inputs["positions"], dtype="<i4")
    context_cpu = np.fromfile(inputs["context"], dtype="<f4").reshape(tokens, CONDITION_WIDTH)
    if tags.size != tokens or token_ids.size != tokens or qwen_positions.size != tokens * 4:
        raise ValueError("token metadata sidecars have inconsistent lengths or axes")
    if np.any((tags < 0) | (tags > 2)):
        raise ValueError("H3 source tags must be in [0,2]")
    if not np.isfinite(context_cpu).all():
        raise FloatingPointError("ClipProj context contains NaN or Inf")
    return {"paths": inputs, "tokens": tokens, "tags": tags,
            "token_ids": token_ids, "qwen_positions": qwen_positions,
            "qwen_position_values_per_token": 4,
            "context_cpu": context_cpu}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--q4-map", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--adapter-loader", type=Path,
                        default=Path(__file__).with_name("fast4_adapter.py"))
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="directory containing fa-0-condition.f32, tags, token ids and Qwen positions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-hidden", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path,
                        default=Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime"))
    parser.add_argument("--ggml-helper", type=Path,
                        default=Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py"))
    parser.add_argument("--fa-extension-glob", default="/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so")
    parser.add_argument("--min-free-mib", type=int, default=256)
    args = parser.parse_args()
    _guard_contract()
    if args.output.exists() or args.output_hidden.exists():
        raise FileExistsError("refiner outputs must be fresh")
    if args.gguf.stat().st_size != 11_420_663_904:
        raise ValueError("FL2VA Q4 base has unexpected byte size")

    import numpy as np
    import torch
    sys.path.insert(0, str(args.runtime_root.resolve()))
    sys.path.insert(0, str((args.runtime_root / "diagnostics/h3-8step-refiner-v1").resolve()))
    from fast4_adapter import Fast4LoraLoader
    from fast4_runtime_contract import partition_fast4_factor_sources
    from h3_block0 import sm70_fp16_tc_contract
    from h3_8step_refiner import load_q4_base_token_refiner
    from asset_receipt import require_fast4_cpu_asset_receipt

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    free_before = int(torch.cuda.mem_get_info(device)[0])
    if free_before < args.min_free_mib * (1 << 20):
        raise MemoryError("GPU2 free VRAM is below the refiner minimum floor")
    if args.adapter_loader.resolve() != Path(__file__).with_name("fast4_adapter.py").resolve():
        raise ValueError("T2VA refiner only accepts the private Fast4 adapter loader")

    parsed_inputs = _read_t2va_condition_inputs(args.input_dir)
    inputs = parsed_inputs["paths"]
    tokens = parsed_inputs["tokens"]
    tags = parsed_inputs["tags"]
    token_ids = parsed_inputs["token_ids"]
    qwen_positions = parsed_inputs["qwen_positions"]
    qwen_position_values_per_token = parsed_inputs["qwen_position_values_per_token"]
    context_cpu = parsed_inputs["context_cpu"]

    adapter = Fast4LoraLoader(args.adapter, verify_sha256=True, strength=1.0)
    if adapter.sha256 != EXPECTED_ADAPTER_SHA256 or adapter.base_model_revision != EXPECTED_ADAPTER_BASE_REVISION:
        raise ValueError("FastH3 adapter identity/base revision mismatch")
    receipt = require_fast4_cpu_asset_receipt(args.gguf, args.adapter, args.q4_map,
                                               adapter_loader=adapter)
    factor_owners = partition_fast4_factor_sources(adapter.factor_index)
    refiner_factor_keys = factor_owners["refiner"]
    if len(refiner_factor_keys) != 24:
        raise AssertionError("FastH3 adapter must contain exactly 24 TokenRefiner factor tensors")
    refiner_delta_keys = {
        key for key, target in adapter.dense_delta_target_map.items()
        if target in ("context_embedder.weight", "context_embedder.bias")
    }
    if len(refiner_delta_keys) != 2:
        raise AssertionError("FastH3 adapter must contain both context_embedder deltas")

    adapter_blocks = tuple(adapter.load_token_refiner_block(i, device=device)
                           for i in range(REFINER_BLOCKS))
    _validate_refiner_blocks(adapter_blocks)
    binding = load_q4_base_token_refiner(args.gguf, args.q4_map,
                                         runtime_root=args.runtime_root, device=device)
    base_weights = binding.weights
    condition_weight = base_weights.condition_proj.float()
    condition_bias = base_weights.condition_bias.float()
    for target, base_value in (("context_embedder.weight", condition_weight),
                               ("context_embedder.bias", condition_bias)):
        source = _source_key(adapter, target)
        delta = adapter.read_dense_delta(source, device="cpu").to(torch.float32).to(device)
        if tuple(delta.shape) != tuple(base_value.shape):
            raise ValueError(f"FastH3 {source} shape does not match FL2VA {target}")
        merged = base_value + delta
        if not bool(torch.isfinite(merged).all()):
            raise FloatingPointError(f"FastH3 {target} merge is non-finite")
        if target == "context_embedder.weight":
            condition_weight = merged
        else:
            condition_bias = merged
        adapter.mark_dense_delta_consumed(source, target_name=target)
    base_weights = type(base_weights)(condition_weight, condition_bias,
                                      base_weights.blocks, base_weights.final_norm)

    helper = _load_ggml_helper(args.ggml_helper)
    import gguf
    q4_type = gguf.GGMLQuantizationType.Q4_K
    cache: dict[tuple[int, int, int, int, int], torch.Tensor] = {}
    projection_stats: dict[str, dict[str, int | float]] = {}

    def q4_linear(x: Any, weight: Any, name: str, contract: Any) -> torch.Tensor:
        if isinstance(weight, torch.Tensor):
            if name == "condition_proj":
                result = torch.mm(x.float(), weight.to(device=device, dtype=torch.float32).T)
            else:
                result = torch.mm(x.to(torch.float16), weight.to(device=device, dtype=torch.float16).T,
                                 out_dtype=torch.float32)
            if not bool(torch.isfinite(result).all()):
                raise FloatingPointError(f"dense {name} output is non-finite")
            return result
        key = (id(weight.owner), int(weight.k), int(weight.n), int(weight.row_start), int(weight.row_stop))
        dense16 = cache.get(key)
        if dense16 is None:
            raw = torch.from_numpy(np.frombuffer(weight.raw, dtype=np.uint8).copy())
            quant = helper.GGMLTensor(data=raw, orig_shape=torch.Size(weight.logical_shape_nk),
                                      gguf_type=q4_type, aligned=True)
            dense32 = helper.dequantize_tensor(quant, dtype=torch.float32)
            dense16 = dense32.to(dtype=torch.float16, device=device).contiguous()
            cache[key] = dense16
            projection_stats[name] = {"q4_bytes": int(weight.nbytes),
                                      "decoded_f16_bytes": int(dense16.numel() * 2)}
            del raw, quant, dense32
        result = torch.mm(x.to(torch.float16), dense16.T, out_dtype=torch.float32)
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError(f"Q4 {name} output is non-finite")
        return result

    fa_paths = sorted(__import__("glob").glob(args.fa_extension_glob))
    if len(fa_paths) != 1:
        raise FileNotFoundError(f"expected one SM70 H3 FlashAttention extension, found {fa_paths}")
    fa_spec = importlib.util.spec_from_file_location("_h3_flashattn_C", fa_paths[0])
    if fa_spec is None or fa_spec.loader is None:
        raise ImportError(fa_paths[0])
    fa = importlib.util.module_from_spec(fa_spec)
    fa_spec.loader.exec_module(fa)

    def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, softmax_scale: float, **_kwargs):
        q_bthd = q.permute(0, 2, 1, 3).contiguous()
        k_bthd = k.permute(0, 2, 1, 3).contiguous()
        v_bthd = v.permute(0, 2, 1, 3).contiguous()
        out = fa.forward(q_bthd.to(torch.float16), k_bthd.to(torch.float16),
                         v_bthd.to(torch.float16), float(softmax_scale), 64, 64)
        return out.permute(0, 2, 1, 3).float()

    contract = replace(sm70_fp16_tc_contract(torch),
                       name="sm70-fast4-t2va-refiner-f32-condition-interface",
                       activation_dtype=torch.float32)
    condition = torch.from_numpy(context_cpu.copy()).to(device=device)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    output = _refine_context_fast4(condition, base_weights, adapter_blocks,
                                   q4_linear, flash_attention, args.runtime_root)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    output_cpu = output.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output_hidden.parent.mkdir(parents=True, exist_ok=True)
    input_hashes = {key: sha256_file(path) for key, path in inputs.items()}
    if output_cpu.shape != (tokens, HIDDEN) or not np.isfinite(output_cpu).all():
        raise FloatingPointError("FastH3 T2VA refiner output shape/finite check failed")
    with args.output_hidden.open("xb") as stream:
        output_cpu.astype("<f4", copy=False).tofile(stream)

    factor_keys_by_pair = {
        key
        for pair, keys in adapter.factor_pairs.items()
        if pair[0] == "token_refiner" for key in keys
    }
    if factor_keys_by_pair != refiner_factor_keys:
        raise AssertionError("FastH3 refiner factor ownership differs from the adapter partition")
    _mark_refiner_factor_ledger(adapter)
    if set(adapter.applied_factor_keys) != refiner_factor_keys:
        raise AssertionError("the refiner must account for exactly its 24 factor tensors")
    if set(adapter.consumed_delta_map) != refiner_delta_keys:
        raise AssertionError("the refiner must consume exactly its two context_embedder deltas")

    record = {
        "schema": "fasth3-t2va-fast4-token-refiner-v1",
        "family": "FastH3Dense4_T2VA",
        "reference_count": 0,
        "finite": True,
        "quality_verified": False,
        "input": {"tokens": tokens,
                  "condition_sha256": input_hashes["context"],
                  "tags_sha256": input_hashes["tags"],
                  "ids_sha256": input_hashes["token_ids"],
                  "qwen_positions_sha256": input_hashes["positions"],
                  "qwen_positions_shape": [tokens, qwen_position_values_per_token],
                  "qwen_positions_axes_preserved": True},
        "output_hidden": {"path": str(args.output_hidden.resolve()),
                           "shape": [tokens, HIDDEN], "dtype": "float32-le",
                           "bytes": int(output_cpu.size * 4),
                           "sha256": sha256_file(args.output_hidden)},
        "weights": {"dit_sha256": EXPECTED_BASE_SHA256,
                    "official_adapter_sha256": adapter.sha256,
                    "adapter_sha256": adapter.sha256,
                    "adapter_base_revision": adapter.base_model_revision,
                    "rank": 64, "effective_scale": 1.0, "strength": 1.0,
                    "refiner_blocks": REFINER_BLOCKS,
                    "refiner_modules_per_block": list(REFINER_MODULES),
                    "refiner_adapter_module_names": list(REFINER_ADAPTER_MODULES.values()),
                    "token_refiner_factor_tensor_keys_consumed": len(refiner_factor_keys),
                    "token_refiner_consumed_factor_keys": sorted(refiner_factor_keys),
                    "condition_projection_deltas_applied": sorted(refiner_delta_keys),
                    "runtime_base_weight": str(args.gguf),
                    "q4_map_sha256": sha256_file(args.q4_map),
                    "dense_delta_formula": "FL2VA condition_proj + FastH3 context_embedder diff; FP32 accumulation",
                    "factor_formula": "base Q4 projection plus two FP32 rank64 projections; strength=1.0",
                    "q4_projection_cache": projection_stats},
        "input_hashes": input_hashes,
        "runtime": {"device": str(device), "gpu_visible_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "forward_ms": elapsed_ms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "free_before_bytes": free_before,
                    "gguf_mmap_kept_until_end": True,
                    "torch_tf32": False,
                    "quality_verified": False},
        "source_receipt": receipt,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "T2VA_REFINER_READY", "tokens": tokens,
                      "output_sha256": record["output_hidden"]["sha256"],
                      "forward_ms": elapsed_ms}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

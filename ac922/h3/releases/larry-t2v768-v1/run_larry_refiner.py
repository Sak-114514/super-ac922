#!/usr/bin/env python3
"""Run the Larry Refiner on the cached raw 4B context under a parent GPU guard.

This is a private one-call TokenRefiner runner. It loads only the Q4 H3 base
TokenRefiner and Larry's two matching `token_refiner.blocks.*` adapters. It
does not load a main DiT, call the encoder, process a VAE, or run the sampler.
The parent must select/guard the physical GPU before invocation.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import torch


PROJECT = Path("/home/debian/research/h3-fleet-20261102/larry-native")
RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
GGUF = Path("/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf")
Q4_MAP = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json")
GGML_HELPER = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py")
OLD_REF_API = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime/diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py")
FA_GLOB = "/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so"
EXPECTED_GGUF_SHA256 = "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"
EXPECTED_LORA_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
EXPECTED_LORA_BYTES = 779_849_816
EXPECTED_FOLD_CORE_SHA256 = "49385f7941e64bbdb587387d7aa289f1740ff82a3d72388b4837e71e82ca6568"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_ggml_helper(path: Path):
    if importlib.util.find_spec("loguru") is None:
        shim = ModuleType("loguru")
        shim.logger = SimpleNamespace(warning=lambda *_args, **_kwargs: None)
        sys.modules["loguru"] = shim
    return _load_module(path, "larry_refiner_ggml_reference")


def _fold_refiner_matrix(dense16: torch.Tensor, name: str, adapters: tuple[Any, ...], fold) -> int:
    parts = name.split(".")
    if len(parts) < 4 or parts[0] != "token_refiner" or parts[1] != "blocks":
        return 0
    try:
        index = int(parts[2])
    except ValueError:
        return 0
    if not 0 <= index < len(adapters):
        raise ValueError(f"unexpected Larry Refiner block index in Q4 key {name}")
    branch = ".".join(parts[3:])
    adapter = adapters[index]
    if branch == "attn.qkv_proj":
        inner = 7168
        if dense16.shape[0] != 3 * inner:
            raise ValueError(f"fused QKV has wrong output width: {tuple(dense16.shape)}")
        for offset, projection in zip((0, inner, 2 * inner),
                                      (adapter.q, adapter.k, adapter.v)):
            fold(dense16[offset:offset + inner], projection)
        return 3
    projection_name = {
        "attn.out_proj": "out",
        "mlp.fc1": "fc1",
        "mlp.fc2": "fc2",
    }.get(branch)
    if projection_name is None:
        raise ValueError(f"Larry has no static Refiner adapter for {name}")
    fold(dense16, getattr(adapter, projection_name))
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--adapter", type=Path,
                        default=PROJECT.parent / "larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--min-free-mib", type=int, default=256)
    parser.add_argument("--q4-gguf", type=Path, default=GGUF)
    parser.add_argument("--q4-map", type=Path, default=Q4_MAP)
    parser.add_argument("--ggml-helper", type=Path, default=GGML_HELPER)
    parser.add_argument("--old-refiner-api", type=Path, default=OLD_REF_API)
    parser.add_argument("--flash-extension-glob", default=FA_GLOB)
    args = parser.parse_args()

    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        raise RuntimeError("invoke only inside the parent physical-GPU guard")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("parent guard must expose exactly one selected GPU")
    if args.min_free_mib < 256:
        raise ValueError("retain the 256 MiB GPU free-memory floor")
    bundle = args.bundle.resolve(strict=True)
    out = (args.output_dir or bundle / "refiner").resolve()
    refined_path, manifest_path = out / "refined_context.f32", out / "manifest.json"
    if refined_path.exists() or manifest_path.exists():
        raise FileExistsError("refiner output already exists; use a new request directory")

    sampler = json.loads((bundle / "sampler-manifest.json").read_text(encoding="utf-8"))
    identity = sampler["condition_identity"]
    raw_path = bundle / "context.bin"
    tags_path = bundle / "text_tags.bin"
    tokens = int(sampler["text_token_count"])
    if (raw_path.stat().st_size != tokens * 5120 * 4
            or tags_path.stat().st_size != tokens * 4):
        raise ValueError("Larry raw 4B context/tags do not match the prepared token count")
    raw_meta = json.loads((bundle / "input-preparation.json").read_text(encoding="utf-8"))
    if (_sha(raw_path) != raw_meta["raw_condition_sha256"]
            or _sha(tags_path) != sampler["text_tags_sha256"]):
        raise ValueError("raw 4B condition or tags changed after native bundle preparation")

    receipt_path = PROJECT.parent / "larry-assets/ASSET_RECEIPT.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt["lora"]["publisher_sha256"] != EXPECTED_LORA_SHA256
            or int(receipt["lora"]["header_inspection"]["bytes"]) != EXPECTED_LORA_BYTES):
        raise ValueError("Larry asset receipt does not match the pinned author adapter")
    if args.adapter.stat().st_size != EXPECTED_LORA_BYTES:
        raise ValueError("Larry adapter file size differs from the pinned receipt")

    visible_id = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("single parent-guarded GPU required")
    props = torch.cuda.get_device_properties(device)
    if tuple(torch.cuda.get_device_capability(device)) != (7, 0):
        raise RuntimeError("TokenRefiner kernel contract requires V100 SM70")
    free_before, _total = torch.cuda.mem_get_info(device)
    if free_before < args.min_free_mib * (1 << 20):
        raise MemoryError("GPU free memory is below the requested floor before refiner load")

    old = _load_module(args.old_refiner_api, "larry_refiner_existing_q4_api")
    # Reuse only the existing Q4 base refiner math. This isolated module object
    # receives Larry's rank/scale for its shape validator; no shared/runtime
    # constants or older Ref2V adapter objects are changed.
    native_root = PROJECT
    fold_core_dir = PROJECT.parent / "fasth3/candidate/runtime"
    fold_core_path = fold_core_dir / "lora_fold_core.py"
    if (not fold_core_path.is_file()
            or _sha(fold_core_path) != EXPECTED_FOLD_CORE_SHA256):
        raise RuntimeError("the pinned native FP16 fold core is unavailable or changed")
    if str(fold_core_dir) not in sys.path:
        sys.path.insert(0, str(fold_core_dir))
    if str(native_root) not in sys.path:
        sys.path.insert(0, str(native_root))
    import folding

    if (receipt["lora"]["publisher_sha256"] != EXPECTED_LORA_SHA256
            or int(receipt["lora"]["header_inspection"]["bytes"]) != EXPECTED_LORA_BYTES):
        raise ValueError("asset receipt does not match pinned Larry v4-600")
    loader = folding.LarryV4600Loader(args.adapter, verify_sha=False)
    adapters = tuple(loader.load_refiner_block(i, device=device) for i in range(2))
    # The legacy function is only the tested Q4 Refiner sequencing/attention
    # path. Its validator defaults to another LoRA family, so adapt this
    # private imported module to Larry's actual rank/scale before calling it.
    old.RANK = folding.STATIC_RANK
    old.EFFECTIVE_SCALE = folding.EFFECTIVE_SCALE
    base_binding = old.load_q4_base_token_refiner(
        args.q4_gguf, args.q4_map, runtime_root=RUNTIME, device=device)
    base_weights = base_binding.weights

    ggml = _load_ggml_helper(args.ggml_helper)
    from h3_block0 import fp32_reference_contract
    from dataclasses import replace
    precision = replace(fp32_reference_contract(torch),
                        name="larry_refiner_sm70_fp16_tc_f32_condition",
                        activation_dtype=torch.float32)
    q4_type = __import__("gguf").GGMLQuantizationType.Q4_K
    cache: dict[tuple[int, int, int, int, int], torch.Tensor] = {}
    projection_stats: dict[str, dict[str, Any]] = {}
    fold_calls = 0

    def fold(dense16: torch.Tensor, projection: Any) -> None:
        nonlocal fold_calls
        folding.fold_dense16_projection(dense16, projection, tile_rows=4096)
        fold_calls += 1

    def q4_linear(x: Any, weight: Any, name: str, selected_contract: Any) -> torch.Tensor:
        if isinstance(weight, torch.Tensor):
            if name != "condition_proj":
                raise TypeError(f"unexpected dense Refiner projection {name}")
            # 4B raw conditions contain large outliers. The author refiner's
            # original condition projection is F32; avoid casting them to F16.
            result = torch.mm(x.to(torch.float32),
                              weight.to(device=device, dtype=torch.float32).T)
            if not bool(torch.isfinite(result).all()):
                raise FloatingPointError("Larry raw condition projection is non-finite")
            return result

        key = (id(weight.owner), int(weight.k), int(weight.n),
               int(weight.row_start), int(weight.row_stop))
        dense16 = cache.get(key)
        if dense16 is None:
            raw = torch.from_numpy(np.frombuffer(weight.raw, dtype=np.uint8).copy()).to(device)
            q4 = ggml.GGMLTensor(data=raw, orig_shape=torch.Size(weight.logical_shape_nk),
                                 gguf_type=q4_type, aligned=True)
            dense32 = ggml.dequantize_tensor(q4, dtype=torch.float32)
            dense16 = dense32.to(dtype=torch.float16).contiguous()
            layer_fold_count = _fold_refiner_matrix(dense16, name, adapters, fold)
            if layer_fold_count not in (1, 3):
                raise RuntimeError(f"no Larry static fold was applied to {name}")
            cache[key] = dense16
            projection_stats[name] = {
                "q4_bytes": int(weight.nbytes),
                "cached_fp16_bytes": int(dense16.numel() * dense16.element_size()),
                "larry_fold_ops": layer_fold_count,
            }
            del dense32, q4, raw
        result = torch.mm(x.to(torch.float16), dense16.T, out_dtype=torch.float32)
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError(f"folded Larry Refiner projection {name} is non-finite")
        return result

    matches = sorted(glob.glob(args.flash_extension_glob))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one installed H3 SM70 FA kernel, found {matches}")
    extension_spec = importlib.util.spec_from_file_location("_h3_flashattn_C", matches[0])
    if extension_spec is None or extension_spec.loader is None:
        raise ImportError(matches[0])
    extension = importlib.util.module_from_spec(extension_spec)
    extension_spec.loader.exec_module(extension)

    def flash_attention(q, k, v, *, softmax_scale, **_kwargs):
        q_bthd = q.permute(0, 2, 1, 3).contiguous().to(torch.float16)
        k_bthd = k.permute(0, 2, 1, 3).contiguous().to(torch.float16)
        v_bthd = v.permute(0, 2, 1, 3).contiguous().to(torch.float16)
        output = extension.forward(q_bthd, k_bthd, v_bthd,
                                  float(softmax_scale), 0, 64)
        return output.permute(0, 2, 1, 3).float()

    import numpy as np
    context = np.memmap(raw_path, dtype="<f4", mode="r", shape=(tokens, 5120))
    if not np.isfinite(context).all():
        raise FloatingPointError("raw 4B ClipProj context is non-finite")
    context_tensor = torch.from_numpy(np.asarray(context).copy()).to(device=device)
    del context

    before_allocated = int(torch.cuda.memory_allocated(device))
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    refined = old.refine_h3_context_with_8step_lora(
        context_tensor, base_weights, adapters, q4_linear, flash_attention,
        runtime_root=RUNTIME, precision=precision, apply_lora=False)
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if tuple(refined.shape) != (tokens, 5376) or not bool(torch.isfinite(refined).all()):
        raise FloatingPointError("Larry TokenRefiner output is wrong-shaped or non-finite")
    after_free, _total = torch.cuda.mem_get_info(device)
    if after_free < args.min_free_mib * (1 << 20):
        raise MemoryError("GPU free memory fell below guard floor after refiner")

    out.mkdir(parents=True, exist_ok=True)
    if refined_path.exists() or manifest_path.exists():
        raise FileExistsError("refiner output already exists; choose a new request folder")
    output_cpu = refined.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    with refined_path.open("xb") as output_file:
        output_cpu.astype("<f4", copy=False).tofile(output_file)
    input_report = {
        "path": str(raw_path), "shape": [tokens, 5120],
        "sha256": _sha(raw_path), "tags_sha256": _sha(bundle / "text_tags.bin"),
        "token_ids_sha256": _sha(bundle / "encoder_token_ids.i32"),
        "positions_sha256": _sha(bundle / "encoder_qwen_positions.i32"),
    }
    manifest = {
        "schema": "larry-ref2va-token-refiner-v1",
        "status": "PASS",
        "finite": True,
        "scope": "F32 condition projection + two native Q4 TokenRefiner blocks; Larry static rank64 folds; no main DiT/VAE",
        "profile_id": sampler["profile_id"],
        "input_condition": input_report,
        "weights": {"family": "Ref2V", "dit_sha256": EXPECTED_GGUF_SHA256,
                    "adapter_sha256": EXPECTED_LORA_SHA256, "effective_scale": 1.0,
                    "adapter_rank": 64, "adapter_blocks": 2,
                    "static_fold_calls": fold_calls},
        "condition_identity": identity,
        "condition_fingerprint": sampler["condition_fingerprint"],
        "identity": identity,
        "output": {"path": str(refined_path), "shape": [tokens, 5376],
                   "dtype": "float32-le", "bytes": refined_path.stat().st_size,
                   "sha256": _sha(refined_path)},
        "output_sha256": _sha(refined_path),
        "forward_ms": elapsed_ms,
        "device": {"cuda_visible_devices": visible_id, "name": props.name,
                   "compute_capability": [7, 0]},
        "memory": {"free_before_weight_load_bytes": int(free_before),
                   "free_after_refiner_bytes": int(after_free),
                   "allocated_before_forward_bytes": before_allocated,
                   "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))},
        "q4_folded_projections": projection_stats,
        "adapter_sources": {"asset_path": str(args.adapter), "sha256_expected": EXPECTED_LORA_SHA256,
                             "sha256_verified_by_asset_receipt": True,
                             "strength": 1.0, "refiner_module_keys": [
                                 "token_refiner.blocks.0", "token_refiner.blocks.1"]},
        "raw_condition_only": True,
        "encoder_rerun": False,
        "old_refiner_reused": False,
        "main_dit_run": False,
        "video_quality": False,
    }
    with manifest_path.open("x", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")
    from prepare_inputs import finalize_refiner
    finalized = finalize_refiner(bundle, refined_path, manifest_path)
    print(json.dumps({"result": finalized, "forward_ms": elapsed_ms,
                      "refiner_manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

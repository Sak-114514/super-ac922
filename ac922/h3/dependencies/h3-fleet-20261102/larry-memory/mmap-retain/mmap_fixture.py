#!/usr/bin/env python3
"""CPU mmap lifetime check and explicitly gated GGML CUDA equivalence fixture."""

from __future__ import annotations

import argparse
import ast
import gc
import importlib
import json
import logging
import mmap
import os
import sys
import warnings
from pathlib import Path


COMFY = Path("/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI")
PLUGIN = COMFY / "custom_nodes/ComfyUI-GGUF"
MODEL = Path(
    "/home/debian/h3-fix2-weights-20261031/"
    "minimax_h3_ref2va_pruned-Q4_K_M.gguf"
)
TARGET_SUFFIX = "token_refiner.blocks.0.attn.qkv_proj.weight"
LOGICAL_SHAPE = (21504, 5376)
GPU_OPT_IN = "H3_LARRY_MMAP_GPU_TEST"
EXPECTED_VISIBLE_GPU = "GPU-fadb0459-4d30-907b-289a-862b3014f165"


def load_ggml_tensor_class(torch, gguf):
    """Compile the real class body without importing ComfyUI's CUDA modules."""
    module = ast.parse((PLUGIN / "ops.py").read_text(encoding="utf-8"))
    definition = next(
        node for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "GGMLTensor"
    )
    namespace = {"torch": torch, "gguf": gguf, "logging": logging}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(PLUGIN / "ops.py"), "exec"), namespace)
    return namespace["GGMLTensor"]


def mapped_array(array) -> bool:
    current = array
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, mmap.mmap):
            return True
        current = getattr(current, "base", None)
    return False


def base_tensor(tensor, torch):
    return tensor.as_subclass(torch.Tensor)


def get_target(gguf, model_path):
    reader = gguf.GGUFReader(str(model_path))
    matches = [tensor for tensor in reader.tensors if tensor.name.endswith(TARGET_SUFFIX)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {TARGET_SUFFIX}, found {len(matches)}")
    return reader, matches[0]


def cpu_check(torch, gguf, model_path):
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU fixture unexpectedly entered after CUDA initialization")
    reader, source = get_target(gguf, model_path)
    logical_shape = tuple(int(dim) for dim in reversed(source.shape))
    if logical_shape != LOGICAL_SHAPE:
        raise RuntimeError(f"unexpected logical shape: {logical_shape}")
    if source.tensor_type != gguf.GGMLQuantizationType.Q4_K:
        raise RuntimeError(f"expected Q4_K, got {source.tensor_type!r}")
    if not mapped_array(source.data):
        raise RuntimeError("GGUFReader tensor is not backed by a live file mapping")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        torch_backing = torch.from_numpy(source.data)
    ggml_tensor_class = load_ggml_tensor_class(torch, gguf)
    retained = ggml_tensor_class(
        torch_backing,
        tensor_type=source.tensor_type,
        tensor_shape=torch.Size(logical_shape),
    )
    original_ptr = retained.data_ptr()
    metadata = (retained.tensor_type, tuple(retained.tensor_shape))
    expected_prefix = bytes(base_tensor(retained, torch)[0, :32].tolist())

    if retained.clone() is not retained:
        raise RuntimeError("GGMLTensor.clone no longer preserves the original mapped tensor")
    cpu_noop = retained.to("cpu")
    if tuple(cpu_noop.tensor_shape) != logical_shape or cpu_noop.tensor_type != metadata[0]:
        raise RuntimeError("GGMLTensor.to('cpu') lost quantization metadata")
    if cpu_noop.data_ptr() != original_ptr:
        raise RuntimeError("GGMLTensor.to('cpu') unexpectedly copied the already-CPU mapping")

    del source, reader, torch_backing
    gc.collect()
    actual_prefix = bytes(base_tensor(retained, torch)[0, :32].tolist())
    if actual_prefix != expected_prefix:
        raise RuntimeError("mapped bytes changed or became unavailable after dropping GGUFReader")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU fixture initialized CUDA")

    return {
        "mode": "cpu",
        "model": str(model_path),
        "tensor": TARGET_SUFFIX,
        "logical_shape": logical_shape,
        "tensor_type": getattr(metadata[0], "name", str(metadata[0])),
        "mapped_bytes": int(retained.untyped_storage().nbytes()),
        "clone_is_same_tensor": True,
        "cpu_to_same_storage": True,
        "mapped_bytes_survive_reader_release": True,
        "cuda_initialized": False,
    }


def require_gpu_opt_in():
    if os.environ.get(GPU_OPT_IN) != "1":
        raise RuntimeError(f"GPU run requires {GPU_OPT_IN}=1")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != EXPECTED_VISIBLE_GPU:
        raise RuntimeError(
            f"GPU run requires CUDA_VISIBLE_DEVICES={EXPECTED_VISIBLE_GPU}"
        )


def gpu_check(torch, gguf, model_path):
    require_gpu_opt_in()
    sys.path.insert(0, str(COMFY))
    sys.path.insert(0, str(COMFY / 'custom_nodes'))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU fixture requires exactly one visible CUDA device")

    device_name = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    if free_bytes < 1536 * 1024**2:
        raise RuntimeError(f"GPU 3 needs at least 1536 MiB free; found {free_bytes // 1024**2} MiB")

    reader, source = get_target(gguf, model_path)
    logical_shape = tuple(int(dim) for dim in reversed(source.shape))
    if logical_shape != LOGICAL_SHAPE or source.tensor_type != gguf.GGMLQuantizationType.Q4_K:
        raise RuntimeError(f"unexpected Q4_K target metadata: {logical_shape}, {source.tensor_type!r}")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        cpu_backing = torch.from_numpy(source.data)
    ops = importlib.import_module("ComfyUI-GGUF.ops")
    retained = ops.GGMLTensor(
        cpu_backing,
        tensor_type=source.tensor_type,
        tensor_shape=torch.Size(logical_shape),
    )
    retained_ptr = retained.data_ptr()
    stock = retained.to("cuda:0").to("cpu")

    stock_meta = (stock.tensor_type, tuple(stock.tensor_shape))
    retained_meta = (retained.tensor_type, tuple(retained.tensor_shape))
    if stock_meta != retained_meta or stock_meta != (source.tensor_type, LOGICAL_SHAPE):
        raise RuntimeError(f"roundtrip changed GGML metadata: {stock_meta} vs {retained_meta}")
    if not torch.equal(base_tensor(stock, torch), base_tensor(retained, torch)):
        raise RuntimeError("stock CUDA roundtrip changed the Q4_K backing bytes")
    if retained.data_ptr() != retained_ptr:
        raise RuntimeError("retained mmap tensor storage pointer changed")

    torch.cuda.synchronize(0)
    generator = torch.Generator(device="cuda:0").manual_seed(22061103)
    sample = torch.randn((128, LOGICAL_SHAPE[1]), generator=generator, device="cuda:0", dtype=torch.float16)

    def forward_twice(weight):
        linear = ops.GGMLOps().Linear(LOGICAL_SHAPE[1], LOGICAL_SHAPE[0], bias=False)
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        linear.eval()
        with torch.inference_mode():
            outputs = [linear(sample) for _ in range(2)]
        if any(output.shape != (128, LOGICAL_SHAPE[0]) for output in outputs):
            raise RuntimeError("GGMLOps.Linear returned an unexpected output shape")
        if any(not torch.isfinite(output).all().item() for output in outputs):
            raise RuntimeError("GGMLOps.Linear produced non-finite output")
        if not torch.equal(outputs[0], outputs[1]):
            raise RuntimeError("repeated GGMLOps.Linear outputs were not bit-exact")
        return outputs

    stock_outputs = forward_twice(stock)
    retained_outputs = forward_twice(retained)
    for index, (stock_output, retained_output) in enumerate(zip(stock_outputs, retained_outputs)):
        if not torch.equal(stock_output, retained_output):
            delta = (stock_output.float() - retained_output.float()).abs().max().item()
            raise RuntimeError(f"stock and retained forward {index} differ; max abs delta={delta}")

    torch.cuda.synchronize(0)
    return {
        "mode": "gpu",
        "visible_gpu": EXPECTED_VISIBLE_GPU,
        "device_name": device_name,
        "free_bytes_at_start": int(free_bytes),
        "total_bytes": int(total_bytes),
        "model": str(model_path),
        "tensor": TARGET_SUFFIX,
        "logical_shape": LOGICAL_SHAPE,
        "tensor_type": getattr(source.tensor_type, "name", str(source.tensor_type)),
        "raw_bytes_equal": True,
        "metadata_equal": True,
        "input_shape": (128, LOGICAL_SHAPE[1]),
        "output_shape": (128, LOGICAL_SHAPE[0]),
        "forwards_per_path": 2,
        "outputs_finite": True,
        "outputs_bit_exact": True,
        "seed": 22061103,
        "allocator": os.environ.get("PYTORCH_ALLOC_CONF"),
        "expandable_segments": any(s.get("is_expandable", False)
                                   for s in torch.cuda.memory._snapshot()["segments"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--gpu", action="store_true", help="run only with the explicit GPU 3 opt-in")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"model file not found: {args.model}")

    import gguf
    import torch

    result = gpu_check(torch, gguf, args.model) if args.gpu else cpu_check(torch, gguf, args.model)
    print(json.dumps(result, indent=2, default=list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Apply the released 4B ClipProj v3.1 MLP to an H3 dual-probe tap.

The dual-channel probe owns image preprocessing, visual-tower execution, and
Qwen token construction. This CLI consumes its raw tap=24 artifact and applies
only the released H3 conditioning head.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

HEAD_SHA256 = "902a9b96ed041aedf7463251c59d917fba94963b944dd3196c00b23ff0f2b6b0"
META = {"tap": "24", "mlp": "true", "skip": "none",
        "mlp_depth": "1", "mlp_hidden": "32768"}
SPEC = {
    "mean_in": ("F16", (2560,)), "std_in": ("F16", (2560,)),
    "mean_out": ("F16", (5120,)), "std_out": ("F16", (5120,)),
    "mlp.0.weight": ("F16", (32768, 2560)),
    "mlp.0.bias": ("F16", (32768,)),
    "mlp.2.weight": ("F16", (5120, 32768)),
    "mlp.2.bias": ("F16", (5120,)),
}
DTYPE = {"F16": ("<f2", 2), "F32": ("<f4", 4), "I32": ("<i4", 4), "I64": ("<i8", 8)}
MAX_HEADER = 64 << 20
SIDECARS = ("tags.i32", "token-ids.i32", "qwen-positions.i32")


@dataclass(frozen=True)
class TensorInfo:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass(frozen=True)
class SafeTensorInfo:
    metadata: Mapping[str, str]
    tensors: Mapping[str, TensorInfo]
    data_offset: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_safetensors_info(path: Path) -> SafeTensorInfo:
    size = path.stat().st_size
    if size < 8:
        raise ValueError("truncated safetensors file")
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if not 1 < header_len <= MAX_HEADER or 8 + header_len > size:
            raise ValueError(f"invalid safetensors header length {header_len}")
        try:
            header = json.loads(f.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                             for k, v in metadata.items()):
        raise ValueError("invalid safetensors metadata")
    data_size = size - 8 - header_len
    tensors = {}
    ranges = []
    for name, entry in header.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ValueError("invalid tensor entry")
        dt, shape, offsets = entry.get("dtype"), entry.get("shape"), entry.get("data_offsets")
        if dt not in DTYPE or not isinstance(shape, list) or not shape or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"unsupported tensor entry {name}")
        if any(not isinstance(x, int) or x < 0 for x in shape + offsets) or offsets[1] < offsets[0]:
            raise ValueError(f"invalid tensor shape/offset for {name}")
        start, end = offsets
        if end - start != math.prod(shape) * DTYPE[dt][1] or end > data_size:
            raise ValueError(f"tensor size mismatch for {name}")
        tensors[name] = TensorInfo(dt, tuple(shape), start, end)
        ranges.append((start, end, name))
    cursor = 0
    for start, end, name in sorted(ranges):
        if start != cursor:
            raise ValueError(f"overlap or gap before tensor {name}")
        cursor = end
    if cursor != data_size:
        raise ValueError("tensor ranges do not cover safetensors data")
    return SafeTensorInfo(metadata, tensors, 8 + header_len)


def load_head(path: Path, *, expected_sha256: str | None = HEAD_SHA256,
              spec: Mapping[str, tuple[str, tuple[int, ...]]] = SPEC,
              expected_metadata: Mapping[str, str] = META):
    if expected_sha256 is not None:
        got = sha256_file(path)
        if got != expected_sha256:
            raise ValueError(f"head SHA-256 mismatch: {got}")
    info = read_safetensors_info(path)
    for key, value in expected_metadata.items():
        if key == "mlp_hidden":
            continue
        if info.metadata.get(key) != value:
            raise ValueError(f"head metadata {key} must be {value!r}")
    expected = set(spec) | ({"sink_out"} if "sink_out" in info.tensors else set())
    if set(info.tensors) != expected:
        raise ValueError(f"unexpected head tensor names: {sorted(info.tensors)}")
    if int(info.metadata.get("mlp_hidden", "-1")) != spec["mlp.0.weight"][1][0]:
        raise ValueError("MLP hidden metadata disagrees with mlp.0.weight shape")
    arrays = {}
    for name, (dtype, shape) in spec.items():
        t = info.tensors[name]
        if t.dtype != dtype or t.shape != shape:
            raise ValueError(f"tensor {name} must be {dtype} {shape}")
        arrays[name] = np.memmap(path, dtype=DTYPE[dtype][0], mode="r",
                                 offset=info.data_offset + t.start, shape=t.shape)
    if "sink_out" in info.tensors:
        t = info.tensors["sink_out"]
        if t.dtype != "F16" or t.shape != (5120,):
            raise ValueError("sink_out must be F16[5120]")
        arrays["sink_out"] = np.memmap(path, dtype="<f2", mode="r",
                                       offset=info.data_offset + t.start, shape=t.shape)
    for name in ("std_in", "std_out"):
        if not np.isfinite(arrays[name]).all() or np.any(arrays[name] <= 0):
            raise ValueError(f"{name} must be finite and positive")
    return info, arrays


def _gelu_erf_f16(x: np.ndarray) -> np.ndarray:
    # PyTorch default GELU is the exact erf form. Keep an explicit F16 boundary
    # because the released module and tensors are F16.
    xf = np.asarray(x, dtype=np.float32)
    erf = np.fromiter((math.erf(float(v) / math.sqrt(2.0)) for v in xf.flat),
                      dtype=np.float32, count=xf.size).reshape(xf.shape)
    return (np.float32(0.5) * xf * (np.float32(1.0) + erf)).astype(np.float16)


def _mean_input_width(mean_in) -> int:
    shape = getattr(mean_in, "shape", None)
    if shape is None or len(shape) != 1:
        raise ValueError("mean_in must be a one-dimensional feature vector")
    return int(shape[0])


def apply_numpy_chunk(tap: np.ndarray, head: Mapping[str, np.ndarray]) -> np.ndarray:
    """CPU reference for one [rows,2560] tap block."""
    x = np.asarray(tap, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != head["mean_in"].size:
        raise ValueError("tap block must have shape [rows,2560]")
    if not np.isfinite(x).all():
        raise ValueError("tap contains non-finite values")
    mean_in = np.asarray(head["mean_in"], dtype=np.float32)
    std_in = np.asarray(head["std_in"], dtype=np.float32)
    mean_out = np.asarray(head["mean_out"], dtype=np.float32)
    std_out = np.asarray(head["std_out"], dtype=np.float32)
    if (not np.isfinite(std_in).all() or not np.isfinite(std_out).all() or
            np.any(std_in <= 0) or np.any(std_out <= 0)):
        raise ValueError("normalization scales must be finite and positive")
    xn = (x - mean_in) / std_in
    with np.errstate(over="raise", invalid="raise"):
        h = np.matmul(xn.astype(np.float16), head["mlp.0.weight"].T)
        h = (h + head["mlp.0.bias"]).astype(np.float16)
        g = _gelu_erf_f16(h)
        y = np.matmul(g, head["mlp.2.weight"].T)
        y = (y + head["mlp.2.bias"]).astype(np.float16).astype(np.float32)
        cond = y * std_out + mean_out
    if not np.isfinite(cond).all():
        raise ValueError("MLP produced non-finite conditioning")
    return cond.astype(np.float32)


def apply_torch_chunk(tap: np.ndarray, tensors: Mapping[str, np.ndarray], device: str) -> np.ndarray:
    """Deployment backend matching upstream Linear/GELU/Linear semantics."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("torch backend requires an existing PyTorch install") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    dev = torch.device(device)
    x = torch.as_tensor(np.asarray(tap, dtype=np.float32), device=dev)
    # NumPy arrays expose .size as an integer; PyTorch tensors expose .size()
    # as a method. Use the shared shape contract for both backends.
    input_width = _mean_input_width(tensors["mean_in"])
    if x.ndim != 2 or x.shape[1] != input_width:
        raise ValueError("tap block must have shape [rows,2560]")

    if tensors.get("_prepared_device") != str(dev):
        tensors = prepare_torch_head(tensors, dev)
    mi, si = tensors["mean_in"].float(), tensors["std_in"].float()
    mo, so = tensors["mean_out"].float(), tensors["std_out"].float()
    w0, b0 = tensors["mlp.0.weight"], tensors["mlp.0.bias"]
    w2, b2 = tensors["mlp.2.weight"], tensors["mlp.2.bias"]
    with torch.no_grad():
        xn = (x - mi) / si
        y = F.linear(F.gelu(F.linear(xn.to(w0.dtype), w0, b0), approximate="none"), w2, b2).float()
        cond = y * so + mo
    result = cond.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("PyTorch MLP produced non-finite conditioning")
    return result


def prepare_torch_head(tensors: Mapping[str, np.ndarray], device):
    """Transfer the mmap-backed head once, then reuse it for every token block."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch backend requires an existing PyTorch install") from exc
    dev = torch.device(device)
    result = {"_prepared_device": str(dev)}
    for name, value in tensors.items():
        result[name] = torch.as_tensor(np.array(value, copy=True), device=dev)
    return result


def _sidecars(tap: Path, tokens: int):
    prefix = tap.name[:-len("-tap.f32")]
    base = tap.parent
    paths = {
        "tags.i32": base / f"{prefix}-tags.i32",
        "qwen-positions.i32": base / f"{prefix}-qwen-positions.i32",
        "token-ids.i32": base / f"{prefix}-token-ids.i32",
    }
    ints_per_token = {"tags.i32": 1, "token-ids.i32": 1,
                      "qwen-positions.i32": 4}
    for name, path in paths.items():
        if not path.is_file():
            if name == "token-ids.i32":
                raise ValueError("dual probe --dump-tap must also write token-ids.i32 for sampler provenance")
            raise FileNotFoundError(path)
        expected_bytes = tokens * ints_per_token[name] * 4
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"sidecar length mismatch for {name}: got {path.stat().st_size}, expected {expected_bytes}")
    tags = np.fromfile(paths["tags.i32"], dtype="<i4")
    if np.any((tags != 0) & (tags != 1)):
        raise ValueError("dual-probe tags must be 0=vision or 1=text")
    return prefix, paths


def _copy_hash(src: Path, dst: Path):
    shutil.copyfile(src, dst)
    if sha256_file(src) != sha256_file(dst):
        raise IOError(f"sidecar copy SHA mismatch: {src}")


def run_bundle(tap_path: Path, head_path: Path, out_dir: Path, *, backend: str = "numpy",
               device: str = "cpu", chunk_rows: int = 64,
               expected_sha256: str | None = HEAD_SHA256,
               inputs_manifest: Path | None = None) -> Path:
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if not tap_path.name.endswith("-tap.f32") or not tap_path.is_file():
        raise ValueError("tap must be a probe *_tap.f32 artifact")
    if tap_path.stat().st_size == 0 or tap_path.stat().st_size % (2560 * 4):
        raise ValueError("tap must contain token-major F32[*,2560]")
    tokens = tap_path.stat().st_size // (2560 * 4)
    prefix, sidecars = _sidecars(tap_path, tokens)
    if inputs_manifest is not None:
        provenance = json.loads(inputs_manifest.read_text())
        if not isinstance(provenance, dict):
            raise ValueError("input manifest must be a JSON object")
        if "tap_layer" in provenance and int(provenance["tap_layer"]) != 24:
            raise ValueError("the released MLP head requires raw tap_layer=24")
        if "tap_width" in provenance and int(provenance["tap_width"]) != 2560:
            raise ValueError("the released MLP head requires tap width 2560")
        if "tokens" in provenance and int(provenance["tokens"]) != tokens:
            raise ValueError("tap token length disagrees with its producer manifest")
    info, head = load_head(head_path, expected_sha256=expected_sha256)
    if backend not in {"numpy", "torch"}:
        raise ValueError("backend must be numpy or torch")
    tap = np.memmap(tap_path, dtype="<f4", mode="r", shape=(tokens, 2560))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {out_dir}")
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.partial-", dir=out_dir.parent))
    output_path = stage / f"{prefix}-condition.f32"
    output = np.memmap(output_path, dtype="<f4", mode="w+", shape=(tokens, 5120))
    if backend == "torch":
        head = prepare_torch_head(head, device)
        apply = lambda x, h: apply_torch_chunk(x, h, device)
    else:
        apply = apply_numpy_chunk
    for start in range(0, tokens, chunk_rows):
        stop = min(tokens, start + chunk_rows)
        output[start:stop] = apply(np.asarray(tap[start:stop]), head)
    if "sink_out" in head and tokens:
        sink = head["sink_out"]
        if backend == "torch":
            sink = sink.detach().cpu().numpy()
        output[0] = np.asarray(sink, dtype=np.float32)
    output.flush()
    del output
    copied = {}
    for name, src in sidecars.items():
        target = stage / f"{prefix}-{name}"
        _copy_hash(src, target)
        copied[name] = sha256_file(target)
    manifest = {
        "status": "READY",
        "format": "h3_condition_f32",
        "encoder": "Qwen3-VL-4B dual-channel visual tower, tap=24",
        "projector": "NicoLab28 ClipProj v3.1 MLP",
        "projector_sha256": sha256_file(head_path),
        "projector_metadata": dict(info.metadata),
        "tap_sha256": sha256_file(tap_path),
        "tap_shape": [tokens, 2560],
        "condition_file": output_path.name,
        "condition_sha256": sha256_file(output_path),
        "condition_shape": [tokens, 5120],
        "sidecars_sha256": copied,
        "input_manifest_sha256": sha256_file(inputs_manifest) if inputs_manifest else None,
        "backend": backend,
        "device": device if backend == "torch" else "cpu",
        "chunk_rows": chunk_rows,
        "quality_note": "This conversion is not a Ref2VA video-quality validation.",
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    try:
        os.rename(stage, out_dir)
    except FileExistsError:
        raise FileExistsError(f"output directory appeared during conversion: {out_dir}")
    return out_dir / "manifest.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tap", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="torch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument("--inputs-manifest", type=Path)
    args = parser.parse_args(argv)
    print(run_bundle(args.tap, args.head, args.out_dir, backend=args.backend,
                     device=args.device, chunk_rows=args.chunk_rows,
                     inputs_manifest=args.inputs_manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

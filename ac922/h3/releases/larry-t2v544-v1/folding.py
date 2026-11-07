"""Static Larry v4-600 LoRA loading and native FP16 fold helpers.

This module is deliberately inert on import: it does not import torch, read an
adapter, initialize CUDA, or patch the native sampler. The loader reads only
requested BF16 factors after validating the pinned safetensors inventory.

Static projections expose the native fold contract (``up``, ``down``,
``rank``, ``effective_scale``). The fused Larry QKV B factor is represented as
three row views with one shared A/down factor, so the existing q/k/v/out/fc1/fc2
native fold consumer can be reused without splitting or rewriting weights.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any, Iterator

EXPECTED_BYTES = 779_849_816
EXPECTED_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
EXPECTED_TENSORS = 518
EXPECTED_PAIRS = 259
EXPECTED_METADATA = {
    "application": "W_eff = W + lora_B @ lora_A",
    "base_model": "MiniMax-H3",
}

TRANSFORMER_BLOCKS = 50
REFINER_BLOCKS = 2
HIDDEN = 5_376
HEADS = 56
HEAD_DIM = 128
INNER = HEADS * HEAD_DIM  # 7,168 output rows per q/k/v slice
FFN = 14_336
STATIC_RANK = 64
# Native adapter compatibility exports. `MODULES` names the logical branch
# labels expected by the existing PDMD2/fold adapter interface; Larry source
# keys remain the fused qkv_proj form below.
RANK = STATIC_RANK
MODULES = {
    "q": "attn.to_q",
    "k": "attn.to_k",
    "v": "attn.to_v",
    "out": "attn.to_out.0",
    "fc1": "ff.net.0.proj",
    "fc2": "ff.net.2",
}
ADALN_RANK = 16
EFFECTIVE_SCALE = 1.0
# module -> (input width, output width, rank). The sizes are logical [out,in]
# weight shapes and come from the pinned BF16 header inventory.
STATIC_MODULE_SPECS = {
    "attn.qkv_proj": (HIDDEN, 3 * INNER, STATIC_RANK),
    "attn.out_proj": (INNER, HIDDEN, STATIC_RANK),
    "mlp.fc1": (HIDDEN, 2 * FFN, STATIC_RANK),
    "mlp.fc2": (FFN, HIDDEN, STATIC_RANK),
}
MAIN_STATIC_MODULE_COUNT = TRANSFORMER_BLOCKS * len(STATIC_MODULE_SPECS)
REFINER_STATIC_MODULE_COUNT = REFINER_BLOCKS * len(STATIC_MODULE_SPECS)
ADALN_MAIN_SHAPE = (2_688, 96_768)
ADALN_FINAL_SHAPE = (2_688, 10_752)


def expected_shapes(projection: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Native adapter compatibility: return (A/down, B/up) geometry by branch."""
    branch_specs = {
        "q": (HIDDEN, INNER),
        "k": (HIDDEN, INNER),
        "v": (HIDDEN, INNER),
        "out": (INNER, HIDDEN),
        "fc1": (HIDDEN, 2 * FFN),
        "fc2": (FFN, HIDDEN),
    }
    if projection not in branch_specs:
        raise ValueError(f"unknown native Larry projection {projection!r}")
    input_width, output_width = branch_specs[projection]
    return (STATIC_RANK, input_width), (output_width, STATIC_RANK)


@dataclass(frozen=True)
class LoraProjection:
    """Projection object compatible with the existing native fold contract."""

    module: str
    down: Any  # A: [rank, input]
    up: Any  # B: [output, rank]
    rank: int = STATIC_RANK
    effective_scale: float = EFFECTIVE_SCALE


@dataclass(frozen=True)
class TransformerAdapter:
    """Static main-stack block; q/k/v are views of one fused QKV pair."""

    index: int
    q: LoraProjection
    k: LoraProjection
    v: LoraProjection
    out: LoraProjection
    fc1: LoraProjection
    fc2: LoraProjection


@dataclass(frozen=True)
class RefinerAdapter:
    """Static token-refiner block; same projection contract as main blocks."""

    index: int
    q: LoraProjection
    k: LoraProjection
    v: LoraProjection
    out: LoraProjection
    fc1: LoraProjection
    fc2: LoraProjection


@dataclass(frozen=True)
class AdaLNProjection:
    """Dynamic AdaLN factor pair; intentionally excluded from static folding."""

    module: str
    down: Any
    up: Any
    rank: int = ADALN_RANK
    effective_scale: float = EFFECTIVE_SCALE
    family: str = "adaln"
    index: int | None = None


def transformer_prefix(index: int) -> str:
    if type(index) is not int or not 0 <= index < TRANSFORMER_BLOCKS:
        raise IndexError(index)
    return f"blocks.{index}"


def refiner_prefix(index: int) -> str:
    if type(index) is not int or not 0 <= index < REFINER_BLOCKS:
        raise IndexError(index)
    # Larry checkpoint and GGUF refiner use token_refiner.blocks.N; do not
    # reuse the older ref2v loader's token_refiner.refiner_blocks.N key path.
    return f"token_refiner.blocks.{index}"


def static_factor_key(prefix: str, module: str, factor: str) -> str:
    if module not in STATIC_MODULE_SPECS or factor not in ("A", "B"):
        raise ValueError(f"unknown Larry static factor {module}/{factor}")
    return f"{prefix}.{module}.lora_{factor}.weight"


def adaln_factor_key(prefix: str, factor: str) -> str:
    if factor not in ("A", "B"):
        raise ValueError(f"unknown AdaLN factor {factor}")
    return f"{prefix}.adaln_proj.linear.lora_{factor}.weight"


def expected_tensor_shapes() -> dict[str, tuple[int, ...]]:
    """Return the exact 518-key source inventory, without reading payloads."""
    result: dict[str, tuple[int, ...]] = {}
    for prefix in (f"blocks.{i}" for i in range(TRANSFORMER_BLOCKS)):
        for module, (input_width, output_width, rank) in STATIC_MODULE_SPECS.items():
            result[static_factor_key(prefix, module, "A")] = (rank, input_width)
            result[static_factor_key(prefix, module, "B")] = (output_width, rank)
        result[adaln_factor_key(prefix, "A")] = (ADALN_RANK, ADALN_MAIN_SHAPE[0])
        result[adaln_factor_key(prefix, "B")] = (ADALN_MAIN_SHAPE[1], ADALN_RANK)

    for prefix in (refiner_prefix(i) for i in range(REFINER_BLOCKS)):
        for module, (input_width, output_width, rank) in STATIC_MODULE_SPECS.items():
            result[static_factor_key(prefix, module, "A")] = (rank, input_width)
            result[static_factor_key(prefix, module, "B")] = (output_width, rank)

    result["final_layer.adaln_proj.linear.lora_A.weight"] = (
        ADALN_RANK, ADALN_FINAL_SHAPE[0])
    result["final_layer.adaln_proj.linear.lora_B.weight"] = (
        ADALN_FINAL_SHAPE[1], ADALN_RANK)
    if len(result) != EXPECTED_TENSORS:
        raise AssertionError(f"internal Larry inventory has {len(result)} tensors, expected {EXPECTED_TENSORS}")
    return result


def validate_header(header: dict[str, Any]) -> None:
    """Validate exact pinned Larry key set, metadata, BF16 dtype, and shapes."""
    metadata = header.get("__metadata__")
    if metadata != EXPECTED_METADATA:
        raise ValueError(f"Larry v4-600 metadata mismatch: {metadata!r}")
    expected = expected_tensor_shapes()
    actual = set(header) - {"__metadata__"}
    if len(actual) != EXPECTED_TENSORS:
        raise ValueError(f"Larry tensor count mismatch: {len(actual)} != {EXPECTED_TENSORS}")
    if actual != set(expected):
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        raise ValueError(f"Larry tensor inventory mismatch: missing={missing[:4]}, extra={extra[:4]}")
    for key, shape in expected.items():
        spec = header[key]
        if spec.get("dtype") != "BF16":
            raise ValueError(f"Larry factor dtype changed for {key}: {spec.get('dtype')!r}")
        if tuple(int(value) for value in spec.get("shape", ())) != shape:
            raise ValueError(f"Larry factor shape changed for {key}")


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int, int]:
    """Read and validate header/payload layout without loading model factors."""
    path = Path(path)
    size = path.stat().st_size
    if size != EXPECTED_BYTES:
        raise ValueError(f"Larry v4-600 file size mismatch: {size} != {EXPECTED_BYTES}")
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("short safetensors header prefix")
        header_bytes = struct.unpack("<Q", prefix)[0]
        if not 0 < header_bytes <= min(size - 8, 128 * 1024 * 1024):
            raise ValueError(f"invalid safetensors header size: {header_bytes}")
        encoded = stream.read(header_bytes)
    if len(encoded) != header_bytes:
        raise ValueError("short safetensors header")
    header = json.loads(encoded)
    validate_header(header)
    data_start = 8 + header_bytes
    payload_size = size - data_start
    ranges: list[tuple[int, int, str]] = []
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        offsets = spec.get("data_offsets", ())
        if len(offsets) != 2:
            raise ValueError(f"invalid data offsets for {key}")
        first, last = (int(offset) for offset in offsets)
        expected_bytes = 2 * math.prod(expected_tensor_shapes()[key])
        if first < 0 or last - first != expected_bytes or last > payload_size:
            raise ValueError(f"invalid payload range for {key}")
        ranges.append((first, last, key))
    ranges.sort()
    cursor = 0
    for first, last, key in ranges:
        if first != cursor:
            raise ValueError(f"safetensors payload gap/overlap before {key}")
        cursor = last
    if cursor != payload_size:
        raise ValueError("safetensors payload has unreferenced bytes")
    return header, data_start, payload_size


def split_fused_qkv(down: Any, up: Any, *, module_prefix: str,
                    inner_size: int = INNER) -> tuple[LoraProjection, LoraProjection, LoraProjection]:
    """Expose a fused QKV B factor as three row views sharing one A tensor.

    Native H3 output is contiguous [Q rows, K rows, V rows], confirmed by the
    existing qcache consumer's `qkv_base.split(inner_size, dim=-1)` path.
    This helper makes views only; it never copies the fused B factor.
    """
    if getattr(down, "ndim", None) != 2 or getattr(up, "ndim", None) != 2:
        raise ValueError("QKV A/B factors must be rank-2 tensors")
    rank, input_width = map(int, down.shape)
    if rank != STATIC_RANK or input_width != HIDDEN:
        raise ValueError(f"Larry fused QKV A shape mismatch: {tuple(down.shape)}")
    if tuple(up.shape) != (3 * int(inner_size), rank):
        raise ValueError(f"Larry fused QKV B shape mismatch: {tuple(up.shape)}")
    names = ("q", "k", "v")
    projections = []
    for shard, name in enumerate(names):
        lo, hi = shard * int(inner_size), (shard + 1) * int(inner_size)
        projections.append(LoraProjection(
            module=f"{module_prefix}.{MODULES[name]}",
            down=down,
            up=up[lo:hi],
            rank=rank,
            effective_scale=EFFECTIVE_SCALE,
        ))
    return tuple(projections)  # type: ignore[return-value]


def build_static_adapter(index: int, *, prefix: str, tensors: dict[str, Any],
                         refiner: bool = False) -> TransformerAdapter | RefinerAdapter:
    """Build a nativefold-compatible per-block object from explicitly loaded factors."""
    if not isinstance(tensors, dict):
        raise TypeError("factor tensor mapping must be a dictionary")
    projections: dict[str, LoraProjection] = {}
    for module, (input_width, output_width, rank) in STATIC_MODULE_SPECS.items():
        if module == "attn.qkv_proj":
            continue  # emitted below as q/k/v views over the single fused pair
        down = tensors.get(static_factor_key(prefix, module, "A"))
        up = tensors.get(static_factor_key(prefix, module, "B"))
        if down is None or up is None:
            raise ValueError(f"missing static Larry factor pair: {prefix}.{module}")
        if tuple(down.shape) != (rank, input_width) or tuple(up.shape) != (output_width, rank):
            raise ValueError(f"Larry static shape mismatch for {prefix}.{module}")
        if rank != STATIC_RANK:
            raise ValueError(f"unexpected Larry static rank for {prefix}.{module}")
        native_branch = {
            "attn.out_proj": "out",
            "mlp.fc1": "fc1",
            "mlp.fc2": "fc2",
        }.get(module)
        if native_branch is None:
            raise AssertionError(f"unexpected non-QKV static module {module}")
        projections[module] = LoraProjection(
            module=f"{prefix}.{MODULES[native_branch]}", down=down, up=up,
            rank=rank, effective_scale=EFFECTIVE_SCALE,
        )
    q, k, v = split_fused_qkv(
        tensors[static_factor_key(prefix, "attn.qkv_proj", "A")],
        tensors[static_factor_key(prefix, "attn.qkv_proj", "B")],
        module_prefix=prefix,
    )
    cls = RefinerAdapter if refiner else TransformerAdapter
    return cls(index=index, q=q, k=k, v=v,
               out=projections["attn.out_proj"],
               fc1=projections["mlp.fc1"], fc2=projections["mlp.fc2"])


def fold_dense16_projection(dense16: Any, projection: LoraProjection, *,
                            row_start: int = 0, tile_rows: int = 4096) -> Any:
    """Fold one decoded FP16 row window using the existing native fold engine.

    `row_start` is relative to this projection's B/up rows. This is useful for
    partial Q4 row views. Strength comes only from the loaded projection and is
    fixed to Larry's 1.0 author contract; no rank/alpha scaling is added here.
    """
    import torch
    import lora_fold_core

    if dense16.ndim != 2 or dense16.dtype != torch.float16:
        raise TypeError("decoded native weight must be a rank-2 FP16 tensor")
    if type(row_start) is not int or row_start < 0:
        raise ValueError("row_start must be a nonnegative integer")
    if type(tile_rows) is not int or tile_rows <= 0:
        raise ValueError("tile_rows must be a positive integer")
    if float(projection.effective_scale) != EFFECTIVE_SCALE:
        raise ValueError("Larry static fold scale must remain exactly 1.0")
    rank = int(projection.rank)
    if tuple(projection.down.shape) != (rank, int(dense16.shape[1])):
        raise ValueError("LoRA A shape does not match decoded FP16 weight K/rank")
    rows = int(dense16.shape[0])
    row_stop = row_start + rows
    if tuple(projection.up.shape)[1] != rank or row_stop > int(projection.up.shape[0]):
        raise ValueError("LoRA B row window does not cover decoded FP16 rows")
    if projection.up.dtype != torch.bfloat16 or projection.down.dtype != torch.bfloat16:
        raise ValueError("Larry source factors must remain BF16 until fold computation")
    lora_fold_core.apply_fold_to_dense16(
        dense16, projection.up[row_start:row_stop], projection.down,
        EFFECTIVE_SCALE, tile_rows=tile_rows)
    return dense16


class LarryV4600Loader:
    """Pinned, lazy BF16 factor reader for Larry v4-600 EMA.

    `load_transformer_block` and `load_refiner_block` return the existing native
    fold adapter shape. AdaLN is intentionally provided by separate methods and
    is never included in those static adapter objects.
    """

    def __init__(self, path: Path, *, verify_sha: bool = True):
        self.path = Path(path)
        if self.path.stat().st_size != EXPECTED_BYTES:
            raise ValueError(f"Larry v4-600 size mismatch: {self.path.stat().st_size}")
        self.header, self.data_start, self.payload_size = read_safetensors_header(self.path)
        if verify_sha and self.sha256_file(self.path) != EXPECTED_SHA256:
            raise ValueError("Larry v4-600 SHA-256 mismatch")
        self.rank = STATIC_RANK
        self.effective_scale = EFFECTIVE_SCALE
        self.main_static_module_count = MAIN_STATIC_MODULE_COUNT
        self.refiner_static_module_count = REFINER_STATIC_MODULE_COUNT
        self.static_module_count = self.main_static_module_count + self.refiner_static_module_count
        self.adaln_module_count = TRANSFORMER_BLOCKS + 1

    @staticmethod
    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def load_factor(self, key: str, *, device: Any = "cpu") -> Any:
        import torch

        spec = self.header.get(key)
        if spec is None:
            raise KeyError(key)
        first, last = (int(value) for value in spec["data_offsets"])
        with self.path.open("rb") as stream:
            stream.seek(self.data_start + first)
            raw = bytearray(stream.read(last - first))
        if len(raw) != last - first:
            raise ValueError(f"short Larry factor payload for {key}")
        shape = tuple(int(value) for value in spec["shape"])
        tensor = torch.frombuffer(raw, dtype=torch.bfloat16).clone().reshape(shape).to(device)
        if not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"nonfinite Larry factor: {key}")
        return tensor

    def _load_static_block(self, index: int, *, refiner: bool, device: Any):
        prefix = refiner_prefix(index) if refiner else transformer_prefix(index)
        tensors = {}
        for module in STATIC_MODULE_SPECS:
            for factor in ("A", "B"):
                key = static_factor_key(prefix, module, factor)
                tensors[key] = self.load_factor(key, device=device)
        return build_static_adapter(index, prefix=prefix, tensors=tensors, refiner=refiner)

    def load_transformer_block(self, index: int, *, device: Any = "cpu") -> TransformerAdapter:
        return self._load_static_block(index, refiner=False, device=device)

    def load_refiner_block(self, index: int, *, device: Any = "cpu") -> RefinerAdapter:
        return self._load_static_block(index, refiner=True, device=device)

    def load_adaln_block(self, index: int, *, device: Any = "cpu") -> AdaLNProjection:
        prefix = transformer_prefix(index)
        down = self.load_factor(adaln_factor_key(prefix, "A"), device=device)
        up = self.load_factor(adaln_factor_key(prefix, "B"), device=device)
        return AdaLNProjection(prefix + ".adaln_proj.linear", down, up,
                               family="block", index=index)

    def load_final_adaln(self, *, device: Any = "cpu") -> AdaLNProjection:
        prefix = "final_layer"
        down = self.load_factor(f"{prefix}.adaln_proj.linear.lora_A.weight", device=device)
        up = self.load_factor(f"{prefix}.adaln_proj.linear.lora_B.weight", device=device)
        return AdaLNProjection(prefix + ".adaln_proj.linear", down, up,
                               family="final_layer", index=None)

    def iter_adaln(self, *, device: Any = "cpu") -> Iterator[AdaLNProjection]:
        for index in range(TRANSFORMER_BLOCKS):
            yield self.load_adaln_block(index, device=device)
        yield self.load_final_adaln(device=device)

"""fix2 loader for the official MiniMax-H3 REF2V 8-step 768p adapter (structure-identical sibling of the fl2v loader).

This reads the original BF16 safetensors factors without rewriting their bytes.
The source PEFT contract is alpha=8, rank=128, runtime scale=1; callers must
therefore apply an effective multiplier of 1/16 to each adapter branch.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_SIZE = 1_383_677_768  # v0.1_544p adapter size (sha from adapter-sha.json sidecar; was 1_383_677_808 for v1.0)
# fix2: expected sha lives in a sibling sidecar (adapter-sha.json) written after
# the ref2v download completes; structural checks (size/header/keys/shapes/BF16)
# stay enforced by the original validate_header path below.
import json as _json
_expected_sidecar = Path(__file__).resolve().parent / "adapter-sha.json"
EXPECTED_SHA256 = _json.loads(_expected_sidecar.read_text())["sha256"] if _expected_sidecar.is_file() else ""
RANK, ALPHA, USER_SCALE = 128, 8, 1.0
EFFECTIVE_SCALE = USER_SCALE * ALPHA / RANK
HIDDEN, INNER, FFN = 5376, 7168, 14336
N_TRANSFORMER, N_REFINER = 50, 2
MODULES = {"q": "attn.to_q", "k": "attn.to_k", "v": "attn.to_v",
           "out": "attn.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2"}
SPECS = {"q": (HIDDEN, INNER), "k": (HIDDEN, INNER), "v": (HIDDEN, INNER),
         "out": (INNER, HIDDEN), "fc1": (HIDDEN, 2 * FFN), "fc2": (FFN, HIDDEN)}


@dataclass(frozen=True)
class LoraProjection:
    module: str
    down: Any
    up: Any
    rank: int = RANK
    effective_scale: float = EFFECTIVE_SCALE


@dataclass(frozen=True)
class TransformerAdapter:
    index: int
    q: LoraProjection
    k: LoraProjection
    v: LoraProjection
    out: LoraProjection
    fc1: LoraProjection
    fc2: LoraProjection


@dataclass(frozen=True)
class RefinerAdapter:
    index: int
    q: LoraProjection
    k: LoraProjection
    v: LoraProjection
    out: LoraProjection
    fc1: LoraProjection
    fc2: LoraProjection


def tensor_key(block_prefix: str, projection: str, factor: str) -> str:
    if projection not in MODULES or factor not in ("A", "B"):
        raise ValueError(f"unknown projection/factor {projection}/{factor}")
    return f"{block_prefix}.{MODULES[projection]}.lora_{factor}.default.weight"


def expected_shapes(projection: str) -> tuple[tuple[int, int], tuple[int, int]]:
    if projection not in SPECS:
        raise ValueError(f"unknown projection {projection}")
    in_width, out_width = SPECS[projection]
    return (RANK, in_width), (out_width, RANK)


def read_header(path: Path) -> tuple[dict[str, Any], int, int]:
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("short safetensors header prefix")
        header_size = struct.unpack("<Q", raw)[0]
        if not 0 < header_size <= min(size - 8, 128 * 1024 * 1024):
            raise ValueError(f"invalid safetensors header size: {header_size}")
        encoded = stream.read(header_size)
    if len(encoded) != header_size:
        raise ValueError("short safetensors header")
    header = json.loads(encoded)
    start_payload = 8 + header_size
    payload_size = size - start_payload
    ranges: list[tuple[int, int, str]] = []
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        if spec.get("dtype") != "BF16":
            raise ValueError(f"unexpected LoRA factor dtype in {key}")
        shape = tuple(int(x) for x in spec.get("shape", []))
        offsets = spec.get("data_offsets", [])
        if not shape or any(x <= 0 for x in shape) or len(offsets) != 2:
            raise ValueError(f"invalid safetensors record {key}")
        first, last = map(int, offsets)
        expected_bytes = 2 * math.prod(shape)
        if first < 0 or last - first != expected_bytes or last > payload_size:
            raise ValueError(f"invalid tensor byte range for {key}")
        ranges.append((first, last, key))
    ranges.sort()
    offset = 0
    for first, last, key in ranges:
        if first != offset:
            raise ValueError(f"payload gap/overlap before {key}")
        offset = last
    if offset != payload_size:
        raise ValueError("unreferenced safetensors payload bytes")
    return header, start_payload, payload_size


def validate_header(header: dict[str, Any]) -> None:
    metadata = header.get("__metadata__", {})
    # v0.1_544p release header: format=pt, alpha=8, floating_dtype=bfloat16 and NO
    # key_format field (v1.0 carried key_format=minimax-h3-diffusers). File identity
    # is pinned by EXPECTED_SIZE + the adapter-sha.json sidecar (9e642fc8...).
    if metadata.get("format") != "pt" or "key_format" in metadata:
        raise ValueError("official H3 8-step PEFT metadata mismatch")
    if metadata.get("alpha") != str(ALPHA):
        raise ValueError(f"expected alpha metadata {ALPHA}, got {metadata.get('alpha')!r}")
    expected: dict[str, tuple[int, int]] = {}
    prefixes = [f"transformer_blocks.{i}" for i in range(N_TRANSFORMER)]
    prefixes += [f"token_refiner.refiner_blocks.{i}" for i in range(N_REFINER)]
    for prefix in prefixes:
        for projection in MODULES:
            down_shape, up_shape = expected_shapes(projection)
            expected[tensor_key(prefix, projection, "A")] = down_shape
            expected[tensor_key(prefix, projection, "B")] = up_shape
    actual = set(header) - {"__metadata__"}
    if actual != set(expected):
        missing, extra = sorted(set(expected) - actual), sorted(actual - set(expected))
        raise ValueError(f"8-step factor inventory mismatch: missing={missing[:4]}, extra={extra[:4]}")
    for name, shape in expected.items():
        spec = header[name]
        if spec.get("dtype") != "BF16" or tuple(map(int, spec.get("shape", []))) != shape:
            raise ValueError(f"8-step factor geometry mismatch: {name}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EightStepLoraLoader:
    """Lazy, header-verified BF16 tensor reader for this one adapter release."""

    def __init__(self, path: Path, *, verify_sha: bool = True):
        self.path = Path(path)
        if self.path.stat().st_size != EXPECTED_SIZE:
            raise ValueError(f"expected {EXPECTED_SIZE} adapter bytes, got {self.path.stat().st_size}")
        self.header, self.data_offset, self.payload_size = read_header(self.path)
        validate_header(self.header)
        if verify_sha:
            actual = file_sha256(self.path)
            if actual != EXPECTED_SHA256:
                raise ValueError(f"official 8-step adapter SHA mismatch: {actual}")
        self.rank = RANK
        self.alpha = ALPHA
        self.lora_scale = USER_SCALE
        self.effective_scale = self.lora_scale * self.alpha / self.rank

    def load_factor(self, key: str, *, device: Any = "cpu"):
        import torch
        spec = self.header[key]
        first, last = map(int, spec["data_offsets"])
        with self.path.open("rb") as stream:
            stream.seek(self.data_offset + first)
            raw = bytearray(stream.read(last - first))
        if len(raw) != last - first:
            raise ValueError(f"short LoRA factor payload: {key}")
        shape = tuple(map(int, spec["shape"]))
        out = torch.frombuffer(raw, dtype=torch.bfloat16).clone().reshape(shape).to(device)
        if not bool(torch.isfinite(out).all()):
            raise FloatingPointError(f"nonfinite LoRA factor {key}")
        return out

    def load_projection(self, prefix: str, projection: str, *, device: Any = "cpu") -> LoraProjection:
        down = self.load_factor(tensor_key(prefix, projection, "A"), device=device)
        up = self.load_factor(tensor_key(prefix, projection, "B"), device=device)
        dshape, ushape = expected_shapes(projection)
        if tuple(down.shape) != dshape or tuple(up.shape) != ushape:
            raise ValueError(f"{projection} factor shapes changed")
        return LoraProjection(f"{prefix}.{MODULES[projection]}", down, up,
                              self.rank, self.effective_scale)

    def _load_block(self, prefix: str, index: int, cls: type, *, device: Any):
        return cls(index, **{name: self.load_projection(prefix, name, device=device)
                             for name in MODULES})

    def load_transformer_block(self, index: int, *, device: Any = "cpu") -> TransformerAdapter:
        if not 0 <= index < N_TRANSFORMER:
            raise IndexError(index)
        return self._load_block(f"transformer_blocks.{index}", index, TransformerAdapter,
                                device=device)

    def load_refiner_block(self, index: int, *, device: Any = "cpu") -> RefinerAdapter:
        if not 0 <= index < N_REFINER:
            raise IndexError(index)
        return self._load_block(f"token_refiner.refiner_blocks.{index}", index, RefinerAdapter,
                                device=device)


def apply_projection_delta(base: Any, x: Any, projection: LoraProjection) -> Any:
    """Match existing h3_block0/pdmd2_runtime adapter math in F32.”"""
    import torch.nn.functional as F
    if base.ndim != 2 or x.ndim != 2 or base.shape[0] != x.shape[0]:
        raise ValueError("base output and input must be matching token-major matrices")
    if projection.down.shape != (projection.rank, x.shape[1]):
        raise ValueError("LoRA A matrix input/rank mismatch")
    if projection.up.shape != (base.shape[1], projection.rank):
        raise ValueError("LoRA B matrix output/rank mismatch")
    strength = float(projection.effective_scale)
    if not math.isfinite(strength):
        raise ValueError("LoRA effective scale must be finite")
    a_out = F.linear(x.float(), projection.down.float())
    b_out = F.linear(a_out, projection.up.float())
    return base.float() + strength * b_out


def apply_qkv_deltas(base_qkv: Any, x: Any, adapter: TransformerAdapter) -> Any:
    """Attach separate source Q/K/V factors to the H3 fused QKV row order."""
    import torch
    if base_qkv.ndim != 2 or x.ndim != 2 or base_qkv.shape != (x.shape[0], 3 * INNER):
        raise ValueError("expected matching H3 fused QKV [tokens,21504]")
    outputs = []
    for index, name in enumerate(("q", "k", "v")):
        start, stop = index * INNER, (index + 1) * INNER
        outputs.append(apply_projection_delta(base_qkv[:, start:stop], x,
                                              getattr(adapter, name)))
    return torch.cat(outputs, dim=-1)


def to_existing_runtime_block(adapter: TransformerAdapter):
    """Structural adapter accepted by `h3_block0.forward_h3_block0(..., pdmd2_lora=)`.

    The current block runner uses the historical `pdmd2_lora` parameter name
    for any per-projection A/B adapter; this function only adapts the container
    interface. It does not import or claim the PDMD2 weights or sampler.
    """
    return adapter

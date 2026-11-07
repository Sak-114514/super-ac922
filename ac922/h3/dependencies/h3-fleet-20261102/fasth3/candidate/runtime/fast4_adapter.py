"""Lazy CPU metadata and tensor access for the published FastH3 Dense/Data-Free adapter.

The adapter has three payload families: rank-64 factors, additive ``.diff``/``.diff_b``
patches, and optional whole-parameter replacements.  This implementation checks the
complete pinned artifact and indexes all payloads without materializing the 1.49 GB
file. Callers must explicitly account for every dense patch before calling
``assert_all_deltas_consumed``. Loading factors preserves their BF16 dtype and the
official ``base + B @ A`` application scale of one.

This module audits the published T2VA adapter format. It does not claim that the
checkpoint was distilled or numerically validated for Ref2VA.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

EXPECTED_BYTES = 1_485_626_152
EXPECTED_SHA256 = "4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12"
EXPECTED_BASE_MODEL = "MiniMaxAI/MiniMax-H3"
EXPECTED_BASE_REVISION = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
EXPECTED_FORMAT = "fastvideo-lora-v2"
EXPECTED_FINETUNED_MODEL = "FastVideo/FastVideo-FastH3-Dense-4-step-v1"
EXPECTED_FINETUNED_REVISION = "d9ff03cf78d31e1a8099a2eb822e92aecccb0c13"
EXPECTED_APPLICATION = "W = W_base + lora_B @ lora_A; then .diff/.diff_b added and .set_weight assigned"
RANK = 64
DEFAULT_STRENGTH = 1.0  # official manifest: W = W_base + B @ A
N_TRANSFORMER = 50
N_TOKEN_REFINER = 2
EXPECTED_FACTOR_TENSORS = 724
EXPECTED_DENSE_TENSORS = 85
EXPECTED_TENSOR_COUNT = 809
MAX_HEADER_BYTES = 4 << 20

# FastVideo module suffix -> (input width, output width), in the same matrix
# convention used by the current Ref2V loader: A=(rank,input), B=(output,rank).
MODULE_SHAPES: dict[str, tuple[int, int]] = {
    "attn.to_q": (5376, 7168),
    "attn.to_k": (5376, 7168),
    "attn.to_v": (5376, 7168),
    "attn.to_out.0": (7168, 5376),
    "ff.net.0.proj": (5376, 28672),
    "ff.net.2": (14336, 5376),
    # The full H3 AdaLN projection expands 2,688 timestep features to 18*5,376.
    # The FL2VA GGUF runner stores its AdaLN projection in a compressed 8-wide
    # time basis, so this adapter shape cannot be dropped into that projection.
    "adaln_proj.linear": (2688, 96768),
}
TOKEN_REFINER_MODULES = tuple(k for k in MODULE_SHAPES if k != "adaln_proj.linear")
TRANSFORMER_PROJECTIONS = tuple(MODULE_SHAPES)
_FACTOR_RE = re.compile(
    r"^(transformer_blocks\.(\d+)|token_refiner\.refiner_blocks\.(\d+))\."
    r"(.+)\.lora_([AB])\.weight$"
)
_DENSE_SUFFIXES = ((".diff_param", "param"), (".diff_b", "bias"),
                   (".diff", "weight"), (".set_param", "set"),
                   (".set_weight", "set"))
_U32 = struct.Struct("<I")
_F32 = struct.Struct("<f")


class Fast4AdapterError(ValueError):
    """The selected file does not satisfy the pinned FastH3 adapter contract."""


class UnappliedDenseDeltas(Fast4AdapterError):
    """One or more published exact delta tensors were read or skipped, not applied."""


@dataclass(frozen=True)
class TensorRecord:
    key: str
    dtype: str
    shape: tuple[int, ...]
    relative_start: int
    relative_stop: int

    @property
    def nbytes(self) -> int:
        return self.relative_stop - self.relative_start


@dataclass(frozen=True)
class DenseDeltaRecord:
    source_key: str
    relative_target: str
    kind: str
    shape: tuple[int, ...]
    nbytes: int


@dataclass(frozen=True)
class Fast4Projection:
    """PEFT-like projection values for consumers expecting down/up/rank/scale."""

    module: str
    down: Any  # BF16 tensor [rank,input]
    up: Any  # BF16 tensor [output,rank]
    family: str
    block_index: int
    rank: int = RANK
    effective_scale: float = DEFAULT_STRENGTH


@dataclass(frozen=True)
class Fast4TransformerBlock:
    index: int
    q: Fast4Projection
    k: Fast4Projection
    v: Fast4Projection
    out: Fast4Projection
    fc1: Fast4Projection
    fc2: Fast4Projection
    adaln: Fast4Projection


@dataclass(frozen=True)
class Fast4TokenRefinerBlock:
    index: int
    q: Fast4Projection
    k: Fast4Projection
    v: Fast4Projection
    out: Fast4Projection
    fc1: Fast4Projection
    fc2: Fast4Projection


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise Fast4AdapterError(f"duplicate JSON header key: {key}")
        result[key] = value
    return result


def _relative_target(source_key: str) -> tuple[str, str] | None:
    for suffix, kind in _DENSE_SUFFIXES:
        if source_key.endswith(suffix):
            name = source_key[:-len(suffix)]
            if name.startswith("diffusion_model."):
                name = name[len("diffusion_model."):]
            target = name if kind in ("param", "set") else name + f".{kind}"
            return target, kind
    return None


class Fast4Adapter:
    """Full-file-verified, lazy reader for one pinned Dense/Data-Free LoRA file.

    Construction verifies the SHA and the complete safetensors directory. It reads
    only requested tensors afterward. Torch is imported only by tensor accessors, so
    metadata/index tools and the BF16 audit can run on a CPU-only host.
    """

    def __init__(self, path: str | Path, *, verify_sha256: bool = True,
                 strength: float = DEFAULT_STRENGTH,
                 target_mapper: Callable[[str], str | None] | None = None) -> None:
        self.path = Path(path).expanduser().resolve(strict=True)
        st = self.path.stat()
        if not stat.S_ISREG(st.st_mode):
            raise Fast4AdapterError("adapter path must be a regular file")
        if st.st_size != EXPECTED_BYTES:
            raise Fast4AdapterError(f"expected {EXPECTED_BYTES} adapter bytes, got {st.st_size}")
        if not math.isfinite(float(strength)):
            raise Fast4AdapterError("LoRA strength must be finite")
        self.strength = float(strength)
        self.rank = RANK
        self.alpha = None  # fastvideo-lora-v2 defines W = W_base + B @ A.
        self.effective_scale = self.strength
        self.base_model = EXPECTED_BASE_MODEL
        self.base_revision = EXPECTED_BASE_REVISION
        self._target_mapper = target_mapper
        self._identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if verify_sha256:
            actual_sha = self.file_sha256(self.path)
            if actual_sha != EXPECTED_SHA256:
                raise Fast4AdapterError(f"official adapter SHA-256 mismatch: {actual_sha}")
            self.sha256: str | None = actual_sha
        else:
            self.sha256 = None
        self.sha256_verified = self.sha256 is not None
        with self.path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise Fast4AdapterError("short safetensors prefix")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 0 < header_size <= min(MAX_HEADER_BYTES, st.st_size - 8):
                raise Fast4AdapterError(f"invalid safetensors header size: {header_size}")
            encoded = stream.read(header_size)
        if len(encoded) != header_size:
            raise Fast4AdapterError("short safetensors header")
        try:
            header = json.loads(encoded, object_pairs_hook=_no_duplicate_pairs)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Fast4AdapterError("invalid safetensors JSON header") from exc
        if not isinstance(header, dict):
            raise Fast4AdapterError("safetensors header must be a JSON object")
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict):
            raise Fast4AdapterError("invalid adapter metadata")
        self.metadata = dict(metadata)
        expected_metadata = {
            "format": EXPECTED_FORMAT,
            "finetuned_model": EXPECTED_FINETUNED_MODEL,
            "finetuned_revision": EXPECTED_FINETUNED_REVISION,
            "rank": str(RANK),
            "low_rank_tensors": str(EXPECTED_FACTOR_TENSORS),
            "diff_tensors": str(EXPECTED_DENSE_TENSORS),
            "set_weight_tensors": "0",
            "base_model": EXPECTED_BASE_MODEL,
            "base_revision": EXPECTED_BASE_REVISION,
            "application": EXPECTED_APPLICATION,
        }
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise Fast4AdapterError(
                    f"metadata {key!r} expected {expected!r}, got {metadata.get(key)!r}"
                )
        self.finetuned_model = metadata.get("finetuned_model")
        self.finetuned_revision = metadata.get("finetuned_revision")
        self.base_model_revision = metadata["base_revision"]
        self.data_offset = 8 + header_size
        payload_size = st.st_size - self.data_offset
        self.records = self._index_records(header, payload_size)
        self.factor_pairs = self._validate_factors()
        self.dense_deltas = self._index_deltas()
        # Actual V1 Dense/Data-Free inventory: no replacement/set_weight entries.
        if any(record.kind == "set" for record in self.dense_deltas.values()):
            raise Fast4AdapterError("this Dense/Data-Free contract does not define set_weight payloads")
        if len(self.dense_deltas) != EXPECTED_DENSE_TENSORS:
            raise Fast4AdapterError(
                f"expected {EXPECTED_DENSE_TENSORS} exact delta tensors, got {len(self.dense_deltas)}"
            )
        self.delta_target_map = self._resolve_delta_targets()
        self._loaded_factors: set[str] = set()
        self._applied_factors: set[str] = set()
        self._read_deltas: set[str] = set()
        self._consumed_deltas: dict[str, str] = {}

    @staticmethod
    def file_sha256(path: str | Path, *, chunk_size: int = 8 << 20) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(chunk_size), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _index_records(header: dict[str, Any], payload_size: int) -> dict[str, TensorRecord]:
        records: dict[str, TensorRecord] = {}
        occupied: list[tuple[int, int, str]] = []
        for key, item in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(item, dict) or item.get("dtype") != "BF16":
                raise Fast4AdapterError(f"unexpected tensor dtype/record: {key}")
            shape_value, offsets = item.get("shape"), item.get("data_offsets")
            if (not isinstance(shape_value, list) or not shape_value
                    or not isinstance(offsets, list) or len(offsets) != 2):
                raise Fast4AdapterError(f"malformed tensor record: {key}")
            try:
                shape = tuple(int(dim) for dim in shape_value)
                start, stop = (int(offsets[0]), int(offsets[1]))
            except (TypeError, ValueError) as exc:
                raise Fast4AdapterError(f"invalid dimensions/offsets: {key}") from exc
            if any(dim <= 0 for dim in shape) or start < 0 or stop < start:
                raise Fast4AdapterError(f"invalid dimensions/offsets: {key}")
            expected_bytes = 2 * math.prod(shape)
            if stop - start != expected_bytes or stop > payload_size:
                raise Fast4AdapterError(f"invalid BF16 byte range: {key}")
            records[key] = TensorRecord(key, "BF16", shape, start, stop)
            occupied.append((start, stop, key))
        occupied.sort()
        end = 0
        for start, stop, key in occupied:
            if start != end:
                raise Fast4AdapterError(f"payload gap/overlap before tensor {key}")
            end = stop
        if end != payload_size:
            raise Fast4AdapterError(f"unindexed payload tail: indexed {end}, payload {payload_size}")
        if len(records) != EXPECTED_TENSOR_COUNT:
            raise Fast4AdapterError(f"expected {EXPECTED_TENSOR_COUNT} tensors, got {len(records)}")
        return records

    @staticmethod
    def _expected_pair_shapes(module: str) -> tuple[tuple[int, int], tuple[int, int]]:
        try:
            in_width, out_width = MODULE_SHAPES[module]
        except KeyError as exc:
            raise Fast4AdapterError(f"unsupported low-rank module: {module}") from exc
        return (RANK, in_width), (out_width, RANK)

    def _validate_factors(self) -> dict[tuple[str, str, str], tuple[str, str]]:
        pairs: dict[tuple[str, str, str], dict[str, TensorRecord]] = {}
        for key, record in self.records.items():
            match = _FACTOR_RE.fullmatch(key)
            if not match:
                continue
            transformer_prefix, transformer_index, refiner_index, module, factor = match.groups()
            if transformer_index is not None:
                index = int(transformer_index)
                if not 0 <= index < N_TRANSFORMER:
                    raise Fast4AdapterError(f"transformer block index out of range: {key}")
                family, allowed = "transformer", TRANSFORMER_PROJECTIONS
            else:
                index = int(refiner_index)
                if not 0 <= index < N_TOKEN_REFINER:
                    raise Fast4AdapterError(f"TokenRefiner block index out of range: {key}")
                family, allowed = "token_refiner", TOKEN_REFINER_MODULES
            if module not in allowed:
                raise Fast4AdapterError(f"unsupported {family} projection: {key}")
            a_shape, b_shape = self._expected_pair_shapes(module)
            expected_shape = a_shape if factor == "A" else b_shape
            if record.shape != expected_shape:
                raise Fast4AdapterError(f"wrong rank/module shape for {key}: {record.shape} != {expected_shape}")
            group = pairs.setdefault((family, str(index), module), {})
            if factor in group:
                raise Fast4AdapterError(f"duplicate LoRA factor: {key}")
            group[factor] = record
        expected_groups = {
            *(('transformer', str(i), module) for i in range(N_TRANSFORMER)
              for module in TRANSFORMER_PROJECTIONS),
            *(('token_refiner', str(i), module) for i in range(N_TOKEN_REFINER)
              for module in TOKEN_REFINER_MODULES),
        }
        if set(pairs) != expected_groups:
            missing, extra = sorted(expected_groups - set(pairs)), sorted(set(pairs) - expected_groups)
            raise Fast4AdapterError(f"factor inventory mismatch: missing={missing[:3]}, extra={extra[:3]}")
        result: dict[tuple[str, str, str], tuple[str, str]] = {}
        for group, factors in pairs.items():
            if set(factors) != {"A", "B"}:
                raise Fast4AdapterError(f"incomplete A/B pair: {group}")
            result[group] = (factors["A"].key, factors["B"].key)
        if len(result) * 2 != EXPECTED_FACTOR_TENSORS:
            raise Fast4AdapterError(f"expected {EXPECTED_FACTOR_TENSORS} factors, got {len(result) * 2}")
        return result

    def _index_deltas(self) -> dict[str, DenseDeltaRecord]:
        deltas: dict[str, DenseDeltaRecord] = {}
        for key, record in self.records.items():
            if _FACTOR_RE.fullmatch(key):
                continue
            mapped = _relative_target(key)
            if mapped is None:
                raise Fast4AdapterError(f"unrecognized adapter tensor key (would be silently dropped): {key}")
            target, kind = mapped
            if key in deltas:
                raise Fast4AdapterError(f"duplicate dense adapter tensor: {key}")
            deltas[key] = DenseDeltaRecord(key, target, kind, record.shape, record.nbytes)
        return deltas

    def _resolve_delta_targets(self) -> dict[str, str]:
        result: dict[str, str] = {}
        owner: dict[str, str] = {}
        for key, record in self.dense_deltas.items():
            target = record.relative_target
            if self._target_mapper is not None:
                mapped = self._target_mapper(target)
                if not mapped:
                    raise Fast4AdapterError(f"base parameter mapper rejected official delta {key} -> {target}")
                target = mapped
            if target in owner:
                raise Fast4AdapterError(f"two official deltas target the same parameter: {owner[target]}, {key}")
            owner[target] = key
            result[key] = target
        return result

    def _file_identity(self) -> tuple[int, int, int, int]:
        st = self.path.stat()
        identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if identity != self._identity:
            raise Fast4AdapterError("adapter file changed after header/SHA validation")
        return identity

    def read_tensor_bytes(self, key: str) -> bytes:
        """Read one BF16 payload without constructing tensors or loading the whole file."""
        try:
            record = self.records[key]
        except KeyError as exc:
            raise KeyError(f"unknown adapter tensor key: {key}") from exc
        self._file_identity()
        with self.path.open("rb") as stream:
            stream.seek(self.data_offset + record.relative_start)
            raw = stream.read(record.nbytes)
        if len(raw) != record.nbytes:
            raise Fast4AdapterError(f"short payload read for tensor {key}")
        return raw

    def read_tensor(self, key: str, *, device: Any = "cpu") -> Any:
        """Load only the requested BF16 tensor to CPU/device; requires existing PyTorch."""
        import torch
        raw = self.read_tensor_bytes(key)
        # frombuffer sees a mutable owner; clone before returning so ``raw`` can be freed.
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(self.records[key].shape).to(device)

    # Parent-runtime convenience spelling. The returned tensor stays in BF16.
    def get_tensor(self, key: str, *, device: Any = "cpu") -> Any:
        return self.read_tensor(key, device=device)

    def load_projection(self, family: str, block_index: int, module: str,
                        *, device: Any = "cpu") -> Fast4Projection:
        key = (family, str(int(block_index)), module)
        try:
            a_key, b_key = self.factor_pairs[key]
        except KeyError as exc:
            raise Fast4AdapterError(f"unknown FastH3 projection: {key}") from exc
        down = self.read_tensor(a_key, device=device)
        up = self.read_tensor(b_key, device=device)
        self._loaded_factors.update((a_key, b_key))
        return Fast4Projection(module, down, up, family, int(block_index), RANK, self.strength)

    def load_transformer_block(self, index: int, *, device: Any = "cpu",
                               include_adaln: bool = True) -> Fast4TransformerBlock:
        if not 0 <= int(index) < N_TRANSFORMER:
            raise IndexError(index)
        i = int(index)
        return Fast4TransformerBlock(
            i,
            q=self.load_projection("transformer", i, "attn.to_q", device=device),
            k=self.load_projection("transformer", i, "attn.to_k", device=device),
            v=self.load_projection("transformer", i, "attn.to_v", device=device),
            out=self.load_projection("transformer", i, "attn.to_out.0", device=device),
            fc1=self.load_projection("transformer", i, "ff.net.0.proj", device=device),
            fc2=self.load_projection("transformer", i, "ff.net.2", device=device),
            adaln=(self.load_projection("transformer", i, "adaln_proj.linear", device=device)
                   if include_adaln else None),
        )

    def load_token_refiner_block(self, index: int, *, device: Any = "cpu") -> Fast4TokenRefinerBlock:
        if not 0 <= int(index) < N_TOKEN_REFINER:
            raise IndexError(index)
        i = int(index)
        return Fast4TokenRefinerBlock(
            i,
            q=self.load_projection("token_refiner", i, "attn.to_q", device=device),
            k=self.load_projection("token_refiner", i, "attn.to_k", device=device),
            v=self.load_projection("token_refiner", i, "attn.to_v", device=device),
            out=self.load_projection("token_refiner", i, "attn.to_out.0", device=device),
            fc1=self.load_projection("token_refiner", i, "ff.net.0.proj", device=device),
            fc2=self.load_projection("token_refiner", i, "ff.net.2", device=device),
        )

    def mark_factor_applied(self, family: str, block_index: int, module: str) -> None:
        """Let a custom CUDA consumer record that it executed this full A/B pair."""
        pair = self.factor_pairs.get((family, str(int(block_index)), module))
        if pair is None:
            raise Fast4AdapterError(f"unknown FastH3 factor pair {(family, block_index, module)}")
        if not set(pair).issubset(self._loaded_factors):
            raise Fast4AdapterError("load the A/B pair before marking it applied")
        self._applied_factors.update(pair)

    def apply_lora(self, activations: Any, projection: Fast4Projection,
                   *, strength: float | None = None) -> Any:
        """Return the residual ``(activations @ A.T) @ B.T`` (scale is one).

        This returns the residual only; a caller must add it to the base projection
        output and then explicitly call ``mark_factor_applied``. Reading or computing
        factors is never treated as proof that a denoiser consumed them.
        """
        import torch
        if not math.isfinite(self.strength if strength is None else float(strength)):
            raise Fast4AdapterError("LoRA strength must be finite")
        scale = self.strength if strength is None else float(strength)
        if int(activations.shape[-1]) != int(projection.down.shape[-1]):
            raise Fast4AdapterError(f"activation width does not fit {projection.module}")
        x = activations.to(torch.float32)
        low_rank = torch.nn.functional.linear(x, projection.down.to(torch.float32))
        delta = torch.nn.functional.linear(low_rank, projection.up.to(torch.float32)) * scale
        return delta

    @staticmethod
    def _bf16_to_f32(raw: bytes, offset: int) -> float:
        """Decode one little-endian BF16 value without a tensor-library dependency."""
        bits = struct.unpack_from("<H", raw, offset)[0] << 16
        return _F32.unpack(_U32.pack(bits))[0]

    @staticmethod
    def _as_f32(value: float) -> float:
        return _F32.unpack(_F32.pack(float(value)))[0]

    def apply_dense_delta_values(self, source_key: str, base_values: Any, *,
                                 strength: float | None = None) -> tuple[float, ...]:
        """Small CPU oracle for one flat BF16 exact delta and FP32 addition."""
        if source_key not in self.dense_deltas:
            raise KeyError(f"not a recognized official dense delta: {source_key}")
        record = self.dense_deltas[source_key]
        expected = math.prod(record.shape)
        if not hasattr(base_values, "__len__") or len(base_values) != expected:
            raise Fast4AdapterError(f"flat base for {source_key} must contain {expected} values")
        scale = self.strength if strength is None else float(strength)
        if not math.isfinite(scale):
            raise Fast4AdapterError("delta strength must be finite")
        raw = self.read_tensor_bytes(source_key)
        result = tuple(self._as_f32(
            self._as_f32(base_values[i]) + self._bf16_to_f32(raw, 2 * i) * scale
        ) for i in range(expected))
        self._read_deltas.add(source_key)
        self._consumed_deltas[source_key] = self.delta_target_map[source_key]
        return result

    @property
    def dense_delta_target_map(self) -> dict[str, str]:
        """All 85 official additive-delta keys mapped to source-model parameter names."""
        return dict(self.delta_target_map)

    def read_dense_delta(self, source_key: str, *, device: Any = "cpu") -> Any:
        if source_key not in self.dense_deltas:
            raise KeyError(f"not a recognized official dense delta: {source_key}")
        self._read_deltas.add(source_key)
        return self.read_tensor(source_key, device=device)

    def get_diff(self, source_key_or_target: str, *, device: Any = "cpu") -> Any:
        """Read one delta by source key or its unique mapped base parameter name."""
        source_key = source_key_or_target
        if source_key not in self.dense_deltas:
            matches = [key for key, target in self.delta_target_map.items()
                       if target == source_key_or_target
                       or target.startswith(source_key_or_target + ".")]
            if not matches:
                raise KeyError(f"no FastH3 delta maps to {source_key_or_target}")
            if len(matches) != 1:
                raise Fast4AdapterError(f"ambiguous FastH3 delta module: {source_key_or_target}")
            source_key = matches[0]
        return self.read_dense_delta(source_key, device=device)

    def mark_dense_delta_consumed(self, source_key: str, *, target_name: str | None = None) -> None:
        """Record that an external CUDA path applied this verified full-tensor delta."""
        if source_key not in self.dense_deltas:
            raise KeyError(f"not a recognized FastH3 dense delta: {source_key}")
        if source_key not in self._read_deltas:
            raise Fast4AdapterError("read the exact delta before marking it consumed")
        expected = self.delta_target_map[source_key]
        if target_name is not None and target_name != expected:
            raise Fast4AdapterError(f"{source_key} maps to {expected}, not {target_name}")
        self._consumed_deltas[source_key] = expected

    def apply_dense_delta(self, source_key: str, base_tensor: Any, *,
                          target_name: str | None = None,
                          strength: float | None = None) -> Any:
        """Apply a mapped exact diff in F32 and cast to the base tensor dtype."""
        import torch
        if source_key not in self.dense_deltas:
            raise KeyError(f"not a recognized official dense delta: {source_key}")
        expected_target = self.delta_target_map[source_key]
        if target_name is not None and target_name != expected_target:
            raise Fast4AdapterError(f"{source_key} resolves to {expected_target}, not {target_name}")
        record = self.dense_deltas[source_key]
        if tuple(base_tensor.shape) != record.shape:
            raise Fast4AdapterError(
                f"base shape for {expected_target} is {tuple(base_tensor.shape)}, delta shape is {record.shape}"
            )
        scale = self.strength if strength is None else float(strength)
        if not math.isfinite(scale):
            raise Fast4AdapterError("delta strength must be finite")
        delta = self.read_dense_delta(source_key, device=base_tensor.device).to(torch.float32)
        merged = base_tensor.to(torch.float32) + delta * scale
        merged = merged.to(dtype=base_tensor.dtype)
        self._consumed_deltas[source_key] = expected_target
        return merged

    @property
    def loaded_factor_keys(self) -> frozenset[str]:
        return frozenset(self._loaded_factors)

    @property
    def applied_factor_keys(self) -> frozenset[str]:
        return frozenset(self._applied_factors)

    @property
    def read_delta_keys(self) -> frozenset[str]:
        return frozenset(self._read_deltas)

    @property
    def consumed_delta_map(self) -> dict[str, str]:
        return dict(self._consumed_deltas)

    @property
    def pending_dense_delta_keys(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.dense_deltas) - set(self._consumed_deltas)))

    @property
    def pending_factor_keys(self) -> tuple[str, ...]:
        all_factor_keys = {key for pair in self.factor_pairs.values() for key in pair}
        return tuple(sorted(all_factor_keys - self._applied_factors))

    @property
    def factor_index(self) -> dict[tuple[str, str, str], tuple[str, str]]:
        return dict(self.factor_pairs)

    @property
    def delta_records(self) -> tuple[DenseDeltaRecord, ...]:
        return tuple(self.dense_deltas[k] for k in sorted(self.dense_deltas))

    def assert_all_deltas_consumed(self) -> None:
        pending = self.pending_dense_delta_keys
        if pending:
            raise UnappliedDenseDeltas(
                f"{len(pending)} of {EXPECTED_DENSE_TENSORS} official exact deltas remain unapplied; "
                f"first targets: {[self.delta_target_map[k] for k in pending[:5]]}"
            )

    def assert_all_factors_applied(self) -> None:
        pending = self.pending_factor_keys
        if pending:
            raise Fast4AdapterError(
                f"{len(pending)} official low-rank factors were not applied; first keys {pending[:6]}"
            )


# Runtime-facing class spelling used by the parent integration.
Fast4LoraLoader = Fast4Adapter



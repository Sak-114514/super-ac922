"""CPU-only provenance checks for the H3 Ref2VA Q4 + Turbo 8-step stack.

The asset inventory is intentionally fail-closed: it describes the exact
Ref2VA DiT and matching Ref2V adapter used by the fix2 run.  It does not load
weights, initialize CUDA, or claim that the GGUF -> Q4 runtime mapping passed.
That last check must come from the selected runtime's real CPU model loader.
"""
from __future__ import annotations

import ast
import hashlib
import json
import struct
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


STACK_ID = "h3-ref2va-pruned-q4km-ref2v-turbo8-v1.0-768p"
DIT_FILENAME = "minimax_h3_ref2va_pruned-Q4_K_M.gguf"
DIT_SIZE = 11_420_663_904
DIT_SHA256 = "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"

ADAPTER_FILENAME = "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors"
ADAPTER_SIZE = 1_383_677_808
ADAPTER_SHA256 = "9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2"
ADAPTER_GIT_OID = "1196e8f22487d978831901748905ae9991a3ae29"
ADAPTER_HEADER_BYTES = 81_768
ADAPTER_TENSOR_COUNT = 624  # 600 transformer + 24 token-refiner factors
ADAPTER_ALPHA = 8
ADAPTER_RANK = 128
FOLD_SCALE = ADAPTER_ALPHA / ADAPTER_RANK  # 0.0625, source multiplier 1.0
ADAPTER_PAYLOAD_PREFIX_SHA256 = "45d6367fc21f066cffc8a8107804f813691057cf3eec9452a4aeb0a5b39c02e0"
ADAPTER_PAYLOAD_PREFIX_BYTES = 2 * 1024 * 1024

REPOSITORY_ROOT = Path("/home/debian/h3-clipproj-interop-20261028")
FIX2_WEIGHT_ROOT = Path("/home/debian/h3-fix2-weights-20261031")
DEFAULT_Q4_MAP = REPOSITORY_ROOT / "lightx2v-q4-prep/gguf-map-v2-qtype-aware.json"
DEFAULT_ASSET_PATHS = {
    "dit": FIX2_WEIGHT_ROOT / DIT_FILENAME,
    "adapter": FIX2_WEIGHT_ROOT / ADAPTER_FILENAME,
    "adapter_loader": FIX2_WEIGHT_ROOT / "adapter_ref2v.py",
    "q4_map": DEFAULT_Q4_MAP,
}


class AssetContractError(ValueError):
    """A pinned asset is absent, has wrong bytes, or belongs to FL2VA."""


@dataclass(frozen=True)
class PinnedAsset:
    role: str
    path: str
    expected_filename: str
    expected_size: int
    expected_sha256: str
    present: bool
    actual_size: int | None = None
    actual_sha256: str | None = None
    status: str = "missing"


@dataclass(frozen=True)
class Ref2VAAssetAudit:
    stack_id: str
    conditioning_mode: str
    dit: PinnedAsset
    adapter: PinnedAsset
    adapter_loader_path: str
    q4_map_path: str
    q4_map_sha256: str | None
    q4_map_contract: str
    adapter_header_contract: str
    expected_fold_scale: float
    ready_for_runtime_load: bool
    limitations: tuple[str, ...]


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_range(path: Path, start: int, length: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        stream.seek(start)
        remaining = length
        while remaining:
            block = stream.read(min(remaining, 1 << 20))
            if not block:
                raise AssetContractError("truncated adapter while checking payload prefix")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _audit_pinned_file(role: str, path: Path, filename: str,
                       size: int, sha256: str) -> PinnedAsset:
    path = Path(path)
    if path.name != filename:
        return PinnedAsset(role, str(path), filename, size, sha256, path.is_file(),
                           path.stat().st_size if path.is_file() else None,
                           None, "wrong_filename")
    if not path.is_file():
        return PinnedAsset(role, str(path), filename, size, sha256, False)
    actual_size = path.stat().st_size
    if actual_size != size:
        return PinnedAsset(role, str(path), filename, size, sha256, True,
                           actual_size, None, "wrong_size")
    actual_sha = sha256_file(path)
    status = "verified" if actual_sha == sha256 else "wrong_sha256"
    return PinnedAsset(role, str(path), filename, size, sha256, True,
                       actual_size, actual_sha, status)


def safetensors_header(path: Path, *, max_header_bytes: int = 128 << 20
                       ) -> tuple[dict[str, Any], int, int]:
    """Read and bounds-check a safetensors header without importing its payload."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise AssetContractError("safetensors file is missing its 8-byte header length")
        header_bytes = struct.unpack("<Q", raw_length)[0]
        if not 0 < header_bytes <= min(max_header_bytes, size - 8):
            raise AssetContractError(f"invalid safetensors header size: {header_bytes}")
        raw_header = stream.read(header_bytes)
    if len(raw_header) != header_bytes:
        raise AssetContractError("truncated safetensors header")
    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AssetContractError("invalid safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise AssetContractError("safetensors header must be an object")
    data_start = 8 + header_bytes
    data_size = size - data_start
    intervals: list[tuple[int, int, str]] = []
    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                                   for k, v in entry.items()):
                raise AssetContractError("invalid safetensors metadata")
            continue
        if not isinstance(entry, dict):
            raise AssetContractError(f"invalid tensor header entry: {key}")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(shape, list) or not shape or any(type(d) is not int or d <= 0 for d in shape):
            raise AssetContractError(f"invalid tensor shape: {key}")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            raise AssetContractError(f"invalid tensor offsets: {key}")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise AssetContractError(f"tensor payload is outside the file: {key}")
        intervals.append((start, end, key))
    intervals.sort()
    cursor = 0
    for start, end, key in intervals:
        if start != cursor:
            raise AssetContractError(f"safetensors payload gap or overlap before {key}")
        cursor = end
    if cursor != data_size:
        raise AssetContractError(f"unreferenced safetensors payload bytes: {data_size - cursor}")
    return header, data_start, data_size


def validate_ref2v_adapter_header(header: dict[str, Any]) -> dict[str, Any]:
    """Check the ref2v source-factor inventory using the existing local loader contract."""
    loader = Path(__file__).resolve().parents[2] / "h3-8step-torch-adapter" / "lora_loader.py"
    # The existing loader's names/shape inventory is generic to this 8-step H3
    # architecture.  Its pinned FL2VA digest must not be used for Ref2VA.
    import importlib.util
    spec = importlib.util.spec_from_file_location("h3_ref2va_source_lora_contract", loader)
    if spec is None or spec.loader is None:
        raise AssetContractError(f"cannot load local 8-step adapter contract: {loader}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    try:
        metadata = module.validate_source_header(header)
    except ValueError as exc:
        raise AssetContractError(f"8-step source-factor contract rejected adapter header: {exc}") from exc
    if len(header) - 1 != ADAPTER_TENSOR_COUNT:
        raise AssetContractError(f"expected {ADAPTER_TENSOR_COUNT} factors, got {len(header) - 1}")
    if metadata.get("alpha") != str(ADAPTER_ALPHA):
        raise AssetContractError(f"expected alpha={ADAPTER_ALPHA}, got {metadata.get('alpha')!r}")
    return metadata


def validate_ref2v_loader_source(path: Path, *, expected_sha256: str = ADAPTER_SHA256) -> dict[str, Any]:
    """Statically inspect a loader pin without importing/execing untrusted code."""
    path = Path(path)
    if not path.is_file():
        raise AssetContractError(f"matching Ref2V adapter loader is missing: {path}")
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise AssetContractError(f"adapter loader has a syntax error: {path}") from exc
    constants: dict[str, Any] = {}
    classes: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"EXPECTED_SHA256", "EXPECTED_SIZE", "RANK", "ALPHA"}:
                    try:
                        constants[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        constants[target.id] = None
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in {"EXPECTED_SHA256", "EXPECTED_SIZE", "RANK", "ALPHA"}:
                try:
                    constants[node.target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    constants[node.target.id] = None
        elif isinstance(node, ast.ClassDef):
            classes.add(node.name)
    if "EightStepLoraLoader" not in classes:
        raise AssetContractError("matching adapter loader must expose EightStepLoraLoader")
    expected = {
        "EXPECTED_SHA256": expected_sha256,
        "EXPECTED_SIZE": ADAPTER_SIZE,
        "RANK": ADAPTER_RANK,
        "ALPHA": ADAPTER_ALPHA,
    }
    for key, value in expected.items():
        if constants.get(key) != value:
            raise AssetContractError(f"adapter loader {key} pin mismatch: {constants.get(key)!r}")
    return constants


def audit_stack(paths: dict[str, Path] | None = None, *,
                expected_q4_map_sha256: str | None = None,
                q4_map_coverage_passed: bool = False) -> Ref2VAAssetAudit:
    """Return a transparent readiness audit; absent remote assets remain pending."""
    selected = dict(DEFAULT_ASSET_PATHS)
    if paths:
        unknown = set(paths) - set(selected)
        if unknown:
            raise AssetContractError(f"unknown asset roles: {sorted(unknown)}")
        selected.update({key: Path(value) for key, value in paths.items()})

    dit = _audit_pinned_file("dit", selected["dit"], DIT_FILENAME, DIT_SIZE, DIT_SHA256)
    adapter = _audit_pinned_file("adapter", selected["adapter"], ADAPTER_FILENAME,
                                 ADAPTER_SIZE, ADAPTER_SHA256)
    map_path = selected["q4_map"]
    map_sha = sha256_file(map_path) if map_path.is_file() else None
    if map_sha is None:
        map_status = "missing"
    elif expected_q4_map_sha256 is None:
        map_status = "present_unpinned"
    elif map_sha != expected_q4_map_sha256:
        map_status = "wrong_sha256"
    elif not q4_map_coverage_passed:
        map_status = "sha_pinned_but_coverage_unchecked"
    else:
        map_status = "sha_pinned_and_runtime_coverage_passed"

    try:
        loader_pins = validate_ref2v_loader_source(selected["adapter_loader"])
        loader_status = "verified"
    except (OSError, AssetContractError) as exc:
        loader_pins = {"error": str(exc)}
        loader_status = "missing_or_unverified"

    header_status = "not_checked"
    if adapter.status == "verified":
        try:
            header, data_start, _ = safetensors_header(selected["adapter"])
            validate_ref2v_adapter_header(header)
            prefix = sha256_range(selected["adapter"], data_start, ADAPTER_PAYLOAD_PREFIX_BYTES)
            if prefix != ADAPTER_PAYLOAD_PREFIX_SHA256:
                raise AssetContractError(f"Ref2V payload prefix mismatch: {prefix}")
            header_status = "verified_ref2v_624_factor_inventory_alpha8_and_payload_prefix"
        except (OSError, AssetContractError, ImportError) as exc:
            header_status = f"invalid: {exc}"
    ready = (dit.status == "verified" and adapter.status == "verified"
             and header_status == "verified_ref2v_624_factor_inventory_alpha8_and_payload_prefix"
             and loader_status == "verified"
             and map_status == "sha_pinned_and_runtime_coverage_passed")
    limitations = (
        "No GPU or server asset load was performed by this audit.",
        "Q4 map coverage requires the selected runtime's load_base_gguf CPU audit; a map file hash alone is insufficient.",
        "The 4B vision tower and v3.1-MLP encoder identity are tracked in the separate encoder lane.",
    )
    return Ref2VAAssetAudit(
        stack_id=STACK_ID,
        conditioning_mode="ref2va_dual_channel",
        dit=dit,
        adapter=adapter,
        adapter_loader_path=str(selected["adapter_loader"]),
        q4_map_path=str(map_path),
        q4_map_sha256=map_sha,
        q4_map_contract=map_status,
        adapter_header_contract=header_status,
        expected_fold_scale=FOLD_SCALE,
        ready_for_runtime_load=ready,
        limitations=limitations,
    )


def audit_to_dict(audit: Ref2VAAssetAudit) -> dict[str, Any]:
    return asdict(audit)


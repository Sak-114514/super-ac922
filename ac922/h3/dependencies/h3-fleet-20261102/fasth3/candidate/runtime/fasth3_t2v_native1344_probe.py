#!/usr/bin/env python3
"""Parent-guarded FastH3 Dense4 FL2VA/T2VA no-reference candidate.

This private runner is pinned to the official T2VA branch: FL2VA base,
zero IMAGE references, 1344x768x124 input and the rank-64 Dense4 adapter at
strength 1.0. It reuses the verified SM70 block/GEMM implementation and the
older local four-forward audio/video bridge; that bridge is not itself a
FastVideo reference implementation and remains explicitly recorded as a local
compatibility assumption.

The no-reference input assembly uses the shared unconditional T2VA sequence
builder. Its explicit reference index must contain an empty list. The Q4 arena
and FA1 dispatch reuse the private resident path; this probe has its own Fast4
adapter accounting, branch-matched CPU-prepared AdaLN tables, four-call sampler,
and manifest. The parent GPU5 guard remains the only device owner.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from dataclasses import replace
from typing import Any

# The H3 Python environment owns Torch; the existing AC922 llama.cpp venv owns
# the shared GGUF Python module. Import that installed module directly without
# changing the production environment or rebuilding packages.
_GGUF_SITE = Path("/home/debian/ac922-vllm/venv/lib/python3.11/site-packages")
if _GGUF_SITE.is_dir() and str(_GGUF_SITE) not in sys.path:
    sys.path.insert(0, str(_GGUF_SITE))
import gguf
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
_CONTROL_CANDIDATES = []
if os.environ.get("H3_FLEET_CONTROL_ROOT"):
    _CONTROL_CANDIDATES.append(Path(os.environ["H3_FLEET_CONTROL_ROOT"]))
_CONTROL_CANDIDATES.extend((Path(__file__).resolve().parents[5] / "h3-fleet-20261102/control",
                            Path(__file__).resolve().parents[3] / "control"))
CONTROL_ROOT = next((path.resolve() for path in _CONTROL_CANDIDATES
                     if (path / "ddr_available.py").is_file()), Path("/nonexistent"))
if CONTROL_ROOT.is_dir() and str(CONTROL_ROOT) not in sys.path:
    sys.path.insert(0, str(CONTROL_ROOT))
try:
    from ddr_available import available_kib as _ddr_available_kib, node_values as _ddr_node_values
except ImportError:
    _ddr_available_kib = None
    _ddr_node_values = None
BASE_NEXTBATCH_DIR = RUNTIME / "diagnostics/sm70-h3-nextbatch-adaln-v1"
BASE_PROBE_DIR = RUNTIME / "diagnostics/h3-8step-resident-sampler-v1"
BASE_DIAG = RUNTIME / "diagnostics/h3-8step-50layer-v1"
BRIDGE_DIR = RUNTIME.parent / "h3-8step-port-cpu"
if str(BASE_NEXTBATCH_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_NEXTBATCH_DIR))
for _path in (RUNTIME, BASE_PROBE_DIR, BASE_DIAG, BRIDGE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Keep this helper under a private module name: legacy imports can prepend
# diagnostics directories and also use the public name qcache_memory.
_QCACHE = _load_module(HERE / "qcache_memory.py", "fasth3_private_qcache_memory")
_BASE = _load_module(
    BASE_DIAG / "real_h3_8step_50layer_gpu_probe_residentdesc_layertrace.py",
    "h3_8step_resident_sampler_residentdesc_helpers",
)
_BASE.Q4_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
_BASE.ADAPTER_SHA256 = "4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12"


def _shared_ddr_gate_snapshot() -> dict[str, Any]:
    """Use the shared Free+clean-file-cache meter while preserving the 8 GiB floor."""
    if _ddr_available_kib is None or _ddr_node_values is None:
        raise RuntimeError("shared control/ddr_available.py meter is required for T2VA admission")
    per_node = {}
    for node in (0, 8):
        fields = _ddr_node_values(node)
        per_node[str(node)] = {
            "mem_free_mib": fields["MemFree"] / 1024,
            "active_file_mib": fields["Active(file)"] / 1024,
            "inactive_file_mib": fields["Inactive(file)"] / 1024,
            "shmem_mib": fields["Shmem"] / 1024,
            "dirty_kib": fields.get("FileDirty", fields.get("Dirty", 0)),
            "writeback_kib": fields.get("Writeback", 0),
            "available_kib": _ddr_available_kib(fields),
        }
    available = sum(item["available_kib"] for item in per_node.values()) / 1024
    return {"available_bound_mib": int(available),
            "available_bound_mib_exact": available,
            "meter": "research/h3-fleet-20261102/control/ddr_available.py",
            "physical_nodes": per_node}


_BASE._ddr_gate_snapshot = _shared_ddr_gate_snapshot
from h3_8step_final_layer_chunked import final_layer_heads_chunked
from h3_fast4_resident_sampler import run_resident_h3_fast4
from h3_fast4_schedule import (build_fast4_contract, build_fast4_contexts,
                               validate_t2va_input_schedule_metadata)
from h3_input_sequence import prepare_h3_unconditional_input
from h3_io_ops import (final_video_velocity, merge_video_audio_velocities,
                       unpack_audio_rows)
from h3_block0 import H3BlockInputs, forward_h3_block0, sm70_fp16_tc_contract
from fast4_runtime_contract import (classify_fast4_delta_owners,
                                    fast4_main_adapter_bytes,
                                    partition_fast4_factor_sources)

# Private route-B fold/FA1 counters and dispatch.
import fold_fa1_support as _combo

ROOT = Path("/home/debian/h3-clipproj-interop-20261028")
DEFAULT_INPUT = Path(os.environ.get("H3_T2VA_BUNDLE", "/dev/shm/fasth3-t2va/current/bundle"))
DEFAULT_REFINED = Path(os.environ.get("H3_T2VA_REFINED",
                                      "/dev/shm/fasth3-t2va/current/refiner/refined_context.f32"))
DEFAULT_REFINER_MANIFEST = Path(os.environ.get(
    "H3_T2VA_REFINER_MANIFEST",
    "/dev/shm/fasth3-t2va/current/refiner/manifest.json"))
DEFAULT_GGUF = Path("/home/debian/research/h3-fleet-20261102/fasth3/assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf")
DEFAULT_Q4_MAP = ROOT / "lightx2v-q4-prep/gguf-map-v2-qtype-aware.json"
DEFAULT_ADAPTER = Path(os.environ.get(
    "FAST4_ADAPTER_PATH",
    "/home/debian/research/20261028/h3-three-gpu-replica/official-fasth3-4step-20261031/weights/dense-datafree/adapter_model.safetensors"))
DEFAULT_ADAPTER_LOADER = HERE / "fast4_adapter.py"
DEFAULT_FAST4_PREPARED = Path(os.environ.get(
    "FAST4_PREPARED", "/home/debian/research/h3-fleet-20261102/fasth3/prepared-fl2va-t2va-dense4/manifest.json"))
DEFAULT_GGML_HELPER = ROOT / "lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py"
DEFAULT_FA_GLOB = "/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so"
HIDDEN, HEADS, HEAD_DIM, INNER, FFN = 5376, 56, 128, 56 * 128, 14336
LAYERS = 50
VIDEO_CHANNELS, AUDIO_CHANNELS, AUDIO_LENGTH = 24, 32, 207
PATCH = (1, 2, 2)
ROTARY_DIM = 96
MIN_DDR_BOUND_MIB = 8192
FAST4_ADAPTER_SHA256 = "4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12"
FAST4_ADAPTER_REVISION = "2cadb1af70f165338f99790e4bbda9daa1557b1b"
FAST4_ADAPTER_BYTES = 1_485_626_152
FAST4_MAIN_ADAPTER_BYTES = 665_190_400
FAST4_Q4_BASE_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
FAST4_SCHEMA = "fasth3-fl2va-t2va-native1344x768x124-dense4-gpu5-v1"
FAST4_STATUS = "T2VA_FOUR_FORWARD_CANDIDATE_COMPLETE_QUALITY_UNVERIFIED"
GPU5_UUID = "GPU-d3558623-deca-c702-3cc0-01b4aa9c667a"
_FAST4_BRANCH_TO_MODULE = {
    "q": "attn.to_q", "k": "attn.to_k", "v": "attn.to_v",
    "out": "attn.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2",
}
_FAST4_TARGET_TO_INPUT = {
    "proj_in.weight": "video_patch_weight_cpu",
    "proj_in.bias": "video_patch_bias_cpu",
    "audio_proj_in.weight": "audio_patch_weight_cpu",
    "audio_proj_in.bias": "audio_patch_bias_cpu",
    "proj_out.weight": "video_out_weight_cpu",
    "proj_out.bias": "video_out_bias_cpu",
    "audio_proj_out.weight": "audio_out_weight_cpu",
    "audio_proj_out.bias": "audio_out_bias_cpu",
    "norm_out.norm.weight": "final_norm_cpu",
}


class _Fast4FirstBlockSmokeComplete(Exception):
    def __init__(self, evidence: dict[str, Any]) -> None:
        self.evidence = evidence


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(value: torch.Tensor) -> str:
    cpu = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    raw = memoryview(cpu.numpy().astype("<f4", copy=False)).cast("B")
    return hashlib.sha256(raw).hexdigest()


def _dense_tensor(base: Any, name: str, qtype: str, shape: tuple[int, ...]) -> torch.Tensor:
    entry = base.entries.get(name)
    if entry is None or entry.type_name != qtype:
        raise TypeError(f"{name} must be {qtype}")
    expected = tuple(reversed(shape)) if len(shape) == 2 else shape
    if tuple(entry.shape_kn) != expected:
        raise ValueError(f"{name} GGUF shape {entry.shape_kn} != {expected}")
    return base.tensor_torch(name, device="cpu")


def _assert_finite(*tensors: torch.Tensor, label: str) -> None:
    if not all(bool(torch.isfinite(tensor).all()) for tensor in tensors):
        raise FloatingPointError(f"non-finite {label}")


def _target_source(adapter: Any, target: str) -> str:
    matches = [key for key, mapped in adapter.dense_delta_target_map.items() if mapped == target]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one FastH3 delta for {target}, found {matches}")
    return matches[0]


def _apply_fast4_delta(adapter: Any, target: str, base_tensor: torch.Tensor) -> torch.Tensor:
    """Apply one exact official diff in F32 and record it only after the add."""
    source_key = _target_source(adapter, target)
    delta = adapter.read_dense_delta(source_key, device="cpu").to(torch.float32)
    base = base_tensor.detach().to(device="cpu", dtype=torch.float32)
    if tuple(delta.shape) != tuple(base.shape):
        raise ValueError(f"FastH3 delta {source_key} shape {tuple(delta.shape)} != base {tuple(base.shape)}")
    merged = base + delta * float(adapter.strength)
    if not bool(torch.isfinite(merged).all()):
        raise FloatingPointError(f"FastH3 delta application produced non-finite {target}")
    adapter.mark_dense_delta_consumed(source_key, target_name=target)
    return merged.contiguous()


def _fast4_main_norm_targets(adapter: Any) -> dict[tuple[int, str], str]:
    import re

    result: dict[tuple[int, str], str] = {}
    for target in adapter.dense_delta_target_map.values():
        match = re.fullmatch(r"transformer_blocks\.(\d+)\.(norm[12])\.weight", target)
        if match:
            result[(int(match.group(1)), match.group(2))] = target
    if len(result) != 18:
        raise ValueError(f"FastH3 main runtime requires exactly 18 norm1/norm2 diffs, found {len(result)}")
    return result


def _fast4_preparation_ledgers(adapter: Any, preparation: Any) -> dict[str, set[str]]:
    """Validate the CPU-prepared AdaLN tables and return their exact source-key claims."""
    manifest = preparation.manifest
    base_source = manifest.get("base_source", {})
    expected_delta_mapping = {
        "time_embedder.linear_1": "FL2VA time_embedder.proj_in",
        "time_embedder.linear_2": "FL2VA time_embedder.proj_out",
        "norm_out.linear": "FL2VA final_layer.adaln_proj.linear",
    }
    if (manifest.get("adapter_sha256") != FAST4_ADAPTER_SHA256
            or manifest.get("adapter_sha_verified_full_file") is not True
            or manifest.get("adapter_strength") != 1.0
            or manifest.get("all_official_factor_key_count") != 724
            or manifest.get("all_official_dense_delta_count") != 85
            or manifest.get("official_delta_module_mapping") != expected_delta_mapping):
        raise ValueError("prepared AdaLN tables are not bound to the official FastH3 Dense4 adapter")
    if (base_source.get("repo") != "leejet/MiniMax-H3-GGUF"
            or base_source.get("revision") != "d9c4c6312b4728a68a15a35626d84775a6523783"
            or base_source.get("file") != "minimax_h3_fl2va-Q4_K_M.gguf"
            or int(base_source.get("bytes", -1)) != 18_779_848_448
            or base_source.get("advertised_full_lfs_sha256") != "a25ee3184dd56e7fc5c8db1508d2e48a7e3c92919b516935c6059e4228e16107"
            or "Q4_0" not in str(manifest.get("base_weight_scope", ""))):
        raise ValueError("prepared AdaLN tables are not bound to the matched unpruned FL2VA Q4_0 source")
    if not manifest.get("source_ranges"):
        raise ValueError("prepared AdaLN manifest lacks its public GGUF byte-range provenance")
    factor_keys = set(manifest.get("consumed_factor_keys", ()))
    delta_keys = set(manifest.get("consumed_diff_keys", ()))
    expected_factors = partition_fast4_factor_sources(adapter.factor_index)["prepared"]
    if factor_keys != expected_factors or len(factor_keys) != 100:
        raise ValueError("prepared AdaLN ledger must consume exactly the 100 transformer AdaLN factor tensors")
    if len(delta_keys) != 56:
        raise ValueError(f"prepared AdaLN ledger must consume 56 exact deltas, got {len(delta_keys)}")
    if not delta_keys.issubset(adapter.dense_deltas):
        raise ValueError("prepared AdaLN ledger claims unknown official delta keys")
    for key in sorted(delta_keys):
        target = adapter.dense_delta_target_map[key]
        if not any(tag in target for tag in ("adaln", "time_embedder", "timestep", "norm_out.linear")):
            raise ValueError(f"prepared table ledger claims an unrelated target: {key} -> {target}")
    return {"factor_keys": factor_keys, "delta_keys": delta_keys}


def _fast4_mark_external_consumption(adapter: Any, source_keys: set[str], *, label: str) -> None:
    for source_key in sorted(source_keys):
        if source_key not in adapter.dense_deltas:
            raise ValueError(f"{label} claims an unknown FastH3 dense delta: {source_key}")
        adapter.read_dense_delta(source_key, device="cpu")
        adapter.mark_dense_delta_consumed(source_key,
                                          target_name=adapter.dense_delta_target_map[source_key])


def _fast4_mark_factor_keys_applied(adapter: Any, source_keys: set[str], *, label: str) -> None:
    by_key = {key: (family, index, module)
              for (family, index, module), pair in adapter.factor_index.items()
              for key in pair}
    if not source_keys.issubset(by_key):
        raise ValueError(f"{label} claims unknown FastH3 factor keys")
    pairs = {by_key[key] for key in source_keys}
    if sum(len(adapter.factor_index[pair]) for pair in pairs) != len(source_keys):
        raise ValueError(f"{label} factor ledger splits an A/B pair")
    for family, index, module in sorted(pairs):
        adapter.load_projection(family, int(index), module, device="cpu")
        adapter.mark_factor_applied(family, int(index), module)


def _validate_fast4_refiner_manifest(adapter: Any, refiner_record: dict[str, Any]) -> tuple[dict[str, Any], set[str], set[str]]:
    """Bind the pure-text refiner output to the FL2VA base and all 26 adapter tensors."""
    weights = refiner_record.get("weights", {})
    family = refiner_record.get("family", weights.get("family"))
    adapter_sha = weights.get("official_adapter_sha256", weights.get("adapter_sha256"))
    scale = weights.get("effective_scale", weights.get("strength"))
    if family != "FastH3Dense4_T2VA":
        raise ValueError("TokenRefiner manifest must identify the FastH3Dense4_T2VA family")
    if (adapter_sha != FAST4_ADAPTER_SHA256
            or weights.get("dit_sha256") != FAST4_Q4_BASE_SHA256
            or weights.get("rank") != 64 or scale != 1.0
            or weights.get("adapter_base_revision") != "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
            or weights.get("refiner_blocks") != 2
            or weights.get("token_refiner_factor_tensor_keys_consumed",
                           len(weights.get("consumed_factor_keys", ()))) != 24
            or weights.get("refiner_modules_per_block") != ["q", "k", "v", "out", "fc1", "fc2"]
            or refiner_record.get("finite") is not True
            or refiner_record.get("reference_count") != 0):
        raise ValueError("T2VA TokenRefiner manifest does not prove the matching rank-64, zero-reference adapter run")
    if refiner_record.get("quality_verified") is not False:
        raise ValueError("the T2VA refiner manifest must not claim end-to-end quality verification")
    delta_claims = weights.get("condition_projection_deltas_applied",
                               weights.get("dense_condition_deltas_applied",
                                           weights.get("consumed_diff_keys", [])))
    if set(delta_claims) != {"context_embedder.diff", "context_embedder.diff_b"}:
        raise ValueError("T2VA TokenRefiner must report both official context-embedder dense deltas")
    factor_keys = set(weights.get("token_refiner_consumed_factor_keys",
                                 weights.get("consumed_factor_keys", ())))
    expected_factors = partition_fast4_factor_sources(adapter.factor_index)["refiner"]
    if factor_keys != expected_factors or len(factor_keys) != 24:
        raise ValueError("T2VA TokenRefiner factor-key inventory differs from the adapter")
    context_keys = {
        key for key, target in adapter.dense_delta_target_map.items()
        if target in ("context_embedder.weight", "context_embedder.bias")
    }
    if len(context_keys) != 2 or {adapter.dense_delta_target_map[key] for key in context_keys} != {
            "context_embedder.weight", "context_embedder.bias"}:
        raise ValueError("adapter does not expose both expected context_embedder dense deltas")
    return weights, factor_keys, context_keys


def _load_t2v_reference_index(bundle: Path) -> list[dict[str, Any]]:
    """Read the bundle index and reject any IMAGE/CONDITION_VIDEO latent."""
    path = Path(bundle) / "ref-latents.json"
    if not path.is_file():
        raise FileNotFoundError(f"T2VA bundle requires an explicit empty ref-latents.json: {path}")
    record = json.loads(path.read_text())
    if record.get("references") != []:
        raise ValueError("FastH3 T2VA requires exactly zero reference images")
    return []


def _validate_fast4_bundle(input_bundle: Path, refiner_manifest_path: Path,
                           refined_context_path: Path) -> dict[str, Any]:
    """Validate the FL2VA/T2VA 1344x768 pure-text bundle and matching refiner."""
    bundle = Path(input_bundle)
    sampler = json.loads((bundle / "sampler-manifest.json").read_text())
    expected = {"schema": "H3_NATIVE_SHAPE_SPECIFIC_PHILOX_INPUT_V1", "seed": 42,
                "profile_id": "fasth3-t2v", "task_branch": "T2VA",
                "bundle_family": "T2VA", "reference_count": 0, "target_nfe": 4,
                "width": 1344, "height": 768, "frames": 124, "fps": 24,
                "latent_w": 84, "latent_h": 48, "latent_t": 37,
                "seed_semantics": "independent encoder-v3 PhiloxRNG seed-42 draw for 1344x768",
                "model_forward": False, "vae_forward": False}
    for key, value in expected.items():
        if sampler.get(key) != value:
            raise ValueError(f"FastH3 T2VA input {key}={sampler.get(key)!r}, expected {value!r}")
    validate_t2va_input_schedule_metadata(
        sampler.get("schedule") or {}, profile_id="fasth3-t2v",
        adapter_revision=FAST4_ADAPTER_REVISION)
    if (sampler.get("flow_shift") != 12.0 or sampler.get("audio_shift") != 3.0):
        raise ValueError("FastH3 T2VA top-level shifts differ from the checked schedule contract")
    refs = _load_t2v_reference_index(bundle)
    packed_path, model_path = bundle / "packed_input.bin", bundle / "model_input.bin"
    packed_sha, model_sha = _sha256_file(packed_path), _sha256_file(model_path)
    if (packed_sha != sampler.get("packed_input_sha256")
            or model_sha != sampler.get("model_input_sha256") or model_sha != packed_sha):
        raise ValueError("T2VA input must reuse the matching sigma-one seed-42 Philox state unchanged")
    tags_path = bundle / "text_tags.bin"
    tags_bytes = tags_path.stat().st_size
    if tags_bytes % 4:
        raise ValueError("FastH3 T2VA text tags must be int32-aligned")
    text_tokens = tags_bytes // 4
    refiner = json.loads(Path(refiner_manifest_path).read_text())
    _validate_fast4_refiner_manifest_from_record(refiner)
    input_record = refiner.get("input", refiner.get("input_condition", {}))
    input_aliases = {"condition_sha256": "sha256", "tags_sha256": "text_tags_sha256",
                     "ids_sha256": "token_ids_sha256", "qwen_positions_sha256": "positions_sha256"}
    for key, filename in (("condition_sha256", "context.bin"), ("tags_sha256", "text_tags.bin"),
                          ("ids_sha256", "encoder_token_ids.i32"),
                          ("qwen_positions_sha256", "encoder_qwen_positions.i32")):
        if input_record.get(key, input_record.get(input_aliases[key])) != _sha256_file(bundle / filename):
            raise ValueError(f"T2VA TokenRefiner is not linked to this request: {filename}")
    if int(input_record.get("tokens", -1)) != text_tokens:
        raise ValueError("T2VA TokenRefiner token count differs from the request")
    output = refiner.get("output_hidden", refiner.get("output_hidden_file", {}))
    refined_path = Path(refined_context_path)
    if (output.get("path") and Path(output["path"]).resolve() != refined_path.resolve()
            or output.get("shape") != [text_tokens, HIDDEN]
            or output.get("bytes") != text_tokens * HIDDEN * 4
            or output.get("dtype") != "float32-le"
            or output.get("sha256") != _sha256_file(refined_path)):
        raise ValueError("T2VA TokenRefiner output is not linked to the selected F32 context")
    refined_np = np.fromfile(refined_path, dtype="<f4")
    if refined_np.size != text_tokens * HIDDEN or not np.isfinite(refined_np).all():
        raise ValueError("T2VA refined context must be finite [text_tokens,5376] F32")
    return {"text_tokens": text_tokens, "condition_references": 0,
            "condition_tokens": 0, "condition_time_step": None,
            "reference_index_sha256": _sha256_file(bundle / "ref-latents.json"),
            "sampler_manifest_sha256": _sha256_file(bundle / "sampler-manifest.json"),
            "packed_input_sha256": packed_sha,
            "condition_sha256": _sha256_file(bundle / "context.bin"),
            "text_tags_sha256": _sha256_file(tags_path),
            "refiner_manifest_sha256": _sha256_file(Path(refiner_manifest_path)),
            "refined_context_sha256": _sha256_file(refined_path),
            "reference_latents_sha256": {}, "reference_sources": []}


def _validate_fast4_refiner_manifest_from_record(refiner_record: dict[str, Any]) -> None:
    """Validate the manifest's branch tag before tensor ownership is checked."""
    if (refiner_record.get("family") != "FastH3Dense4_T2VA"
            or refiner_record.get("reference_count") != 0
            or refiner_record.get("finite") is not True
            or refiner_record.get("quality_verified") is not False):
        raise ValueError("refiner manifest must bind finite, zero-reference FastH3Dense4_T2VA output")


def _implementation_sources() -> dict[str, dict[str, str]]:
    """Bind the executable Fast4 path and its preserved Q4/SM70 primitives."""
    paths = [
        Path(__file__).resolve(), CONTROL_ROOT / "ddr_available.py",
        Path(_BASE.__file__).resolve(), Path(_BASE._CORE.__file__).resolve(),
        RUNTIME / "h3_block0.py", RUNTIME / "h3_input_sequence.py",
        RUNTIME / "h3_sampler.py", RUNTIME / "h3_io_ops.py",
        BASE_DIAG / "ddr_residency_cpu.py",
        BASE_PROBE_DIR / "h3_8step_resident_sampler.py",
        BASE_PROBE_DIR / "h3_8step_final_layer_chunked.py",
        BRIDGE_DIR / "h3_8step_sampler_bridge.py",
        HERE / "h3_fast4_schedule.py", HERE / "h3_fast4_sampler_bridge.py",
        HERE / "h3_fast4_resident_sampler.py", HERE / "fast4_adapter.py",
        HERE / "fast4_prepared.py", HERE / "fast4_runtime_contract.py",
        HERE / "t2va_manifest_contract.py",
        HERE / "fold_fa1_support.py",
        HERE / "lora_fold_core.py", HERE / "asset_receipt.py",
        HERE / "h3_fold_fa1_ab_runtime.py", HERE / "fasth3_t2va_refiner.py",
        HERE / "fasth3_t2v_gpu5_once.py", HERE / "fasth3_t2v_service.py",
        HERE.parent / "prepare_t2va.py",
        HERE.parent / "audit/cpu_asset_gate_fl2va.py",
        HERE.parent / "audit/build_fl2va_range_fetch_plan.py",
        HERE.parent / "audit/full_fl2va_ranges.json",
        HERE.parent / "audit/fl2va_t2va_range_fetch_plan.json",
        HERE.parent / "fl2va-pruned-index.json",
        HERE.parent / "audit/prepare_fast4_tables.py",
    ]
    result: dict[str, dict[str, str]] = {}
    seen_paths: set[Path] = set()
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if path in seen_paths:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"implementation source missing at manifest time: {path}")
        if path.name in result:
            raise RuntimeError(f"duplicate implementation basename in manifest: {path}")
        seen_paths.add(path)
        result[path.name] = {"path": str(path), "sha256": _sha256_file(path)}
    return result

def _input_assembly_peak_bytes(sequence_tokens: int, video_tokens: int,
                               audio_tokens: int, video_values: int,
                               audio_values: int, packed_values: int) -> int:
    """Conservative peak for H3 input projection, assembled hidden, and RoPE."""
    f32 = 4
    video_patch_values = video_tokens * VIDEO_CHANNELS * PATCH[0] * PATCH[1] * PATCH[2]
    audio_patch_values = audio_tokens * AUDIO_CHANNELS
    video_emb = video_tokens * HIDDEN
    audio_emb = audio_tokens * HIDDEN
    assembled_hidden = sequence_tokens * HIDDEN
    positions = sequence_tokens * 3
    rope = 2 * 2 * (ROTARY_DIM // 2) * sequence_tokens
    latent_copies = video_values + audio_values
    sampler_state_copies = 2 * packed_values
    curve_and_modulation = 6 * 6 * HIDDEN + 2 * 8
    return int(f32 * (video_patch_values + audio_patch_values + video_emb + audio_emb +
                      assembled_hidden + positions + rope + latent_copies +
                      sampler_state_copies + curve_and_modulation))


def _load_runtime_inputs(base: Any, args: argparse.Namespace, device: torch.device,
                         adapter_loader: Any, preparation: Any, asset_preflight: dict[str, Any]
                         ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    provenance = _validate_fast4_bundle(args.input_bundle, args.refiner_manifest,
                                        args.refined_context)
    refiner_record = json.loads(args.refiner_manifest.read_text())
    refiner_weights, refiner_factors, refiner_deltas = _validate_fast4_refiner_manifest(
        adapter_loader, refiner_record)
    _fast4_mark_factor_keys_applied(adapter_loader, refiner_factors,
                                    label="FastH3 TokenRefiner")
    _fast4_mark_external_consumption(adapter_loader, refiner_deltas,
                                     label="FastH3 TokenRefiner")
    prepared_ledgers = _fast4_preparation_ledgers(adapter_loader, preparation)
    norm_targets = _fast4_main_norm_targets(adapter_loader)
    main_targets = set(_FAST4_TARGET_TO_INPUT) | set(norm_targets.values())
    if len(main_targets) != 27:
        raise AssertionError(f"FastH3 main runtime must own 27 exact dense deltas, got {len(main_targets)}")
    dense_owners = classify_fast4_delta_owners(adapter_loader.dense_delta_target_map)
    main_delta_keys = dense_owners["main"]
    if (main_delta_keys != {_target_source(adapter_loader, target) for target in main_targets}
            or refiner_deltas != dense_owners["refiner"]
            or prepared_ledgers["delta_keys"] != dense_owners["prepared"]):
        raise ValueError("Fast4 main/refiner/prepared dense-delta ledgers do not partition all 85 deltas")
    if not set(_FAST4_TARGET_TO_INPUT).issubset(adapter_loader.dense_delta_target_map.values()):
        raise ValueError("FastH3 adapter does not map all nine declared global/output dense deltas")
    _fast4_mark_factor_keys_applied(adapter_loader, prepared_ledgers["factor_keys"],
                                    label="prepared FastH3 AdaLN tables")
    _fast4_mark_external_consumption(adapter_loader, prepared_ledgers["delta_keys"],
                                     label="prepared FastH3 AdaLN tables")
    provenance["refined_context_refiner_family"] = refiner_record.get("family", refiner_weights.get("family"))
    provenance["official_adapter_scope"] = "T2VA only; Ref2VA IMAGE conditioning is unsupported"
    provenance["dense_delta_consumers"] = {
        "main_runtime": sorted(main_delta_keys),
        "token_refiner": sorted(refiner_deltas),
        "prepared_adaln": sorted(prepared_ledgers["delta_keys"]),
        "counts": {"main_runtime": len(main_delta_keys), "token_refiner": len(refiner_deltas),
                   "prepared_adaln": len(prepared_ledgers["delta_keys"]),
                   "total": len(adapter_loader.consumed_delta_map)},
    }
    provenance["factor_consumers"] = {
        "main_runtime_factor_pairs": 300, "token_refiner_factor_tensors": len(refiner_factors),
        "prepared_adaln_factor_tensors": len(prepared_ledgers["factor_keys"]),
    }
    refs = _load_t2v_reference_index(args.input_bundle)
    text_tokens = int(provenance["text_tokens"])
    cond_tokens = int(provenance["condition_tokens"])
    sampler = json.loads((args.input_bundle / "sampler-manifest.json").read_text())
    if int(sampler.get("seed", -1)) != 42:
        raise ValueError("resident sampler is pinned to real seed 42")
    latent_w, latent_h, latent_t = (int(sampler[k]) for k in ("latent_w", "latent_h", "latent_t"))
    if (latent_w, latent_h, latent_t, int(sampler["width"]), int(sampler["height"]),
            int(sampler["frames"])) != (84, 48, 37, 1344, 768, 124):
        raise ValueError("unexpected independent 1344x768 Philox input geometry")
    if sampler.get("seed_semantics") != "independent encoder-v3 PhiloxRNG seed-42 draw for 1344x768":
        raise ValueError("T2VA input must use the shape-specific seed42 Philox draw")
    if int(sampler["video_channels"]) != VIDEO_CHANNELS or int(sampler["audio_channels"]) != AUDIO_CHANNELS or int(sampler["audio_length"]) != AUDIO_LENGTH:
        raise ValueError("unexpected H3 video/audio channel or audio-length contract")

    refined_np = np.fromfile(args.refined_context, dtype="<f4")
    if refined_np.size != text_tokens * HIDDEN:
        raise ValueError(f"refined context must contain {text_tokens}x{HIDDEN} F32 values")
    context = torch.from_numpy(refined_np.copy()).reshape(1, text_tokens, HIDDEN).to(device=device)
    tags_np = np.fromfile(args.input_bundle / "text_tags.bin", dtype="<i4")
    if tags_np.size != text_tokens:
        raise ValueError("text tags count differs from the validated prompt length")
    text_tags = torch.from_numpy(tags_np.copy()).to(device=device)
    packed_np = np.fromfile(args.input_bundle / "packed_input.bin", dtype="<f4")
    packed_values = int(sampler["video_channels"]) * latent_w * latent_h * latent_t + AUDIO_CHANNELS * 2 * AUDIO_LENGTH
    packed_shape = (1, VIDEO_CHANNELS + 1, latent_t, latent_h, latent_w)
    expected_packed_values = math.prod(packed_shape)
    if packed_np.size != expected_packed_values or packed_values > packed_np.size:
        raise ValueError(f"packed initial state has {packed_np.size} values, expected {expected_packed_values}")
    packed_cpu = torch.from_numpy(packed_np.copy()).reshape(packed_shape)
    if not bool(torch.isfinite(packed_cpu).all()):
        raise FloatingPointError("initial packed sampler state is non-finite")

    ref_tensors: dict[str, torch.Tensor] = {}
    for index, item in enumerate(refs):
        values = VIDEO_CHANNELS * int(item["latent_h"]) * int(item["latent_w"])
        latent_np = np.fromfile(args.input_bundle / item["file"], dtype="<f4")
        if latent_np.size != values or not np.isfinite(latent_np).all():
            raise ValueError(f"reference latent {index} payload non-finite or wrong size")
        # Stored [w, h, t=1, c] GGML-contiguous; convert to torch [1,c,1,h,w].
        ggml = latent_np.reshape(int(item["latent_w"]), int(item["latent_h"]), 1, VIDEO_CHANNELS)
        torch_latent = torch.from_numpy(ggml.copy()).permute(3, 2, 1, 0).reshape(
            1, VIDEO_CHANNELS, 1, int(item["latent_h"]), int(item["latent_w"])).contiguous()
        ref_tensors[f"ref_latent_{index}_cpu"] = torch_latent

    source = {
        "sampler_manifest_sha256": _sha256_file(args.input_bundle / "sampler-manifest.json"),
        "packed_x_t_sha256": _sha256_file(args.input_bundle / "packed_input.bin"),
        "packed_input_sha256": _sha256_file(args.input_bundle / "packed_input.bin"),
        "condition_sha256": _sha256_file(args.input_bundle / "context.bin"),
        "text_tags_sha256": _sha256_file(args.input_bundle / "text_tags.bin"),
        "refiner_manifest_sha256": _sha256_file(args.refiner_manifest),
        "refined_context_sha256": _sha256_file(args.refined_context),
        "seed": 42,
        "resolution": [int(sampler["width"]), int(sampler["height"])],
        "frames": int(sampler["frames"]), "fps": int(sampler["fps"]),
        "original_capture_shifts": {"video": sampler.get("flow_shift"), "audio": sampler.get("audio_shift")},
        "refiner_comparison_scope": "TokenRefiner only; no 50-layer GGML hidden oracle",
        "refiner_provenance": provenance,
    }
    source_tensors = {
        "context": context, "text_tags": text_tags, "initial_sampler_state": packed_cpu,
        "inv_freq_cpu": _dense_tensor(base, "rope.inv_freq", "F32", (16,)).float(),
        "video_patch_weight_cpu": _dense_tensor(base, "video_patch_proj.weight", "F32", (HIDDEN, 96)).float(),
        "video_patch_bias_cpu": _dense_tensor(base, "video_patch_proj.bias", "F32", (HIDDEN,)).float(),
        "audio_patch_weight_cpu": _dense_tensor(base, "audio_patch_proj.weight", "F32", (HIDDEN, AUDIO_CHANNELS)).float(),
        "audio_patch_bias_cpu": _dense_tensor(base, "audio_patch_proj.bias", "F32", (HIDDEN,)).float(),
        "final_norm_cpu": _dense_tensor(base, "final_layer.norm.weight", "BF16", (HIDDEN,)).float(),
        "video_out_weight_cpu": _dense_tensor(base, "final_layer.video_out.weight", "F32", (VIDEO_CHANNELS * 4, HIDDEN)).float(),
        "video_out_bias_cpu": _dense_tensor(base, "final_layer.video_out.bias", "F32", (VIDEO_CHANNELS * 4,)).float(),
        "audio_out_weight_cpu": _dense_tensor(base, "final_layer.audio_out.weight", "F32", (AUDIO_CHANNELS, HIDDEN)).float(),
        "audio_out_bias_cpu": _dense_tensor(base, "final_layer.audio_out.bias", "F32", (AUDIO_CHANNELS,)).float(),
        **ref_tensors,
    }
    for target, tensor_name in _FAST4_TARGET_TO_INPUT.items():
        source_tensors[tensor_name] = _apply_fast4_delta(
            adapter_loader, target, source_tensors[tensor_name])
    final_ada_weight, final_ada_bias = preparation.final_ada(device="cpu")
    if (tuple(final_ada_weight.shape) != (2 * HIDDEN, 8)
            or tuple(final_ada_bias.shape) != (2 * HIDDEN,)
            or final_ada_weight.dtype != torch.float32 or final_ada_bias.dtype != torch.float32):
        raise ValueError("prepared FastH3 FinalLayer AdaLN must be F32 [10752,8]/[10752]")
    source_tensors["final_ada_weight_cpu"] = final_ada_weight.contiguous()
    source_tensors["final_ada_bias_cpu"] = final_ada_bias.contiguous()
    _assert_finite(*source_tensors.values(), label="source input/FinalLayer tensors")
    from fast4_runtime_contract import bind_runtime_consumption_ledgers
    bind_runtime_consumption_ledgers(source, provenance)
    source["runtime_small_tensors"] = {name: {"shape": list(t.shape), "dtype": str(t.dtype),
                                                "bytes": int(t.numel() * t.element_size())}
                                       for name, t in source_tensors.items()
                                       if name.endswith("_cpu")}
    source["t2va_reference_count"] = len(refs)
    source["t2va_condition_tokens"] = cond_tokens
    source["asset_preflight"] = asset_preflight
    source["refined_context_refiner_family"] = refiner_record["family"]
    source["prepared_fast4_manifest_sha256"] = _sha256_file(preparation.path / "manifest.json")
    source["text_tokens"] = text_tokens
    return source_tensors, source, sampler


def _validate_fast4_adapter_block(adapter_block: Any, index: int) -> int:
    specs = {"q": (HIDDEN, INNER), "k": (HIDDEN, INNER), "v": (HIDDEN, INNER),
             "out": (INNER, HIDDEN), "fc1": (HIDDEN, 2 * FFN), "fc2": (FFN, HIDDEN)}
    if int(adapter_block.index) != int(index):
        raise ValueError(f"FastH3 adapter returned layer {adapter_block.index}, expected {index}")
    total_bytes = 0
    for name, (in_width, out_width) in specs.items():
        projection = getattr(adapter_block, name)
        if (projection.family != "transformer" or int(projection.block_index) != int(index)
                or int(projection.rank) != 64 or float(projection.effective_scale) != 1.0
                or tuple(projection.down.shape) != (64, in_width)
                or tuple(projection.up.shape) != (out_width, 64)
                or projection.down.dtype != torch.bfloat16
                or projection.up.dtype != torch.bfloat16):
            raise ValueError(f"FastH3 layer {index} {name} factor metadata/shape/dtype mismatch")
        _assert_finite(projection.down, projection.up, label=f"FastH3 layer {index} {name} factors")
        total_bytes += int(projection.down.numel() + projection.up.numel()) * 2
    return total_bytes


def _validate_prepared_pair(weight: torch.Tensor, bias: torch.Tensor, *,
                            shape: tuple[int, int], label: str) -> None:
    if (tuple(weight.shape) != shape or tuple(bias.shape) != (shape[0],)
            or weight.dtype != torch.float32 or bias.dtype != torch.float32):
        raise ValueError(f"prepared {label} must be F32 {shape}/{(shape[0],)}")
    _assert_finite(weight, bias, label=f"prepared {label}")


def _split_fast4_latents(packed: torch.Tensor, *, video_values: int, audio_values: int,
                         video_shape: tuple[int, ...], audio_shape: tuple[int, ...]
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    flat = packed.reshape(-1)
    if flat.numel() < video_values + audio_values:
        raise ValueError("native Fast4 packed state is shorter than video/audio payload")
    video = flat[:video_values].reshape(video_shape)
    audio = flat[video_values:video_values + audio_values].reshape(audio_shape)
    return video, audio


def _run_gpu(args: argparse.Namespace) -> dict[str, Any]:
    if (os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != GPU5_UUID
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        raise RuntimeError("run only inside the parent physical-GPU5 UUID/PCI_BUS_ID guard")
    if _combo.ROUTE != "A":
        raise RuntimeError("FastH3 T2VA route must start from the neutral route A state")
    _combo.reset_trial_stats()
    _combo.set_route("B")
    if _combo.ROUTE != "B" or not _combo.FOLD_LORA or not _combo.USE_FA1:
        raise RuntimeError("Fast4 run requires the explicit route-B LoRA-fold + FA1 launcher")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    minimum_free = int(args.min_free_mib) * (1 << 20)
    reserve = int(args.resident_preflight_mib) * (1 << 20)
    if int(args.min_free_mib) < 256 or int(args.resident_preflight_mib) < 448:
        raise ValueError("retain the minimum 256MiB GPU floor and 448MiB preflight reserve")

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if Path(args.adapter_loader).resolve() != (HERE / "fast4_adapter.py").resolve():
        raise ValueError("Fast4 runtime only accepts its pinned candidate-local adapter loader")
    from fast4_adapter import Fast4LoraLoader
    from fast4_prepared import Fast4Preparation
    from asset_receipt import require_fast4_cpu_asset_receipt
    preparation_path = Path(args.fast4_prepared).expanduser().resolve()
    preparation_root = preparation_path.parent if preparation_path.name == "manifest.json" else preparation_path
    preparation = Fast4Preparation(preparation_root)
    if (args.adapter.stat().st_size != FAST4_ADAPTER_BYTES
            or preparation.manifest.get("adapter_sha256") != FAST4_ADAPTER_SHA256):
        raise ValueError("Fast4 adapter/prepared-table asset identity mismatch")
    adapter_loader = Fast4LoraLoader(args.adapter, verify_sha256=True, strength=1.0)
    if adapter_loader.sha256 != FAST4_ADAPTER_SHA256 or adapter_loader.effective_scale != 1.0:
        raise ValueError("official Fast4 adapter SHA/rank-64 scale-one contract did not pass")
    asset_preflight = require_fast4_cpu_asset_receipt(
        args.gguf, args.adapter, args.q4_map, adapter_loader=adapter_loader)
    ddr_before_mapping = _BASE._ddr_gate_snapshot()
    if ddr_before_mapping["available_bound_mib"] < MIN_DDR_BOUND_MIB:
        raise MemoryError("host physical DDR bound is below the original 8GiB floor")
    base = _BASE.load_base_gguf(args.gguf, args.q4_map)
    ddr_after_mapping = _BASE._ddr_gate_snapshot()
    if ddr_after_mapping["available_bound_mib"] < MIN_DDR_BOUND_MIB:
        raise MemoryError("host physical DDR bound fell below the original 8GiB floor after GGUF mapping")
    source_cpu, source_provenance, sampler = _load_runtime_inputs(
        base, args, device=torch.device("cpu"), adapter_loader=adapter_loader,
        preparation=preparation, asset_preflight=asset_preflight)
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one parent-selected visible GPU, got {torch.cuda.device_count()}")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False

    latent_w, latent_h, latent_t = (int(sampler[k]) for k in ("latent_w", "latent_h", "latent_t"))
    ref_count = int(source_provenance["t2va_reference_count"])
    cond_tokens = int(source_provenance["t2va_condition_tokens"])
    text_tokens = int(source_provenance["text_tokens"])
    video_values = VIDEO_CHANNELS * latent_t * latent_h * latent_w
    audio_values = AUDIO_CHANNELS * 2 * AUDIO_LENGTH
    sequence_tokens = text_tokens + cond_tokens + 2 * AUDIO_LENGTH + latent_t * (latent_h // 2) * (latent_w // 2)
    video_tokens = latent_t * (latent_h // 2) * (latent_w // 2) + cond_tokens
    audio_tokens = 2 * AUDIO_LENGTH
    input_assembly_peak = _input_assembly_peak_bytes(
        sequence_tokens, video_tokens, audio_tokens, video_values, audio_values,
        int(source_cpu["initial_sampler_state"].numel()))

    base_layers_cpu = []
    q4_bytes = base_small_bytes = 0
    norm_targets = _fast4_main_norm_targets(adapter_loader)
    for index in range(LAYERS):
        weights_cpu, views = _BASE.load_base_layer(base, index, device="cpu")
        norm1 = weights_cpu.norm1
        norm2 = weights_cpu.norm2
        if (index, "norm1") in norm_targets:
            norm1 = _apply_fast4_delta(adapter_loader, norm_targets[(index, "norm1")], norm1)
        if (index, "norm2") in norm_targets:
            norm2 = _apply_fast4_delta(adapter_loader, norm_targets[(index, "norm2")], norm2)
        ada_weight, ada_bias = preparation.layer_ada(index, device="cpu")
        _validate_prepared_pair(ada_weight, ada_bias, shape=(18 * HIDDEN, 8),
                                label=f"transformer block {index} AdaLN")
        weights_cpu = replace(weights_cpu, norm1=norm1, norm2=norm2,
                              adaln_weight_f32=ada_weight.contiguous(),
                              adaln_bias_f32=ada_bias.contiguous(),
                              adaln_diff_f32=torch.zeros((18 * HIDDEN, 8), dtype=torch.float32),
                              adaln_diff_b_f32=torch.zeros((18 * HIDDEN,), dtype=torch.float32))
        q4_bytes += sum(int(view.nbytes) for view in views.values())
        base_small_bytes += _BASE._small_bytes(weights_cpu)
        base_layers_cpu.append((weights_cpu, views))
    source_provenance["dense_delta_consumers"]["counts"].update(
        {"main_runtime": 27, "total": 85})
    if len(adapter_loader.consumed_delta_map) != 85:
        raise AssertionError("main norm/global, TokenRefiner, and prepared AdaLN deltas do not total 85")
    adapter_loader.assert_all_deltas_consumed()
    if q4_bytes != 10_838_016_000:
        raise ValueError(f"unexpected resident Q4 payload {q4_bytes}")
    adapter_bytes = fast4_main_adapter_bytes()
    if len(adapter_loader.consumed_delta_map) != 85:
        raise AssertionError("Fast4 exact-delta ledger did not consume all 85 published diffs")
    adapter_loader.assert_all_deltas_consumed()

    input_static_bytes = sum(int(t.numel() * t.element_size()) for t in source_cpu.values())
    sampler_euler_workspace = 256 * (1 << 20)
    input_assembly_peak += sampler_euler_workspace
    preflight_total = q4_bytes + adapter_bytes + base_small_bytes + input_static_bytes + input_assembly_peak
    free_before = _BASE._gpu_free(device)
    _BASE.require_preflight_bytes(free_before, preflight_total, reserve,
                                  "resident model plus worst-step input assembly")

    q4_storage = torch.empty((q4_bytes,), dtype=torch.uint8, device=device)
    _BASE.require_preflight_bytes(_BASE._gpu_free(device), adapter_bytes + base_small_bytes +
                                  input_static_bytes + input_assembly_peak, reserve,
                                  "adapter arena after resident Q4 arena")
    adapter_storage = torch.empty((adapter_bytes // 2,), dtype=torch.bfloat16, device=device)
    q4_views_gpu: dict[int, torch.Tensor] = {}
    resident_layers: list[dict[str, Any]] = []
    q4_arena_offsets: list[dict[str, int]] = []
    q4_offset = 0
    zero_ada_w = torch.zeros((18 * HIDDEN, 8), dtype=torch.float32, device=device)
    zero_ada_b = torch.zeros((18 * HIDDEN,), dtype=torch.float32, device=device)
    for index, (weights_cpu, views) in enumerate(base_layers_cpu):
        _BASE.require_preflight_bytes(_BASE._gpu_free(device), _BASE._small_bytes(weights_cpu),
                                      reserve, f"base-small tensor transfer layer {index}")
        descriptors, owner_tokens, layer_offsets = {}, {}, {}
        for name, view in views.items():
            source_owner_id = id(view.owner)
            token = owner_tokens.get(source_owner_id)
            if token is None:
                token = object()
                owner_tokens[source_owner_id] = token
            descriptor = _BASE.resident_q4_descriptor(view, owner_token=token)
            if descriptor.owner is view.owner:
                raise AssertionError(f"layer {index} {name} descriptor retains its source mmap owner")
            layer_offsets[name] = q4_offset
            raw = torch.from_numpy(np.frombuffer(view.raw, dtype=np.uint8).copy())
            count = int(view.nbytes)
            q4_storage[q4_offset:q4_offset + count].copy_(raw)
            q4_views_gpu[descriptor.owner_key] = q4_storage[q4_offset:q4_offset + count]
            descriptors[name] = descriptor
            q4_offset += count
            del raw
        qkv = descriptors["qkv"]
        qkv_parts = qkv.split_rows(3)
        if any(part.logical_shape_nk != (INNER, HIDDEN) or part.owner_key != qkv.owner_key
               for part in qkv_parts):
            raise AssertionError(f"layer {index} Q/K/V descriptors do not share shape/owner")
        qkv_ranges = [(layer_offsets["qkv"] + part.row_start * part.row_bytes,
                       layer_offsets["qkv"] + part.row_stop * part.row_bytes) for part in qkv_parts]
        if not (qkv_ranges[0][0] == layer_offsets["qkv"] and
                qkv_ranges[0][1] == qkv_ranges[1][0] and
                qkv_ranges[1][1] == qkv_ranges[2][0] and
                qkv_ranges[2][1] == layer_offsets["qkv"] + qkv.nbytes):
            raise AssertionError(f"layer {index} Q/K/V descriptor offsets overlap or gap")
        weights = replace(
            weights_cpu,
            norm1=weights_cpu.norm1.to(device), norm2=weights_cpu.norm2.to(device),
            norm_q=weights_cpu.norm_q.to(device), norm_k=weights_cpu.norm_k.to(device),
            adaln_weight_f32=weights_cpu.adaln_weight_f32.to(device),
            adaln_bias_f32=weights_cpu.adaln_bias_f32.to(device),
            adaln_diff_f32=zero_ada_w, adaln_diff_b_f32=zero_ada_b,
            qkv_q4=descriptors["qkv"], attn_out_q4=descriptors["attn_out"],
            fc1_q4=descriptors["fc1"], fc2_q4=descriptors["fc2"],
        )
        resident_layers.append({"index": index, "weights": weights,
                                "qkv_ranges": qkv_ranges, "adapter": None})
        q4_arena_offsets.append(layer_offsets)
        base_layers_cpu[index] = None
        del weights_cpu, views, view, descriptors, owner_tokens
    if q4_offset != q4_bytes:
        raise AssertionError("resident Q4 byte arena count mismatch")
    owner_keys = [getattr(layer["weights"], field).owner_key for layer in resident_layers
                  for field in ("qkv_q4", "attn_out_q4", "fc1_q4", "fc2_q4")]
    if len(owner_keys) != 200 or len(set(owner_keys)) != 200:
        raise AssertionError("resident Q4 owner keys must be unique across 200 matrices")

    # Prepared CPU tables already contain the fully merged rank-64 AdaLN
    # factors, exact bias/time deltas and eight one-hot schedule rows (seven official plus reference clean=.999). The
    # former Ref2V AdaLN cache/fallback path must not be used here.
    del weights
    ada_prepare = {"source": "Fast4Preparation CPU tables",
                   "manifest_sha256": source_provenance.get("prepared_fast4_manifest_sha256"),
                   "all_50_layer_pairs_loaded_from_cpu": True,
                   "final_layer_pair_loaded_from_cpu": True,
                   "time_rows": "seven FastH3 T2VA clean-time points plus unused optional .999 row, one-hot encoded",
                   "ada_factors_uploaded_to_gpu": False,
                   "old_ref2v_adaln_merge_path_used": False}

    adapter_loaded_bytes = adapter_offset = 0
    for index in range(LAYERS):
        adapter_cpu = adapter_loader.load_transformer_block(
            index, device="cpu", include_adaln=False)
        adapter_loaded_bytes += _validate_fast4_adapter_block(adapter_cpu, index)
        adapter_gpu, adapter_offset = _BASE.resident_adapter_view(adapter_cpu, adapter_storage, adapter_offset)
        resident_layers[index]["adapter"] = adapter_gpu
        del adapter_cpu
    if adapter_loaded_bytes != adapter_bytes or adapter_offset * 2 != adapter_bytes:
        raise AssertionError(f"resident Fast4 rank-64 main adapter bytes mismatch: {adapter_loaded_bytes}")
    if adapter_bytes != FAST4_MAIN_ADAPTER_BYTES:
        raise AssertionError("Fast4 six-branch BF16 factor arena must be exactly 665190400 bytes")
    torch.cuda.synchronize(device)
    free_after_resident = _BASE._guard_free(device, minimum_free, "all resident Q4/LoRA layers")

    # Transfer every non-Q4 input/output tensor used by the four-call runtime.
    cpu_to_gpu_names = ("context", "text_tags", "initial_sampler_state", "inv_freq_cpu",
                        "video_patch_weight_cpu", "video_patch_bias_cpu",
                        "audio_patch_weight_cpu", "audio_patch_bias_cpu",
                        "final_norm_cpu", "final_ada_weight_cpu", "final_ada_bias_cpu",
                        "video_out_weight_cpu", "video_out_bias_cpu",
                        "audio_out_weight_cpu", "audio_out_bias_cpu") + tuple(
                            f"ref_latent_{index}_cpu" for index in range(ref_count))
    input_gpu = {}
    for name in cpu_to_gpu_names:
        tensor = source_cpu[name]
        _BASE.require_preflight_bytes(_BASE._gpu_free(device),
                                      int(tensor.numel() * tensor.element_size()), reserve,
                                      f"sampler resident input tensor {name}")
        input_gpu[name.removesuffix("_cpu")] = tensor.to(device=device).contiguous()
    torch.cuda.synchronize(device)
    free_after_inputs = _BASE._guard_free(device, minimum_free,
                                           "resident inputs and FinalLayer weights")
    q4_file_sha_recomputed = False
    base.close()
    del base_layers_cpu, base, source_cpu
    gc.collect()
    ddr_after_mmap_close = _BASE._ddr_gate_snapshot()
    if ddr_after_mmap_close["available_bound_mib"] < MIN_DDR_BOUND_MIB:
        raise MemoryError("host DDR bound crossed the protected 8 GiB floor after resident upload")

    # Persistent per-request state. Only the mutable packed sampler state is
    # updated by Euler; no previous denoiser hidden is retained.
    current_state = input_gpu.pop("initial_sampler_state")
    refined_context = input_gpu["context"]
    text_tags = input_gpu["text_tags"]
    if ref_count != 0 or cond_tokens != 0:
        raise ValueError("FastH3 T2VA run requires an empty IMAGE reference list")
    initial_state_sha = source_provenance["packed_x_t_sha256"]
    if _tensor_sha256(current_state) != initial_state_sha:
        raise ValueError("resident initial sampler state differs from pinned seed-42 packed input")

    fa_paths = sorted(__import__("glob").glob(args.fa_extension_glob))
    if len(fa_paths) != 1:
        raise FileNotFoundError(f"expected exactly one H3 flash-attention extension, found {fa_paths}")
    fa = _BASE.load_module(Path(fa_paths[0]), "_h3_flashattn_C")
    # Load the pinned private FA1 extension under its candidate-local name.
    fa1_path = Path("/home/debian/research/h3-fold-fa1-20261030/candidate/fa1/_h3_flashattn_fa1_prefetch.cpython-311-powerpc64le-linux-gnu.so")
    fa1_sha = _sha256_file(fa1_path)
    if fa1_sha != _combo.FA1_SHA256_EXPECTED:
        raise RuntimeError(f"private fa1-prefetch extension hash mismatch: {fa1_path}")
    fa1 = _BASE.load_module(fa1_path, _combo.FA1_MODULE_NAME)
    _combo.bind_extensions(fa, fa1, str(fa1_path), fa1_sha)
    ggml_helper = _BASE.load_ggml_helper(args.ggml_helper)
    q4_type = gguf.GGMLQuantizationType.Q4_K
    direct_f16_path = Path("/home/debian/research/h3-fold-fa1-20261030/candidate/lib/libh3_q4k_direct_f16_sm70.so")
    direct_f16_sha = _sha256_file(direct_f16_path)
    if direct_f16_sha != "37c57b650864da185457a063cf3b6d4b096d36d0a6db7f9cc025289db9a5ddac":
        raise RuntimeError("private direct-Q4_K-FP16 library hash mismatch")
    direct_f16_lib = ctypes.CDLL(str(direct_f16_path))
    direct_f16_decode = direct_f16_lib.h3_q4k_direct_to_f16_async
    direct_f16_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                  ctypes.c_int64, ctypes.c_void_p]
    direct_f16_decode.restype = ctypes.c_int
    direct_decode_counts = {"calls": 0, "elements": 0, "rows": 0}
    q4_preflight_reclaims = []
    direct_q4_allocation_bytes = _QCACHE.direct_q4_allocation_bytes
    first_step_first_layer_checks: dict[tuple[int, int, int], dict[str, Any]] = {}
    active_call = {"step": None, "layer": None}
    weight_cache: dict[tuple[int, int, int], torch.Tensor] = {}
    weight_cache_names: dict[tuple[int, int, int], str] = {}
    ada_runtime_counts = {"curve_linear_calls": 0, "modulation_row_builds": 0,
                          "prepared_curve_rows": 0}
    minimum_seen = _BASE._guard_free(device, minimum_free, "resident Q4/LoRA/input arena")
    run_start = time.perf_counter()

    def q4_linear(x: Any, view: Any, name: str, contract: Any):
        nonlocal minimum_seen
        packed_full = q4_views_gpu.get(int(view.owner_key))
        if packed_full is None:
            raise KeyError(f"missing resident Q4 matrix for {name}")
        row_bytes = int(view.row_bytes)
        packed = packed_full[int(view.row_start) * row_bytes:int(view.row_stop) * row_bytes]
        rows, k = map(int, view.logical_shape_nk)
        key = (int(view.owner_key), int(view.row_start), int(view.row_stop))
        dense16 = weight_cache.get(key)
        if dense16 is None:
            # Direct decoder writes FP16, with no legacy FP32 staging tile.
            # Verification, folding and GEMM scratch have disjoint lifetimes.
            check_rows = min(64, rows) if (active_call["step"] == 1 and active_call["layer"] == 0
                                                  and key not in first_step_first_layer_checks) else 0
            needed = direct_q4_allocation_bytes(
                rows, k, int(x.shape[0]), _combo.fold_preflight_extra_bytes(name, rows, k), check_rows)
            free = _BASE._gpu_free(device)
            minimum_seen = min(minimum_seen, free)
            try:
                _BASE.require_preflight_bytes(free, needed, reserve,
                                              f"Q4 {name} direct decode/output allocation")
            except MemoryError:
                before = {"free": int(free), "allocated": int(torch.cuda.memory_allocated(device)),
                          "reserved": int(torch.cuda.memory_reserved(device))}
                torch.cuda.empty_cache()
                free = _BASE._gpu_free(device)
                after = {"free": int(free), "allocated": int(torch.cuda.memory_allocated(device)),
                         "reserved": int(torch.cuda.memory_reserved(device))}
                q4_preflight_reclaims.append({"name": name, "needed_bytes": int(needed),
                                              "reserve_bytes": int(reserve), "before": before, "after": after})
                _BASE.require_preflight_bytes(free, needed, reserve,
                                              f"Q4 {name} direct decode/output after unused-cache reclaim")
            dense16 = torch.empty((rows, k), dtype=torch.float16, device=device)
            stream = torch.cuda.current_stream(device).cuda_stream
            launch_status = direct_f16_decode(
                ctypes.c_void_p(packed.data_ptr()), ctypes.c_void_p(dense16.data_ptr()),
                ctypes.c_int64(rows), ctypes.c_int64(k), ctypes.c_void_p(stream))
            if launch_status:
                raise RuntimeError(f"direct Q4_K->FP16 CUDA launch failed: {launch_status} ({name})")
            direct_decode_counts["calls"] += 1
            direct_decode_counts["elements"] += rows * k
            direct_decode_counts["rows"] += rows
            if check_rows:
                row_bytes64 = check_rows * row_bytes
                q4_chunk = ggml_helper.GGMLTensor(
                    data=packed[:row_bytes64],
                    orig_shape=torch.Size((check_rows, k)),
                    gguf_type=q4_type, aligned=True,
                )
                expected32 = ggml_helper.dequantize_tensor(q4_chunk, dtype=torch.float32)
                expected16 = expected32.to(torch.float16)
                torch.cuda.synchronize(device)
                actual16 = dense16[:check_rows]
                if not torch.equal(actual16.view(torch.int16), expected16.view(torch.int16)):
                    difference = (actual16.float() - expected16.float()).abs()
                    raise ValueError(
                        f"direct Q4_K->FP16 mismatch at first-step first-layer view {name}: "
                        f"rows={check_rows}, K={k}, max_abs={float(difference.max())}")
                first_step_first_layer_checks[key] = {
                    "name": name, "owner_key": int(view.owner_key),
                    "row_range": [int(view.row_start), int(view.row_stop)],
                    "rows_compared": check_rows, "K": k,
                    "fp16_bitwise_equal": True,
                }
                del q4_chunk, expected32, expected16
            # Fold all six official rank-64 main branches into decoded FP16
            # rows before caching; the route-B launcher bypasses per-chunk LoRA.
            folded = _combo.fold_dense16_branches(
                dense16, name, int(view.row_start), int(view.row_stop))
            if folded is None:
                raise RuntimeError("Fast4 runtime requires the six-branch route-B fold")
            for branch in folded:
                module = _FAST4_BRANCH_TO_MODULE[branch]
                adapter_loader.mark_factor_applied("transformer", int(active_call["layer"]), module)
            weight_cache[key] = dense16
            weight_cache_names[key] = name
        else:
            needed = int(x.shape[0]) * rows * 4
            free = _BASE._gpu_free(device)
            minimum_seen = min(minimum_seen, free)
            _BASE.require_preflight_bytes(free, needed, reserve,
                                          f"cached Q4 {name} output allocation")
        output = torch.mm(x.to(torch.float16), dense16.T, out_dtype=torch.float32)
        free = _BASE._gpu_free(device)
        minimum_seen = min(minimum_seen, free)
        if minimum_seen < minimum_free:
            raise MemoryError("GPU free memory fell below the retained 256MiB floor")
        return output

    # Explicit private introspection hook; direct decode no longer captures
    # the obsolete decode_rows staging option in its closure.
    q4_linear.runtime_args = args

    def flash_attention(q: Any, k: Any, v: Any, **kwargs: Any):
        # Route A dispatches canon exactly as before; route B selects the
        # private fa1-prefetch extension (explicit fallback to canon if the
        # private .so failed to load). Both are timed with CUDA events.
        return _combo.dispatch_flash(fa, q, k, v, float(kwargs["softmax_scale"]),
                                     128, int(args.h3_query_tile))

    precision = sm70_fp16_tc_contract(torch)
    contexts = build_fast4_contexts()
    fast4_contract = build_fast4_contract()
    video_values = VIDEO_CHANNELS * latent_t * latent_h * latent_w
    audio_values = AUDIO_CHANNELS * 2 * AUDIO_LENGTH
    step_trace: list[dict[str, Any]] = []
    trace_path = args.output_dir / "step_trace.jsonl"
    args.output_dir.mkdir(parents=True)
    trace_file = trace_path.open("x", encoding="utf-8")

    def record_trace(row: dict[str, Any]) -> None:
        trace_file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        trace_file.flush()

    record_trace({"event": "run_start", "schema": FAST4_SCHEMA,
                  "seed": 42, "initial_state_sha256": initial_state_sha,
                  "input_provenance": source_provenance,
                  "t2va": {"mode": "T2VA", "reference_count": ref_count,
                           "condition_tokens": cond_tokens,
                           "sequence_tokens": int(sequence_tokens)},
                  "input_capture_target_nfe": sampler.get("target_nfe", sampler.get("input_capture_target_nfe")),
                  "runtime_denoiser_steps": 4,
                  "official_training_scope": "FastH3 Dense4 Preview v1 T2VA; no IMAGE references",
                  "q4_expected_sha256": _BASE.Q4_SHA256,
                  "q4_sha_recomputed": q4_file_sha_recomputed,
                  "adapter_sha256": FAST4_ADAPTER_SHA256,
                  "steps": len(contexts)})

    def model_call(raw_state: torch.Tensor, bridge_model_input: torch.Tensor,
                   context: Any) -> torch.Tensor:
        nonlocal minimum_seen
        step_start = time.perf_counter()
        active_call["step"] = int(context.step_index)
        ada_counts_before = dict(ada_runtime_counts)
        ddr_before_step = _BASE._ddr_gate_snapshot()
        if ddr_before_step["available_bound_mib"] < MIN_DDR_BOUND_MIB:
            raise MemoryError("host physical DDR bound below protected 8GiB floor")
        free = _BASE._gpu_free(device)
        minimum_seen = min(minimum_seen, free)
        _BASE.require_preflight_bytes(free, input_assembly_peak, reserve,
                                      f"step {context.step_index} fresh input projection/RoPE")
        # Rebuild from the raw new sampler state each call. The input builder
        # performs audio sigma_a/sigma_v scaling exactly once for patch projection.
        sequence = prepare_h3_unconditional_input(
            refined_context=refined_context,
            packed_input=raw_state,
            text_tags=text_tags,
            inv_freq=input_gpu["inv_freq"],
            video_patch_weight=input_gpu["video_patch_weight"],
            audio_patch_weight=input_gpu["audio_patch_weight"],
            video_patch_bias=input_gpu["video_patch_bias"],
            audio_patch_bias=input_gpu["audio_patch_bias"],
            latent_shape_wht=(latent_w, latent_h, latent_t),
            audio_length=AUDIO_LENGTH,
            video_t=float(context.h3_video_time),
            audio_t=float(context.h3_audio_time),
            video_channels=VIDEO_CHANNELS,
            audio_channels=AUDIO_CHANNELS,
            patch=PATCH,
        )
        if not math.isclose(sequence.audio_model_scale,
                            float(context.audio_preprojection_scale),
                            rel_tol=1e-14, abs_tol=1e-15):
            raise ValueError("H3 sequence audio scale differs from official step context")
        if sequence.timestep_values != sorted(set(sequence.timestep_values)):
            raise ValueError("sequence timestep rows are not in stable source order")
        curve_temb, curve_meta = preparation.curve_rows(
            sequence.timestep_values, device=device)
        ada_runtime_counts["prepared_curve_rows"] += len(sequence.timestep_values)
        row_ids = torch.arange(len(sequence.timestep_values) * 3, device=device, dtype=torch.long)
        modulation_segments = sequence.modulation_segments
        video_segment = dict(sequence.video_segment)
        audio_segment = dict(sequence.audio_segment)
        step_time_values = list(sequence.timestep_values)
        rope = sequence.rope_pe
        hidden = sequence.hidden.squeeze(0).contiguous()
        template = H3BlockInputs(hidden=None,
                                 modulation_rows=torch.empty((len(sequence.timestep_values) * 3, 6, HIDDEN),
                                                             dtype=torch.float32, device=device),
                                 modulation_row_ids=row_ids,
                                 modulation_segments=modulation_segments,
                                 ggml_rope_pe=rope)
        # Discard video/audio patch rows and their separate projected tensors;
        # only the current hidden and RoPE remain live during the transformer.
        del sequence, rope
        # 720p variant: release allocator-cached blocks before each step's
        # layer loop so the per-layer preflight sees true device free.
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        if not bool(torch.isfinite(hidden).all()):
            raise FloatingPointError(f"step {context.step_index} input hidden non-finite")

        layer_stats = []
        for index, layer in enumerate(resident_layers):
            active_call["layer"] = int(index)
            if index == 0:
                torch.cuda.empty_cache()
            free = _BASE._guard_free(device, minimum_free, f"step {context.step_index} layer {index} entry")
            global_kv_bytes = 2 * int(hidden.shape[0]) * INNER * 2
            chunk_workspace_bytes = int(args.chunk_tokens) * (2 * INNER + 2 * FFN + 4 * HIDDEN) * 4
            fused_qkv_extra_bytes = int(args.chunk_tokens) * (2 * INNER) * 4
            chunk_workspace_bytes += fused_qkv_extra_bytes
            _BASE.require_preflight_bytes(free, global_kv_bytes + chunk_workspace_bytes, reserve,
                                          f"step {context.step_index} layer {index} K/V+chunk workspace+fused-QKV peak")
            weights = layer["weights"]
            adapter = layer["adapter"]
            # Track the resident BF16 adapter for this layer unconditionally;
            # only route B consumes it (one-shot fold at decode time).
            _combo.bind_current_adapter(adapter)
            modulation_rows = F.linear(
                curve_temb, weights.adaln_weight_f32, weights.adaln_bias_f32
            ).reshape(-1, 6, HIDDEN)
            ada_runtime_counts["curve_linear_calls"] += 1
            ada_runtime_counts["modulation_row_builds"] += 1
            layer_inputs = replace(template, hidden=hidden, modulation_rows=modulation_rows)
            callback = lambda: _BASE.release_attention_projection_cache(
                weight_cache, weight_cache_names, torch.cuda.empty_cache)
            layer_start = time.perf_counter()
            hidden = forward_h3_block0(
                layer_inputs, weights, q4_linear, flash_attention,
                lora=None, precision=precision,
                attention_query_dtype=torch.float16,
                mlp_chunk_tokens=int(args.chunk_tokens),
                attn_chunk_tokens=int(args.chunk_tokens),
                attn_cache_layout="bthd",
                attn_inplace_residual=True,
                mlp_inplace_residual=True,
                pdmd2_lora=None,
                attention_complete_callback=callback,
            )
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - layer_start
            finite = bool(torch.isfinite(hidden).all())
            if not finite:
                raise FloatingPointError(f"non-finite hidden at step {context.step_index}, layer {index}")
            weight_cache.clear()
            weight_cache_names.clear()
            del layer_inputs, modulation_rows
            torch.cuda.empty_cache()
            free_after = _BASE._guard_free(device, minimum_free,
                                           f"step {context.step_index} after layer {index}")
            minimum_seen = min(minimum_seen, free_after)
            layer_stats.append({"layer": index, "seconds": elapsed, "finite": finite})

            if args.first_block_smoke_only and index == 0:
                applied_main_keys = {
                    factor_key
                    for (family, block, module), pair in adapter_loader.factor_index.items()
                    if family == "transformer" and int(block) == index
                    and module in set(_FAST4_BRANCH_TO_MODULE.values())
                    for factor_key in pair if factor_key in adapter_loader.applied_factor_keys
                }
                smoke = {"step": context.step_index, "layer": 0,
                         "hidden_shape": list(hidden.shape), "hidden_sha256": _tensor_sha256(hidden),
                         "hidden_finite": finite, "curve_rows": curve_meta,
                         "main_factor_tensor_keys_consumed": len(applied_main_keys),
                         "main_factor_pairs_consumed": len(applied_main_keys) // 2,
                         "fold_branch_counts": dict(_combo.FOLD_COUNTS)}
                record_trace({"event": "first_block_smoke_complete", **smoke,
                              "scope": "one real first transformer block; stopped before later layers, FinalLayer, and Euler"})
                raise _Fast4FirstBlockSmokeComplete(smoke)

        # FinalLayer uses the same prepared one-hot curve rows but only
        # shift/scale pairs; its exact pair is CPU-prepared as well.
        video_index = step_time_values.index(float(context.h3_video_time))
        audio_index = step_time_values.index(float(context.h3_audio_time))
        if (int(video_segment["modulation_row"]) != video_index or
                int(audio_segment["modulation_row"]) != audio_index):
            raise ValueError("FinalLayer source time rows differ from sequence modality time rows")
        vstart, vstop = int(video_segment["start"]), int(video_segment["end"])
        astart, astop = int(audio_segment["start"]), int(audio_segment["end"])
        final_mods = F.linear(curve_temb, input_gpu["final_ada_weight"],
                              input_gpu["final_ada_bias"]).reshape(-1, 2, HIDDEN)
        def final_preflight(allocation_bytes: int, phase: str) -> None:
            nonlocal minimum_seen
            available = _BASE._gpu_free(device)
            minimum_seen = min(minimum_seen, available)
            _BASE.require_preflight_bytes(available, allocation_bytes, reserve,
                                          f"step {context.step_index} {phase}")

        def final_chunk_guard(phase: str) -> None:
            nonlocal minimum_seen
            available = _BASE._guard_free(device, minimum_free,
                                          f"step {context.step_index} {phase}")
            minimum_seen = min(minimum_seen, available)

        video_head, audio_head, final_memory = final_layer_heads_chunked(
            hidden, video_span=(vstart, vstop), audio_span=(astart, astop),
            norm_weight=input_gpu["final_norm"],
            video_shift=final_mods[video_index, 0], video_scale=final_mods[video_index, 1],
            audio_shift=final_mods[audio_index, 0], audio_scale=final_mods[audio_index, 1],
            video_weight=input_gpu["video_out_weight"], video_bias=input_gpu["video_out_bias"],
            audio_weight=input_gpu["audio_out_weight"], audio_bias=input_gpu["audio_out_bias"],
            chunk_tokens=int(args.chunk_tokens), preflight=final_preflight,
            post_chunk_guard=final_chunk_guard, eps=1e-5,
        )
        del final_mods
        packed_final_values = int(raw_state.numel())
        final_velocity_bytes = (video_values + audio_values + packed_final_values) * 4
        _BASE.require_preflight_bytes(_BASE._gpu_free(device), final_velocity_bytes, reserve,
                                      f"step {context.step_index} final velocity packing")
        video_velocity = final_video_velocity(video_head,
                                              (1, VIDEO_CHANNELS, latent_t, latent_h, latent_w), PATCH)
        audio_velocity_raw = -unpack_audio_rows(audio_head, channels=AUDIO_CHANNELS,
                                                length=AUDIO_LENGTH)
        packed_velocity = merge_video_audio_velocities(video_velocity, audio_velocity_raw)
        torch.cuda.synchronize(device)
        if tuple(packed_velocity.shape) != tuple(raw_state.shape) or not bool(torch.isfinite(packed_velocity).all()):
            raise FloatingPointError(f"step {context.step_index} FinalLayer output invalid")
        del video_head, audio_head, video_velocity, audio_velocity_raw
        elapsed_step = time.perf_counter() - step_start
        row = {"event": "denoiser_call_complete", "step": context.step_index,
               "step_index": context.step_index, "timestep": context.timestep, "q": context.q,
               "sigma_video": context.sigma_video, "sigma_audio": context.sigma_audio,
               "video_t": context.h3_video_time, "audio_t": context.h3_audio_time,
               "video_clean_time": context.video_clean_time,
               "audio_clean_time": context.audio_clean_time,
               "audio_preprojection_scale": context.audio_preprojection_scale,
               "audio_carrier_scale": context.audio_carrier_scale,
               "audio_state_semantics": "temporary adapter carrier U; independent native audio Y is the bridge state",
               "seconds": elapsed_step,
               "adapter_audio_carrier_u_sha256": _tensor_sha256(raw_state),
               "native_video_audio_model_input_xy_sha256": _tensor_sha256(bridge_model_input),
               "raw_velocity_sha256": _tensor_sha256(packed_velocity),
               "tokens": int(hidden.shape[0]), "layers": len(layer_stats),
               "all_layers_finite": all(item["finite"] for item in layer_stats),
               "curve_rows": curve_meta,
               "final_layer_chunking": final_memory,
               "layer_seconds_sum": sum(item["seconds"] for item in layer_stats),
               "prepared_adaln_counts_this_step": {
                   key: value - ada_counts_before[key]
                   for key, value in ada_runtime_counts.items()
               },
               "minimum_free_bytes_observed": minimum_seen,
               "host_ddr_bound_before_step_mib": ddr_before_step["available_bound_mib"]}
        step_trace.append(row)
        record_trace(row)
        return packed_velocity

    step_trace: list[dict[str, Any]] = []
    state_trace: list[dict[str, Any]] = []
    # The step callback commits/reclaims only after the fresh independent
    # video/audio Euler state has passed its finite and DDR gates.
    def step_callback(context: Any, state_after: torch.Tensor) -> None:
        if not bool(torch.isfinite(state_after).all()):
            raise FloatingPointError(f"non-finite packed state after Euler step {context.step_index}")
        record = {"event": "euler_update_complete", "step": context.step_index,
                  "sigma_video": context.sigma_video,
                  "sigma_video_next": contexts[context.step_index].sigma_video
                      if context.step_index < len(contexts) else 0.0,
                  "audio_state_independent": True,
                  "terminal_audio_rescaling_count": 0,
                  "state_after_euler_sha256": _tensor_sha256(state_after),
                  "finite": True}
        ddr_after_step = _BASE._ddr_gate_snapshot()
        if ddr_after_step["available_bound_mib"] < MIN_DDR_BOUND_MIB:
            raise MemoryError("host physical DDR bound below protected 8GiB floor after Euler step")
        record["host_ddr_bound_after_euler_mib"] = ddr_after_step["available_bound_mib"]
        state_trace.append(record)
        record_trace(record)
        # The previous denoiser call has returned. Reclaim unreachable
        # Python reference cycles before measuring the next step;
        # live model weights, current Euler state and refs stay rooted.
        torch.cuda.synchronize(device)
        before = {"free": int(torch.cuda.mem_get_info(device)[0]),
                  "allocated": int(torch.cuda.memory_allocated(device)),
                  "reserved": int(torch.cuda.memory_reserved(device))}
        collected = gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        after = {"free": int(torch.cuda.mem_get_info(device)[0]),
                 "allocated": int(torch.cuda.memory_allocated(device)),
                 "reserved": int(torch.cuda.memory_reserved(device))}
        record_trace({"event": "step_boundary_reclaim", "step": context.step_index,
                      "gc_collected_objects": collected, "before": before, "after": after})

    # The resident Fast4 sampler commits native independent video/audio state
    # only after the current call has returned and its Euler update is finite.
    try:
        result = run_resident_h3_fast4(
            model_call, current_state,
            video_values=video_values, audio_values=audio_values,
            video_channels=VIDEO_CHANNELS,
            step_callback=step_callback,
        )
        expected_fold_counts = {name: 4 * LAYERS for name in _FAST4_BRANCH_TO_MODULE}
        if _combo.ROUTE != "B" or _combo.FOLD_COUNTS != expected_fold_counts:
            raise AssertionError(f"Fast4 full run must fold each of six branches exactly 200 times: {_combo.FOLD_COUNTS}")
        final_packed = result.packed_final_latent
        video_latent, audio_latent = _split_fast4_latents(
            final_packed, video_values=video_values, audio_values=audio_values,
            video_shape=(1, VIDEO_CHANNELS, latent_t, latent_h, latent_w),
            audio_shape=(1, AUDIO_CHANNELS, 2, AUDIO_LENGTH),
        )
        adapter_loader.assert_all_factors_applied()
        if len(adapter_loader.applied_factor_keys) != 724:
            raise AssertionError("Fast4 full sampler did not apply all 724 published factor tensors")
        if not (bool(torch.isfinite(video_latent).all()) and bool(torch.isfinite(audio_latent).all())):
            raise FloatingPointError("final video/audio latent contains non-finite values")
        video_info = _BASE._write_f32(args.output_dir / "video_latent.f32", video_latent)
        audio_info = _BASE._write_f32(args.output_dir / "audio_latent.f32", audio_latent)
        packed_info = _BASE._write_f32(args.output_dir / "packed_final_latent.f32", final_packed)
        trace_file.close()
        trace_sha = _sha256_file(trace_path)
        final_gate = _BASE._ddr_gate_snapshot()
        from t2va_manifest_contract import build_dynamic_fields
        dynamic_fields = build_dynamic_fields(
            sampler, base_path=str(args.gguf), base_sha256=_BASE.Q4_SHA256,
            lora_path=str(args.adapter), lora_sha256=adapter_loader.sha256)
        manifest = {
            "schema": FAST4_SCHEMA,
            "status": FAST4_STATUS,
            "scope": "four-call FastH3 Dense4 FL2VA/T2VA pure-text candidate; quality unverified; no VAE/video decode",
            "official_scope": "T2VA only; zero reference images",
            "quality_supported": False,
            "quality_verified": False,
            "implementation": _implementation_sources(),
            "schedule": {**fast4_contract,
                         "name": fast4_contract["schema"],
                         "contexts": [{"step": c.step_index, "step_index": c.step_index,
                                       "timestep": c.timestep, "q": c.q,
                                       "sigma_video": c.sigma_video,
                                       "sigma_audio": c.sigma_audio, "video_t": c.h3_video_time,
                                       "audio_t": c.h3_audio_time,
                                       "video_clean_time": c.video_clean_time,
                                       "audio_clean_time": c.audio_clean_time,
                                       "audio_preprojection_scale": c.audio_preprojection_scale,
                                       "audio_carrier_scale": c.audio_carrier_scale}
                                      for c in result.contexts],
                         "video_sigma_boundaries": list(result.video_sigma_boundaries),
                         "audio_sigma_boundaries": list(result.audio_sigma_boundaries),
                         "audio_carrier_roundtrip": result.audio_roundtrip,
                         "local_packed_audio_bridge": {
                             **fast4_contract["ref2va_packed_audio_bridge"],
                             "audio_state": "native independent Y",
                             "model_input_carrier": "U=Y/(sigma_audio/sigma_video), reconstructed once by the existing H3 builder",
                             "scope": "local compatibility implementation; native FastVideo parity not yet validated",
                             "terminal_audio_rescale": 0.0,
                             "terminal_audio_rescale_applied": False,
                         },
                         "audio_state_semantics": "independent native Y across audio sigma schedule; temporary U=Y/(sigma_a/sigma_v) is input-builder compatibility only",
                         "terminal_audio_rescaling_count": 0,
                         "official_t2va_adapter_scope": True,
                         "local_t2va_quality_verified": False,
                         "model_calls": result.model_calls},
            "source": {**source_provenance,
                       "seed_semantics": "independent encoder-v3 PhiloxRNG seed-42 draw for 1344x768",
                       "input_capture_target_nfe": sampler.get("target_nfe", sampler.get("input_capture_target_nfe")),
                       "runtime_model_calls": 4,
                       "input_capture_reused_without_recapture": True,
                       "native_target_resolution": [1344, 768],
                       "input_noise_is_shape_specific": True,
                       "independent_1344x768_philox_seed42": True,
                       "downstream_crop_applied": False},
            "generation_parameters": dynamic_fields["generation_parameters"],
            "t2va": {"mode": "text-to-video-audio with empty IMAGE reference list",
                    "officially_supported": True,
                    "quality_evidence_scope": "candidate; end-to-end quality remains unverified",
                    "reference_count": ref_count,
                    "condition_tokens": cond_tokens,
                    "reference_latents_sha256": {},
                    "sequence_tokens": int(sequence_tokens),
                    "text_tokens": int(source_provenance["text_tokens"])},
            "i2v": dynamic_fields["i2v"],
            "weights": {"q4_base_path": str(args.gguf), "q4_base_bytes": int(args.gguf.stat().st_size),
                        "q4_base_expected_sha256": _BASE.Q4_SHA256, "q4_base_sha_recomputed": False,
                        "q4_map_sha256": _sha256_file(args.q4_map),
                        "adapter_path": str(args.adapter), "adapter_sha256": adapter_loader.sha256,
                        **dynamic_fields["weights_profile_fields"],
                        "adapter_rank": 64, "rank": 64,
                        "adapter_scale": 1.0, "effective_scale": 1.0,
                        "adapter_sha256_verified_by_loader": adapter_loader.sha256_verified,
                        "adapter_base_revision": adapter_loader.base_model_revision,
                        "adapter_finetuned_model": adapter_loader.finetuned_model,
                        "adapter_finetuned_revision": adapter_loader.finetuned_revision,
                        "adapter_training_recipe": "official FastVideo FastH3 Dense4 Preview v1; T2VA only",
                        "factor_ledger": {"total_factor_tensors": 724,
                                          "main_six_branch_factor_tensors": 600,
                                          "prepared_adaln_factor_tensors": 100,
                                          "token_refiner_factor_tensors": 24,
                                          "applied_factor_tensors": len(adapter_loader.applied_factor_keys),
                                          "pending_factor_keys": len(adapter_loader.pending_factor_keys)},
                        "dense_delta_ledger": source_provenance["dense_delta_consumers"],
                        "main_transformer_layers": LAYERS,
                        "resident_q4_bytes": q4_bytes, "resident_main_lora_bytes": adapter_bytes,
                        "main_fold_branch_counts": dict(_combo.FOLD_COUNTS),
                        "resident_small_tensor_bytes": base_small_bytes + input_static_bytes,
                        "owner_key_count": len(owner_keys), "owner_keys_unique": True,
                        "final_layer_lora_loaded": False,
                        "q4_decoder": {"path": "direct resident Q4_K to FP16 CUDA; separate torch.mm",
                                       "library": str(direct_f16_path),
                                       "library_sha256": direct_f16_sha,
                                       "decode_calls": direct_decode_counts["calls"],
                                       "decoded_rows": direct_decode_counts["rows"],
                                       "decoded_elements": direct_decode_counts["elements"],
                                       "allocation_contract": "FP16 persistent dense + max(verification, fold, FP16 input + FP32 output), no FP32 decode stage",
                                       "preflight_reclaims": q4_preflight_reclaims,
                                       "first_step_first_layer_small_row_checks": list(first_step_first_layer_checks.values()),
                                       "first_step_first_layer_checks_all_bitwise_equal": bool(first_step_first_layer_checks) and all(v["fp16_bitwise_equal"] for v in first_step_first_layer_checks.values()),
                                       "activations_quantized": False,
                                       "dequant_gemm_fused": False}},
            "effective_adaln": {
                "preparation": ada_prepare,
                "runtime_counts": ada_runtime_counts,
                "prepared_effective_layer_pairs_used": LAYERS,
                "prepared_effective_final_layer_pair_used": True,
                "seven_official_times_encoded_one_hot": True,
                "prepared_adaln_factor_tensors_uploaded_to_gpu": False,
                "token_refiner_factor_tensors_uploaded_to_gpu": False,
                "cpu_only_ada_factors_and_dense_delta_tables": True,
                "old_base_adaln_and_low_rank_path_used": False,
            },
            "execution": {"seconds": time.perf_counter() - run_start,
                          "step_trace": str(trace_path), "step_trace_sha256": trace_sha,
                          "step_trace_bytes": trace_path.stat().st_size,
                          "steps": step_trace, "euler_updates": state_trace,
                          "chunk_tokens": int(args.chunk_tokens), "decode_rows": int(args.decode_rows),
                          "query_tile": int(args.h3_query_tile), "attention_cache_layout": "bthd",
                          "q4_weights_remain_packed_in_resident_arena": True,
                          "adapter_remains_resident_across_all_steps": True,
                          "fresh_patch_embedding_rope_adaln_each_step": True,
                          "runtime_model_evaluations": 4,
                          "input_noise_capture_target_nfe": sampler.get("target_nfe", sampler.get("input_capture_target_nfe")),
                          "previous_hidden_reused": False,
                          "audio_model_input_built_once_from_raw_carrier_per_call": True,
                          "bridge_audio_scaled_copy_used_only_for_carrier_conversion": True,
                          "fa1_calls": dict(_combo.FA_CALLS),
                          "fa1_fallback_calls": int(_combo.FA_FALLBACKS["count"]),
                          "native_audio_state_independent": True,
                          "terminal_audio_process_latent_out_count": 0,
                          "terminal_audio_rescaling_count": 0,
                          "terminal_audio_scaling": "none; bridge returns native independently scheduled audio Y",
                          "route_b_evidence_path": str(args.output_dir / "route-b.json"),
                          "min_free_gpu_bytes_observed": minimum_seen},
            "memory": {"gpu_free_before_bytes": free_before,
                       "gpu_free_after_resident_bytes": free_after_resident,
                       "gpu_free_after_static_inputs_bytes": free_after_inputs,
                       "gpu_minimum_free_bytes": minimum_seen,
                       "gpu_free_after_sampler_bytes": _BASE._gpu_free(device),
                       "resident_preflight_mib": int(args.resident_preflight_mib),
                       "gpu_min_free_mib": int(args.min_free_mib),
                       "input_assembly_peak_estimate_bytes": input_assembly_peak,
                       "host_ddr_before_mapping": ddr_before_mapping,
                       "host_ddr_after_mapping": ddr_after_mapping,
                       "host_ddr_after_q4_mmap_close": ddr_after_mmap_close,
                       "host_ddr_after_sampler": final_gate,
                       "host_ddr_floor_mib": MIN_DDR_BOUND_MIB},
            "outputs": {"video_latent": video_info, "audio_latent": audio_info,
                        "packed_final_latent": packed_info},
            "verification": {"gpu_execution": True, "four_model_calls": result.model_calls == 4,
                             "all_50_layers_per_step": all(row["layers"] == LAYERS for row in step_trace),
                             "step_states_finite": all(row["finite"] for row in state_trace),
                             "all_fast4_adapter_factors_applied": not adapter_loader.pending_factor_keys,
                             "all_fast4_adapter_deltas_consumed": not adapter_loader.pending_dense_delta_keys,
                             "full_4step_GGML_oracle_available": False,
                             "decoded_video_quality": False, "audio_quality": False,
                          "official_t2va_scope": True,
                          "t2va_quality_verified": False,
                             "vae_executed": False, "240_second_target_verified": False},
        }
        from t2va_manifest_contract import validate_post_manifest
        validate_post_manifest(manifest)
        manifest_path = args.output_dir / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        route_record = {
            "schema": "fasth3-t2va-route-b-evidence-v1",
            "profile": "fasth3-t2v",
            "gpu_uuid": GPU5_UUID,
            "route": _combo.ROUTE,
            "fa1_available": _combo.FA1_MODULE is not None,
            "fa_calls": dict(_combo.FA_CALLS),
            "fa_fallback_calls": dict(_combo.FA_FALLBACKS),
            "fold_branch_counts": dict(_combo.FOLD_COUNTS),
            "expected_fold_branch_counts": {name: 4 * LAYERS for name in _FAST4_BRANCH_TO_MODULE},
            "all_factor_tensors_applied": len(adapter_loader.applied_factor_keys) == 724,
            "all_dense_deltas_consumed": len(adapter_loader.consumed_delta_map) == 85,
            "pdmd2_lora_argument": None,
            "quality_verified": False,
        }
        with (args.output_dir / "route-b.json").open("x", encoding="utf-8") as stream:
            json.dump(route_record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        _combo.bind_current_adapter(None)
        _combo.set_route("A")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path),
                          "video_latent": video_info, "audio_latent": audio_info,
                          "seconds": manifest["execution"]["seconds"]}, indent=2), flush=True)
        return manifest
    except _Fast4FirstBlockSmokeComplete as smoke:
        if not trace_file.closed:
            trace_file.close()
        smoke_manifest = {
            "schema": FAST4_SCHEMA,
            "status": "FAST4_FIRST_BLOCK_SMOKE_COMPLETE_STOPPED",
            "scope": "one real first transformer block on FastH3 rank-64 folds; stopped before later layers, FinalLayer, Euler, and quality evaluation",
            "official_scope": "T2VA only; zero references",
            "first_block": smoke.evidence,
            "model_calls_started": 1,
            "transformer_layers_completed": 1,
            "steps_completed": 0,
            "euler_updates_completed": 0,
            "pending_factor_keys": len(adapter_loader.pending_factor_keys),
            "factor_keys_applied_so_far": len(adapter_loader.applied_factor_keys),
            "dense_deltas_consumed": len(adapter_loader.consumed_delta_map),
            "adapter_sha256": adapter_loader.sha256,
            "quality_verified": False,
            "output_latents_written": False,
        }
        manifest_path = args.output_dir / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(smoke_manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"status": smoke_manifest["status"], "manifest": str(manifest_path)}, indent=2), flush=True)
        return smoke_manifest
    except Exception as exc:
        if not trace_file.closed:
            trace_file.close()
        partial = {"schema": FAST4_SCHEMA,
                   "status": "FAILED_PARTIAL_QUALITY_UNVERIFIED",
                   "error": f"{type(exc).__name__}: {exc}",
                   "source": source_provenance,
                   "effective_adaln": {"preparation": ada_prepare,
                                       "runtime_counts": ada_runtime_counts},
                   "step_trace": str(trace_path),
                   "step_trace_sha256": _sha256_file(trace_path) if trace_path.exists() else None,
                   "steps_completed": len(step_trace),
                   "euler_updates_completed": len(state_trace),
                   "host_ddr_final": _BASE._ddr_gate_snapshot(),
                   "gpu_free_final_bytes": _BASE._gpu_free(device)}
        partial_path = args.output_dir / "manifest.partial.json"
        if not partial_path.exists():
            partial_path.write_text(json.dumps(partial, indent=2, allow_nan=False) + "\n")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--refined-context", type=Path, default=DEFAULT_REFINED)
    parser.add_argument("--refiner-manifest", type=Path, default=DEFAULT_REFINER_MANIFEST)
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--q4-map", type=Path, default=DEFAULT_Q4_MAP)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--adapter-loader", type=Path, default=DEFAULT_ADAPTER_LOADER)
    parser.add_argument("--fast4-prepared", type=Path, default=DEFAULT_FAST4_PREPARED,
                        help="required CPU-prepared Fast4 manifest or its prepared-table directory")
    parser.add_argument("--first-block-smoke-only", action="store_true",
                        help="run one real first transformer block then write scope-limited evidence and stop")
    parser.add_argument("--ggml-helper", type=Path, default=DEFAULT_GGML_HELPER)
    parser.add_argument("--fa-extension-glob", default=DEFAULT_FA_GLOB)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--decode-rows", type=int, default=1024)
    parser.add_argument("--h3-query-tile", type=int, choices=(64, 128), default=128)
    parser.add_argument("--resident-preflight-mib", type=int, default=512)
    parser.add_argument("--min-free-mib", type=int, default=256)
    args = parser.parse_args()
    if not args.fast4_prepared.exists():
        raise FileNotFoundError(f"Fast4 CPU preparation manifest/directory is required: {args.fast4_prepared}")
    if args.chunk_tokens <= 0 or args.decode_rows <= 0:
        raise ValueError("chunk-token and decode-row sizes must be positive")
    _run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

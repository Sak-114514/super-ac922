#!/usr/bin/env python3
"""Serial resident worker for Larry ClipProj and TokenRefiner preparation.

The MLP head is loaded once at boot. Refiner bases are loaded lazily into
separate Ref2VA and FL2VA states; each state owns its adapter objects, Q4
binding, legacy refiner module, and canonical finalizer module.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import errno
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any, Callable

import numpy as np


LARRY_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
LARRY_BYTES = 779_849_816
REF2VA_SHA256 = "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"
FL2VA_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
EXPECTED_FOLD_CORE_SHA256 = "49385f7941e64bbdb587387d7aa289f1740ff82a3d72388b4837e71e82ca6568"
EXPECTED_Q4_MAP_SHA256 = "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a"

FLEET_ROOT = Path("/home/debian/research/h3-fleet-20261102")
RUNTIME_ROOT = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
Q4_PREP_ROOT = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep")
PROJECTOR_ROOT = Path("/home/debian/research/h3-ref2va-720-4b-20261031")


@dataclass(frozen=True)
class ProfileBinding:
    profile_id: str
    key: str
    base_family: str
    base_sha256: str
    gguf: Path
    q4_map: Path


@dataclass(frozen=True)
class WorkerSettings:
    service_root: Path | None = None
    legacy_root: Path = FLEET_ROOT
    project_root: Path = FLEET_ROOT / "larry-native"
    runtime_root: Path = RUNTIME_ROOT
    ggml_helper: Path = Q4_PREP_ROOT / "lightx2v_ggml_tensor_reference.py"
    old_refiner_api: Path = RUNTIME_ROOT / "diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py"
    prepare_inputs: Path = FLEET_ROOT / "larry-native/prepare_inputs.py"
    adapter: Path = FLEET_ROOT / "larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors"
    asset_receipt: Path = FLEET_ROOT / "larry-assets/ASSET_RECEIPT.json"
    fold_core: Path = FLEET_ROOT / "fasth3/candidate/runtime/lora_fold_core.py"
    flash_extension_glob: str = "/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so"
    flash_extension_sha256: str = ""
    mlp_module: Path = PROJECTOR_ROOT / "encoder/apply_v31_mlp.py"
    mlp_head: Path = PROJECTOR_ROOT / "encoder/weights/mmh3-4b-ClipProj-v3.1-mlp.safetensors"
    ref2va_gguf: Path = Path("/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf")
    ref2va_q4_map: Path = Q4_PREP_ROOT / "gguf-map-v2-qtype-aware.json"
    fl2va_gguf: Path = FLEET_ROOT / "fasth3/assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf"
    fl2va_q4_map: Path = FLEET_ROOT / "fasth3/candidate/audit/fl2va-gguf-map-qtype-aware.json"
    min_free_mib: int = 256
    profile_overrides: dict[str, ProfileBinding] = field(default_factory=dict)
    warm_profiles: tuple[str, ...] = ()

    def profiles(self) -> dict[str, ProfileBinding]:
        if self.profile_overrides:
            return dict(self.profile_overrides)
        return {
            "larry-ref544": ProfileBinding(
                "larry-ref544", "ref2va", "Ref2VA", REF2VA_SHA256,
                self.ref2va_gguf, self.ref2va_q4_map),
            "larry-ref768": ProfileBinding(
                "larry-ref768", "ref2va", "Ref2VA", REF2VA_SHA256,
                self.ref2va_gguf, self.ref2va_q4_map),
            "larry-t2v544": ProfileBinding(
                "larry-t2v544", "fl2va", "FL2VA", FL2VA_SHA256,
                self.fl2va_gguf, self.fl2va_q4_map),
            "larry-t2v768": ProfileBinding(
                "larry-t2v768", "fl2va", "FL2VA", FL2VA_SHA256,
                self.fl2va_gguf, self.fl2va_q4_map),
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_ggml_helper(path: Path) -> ModuleType:
    try:
        import loguru  # noqa: F401
    except ImportError:
        shim = ModuleType("loguru")
        shim.logger = SimpleNamespace(warning=lambda *_args, **_kwargs: None)
        sys.modules["loguru"] = shim
    return _load_module(path, "conditioning_resident_ggml_reference")


def _load_extension(extension_glob: str, expected_sha256: str) -> tuple[ModuleType, str]:
    if len(expected_sha256) != 64:
        raise ValueError("flash_extension_sha256 must be pinned in the worker config")
    matches = sorted(glob.glob(extension_glob))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one installed H3 SM70 FA kernel, found {matches}")
    path = Path(matches[0])
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError("installed H3 SM70 FA extension SHA differs from worker config")
    loaded = sys.modules.get("_h3_flashattn_C")
    if loaded is not None:
        loaded_path = Path(getattr(loaded, "__file__", ""))
        if not loaded_path.is_file() or sha256_file(loaded_path) != expected_sha256:
            raise RuntimeError("an incompatible _h3_flashattn_C module is already loaded")
        return loaded, actual_sha256
    try:
        return _load_module(path, "_h3_flashattn_C"), actual_sha256
    except Exception:
        sys.modules.pop("_h3_flashattn_C", None)
        raise


def _validate_bundle(bundle: Path, profile: ProfileBinding) -> dict[str, Any]:
    bundle = Path(bundle)
    if not bundle.is_dir():
        raise FileNotFoundError(bundle)
    sampler_path = bundle / "sampler-manifest.json"
    identity_path_default = bundle / "condition-identity.json"
    sampler = json.loads(sampler_path.read_text(encoding="utf-8"))
    if not isinstance(sampler, dict):
        raise ValueError("sampler manifest must be a JSON object")
    if sampler.get("profile_id") != profile.profile_id:
        raise ValueError("requested profile_id differs from the canonical bundle profile_id")
    identity = sampler.get("condition_identity")
    fingerprint = sampler.get("condition_fingerprint")
    if not isinstance(identity, dict) or not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("canonical condition_identity/fingerprint is missing")
    if sampler.get("identity", identity) != identity:
        raise ValueError("sampler identity alias differs from condition_identity")
    if identity.get("profile") != profile.profile_id:
        raise ValueError("condition_identity profile differs from the request profile")
    if identity.get("base_sha256") != profile.base_sha256:
        raise ValueError("condition_identity base SHA differs from the selected profile family")
    if identity.get("lora_sha256") != LARRY_SHA256:
        raise ValueError("condition_identity does not identify the pinned Larry v4-600 adapter")
    canonical_fingerprint = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    if fingerprint != canonical_fingerprint:
        raise ValueError("condition_fingerprint does not match the canonical condition_identity")
    base_model = sampler.get("base_model", {})
    if base_model.get("sha256") not in (None, profile.base_sha256):
        raise ValueError("sampler base model SHA differs from the selected profile family")
    lora = sampler.get("lora", {})
    if lora.get("sha256") not in (None, LARRY_SHA256):
        raise ValueError("sampler adapter SHA differs from pinned Larry v4-600")

    recorded_identity_path = sampler.get("condition_identity_file")
    identity_path = Path(recorded_identity_path) if recorded_identity_path else identity_path_default
    if not identity_path.is_absolute():
        identity_path = bundle / identity_path
    identity_read_path = identity_path.resolve(strict=True)
    if json.loads(identity_read_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("canonical condition identity file differs from sampler manifest")

    tokens = int(sampler.get("text_token_count", 0))
    if tokens <= 0:
        raise ValueError("canonical sampler manifest has no positive text_token_count")
    raw_path = bundle / "context.bin"
    tags_path = bundle / "text_tags.bin"
    ids_path = bundle / "encoder_token_ids.i32"
    positions_path = bundle / "encoder_qwen_positions.i32"
    for path in (raw_path, tags_path, ids_path, positions_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if raw_path.stat().st_size != tokens * 5120 * 4 or tags_path.stat().st_size != tokens * 4:
        raise ValueError("Larry raw context/tag bytes do not match canonical text_token_count")
    if ids_path.stat().st_size != tokens * 4 or positions_path.stat().st_size != tokens * 16:
        raise ValueError("Larry encoder token metadata lengths do not match text_token_count")
    prep_path = bundle / "input-preparation.json"
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    raw_hash = sha256_file(raw_path)
    tags_hash = sha256_file(tags_path)
    ids_hash = sha256_file(ids_path)
    positions_hash = sha256_file(positions_path)
    prep_records = prep.get("file_records", {})
    recorded_raw_hash = prep.get("raw_condition_sha256") or prep_records.get("context.bin", {}).get("sha256")
    if recorded_raw_hash and recorded_raw_hash != raw_hash:
        raise ValueError("raw context changed after canonical bundle preparation")
    recorded_tags_hash = sampler.get("text_tags_sha256") or prep_records.get("text_tags.bin", {}).get("sha256")
    if recorded_tags_hash and recorded_tags_hash != tags_hash:
        raise ValueError("text tags changed after canonical bundle preparation")
    if sampler.get("context_sha256") not in (None, raw_hash):
        raise ValueError("sampler context hash differs from the raw condition")
    if sampler.get("bundle_files", {}).get("context.bin", {}).get("sha256") not in (None, raw_hash):
        raise ValueError("sampler bundle_files context hash differs from the raw condition")
    if sampler.get("bundle_files", {}).get("text_tags.bin", {}).get("sha256") not in (None, tags_hash):
        raise ValueError("sampler bundle_files tag hash differs from the tags file")
    return {
        "bundle": bundle, "sampler": sampler, "identity": identity,
        "fingerprint": fingerprint, "identity_path": identity_path,
        "tokens": tokens, "raw_path": raw_path, "tags_path": tags_path,
        "ids_path": ids_path, "positions_path": positions_path,
        "raw_sha256": raw_hash, "tags_sha256": tags_hash,
        "ids_sha256": ids_hash, "positions_sha256": positions_hash,
    }


def job_mlp(resident: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Apply the already resident v3.1 head; mirrors the accepted old worker."""
    mlp_mod = resident.mlp_mod
    tap_path = Path(request["tap"])
    out_dir = Path(request["out_dir"])
    chunk_rows = int(request.get("chunk_rows", 64))
    if request.get("backend", "torch") != "torch" or request.get("device", "cuda") != "cuda":
        raise ValueError("resident service serves the torch/cuda deployment backend only")
    inputs_manifest = Path(request["inputs_manifest"]) if request.get("inputs_manifest") else None
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if not tap_path.name.endswith("-tap.f32") or not tap_path.is_file():
        raise ValueError("tap must be a probe *_tap.f32 artifact")
    if tap_path.stat().st_size == 0 or tap_path.stat().st_size % (2560 * 4):
        raise ValueError("tap must contain token-major F32[*,2560]")
    tokens = tap_path.stat().st_size // (2560 * 4)
    prefix, sidecars = mlp_mod._sidecars(tap_path, tokens)
    if inputs_manifest is not None:
        provenance = json.loads(inputs_manifest.read_text(encoding="utf-8"))
        if not isinstance(provenance, dict):
            raise ValueError("input manifest must be a JSON object")
        if "tap_layer" in provenance and int(provenance["tap_layer"]) != 24:
            raise ValueError("the released MLP head requires raw tap_layer=24")
        if "tap_width" in provenance and int(provenance["tap_width"]) != 2560:
            raise ValueError("the released MLP head requires tap width 2560")
        if "tokens" in provenance and int(provenance["tokens"]) != tokens:
            raise ValueError("tap token length disagrees with its producer manifest")
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {out_dir}")
    tap = np.memmap(tap_path, dtype="<f4", mode="r", shape=(tokens, 2560))
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.partial-", dir=out_dir.parent))
    try:
        output_path = stage / f"{prefix}-condition.f32"
        output = np.memmap(output_path, dtype="<f4", mode="w+", shape=(tokens, 5120))
        head = resident.head
        for start in range(0, tokens, chunk_rows):
            stop = min(tokens, start + chunk_rows)
            output[start:stop] = mlp_mod.apply_torch_chunk(np.asarray(tap[start:stop]), head,
                                                            resident.apply_device)
        if "sink_out" in head and tokens:
            sink = head["sink_out"]
            sink = sink.detach().cpu().numpy()
            output[0] = np.asarray(sink, dtype=np.float32)
        output.flush()
        del output
        copied = {}
        for name, source in sidecars.items():
            target = stage / f"{prefix}-{name}"
            mlp_mod._copy_hash(source, target)
            copied[name] = mlp_mod.sha256_file(target)
        manifest = {
            "status": "CPU_MOCK" if resident.cpu_mock else "READY",
            "execution_mode": "cpu_mock" if resident.cpu_mock else "cuda",
            "format": "h3_condition_f32",
            "encoder": "Qwen3-VL-4B dual-channel visual tower, tap=24",
            "projector": "NicoLab28 ClipProj v3.1 MLP",
            "projector_sha256": resident.projector_sha256,
            "projector_metadata": dict(resident.head_info.metadata),
            "tap_sha256": mlp_mod.sha256_file(tap_path),
            "tap_shape": [tokens, 2560],
            "condition_file": output_path.name,
            "condition_sha256": mlp_mod.sha256_file(output_path),
            "condition_shape": [tokens, 5120],
            "sidecars_sha256": copied,
            "input_manifest_sha256": mlp_mod.sha256_file(inputs_manifest) if inputs_manifest else None,
            "backend": "mock_cpu" if resident.cpu_mock else "torch",
            "device": "cpu" if resident.cpu_mock else "cuda",
            "chunk_rows": chunk_rows,
            "quality_note": "This conversion is not a Ref2VA video-quality validation.",
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
        os.rename(stage, out_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return {"ok": True, "op": "mlp_result", "out_dir": str(out_dir),
            "manifest": str(out_dir / "manifest.json"),
            "condition": str(out_dir / manifest["condition_file"]),
            "condition_sha256": manifest["condition_sha256"], "tokens": tokens}


def run_refiner_job(resident: Any, profile_id: str, bundle: Path,
                    output_dir: Path) -> dict[str, Any]:
    """Run a selected profile's resident family and canonical bundle finalizer."""
    profile = resident.profile_bindings.get(profile_id)
    if profile is None:
        raise ValueError(f"unsupported conditioning profile_id: {profile_id!r}")
    if not Path(bundle).is_absolute() or not Path(output_dir).is_absolute():
        raise ValueError("refiner bundle and output_dir must be absolute paths")
    inputs = _validate_bundle(bundle, profile)
    output_dir = Path(output_dir)
    refined_path = output_dir / "refined_context.f32"
    manifest_path = output_dir / "manifest.json"
    if refined_path.exists() or manifest_path.exists():
        raise FileExistsError("refiner output already exists; use a new request directory")
    family = resident.ensure_family(profile)
    output_dir.mkdir(parents=True, exist_ok=True)

    refined, metrics = family.refine(inputs["raw_path"], inputs["tokens"])
    refined = np.asarray(refined, dtype=np.float32)
    if refined.shape != (inputs["tokens"], 5376) or not np.isfinite(refined).all():
        raise FloatingPointError("Larry TokenRefiner output is wrong-shaped or non-finite")
    with refined_path.open("xb") as output_file:
        refined.astype("<f4", copy=False).tofile(output_file)
    output_sha = sha256_file(refined_path)
    manifest = {
        "schema": "larry-ref2va-token-refiner-v1",
        "status": "CPU_MOCK" if resident.cpu_mock else "PASS",
        "execution_mode": "cpu_mock" if resident.cpu_mock else "cuda",
        "mock_execution": bool(resident.cpu_mock),
        "finite": True,
        "scope": "F32 condition projection + two native Q4 TokenRefiner blocks; Larry static rank64 folds; no main DiT/VAE",
        "profile_id": profile_id,
        "base_family": profile.base_family,
        "condition_identity_file": str(inputs["identity_path"]),
        "input_condition": {
            "path": str(inputs["raw_path"]), "shape": [inputs["tokens"], 5120],
            "sha256": inputs["raw_sha256"], "tags_sha256": inputs["tags_sha256"],
            "token_ids_sha256": inputs["ids_sha256"],
            "positions_sha256": inputs["positions_sha256"],
        },
        "weights": {
            "family": "Ref2V", "dit_sha256": profile.base_sha256,
            "base_family": profile.base_family,
            "adapter_sha256": LARRY_SHA256, "effective_scale": 1.0,
            "adapter_rank": 64, "adapter_blocks": 2,
            "static_fold_calls": int(metrics["static_fold_calls"]),
        },
        "condition_identity": inputs["identity"],
        "condition_fingerprint": inputs["fingerprint"],
        "identity": inputs["identity"],
        "output": {"path": str(refined_path), "shape": [inputs["tokens"], 5376],
                   "dtype": "float32-le", "bytes": refined_path.stat().st_size,
                   "sha256": output_sha},
        "output_sha256": output_sha,
        "forward_ms": float(metrics["forward_ms"]),
        "device": dict(metrics["device"]),
        "memory": dict(metrics["memory"]),
        "q4_folded_projections": dict(metrics["q4_folded_projections"]),
        "adapter_sources": {
            "asset_path": str(resident.settings.adapter),
            "sha256_expected": LARRY_SHA256,
            "sha256_verified_by_asset_receipt": True,
            "strength": 1.0,
            "refiner_module_keys": ["token_refiner.blocks.0", "token_refiner.blocks.1"],
        },
        "raw_condition_only": True,
        "encoder_rerun": False,
        "old_refiner_reused": False,
        "main_dit_run": False,
        "video_quality": False,
    }
    try:
        with manifest_path.open("x", encoding="utf-8") as output_file:
            json.dump(manifest, output_file, indent=2, ensure_ascii=False)
            output_file.write("\n")
        finalized = family.finalizer.finalize_refiner(bundle, refined_path, manifest_path)
    except Exception:
        # Do not leave a partial output that a later request could mistake for
        # a completed CLI-compatible result.
        refined_path.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)
        raise
    return {
        "ok": True, "op": "refiner_result", "profile_id": profile_id,
        "base_family": profile.base_family, "base_sha256": profile.base_sha256,
        "output_dir": str(output_dir),
        "refined_context": str(refined_path), "manifest": str(manifest_path),
        "output_hidden": str(refined_path),
        "finalized": finalized, "forward_ms": float(metrics["forward_ms"]),
        "shape": [inputs["tokens"], 5376], "hidden_sha256": output_sha,
    }


class LarryFamilyRuntime:
    """Loaded base and Larry v4-600 refiner state for one Q4 family."""

    def __init__(self, profile: ProfileBinding, settings: WorkerSettings,
                 torch: Any, device: Any, visible_device: str,
                 extension: Any, extension_sha256: str) -> None:
        self.profile = profile
        self.settings = settings
        self.torch = torch
        self.device = device
        self.visible_device = visible_device
        self.extension = extension
        self.extension_sha256 = extension_sha256
        started = time.perf_counter()
        self.free_before_weight_load, _total = torch.cuda.mem_get_info(device)
        if self.free_before_weight_load < settings.min_free_mib * (1 << 20):
            raise MemoryError("GPU free memory is below the requested floor before refiner load")
        if not profile.q4_map.is_file() or sha256_file(profile.q4_map) != EXPECTED_Q4_MAP_SHA256:
            raise ValueError("profile Q4 map is unavailable or differs from its pinned map hash")
        native_root = settings.project_root
        fold_core_dir = settings.project_root.parent / "fasth3/candidate/runtime"
        if not settings.fold_core.is_file() or sha256_file(settings.fold_core) != EXPECTED_FOLD_CORE_SHA256:
            raise RuntimeError("the pinned native FP16 fold core is unavailable or changed")
        if str(fold_core_dir) not in sys.path:
            sys.path.insert(0, str(fold_core_dir))
        if str(native_root) not in sys.path:
            sys.path.insert(0, str(native_root))
        import folding

        receipt = json.loads(settings.asset_receipt.read_text(encoding="utf-8"))
        if (receipt["lora"]["publisher_sha256"] != LARRY_SHA256
                or int(receipt["lora"]["header_inspection"]["bytes"]) != LARRY_BYTES):
            raise ValueError("Larry asset receipt does not match the pinned v4-600 adapter")
        if settings.adapter.stat().st_size != LARRY_BYTES:
            raise ValueError("Larry adapter file size differs from its pinned receipt")
        loader = folding.LarryV4600Loader(settings.adapter, verify_sha=False)
        self.adapters = tuple(loader.load_refiner_block(i, device=device) for i in range(2))

        module_name = f"conditioning_resident_legacy_{profile.key}"
        self.old = _load_module(settings.old_refiner_api, module_name)
        self.old.RANK = folding.STATIC_RANK
        self.old.EFFECTIVE_SCALE = folding.EFFECTIVE_SCALE
        binding = self.old.load_q4_base_token_refiner(
            profile.gguf, profile.q4_map, runtime_root=settings.runtime_root, device=device)
        self.base_binding = binding
        self.weights = binding.weights
        self.helper = _load_ggml_helper(settings.ggml_helper)
        from h3_block0 import fp32_reference_contract
        from dataclasses import replace
        self.precision = replace(fp32_reference_contract(torch),
                                 name="larry_refiner_sm70_fp16_tc_f32_condition",
                                 activation_dtype=torch.float32)
        self.q4_type = __import__("gguf").GGMLQuantizationType.Q4_K
        finalizer_name = f"conditioning_resident_prepare_inputs_{profile.key}"
        self.finalizer = _load_module(settings.prepare_inputs, finalizer_name)
        # The canonical finalizer uses this module global to validate the
        # selected base. Each family owns a separate module object.
        self.finalizer.BASE_SHA256 = profile.base_sha256
        torch.cuda.synchronize(device)
        self.load_s = round(time.perf_counter() - started, 2)

    def refine(self, raw_path: Path, tokens: int) -> tuple[np.ndarray, dict[str, Any]]:
        torch = self.torch
        np = __import__("numpy")
        device = self.device
        context = np.memmap(raw_path, dtype="<f4", mode="r", shape=(tokens, 5120))
        if not np.isfinite(context).all():
            raise FloatingPointError("raw 4B ClipProj context is non-finite")
        context_tensor = torch.from_numpy(np.asarray(context).copy()).to(device=device)
        del context

        cache: dict[tuple[int, int, int, int, int], Any] = {}
        projection_stats: dict[str, dict[str, Any]] = {}
        fold_calls = 0

        def fold(dense16: Any, projection: Any) -> None:
            nonlocal fold_calls
            import folding
            folding.fold_dense16_projection(dense16, projection, tile_rows=4096)
            fold_calls += 1

        def fold_matrix(dense16: Any, name: str) -> int:
            parts = name.split(".")
            if len(parts) < 4 or parts[0] != "token_refiner" or parts[1] != "blocks":
                return 0
            try:
                block = int(parts[2])
            except ValueError:
                return 0
            if not 0 <= block < len(self.adapters):
                raise ValueError(f"unexpected Larry Refiner block index in Q4 key {name}")
            branch = ".".join(parts[3:])
            adapter = self.adapters[block]
            if branch == "attn.qkv_proj":
                inner = 7168
                if dense16.shape[0] != 3 * inner:
                    raise ValueError(f"fused QKV has wrong output width: {tuple(dense16.shape)}")
                for offset, projection in zip((0, inner, 2 * inner),
                                              (adapter.q, adapter.k, adapter.v)):
                    fold(dense16[offset:offset + inner], projection)
                return 3
            projection_name = {
                "attn.out_proj": "out", "mlp.fc1": "fc1", "mlp.fc2": "fc2",
            }.get(branch)
            if projection_name is None:
                raise ValueError(f"Larry has no static Refiner adapter for {name}")
            fold(dense16, getattr(adapter, projection_name))
            return 1

        def q4_linear(x: Any, weight: Any, name: str, _contract: Any) -> Any:
            if isinstance(weight, torch.Tensor):
                if name != "condition_proj":
                    raise TypeError(f"unexpected dense Refiner projection {name}")
                # Preserve raw condition outliers through the author's F32
                # projection; do not cast input activations to F16 here.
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
                q4 = self.helper.GGMLTensor(data=raw,
                                             orig_shape=torch.Size(weight.logical_shape_nk),
                                             gguf_type=self.q4_type, aligned=True)
                dense32 = self.helper.dequantize_tensor(q4, dtype=torch.float32)
                dense16 = dense32.to(dtype=torch.float16).contiguous()
                fold_count = fold_matrix(dense16, name)
                if fold_count not in (1, 3):
                    raise RuntimeError(f"no Larry static fold was applied to {name}")
                cache[key] = dense16
                projection_stats[name] = {
                    "q4_bytes": int(weight.nbytes),
                    "cached_fp16_bytes": int(dense16.numel() * dense16.element_size()),
                    "larry_fold_ops": fold_count,
                }
                del dense32, q4, raw
            result = torch.mm(x.to(torch.float16), dense16.T, out_dtype=torch.float32)
            if not bool(torch.isfinite(result).all()):
                raise FloatingPointError(f"folded Larry Refiner projection {name} is non-finite")
            return result

        def flash_attention(q: Any, k: Any, v: Any, *, softmax_scale: float,
                            **_kwargs: Any) -> Any:
            q_bthd = q.permute(0, 2, 1, 3).contiguous().to(torch.float16)
            k_bthd = k.permute(0, 2, 1, 3).contiguous().to(torch.float16)
            v_bthd = v.permute(0, 2, 1, 3).contiguous().to(torch.float16)
            output = self.extension.forward(q_bthd, k_bthd, v_bthd,
                                            float(softmax_scale), 0, 64)
            return output.permute(0, 2, 1, 3).float()

        before_allocated = int(torch.cuda.memory_allocated(device))
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        refined = None
        try:
            refined = self.old.refine_h3_context_with_8step_lora(
                context_tensor, self.weights, self.adapters, q4_linear,
                flash_attention, runtime_root=self.settings.runtime_root,
                precision=self.precision, apply_lora=False)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if tuple(refined.shape) != (tokens, 5376) or not bool(torch.isfinite(refined).all()):
                raise FloatingPointError("Larry TokenRefiner output is wrong-shaped or non-finite")
            if fold_calls != 12:
                raise RuntimeError(f"expected 12 Larry static fold calls across two blocks, observed {fold_calls}")
            after_free, _total = torch.cuda.mem_get_info(device)
            if after_free < self.settings.min_free_mib * (1 << 20):
                raise MemoryError("GPU free memory fell below guard floor after refiner")
            output_cpu = refined.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            metrics = {
                "forward_ms": elapsed_ms,
                "static_fold_calls": fold_calls,
                "device": {"cuda_visible_devices": self.visible_device,
                           "name": torch.cuda.get_device_properties(device).name,
                           "compute_capability": list(torch.cuda.get_device_capability(device)),
                           "flash_extension_sha256": self.extension_sha256},
                "memory": {"free_before_weight_load_bytes": int(self.free_before_weight_load),
                           "free_after_refiner_bytes": int(after_free),
                           "allocated_before_forward_bytes": before_allocated,
                           "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))},
                "q4_folded_projections": projection_stats,
            }
            return output_cpu, metrics
        finally:
            del cache
            del context_tensor
            if refined is not None:
                del refined
            torch.cuda.empty_cache()


def load_family_runtime(profile: ProfileBinding, settings: WorkerSettings,
                        torch: Any, device: Any, visible_device: str,
                        extension: Any, extension_sha256: str) -> LarryFamilyRuntime:
    return LarryFamilyRuntime(profile, settings, torch, device, visible_device,
                              extension, extension_sha256)


class ConditioningResident:
    """Boot-once MLP plus lazy, isolated per-base-family refiner states."""

    def __init__(self, settings: WorkerSettings | None = None,
                 *, mlp_module: Any | None = None,
                 family_loader: Callable[..., Any] | None = None,
                 torch_module: Any | None = None,
                 cpu_mock: bool = False) -> None:
        self.settings = settings or WorkerSettings()
        if self.settings.min_free_mib < 256:
            raise ValueError("retain the 256 MiB GPU free-memory floor")
        self.profile_bindings = self.settings.profiles()
        self.family_loader = family_loader or load_family_runtime
        self.cpu_mock = cpu_mock
        self.torch = torch_module
        self.visible_device = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        self.head_device: Any = "cpu" if cpu_mock else None
        self.apply_device = ""
        self.mlp_mod = mlp_module
        self.head = None
        self.head_info = None
        self.projector_sha256 = None
        self.family_states: dict[str, Any] = {}
        self.flash_extension: Any = None
        self.flash_extension_sha256: str | None = None
        self.family_flags: dict[str, dict[str, Any]] = {
            key: {"ready": False, "status": "cold", "error": None}
            for key in sorted({spec.key for spec in self.profile_bindings.values()})
        }
        self.jobs_done = 0
        self.jobs_failed = 0
        self.busy = ""
        self.load_s: dict[str, float] = {}
        self._lock = threading.RLock()
        self._boot()

    def _boot(self) -> None:
        started = time.perf_counter()
        if self.cpu_mock:
            if self.mlp_mod is None:
                raise ValueError("cpu_mock requires an injected MLP module")
            if self.torch is None:
                self.head_device = "cpu"
            else:
                self.head_device = self.torch.device("cpu")
        else:
            if self.torch is None:
                import torch
                self.torch = torch
            if not self.visible_device:
                raise RuntimeError("invoke only inside the parent physical-GPU guard")
            if not self.torch.cuda.is_available() or self.torch.cuda.device_count() != 1:
                raise RuntimeError("parent guard must expose exactly one selected GPU")
            self.head_device = self.torch.device("cuda:0")
            self.torch.cuda.set_device(self.head_device)
            self.torch.set_grad_enabled(False)
            self.torch.backends.cuda.matmul.allow_tf32 = False
            if tuple(self.torch.cuda.get_device_capability(self.head_device)) != (7, 0):
                raise RuntimeError("TokenRefiner kernel contract requires V100 SM70")
            free_bytes, _total = self.torch.cuda.mem_get_info(self.head_device)
            if free_bytes < self.settings.min_free_mib * (1 << 20):
                raise MemoryError("GPU free memory is below the requested floor before MLP load")
        self.apply_device = str(self.head_device)
        if self.mlp_mod is None:
            self.mlp_mod = _load_module(self.settings.mlp_module, "conditioning_resident_mlp")
        info, head = self.mlp_mod.load_head(self.settings.mlp_head)
        self.head_info = info
        self.head = self.mlp_mod.prepare_torch_head(head, self.head_device)
        self.projector_sha256 = self.mlp_mod.HEAD_SHA256
        if not self.cpu_mock:
            self.torch.cuda.synchronize(self.head_device)
        self.load_s = {"head_s": round(time.perf_counter() - started, 2),
                       "total_s": round(time.perf_counter() - started, 2)}

    def ensure_family(self, profile: ProfileBinding) -> Any:
        with self._lock:
            state = self.family_states.get(profile.key)
            if state is not None:
                if (state.profile.base_sha256 != profile.base_sha256
                        or state.profile.gguf != profile.gguf
                        or state.profile.q4_map != profile.q4_map):
                    raise RuntimeError("profile family binding changed after resident load")
                return state
            self.family_flags[profile.key] = {"ready": False, "status": "loading", "error": None}
            started = time.perf_counter()
            try:
                extension = None
                extension_sha256 = ""
                if not self.cpu_mock:
                    extension, extension_sha256 = self.ensure_extension()
                state = self.family_loader(profile, self.settings, self.torch,
                                           self.head_device, self.visible_device,
                                           extension, extension_sha256)
            except Exception as exc:
                self.family_flags[profile.key] = {
                    "ready": False, "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                raise
            self.family_states[profile.key] = state
            self.family_flags[profile.key] = {
                "ready": not self.cpu_mock,
                "loaded": True,
                "status": "mock_ready" if self.cpu_mock else "ready",
                "error": None,
                "profile_id": profile.profile_id,
                "base_family": profile.base_family,
                "base_sha256": profile.base_sha256,
                "gguf": str(profile.gguf), "q4_map": str(profile.q4_map),
                "load_s": round(time.perf_counter() - started, 2),
            }
            return state

    def ensure_profile(self, profile_id: str) -> Any:
        profile = self.profile_bindings.get(profile_id)
        if profile is None:
            raise ValueError(f"unsupported conditioning profile_id: {profile_id!r}")
        return self.ensure_family(profile)

    def ensure_extension(self) -> tuple[Any, str]:
        if self.flash_extension is not None:
            return self.flash_extension, str(self.flash_extension_sha256)
        module, digest = _load_extension(self.settings.flash_extension_glob,
                                         self.settings.flash_extension_sha256)
        self.flash_extension = module
        self.flash_extension_sha256 = digest
        return module, digest

    def run_job(self, bundle: Path, out_dir: Path, *, profile_id: str) -> dict[str, Any]:
        with self._lock:
            self.busy = f"refiner:{profile_id}"
            try:
                result = run_refiner_job(self, profile_id, bundle, out_dir)
                self.jobs_done += 1
                return result
            except Exception:
                self.jobs_failed += 1
                raise
            finally:
                self.busy = ""

    def run_mlp(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.busy = f"mlp:{request.get('out_dir', 'mlp')}"
            try:
                result = job_mlp(self, request)
                self.jobs_done += 1
                return result
            except Exception:
                self.jobs_failed += 1
                raise
            finally:
                self.busy = ""

    def readiness(self, profile_id: str | None = None) -> dict[str, Any]:
        profile_flags = {}
        for selected_id, profile in self.profile_bindings.items():
            state_flag = self.family_flags[profile.key]
            profile_flags[selected_id] = {
                "ready": bool(state_flag.get("ready")) and not self.cpu_mock,
                "loaded": bool(state_flag.get("loaded", False)),
                "status": state_flag.get("status"),
                "base_family": profile.base_family,
                "base_sha256": profile.base_sha256,
            }
        if profile_id is not None:
            selected = self.profile_bindings.get(profile_id)
            if selected is None:
                raise ValueError(f"unsupported conditioning profile_id: {profile_id!r}")
            ready = bool(self.family_flags[selected.key].get("ready"))
            stage = "ready" if ready else self.family_flags[selected.key].get("status", "cold")
        else:
            ready = (not self.cpu_mock
                     and all(flag.get("ready") for flag in self.family_flags.values()))
            stage = "ready" if ready else "partial"
        return {
            "ready": ready,
            "accepting_jobs": True,
            "stage": "ready",
            "family_stage": stage,
            "mlp_ready": self.head is not None,
            "gpu_ready": bool(self.family_states) and not self.cpu_mock,
            "device_mode": "cpu_mock" if self.cpu_mock else "cuda",
            "head_sha": self.projector_sha256,
            "head_sha256": self.projector_sha256,
            "adapter_sha": LARRY_SHA256,
            "adapter_sha256": LARRY_SHA256,
            "flash_extension_sha256": self.flash_extension_sha256,
            "loaded_families": sorted(self.family_states),
            "families_loaded": sorted(self.family_states),
            "families": {key: dict(flag) for key, flag in self.family_flags.items()},
            "profiles": profile_flags,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "jobs_done": self.jobs_done,
            "jobs_failed": self.jobs_failed,
            "busy": self.busy,
            "load_s": dict(self.load_s),
            **self.readiness(),
        }


def serve(worker: ConditioningResident, sock_path: Path,
          shutdown_event: threading.Event | None = None) -> int:
    sock_path = Path(sock_path)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        if sock_path.is_symlink():
            raise FileExistsError(f"refusing to replace a symlink socket path: {sock_path}")
        if not sock_path.is_socket():
            raise FileExistsError(f"refusing to replace non-socket path: {sock_path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(sock_path))
        except OSError as exc:
            if exc.errno not in (errno.ECONNREFUSED, errno.ENOENT):
                raise
        else:
            raise FileExistsError(f"a worker is already accepting connections at {sock_path}")
        finally:
            probe.close()
        sock_path.unlink()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.settimeout(2.0)
    listener.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    bound_stat = sock_path.stat()
    listener.listen(4)
    stop = shutdown_event or threading.Event()
    print("CONDITIONING_RESIDENT_READY", json.dumps(worker.stats()), flush=True)
    try:
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(900.0)
                body = bytearray()
                while b"\n" not in body and len(body) < (1 << 20):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    body.extend(chunk)
                counted_by_worker = False
                try:
                    request = json.loads(bytes(body).split(b"\n", 1)[0])
                    op = request.get("op")
                    if op == "ping":
                        result = {"v": 1, "op": "ping_result", "ok": True,
                                  **worker.readiness(request.get("profile_id"))}
                    elif op == "stats":
                        result = {"v": 1, "op": "stats_result", "ok": True, **worker.stats()}
                    elif op == "mlp":
                        counted_by_worker = True
                        result = worker.run_mlp(request)
                        result["v"] = 1
                    elif op == "refiner":
                        counted_by_worker = True
                        result = worker.run_job(Path(request["bundle"]), Path(request["output_dir"]),
                                                profile_id=str(request["profile_id"]))
                        result["v"] = 1
                    elif op == "shutdown":
                        stop.set()
                        result = {"v": 1, "op": "shutdown_ack", "ok": True}
                    else:
                        result = {"v": 1, "op": "error", "ok": False, "error": "unknown_op"}
                except Exception as exc:
                    if not counted_by_worker:
                        worker.jobs_failed += 1
                    result = {"v": 1, "op": "job_error", "ok": False,
                              "error": f"{type(exc).__name__}: {exc}"}
                try:
                    conn.sendall((json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8"))
                except BrokenPipeError:
                    pass
    finally:
        listener.close()
        try:
            current_stat = sock_path.stat()
            if (current_stat.st_dev, current_stat.st_ino) == (bound_stat.st_dev, bound_stat.st_ino):
                sock_path.unlink()
        except FileNotFoundError:
            pass
    return 0


def _path_value(value: str | Path | None, *, base: Path, default: Path) -> Path:
    if value is None:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def settings_from_config(path: Path) -> WorkerSettings:
    """Load fixed server-side model bindings; client RPCs never choose assets."""
    path = Path(path).resolve(strict=True)
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("worker config must be a JSON object")
    service_root = _path_value(config.get("service_root"), base=path.parent,
                               default=path.parent).resolve()
    legacy_root = _path_value(config.get("legacy_root"), base=path.parent,
                              default=FLEET_ROOT).resolve()
    project_root = _path_value(config.get("project_root"), base=legacy_root,
                               default=legacy_root / "larry-native")
    runtime_root = _path_value(config.get("runtime_root"), base=service_root,
                               default=RUNTIME_ROOT)
    ggml_helper = _path_value(config.get("ggml_helper"), base=service_root,
                              default=Q4_PREP_ROOT / "lightx2v_ggml_tensor_reference.py")
    old_refiner_api = _path_value(config.get("old_refiner_api"), base=runtime_root,
                                  default=runtime_root / "diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py")
    prepare_inputs = _path_value(config.get("prepare_inputs"), base=project_root,
                                 default=project_root / "prepare_inputs.py")
    adapter = _path_value(config.get("adapter"), base=legacy_root,
                          default=legacy_root / "larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors")
    asset_receipt = _path_value(config.get("asset_receipt"), base=legacy_root,
                                default=legacy_root / "larry-assets/ASSET_RECEIPT.json")
    fold_core = _path_value(config.get("fold_core"), base=legacy_root,
                            default=legacy_root / "fasth3/candidate/runtime/lora_fold_core.py")
    flash_glob = str(config.get(
        "flash_extension_glob",
        "/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so"))
    flash_sha256 = str(config.get("flash_extension_sha256", ""))
    if len(flash_sha256) != 64 or any(char not in "0123456789abcdef" for char in flash_sha256.lower()):
        raise ValueError("worker config must pin flash_extension_sha256")
    mlp_module = _path_value(config.get("mlp_module"), base=service_root,
                             default=PROJECTOR_ROOT / "encoder/apply_v31_mlp.py")
    mlp_head = _path_value(config.get("mlp_head"), base=service_root,
                           default=PROJECTOR_ROOT / "encoder/weights/mmh3-4b-ClipProj-v3.1-mlp.safetensors")

    assets = config.get("assets", {})
    maps = config.get("q4_maps", {})
    ref_asset = assets.get("ref2va") or assets.get("h3-ref2va-q4") or {}
    fl_asset = assets.get("fl2va") or assets.get("h3-fl2va-q4") or {}
    adapter_asset = assets.get("larry-v4-600", {})
    if adapter_asset:
        if adapter_asset.get("sha256") != LARRY_SHA256:
            raise ValueError("worker config adapter asset does not match pinned Larry v4-600")
        adapter = _path_value(adapter_asset.get("path"), base=legacy_root, default=adapter)
    for row, expected_family, expected_sha in (
            (ref_asset, "Ref2VA", REF2VA_SHA256), (fl_asset, "FL2VA", FL2VA_SHA256)):
        if row and (row.get("sha256") != expected_sha
                    or row.get("family") != expected_family):
            raise ValueError(f"worker config asset does not match pinned {expected_family} base")
    ref2va_gguf = _path_value(ref_asset.get("path") or ref_asset.get("gguf"),
                              base=service_root,
                              default=Path("/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf"))
    fl2va_gguf = _path_value(fl_asset.get("path") or fl_asset.get("gguf"),
                             base=legacy_root,
                             default=legacy_root / "fasth3/assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf")
    ref2va_map = _path_value(maps.get("ref2va"), base=service_root,
                             default=Q4_PREP_ROOT / "gguf-map-v2-qtype-aware.json")
    fl2va_map = _path_value(maps.get("fl2va"), base=legacy_root,
                            default=legacy_root / "fasth3/candidate/audit/fl2va-gguf-map-qtype-aware.json")

    profile_overrides: dict[str, ProfileBinding] = {}
    profile_config = config.get("profiles")
    if profile_config is not None:
        if not isinstance(profile_config, dict):
            raise ValueError("profiles config must be an object keyed by fixed profile_id")
        expected = {
            "larry-ref544": ("Ref2VA", REF2VA_SHA256),
            "larry-ref768": ("Ref2VA", REF2VA_SHA256),
            "larry-t2v544": ("FL2VA", FL2VA_SHA256),
            "larry-t2v768": ("FL2VA", FL2VA_SHA256),
        }
        unknown = set(profile_config) - set(expected)
        if unknown:
            raise ValueError(f"worker config contains unknown profile IDs: {sorted(unknown)}")
        for profile_id, row in profile_config.items():
            if not isinstance(row, dict):
                raise ValueError(f"profile config for {profile_id} must be an object")
            family, digest = expected[profile_id]
            nested_base = row.get("base", {})
            configured_family = str(row.get("base_family", nested_base.get("family", family)))
            configured_sha = str(row.get("base_sha256", nested_base.get("sha256", row.get("sha256", digest))))
            if configured_family != family or configured_sha != digest:
                raise ValueError(f"profile {profile_id} does not match its pinned base family/SHA")
            default_gguf = ref2va_gguf if family == "Ref2VA" else fl2va_gguf
            default_map = ref2va_map if family == "Ref2VA" else fl2va_map
            profile_gguf = _path_value(row.get("gguf") or row.get("path") or nested_base.get("path"),
                                       base=service_root if family == "Ref2VA" else legacy_root,
                                       default=default_gguf)
            profile_map = _path_value(row.get("q4_map"),
                                      base=service_root if family == "Ref2VA" else legacy_root,
                                      default=default_map)
            profile_overrides[profile_id] = ProfileBinding(
                profile_id, family.lower(), family, digest, profile_gguf, profile_map)
    else:
        profile_overrides = {
            "larry-ref544": ProfileBinding("larry-ref544", "ref2va", "Ref2VA", REF2VA_SHA256,
                                             ref2va_gguf, ref2va_map),
            "larry-ref768": ProfileBinding("larry-ref768", "ref2va", "Ref2VA", REF2VA_SHA256,
                                             ref2va_gguf, ref2va_map),
            "larry-t2v544": ProfileBinding("larry-t2v544", "fl2va", "FL2VA", FL2VA_SHA256,
                                             fl2va_gguf, fl2va_map),
            "larry-t2v768": ProfileBinding("larry-t2v768", "fl2va", "FL2VA", FL2VA_SHA256,
                                             fl2va_gguf, fl2va_map),
        }
    if not profile_overrides:
        raise ValueError("worker config must expose at least one fixed profile binding")
    warm_profiles = config.get("warm_profiles", [])
    if (not isinstance(warm_profiles, list)
            or any(not isinstance(profile_id, str) for profile_id in warm_profiles)):
        raise ValueError("warm_profiles must be a list of fixed profile IDs")
    unknown_warm_profiles = set(warm_profiles) - set(profile_overrides)
    if unknown_warm_profiles:
        raise ValueError(f"warm_profiles contains unknown profile IDs: {sorted(unknown_warm_profiles)}")
    family_bindings: dict[str, tuple[str, Path, Path]] = {}
    for profile in profile_overrides.values():
        binding = (profile.base_sha256, profile.gguf, profile.q4_map)
        previous = family_bindings.setdefault(profile.key, binding)
        if previous != binding:
            raise ValueError(f"profiles in {profile.key} must share one pinned base and Q4 map")
    return WorkerSettings(
        service_root=service_root, legacy_root=legacy_root, project_root=project_root,
        runtime_root=runtime_root, ggml_helper=ggml_helper,
        old_refiner_api=old_refiner_api, prepare_inputs=prepare_inputs,
        adapter=adapter, asset_receipt=asset_receipt, fold_core=fold_core,
        flash_extension_glob=flash_glob, flash_extension_sha256=flash_sha256.lower(),
        mlp_module=mlp_module, mlp_head=mlp_head,
        ref2va_gguf=ref2va_gguf, ref2va_q4_map=ref2va_map,
        fl2va_gguf=fl2va_gguf, fl2va_q4_map=fl2va_map,
        min_free_mib=int(config.get("min_free_mib", 256)),
        profile_overrides=profile_overrides,
        warm_profiles=tuple(warm_profiles),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sock", type=Path, default=Path("/dev/shm/h3-conditioning-resident.sock"))
    args = parser.parse_args()
    settings = settings_from_config(args.config)
    worker = ConditioningResident(settings)
    for profile_id in settings.warm_profiles:
        worker.ensure_profile(profile_id)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop.set())
    return serve(worker, args.sock, stop)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Parent-guarded continuous 4-step H3 Q4 sampler candidate (private i2v fork).

Four-step 124f twin of ``i2v_native1344_probe_6step124f.py`` (2026-11-01):
geometry/bundle/seed 42/ref2va Q4 arena/turbo-adapter fold/FA1 dispatch/
evict-on-pressure/step-boundary reclaim all unchanged; TWO swaps: the step
schedule becomes the four-NFE gate trio (``h3_fourstep_*_gate.py``, sd.cpp
integer 1000-point SimpleScheduler, shifts 6/3, q=[1,0.75,0.5,0.25]) and the
turbo adapter file becomes lightx2v ``minimax_h3_ref2v_turbo_4step_v1.0_768p``
(sha256 e470d304..., PEFT alpha=8/rank=128 -> fold 0.0625, header-verified
structurally identical to the 8-step v1.0 sibling).

Fork of the promoted ``real_h3_native_1344x768_8step_sampler_gpu_probe.py``.
The only behavioural difference is the input assembly: this variant splices
encoder-v3 ``MiniMaxH3ReferenceKind::IMAGE`` Ref2VA condition-video tokens
(one per reference latent, already VAE-encoded and visual-noised off-line)
between the text context and the target audio/video tokens, exactly mirroring
``MiniMaxH3::build_layout``'s reference-blocks branch. Condition latents come
from the input bundle's ``ref-latents.json`` index. The Q4 arena, LoRA fold,
FA1 dispatch, Euler bridge and manifest schema stay identical so the promoted
postprocess chain and guards work unchanged.

RESIDENT-SERVICE FORK (2026-11-01, resident-sampler-20261101 tree): this file
is the ``i2v_native1344_probe_4step124f.py`` of lane-544p124f-v01 split into a
one-time ``load_resident()`` (Q4 arena + adapter arena + small tensors + 50
prepared layers, everything up to and including the q4_linear /
flash_attention / model_call / step_callback closures) and a per-job
``sample_once(job_args)`` served from the returned service dict. Numerics are
unchanged: every closure body is byte-copied from the one-shot probe; the only
behavioural differences are (a) per-job re-upload/re-validation of the
bundle-derived inputs (context/text_tags/initial state/reference latents) with
the same preflight gates, (b) per-job step_trace/state_trace/trace-file/
minimum_seen/run_start rebinding, and (c) additive manifest keys
(``resident_service``, per-job gpu_free_before_bytes). GGUF-derived small
tensors, the Q4 arena, the adapter arena, weight_cache and the first-step
first-layer decode checks stay resident across jobs by design. The load-time
geometry/seed pins (960x544x124f, seed 42) are re-checked per job by
``_load_job_inputs`` so a foreign bundle fails deterministically without
touching resident state.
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
import re
from pathlib import Path
import sys
import time
from dataclasses import replace
from typing import Any

import gguf
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILE_FILE = Path(os.environ.get(
    "H3_PROFILE_FILE", "/home/debian/research/h3-fleet-20261102/profiles.json"))
RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
BASE_NEXTBATCH_DIR = RUNTIME / "diagnostics/sm70-h3-nextbatch-adaln-v1"
BASE_PROBE_DIR = RUNTIME / "diagnostics/h3-8step-resident-sampler-v1"
BASE_DIAG = RUNTIME / "diagnostics/h3-8step-50layer-v1"
BRIDGE_DIR = RUNTIME.parent / "h3-8step-port-cpu"
LARRY_NATIVE_ROOT = HERE.parent
if str(BASE_NEXTBATCH_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_NEXTBATCH_DIR))
for _path in (RUNTIME, BASE_PROBE_DIR, BASE_DIAG, BRIDGE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if str(LARRY_NATIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(LARRY_NATIVE_ROOT))
import runtime_larry as _larry_runtime  # noqa: E402
import author_contract as _larry_author_contract  # noqa: E402
def _is_larry_profile(profile: dict[str, Any] | None) -> bool:
    if not isinstance(profile, dict):
        return False
    return _larry_runtime.is_larry_v4600(profile)




def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_BASE = _load_module(
    BASE_DIAG / "real_h3_8step_50layer_gpu_probe_residentdesc_layertrace.py",
    "h3_8step_resident_sampler_residentdesc_helpers",
)


def _bind_profile_assets(base_helpers: Any) -> dict[str, Any] | None:
    """Bind trusted Ref2VA asset pins on this private helper instance at boot.

    The shared helper is pinned to a different FL2VA checkpoint. This changes
    values on the imported module object only; it does not edit shared source.
    The daemon validates the profile and asset receipt before calling load.
    """
    name = os.environ.get("H3_PROFILE")
    if not name:
        return None  # CPU import probes keep their original source defaults.
    catalog = Path(os.environ.get("H3_PROFILE_FILE", DEFAULT_PROFILE_FILE))
    profile = json.loads(catalog.read_text()).get(name)
    if not isinstance(profile, dict):
        raise RuntimeError(f"unknown H3 recipe profile: {name}")
    core = base_helpers._CORE
    base_asset = profile["base"]
    lora_asset = profile["lora"]
    if Path(base_asset["path"]).stat().st_size != int(core.Q4_SIZE):
        raise RuntimeError("Ref2VA base GGUF bytes differ from the Q4 tensor-map contract")
    if core.Q4_MAP_SHA256 != "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a":
        raise RuntimeError("Ref2VA Q4 tensor map differs from the reviewed map")
    core.Q4_SHA256 = base_asset["sha256"]
    core.ADAPTER_SHA256 = lora_asset["sha256"]
    base_helpers.Q4_SHA256 = core.Q4_SHA256
    base_helpers.ADAPTER_SHA256 = core.ADAPTER_SHA256
    return profile


_PROFILE = _bind_profile_assets(_BASE)


_LARRY_PROFILE = _is_larry_profile(_PROFILE)
_LARRY_SCHEDULE_BINDING: dict[str, Any] | None = None


def _install_larry_schedule(profile: dict[str, Any]) -> dict[str, Any]:
    """Bind the frozen author 6-step ladder into this private bridge instance."""
    global build_four_step_contexts, _LARRY_SCHEDULE_BINDING
    if int(profile.get("default_steps", 0)) != 6:
        raise ValueError("Larry v4-600 profile must use six steps")
    bridge_module = importlib.import_module("h3_fourstep_sampler_bridge_gate")
    binding = _larry_runtime.install_frozen_six_step_contract(
        bridge_module, LARRY_NATIVE_ROOT / "AUTHOR_SCHEDULE_FROZEN.json")
    # The resident Euler runner looks up bridge-module globals at execution;
    # this local binding also supplies initial/per-job trace contexts.
    build_four_step_contexts = binding["build_contexts"]
    _LARRY_SCHEDULE_BINDING = binding
    return binding
from h3_fourstep_resident_sampler_gate import run_resident_h3_fourstep, split_packed_latents
from h3_8step_final_layer_chunked import final_layer_heads_chunked
from h3_fourstep_schedule_gate import NFE, VIDEO_SHIFT, AUDIO_SHIFT, resolve_nfe
from h3_fourstep_sampler_bridge_gate import build_four_step_contexts
from h3_i2v_input_sequence import prepare_h3_reference_input
from h3_io_ops import (final_video_velocity, merge_video_audio_velocities,
                       unpack_audio_rows)
from h3_block0 import H3BlockInputs, forward_h3_block0, merge_curve_adaln, sm70_fp16_tc_contract
from effective_adaln import EffectiveAdaLNPreparer, PREPARE_SCRATCH_BYTES
from effective_adaln_integration import (build_resident_layer_modulation,
                                           prepare_resident_layer_adaln,
                                           resolve_resident_layer_adaln)
import i2v_contract_prod124f  # tier geometry source (20261102)
from i2v_contract_prod124f import (validate_i2v_bundle, load_reference_index,
                          VIDEO_CHANNELS as I2V_VIDEO_CHANNELS_CHECK)


def _build_larry_layer_modulation(layer: dict[str, Any], *, layer_index: int,
                                  curve_temb: torch.Tensor,
                                  timestep_rows: list[float],
                                  larry_projection: Any,
                                  adaln_t_table: torch.Tensor,
                                  silu_t_emb_grid: torch.Tensor,
                                  preparer: Any,
                                  counters: dict[str, int],
                                  device: Any) -> torch.Tensor:
    """Base pruned-curve projection plus Larry's separate dynamic A/B delta."""
    ada_weight, ada_bias = resolve_resident_layer_adaln(
        layer, layer_key=layer_index, preparer=preparer,
        strength=1.0, device=device, counters=counters)
    base_flat = F.linear(curve_temb, ada_weight, ada_bias)
    delta_flat = _larry_author_contract.author_larry_adaln_delta_rows(
        timestep_rows, adaln_t_table, silu_t_emb_grid,
        larry_projection.down, larry_projection.up,
        strength=1.0, apply_silu=False, output_dtype=base_flat.dtype,
        curve_temb=curve_temb)
    if tuple(delta_flat.shape) != tuple(base_flat.shape):
        raise ValueError(f"Larry AdaLN delta shape {tuple(delta_flat.shape)} does not match base "
                         f"projection {tuple(base_flat.shape)}")
    merged = (base_flat + delta_flat).reshape(-1, 6, HIDDEN)
    if not bool(torch.isfinite(merged).all()):
        raise FloatingPointError(f"non-finite Larry AdaLN rows at layer {layer_index}")
    counters["curve_linear_calls"] += 1
    counters["modulation_row_builds"] += 1
    counters["larry_delta_calls"] = counters.get("larry_delta_calls", 0) + 1
    counters["larry_delta_rows"] = counters.get("larry_delta_rows", 0) + int(delta_flat.shape[0])
    counters["larry_delta_elements"] = counters.get("larry_delta_elements", 0) + int(delta_flat.numel())
    return merged

# Combo candidate route switch (module-level flags; default A keeps this
# probe byte-for-byte on the current fastest path). The import is inert.
import fold_fa1_support as _combo

ROOT = Path("/home/debian/h3-clipproj-interop-20261028")
DEFAULT_INPUT = Path(os.environ.get("H3_I2V_BUNDLE",
                                    "/home/debian/h3-i2v-entry-20261030/bundle/default"))
DEFAULT_REFINED = Path(os.environ.get("H3_I2V_REFINED",
                                      "/home/debian/h3-i2v-entry-20261030/refiner/default/refined_context.f32"))
DEFAULT_REFINER_MANIFEST = Path(os.environ.get(
    "H3_I2V_REFINER_MANIFEST",
    "/home/debian/h3-i2v-entry-20261030/refiner/default/manifest.json"))
DEFAULT_GGUF = Path("/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf")
DEFAULT_Q4_MAP = ROOT / "lightx2v-q4-prep/gguf-map-v2-qtype-aware.json"
# tier adapter pair is caller-bound: 544p default = v0.1 (9e642fc8, alpha-8
# no-key_format header, lane loader); the 768 tier exports the v1.0_768p
# pair (e470d304, key_format=minimax-h3-diffusers, h3-lx2v loader; the
# per-tier loaders reject the wrong file loudly, never a silent wrong fold)
DEFAULT_ADAPTER = Path(os.environ.get("H3_I2V_ADAPTER", "/home/debian/research/prod-launch-phase2-20261101/lane-544p124f-v01/weights/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"))
DEFAULT_ADAPTER_LOADER = Path(os.environ.get("H3_I2V_ADAPTER_LOADER", "/home/debian/research/prod-launch-phase2-20261101/lane-544p124f-v01/runtime/adapter_ref2v_4step.py"))
DEFAULT_GGML_HELPER = ROOT / "lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py"
DEFAULT_FA_GLOB = "/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so"
HIDDEN, HEADS, HEAD_DIM, INNER, FFN = 5376, 56, 128, 56 * 128, 14336
LAYERS = 50
VIDEO_CHANNELS, AUDIO_CHANNELS, AUDIO_LENGTH = 24, 32, 207
PATCH = (1, 2, 2)
ROTARY_DIM = 96
MIN_DDR_BOUND_MIB = 8192


def _generation_parameters(job_args, args, source, reference_count, executed_steps,
                           base_sha, adapter_sha):
    """One readable record of requested, default and executed settings."""
    requested = getattr(job_args, "requested_steps", None)
    declared = re.search(r"_(\d+)step_", args.adapter.name)
    declared_steps = int(declared.group(1)) if declared else None
    return {
        "lane_default_steps": NFE,
        "requested_overrides": {"steps": requested},
        "steps_source": "lane_default" if requested is None else "request",
        "condition_fingerprint": source["condition_fingerprint"],
        "effective": {
            "steps": executed_steps,
            "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT,
            "profile": getattr(job_args, "profile", None),
            "cfg": 1.0, "seed": source["seed"],
            "width": source["resolution"][0], "height": source["resolution"][1],
            "frames": source["frames"], "fps": source["fps"],
            "reference_count": reference_count,
            "chunk_tokens": int(args.chunk_tokens), "query_tile": int(args.h3_query_tile),
        },
        "base_model": {"path": str(args.gguf), "sha256": base_sha},
        "lora": {
            "path": str(args.adapter), "sha256": adapter_sha,
            "strength": float(args.profile_config["lora_scale"]),
            "declared_steps_from_filename": declared_steps,
            "steps_differ_from_declaration": (None if declared_steps is None
                                               else executed_steps != declared_steps),
        },
    }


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


def _curve_rows(table: torch.Tensor, times: list[float]) -> tuple[torch.Tensor, list[dict[str, float | int]]]:
    if tuple(table.shape) != (1025, 8):
        raise ValueError(f"expected H3 AdaLN curve table [1025,8], got {tuple(table.shape)}")
    rows, metadata = [], []
    for value in times:
        position = min(max(float(value), 0.0), 1.0) * 1024
        low = min(int(math.floor(position)), 1023)
        high = low + 1
        fraction = position - low
        rows.append(table[low] + (table[high] - table[low]) * fraction)
        metadata.append({"time": float(value), "position": float(position),
                         "lower": low, "upper": high, "fraction": float(fraction)})
    return torch.stack(rows), metadata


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


def _implementation_sources() -> dict[str, dict[str, str]]:
    """Return real source locations/hashes and reject stale HERE-relative pins."""
    modules = {
        "effective_adaln.py": sys.modules.get("effective_adaln"),
        "effective_adaln_integration.py": sys.modules.get("effective_adaln_integration"),
    }
    expected = {
        "effective_adaln.py": BASE_NEXTBATCH_DIR / "effective_adaln.py",
        "effective_adaln_integration.py": BASE_NEXTBATCH_DIR / "effective_adaln_integration.py",
    }
    paths = [
        Path(__file__).resolve(), Path(_BASE.__file__).resolve(), Path(_BASE._CORE.__file__).resolve(),
        RUNTIME / "h3_block0.py", RUNTIME / "h3_input_sequence.py",
        RUNTIME / "h3_sampler.py", RUNTIME / "h3_io_ops.py",
        BASE_DIAG / "ddr_residency_cpu.py",
        BASE_PROBE_DIR / "h3_8step_resident_sampler.py",
        BASE_PROBE_DIR / "h3_8step_final_layer_chunked.py",
        BRIDGE_DIR / "h3_8step_sampler_bridge.py",
        HERE / "h3_fourstep_schedule_gate.py",
        HERE / "h3_fourstep_sampler_bridge_gate.py",
        HERE / "h3_fourstep_resident_sampler_gate.py",
    ]
    if _LARRY_PROFILE:
        paths.extend((LARRY_NATIVE_ROOT / "folding.py",
                      LARRY_NATIVE_ROOT / "runtime_larry.py",
                      LARRY_NATIVE_ROOT / "author_contract.py",
                      LARRY_NATIVE_ROOT / "AUTHOR_SCHEDULE_FROZEN.json"))
    for name, module in modules.items():
        if module is None or not getattr(module, "__file__", None):
            raise RuntimeError(f"source module was not loaded for manifest: {name}")
        actual = Path(module.__file__).resolve()
        if actual != expected[name].resolve():
            raise RuntimeError(f"wrong source path for {name}: {actual}; expected {expected[name]}")
        paths.append(actual)
    result: dict[str, dict[str, str]] = {}
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"implementation source missing at manifest time: {path}")
        if path.name in result:
            raise RuntimeError(f"duplicate implementation basename in manifest: {path.name}")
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


def _load_job_inputs(args: argparse.Namespace,
                     device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Bundle-derived job inputs + provenance (resident fork: also the hot path).

    Verbatim extraction of the bundle half of the one-shot
    ``_load_runtime_inputs``: same validation (seed 42, profile-bound geometry,
    finite packed state, reference index), same tensor layout, same
    provenance shas. Called once at cold load (device="cpu", followed by the
    GGUF small-tensor half below) and once per served job.
    """
    sampler = json.loads((args.input_bundle / "sampler-manifest.json").read_text())
    bundle_geometry = sampler["geometry"]
    width = getattr(args, "width", int(bundle_geometry["width"]))
    height = getattr(args, "height", int(bundle_geometry["height"]))
    bundle_seed = sampler.get("seed")
    requested_seed = getattr(args, "seed", None)
    if type(bundle_seed) is not int or (requested_seed is not None and requested_seed != bundle_seed):
        raise ValueError("request seed and prepared sampler noise seed differ")
    if (int(bundle_geometry["width"]), int(bundle_geometry["height"])) != (width, height):
        raise ValueError("requested width/height differ from the prepared input bundle")
    profile = getattr(args, "profile", None)
    profile_config = getattr(args, "profile_config", None)
    if not profile_config:
        raise ValueError("resident job is missing its trusted recipe profile")
    geometry = i2v_contract_prod124f.resolve_request_geometry(
        width, height, profile_config, seed=bundle_seed)
    provenance = validate_i2v_bundle(args.input_bundle, args.refiner_manifest,
                                     args.refined_context, profile=profile,
                                     geometry=geometry, profile_config=profile_config)
    refs = load_reference_index(args.input_bundle)
    max_refs = profile_config.get("max_reference_images")
    if profile_config.get("task_family") == "ref2va" and not refs:
        raise ValueError("Ref2VA requires at least one reference image")
    if max_refs is not None and len(refs) > int(max_refs):
        raise ValueError(f"profile supports at most {int(max_refs)} reference images")
    text_tokens = int(provenance["text_tokens"])
    cond_tokens = int(provenance["condition_tokens"])
    latent_w, latent_h, latent_t = (int(bundle_geometry[k]) for k in ("latent_w", "latent_h", "latent_t"))
    if (latent_w, latent_h, latent_t, int(bundle_geometry["width"]), int(bundle_geometry["height"])) != (
            geometry["latent_w"], geometry["latent_h"], geometry["latent_t"], width, height):
        raise ValueError("input latent shape differs from the requested profile geometry")
    if sampler.get("seed_semantics") is not None:
        expected_seed_semantics = f"independent encoder-v3 PhiloxRNG seed-{bundle_seed} draw for {width}x{height}"
        if sampler["seed_semantics"] != expected_seed_semantics:
            raise ValueError("bundle noise must be prepared for this exact request shape")
    video_channels = int(sampler.get("video_channels", VIDEO_CHANNELS))
    audio_channels = int(sampler.get("audio_channels", AUDIO_CHANNELS))
    audio_length = int(sampler.get("audio_length", AUDIO_LENGTH))
    if video_channels != VIDEO_CHANNELS or audio_channels != AUDIO_CHANNELS or audio_length != AUDIO_LENGTH:
        raise ValueError("unexpected H3 video/audio channel or audio-length contract")
    if (int(bundle_geometry.get("frames", -1)) != i2v_contract_prod124f.FRAMES
            or int(bundle_geometry.get("fps", -1)) != i2v_contract_prod124f.FPS):
        raise ValueError("frame count or FPS differs from this resident lane")
    # Normalize the nested A-finalizer geometry to the existing probe contract;
    # consumers below operate only on this verified per-request copy.
    sampler = dict(sampler)
    sampler.update({"width": width, "height": height, "frames": int(bundle_geometry["frames"]),
                    "fps": int(bundle_geometry["fps"]), "latent_w": latent_w,
                    "latent_h": latent_h, "latent_t": latent_t,
                    "video_channels": video_channels, "audio_channels": audio_channels,
                    "audio_length": audio_length})
    sampler["_request_geometry"] = geometry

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
        "condition_sha256": _sha256_file(args.input_bundle / "context.bin"),
        "text_tags_sha256": _sha256_file(args.input_bundle / "text_tags.bin"),
        "refiner_manifest_sha256": _sha256_file(args.refiner_manifest),
        "refined_context_sha256": _sha256_file(args.refined_context),
        "seed": bundle_seed,
        "condition_fingerprint": provenance["condition_fingerprint"],
        "resolution": [width, height],
        "frames": int(bundle_geometry["frames"]), "fps": int(bundle_geometry["fps"]),
        "original_capture_shifts": {"video": sampler.get("sampling", {}).get("video_shift"),
                                    "audio": sampler.get("sampling", {}).get("audio_shift")},
        "refiner_comparison_scope": "TokenRefiner only; no 50-layer GGML hidden oracle",
        "refiner_provenance": provenance,
    }
    source_tensors = {
        "context": context, "text_tags": text_tags, "initial_sampler_state": packed_cpu,
        **ref_tensors,
    }
    _assert_finite(*source_tensors.values(), label="bundle-derived i2v job inputs")
    source["runtime_job_tensors"] = {name: {"shape": list(t.shape), "dtype": str(t.dtype),
                                            "bytes": int(t.numel() * t.element_size())}
                                     for name, t in source_tensors.items()}
    source["i2v_reference_count"] = len(refs)
    source["i2v_condition_tokens"] = cond_tokens
    source["text_tokens"] = text_tokens
    return source_tensors, source, sampler


def _load_runtime_inputs(base: Any, args: argparse.Namespace,
                         device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Cold-load form: bundle half via ``_load_job_inputs`` plus the GGUF
    small tensors (rope/patch/FinalLayer) that stay resident for the service
    lifetime."""
    source_tensors, source, sampler = _load_job_inputs(args, device)
    source_tensors.update({
        "inv_freq_cpu": _dense_tensor(base, "rope.inv_freq", "F32", (16,)).float(),
        "video_patch_weight_cpu": _dense_tensor(base, "video_patch_proj.weight", "F32", (HIDDEN, 96)).float(),
        "video_patch_bias_cpu": _dense_tensor(base, "video_patch_proj.bias", "F32", (HIDDEN,)).float(),
        "audio_patch_weight_cpu": _dense_tensor(base, "audio_patch_proj.weight", "F32", (HIDDEN, AUDIO_CHANNELS)).float(),
        "audio_patch_bias_cpu": _dense_tensor(base, "audio_patch_proj.bias", "F32", (HIDDEN,)).float(),
        "curve_table_cpu": _dense_tensor(base, "adaln_t_table", "F32", (1025, 8)).float(),
        "final_norm_cpu": _dense_tensor(base, "final_layer.norm.weight", "BF16", (HIDDEN,)).float(),
        "final_ada_weight_cpu": _dense_tensor(base, "final_layer.adaln_proj.linear.weight", "F16", (2 * HIDDEN, 8)).float(),
        "final_ada_bias_cpu": _dense_tensor(base, "final_layer.adaln_proj.linear.bias", "F16", (2 * HIDDEN,)).float(),
        "video_out_weight_cpu": _dense_tensor(base, "final_layer.video_out.weight", "F32", (VIDEO_CHANNELS * 4, HIDDEN)).float(),
        "video_out_bias_cpu": _dense_tensor(base, "final_layer.video_out.bias", "F32", (VIDEO_CHANNELS * 4,)).float(),
        "audio_out_weight_cpu": _dense_tensor(base, "final_layer.audio_out.weight", "F32", (AUDIO_CHANNELS, HIDDEN)).float(),
        "audio_out_bias_cpu": _dense_tensor(base, "final_layer.audio_out.bias", "F32", (AUDIO_CHANNELS,)).float(),
    })
    _assert_finite(*source_tensors.values(), label="source input/FinalLayer tensors")
    source["runtime_small_tensors"] = {name: {"shape": list(t.shape), "dtype": str(t.dtype),
                                                "bytes": int(t.numel() * t.element_size())}
                                       for name, t in source_tensors.items()
                                       if name.endswith("_cpu")}
    return source_tensors, source, sampler


def load_resident(args: argparse.Namespace) -> dict[str, Any]:
    """One-time resident load (Q4 arena + adapter + small tensors + 50 prepared
    layers) returning the sampler service dict with a per-job
    ``sample_once(job_args)`` closure. Body is the one-shot ``_run_gpu`` load
    half verbatim; the per-job output-dir freshness check moved into
    ``sample_once``."""
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        raise RuntimeError("run only inside the parent guard with one CUDA-visible device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one parent-selected visible GPU, got {torch.cuda.device_count()}")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    load_started = time.perf_counter()
    minimum_free = int(args.min_free_mib) * (1 << 20)
    reserve = int(args.resident_preflight_mib) * (1 << 20)
    if int(args.min_free_mib) < 256 or int(args.resident_preflight_mib) < 448:  # as-run parity: baseline 2107 sampled with reserve-448 (manifest memory.resident_preflight_mib=448, NOTES-QCACHE 5.3 signed-off); shared tree has since reverted to 512
        raise ValueError("retain the minimum 256MiB GPU floor and 512MiB preflight reserve")

    global _LARRY_PROFILE
    larry_mode = _is_larry_profile(args.profile_config)
    _LARRY_PROFILE = larry_mode
    if larry_mode:
        if int(args.profile_config.get("default_steps", 0)) != 6:
            raise ValueError("Larry v4-600 native profile is fixed to six steps")
        if float(args.profile_config.get("lora_scale", -1.0)) != 1.0:
            raise ValueError("Larry v4-600 native profile strength must be exactly 1.0")
        if (float(args.profile_config.get("video_shift", -1.0)) != 12.0
                or float(args.profile_config.get("audio_shift", -1.0)) != 3.0):
            raise ValueError("Larry v4-600 profile must match the author's 12/3 two-clock schedule")
        if float(VIDEO_SHIFT) != 12.0 or float(AUDIO_SHIFT) != 3.0:
            raise ValueError("resident audio bridge environment is not the Larry 12/3 schedule")
        if not isinstance(args.profile_config.get("adaln_grid"), dict):
            raise ValueError("Larry profile requires its pinned dynamic AdaLN grid asset")
        _install_larry_schedule(args.profile_config)

    ddr_before_mapping = _BASE._ddr_gate_snapshot()
    if ddr_before_mapping["available_bound_mib"] < MIN_DDR_BOUND_MIB:
        raise MemoryError("host physical DDR bound is below the original 8GiB floor")
    base = _BASE.load_base_gguf(args.gguf, args.q4_map)
    ddr_after_mapping = _BASE._ddr_gate_snapshot()
    if ddr_after_mapping["available_bound_mib"] < MIN_DDR_BOUND_MIB:
        raise MemoryError("host physical DDR bound fell below the original 8GiB floor after GGUF mapping")
    larry_folding = None
    if larry_mode:
        larry_folding_path = LARRY_NATIVE_ROOT / "folding.py"
        if Path(args.adapter_loader).resolve() != larry_folding_path.resolve():
            raise ValueError("Larry profile adapter loader does not point to the native folding module")
        adapter_module = _load_module(larry_folding_path, "h3_larry_v4600_native_folding")
        larry_folding = adapter_module
        if (Path(args.adapter).name != "minimax_h3_turbo_v4_step600_ema.safetensors"
                or str(args.profile_config.get("adapter_sha256")) != adapter_module.EXPECTED_SHA256
                or int(args.profile_config.get("adapter_bytes", -1)) != adapter_module.EXPECTED_BYTES):
            raise ValueError("Larry v4-600 asset identity differs from the pinned author file")
        if float(adapter_module.EFFECTIVE_SCALE) != float(args.profile_config["lora_scale"]):
            raise ValueError("Larry loader strength differs from the recipe profile")
        # The daemon already checked inode/size/SHA against the root asset
        # receipt. Direct one-shot debug hashes the adapter once before loading.
        receipt = (args.profile_config.get("asset_receipt_verified") or {}).get("adapter", {})
        receipt_ok = (receipt.get("sha256") == adapter_module.EXPECTED_SHA256
                      and int(receipt.get("bytes", -1)) == adapter_module.EXPECTED_BYTES
                      and Path(receipt.get("path", receipt.get("resolved", args.adapter))).resolve()
                      == Path(args.adapter).resolve())
        adapter_loader = adapter_module.LarryV4600Loader(
            args.adapter, verify_sha=not receipt_ok)
        # These validators live on the private _BASE module instance loaded by
        # this candidate; update only its function globals, never the shared file.
        validator_globals = _BASE.validate_adapter_layer.__globals__
        validator_globals["RANK"] = 64
        validator_globals["EFFECTIVE_SCALE"] = 1.0
    else:
        adapter_module = _BASE.load_official_loader(args.adapter_loader)
        # Bind receipt-verified values to the private old loader before its own
        # structure and SHA checks. The non-Larry path remains byte-compatible.
        adapter_module.EXPECTED_SHA256 = args.profile_config["adapter_sha256"]
        adapter_module.EXPECTED_SIZE = int(args.profile_config["adapter_bytes"])
        profile_scale = float(args.profile_config["lora_scale"])
        if not math.isclose(float(adapter_module.EFFECTIVE_SCALE), profile_scale, rel_tol=0, abs_tol=0):
            raise ValueError("LoRA loader strength differs from the recipe profile")
        if (adapter_module.EXPECTED_SHA256 != args.profile_config["adapter_sha256"]
                or int(adapter_module.EXPECTED_SIZE) != int(args.profile_config["adapter_bytes"])):
            raise ValueError("LoRA sidecar identity differs from the recipe asset receipt")
        adapter_loader = adapter_module.EightStepLoraLoader(args.adapter, verify_sha=True)

    source_cpu, source_provenance, sampler = _load_runtime_inputs(base, args, device="cpu")
    larry_grid_cpu = None
    larry_grid_manifest = None
    if larry_mode:
        larry_grid_cpu, larry_grid_manifest = _larry_runtime.load_silu_grid_cpu(args.profile_config)
        source_cpu["larry_silu_t_emb_grid_cpu"] = larry_grid_cpu
        source_provenance["larry_silu_t_emb_grid"] = dict(larry_grid_manifest)
        source_provenance.setdefault("runtime_small_tensors", {})["larry_silu_t_emb_grid_cpu"] = {
            "shape": list(larry_grid_cpu.shape), "dtype": str(larry_grid_cpu.dtype),
            "bytes": int(larry_grid_cpu.numel() * larry_grid_cpu.element_size())}
    latent_w, latent_h, latent_t = (int(sampler[k]) for k in ("latent_w", "latent_h", "latent_t"))
    ref_count = int(source_provenance["i2v_reference_count"])
    cond_tokens = int(source_provenance["i2v_condition_tokens"])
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
    for index in range(LAYERS):
        weights_cpu, views = _BASE.load_base_layer(base, index, device="cpu")
        q4_bytes += sum(int(view.nbytes) for view in views.values())
        base_small_bytes += _BASE._small_bytes(weights_cpu)
        base_layers_cpu.append((weights_cpu, views))
    if q4_bytes != 10_838_016_000:
        raise ValueError(f"unexpected resident Q4 payload {q4_bytes}")
    adapter_bytes = _BASE.expected_adapter_payload_bytes(adapter_module)
    expected_adapter_bytes = 665_190_400 if larry_mode else 1_330_380_800
    if adapter_bytes != expected_adapter_bytes:
        adapter_label = "Larry v4-600" if larry_mode else "official ref2v"
        raise ValueError(f"unexpected 50-layer {adapter_label} adapter payload {adapter_bytes}")
    adapter_modules = getattr(adapter_module, "MODULES", getattr(adapter_module, "MODULE_NAMES", ()))
    if any("final_layer" in str(name) for name in adapter_modules):
        raise ValueError("static matrix adapter unexpectedly contains a FinalLayer projection")

    larry_adaln_bytes = (_larry_runtime.dynamic_adaln_bytes(larry_folding)
                         if larry_mode else 0)

    input_static_bytes = sum(int(t.numel() * t.element_size()) for t in source_cpu.values())
    sampler_euler_workspace = 256 * (1 << 20)
    input_assembly_peak += sampler_euler_workspace
    preflight_total = (q4_bytes + adapter_bytes + larry_adaln_bytes
                       + base_small_bytes + input_static_bytes + input_assembly_peak)
    free_before = _BASE._gpu_free(device)
    _BASE.require_preflight_bytes(free_before, preflight_total, reserve,
                                  "resident model plus worst-step input assembly")

    q4_storage = torch.empty((q4_bytes,), dtype=torch.uint8, device=device)
    _BASE.require_preflight_bytes(_BASE._gpu_free(device), adapter_bytes + larry_adaln_bytes + base_small_bytes +
                                  input_static_bytes + input_assembly_peak, reserve,
                                  "adapter arena after resident Q4 arena")
    adapter_storage = torch.empty((adapter_bytes // 2,), dtype=torch.bfloat16, device=device)
    if larry_mode:
        _BASE.require_preflight_bytes(_BASE._gpu_free(device), larry_adaln_bytes,
                                      reserve, "Larry dynamic AdaLN factor arena")
        larry_adaln_layers, larry_final_adaln, larry_adaln_storage, larry_adaln_memory = (
            _larry_runtime.pack_dynamic_adaln(adapter_loader, larry_folding,
                                               torch=torch, device=device))
    else:
        larry_adaln_layers = larry_final_adaln = larry_adaln_storage = None
        larry_adaln_memory = {"factor_bytes": 0, "pair_count": 0}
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

    # Prepare only exact positive-zero AdaLN diffs. Replace each layer's base
    # W/b references in place so source and effective pairs are not retained
    # together. Nonzero/negative-zero diffs keep the original per-step merge.
    # The preceding construction loop leaves its final `weights` local bound;
    # drop it so replacement really releases the last source pair as well.
    del weights
    ada_preparer = EffectiveAdaLNPreparer(merge_curve_adaln)
    ada_prepare = {"layers_seen": 0, "cacheable_layers": 0, "fallback_layers": 0,
                   "positive_zero_eligible_layers": 0, "prepare_merge_attempts": 0,
                   "prepare_merge_calls": 0, "source_pair_bytes_replaced": 0,
                   "effective_pair_bytes": 0,
                   "prepare_scratch_preflight_bytes_per_layer": PREPARE_SCRATCH_BYTES,
                   "persistent_extra_bytes_after_replace": 0,
                   "minimum_free_before_layer_prepare_bytes": None}
    ada_prepare_start = time.perf_counter()
    def preflight_ada_prepare(layer_index: int, scratch_bytes: int) -> None:
        free = _BASE._guard_free(device, minimum_free,
                                 f"effective AdaLN layer {layer_index} preparation entry")
        current_min = ada_prepare["minimum_free_before_layer_prepare_bytes"]
        ada_prepare["minimum_free_before_layer_prepare_bytes"] = (
            free if current_min is None else min(int(current_min), free))
        _BASE.require_preflight_bytes(
            free, scratch_bytes, reserve,
            f"effective AdaLN layer {layer_index} merge scratch")

    for layer in resident_layers:
        layer_index = int(layer["index"])
        prepared = prepare_resident_layer_adaln(
            layer, layer_key=layer_index, preparer=ada_preparer,
            strength=1.0, device=device, preflight=preflight_ada_prepare)
        ada_prepare["layers_seen"] += 1
        if prepared["positive_zero_eligible"]:
            ada_prepare["positive_zero_eligible_layers"] += 1
            ada_prepare["prepare_merge_attempts"] += 1
            ada_prepare["prepare_merge_calls"] += 1
        if prepared["cacheable"]:
            ada_prepare["cacheable_layers"] += 1
            ada_prepare["source_pair_bytes_replaced"] += int(prepared["source_pair_bytes"])
            ada_prepare["effective_pair_bytes"] += int(prepared["effective_pair_bytes"])
        else:
            ada_prepare["fallback_layers"] += 1
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    ada_prepare["prepare_wall_seconds"] = time.perf_counter() - ada_prepare_start
    ada_prepare["allocator_empty_cache_after_replacement"] = True
    ada_prepare["free_bytes_after_all_layer_preparations"] = _BASE._gpu_free(device)
    ada_prepare["all_50_layer_references_replaced_or_fallback_preserved"] = (
        ada_prepare["layers_seen"] == LAYERS
    )

    adapter_loaded_bytes = adapter_offset = 0
    for index in range(LAYERS):
        adapter_cpu = adapter_loader.load_transformer_block(index, device="cpu")
        adapter_loaded_bytes += _BASE.validate_adapter_layer(adapter_module, adapter_cpu, index)
        adapter_gpu, adapter_offset = _BASE.resident_adapter_view(adapter_cpu, adapter_storage, adapter_offset)
        resident_layers[index]["adapter"] = adapter_gpu
        del adapter_cpu
    if adapter_loaded_bytes != adapter_bytes or adapter_offset * 2 != adapter_bytes:
        raise AssertionError("resident official adapter arena count mismatch")
    torch.cuda.synchronize(device)
    free_after_resident = _BASE._guard_free(device, minimum_free, "all resident Q4/LoRA layers")

    # Transfer every non-Q4 source tensor that will be used in all six calls
    # before closing GGUF. The six-step loop never reads or remaps GGUF.
    cpu_to_gpu_names = ("context", "text_tags", "initial_sampler_state", "inv_freq_cpu",
                        "video_patch_weight_cpu", "video_patch_bias_cpu",
                        "audio_patch_weight_cpu", "audio_patch_bias_cpu", "curve_table_cpu",
                        "final_norm_cpu", "final_ada_weight_cpu", "final_ada_bias_cpu",
                        "video_out_weight_cpu", "video_out_bias_cpu",
                        "audio_out_weight_cpu", "audio_out_bias_cpu") + tuple(
                            f"ref_latent_{index}_cpu" for index in range(ref_count))
    if larry_mode:
        cpu_to_gpu_names += ("larry_silu_t_emb_grid_cpu",)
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
    condition_latents = [input_gpu[f"ref_latent_{index}"] for index in range(ref_count)]
    initial_state_sha = source_provenance["packed_x_t_sha256"]
    if _tensor_sha256(current_state) != initial_state_sha:
        raise ValueError("resident initial sampler state differs from this request's prepared noise")
    curve_cache = input_gpu["curve_table"]

    fa_paths = sorted(__import__("glob").glob(args.fa_extension_glob))
    if len(fa_paths) != 1:
        raise FileNotFoundError(f"expected exactly one H3 flash-attention extension, found {fa_paths}")
    fa = _BASE.load_module(Path(fa_paths[0]), "_h3_flashattn_C")
    # Combo candidate: stage the private fa1-prefetch extension from this
    # candidate's own directory under its distinct module name. Canon is never
    # touched. A load failure is recorded and route B degrades to fold-only.
    fa1_path = HERE / "fa1" / (_combo.FA1_MODULE_NAME + ".cpython-311-powerpc64le-linux-gnu.so")
    fa1_sha = _sha256_file(fa1_path)
    if fa1_sha != _combo.FA1_SHA256_EXPECTED:
        raise RuntimeError(f"private fa1-prefetch extension hash mismatch: {fa1_path}")
    try:
        fa1 = _BASE.load_module(fa1_path, _combo.FA1_MODULE_NAME)
        _combo.bind_extensions(fa, fa1, str(fa1_path), fa1_sha)
    except BaseException as exc:  # exact error recorded; B falls back to canon
        _combo.FA1_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        _combo.CANON_FA_MODULE = fa
        _combo.FA1_PATH = str(fa1_path)
        _combo.FA1_SHA256 = fa1_sha
    ggml_helper = _BASE.load_ggml_helper(args.ggml_helper)
    q4_type = gguf.GGMLQuantizationType.Q4_K
    direct_f16_path = HERE / "lib/libh3_q4k_direct_f16_sm70.so"
    direct_f16_sha = _sha256_file(direct_f16_path)
    if direct_f16_sha != "37c57b650864da185457a063cf3b6d4b096d36d0a6db7f9cc025289db9a5ddac":
        raise RuntimeError("private direct-Q4_K-FP16 library hash mismatch")
    direct_f16_lib = ctypes.CDLL(str(direct_f16_path))
    direct_f16_decode = direct_f16_lib.h3_q4k_direct_to_f16_async
    direct_f16_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                  ctypes.c_int64, ctypes.c_void_p]
    direct_f16_decode.restype = ctypes.c_int
    direct_decode_counts = {"calls": 0, "elements": 0, "rows": 0}
    first_step_first_layer_checks: dict[tuple[int, int, int], dict[str, Any]] = {}
    active_call = {"step": None, "layer": None}
    weight_cache: dict[tuple[int, int, int], torch.Tensor] = {}
    weight_cache_names: dict[tuple[int, int, int], str] = {}
    ada_runtime_counts = {"resolve_calls": 0, "cached_pair_uses": 0,
                          "fallback_merge_calls": 0,
                          "curve_linear_calls": 0, "modulation_row_builds": 0}
    if larry_mode:
        ada_runtime_counts.update({"larry_delta_calls": 0, "larry_delta_rows": 0,
                                   "larry_delta_elements": 0,
                                   "larry_final_delta_calls": 0,
                                   "larry_final_delta_elements": 0})
    minimum_seen = _BASE._guard_free(device, minimum_free, "resident Q4/LoRA/input arena")
    # Resident fork: per-job mutable plumbing. sample_once() rebinds these via
    # nonlocal before every job (fresh trace lists/file, job-local minimum and
    # wall clock); between jobs record_trace is a no-op so idle evictions
    # cannot write anywhere.
    run_start: float | None = None
    step_trace: list[dict[str, Any]] = []
    state_trace: list[dict[str, Any]] = []
    trace_file: Any = None

    def record_trace(row: dict[str, Any]) -> None:
        if trace_file is None:
            return
        trace_file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        trace_file.flush()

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
            # Preserve the original conservative reservation contract even
            # though the direct decoder does not allocate an FP32 staging tile.
            stage_rows = min(int(args.decode_rows), rows)
            needed = rows * k * 2 + stage_rows * k * 4 + int(x.shape[0]) * rows * 4
            # Combo route B adds the fold temporaries (F32/F16 delta tiles
            # plus the BF16->F32 down-factor cast) to the same preflight.
            needed += _combo.fold_preflight_extra_bytes(name, rows, k)
            # The sampler's step_trace uses one-based denoiser call indices.
            check_rows = min(64, rows) if (active_call["step"] == 1 and active_call["layer"] == 0
                                                  and key not in first_step_first_layer_checks) else 0
            free = _BASE._gpu_free(device)
            if free < needed + reserve and len(weight_cache) > 0:
                # prod124f evict-on-pressure: reclaim completed decode caches
                # before failing. Correct by construction (a later cache miss
                # simply re-decodes from the resident Q4 arena); pass-2/MLP
                # pressure points hold only dead matrices (pass-1 q/k/v dense
                # tiles at the out_proj decode, the out dense tile at fc1).
                evicted = []
                for evict_key in [k for k in weight_cache if k != key]:
                    evicted.append(evict_key)
                    del weight_cache[evict_key]
                torch.cuda.empty_cache()
                free = _BASE._gpu_free(device)
                record_trace({"event": "q4_weight_cache_evict", "matrix": name,
                              "evicted": len(evicted), "free_before_evict_bytes": None,
                              "free_after_evict_bytes": int(free)})
            minimum_seen = min(minimum_seen, free)
            _BASE.require_preflight_bytes(free, needed, reserve,
                                          f"Q4 {name} direct decode/output allocation")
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
            # Combo route B: fold the official adapter's LoRA delta into the
            # freshly decoded FP16 rows once, before the tile is cached. The
            # per-chunk PDMD2 branch is bypassed upstream via pdmd2_lora=None.
            _combo.fold_dense16_branches(dense16, name, int(view.row_start), int(view.row_stop))
            weight_cache[key] = dense16
            weight_cache_names[key] = name
        else:
            needed = int(x.shape[0]) * rows * 4
            free = _BASE._gpu_free(device)
            if free < needed + reserve and len(weight_cache) > 0:
                # prod124f evict-on-pressure (cached-matrix output path): at
                # the out_proj mm the pass-1 q/k/v dense tiles are dead; at
                # fc2 the fc1 tile is dead. A miss re-decodes correctly.
                evicted = [ek for ek in weight_cache if ek != key]
                for ek in evicted:
                    del weight_cache[ek]
                torch.cuda.empty_cache()
                free = _BASE._gpu_free(device)
                record_trace({"event": "q4_weight_cache_evict", "matrix": name,
                              "path": "cached-output", "evicted": len(evicted),
                              "free_after_evict_bytes": int(free)})
            minimum_seen = min(minimum_seen, free)
            _BASE.require_preflight_bytes(free, needed, reserve,
                                          f"cached Q4 {name} output allocation")
        output = torch.mm(x.to(torch.float16), dense16.T, out_dtype=torch.float32)
        free = _BASE._gpu_free(device)
        minimum_seen = min(minimum_seen, free)
        if minimum_seen < minimum_free:
            raise MemoryError("GPU free memory fell below the retained 256MiB floor")
        return output

    def flash_attention(q: Any, k: Any, v: Any, **kwargs: Any):
        # Route A dispatches canon exactly as before; route B selects the
        # private fa1-prefetch extension (explicit fallback to canon if the
        # private .so failed to load). Both are timed with CUDA events.
        return _combo.dispatch_flash(fa, q, k, v, float(kwargs["softmax_scale"]),
                                     128, int(args.h3_query_tile))

    precision = sm70_fp16_tc_contract(torch)
    contexts = build_four_step_contexts()
    video_values = VIDEO_CHANNELS * latent_t * latent_h * latent_w
    audio_values = AUDIO_CHANNELS * 2 * AUDIO_LENGTH

    def model_call(raw_state: torch.Tensor, bridge_model_input: torch.Tensor,
                   context: Any, *, request_shape: tuple[int, int, int],
                   request_video_values: int, request_input_peak: int) -> torch.Tensor:
        nonlocal minimum_seen
        request_latent_w, request_latent_h, request_latent_t = request_shape
        step_start = time.perf_counter()
        active_call["step"] = int(context.step_index)
        ada_counts_before = dict(ada_runtime_counts)
        ddr_before_step = _BASE._ddr_gate_snapshot()
        if ddr_before_step["available_bound_mib"] < MIN_DDR_BOUND_MIB:
            raise MemoryError("host physical DDR bound below protected 8GiB floor")
        # Ported from h3-ref2va-720-4b runtime probe v3 (parity-verified,
        # STEP1_MEMORY_FIX_PARITY velocity/euler sha equal): the previous
        # denoiser call has returned; reclaim unreachable Python reference
        # cycles and caching-allocator pool pages before measuring this
        # step free VRAM. Live model weights, the current Euler state and
        # the reference tensors stay rooted. Without this the 124f run
        # loses ~1x hidden (977 MiB) at the step-1 boundary and the joint
        # qcache preflight fails there.
        torch.cuda.synchronize(device)
        _reclaim_before = {"free": int(torch.cuda.mem_get_info(device)[0]),
                           "allocated": int(torch.cuda.memory_allocated(device)),
                           "reserved": int(torch.cuda.memory_reserved(device))}
        _reclaim_collected = gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        _reclaim_after = {"free": int(torch.cuda.mem_get_info(device)[0]),
                          "allocated": int(torch.cuda.memory_allocated(device)),
                          "reserved": int(torch.cuda.memory_reserved(device))}
        record_trace({"event": "step_boundary_reclaim", "step": int(context.step_index),
                      "gc_collected_objects": _reclaim_collected,
                      "before": _reclaim_before, "after": _reclaim_after})
        free = _BASE._gpu_free(device)
        minimum_seen = min(minimum_seen, free)
        _BASE.require_preflight_bytes(free, request_input_peak, reserve,
                                      f"step {context.step_index} fresh input projection/RoPE")
        # Rebuild from the raw new sampler state each call. The input builder
        # performs audio sigma_a/sigma_v scaling exactly once for patch projection.
        sequence = prepare_h3_reference_input(
            refined_context=refined_context,
            packed_input=raw_state,
            text_tags=text_tags,
            inv_freq=input_gpu["inv_freq"],
            video_patch_weight=input_gpu["video_patch_weight"],
            audio_patch_weight=input_gpu["audio_patch_weight"],
            video_patch_bias=input_gpu["video_patch_bias"],
            audio_patch_bias=input_gpu["audio_patch_bias"],
            condition_latents=condition_latents,
            latent_shape_wht=request_shape,
            audio_length=AUDIO_LENGTH,
            video_t=float(context.h3_video_time),
            audio_t=float(context.h3_audio_time),
            video_channels=VIDEO_CHANNELS,
            audio_channels=AUDIO_CHANNELS,
            patch=PATCH,
            **({"audio_model_scale_override": float(context.audio_preprojection_scale)}
               if larry_mode else {}),
        )
        if not math.isclose(sequence.audio_model_scale,
                            float(context.audio_preprojection_scale),
                            rel_tol=1e-14, abs_tol=1e-15):
            raise ValueError("H3 sequence audio scale differs from official step context")
        if sequence.timestep_values != sorted(set(sequence.timestep_values)):
            raise ValueError("sequence timestep rows are not in stable source order")
        timestep_rows = list(sequence.timestep_values)
        if larry_mode:
            # Keep the author's torch.lerp operation order for Larry's nearest
            # AdaLN table lookup; the old path retains its original curve helper.
            _unused_curve, curve_meta = _curve_rows(curve_cache, timestep_rows)
            del _unused_curve
            curve_temb = _larry_author_contract.author_curve_rows(curve_cache, timestep_rows)
        else:
            curve_temb, curve_meta = _curve_rows(curve_cache, timestep_rows)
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
            if larry_mode:
                modulation_rows = _build_larry_layer_modulation(
                    layer, layer_index=index, curve_temb=curve_temb,
                    timestep_rows=timestep_rows,
                    larry_projection=larry_adaln_layers[index],
                    adaln_t_table=curve_cache,
                    silu_t_emb_grid=input_gpu["larry_silu_t_emb_grid"],
                    preparer=ada_preparer, counters=ada_runtime_counts,
                    device=device)
            else:
                modulation_rows = build_resident_layer_modulation(
                    layer, curve_temb, layer_key=index, hidden_size=HIDDEN,
                    preparer=ada_preparer, strength=1.0, device=device,
                    counters=ada_runtime_counts)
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
                pdmd2_lora=adapter,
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

        # FinalLayer uses the same per-time curve rows as blocks, but only
        # shift/scale pairs. The 8-step adapter has no FinalLayer projection.
        video_index = step_time_values.index(float(context.h3_video_time))
        audio_index = step_time_values.index(float(context.h3_audio_time))
        if (int(video_segment["modulation_row"]) != video_index or
                int(audio_segment["modulation_row"]) != audio_index):
            raise ValueError("FinalLayer source time rows differ from sequence modality time rows")
        vstart, vstop = int(video_segment["start"]), int(video_segment["end"])
        astart, astop = int(audio_segment["start"]), int(audio_segment["end"])
        final_flat = F.linear(curve_temb, input_gpu["final_ada_weight"],
                              input_gpu["final_ada_bias"])
        if larry_mode:
            final_delta = _larry_author_contract.author_larry_adaln_delta_rows(
                timestep_rows, curve_cache, input_gpu["larry_silu_t_emb_grid"],
                larry_final_adaln.down, larry_final_adaln.up,
                strength=1.0, apply_silu=False, output_dtype=final_flat.dtype,
                curve_temb=curve_temb)
            if tuple(final_delta.shape) != tuple(final_flat.shape):
                raise ValueError("Larry FinalLayer AdaLN delta geometry mismatch")
            final_flat = final_flat + final_delta
            if not bool(torch.isfinite(final_flat).all()):
                raise FloatingPointError("non-finite Larry FinalLayer AdaLN output")
            ada_runtime_counts["larry_final_delta_calls"] += 1
            ada_runtime_counts["larry_final_delta_elements"] += int(final_delta.numel())
        final_mods = final_flat.reshape(-1, 2, HIDDEN)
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
        final_velocity_bytes = (request_video_values + audio_values + packed_final_values) * 4
        _BASE.require_preflight_bytes(_BASE._gpu_free(device), final_velocity_bytes, reserve,
                                      f"step {context.step_index} final velocity packing")
        video_velocity = final_video_velocity(
            video_head, (1, VIDEO_CHANNELS, request_latent_t,
                         request_latent_h, request_latent_w), PATCH)
        audio_velocity_raw = -unpack_audio_rows(audio_head, channels=AUDIO_CHANNELS,
                                                length=AUDIO_LENGTH)
        packed_velocity = merge_video_audio_velocities(video_velocity, audio_velocity_raw)
        torch.cuda.synchronize(device)
        if tuple(packed_velocity.shape) != tuple(raw_state.shape) or not bool(torch.isfinite(packed_velocity).all()):
            raise FloatingPointError(f"step {context.step_index} FinalLayer output invalid")
        del video_head, audio_head, video_velocity, audio_velocity_raw
        elapsed_step = time.perf_counter() - step_start
        row = {"event": "denoiser_call_complete", "step": context.step_index,
               "sigma_video": context.sigma_video, "sigma_audio": context.sigma_audio,
               "video_t": context.h3_video_time, "audio_t": context.h3_audio_time,
               "audio_preprojection_scale": context.audio_preprojection_scale,
               "seconds": elapsed_step,
               "raw_sampler_state_sha256": _tensor_sha256(raw_state),
               "bridge_audio_scaled_input_sha256": _tensor_sha256(bridge_model_input),
               "raw_velocity_sha256": _tensor_sha256(packed_velocity),
               "tokens": int(hidden.shape[0]), "layers": len(layer_stats),
               "all_layers_finite": all(item["finite"] for item in layer_stats),
               "curve_rows": curve_meta,
               "final_layer_chunking": final_memory,
               "layer_seconds_sum": sum(item["seconds"] for item in layer_stats),
               "effective_adaln_counts_this_step": {
                   key: value - ada_counts_before[key]
                   for key, value in ada_runtime_counts.items()
               },
               "minimum_free_bytes_observed": minimum_seen,
               "host_ddr_bound_before_step_mib": ddr_before_step["available_bound_mib"]}
        step_trace.append(row)
        record_trace(row)
        return packed_velocity

    def reset_job_scratch() -> None:
        """Fault isolation between jobs: drop any decode/fold scratch a failed
        job left behind (cache entries are only ever inserted fully
        decoded+folded, so this is defensive, not corrective)."""
        weight_cache.clear()
        weight_cache_names.clear()
        torch.cuda.empty_cache()

    def sample_once(job_args: argparse.Namespace, *, nfe: int | None = None) -> dict[str, Any]:
        """Serve one job from the resident arena (hot path): re-validate and
        re-upload the bundle-derived inputs, then run the request-selected
        sampling tail with fresh trace lists, job-local minimum-seen/free
        probes and wall clock, writing outputs + manifest into
        ``job_args.output_dir``."""
        nonlocal current_state, refined_context, text_tags, condition_latents
        nonlocal initial_state_sha, source_provenance, ref_count, cond_tokens, text_tokens
        nonlocal sequence_tokens, video_tokens, input_assembly_peak
        nonlocal step_trace, state_trace, trace_file, minimum_seen, run_start
        nonlocal free_before, free_after_inputs, contexts
        nfe = resolve_nfe(nfe)
        if larry_mode and not 4 <= nfe <= 8:
            raise ValueError("Larry v4-600 native profile supports author 4-8 step requests")
        contexts = build_four_step_contexts(nfe)
        if job_args.output_dir.exists():
            raise FileExistsError(job_args.output_dir)
        if int(getattr(job_args, "chunk_tokens", args.chunk_tokens)) != int(args.chunk_tokens):
            raise ValueError("per-job chunk_tokens must equal the resident load-time value")
        ddr_pre_job = _BASE._ddr_gate_snapshot()
        if ddr_pre_job["available_bound_mib"] < MIN_DDR_BOUND_MIB:
            raise MemoryError("host physical DDR bound is below the original 8GiB floor (pre-job gate)")

        # --- hot input rebuild: bundle-derived tensors only ------------------
        job_cpu, job_source, job_sampler = _load_job_inputs(job_args, device="cpu")
        job_geometry = job_sampler.pop("_request_geometry")
        job_latent_w, job_latent_h, job_latent_t = (
            job_geometry[k] for k in ("latent_w", "latent_h", "latent_t"))
        job_video_values = VIDEO_CHANNELS * job_latent_t * job_latent_h * job_latent_w
        job_audio_values = AUDIO_CHANNELS * 2 * AUDIO_LENGTH
        job_ref_count = int(job_source["i2v_reference_count"])
        hot_names = ("context", "text_tags", "initial_sampler_state") + tuple(
            f"ref_latent_{index}_cpu" for index in range(job_ref_count))
        live_refs = {name.removesuffix("_cpu") for name in hot_names}
        for name in [n for n in input_gpu if n.startswith("ref_latent_") and n not in live_refs]:
            del input_gpu[name]
        for name in hot_names:
            tensor = job_cpu[name]
            _BASE.require_preflight_bytes(_BASE._gpu_free(device),
                                          int(tensor.numel() * tensor.element_size()), reserve,
                                          f"resident hot input tensor {name}")
            input_gpu[name.removesuffix("_cpu")] = tensor.to(device=device).contiguous()
        del job_cpu
        torch.cuda.synchronize(device)
        free_after_inputs = _BASE._guard_free(device, minimum_free,
                                              "resident inputs and FinalLayer weights")

        refined_context = input_gpu["context"]
        text_tags = input_gpu["text_tags"]
        condition_latents = [input_gpu[f"ref_latent_{index}"] for index in range(job_ref_count)]
        source_provenance = job_source
        ref_count = job_ref_count
        cond_tokens = int(job_source["i2v_condition_tokens"])
        text_tokens = int(job_source["text_tokens"])
        sequence_tokens = text_tokens + cond_tokens + 2 * AUDIO_LENGTH + job_latent_t * (job_latent_h // 2) * (job_latent_w // 2)
        video_tokens = job_latent_t * (job_latent_h // 2) * (job_latent_w // 2) + cond_tokens
        job_packed_values = int(job_sampler["video_channels"]) * job_latent_w * job_latent_h * job_latent_t + AUDIO_CHANNELS * 2 * AUDIO_LENGTH
        job_input_peak = _input_assembly_peak_bytes(
            sequence_tokens, video_tokens, 2 * AUDIO_LENGTH, job_video_values,
            job_audio_values, job_packed_values) + 256 * (1 << 20)
        del job_sampler

        current_state = input_gpu.pop("initial_sampler_state")
        initial_state_sha = source_provenance["packed_x_t_sha256"]
        if _tensor_sha256(current_state) != initial_state_sha:
            raise ValueError("resident initial sampler state differs from this request's prepared noise")

        step_trace = []
        state_trace = []
        free_before = _BASE._gpu_free(device)
        minimum_seen = free_before
        run_start = time.perf_counter()
        trace_path = job_args.output_dir / "step_trace.jsonl"
        job_args.output_dir.mkdir(parents=True)
        trace_file = trace_path.open("x", encoding="utf-8")

        record_trace({"event": "run_start", "schema": "h3-seed42-native%dx%dx124f-%dstep-resident-i2v-v1" % (source_provenance["resolution"][0], source_provenance["resolution"][1], nfe),
                      "seed": source_provenance["seed"], "initial_state_sha256": initial_state_sha,
                      "input_provenance": source_provenance,
                      "i2v": {"reference_count": ref_count, "condition_tokens": cond_tokens,
                              "condition_time_step": 0.999,
                              "sequence_tokens": int(sequence_tokens)},
                      "q4_expected_sha256": _BASE.Q4_SHA256,
                      "q4_sha_recomputed": q4_file_sha_recomputed,
                      "adapter_sha256": _BASE.ADAPTER_SHA256,
                      "steps": len(contexts)})

        # module-level callback context lists are established in build_step_contexts;
        # the step callback commits the fresh Euler state before the next call.
        def step_callback(context: Any, state_after: torch.Tensor) -> None:
            if not bool(torch.isfinite(state_after).all()):
                raise FloatingPointError(f"non-finite packed state after Euler step {context.step_index}")
            record = {"event": "euler_update_complete", "step": context.step_index,
                      "sigma_video": context.sigma_video,
                      "sigma_video_next": contexts[context.step_index].sigma_video
                          if context.step_index < len(contexts) else 0.0,
                      "state_after_euler_sha256": _tensor_sha256(state_after),
                      "finite": True}
            ddr_after_step = _BASE._ddr_gate_snapshot()
            if ddr_after_step["available_bound_mib"] < MIN_DDR_BOUND_MIB:
                raise MemoryError("host physical DDR bound below protected 8GiB floor after Euler step")
            record["host_ddr_bound_after_euler_mib"] = ddr_after_step["available_bound_mib"]
            state_trace.append(record)
            record_trace(record)

        # `run_resident_h3_fourstep` updates its raw-state cursor only after this
        # callback; each next model_call therefore receives the new Euler state.
        try:
            def request_model_call(raw_state: torch.Tensor, model_input: torch.Tensor,
                                   context: Any) -> torch.Tensor:
                return model_call(raw_state, model_input, context,
                                  request_shape=(job_latent_w, job_latent_h, job_latent_t),
                                  request_video_values=job_video_values,
                                  request_input_peak=job_input_peak)

            result = run_resident_h3_fourstep(
                request_model_call, current_state,
                video_values=job_video_values, audio_values=job_audio_values,
                nfe=nfe,
                video_channels=VIDEO_CHANNELS, channel_axis=1,
                step_callback=step_callback,
            )
            final_packed = result.packed_final_latent
            video_latent, audio_latent = split_packed_latents(
                final_packed, video_values=job_video_values, audio_values=job_audio_values,
                video_shape=(1, VIDEO_CHANNELS, job_latent_t, job_latent_h, job_latent_w),
                audio_shape=(1, AUDIO_CHANNELS, 2, AUDIO_LENGTH),
            )
            if not (bool(torch.isfinite(video_latent).all()) and bool(torch.isfinite(audio_latent).all())):
                raise FloatingPointError("final video/audio latent contains non-finite values")
            video_info = _BASE._write_f32(job_args.output_dir / "video_latent.f32", video_latent)
            audio_info = _BASE._write_f32(job_args.output_dir / "audio_latent.f32", audio_latent)
            packed_info = _BASE._write_f32(job_args.output_dir / "packed_final_latent.f32", final_packed)
            trace_file.close()
            trace_sha = _sha256_file(trace_path)
            final_gate = _BASE._ddr_gate_snapshot()
            adapter_peft_manifest = ({
                "family": "Larry v4-600 EMA",
                "rank": 64,
                "alpha": None,
                "effective_scale": 1.0,
                "safetensors_application": "W_eff = W + lora_B @ lora_A",
                "strength": 1.0,
                "static_modules_per_transformer_block": 4,
                "dynamic_adaln_pairs": 51,
            } if larry_mode else {
                "alpha": 8, "rank": 128,
                "effective_scale": float(args.profile_config["lora_scale"]),
            })
            schedule_name = (
                f"Larry v4-600 author SimpleScheduler {nfe}-NFE; pinned ModelSamplingAV shifts 12/3"
                if larry_mode else
                f"sd.cpp {nfe}-NFE SimpleScheduler; H3 shifts video={VIDEO_SHIFT:g}/audio={AUDIO_SHIFT:g}"
            )
            manifest = {
                "schema": "h3-seed42-native%dx%dx124f-%dstep-resident-sampler-v1" % (source_provenance["resolution"][0], source_provenance["resolution"][1], nfe),
                "status": f"REAL_{nfe}STEP_SAMPLER_{nfe}_CALLS_COMPLETE_QUALITY_UNVERIFIED",
                "scope": f"one complete {nfe}-NFE resident H3 DiT+FinalLayer+Euler path; no VAE/video decode",
                "generation_parameters": _generation_parameters(
                    job_args, args, source_provenance, ref_count, result.model_calls,
                    _BASE.Q4_SHA256, _BASE.ADAPTER_SHA256),
                "implementation": _implementation_sources(),
                "schedule": {"name": schedule_name + "; terminal zero is boundary only",
                             "frozen_author_schedule": larry_mode,
                             "schedule_source": str(LARRY_NATIVE_ROOT / "AUTHOR_SCHEDULE_FROZEN.json") if larry_mode else None,
                             "contexts": [{"step": c.step_index, "sigma_video": c.sigma_video,
                                           "sigma_audio": c.sigma_audio, "video_t": c.h3_video_time,
                                           "audio_t": c.h3_audio_time,
                                           "audio_preprojection_scale": c.audio_preprojection_scale,
                                           "audio_carrier_scale": c.audio_carrier_scale}
                                          for c in result.contexts],
                             "video_sigma_boundaries": list(result.video_sigma_boundaries),
                             "model_calls": result.model_calls},
                "source": {**source_provenance,
                           "native_target_resolution": source_provenance["resolution"],
                           "input_noise_is_shape_specific": True,
                           "input_noise_seed": source_provenance["seed"],
                           "downstream_crop_top_bottom_8rows_to_1280x720": False},
                "i2v": {"mode": "encoder-v3 MiniMaxH3ReferenceKind::IMAGE Ref2VA condition tokens",
                        "reference_count": ref_count,
                        "condition_tokens": cond_tokens,
                        "condition_time_step": 0.999,
                        "condition_latent_layout": "[w,h,t=1,c] GGML-contiguous F32, visual-noised",
                        "visual_noise": f"latent*0.999 + PhiloxRNG(seed={source_provenance['seed']})*0.001 (encoder-v3 add_visual_noise)",
                        "sequence_tokens": int(sequence_tokens),
                        "reference_sources": source_provenance["refiner_provenance"]["reference_sources"],
                        "text_tokens": int(source_provenance["text_tokens"])},
                "weights": {"q4_base_path": str(args.gguf), "q4_base_bytes": int(args.gguf.stat().st_size),
                            "q4_base_expected_sha256": _BASE.Q4_SHA256, "q4_base_sha_recomputed": False,
                            "q4_map_sha256": _sha256_file(args.q4_map),
                            "adapter_path": str(args.adapter), "adapter_sha256": _BASE.ADAPTER_SHA256,
                            "adapter_file_sha256": _BASE.ADAPTER_SHA256,
                            "adapter_loader": str(args.adapter_loader),
                            "adapter_peft": adapter_peft_manifest,
                            "adapter_scale": float(args.profile_config["lora_scale"]),
                            "main_transformer_layers": LAYERS,
                            "resident_q4_bytes": q4_bytes, "resident_main_lora_bytes": adapter_bytes,
                            "resident_dynamic_adaln_factor_bytes": int(larry_adaln_memory.get("factor_bytes", 0)),
                            "resident_dynamic_adaln_pairs": int(larry_adaln_memory.get("pair_count", 0)),
                            "resident_larry_silu_grid": larry_grid_manifest,
                            "resident_small_tensor_bytes": base_small_bytes + input_static_bytes,
                            "owner_key_count": len(owner_keys), "owner_keys_unique": True,
                            "final_layer_lora_loaded": bool(larry_mode),
                            "q4_decoder": {"path": "direct resident Q4_K to FP16 CUDA; separate torch.mm",
                                           "library": str(direct_f16_path),
                                           "library_sha256": direct_f16_sha,
                                           "decode_calls": direct_decode_counts["calls"],
                                           "decoded_rows": direct_decode_counts["rows"],
                                           "decoded_elements": direct_decode_counts["elements"],
                                           "first_step_first_layer_small_row_checks": list(first_step_first_layer_checks.values()),
                                           "first_step_first_layer_checks_all_bitwise_equal": bool(first_step_first_layer_checks) and all(v["fp16_bitwise_equal"] for v in first_step_first_layer_checks.values()),
                                           "activations_quantized": False,
                                           "dequant_gemm_fused": False}},
                "effective_adaln": {
                    "preparation": ada_prepare,
                    "runtime_counts": ada_runtime_counts,
                    "larry_dynamic_correction_enabled": bool(larry_mode),
                    "larry_dynamic_correction_contract": ({
                        "strength": 1.0,
                        "application": "(B * strength) @ (A @ author_silu_t_emb_row)",
                        "apply_silu": False,
                        "main_block_pairs": 50,
                        "final_layer_pairs": 1,
                        "factor_arena_bytes": int(larry_adaln_memory.get("factor_bytes", 0)),
                        "grid": larry_grid_manifest,
                        "applied_before_modulation_reshape": True,
                        "applied_before_final_layer_reshape": True,
                    } if larry_mode else None),
                    "merge_curve_adaln_replaced_at_real_step_loop_callsite": True,
                    "curve_projection_per_layer_per_step_retained": True,
                    "positive_zero_only_cache": True,
                    "nonzero_or_negative_zero_uses_original_merge_fallback": True,
                    "cached_source_pair_references_replaced_layers": ada_prepare["cacheable_layers"],
                    "fallback_source_pair_references_retained_layers": ada_prepare["fallback_layers"],
                    "persistent_extra_after_source_reference_replacement_bytes": 0,
                    "transient_preparation_preflight_bytes_per_layer": PREPARE_SCRATCH_BYTES,
                    "one_layer_gpu_component_evidence_only": True,
                    "full_sampler_ada_cache_gpu_result_not_measured": True,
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
                              "previous_hidden_reused": False,
                              "audio_model_input_built_once_from_raw_state_per_call": True,
                              "bridge_audio_scaled_copy_used_only_for_carrier_conversion": True,
                              "audio_velocity_conversion_count": 1,
                              "terminal_audio_process_latent_out_count": 1,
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
                           "host_ddr_pre_job": ddr_pre_job,
                           "host_ddr_after_sampler": final_gate,
                           "host_ddr_floor_mib": MIN_DDR_BOUND_MIB},
                "outputs": {"video_latent": video_info, "audio_latent": audio_info,
                            "packed_final_latent": packed_info},
                "resident_service": {
                    "schema": "h3-native1344-4step124f-resident-service-job-v1",
                    "served_from_resident_arena": True,
                    "hot_input_reupload": True,
                    "load_time_memory_keys_are_cold_load_values": True,
                    "runtime_counters_cumulative_across_jobs": True,
                    "first_step_first_layer_checks_cumulative_across_jobs": True,
                    "job_output_dir": str(job_args.output_dir)},
                "verification": {"gpu_execution": True, "model_calls_match_request": result.model_calls == nfe,
                                 "all_50_layers_per_step": all(row["layers"] == LAYERS for row in step_trace),
                                 "step_states_finite": all(row["finite"] for row in state_trace),
                                 "full_4step_GGML_oracle_available": False,
                                 "decoded_video_quality": False, "audio_quality": False,
                                 "vae_executed": False, "240_second_target_verified": False},
            }
            manifest_path = job_args.output_dir / "manifest.json"
            with manifest_path.open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path),
                              "video_latent": video_info, "audio_latent": audio_info,
                              "seconds": manifest["execution"]["seconds"]}, indent=2), flush=True)
            return manifest
        except Exception as exc:
            if not trace_file.closed:
                trace_file.close()
            partial = {"schema": "h3-seed42-native%dx%dx124f-%dstep-resident-sampler-v1" % (source_provenance["resolution"][0], source_provenance["resolution"][1], nfe),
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
            partial_path = job_args.output_dir / "manifest.partial.json"
            if not partial_path.exists():
                partial_path.write_text(json.dumps(partial, indent=2, allow_nan=False) + "\n")
            raise

    service = {
        "schema": "h3-native1344-4step124f-resident-service-v1",
        "sample_once": sample_once,
        "reset_job_scratch": reset_job_scratch,
        "load_args": {key: str(value) for key, value in vars(args).items()},
        "load_stats": {
            "load_wall_seconds": time.perf_counter() - load_started,
            "gpu_free_before_bytes": free_before,
            "gpu_free_after_resident_bytes": free_after_resident,
            "gpu_free_after_static_inputs_bytes": free_after_inputs,
            "gpu_minimum_free_bytes": minimum_seen,
            "host_ddr_before_mapping": ddr_before_mapping,
            "host_ddr_after_mapping": ddr_after_mapping,
            "host_ddr_after_q4_mmap_close": ddr_after_mmap_close,
            "resident_q4_bytes": q4_bytes,
            "resident_main_lora_bytes": adapter_bytes,
            "resident_dynamic_adaln_factor_bytes": int(larry_adaln_memory.get("factor_bytes", 0)),
            "resident_dynamic_adaln_pairs": int(larry_adaln_memory.get("pair_count", 0)),
            "resident_larry_silu_grid_file_bytes": int((larry_grid_manifest or {}).get("file_bytes", 0)),
            "resident_small_tensor_bytes": base_small_bytes + input_static_bytes,
            "owner_key_count": len(owner_keys),
            "effective_adaln_preparation": ada_prepare,
            "larry_dynamic_adaln_resident": larry_adaln_memory,
            "preflight_reserve_bytes": reserve,
            "minimum_free_bytes": minimum_free,
        },
        "runtime_counters": {"direct_decode": direct_decode_counts,
                             "ada_runtime": ada_runtime_counts,
                             "first_step_first_layer_checks": first_step_first_layer_checks},
        "device": device,
    }
    return service


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--refined-context", type=Path, default=DEFAULT_REFINED)
    parser.add_argument("--refiner-manifest", type=Path, default=DEFAULT_REFINER_MANIFEST)
    parser.add_argument("--profile", default=os.environ.get("H3_PROFILE"))
    parser.add_argument("--width", type=int, default=i2v_contract_prod124f.WIDTH)
    parser.add_argument("--height", type=int, default=i2v_contract_prod124f.HEIGHT)
    parser.add_argument("--pixel-budget", type=int,
                        default=int(os.environ.get("H3_PROFILE_MAX_PIXELS", "0")))
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--q4-map", type=Path, default=DEFAULT_Q4_MAP)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--adapter-loader", type=Path, default=DEFAULT_ADAPTER_LOADER)
    parser.add_argument("--ggml-helper", type=Path, default=DEFAULT_GGML_HELPER)
    parser.add_argument("--fa-extension-glob", default=DEFAULT_FA_GLOB)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="debug one-shot: load resident, run exactly one job into this dir")
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--decode-rows", type=int, default=1024)
    parser.add_argument("--h3-query-tile", type=int, choices=(64, 128), default=128)
    parser.add_argument("--resident-preflight-mib", type=int, default=512)
    parser.add_argument("--min-free-mib", type=int, default=256)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.chunk_tokens <= 0 or args.decode_rows <= 0:
        raise ValueError("chunk-token and decode-row sizes must be positive")
    if args.output_dir is None:
        raise SystemExit(
            "resident-service probe fork: no standalone __main__ sampler; run under "
            "resident_sampler_daemon.py (or pass --output-dir for a single-job cold debug)")
    service = load_resident(args)
    service["sample_once"](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

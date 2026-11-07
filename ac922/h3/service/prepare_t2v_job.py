#!/usr/bin/env python3
"""Prepare one Larry pure-text H3 bundle for the existing native sampler.

The request encoder receives prompt text only. This helper deliberately writes
and preserves the raw ClipProj condition as little-endian F32 [tokens,5120],
uses the existing production CPU sigma-one capture, then runs the existing
Larry TokenRefiner over the requested FL2VA Q4 base. It never starts the main
DiT sampler or a VAE decode.

Run --execute only as a child of the existing physical-GPU2 guard. The no-arg
mode is a plan-only check and does not touch CUDA.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import sys
from typing import Any


PROFILE_ID = "larry-t2v544"
GPU2_UUID = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"
FL2VA_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
LARRY_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
LARRY_BYTES = 779_849_816
GEOMETRY = {"width": 544, "height": 960, "frames": 124, "fps": 24,
            "steps": 6, "seed": 44}
CFG = 1.0
LORA_STRENGTH = 1.0
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
CONDITION_WIDTH = 5120
REFINER_WIDTH = 5376
STATIC_REFINER_PAIRS = 8
STATIC_REFINER_MODULES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
EXACT_DIALOGUE = "man what can i say, manba out."
DEFAULT_ROOT = Path("/home/debian/research/h3-fleet-20261102")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_request(request: dict[str, Any]) -> dict[str, int | float]:
    """Lock this trial to one portrait, six-step, zero-reference T2V request."""
    profile = request.get("profile_id", request.get("profile", PROFILE_ID))
    if profile != PROFILE_ID:
        raise ValueError(f"request profile must be {PROFILE_ID}")
    mode = request.get("task", request.get("task_mode", request.get("mode", "T2V")))
    if str(mode).upper() != "T2V":
        raise ValueError("this input path accepts only text-to-video requests")
    refs = request.get("refs", request.get("references", []))
    if not isinstance(refs, list) or refs:
        raise ValueError("pure-text T2V requires an explicit empty reference list")
    if "references" in request and request["references"] != []:
        raise ValueError("references must remain empty for the T2V route")

    actual: dict[str, int | float] = {
        "width": int(request["width"]),
        "height": int(request["height"]),
        "frames": int(request.get("frames", 124)),
        "fps": int(request.get("fps", 24)),
        "steps": int(request.get("steps", request.get("nfe", 6))),
        "seed": request["seed"],
        "cfg": float(request.get("cfg", CFG)),
        "lora_strength": float(request.get("lora_strength", LORA_STRENGTH)),
        "video_shift": float(request.get("video_shift", VIDEO_SHIFT)),
        "audio_shift": float(request.get("audio_shift", AUDIO_SHIFT)),
    }
    if type(actual["seed"]) is not int:
        raise ValueError("seed must be an integer")
    expected = {**GEOMETRY, "cfg": CFG, "lora_strength": LORA_STRENGTH,
                "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT}
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(f"{key}={actual[key]!r}; this trial is pinned to {value!r}")
    if request.get("scheduler", "simple").lower() != "simple":
        raise ValueError("Larry v4-600 uses the frozen author Simple schedule")
    return actual


def validate_prompt(prompt: Path) -> str:
    text = Path(prompt).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("director prompt is empty")
    if text.lower().count(EXACT_DIALOGUE) != 1:
        raise ValueError("director prompt must contain the exact requested spoken line once")
    return text


def cpu_contract_check() -> dict[str, Any]:
    valid = {"profile_id": PROFILE_ID, "task": "T2V", "refs": [],
             **GEOMETRY, "cfg": CFG, "lora_strength": LORA_STRENGTH,
             "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT,
             "scheduler": "simple"}
    selected = validate_request(valid)
    try:
        validate_request({**valid, "refs": ["forbidden.png"]})
    except ValueError:
        rejects_reference = True
    else:
        rejects_reference = False
    try:
        validate_request({**valid, "width": 960})
    except ValueError:
        rejects_wrong_geometry = True
    else:
        rejects_wrong_geometry = False
    if not rejects_reference or not rejects_wrong_geometry:
        raise AssertionError("T2V request contract did not reject an image or wrong shape")
    sampler_contract = _synthetic_empty_reference_sampler_check()
    return {"status": "PASS", "profile_id": PROFILE_ID,
            "mode": "T2V", "reference_count": 0,
            "geometry": {key: selected[key] for key in GEOMETRY},
            "rejects_nonempty_refs": rejects_reference,
            "rejects_wrong_geometry": rejects_wrong_geometry,
            "native_sampler_empty_reference_contract": sampler_contract}


def _synthetic_empty_reference_sampler_check() -> dict[str, Any]:
    """Exercise the existing CPU sampler contract with an empty ref list.

    Payloads are tiny synthetic zeros and are never treated as generated model
    output. This proves only the manifest/no-reference contract path.
    """
    module_path = (Path(__file__).resolve().parents[2]
                   / "h3-fleet-20261102/larry-native/candidate/i2v_contract_prod124f.py")
    spec = importlib.util.spec_from_file_location("larry_t2v544_contract_check", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(module_path)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    values = validate_request({"profile_id": PROFILE_ID, "task": "T2V", "refs": [],
                               **GEOMETRY, "cfg": CFG, "lora_strength": LORA_STRENGTH,
                               "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT})
    latent_w, latent_h, latent_t = 34, 60, 37
    profile_config = {"profile": PROFILE_ID, "task_family": "ref2va",
                      "min_pixels": 544 * 960, "max_pixels": 544 * 960,
                      "base": {"sha256": FL2VA_SHA256},
                      "lora": {"sha256": LARRY_SHA256}, "lora_scale": 1.0}
    geometry = contract.resolve_request_geometry(544, 960, profile_config, 44)

    with tempfile.TemporaryDirectory(prefix="larry-t2v544-contract-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        prompt = bundle / "effective-prompt.txt"
        prompt.write_text("synthetic CPU contract fixture\n", encoding="utf-8")
        prompt_sha = sha256_file(prompt)
        identity, fingerprint = _source_identity(
            prompt_sha=prompt_sha, width=544, height=960, seed=44)
        write_json(bundle / "condition-identity.json", identity)
        (bundle / "ref-latents.json").write_text(
            json.dumps({"references": []}), encoding="utf-8")
        (bundle / "context.bin").write_bytes(bytes(CONDITION_WIDTH * 4))
        (bundle / "text_tags.bin").write_bytes(bytes(4))
        (bundle / "encoder_token_ids.i32").write_bytes(bytes(4))
        (bundle / "encoder_qwen_positions.i32").write_bytes(bytes(16))
        packed_bytes = 25 * latent_w * latent_h * latent_t * 4
        (bundle / "packed_input.bin").write_bytes(bytes(packed_bytes))
        os.link(bundle / "packed_input.bin", bundle / "model_input.bin")
        (bundle / "sampler-cpu-capture-manifest.json").write_text(json.dumps({
            "width": 544, "height": 960, "frames": 124, "fps": 24,
            "steps": 6, "seed": 44, "sigma0": 1.0,
            "model_forward": False, "vae_forward": False,
            "video_channels": 24, "audio_channels": 32, "audio_length": 207,
        }), encoding="utf-8")
        refined = bundle / "refiner/refined_context.f32"
        refined.parent.mkdir()
        refined.write_bytes(bytes(REFINER_WIDTH * 4))
        refiner_manifest_path = refined.parent / "manifest.json"
        refiner_manifest = {
            "finite": True, "input_condition": {"synthetic": True},
            "identity": identity, "condition_identity": identity,
            "condition_fingerprint": fingerprint,
            "weights": {"family": "Ref2V", "dit_sha256": FL2VA_SHA256,
                        "adapter_sha256": LARRY_SHA256, "effective_scale": 1.0},
            "output_sha256": sha256_file(refined),
        }
        write_json(refiner_manifest_path, refiner_manifest)
        file_records = {}
        for name in ("context.bin", "text_tags.bin", "packed_input.bin", "model_input.bin"):
            path = bundle / name
            file_records[name] = {"bytes": path.stat().st_size,
                                  "sha256": sha256_file(path)}
        sampler = {
            "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
            "profile_id": PROFILE_ID, "task_family": "Ref2VA",
            "task": "T2V", "conditioning_mode": "text_only",
            "geometry": {"width": 544, "height": 960, "frames": 124, "fps": 24,
                         "latent_w": latent_w, "latent_h": latent_h, "latent_t": latent_t},
            "seed": 44,
            "capture": {"model_forward": False, "vae_forward": False,
                        "request_geometry_noise": True},
            "prompt": {"sha256": prompt_sha}, "prompt_sha256": prompt_sha,
            "condition_identity": identity, "condition_fingerprint": fingerprint,
            "identity": identity,
            "base_model": {"sha256": FL2VA_SHA256},
            "lora": {"sha256": LARRY_SHA256, "scale": 1.0},
            "reference_count": 0, "refiner_manifest_sha256": sha256_file(refiner_manifest_path),
            "bundle_files": file_records,
        }
        write_json(bundle / "sampler-manifest.json", sampler)
        report = contract.validate_i2v_bundle(
            bundle, refiner_manifest_path, refined, profile=PROFILE_ID,
            geometry=geometry, profile_config=profile_config)
        if report.get("condition_references") != 0:
            raise AssertionError("native contract did not preserve the empty reference list")
        return {"status": "PASS", "synthetic_fixture": True,
                "condition_references": report["condition_references"],
                "text_tokens": report["text_tokens"],
                "profile": report["profile"]}


def _validate_assets(root: Path, runtime: dict[str, Any], args) -> dict[str, Any]:
    dit = args.dit.resolve(strict=True)
    adapter = args.adapter.resolve(strict=True)
    q4_map = Path(runtime["dit_runtime"]["q4_map"]).resolve(strict=True)
    receipt_path = root / "fasth3/candidate/CPU_ASSETS_FL2VA_T2VA.json"
    receipt = read_json(receipt_path)
    files = receipt.get("files", {})
    if receipt.get("status") != "CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED" or receipt.get("base_branch") != "FL2VA":
        raise ValueError("FL2VA CPU asset receipt is not a passing FL2VA binding")
    if (Path(files.get("dit", {}).get("path", "")).resolve() != dit
            or files.get("dit", {}).get("sha256") != FL2VA_SHA256
            or int(files.get("dit", {}).get("bytes", -1)) != dit.stat().st_size
            or dit.stat().st_size != 11_420_663_904):
        raise ValueError("FL2VA base does not match its existing full-file CPU receipt")
    q4_record = files.get("q4_map", {})
    if (Path(q4_record.get("path", "")).resolve() != q4_map
            or q4_record.get("sha256") != runtime["dit_runtime"]["q4_map_sha256"]
            or sha256_file(q4_map) != q4_record.get("sha256")):
        raise ValueError("FL2VA Q4 map differs from the existing CPU asset receipt")

    larry_receipt = read_json(root / "larry-assets/ASSET_RECEIPT.json")
    larry_record = larry_receipt.get("lora", {})
    if (larry_record.get("publisher_sha256") != LARRY_SHA256
            or int(larry_record.get("header_inspection", {}).get("bytes", -1)) != LARRY_BYTES
            or adapter.stat().st_size != LARRY_BYTES):
        raise ValueError("Larry v4-600 asset does not match its pinned author receipt")
    if sha256_file(adapter) != LARRY_SHA256:
        raise ValueError("local Larry v4-600 file SHA-256 differs from its publisher receipt")

    required = [runtime["python"], runtime["capture_binary"], runtime["mlp_script"],
                runtime["encoder"]["vision_probe"], runtime["encoder"]["text_gguf"],
                runtime["encoder"]["vision_gguf"], runtime["encoder"]["mlp_head"],
                runtime["ddr_bound_script"], q4_map, args.ggml_helper, args.old_refiner_api]
    absent = [str(path) for path in required if not Path(path).is_file()]
    if absent:
        raise FileNotFoundError("required H3 T2V runtime asset missing: " + ", ".join(absent))
    return {
        "dit": {"path": str(dit), "sha256": FL2VA_SHA256,
                "bytes": dit.stat().st_size,
                "receipt": str(receipt_path),
                "receipt_sha256": sha256_file(receipt_path),
                "hash_recomputed_this_run": False},
        "lora": {"path": str(adapter), "sha256": LARRY_SHA256,
                 "bytes": adapter.stat().st_size,
                 "receipt": str(root / "larry-assets/ASSET_RECEIPT.json"),
                 "receipt_sha256": sha256_file(root / "larry-assets/ASSET_RECEIPT.json"),
                 "hash_recomputed_this_run": True},
        "q4_map": {"path": str(q4_map), "sha256": q4_record["sha256"]},
    }


def _stage(request_executor, command: list[str], name: str, job: Path,
           state: dict[str, Any], runtime: dict[str, Any]) -> None:
    request_executor._run(command, name, job, state, runtime)


def _source_identity(*, prompt_sha: str, width: int, height: int, seed: int) -> tuple[dict[str, Any], str]:
    identity = {"profile": PROFILE_ID, "base_sha256": FL2VA_SHA256,
                "lora_sha256": LARRY_SHA256, "prompt_sha256": prompt_sha,
                "ordered": [], "width": width, "height": height, "seed": seed}
    fingerprint = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return identity, fingerprint


def _copy_checked(source: Path, destination: Path, expected_sha: str | None = None) -> dict[str, Any]:
    if not destination.exists():
        shutil.copyfile(source, destination)
    source_sha, destination_sha = sha256_file(source), sha256_file(destination)
    if source_sha != destination_sha or (expected_sha is not None and destination_sha != expected_sha):
        raise ValueError(f"source-bound copy mismatch: {source} -> {destination}")
    return {"bytes": destination.stat().st_size, "sha256": destination_sha}


def _verify_text_condition(condition: Path, tags: Path, token_ids: Path,
                           positions: Path) -> int:
    import numpy as np

    tag_bytes = tags.stat().st_size
    if tag_bytes == 0 or tag_bytes % 4:
        raise ValueError("4B text tags must be a nonempty little-endian int32 vector")
    tokens = tag_bytes // 4
    expected_sizes = {condition: tokens * CONDITION_WIDTH * 4,
                      token_ids: tokens * 4,
                      positions: tokens * 16}
    for path, expected in expected_sizes.items():
        if not path.is_file() or path.stat().st_size != expected:
            raise ValueError(f"text-only sidecar has the wrong byte count: {path}")
    raw = np.memmap(condition, dtype="<f4", mode="r", shape=(tokens, CONDITION_WIDTH))
    if not np.isfinite(raw).all():
        raise FloatingPointError("raw 4B ClipProj condition has NaN or Inf")
    tag_values = np.fromfile(tags, dtype="<i4")
    if not set(np.unique(tag_values).tolist()).issubset({0, 1}):
        raise ValueError("text-only Qwen tags contain an unsupported source kind")
    return tokens


def _capture_bundle(job: Path, root: Path, runtime: dict[str, Any], request: dict[str, Any],
                    prompt: Path, raw_manifest_path: Path, args, state: dict[str, Any],
                    request_executor) -> dict[str, Any]:
    values = validate_request(request)
    raw_root = job / "raw-condition"
    tap = raw_root / "tap"
    clip = raw_root / "clip"
    condition = clip / "fa-0-condition.f32"
    tags = clip / "fa-0-tags.i32"
    token_ids = tap / "fa-0-token-ids.i32"
    positions = tap / "fa-0-qwen-positions.i32"
    tokens = _verify_text_condition(condition, tags, token_ids, positions)
    prompt_sha = sha256_file(prompt)
    raw_manifest = {
        "schema": "h3-larry-t2v-raw-condition-v1",
        "task": "T2V", "conditioning_mode": "text_only",
        "reference_count": 0, "references": [], "images_passed_to_encoder": 0,
        "prompt": {"path": str(prompt), "sha256": prompt_sha},
        "encoder": {"family": runtime["encoder"]["family"],
                    "text_gguf": runtime["encoder"]["text_gguf"],
                    "vision_gguf": runtime["encoder"]["vision_gguf"],
                    "vision_probe": runtime["encoder"]["vision_probe"],
                    "tap_layer": runtime["encoder"]["tap_layer"],
                    "mlp_head": runtime["encoder"]["mlp_head"],
                    "mlp_head_sha256": runtime["encoder"]["mlp_head_sha256"],
                    "runtime_assets_sha256": sha256_file(root / "conditioning/runtime_assets.json")},
        "token_count": tokens,
        "condition_f32": {"path": str(condition), "shape": [tokens, CONDITION_WIDTH],
                           "dtype": "float32-le", "layout": "token-major",
                           "bytes": condition.stat().st_size, "sha256": sha256_file(condition)},
        "tags_i32": {"path": str(tags), "shape": [tokens], "dtype": "int32-le",
                     "bytes": tags.stat().st_size, "sha256": sha256_file(tags)},
        "token_ids_i32": {"path": str(token_ids), "shape": [tokens], "dtype": "int32-le",
                          "bytes": token_ids.stat().st_size, "sha256": sha256_file(token_ids)},
        "qwen_positions_i32": {"path": str(positions), "shape": [tokens, 4],
                               "dtype": "int32-le", "bytes": positions.stat().st_size,
                               "sha256": sha256_file(positions)},
        "producer_script_sha256": sha256_file(Path(__file__).resolve()),
    }
    if raw_manifest_path.exists():
        raise FileExistsError(raw_manifest_path)
    write_json(raw_manifest_path, raw_manifest)

    bundle = job / "bundle"
    capture = [runtime["capture_binary"], f"--condition={condition}", f"--tags={tags}",
               f"--token-ids={token_ids}", f"--qwen-positions={positions}",
               f"--prompt={prompt}", f"--output-dir={bundle}",
               f"--width={values['width']}", f"--height={values['height']}",
               f"--frames={values['frames']}", f"--fps={values['fps']}",
               f"--steps={values['steps']}", f"--seed={values['seed']}",
               f"--flow-shift={VIDEO_SHIFT:g}", f"--audio-shift={AUDIO_SHIFT:g}"]
    _stage(request_executor, capture, "cpu_capture_t2v_sigma1_noise", job, state, runtime)
    native_capture = bundle / "sampler-manifest.json"
    if not native_capture.is_file():
        raise FileNotFoundError(f"production CPU capture omitted {native_capture}")
    capture_path = bundle / "sampler-cpu-capture-manifest.json"
    native_capture.replace(capture_path)
    captured = read_json(capture_path)
    dims = {**GEOMETRY, "latent_w": values["width"] // 16,
            "latent_h": values["height"] // 16,
            "latent_t": ((values["frames"] - 5) // 17) * 5 + 2}
    if any(int(captured.get(key, -1)) != value for key, value in dims.items()):
        raise ValueError("CPU sampler capture geometry, NFE or seed differs from this job")
    if (captured.get("model_forward") is not False
            or captured.get("vae_forward") is not False
            or float(captured.get("sigma0", -1)) != 1.0):
        raise ValueError("CPU capture is not a clean sigma-one initial state")

    # The production capture owns these files. Retain the exact F32/I32 encoder
    # bytes even if a particular capture build omits a redundant copy.
    records: dict[str, dict[str, Any]] = {}
    for source, name in ((condition, "context.bin"), (tags, "text_tags.bin"),
                         (token_ids, "encoder_token_ids.i32"),
                         (positions, "encoder_qwen_positions.i32")):
        records[name] = _copy_checked(source, bundle / name)
    prompt_in_bundle = bundle / "effective-prompt.txt"
    _copy_checked(prompt, prompt_in_bundle, raw_manifest["prompt"]["sha256"])
    for name in ("packed_input.bin", "model_input.bin"):
        path = bundle / name
        if not path.is_file():
            raise FileNotFoundError(f"CPU capture omitted {path}")
        records[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    expected_packed_bytes = (25 * dims["latent_w"] * dims["latent_h"]
                             * dims["latent_t"] * 4)
    if (records["packed_input.bin"]["bytes"] != expected_packed_bytes
            or records["model_input.bin"]["bytes"] != expected_packed_bytes
            or records["packed_input.bin"]["sha256"] != records["model_input.bin"]["sha256"]):
        raise ValueError("sigma-one capture has the wrong packed input size or contents")
    for name in ("context.bin", "text_tags.bin", "encoder_token_ids.i32",
                 "encoder_qwen_positions.i32"):
        records[name] = {"bytes": (bundle / name).stat().st_size,
                         "sha256": sha256_file(bundle / name)}
    identity, fingerprint = _source_identity(
        prompt_sha=raw_manifest["prompt"]["sha256"], width=values["width"],
        height=values["height"], seed=values["seed"])
    identity_path = bundle / "condition-identity.json"
    write_json(identity_path, identity)
    records[identity_path.name] = {"bytes": identity_path.stat().st_size,
                                   "sha256": sha256_file(identity_path)}
    ref_index = {"schema": "h3-t2v-empty-reference-latents-v1",
                 "profile_id": PROFILE_ID, "task": "T2V",
                 "reference_count": 0, "references": []}
    write_json(bundle / "ref-latents.json", ref_index)

    sampler = {
        "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
        "profile_id": PROFILE_ID, "task_family": "Ref2VA",
        "task": "T2V", "task_mode": "T2V", "conditioning_mode": "text_only",
        "request_id": job.name, "status": "REFINER_NOT_RUN",
        "identity": identity, "condition_identity": identity,
        "condition_fingerprint": fingerprint,
        "condition_identity_file": str(identity_path),
        "prompt": {"path": str(prompt_in_bundle), "sha256": raw_manifest["prompt"]["sha256"]},
        "prompt_sha256": raw_manifest["prompt"]["sha256"],
        "seed": values["seed"], "width": values["width"], "height": values["height"],
        "frames": values["frames"], "fps": values["fps"], "steps": values["steps"],
        "geometry": dims,
        "sampling": {"nfe": values["steps"], "scheduler": "simple",
                     "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT,
                     "cfg": CFG},
        "geometry_qualification": "larry-t2v544-exact-portrait-preset",
        "base_model": {"path": str(args.dit.resolve()), "sha256": FL2VA_SHA256,
                       "branch": "FL2VA"},
        "lora": {"path": str(args.adapter.resolve()), "sha256": LARRY_SHA256,
                 "declared_nfe": values["steps"], "scale": LORA_STRENGTH},
        "encoder": raw_manifest["encoder"],
        "references": [], "reference_count": 0,
        "condition_dimensions": {"text_tokens": tokens, "reference_tokens": 0,
                                 "target_video_tokens": dims["latent_t"] *
                                 (dims["latent_h"] // 2) * (dims["latent_w"] // 2)},
        "condition_tokens": 0, "text_token_count": tokens,
        "context_sha256": records["context.bin"]["sha256"],
        "text_tags_sha256": records["text_tags.bin"]["sha256"],
        "bundle_files": records,
        "capture": {"model_forward": False, "vae_forward": False,
                    "request_geometry_noise": True, "sigma0": 1.0,
                    "source": str(capture_path),
                    "source_sha256": sha256_file(capture_path)},
        "source": {"raw_condition_manifest": str(raw_manifest_path),
                   "raw_condition_manifest_sha256": sha256_file(raw_manifest_path),
                   "ordered_source_sha256": [], "ordered_resized_sha256": [],
                   "reference_count": 0, "initial_state_sha256": records["packed_input.bin"]["sha256"]},
        "refiner": {"status": "NOT_RUN", "adapter_sha256": LARRY_SHA256,
                    "static_pair_count": STATIC_REFINER_PAIRS,
                    "static_modules_per_block": list(STATIC_REFINER_MODULES)},
        "quality_verified": False,
    }
    write_json(bundle / "sampler-manifest.json", sampler)
    context_meta = {"dtype": "float32-le", "layout": "token-major",
                    "shape": [tokens, CONDITION_WIDTH],
                    **records["context.bin"], "producer": str(raw_manifest_path)}
    write_json(bundle / "context.json", context_meta)
    write_json(bundle / "text_tags.json", {
        "dtype": "int32-le", "shape": [tokens], **records["text_tags.bin"],
        "producer": str(raw_manifest_path)})
    write_json(bundle / "packed_input.json", {
        "dtype": "float32-le", "shape": captured["packed_shape"],
        **records["packed_input.bin"], "source": str(capture_path),
        "seed": values["seed"], "sigma0": 1.0})
    prep = {"status": "LARRY_T2V_INPUTS_READY_FOR_REFINER",
            "profile_id": PROFILE_ID, "task": "T2V", "conditioning_mode": "text_only",
            "prompt_sha256": raw_manifest["prompt"]["sha256"],
            "raw_condition_shape": [tokens, CONDITION_WIDTH],
            "raw_condition_dtype": "float32-le",
            "raw_condition_sha256": records["context.bin"]["sha256"],
            "text_tags_shape": [tokens], "text_tags_dtype": "int32-le",
            "text_tags_sha256": records["text_tags.bin"]["sha256"],
            "token_count": tokens, "reference_count": 0,
            "references": [], "capture_manifest_sha256": sha256_file(capture_path),
            "initial_state_sha256": records["packed_input.bin"]["sha256"],
            "steps": values["steps"], "video_shift": VIDEO_SHIFT,
            "audio_shift": AUDIO_SHIFT, "refiner_run": False,
            "dit_run": False, "vae_run": False, "quality_verified": False,
            "file_records": records}
    write_json(bundle / "input-preparation.json", prep)
    state["bundle"] = str(bundle)
    state["raw_condition"] = raw_manifest
    state["capture_manifest"] = str(capture_path)
    state["status"] = "INPUTS_READY_FOR_LARRY_REFINER"
    write_json(job / "t2v-state.json", state)
    return {"bundle": bundle, "sampler": sampler, "records": records,
            "tokens": tokens, "identity": identity, "fingerprint": fingerprint,
            "dimensions": dims, "raw_manifest": raw_manifest,
            "raw_manifest_path": raw_manifest_path}


def _refiner_command(root: Path, runtime: dict[str, Any], args, bundle: Path) -> list[str]:
    native_root = root / "larry-native"
    # Keep the accepted Larry refiner sequencing and static 8-pair fold code,
    # while binding its selected Q4 base to the separately CPU-receipted FL2VA
    # file for this text-to-video sampler. No shared source constants are edited.
    code = "\n".join((
        "import sys",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(native_root)!r})",
        "import run_larry_refiner as runner",
        f"runner.PROJECT = Path({str(native_root)!r})",
        f"runner.EXPECTED_GGUF_SHA256 = {FL2VA_SHA256!r}",
        "import prepare_inputs as prep",
        f"prep.PROJECT = Path({str(native_root)!r})",
        f"prep.BASE_SHA256 = {FL2VA_SHA256!r}",
        "runner.main()",
    ))
    return [runtime["python"], "-c", code,
            "--bundle", str(bundle), "--adapter", str(args.adapter.resolve()),
            "--q4-gguf", str(args.dit.resolve()),
            "--q4-map", str(runtime["dit_runtime"]["q4_map"]),
            "--ggml-helper", str(args.ggml_helper),
            "--old-refiner-api", str(args.old_refiner_api),
            "--output-dir", str(bundle / "refiner"), "--min-free-mib", "256"]


def _validate_completed_bundle(root: Path, bundle: Path,
                               values: dict[str, Any]) -> dict[str, Any]:
    refiner_manifest_path = bundle / "refiner/manifest.json"
    refined_path = bundle / "refiner/refined_context.f32"
    if not refiner_manifest_path.is_file() or not refined_path.is_file():
        raise FileNotFoundError("Larry refiner did not emit its F32 output and manifest")
    tokens = (bundle / "text_tags.bin").stat().st_size // 4
    if refined_path.stat().st_size != tokens * REFINER_WIDTH * 4:
        raise ValueError("Larry refined context is not token-major F32 [tokens,5376]")
    refiner = read_json(refiner_manifest_path)
    if (refiner.get("finite") is not True
            or refiner.get("identity") != read_json(bundle / "condition-identity.json")
            or refiner.get("weights", {}).get("dit_sha256") != FL2VA_SHA256
            or refiner.get("weights", {}).get("adapter_sha256") != LARRY_SHA256
            or float(refiner.get("weights", {}).get("effective_scale", -1)) != 1.0
            or refiner.get("output_sha256") != sha256_file(refined_path)):
        raise ValueError("Larry refiner output is not bound to this FL2VA/T2V request")

    # The existing refiner finalizer adds the exact manifest hash the resident
    # sampler checks. Keep this task-local update source-bound and repeatable.
    sampler_path = bundle / "sampler-manifest.json"
    sampler = read_json(sampler_path)
    sampler["refiner"] = {
        "status": "PASS", "manifest": str(refiner_manifest_path),
        "manifest_sha256": sha256_file(refiner_manifest_path),
        "context": str(refined_path), "context_sha256": sha256_file(refined_path),
        "adapter_sha256": LARRY_SHA256,
        "static_pair_count": STATIC_REFINER_PAIRS,
        "static_modules_per_block": list(STATIC_REFINER_MODULES),
    }
    sampler["refiner_manifest_sha256"] = sha256_file(refiner_manifest_path)
    sampler["refined_context_sha256"] = sha256_file(refined_path)
    write_json(sampler_path, sampler)

    module_path = root / "larry-native/candidate/i2v_contract_prod124f.py"
    spec = importlib.util.spec_from_file_location("larry_t2v544_i2v_contract", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(module_path)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    pixels = values["width"] * values["height"]
    profile_config = {"profile": PROFILE_ID, "task_family": "ref2va",
                      "min_pixels": pixels, "max_pixels": pixels,
                      "base": {"sha256": FL2VA_SHA256},
                      "lora": {"sha256": LARRY_SHA256}, "lora_scale": 1.0}
    geometry = contract.resolve_request_geometry(values["width"], values["height"],
                                                profile_config, values["seed"])
    return contract.validate_i2v_bundle(
        bundle, refiner_manifest_path, refined_path, profile=PROFILE_ID,
        geometry=geometry, profile_config=profile_config)


def prepare(args) -> dict[str, Any]:
    root, job = args.root.resolve(strict=True), args.job.resolve(strict=True)
    prompt = (job / "prompt.txt").resolve(strict=True)
    request_path = job / "request.json"
    request = read_json(request_path)
    values = validate_request(request)
    validate_prompt(prompt)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != GPU2_UUID:
        raise RuntimeError("--execute requires the parent GPU2 physical UUID guard")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("--execute requires CUDA_DEVICE_ORDER=PCI_BUS_ID")
    result_path = args.result_file.resolve() if args.result_file else job / "prepare-result.json"
    if result_path.exists() or (job / "bundle").exists() or (job / "raw-condition").exists():
        raise FileExistsError("T2V input preparation is single-shot; use a fresh request directory")

    runtime_path = root / "conditioning/runtime_assets.json"
    runtime = read_json(runtime_path)
    assets = _validate_assets(root, runtime, args)
    sys.path.insert(0, str(root / "conditioning"))
    sys.path.insert(0, str(root / "conditioning/vendor"))
    import request_executor

    raw_root = job / "raw-condition"
    tap, clip, logs = raw_root / "tap", raw_root / "clip", job / "logs"
    tap.mkdir(parents=True)
    logs.mkdir(parents=True)
    state: dict[str, Any] = {
        "schema": "h3-larry-t2v-prepare-state-v1", "status": "PREPARING",
        "profile_id": PROFILE_ID, "task": "T2V", "conditioning_mode": "text_only",
        "request_id": job.name, "request_sha256": sha256_file(request_path),
        "prompt_sha256": sha256_file(prompt), "reference_count": 0,
        "references": [], "geometry": values, "assets": assets, "stages": [],
        "source_contracts": {"runtime_assets_sha256": sha256_file(runtime_path),
                             "producer_sha256": sha256_file(Path(__file__).resolve())},
    }
    write_json(job / "t2v-state.json", state)

    # Match the existing Qwen text-only T2VA path: prompt-file and no --image.
    lock_fd, ddr_bound_mib = request_executor._lock_gpu2(runtime)
    state["gpu2_ddr_bound_before_encoder_mib"] = ddr_bound_mib
    try:
        encoder = runtime["encoder"]
        qwen = [encoder["vision_probe"], "--backend", "cuda0", "--residency", "disk",
                "--max-vram-gib", "12", "--threads", "4",
                "--llm", encoder["text_gguf"], "--vision", encoder["vision_gguf"],
                "--tap-layer", str(encoder["tap_layer"]), "--dump-tap",
                "--out", str(tap / "fa"), "--prompt-file", str(prompt)]
        _stage(request_executor, qwen, "qwen4b_text_only_tap24", job, state, runtime)
        tap_path = tap / "fa-0-tap.f32"
        for name in ("fa-0-tags.i32", "fa-0-token-ids.i32", "fa-0-qwen-positions.i32"):
            if not (tap / name).is_file():
                raise FileNotFoundError(tap / name)
        mlp = [runtime["python"], runtime["mlp_script"], "--tap", str(tap_path),
               "--head", encoder["mlp_head"], "--out-dir", str(clip),
               "--backend", "torch", "--device", "cuda", "--chunk-rows", "64"]
        _stage(request_executor, mlp, "clipproj_v31_text_only", job, state, runtime)
    except Exception as exc:
        state.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        write_json(job / "t2v-state.json", state)
        raise
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    raw_manifest_path = raw_root / "raw-clip.json"
    try:
        prepared = _capture_bundle(job, root, runtime, request, prompt,
                                   raw_manifest_path, args, state, request_executor)
        lock_fd, ddr_bound_mib = request_executor._lock_gpu2(runtime)
        state["gpu2_ddr_bound_before_refiner_mib"] = ddr_bound_mib
        try:
            _stage(request_executor, _refiner_command(root, runtime, args,
                                                       prepared["bundle"]),
                   "larry_static_8_pair_token_refiner_fl2va", job, state, runtime)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        contract_report = _validate_completed_bundle(
            root, prepared["bundle"], values)
        prep_path = prepared["bundle"] / "input-preparation.json"
        prep = read_json(prep_path)
        prep.update(status="LARRY_T2V_INPUTS_READY_FOR_MATCHED_SAMPLER",
                    refiner_run=True, refiner_manifest_sha256=sha256_file(
                        prepared["bundle"] / "refiner/manifest.json"),
                    refined_context_sha256=sha256_file(
                        prepared["bundle"] / "refiner/refined_context.f32"),
                    contract_validation=contract_report)
        write_json(prep_path, prep)
        result = {
            "schema": "h3-larry-t2v-job-v1", "status": "READY_FOR_MATCHED_SAMPLER",
            "request_id": job.name, "profile_id": PROFILE_ID,
            "task": "T2V", "conditioning_mode": "text_only",
            "request": values, "reference_count": 0, "references": [],
            "raw_condition_manifest": str(raw_manifest_path),
            "raw_condition_manifest_sha256": sha256_file(raw_manifest_path),
            "raw_condition_f32": str(prepared["bundle"] / "context.bin"),
            "raw_condition_sha256": sha256_file(prepared["bundle"] / "context.bin"),
            "raw_condition_dtype": "float32-le", "raw_condition_shape": [prepared["tokens"], CONDITION_WIDTH],
            "text_tags_i32": str(prepared["bundle"] / "text_tags.bin"),
            "text_tags_sha256": sha256_file(prepared["bundle"] / "text_tags.bin"),
            "refiner_manifest": str(prepared["bundle"] / "refiner/manifest.json"),
            "refined_context": str(prepared["bundle"] / "refiner/refined_context.f32"),
            "bundle": str(prepared["bundle"]),
            "bundle_manifest": str(prepared["bundle"] / "sampler-manifest.json"),
            "bundle_manifest_sha256": sha256_file(
                prepared["bundle"] / "sampler-manifest.json"),
            "static_refiner_pairs": STATIC_REFINER_PAIRS,
            "static_refiner_modules_per_block": list(STATIC_REFINER_MODULES),
            "sampler_contract_validation": contract_report,
            "main_dit_run": False, "vae_run": False, "quality_verified": False,
        }
        write_json(result_path, result)
        state.update(status=result["status"], result=result)
        write_json(job / "t2v-state.json", state)
        return result
    except Exception as exc:
        state.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        write_json(job / "t2v-state.json", state)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="existing research/h3-fleet-20261102 runtime root")
    parser.add_argument("--job", type=Path,
                        help="request directory containing request.json and director prompt.txt")
    parser.add_argument("--result-file", type=Path, default=None)
    parser.add_argument("--dit", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--ggml-helper", type=Path, default=None)
    parser.add_argument("--old-refiner-api", type=Path, default=None)
    parser.add_argument("--execute", action="store_true",
                        help="run under the existing GPU2 guard; default is plan-only")
    parser.add_argument("--check-contract", action="store_true",
                        help="run a small CPU-only T2V/no-reference request contract proof")
    args = parser.parse_args()
    if args.check_contract:
        print(json.dumps(cpu_contract_check(), indent=2))
        return 0
    root = args.root
    args.dit = args.dit or root / "fasth3/assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf"
    args.adapter = args.adapter or root / "larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors"
    args.ggml_helper = args.ggml_helper or Path(
        "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py")
    args.old_refiner_api = args.old_refiner_api or Path(
        "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime/diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py")
    if args.job is None:
        parser.error("--job is required unless --check-contract is selected")
    if not args.execute:
        request_path = args.job / "request.json"
        request = read_json(request_path)
        values = validate_request(request)
        prompt_path = args.job / "prompt.txt"
        if not prompt_path.is_file() or prompt_path.stat().st_size == 0:
            raise ValueError(f"director prompt is missing or empty: {prompt_path}")
        validate_prompt(prompt_path)
        print(json.dumps({"status": "PLAN_ONLY", "profile_id": PROFILE_ID,
                          "task": "T2V", "conditioning_mode": "text_only",
                          "reference_count": 0, "request": values,
                          "prompt_sha256": sha256_file(prompt_path),
                          "base": {"path": str(args.dit), "sha256": FL2VA_SHA256},
                          "larry_adapter": {"path": str(args.adapter),
                                            "sha256": LARRY_SHA256,
                                            "static_refiner_pairs": STATIC_REFINER_PAIRS},
                          "stages": ["4B text-only tap24", "ClipProj v3.1 F32[*,5120]",
                                     "H3 CPU sigma-one shape capture", "Larry static 8-pair refiner",
                                     "empty-reference native sampler contract validation"],
                          "gpu_execution": False}, indent=2))
        return 0
    print(json.dumps(prepare(args), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

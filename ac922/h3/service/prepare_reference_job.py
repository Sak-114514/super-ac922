#!/usr/bin/env python3
"""Finish one authorized Larry 544p reference request after raw 4B encoding.

The raw encoder, official H3 VAE probe, production CPU sampler-input capture,
and existing Larry TokenRefiner runner remain the producers of their respective
artifacts. This orchestrator checks their inputs and assembles one private
request bundle; it does not launch the main DiT sampler or decode a video.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from batch_integration import encode_prepared_references


PROFILE_ID = "larry-ref544"
BASE_SHA256 = "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"
LORA_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
GPU2_UUID = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _mark_failed(job: Path, exc: Exception) -> None:
    state_path = Path(job) / "request-state.json"
    if not state_path.is_file():
        return
    try:
        state = _json(state_path)
        state["status"] = "FAILED"
        state["error"] = f"{type(exc).__name__}: {exc}"
        tmp = state_path.with_suffix(state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        tmp.replace(state_path)
    except OSError:
        pass


def _path(value: str | Path, relative_to: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    return path.resolve(strict=True)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _references(request: dict[str, Any], job: Path) -> list[dict[str, Any]]:
    rows = request.get("refs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("request.json must contain an ordered refs list")
    result = []
    for order, item in enumerate(rows):
        if isinstance(item, str):
            source, role = item, f"reference_{order + 1}"
        elif isinstance(item, dict):
            source = item.get("path") or item.get("source_path")
            role = item.get("role") or f"reference_{order + 1}"
        else:
            raise ValueError(f"reference {order + 1} must be a path or object")
        if not source or not isinstance(role, str) or not role.strip():
            raise ValueError(f"reference {order + 1} has no source path or role")
        path = _path(source, job)
        result.append({"order": order, "role": role.strip(),
                       "source_path": str(path), "source_sha256": _sha(path)})
    return result


def _validate_request(request: dict[str, Any], profile_config: dict[str, Any],
                      ref_count: int) -> tuple[int, int, int, int, int, int]:
    if request.get("profile_id", request.get("profile", PROFILE_ID)) != PROFILE_ID:
        raise ValueError(f"request profile must be {PROFILE_ID}")
    width, height = int(request["width"]), int(request["height"])
    frames = int(request.get("frames", 124))
    fps = int(request.get("fps", 24))
    steps = int(request.get("steps", request.get("nfe", 6)))
    seed = request["seed"]
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("request seed must be a nonnegative signed 64-bit integer")
    presets = profile_config["geometry"]["presets"]
    if [width, height] not in (presets["landscape"], presets["portrait"]):
        raise ValueError("Larry 544 requests must use the configured 960x544 or 544x960 preset")
    reference_limits = profile_config["inputs"]["reference_count"]
    if not int(reference_limits[0]) <= ref_count <= int(reference_limits[1]):
        raise ValueError("request reference count falls outside the selected profile limits")
    if (frames, fps, steps) != (124, 24, 6):
        raise ValueError("Larry 544 request must use the frozen 124f/24fps/six-step schedule")
    defaults = profile_config["defaults"]
    if (int(defaults["steps"]) != 6 or int(defaults["frames"]) != 124
            or int(defaults["fps"]) != 24
            or float(request.get("cfg", defaults["cfg"])) != 1.0
            or float(request.get("lora_strength", defaults["lora_strength"])) != 1.0
            or float(defaults["video_shift"]) != 12.0
            or float(defaults["audio_shift"]) != 3.0):
        raise ValueError("Larry 544 cfg, LoRA strength, or author shifts changed")
    area = width * height
    geometry = profile_config["geometry"]
    if not int(geometry["min_pixels"]) <= area <= int(geometry["max_pixels"]):
        raise ValueError("requested geometry falls outside the larry-ref544 pixel budget")
    return width, height, frames, fps, steps, seed


def _load_inputs(root: Path, job: Path, raw_result_path: Path,
                 profile_config_path: Path):
    request = _json(job / "request.json")
    prompt = (job / "prompt.txt").resolve(strict=True)
    if not prompt.stat().st_size:
        raise ValueError("prompt.txt must not be empty")
    profile_config = _json(profile_config_path)
    if profile_config.get("id") != PROFILE_ID:
        raise ValueError("selected profile configuration is not larry-ref544")
    references = _references(request, job)
    width, height, frames, fps, steps, seed = _validate_request(
        request, profile_config, len(references))

    raw_result = _json(raw_result_path)
    raw_manifest_path = _path(raw_result["raw_clip_manifest"], job)
    raw_manifest = _json(raw_manifest_path)
    prompt_sha = _sha(prompt)
    source_hashes = [row["source_sha256"] for row in references]
    resized_hashes = list(raw_manifest.get("reference_sha256s", []))
    if (raw_manifest.get("prompt_sha256") != prompt_sha
            or raw_manifest.get("source_reference_sha256s") != source_hashes
            or len(resized_hashes) != len(references)
            or raw_result.get("reference_sha256s") != resized_hashes):
        raise ValueError("raw 4B manifest does not match this prompt and ordered source references")
    pixel_hashes = raw_manifest.get("reference_pixel_sha256s")
    if not isinstance(pixel_hashes, list) or len(pixel_hashes) != len(references):
        raise ValueError("raw 4B manifest must record one RGB-F32 pixel hash per reference")
    encoder_images = [_path(value, job) for value in raw_result.get("images", [])]
    if len(encoder_images) != len(references):
        raise ValueError("raw encoder result does not list one resized image per request reference")

    conditioning = root / "conditioning"
    sys.path.insert(0, str(conditioning))
    sys.path.insert(0, str(conditioning / "vendor"))
    import prepare_condition as api
    import request_executor

    condition = _path(raw_manifest["condition_f32"]["path"], raw_manifest_path.parent)
    tags = _path(raw_manifest["token_tags_i32"]["path"], raw_manifest_path.parent)
    raw_root = raw_manifest_path.parent
    tokens = int(raw_manifest["token_count"])
    if (tokens < 1 or tags.stat().st_size != tokens * 4
            or condition.stat().st_size != tokens * 5120 * 4
            or raw_manifest["condition_f32"].get("shape") != [tokens, 5120]
            or raw_manifest["token_tags_i32"].get("shape") != [tokens]):
        raise ValueError("raw ClipProj condition and tag dimensions are inconsistent")
    for path, record in ((condition, raw_manifest["condition_f32"]),
                         (tags, raw_manifest["token_tags_i32"])):
        if record.get("sha256") != _sha(path):
            raise ValueError(f"raw encoder artifact hash mismatch: {path}")

    prepared = request_executor._prepared_references(raw_root, references)
    for index, (image, ref) in enumerate(zip(encoder_images, prepared, strict=True)):
        if (image.resolve() != Path(ref["resized_path"]).resolve()
                or ref["resized_sha256"] != resized_hashes[index]
                or ref["image_f32_sha256"] != pixel_hashes[index]):
            raise ValueError(f"VAE reference {index} is not the exact resized PNG used by Qwen vision")
        # Keep VAE outputs request-local even when the raw encoder returned a
        # valid shared-cache hit for identical prompt, references and canvas.
        ref["vae_prefix"] = str(job / "vae" / f"latent-{index:02d}")

    tap_root = raw_root / "tap"
    token_ids = tap_root / "fa-0-token-ids.i32"
    positions = tap_root / "fa-0-qwen-positions.i32"
    if (not token_ids.is_file() or not positions.is_file()
            or token_ids.stat().st_size != tags.stat().st_size
            or positions.stat().st_size != tags.stat().st_size * 4):
        raise ValueError("raw 4B token IDs or Qwen position sidecars do not match the tags")
    return (request, profile_config, references, prepared, raw_result, raw_manifest,
            raw_root, prompt, prompt_sha, width, height, frames, fps, steps, seed,
            condition, tags, token_ids, positions, tokens, api, request_executor)


def _profile(root: Path, runtime: dict[str, Any], profile_config: dict[str, Any],
             service_assets_path: Path) -> dict[str, Any]:
    service_assets = _json(service_assets_path)
    aliases = profile_config["assets"]
    base = service_assets[aliases["base"]]
    lora = service_assets[aliases["lora"]]
    if (base["sha256"] != BASE_SHA256 or lora["sha256"] != LORA_SHA256):
        raise ValueError("Larry base or author LoRA no longer matches the pinned 544 profile")
    assets = runtime["dit_runtime"]
    encoder = runtime["encoder"]
    defaults = profile_config["defaults"]
    return {
        "id": PROFILE_ID,
        "dit": {"path": base["path"], "sha256": BASE_SHA256,
                "q4_map": assets["q4_map"], "q4_map_sha256": assets["q4_map_sha256"],
                "cpu_asset_receipt": assets["cpu_asset_receipt"]},
        "refiner": {"adapter_path": lora["path"],
                    "adapter_sha256": LORA_SHA256,
                    "effective_scale": float(defaults["lora_strength"])},
        "cfg": float(defaults["cfg"]),
        "video_shift": float(defaults["video_shift"]),
        "audio_shift": float(defaults["audio_shift"]),
        "nfe": {"declared": 6, "recommended": 6},
        "encoder": {"family": encoder["family"], "text_gguf": encoder["text_gguf"],
                    "vision_gguf": encoder["vision_gguf"], "mlp_head": encoder["mlp_head"],
                    "mlp_head_sha256": encoder["mlp_head_sha256"]},
    }


def _capture(root: Path, job: Path, runtime: dict[str, Any], bundle: Path,
             request: dict[str, Any], prompt: Path, condition: Path, tags: Path,
             token_ids: Path, positions: Path, *, width: int, height: int,
             frames: int, fps: int, steps: int, seed: int,
             profile: dict[str, Any], references: list[dict[str, Any]],
             prompt_sha: str, raw_result: dict[str, Any], state: dict[str, Any], api,
             request_executor) -> tuple[dict[str, Any], dict[str, Any], str]:
    identity_module_path = root / "conditioning" / "vendor" / "condition_identity.py"
    identity_module = _load_module(identity_module_path, "larry_ref544_identity")
    identity = identity_module.make_identity(
        profile=PROFILE_ID, base_sha256=profile["dit"]["sha256"],
        lora_sha256=profile["refiner"]["adapter_sha256"], prompt_sha256=prompt_sha,
        ordered=[row["source_sha256"] for row in references],
        width=width, height=height, seed=seed)
    fingerprint = identity_module.fingerprint(identity)
    capture_cmd = [runtime["capture_binary"],
                   f"--condition={condition}", f"--tags={tags}",
                   f"--token-ids={token_ids}", f"--qwen-positions={positions}",
                   f"--prompt={prompt}", f"--output-dir={bundle}",
                   f"--width={width}", f"--height={height}",
                   f"--frames={frames}", f"--fps={fps}", f"--steps={steps}",
                   f"--seed={seed}", f"--flow-shift={profile['video_shift']}",
                   f"--audio-shift={profile['audio_shift']}"]
    request_executor._run(capture_cmd, "cpu_capture_seed_specific_noise", job, state,
                          runtime)
    raw_capture_path = bundle / "sampler-manifest.json"
    raw_capture = _json(raw_capture_path)
    shutil.copyfile(raw_capture_path, bundle / "sampler-cpu-capture-manifest.json")
    for source, target in ((condition, bundle / "context.bin"),
                           (tags, bundle / "text_tags.bin"),
                           (token_ids, bundle / "encoder_token_ids.i32"),
                           (positions, bundle / "encoder_qwen_positions.i32")):
        if _sha(source) != _sha(target):
            raise ValueError(f"CPU capture did not preserve encoder input bytes: {source.name}")
    if (raw_capture.get("width"), raw_capture.get("height"), raw_capture.get("frames"),
            raw_capture.get("fps"), raw_capture.get("steps"), raw_capture.get("seed")) != (
            width, height, frames, fps, steps, seed):
        raise ValueError("production CPU capture does not match this request geometry/seed")
    if (raw_capture.get("model_forward") is not False
            or raw_capture.get("vae_forward") is not False
            or float(raw_capture.get("sigma0", -1)) != 1.0):
        raise ValueError("CPU capture is not an untouched sigma-one initial sampler state")
    raw_capture.update({"profile_id": PROFILE_ID, "request_id": job.name,
                        "identity": identity, "condition_identity": identity,
                        "condition_fingerprint": fingerprint,
                        "prompt_sha256": prompt_sha,
                        "text_token_count": tags.stat().st_size // 4,
                        "context_sha256": _sha(bundle / "context.bin"),
                        "text_tags_sha256": _sha(bundle / "text_tags.bin")})
    api.write_json(raw_capture_path, raw_capture)
    return state, identity, fingerprint


def _prepare_refiner_bundle(root: Path, job: Path, bundle: Path,
                            runtime: dict[str, Any], profile: dict[str, Any],
                            request: dict[str, Any], references: list[dict[str, Any]],
                            prepared: list[dict[str, Any]], raw_result: dict[str, Any],
                            identity: dict[str, Any], fingerprint: str,
                            prompt: Path, prompt_sha: str, *, width: int, height: int,
                            frames: int, fps: int, steps: int, seed: int, api) -> list[dict[str, Any]]:
    """Write real capture and VAE metadata before the refiner consumes bundle."""
    capture_path = bundle / "sampler-cpu-capture-manifest.json"
    capture = _json(capture_path)
    latent_w, latent_h = width // 16, height // 16
    latent_t = ((frames - 5) // 17) * 5 + 2
    if (capture.get("seed"), capture.get("width"), capture.get("height"),
            capture.get("frames"), capture.get("fps"), capture.get("steps")) != (
            seed, width, height, frames, fps, steps):
        raise ValueError("saved CPU capture does not match the request before refiner preparation")
    if (capture.get("latent_w"), capture.get("latent_h"), capture.get("latent_t")) != (
            latent_w, latent_h, latent_t):
        raise ValueError("saved CPU capture latent geometry differs from the selected request")
    prompt_in_bundle = bundle / "effective-prompt.txt"
    if _sha(prompt) != prompt_sha or _sha(prompt_in_bundle) != prompt_sha:
        raise ValueError("captured effective prompt differs from this job")

    identity_module = _load_module(root / "conditioning/vendor/condition_identity.py",
                                   "larry_ref544_identity")
    expected_identity = identity_module.make_identity(
        profile=PROFILE_ID, base_sha256=profile["dit"]["sha256"],
        lora_sha256=profile["refiner"]["adapter_sha256"], prompt_sha256=prompt_sha,
        ordered=[row["source_sha256"] for row in references],
        width=width, height=height, seed=seed)
    if identity != expected_identity or fingerprint != identity_module.fingerprint(identity):
        raise ValueError("prepared identity does not match the prompt, profile, sources, shape and seed")
    api.write_json(bundle / "condition-identity.json", identity)

    finalizer = _load_module(root / "conditioning/finalize_dynamic_bundle.py",
                             "larry_ref544_finalize_dynamic_bundle")
    latent_rows = []
    for index, (source, ref) in enumerate(zip(references, prepared, strict=True)):
        resize_manifest = _json(Path(ref["resize_manifest"]))
        image = Path(ref["resized_path"])
        image_hash = _sha(image)
        image_f32_manifest = _json(Path(ref["image_prefix"] + ".json"))
        if (resize_manifest.get("output_sha256") != image_hash
                or image_hash != ref["resized_sha256"]
                or image_f32_manifest.get("image_sha256") != image_hash
                or image_f32_manifest.get("output_sha256") != ref["image_f32_sha256"]):
            raise ValueError(f"reference {index} pixel sources changed before VAE bundle assembly")
        pixel_size = tuple(map(int, resize_manifest["resized_size"]))
        row = finalizer._load_latent(
            Path(ref["vae_prefix"]), bundle / f"ref-latent-{index:02d}.f32",
            pixel_size, seed)
        row.update({"order": index, "role": source["role"],
                    "source_image": source["source_path"],
                    "source_sha256": source["source_sha256"],
                    "resized_image": str(image), "resized_sha256": image_hash})
        latent_rows.append(row)
    if not 1 <= len(latent_rows) <= 4:
        raise ValueError("Larry Ref2VA bundle requires one through four ordered image latents")

    ref_index = {"schema": "h3-ref2va-image-latents-v2", "profile_id": PROFILE_ID,
                 "reference_identity": {
                     "ordered_source_sha256": [row["source_sha256"] for row in references],
                     "ordered_resized_sha256": [row["resized_sha256"] for row in prepared],
                     "vae_model_path": runtime["video_vae"],
                     "latent_reuse_is_pixel_identity_checked": True},
                 "references": latent_rows}
    api.write_json(bundle / "ref-latents.json", ref_index)

    context = bundle / "context.bin"
    tags = bundle / "text_tags.bin"
    token_ids = bundle / "encoder_token_ids.i32"
    positions = bundle / "encoder_qwen_positions.i32"
    packed = bundle / "packed_input.bin"
    model_input = bundle / "model_input.bin"
    tokens = tags.stat().st_size // 4
    if (tokens < 1 or tags.stat().st_size != tokens * 4
            or context.stat().st_size != tokens * 5120 * 4
            or token_ids.stat().st_size != tokens * 4
            or positions.stat().st_size != tokens * 16):
        raise ValueError("captured 4B context/tags/token sidecars have inconsistent dimensions")
    expected_packed_bytes = 25 * latent_w * latent_h * latent_t * 4
    if (capture.get("packed_shape") != [latent_w, latent_h, latent_t, 25, 1]
            or packed.stat().st_size != expected_packed_bytes
            or model_input.stat().st_size != expected_packed_bytes
            or _sha(packed) != _sha(model_input)):
        raise ValueError("captured sigma-one input does not match request latent geometry")

    for path, shape, dtype, producer in (
            (context, [tokens, 5120], "float32", "raw 4B ClipProj condition"),
            (tags, [tokens], "int32", "raw 4B ClipProj tag sidecar"),
            (packed, capture["packed_shape"], "float32", "production CPU sigma-one capture")):
        api.write_json(bundle / (path.stem + ".json"), {
            "dtype": dtype, "shape": shape, "bytes": path.stat().st_size,
            "sha256": _sha(path), "producer": producer})

    records = {name: {"bytes": (bundle / name).stat().st_size,
                      "sha256": _sha(bundle / name)}
               for name in ("context.bin", "text_tags.bin", "encoder_token_ids.i32",
                            "encoder_qwen_positions.i32", "packed_input.bin", "model_input.bin",
                            "condition-identity.json")}
    condition_tokens = sum((row["latent_h"] // 2) * (row["latent_w"] // 2)
                           for row in latent_rows)
    target_video_tokens = latent_t * (latent_h // 2) * (latent_w // 2)
    premanifest = {
        "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
        "profile_id": PROFILE_ID, "task_family": "Ref2VA",
        "request_id": job.name, "status": "REFINER_NOT_RUN",
        "identity": identity, "condition_identity": identity,
        "condition_fingerprint": fingerprint,
        "condition_identity_file": str(bundle / "condition-identity.json"),
        "prompt": {"path": str(prompt_in_bundle), "sha256": prompt_sha},
        "prompt_sha256": prompt_sha, "seed": seed,
        "width": width, "height": height, "frames": frames, "fps": fps,
        "steps": steps, "nfe": steps, "nfe_source": "larry_ref544_profile_default",
        "geometry": {"width": width, "height": height, "frames": frames,
                     "fps": fps, "latent_w": latent_w, "latent_h": latent_h,
                     "latent_t": latent_t},
        "sampling": {"nfe": steps, "nfe_source": "larry_ref544_profile_default",
                     "video_shift": profile["video_shift"],
                     "audio_shift": profile["audio_shift"], "cfg": profile["cfg"]},
        "geometry_qualification": "larry_ref544_profile_preset",
        "base_model": {"path": profile["dit"]["path"],
                       "sha256": profile["dit"]["sha256"]},
        "lora": {"path": profile["refiner"]["adapter_path"],
                 "sha256": profile["refiner"]["adapter_sha256"],
                 "declared_nfe": steps, "scale": profile["refiner"]["effective_scale"]},
        "encoder": {"family": profile["encoder"]["family"],
                    "text_gguf": profile["encoder"]["text_gguf"],
                    "vision_gguf": profile["encoder"]["vision_gguf"],
                    "mlp_head": profile["encoder"]["mlp_head"],
                    "mlp_head_sha256": profile["encoder"]["mlp_head_sha256"],
                    "tap_layer": 24},
        "references": latent_rows, "reference_count": len(latent_rows),
        "condition_dimensions": {"text_tokens": tokens,
                                 "reference_tokens": condition_tokens,
                                 "target_video_tokens": target_video_tokens},
        "condition_tokens": condition_tokens, "text_token_count": tokens,
        "context_sha256": _sha(context), "text_tags_sha256": _sha(tags),
        "bundle_files": records,
        "capture": {"model_forward": False, "vae_forward": False,
                    "request_geometry_noise": True,
                    "source": str(capture_path), "sigma0": capture["sigma0"]},
        "source": {"raw_clip_manifest": str(_path(raw_result["raw_clip_manifest"], job)),
                   "ordered_source_sha256": [row["source_sha256"] for row in references],
                   "ordered_resized_sha256": [row["resized_sha256"] for row in prepared],
                   "initial_state_sha256": _sha(packed)},
        "refiner": {"status": "NOT_RUN"}, "quality_verified": False,
    }
    api.write_json(bundle / "sampler-manifest.json", premanifest)
    prep = {"status": "LARRY_NATIVE_INPUTS_READY_FOR_REFINER",
            "profile_id": PROFILE_ID, "prompt_sha256": prompt_sha,
            "raw_condition_shape": [tokens, 5120], "raw_condition_sha256": _sha(context),
            "raw4b_cache_reused": bool(raw_result.get("cache_hit", False)),
            "reference_count": len(latent_rows),
            "reference_source_sha256": [row["source_sha256"] for row in references],
            "reference_resized_sha256": [row["resized_sha256"] for row in prepared],
            "reference_latent_sha256": [row["sha256"] for row in latent_rows],
            "shared_vision_vae_pixels": True, "initial_state_sha256": _sha(packed),
            "steps": steps, "video_shift": profile["video_shift"],
            "audio_shift": profile["audio_shift"], "refiner_run": False,
            "dit_run": False, "vae_run": True, "gpu_used": True,
            "file_records": records}
    api.write_json(bundle / "input-preparation.json", prep)
    return latent_rows


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    root, job = args.root.resolve(strict=True), args.job.resolve(strict=True)
    raw_result_path = args.raw_result.resolve() if args.raw_result else job / "raw-result.json"
    result_path = args.result_file.resolve()
    profile_config_path = (args.profile_config.resolve() if args.profile_config else
                           Path(__file__).resolve().parents[1] / "config/profiles/larry-ref544.json")
    service_assets_path = profile_config_path.parent.parent / "assets.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    if result_path == raw_result_path:
        raise ValueError("--result-file must differ from the raw encoder result path")
    bundle = job / "bundle"
    if bundle.exists():
        raise FileExistsError(bundle)

    request = _json(job / "request.json")
    prompt = (job / "prompt.txt").resolve(strict=True)
    profile_config = _json(profile_config_path)
    references = _references(request, job)
    width, height, frames, fps, steps, seed = _validate_request(
        request, profile_config, len(references))
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU2_UUID:
        raise RuntimeError("prepare this job only inside the existing physical GPU2 executor guard")

    sys.path.insert(0, str(root / "conditioning"))
    sys.path.insert(0, str(root / "conditioning/vendor"))
    import prepare_condition as api
    import request_executor

    runtime = _json(root / "conditioning/runtime_assets.json")
    profile = _profile(root, runtime, profile_config, service_assets_path)
    raw_encoder = root / "control/prepare_larry_condition.py"
    runner = root / "larry-native/run_larry_refiner.py"
    for path in (Path(runtime["python"]), Path(runtime["vae_probe"]),
                 Path(runtime["video_vae"]), Path(runtime["capture_binary"]),
                 raw_encoder, runner):
        if not path.is_file():
            raise FileNotFoundError(path)
    job.joinpath("logs").mkdir(parents=True, exist_ok=True)
    state = {"schema": "h3-larry-reference-job-v1", "status": "PREPARING",
             "profile_id": PROFILE_ID, "request_id": job.name, "stages": []}
    api.write_json(job / "request-state.json", state)
    (job / "vae").mkdir(parents=True, exist_ok=True)

    # The existing raw encoder owns GPU2_LOCK for its stages and releases it
    # before returning. Do not hold that lock around this subprocess.
    raw_encoder_cmd = [runtime["python"], str(raw_encoder), "--root", str(root),
                       "--job", str(job), "--result-file", str(raw_result_path)]
    request_executor._run(raw_encoder_cmd, "raw_4b_encoder_and_clipproj", job,
                          state, runtime)

    (request, profile_config, references, prepared, raw_result, raw_manifest,
     raw_root, prompt, prompt_sha, width, height, frames, fps, steps, seed,
     condition, tags, token_ids, positions, tokens, _api, _request_executor) = _load_inputs(
         root, job, raw_result_path, profile_config_path)

    # Preserve the actual raw encoder inputs and ask the production capture
    # helper for this exact shape and seed before any native sampler sees it.
    bundle.parent.mkdir(parents=True, exist_ok=True)
    state, identity, fingerprint = _capture(
        root, job, runtime, bundle, request, prompt, condition, tags,
        token_ids, positions, width=width, height=height, frames=frames, fps=fps,
        steps=steps, seed=seed, profile=profile, references=references,
        prompt_sha=prompt_sha, raw_result=raw_result, state=state, api=api,
        request_executor=request_executor)
    api.write_json(job / "request-state.json", state)

    lock_fd, ddr_mib = request_executor._lock_gpu2(runtime)
    try:
        state["gpu2_ddr_before_load_mib"] = ddr_mib
        api.write_json(job / "request-state.json", state)
        encode_prepared_references(
            prepared, runtime=runtime, job=job, state=state,
            request_executor=request_executor, width=width, height=height,
            seed=seed,
            single_encode=lambda ref, prefix, index: request_executor._run(
                [runtime["vae_probe"], "--vae", runtime["video_vae"],
                 "--image-prefix", ref["image_prefix"],
                 "--output-prefix", str(prefix), "--target-w", str(width),
                 "--target-h", str(height), "--seed", str(seed),
                 "--threads", "4", "--fa"],
                f"visual_vae_image_{ref['order'] + 1}", job, state, runtime))

        _prepare_refiner_bundle(
            root, job, bundle, runtime, profile, request, references, prepared,
            raw_result, identity, fingerprint, prompt, prompt_sha,
            width=width, height=height, frames=frames, fps=fps,
            steps=steps, seed=seed, api=api)

        refiner_cmd = [runtime["python"], str(runner), "--bundle", str(bundle),
                       "--adapter", profile["refiner"]["adapter_path"],
                       "--q4-gguf", profile["dit"]["path"],
                       "--q4-map", profile["dit"]["q4_map"],
                       "--output-dir", str(bundle / "refiner")]
        request_executor._run(refiner_cmd, "larry_token_refiner", job, state, runtime)
    except Exception as exc:
        state["status"] = "FAILED"
        state["error"] = f"{type(exc).__name__}: {exc}"
        api.write_json(job / "request-state.json", state)
        raise
    finally:
        import fcntl
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # The older Larry runner records its hidden payload under `output`; the
    # shared dynamic-bundle finalizer also consumes the newer alias.
    refiner_manifest_path = bundle / "refiner/manifest.json"
    refiner_manifest = _json(refiner_manifest_path)
    if "output_hidden_file" not in refiner_manifest:
        refiner_manifest["output_hidden_file"] = refiner_manifest["output"]
        api.write_json(refiner_manifest_path, refiner_manifest)
    prep_path = bundle / "input-preparation.json"
    prep = _json(prep_path)
    prep.update(refiner_run=True, vae_run=True,
                reference_latent_sha256=[_sha(Path(ref["vae_prefix"] + ".f32"))
                                         for ref in prepared])
    api.write_json(prep_path, prep)

    request_for_bundle = {
        "request_id": job.name, "prompt_path": str(prompt), "prompt_sha256": prompt_sha,
        "width": width, "height": height, "frames": frames, "fps": fps,
        "nfe": steps, "nfe_source": "larry_ref544_profile_default",
        "seed": seed, "geometry_qualification": "larry_ref544_profile_preset",
        "condition_identity": identity,
        "condition_fingerprint": fingerprint,
        "refiner_manifest": str(bundle / "refiner/manifest.json"),
        "refined_context": str(bundle / "refiner/refined_context.f32"),
    }
    result_bundle = _load_module(root / "conditioning/finalize_dynamic_bundle.py",
                                 "larry_ref544_finalize_dynamic_bundle").finalize(
                                     bundle, profile, request_for_bundle, prepared)
    contract = _load_module(root / "larry-native/candidate/i2v_contract_prod124f.py",
                            "larry_ref544_i2v_contract")
    contract_profile = {"profile": PROFILE_ID, "task_family": "ref2va",
                        "min_pixels": int(profile_config["geometry"]["min_pixels"]),
                        "max_pixels": int(profile_config["geometry"]["max_pixels"]),
                        "base": {"sha256": BASE_SHA256},
                        "lora": {"sha256": LORA_SHA256}, "lora_scale": 1.0}
    geometry = contract.resolve_request_geometry(width, height, contract_profile, seed)
    contract_report = contract.validate_i2v_bundle(
        bundle, Path(request_for_bundle["refiner_manifest"]),
        Path(request_for_bundle["refined_context"]), profile=PROFILE_ID,
        geometry=geometry, profile_config=contract_profile)
    state["stages"].append({"name": "finalize_and_validate_native_bundle",
                            "status": "PASS", "contract": contract_report})

    output = {
        "schema": "h3-larry-reference-job-v1", "status": "READY_FOR_MATCHED_SAMPLER",
        "request_id": job.name, "profile_id": PROFILE_ID,
        "request": {"width": width, "height": height, "frames": frames, "fps": fps,
                    "steps": steps, "seed": seed, "cfg": 1.0,
                    "lora_strength": 1.0, "video_shift": 12.0,
                    "audio_shift": 3.0, "reference_count": len(references)},
        "identity": request_for_bundle["condition_identity"],
        "condition_fingerprint": fingerprint,
        "raw_clip_manifest": str(_path(raw_result["raw_clip_manifest"], job)),
        "references": [{"order": row["order"], "source_path": row["source_path"],
                        "source_sha256": row["source_sha256"],
                        "resized_path": row["resized_path"],
                        "resized_sha256": row["resized_sha256"],
                        "latent_path": str(bundle / f"ref-latent-{row['order']:02d}.f32")}
                       for row in prepared],
        "bundle": result_bundle["bundle"], "bundle_manifest": result_bundle["manifest"],
        "refined_context": result_bundle["refined"],
        "refiner_manifest": result_bundle["refiner_manifest"],
        "contract_validation": contract_report,
        "quality_verified": False,
    }
    api.write_json(result_path, output)
    state.update(status=output["status"], result=output)
    api.write_json(job / "request-state.json", state)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1].parent / "h3-fleet-20261102"
    parser.add_argument("--root", type=Path, default=default_root,
                        help="existing research/h3-fleet-20261102 root")
    parser.add_argument("--job", type=Path, required=True,
                        help="request directory with request.json, prompt.txt, and source references")
    parser.add_argument("--raw-result", type=Path, default=None,
                        help="raw encoder result (default: JOB/raw-result.json)")
    parser.add_argument("--result-file", type=Path, required=True,
                        help="prepared-bundle result JSON")
    parser.add_argument("--profile-config", type=Path, default=None,
                        help="defaults to sibling h3-service/config/profiles/larry-ref544.json")
    args = parser.parse_args()
    try:
        result = prepare(args)
    except Exception as exc:
        _mark_failed(args.job, exc)
        raise
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

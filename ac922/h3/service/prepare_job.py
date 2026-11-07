#!/usr/bin/env python3
"""Prepare one source-bound Larry Ref2V or T2V condition bundle on GPU2.

This request entrypoint composes the existing 4B/ClipProj encoder, official H3
VAE image encoder, CPU sigma-one capture, and Larry TokenRefiner. It never runs
the main DiT sampler or decodes a video. The caller must start this process
inside the existing physical-GPU2 guard; GPU stages still acquire the shared
GPU2 lock and run through the existing request executor.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from typing import Any

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from service.batch_integration import encode_prepared_references
from service.conditioning_backend import (
    ConditioningBackendPolicy,
    load_backend_policy,
)
from service.payload_io import file_identity, scan_float32, sha256_with_identity

DEFAULT_ROOT = Path("/home/debian/research/h3-fleet-20261102")
GPU2_UUID = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"
LARRY_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
LARRY_BYTES = 779_849_816
CONDITION_WIDTH = 5120
REFINER_WIDTH = 5376
VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32
STATIC_REFINER_PAIRS = 8
STATIC_REFINER_MODULES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
SUPPORTED_PROFILES = {
    "larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_json_atomic(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json_exclusive(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_json_idempotent(path: Path, value: Any) -> None:
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise FileExistsError(f"existing artifact differs from the verified request: {path}")
        return
    write_json_exclusive(path, value)


def _canonical_fingerprint(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_path(value: str | Path, *, relative_to: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    return path.resolve(strict=True)


def latent_t_for_frames(frames: int) -> int:
    if type(frames) is not int or frames <= 5:
        raise ValueError("H3 frame count must be an integer greater than 5")
    return ((frames - 5) // 17) * 5 + 2


def audio_length_for_geometry(frames: int, fps: int) -> int:
    if type(frames) is not int or frames <= 0 or type(fps) is not int or fps <= 0:
        raise ValueError("frames and fps must be positive integers")
    # Matches the checked-in encoder-v3 CPU capture implementation, which uses
    # std::lround(frames * 40 / fps) for the stereo audio latent length.
    return max(1, math.floor((frames * 40.0 / fps) + 0.5))


def snap_544_frames(requested_seconds: float, fps: int = 24) -> int:
    if not math.isfinite(requested_seconds) or not 5.0 <= requested_seconds <= 10.0:
        raise ValueError("544 profiles accept requested durations from 5 through 10 seconds")
    frame_floor = math.ceil(requested_seconds * fps)
    for frames in range(124, 244):
        if frames >= frame_floor and (frames - 5) % 17 == 0:
            return frames
    raise ValueError("requested duration is outside the supported 544 frame range")


def validate_geometry(profile: dict[str, Any], width: Any, height: Any) -> tuple[int, int]:
    if type(width) is not int or type(height) is not int:
        raise ValueError("request width and height must be integers")
    geometry = profile["geometry"]
    alignment = int(geometry["alignment"])
    if width < alignment or height < alignment or width % alignment or height % alignment:
        raise ValueError(f"canvas edges must be positive multiples of {alignment}")
    pixels = width * height
    if not int(geometry["min_pixels"]) <= pixels <= int(geometry["max_pixels"]):
        raise ValueError("canvas is outside this profile pixel range")
    return width, height


def _request_refs(request: dict[str, Any], job: Path) -> list[dict[str, Any]]:
    raw = request.get("refs", [])
    metadata = request.get("reference_assets", [])
    if not isinstance(raw, list) or not isinstance(metadata, list):
        raise ValueError("request refs and reference_assets must be arrays")
    if metadata and len(metadata) != len(raw):
        raise ValueError("reference_assets must align one-to-one with ordered refs")
    rows: list[dict[str, Any]] = []
    for order, item in enumerate(raw):
        meta = metadata[order] if metadata else {}
        if not isinstance(meta, dict):
            raise ValueError(f"reference asset metadata {order} must be an object")
        if isinstance(item, str):
            source, item_role, item_sha = item, None, None
        elif isinstance(item, dict):
            source = item.get("path") or item.get("source_path")
            item_role, item_sha = item.get("role"), item.get("sha256")
        else:
            raise ValueError(f"reference {order} must be an absolute path or object")
        path = _resolve_path(source or "", relative_to=job)
        actual_sha = sha256_file(path)
        expected_sha = meta.get("sha256") or item_sha
        if expected_sha is not None and str(expected_sha).lower() != actual_sha:
            raise ValueError(f"reference {order} SHA does not match its uploaded asset receipt")
        role = item_role or meta.get("role") or f"reference_{order + 1}"
        if (not isinstance(role, str) or not role.strip()
                or any(ord(char) < 32 for char in role)):
            raise ValueError(f"reference {order} has an invalid role")
        rows.append({"order": order, "role": role.strip(),
                     "asset_id": meta.get("asset_id"),
                     "source_path": str(path), "source_sha256": actual_sha})
    return rows


def validate_request(request: dict[str, Any], profile: dict[str, Any],
                     job: Path) -> dict[str, Any]:
    profile_id = str(profile["id"])
    if profile_id not in SUPPORTED_PROFILES:
        raise ValueError(f"unsupported Larry profile: {profile_id}")
    if request.get("profile", request.get("profile_id")) != profile_id:
        raise ValueError(f"request profile must be {profile_id}")
    if request.get("mode", profile["mode"]) != profile["mode"]:
        raise ValueError("normalized request mode does not match its selected profile")
    task_mode = str(profile["mode"])
    if task_mode not in ("reference-video", "text-video"):
        raise ValueError("only Ref2V and text-only T2V profiles can be prepared")

    defaults = profile["defaults"]
    params = request.get("effective_params", {})
    if not isinstance(params, dict):
        raise ValueError("effective_params must be an object when supplied")
    alias_values = {
        "cfg": float(defaults["cfg"]),
        "lora_strength": float(defaults["lora_strength"]),
        "video_shift": float(defaults["video_shift"]),
        "audio_shift": float(defaults["audio_shift"]),
        "fps": int(defaults["fps"]),
    }
    for key, frozen in alias_values.items():
        for source in (request, params):
            if key in source and source[key] != frozen:
                raise ValueError(f"{key} must match Larry v4-600 author value {frozen}")
    scheduler = request.get("scheduler", params.get("scheduler", "simple"))
    if not isinstance(scheduler, str) or scheduler.lower() != "simple":
        raise ValueError("Larry v4-600 requires the author Simple scheduler")
    width, height = validate_geometry(
        profile, request.get("width", defaults["width"]),
        request.get("height", defaults["height"]))
    refs = _request_refs(request, job)
    reference_range = profile["inputs"]["reference_count"]
    if not int(reference_range[0]) <= len(refs) <= int(reference_range[1]):
        raise ValueError("reference count falls outside the selected Larry profile")

    steps = request.get("steps", params.get("steps", defaults["steps"]))
    if "steps" in request and "steps" in params and request["steps"] != params["steps"]:
        raise ValueError("top-level steps disagree with effective_params.steps")
    if type(steps) is not int or steps not in profile["sampling"]["allowed_steps"]:
        raise ValueError("steps must be one of the selected profile's allowed 4..8 schedule")
    fps = request.get("fps", defaults["fps"])
    if type(fps) is not int or fps != int(defaults["fps"]):
        raise ValueError("fps must match the selected profile")
    frames = request.get("frames", defaults["frames"])
    if type(frames) is not int:
        raise ValueError("frames must be an integer")
    requested_duration = request.get("requested_duration_seconds")
    if requested_duration is not None:
        if isinstance(requested_duration, bool) or not isinstance(requested_duration, (int, float)):
            raise ValueError("requested_duration_seconds must be a number or null")
        requested_duration = float(requested_duration)
        if not math.isfinite(requested_duration):
            raise ValueError("requested_duration_seconds must be finite")
    if profile_id.endswith("544"):
        if not 124 <= frames <= 243 or (frames - 5) % 17:
            raise ValueError("544 profiles require frames on the 17k+5 lattice from 124 through 243")
        if requested_duration is not None and snap_544_frames(requested_duration, fps) != frames:
            raise ValueError("544 frames do not match the requested-duration snap")
    elif frames != 124:
        raise ValueError("768 profiles currently accept exactly 124 frames")
    effective_duration = round(frames / fps, 6)
    claimed_effective = request.get("effective_duration_seconds")
    if claimed_effective is not None:
        try:
            claimed = float(claimed_effective)
        except (TypeError, ValueError) as exc:
            raise ValueError("effective_duration_seconds must be numeric") from exc
        if not math.isfinite(claimed) or not math.isclose(
                claimed, frames / fps, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("effective_duration_seconds must equal round(frames/fps, 6)")
    seed = request.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")

    task = "Ref2V" if task_mode == "reference-video" else "T2V"
    result = {
        "profile_id": profile_id, "mode": task_mode, "task": task,
        "conditioning_mode": "reference_images" if refs else "text_only",
        "width": width, "height": height, "frames": frames, "fps": fps,
        "latent_w": width // 16, "latent_h": height // 16,
        "latent_t": latent_t_for_frames(frames),
        "audio_length": audio_length_for_geometry(frames, fps),
        "steps": steps, "seed": seed, "cfg": alias_values["cfg"],
        "lora_strength": alias_values["lora_strength"],
        "video_shift": alias_values["video_shift"],
        "audio_shift": alias_values["audio_shift"],
        "scheduler": "simple", "requested_duration_seconds": requested_duration,
        "effective_duration_seconds": effective_duration, "references": refs,
        "nfe_source": "profile_default",
    }
    requested_params = request.get("requested_params")
    if isinstance(requested_params, dict):
        if "steps" in requested_params:
            return {**result, "nfe_source": "request"}
    elif "steps" in request or "steps" in params:
        return {**result, "nfe_source": "request"}
    return result


def make_condition_identity(values: dict[str, Any], profile: dict[str, Any],
                            base: dict[str, Any], lora: dict[str, Any],
                            prompt_sha256: str,
                            source_contracts: dict[str, Any] | None = None) -> tuple[dict[str, Any], str,
                                                       dict[str, Any], str]:
    ordered_sha = [row["source_sha256"] for row in values["references"]]
    condition_identity = {
        "profile": values["profile_id"], "base_sha256": base["sha256"],
        "lora_sha256": lora["sha256"], "prompt_sha256": prompt_sha256,
        "ordered": ordered_sha, "width": values["width"],
        "height": values["height"], "seed": values["seed"],
    }
    condition_fingerprint = _canonical_fingerprint(condition_identity)
    request_identity = {
        "schema": "h3-dynamic-condition-request-identity-v1",
        "mode": values["mode"], "profile_id": values["profile_id"],
        "task": values["task"], "conditioning_mode": values["conditioning_mode"],
        "task_family": "Ref2VA",
        "base_family": base["family"], "base_sha256": base["sha256"],
        "lora_sha256": lora["sha256"],
        "lora_strength": values["lora_strength"],
        "prompt_sha256": prompt_sha256,
        "ordered_references": [
            {"order": row["order"], "role": row["role"],
             "source_sha256": row["source_sha256"]}
            for row in values["references"]],
        "references": [
            {"order": row["order"], "role": row["role"],
             "source_sha256": row["source_sha256"]}
            for row in values["references"]],
        "width": values["width"], "height": values["height"],
        "frames": values["frames"], "fps": values["fps"],
        "latent_w": values["latent_w"], "latent_h": values["latent_h"],
        "latent_t": values["latent_t"], "audio_length": values["audio_length"],
        "geometry": {key: values[key] for key in (
            "width", "height", "frames", "fps", "latent_w", "latent_h",
            "latent_t", "audio_length")},
        "steps": values["steps"], "seed": values["seed"],
        "cfg": values["cfg"], "video_shift": values["video_shift"],
        "audio_shift": values["audio_shift"], "scheduler": values["scheduler"],
        "source_contracts": source_contracts or {},
    }
    request_fingerprint = _canonical_fingerprint(request_identity)
    return (condition_identity, condition_fingerprint,
            request_identity, request_fingerprint)


def _verify_tag_vector(path: Path, tokens: int) -> None:
    if path.stat().st_size != tokens * 4:
        raise ValueError(f"I32 tag payload does not contain {tokens} values: {path}")
    allowed = {0, 1, 2}
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            if len(chunk) % 4:
                chunk += stream.read(4 - len(chunk) % 4)
            for (value,) in struct.iter_unpack("<i", chunk):
                if value not in allowed:
                    raise ValueError(f"unsupported H3 text tag {value} in {path}")


def _copy_checked(source: Path, destination: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha256 is not None and not destination.exists():
        # The pinned digest can be verified directly against the private copy.
        with tempfile.TemporaryDirectory(prefix=".h3-copy-", dir=destination.parent) as directory:
            temporary = Path(directory) / destination.name
            shutil.copyfile(source, temporary)
            copied_sha = sha256_file(temporary)
            if copied_sha != expected_sha256:
                raise ValueError(f"source SHA differs from its expected receipt: {source}")
            os.link(temporary, destination)
        return {"bytes": destination.stat().st_size, "sha256": copied_sha}
    source_sha = sha256_file(source)
    if expected_sha256 is not None and source_sha != expected_sha256:
        raise ValueError(f"source SHA differs from its expected receipt: {source}")
    if not destination.exists():
        shutil.copyfile(source, destination)
    copied_sha = sha256_file(destination)
    if source_sha != copied_sha or (expected_sha256 and copied_sha != expected_sha256):
        raise ValueError(f"source-bound copy mismatch: {source} -> {destination}")
    return {"bytes": destination.stat().st_size, "sha256": copied_sha}


def _load_runtime_inputs(root: Path, runtime: dict[str, Any], job: Path,
                         values: dict[str, Any], prompt_sha256: str,
                         backend: ConditioningBackendPolicy | None = None):
    raw_job = job / "condition-input"
    raw_job.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(job / "prompt.txt", raw_job / "prompt.txt")
    raw_request = {"profile": values["profile_id"], "mode": values["mode"],
                   "width": values["width"], "height": values["height"],
                   "refs": [row["source_path"] for row in values["references"]]}
    write_json_exclusive(raw_job / "request.json", raw_request)
    if sha256_file(raw_job / "prompt.txt") != prompt_sha256:
        raise ValueError("staged prompt bytes changed before raw 4B encoding")

    raw_result_path = job / "condition-raw-result.json"
    if backend is not None and backend.enabled:
        raw_encoder = SERVICE_ROOT / "optimizations/conditioning-resident-v1/raw_condition.py"
        if not raw_encoder.is_file():
            raise FileNotFoundError(raw_encoder)
        raw_encoder_command = [runtime["python"], str(raw_encoder), "--root", str(root),
                               "--job", str(raw_job), "--result-file", str(raw_result_path),
                               "--service-root", str(SERVICE_ROOT)]
    else:
        raw_encoder = root / "control/prepare_larry_condition.py"
        if not raw_encoder.is_file():
            raise FileNotFoundError(raw_encoder)
        raw_encoder_command = [runtime["python"], str(raw_encoder), "--root", str(root),
                               "--job", str(raw_job), "--result-file", str(raw_result_path)]
    return raw_encoder_command, raw_job, raw_result_path


def _load_raw_condition(job: Path, raw_result_path: Path,
                        values: dict[str, Any], prompt_sha256: str):
    raw_result = read_json(raw_result_path)
    raw_manifest_path = _resolve_path(raw_result.get("raw_clip_manifest", ""), relative_to=job)
    raw_manifest = read_json(raw_manifest_path)
    refs = values["references"]
    source_hashes = [item["source_sha256"] for item in refs]
    expected_resized = raw_manifest.get("reference_sha256s")
    pixel_hashes = raw_manifest.get("reference_pixel_sha256s")
    images = raw_result.get("images")
    if (raw_manifest.get("prompt_sha256") != prompt_sha256
            or raw_manifest.get("source_reference_sha256s") != source_hashes
            or not isinstance(expected_resized, list) or len(expected_resized) != len(refs)
            or not isinstance(pixel_hashes, list) or len(pixel_hashes) != len(refs)
            or raw_result.get("reference_sha256s") != expected_resized
            or not isinstance(images, list) or len(images) != len(refs)):
        raise ValueError("4B raw-condition manifest does not match prompt and ordered sources")
    image_rows = []
    for index, (ref, image_value, expected_sha, expected_pixel_sha) in enumerate(
            zip(refs, images, expected_resized, pixel_hashes, strict=True)):
        image = _resolve_path(image_value, relative_to=raw_manifest_path.parent)
        if sha256_file(image) != expected_sha:
            raise ValueError(f"resized Qwen vision image hash mismatch at order {index}")
        image_prefix = image.with_suffix("")
        pixel_path = Path(str(image_prefix) + ".f32")
        pixel_meta_path = Path(str(image_prefix) + ".json")
        pixel_meta = read_json(pixel_meta_path)
        if (pixel_meta.get("image_sha256") != expected_sha
                or pixel_meta.get("output_sha256") != expected_pixel_sha
                or sha256_file(pixel_path) != expected_pixel_sha):
            raise ValueError(f"resized VAE pixel input differs from Qwen image at order {index}")
        image_rows.append({**ref, "resized_path": str(image),
                           "resized_sha256": expected_sha,
                           "image_prefix": str(image_prefix),
                           "image_f32_sha256": pixel_meta["output_sha256"]})

    condition = _resolve_path(raw_manifest.get("condition_f32", {}).get("path", ""),
                              relative_to=raw_manifest_path.parent)
    tags = _resolve_path(raw_manifest.get("token_tags_i32", {}).get("path", ""),
                         relative_to=raw_manifest_path.parent)
    tokens = int(raw_manifest.get("token_count", -1))
    if tokens <= 0:
        raise ValueError("raw ClipProj condition is empty")
    if (raw_manifest.get("condition_f32", {}).get("shape") != [tokens, CONDITION_WIDTH]
            or raw_manifest.get("token_tags_i32", {}).get("shape") != [tokens]
            or condition.stat().st_size != tokens * CONDITION_WIDTH * 4
            or tags.stat().st_size != tokens * 4
            or raw_manifest["condition_f32"].get("sha256") != scan_float32(
                condition, expected_bytes=tokens * CONDITION_WIDTH * 4)
            or raw_manifest["token_tags_i32"].get("sha256") != sha256_file(tags)):
        raise ValueError("raw ClipProj condition and tag byte shapes or hashes disagree")
    token_ids = raw_manifest_path.parent / "tap/fa-0-token-ids.i32"
    positions = raw_manifest_path.parent / "tap/fa-0-qwen-positions.i32"
    if (token_ids.stat().st_size != tokens * 4
            or positions.stat().st_size != tokens * 16):
        raise ValueError("raw 4B token IDs or Qwen position sidecars have the wrong size")
    _verify_tag_vector(tags, tokens)
    return {"result": raw_result, "manifest": raw_manifest,
            "manifest_path": raw_manifest_path, "images": image_rows,
            "condition": condition, "tags": tags, "token_ids": token_ids,
            "positions": positions, "tokens": tokens}


def _capture_command(runtime: dict[str, Any], job: Path, bundle: Path,
                     raw: dict[str, Any], values: dict[str, Any]) -> list[str]:
    return [str(runtime["capture_binary"]),
            f"--condition={raw['condition']}", f"--tags={raw['tags']}",
            f"--token-ids={raw['token_ids']}", f"--qwen-positions={raw['positions']}",
            f"--prompt={job / 'prompt.txt'}", f"--output-dir={bundle}",
            f"--width={values['width']}", f"--height={values['height']}",
            f"--frames={values['frames']}", f"--fps={values['fps']}",
            f"--steps={values['steps']}", f"--seed={values['seed']}",
            f"--flow-shift={values['video_shift']:g}",
            f"--audio-shift={values['audio_shift']:g}"]


def _validate_capture(capture: dict[str, Any], values: dict[str, Any]) -> None:
    expected = {key: values[key] for key in (
        "width", "height", "frames", "fps", "steps", "seed", "latent_w",
        "latent_h", "latent_t", "audio_length")}
    actual = {key: int(capture.get(key, -1)) for key in expected}
    if actual != expected:
        raise ValueError(f"CPU capture geometry/NFE/audio differs from request: {actual}")
    if (int(capture.get("video_channels", -1)) != VIDEO_CHANNELS
            or int(capture.get("audio_channels", -1)) != AUDIO_CHANNELS):
        raise ValueError("CPU capture channel count differs from the H3 contract")
    if (capture.get("model_forward") is not False or capture.get("vae_forward") is not False
            or float(capture.get("sigma0", -1)) != 1.0):
        raise ValueError("CPU capture is not an untouched sigma-one initial state")
    shape = [values["latent_w"], values["latent_h"], values["latent_t"], 25, 1]
    if capture.get("packed_shape") != shape:
        raise ValueError("CPU capture packed shape differs from dynamic H3 request geometry")
    if int(capture.get("steps", -1)) < 2:
        raise ValueError("CPU capture omitted the per-request denoising schedule")


def _validate_capture_sidecar(bundle: Path, name: str, *, dtype: str,
                              shape: list[int], expected_bytes: int,
                              verified_hashes: dict[str, str] | None = None,
                              verified_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    binary_path = bundle / f"{name}.bin"
    sidecar_path = bundle / f"{name}.json"
    if not binary_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"CPU capture omitted {name} tensor or metadata")
    metadata = read_json(sidecar_path) if verified_metadata is None else verified_metadata
    if (metadata.get("dtype") != dtype or metadata.get("shape") != shape
            or int(metadata.get("bytes", -1)) != expected_bytes
            or binary_path.stat().st_size != expected_bytes):
        raise ValueError(f"CPU capture {name} dtype/shape/size metadata is inconsistent")
    hashes = verified_hashes or {}
    sidecar_sha = hashes.get(sidecar_path.name) or sha256_file(sidecar_path)
    payload_sha = hashes.get(binary_path.name) or sha256_file(binary_path)
    return {"sidecar": sidecar_path.name, "sha256": sidecar_sha,
            "dtype": dtype, "shape": shape, "bytes": expected_bytes,
            "payload_sha256": payload_sha}


def _geometry(values: dict[str, Any]) -> dict[str, int]:
    return {key: int(values[key]) for key in (
        "width", "height", "frames", "fps", "latent_w", "latent_h", "latent_t",
        "audio_length")}


def _profile_assets(service_root: Path, root: Path, runtime: dict[str, Any],
                    profile: dict[str, Any]) -> dict[str, Any]:
    assets = read_json(service_root / "config/assets.json")
    aliases = profile.get("assets", {})
    base = assets.get(aliases.get("base"))
    lora = assets.get(aliases.get("lora"))
    time_grid = assets.get(aliases.get("time_grid"))
    if not all(isinstance(item, dict) for item in (base, lora, time_grid)):
        raise ValueError("selected Larry profile is missing a base, LoRA, or time-grid asset")
    mode = profile["mode"]
    expected_family = "Ref2VA" if mode == "reference-video" else "FL2VA"
    if base.get("family") != expected_family:
        raise ValueError(f"{profile['id']} requires an explicit {expected_family} base")
    if lora.get("sha256") != LARRY_SHA256 or int(lora.get("bytes", -1)) != LARRY_BYTES:
        raise ValueError("selected profile does not bind Larry v4-600 at strength 1")
    if profile["defaults"].get("lora_strength") != 1.0:
        raise ValueError("Larry v4-600 strength must remain 1.0")
    dit_runtime = runtime["dit_runtime"]
    q4_map = Path(dit_runtime["q4_map"]).resolve(strict=True)
    if sha256_file(q4_map) != dit_runtime["q4_map_sha256"]:
        raise ValueError("Q4 map no longer matches the GPU2 runtime asset receipt")

    if expected_family == "FL2VA":
        receipt_path = root / "fasth3/candidate/CPU_ASSETS_FL2VA_T2VA.json"
    else:
        receipt_path = Path(dit_runtime["cpu_asset_receipt"])
    receipt = read_json(receipt_path)
    files = receipt.get("files", {})
    dit = files.get("dit", {})
    q4_record = files.get("q4_map", {})
    if (receipt.get("status") != "CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED"
            or Path(dit.get("path", "")).resolve() != Path(base["path"]).resolve()
            or dit.get("sha256") != base["sha256"]
            or Path(q4_record.get("path", "")).resolve() != q4_map
            or q4_record.get("sha256") != dit_runtime["q4_map_sha256"]):
        raise ValueError(f"{expected_family} base/Q4 map differs from its CPU asset receipt")
    if expected_family == "FL2VA" and receipt.get("base_branch") != "FL2VA":
        raise ValueError("FL2VA receipt has the wrong base branch")

    adapter = Path(lora["path"]).resolve(strict=True)
    larry_receipt_path = root / "larry-assets/ASSET_RECEIPT.json"
    larry_receipt = read_json(larry_receipt_path)
    larry_record = larry_receipt.get("lora", {})
    if (adapter.stat().st_size != LARRY_BYTES
            or larry_record.get("publisher_sha256") != LARRY_SHA256
            or int(larry_record.get("header_inspection", {}).get("bytes", -1)) != LARRY_BYTES
            or sha256_file(adapter) != LARRY_SHA256):
        raise ValueError("Larry v4-600 adapter differs from its author asset receipt")

    encoder = runtime["encoder"]
    fixed = [Path(base["path"]), q4_map, adapter, Path(time_grid["path"]),
             Path(runtime["python"]), Path(runtime["video_vae"]),
             Path(runtime["vae_probe"]), Path(runtime["mlp_script"]),
             Path(runtime["capture_binary"]), Path(runtime["ddr_bound_script"]),
             Path(encoder["vision_probe"]), Path(encoder["text_gguf"]),
             Path(encoder["vision_gguf"]), Path(encoder["mlp_head"]),
             root / "control/prepare_larry_condition.py",
             root / "larry-native/run_larry_refiner.py",
             root / "larry-native/prepare_inputs.py"]
    batch_probe = runtime.get("vae_probe_batch")
    if batch_probe is not None:
        fixed.append(Path(batch_probe["path"]))
    missing = [str(path) for path in fixed if not path.is_file()]
    if missing:
        raise FileNotFoundError("required H3 request asset missing: " + ", ".join(missing))
    if sha256_file(Path(time_grid["path"])) != time_grid["sha256"]:
        raise ValueError("selected author time grid no longer matches its profile asset SHA")
    return {"base": base, "lora": lora, "time_grid": time_grid,
            "adapter": adapter, "q4_map": q4_map,
            "video_vae_path": str(runtime["video_vae"]),
            "asset_receipt": str(receipt_path),
            "asset_receipt_sha256": sha256_file(receipt_path),
            "larry_receipt": str(larry_receipt_path),
            "larry_receipt_sha256": sha256_file(larry_receipt_path),
            "encoder": encoder}


def _stat_contract(path: Path) -> dict[str, Any]:
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size,
            "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns}


def _source_contracts(service_root: Path, root: Path, runtime: dict[str, Any],
                      profile: dict[str, Any], assets: dict[str, Any],
                      backend: ConditioningBackendPolicy | None = None) -> dict[str, Any]:
    if backend is None:
        backend = load_backend_policy(service_root, runtime, profile, assets,
                                      legacy_root=root)
    batch_probe = runtime.get("vae_probe_batch")
    if batch_probe is not None and not isinstance(batch_probe, dict):
        raise ValueError("vae_probe_batch runtime asset must contain path and sha256")
    capture_source = Path(runtime.get("capture_source", ""))
    if not capture_source.is_file():
        capture_source = root / "conditioning/vendor/sampler_input_ref2v_cpu.cpp"
    q4_prep = assets["q4_map"].parent
    old_runtime = q4_prep.parent / "lightx2v-q4-runtime"
    old_refiner_api = old_runtime / "diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py"
    ggml_helper = q4_prep / "lightx2v_ggml_tensor_reference.py"
    source_paths = {
        "prepare_job": Path(__file__).resolve(),
        "payload_io": Path(__file__).with_name("payload_io.py"),
        "raw_encoder": root / "control/prepare_larry_condition.py",
        "request_executor": root / "conditioning/request_executor.py",
        "cpu_capture_source": capture_source,
        "dynamic_bundle_finalizer": root / "conditioning/finalize_dynamic_bundle.py",
        "larry_refiner_runner": root / "larry-native/run_larry_refiner.py",
        "larry_refiner_finalizer": root / "larry-native/prepare_inputs.py",
        "larry_folding": root / "larry-native/folding.py",
        "lora_fold_core": root / "fasth3/candidate/runtime/lora_fold_core.py",
        "clipproj_mlp": Path(runtime["mlp_script"]),
        "q4_ggml_helper": ggml_helper,
        "old_q4_refiner_api": old_refiner_api,
        "profile_json": service_root / "config/profiles" / f"{profile['id']}.json",
        "assets_json": service_root / "config/assets.json",
        "runtime_assets_json": root / "conditioning/runtime_assets.json",
    }
    if backend.config_path is not None:
        source_paths["conditioning_backend_config"] = backend.config_path
    if backend.enabled:
        release_root = service_root / "optimizations/conditioning-resident-v1"
        source_paths.update({
            "raw_encoder": release_root / "raw_condition.py",
            "conditioning_backend_client": release_root / "client.py",
            "conditioning_backend_refiner_client": release_root / "refiner_client.py",
            "resident_python_worker": release_root / "python_worker/conditioning_resident.py",
            "resident_native_encoder_source": release_root / "native_encoder/h3_vision_dual_probe_server_dynamic.cpp",
            "service_config_json": service_root / "config/service.json",
        })
        source_paths.pop("larry_refiner_runner", None)
        source_paths["resident_worker_config"] = next(
            release_root / relative for relative in backend.manifest["_verified_files"]
            if Path(relative).name in ("worker-config.json", "worker_config.json"))
        native_binary_paths = [
            release_root / relative for relative in backend.manifest["_verified_files"]
            if (Path(relative).suffix.lower() in (".so", ".dylib", ".bin")
                or (not Path(relative).suffix
                    and any(token in Path(relative).name.lower()
                            for token in ("encoder", "server"))))
        ]
        for index, binary_path in enumerate(sorted(native_binary_paths)):
            source_paths[f"resident_native_encoder_binary_{index}"] = binary_path
    source_hashes = {name: sha256_file(Path(path).resolve(strict=True))
                     for name, path in source_paths.items()}
    stat_paths = {
        "capture_binary": Path(runtime["capture_binary"]),
        "vae_probe": Path(runtime["vae_probe"]),
        "vision_probe": Path(runtime["encoder"]["vision_probe"]),
        "text_gguf": Path(runtime["encoder"]["text_gguf"]),
        "vision_gguf": Path(runtime["encoder"]["vision_gguf"]),
        "mlp_head": Path(runtime["encoder"]["mlp_head"]),
        "video_vae": Path(runtime["video_vae"]),
        "base_model": Path(assets["base"]["path"]),
        "larry_adapter": assets["adapter"],
        "time_grid": Path(assets["time_grid"]["path"]),
    }
    if backend.enabled:
        stat_paths.pop("vision_probe")
        for index, binary_path in enumerate(sorted(native_binary_paths)):
            stat_paths[f"resident_native_encoder_binary_{index}"] = binary_path
    stat_records = {name: _stat_contract(path) for name, path in stat_paths.items()}
    if batch_probe is not None:
        batch_path = Path(batch_probe["path"]).resolve(strict=True)
        batch_digest = sha256_file(batch_path)
        if batch_digest != batch_probe.get("sha256"):
            raise ValueError("batch VAE probe differs from its runtime SHA-256 receipt")
        stat_records["vae_probe_batch"] = _stat_contract(batch_path)
        stat_records["vae_probe_batch"]["sha256"] = batch_digest
    stat_records["capture_binary"]["sha256"] = sha256_file(stat_paths["capture_binary"])
    stat_records["time_grid"]["sha256"] = sha256_file(stat_paths["time_grid"])
    receipt_path = root / "conditioning/receipt/capture-build-nfe-v2.json"
    capture_receipt = read_json(receipt_path)
    if (capture_receipt.get("status") != "CPU_BUILD_PASS_NOT_GPU_VALIDATED"
            or capture_receipt.get("source_sha256") != source_hashes["cpu_capture_source"]):
        raise ValueError("dynamic CPU capture build receipt does not match its source")
    receipt_binary = Path(capture_receipt.get("binary", ""))
    if not receipt_binary.is_absolute():
        receipt_binary = root / "conditioning" / receipt_binary
    if (receipt_binary.resolve(strict=True) != Path(runtime["capture_binary"]).resolve(strict=True)
            or capture_receipt.get("binary_sha256") != stat_records["capture_binary"]["sha256"]):
        raise ValueError("dynamic CPU capture binary differs from its CPU build receipt")
    backend_contract: dict[str, Any] = {
        "enabled": backend.enabled,
        "release": backend.release,
        "config": ({"path": str(backend.config_path),
                    "sha256": backend.config_sha256}
                   if backend.config_path is not None else None),
    }
    if backend.enabled:
        verified_files = dict(backend.manifest["_verified_files"])
        native_binary_hashes = {
            name: digest for name, digest in verified_files.items()
            if (Path(name).suffix.lower() in (".so", ".dylib", ".bin")
                or (not Path(name).suffix
                    and any(token in Path(name).name.lower()
                            for token in ("encoder", "server"))))
        }
        backend_contract.update({
            "manifest": {"path": str(backend.manifest_path),
                         "sha256": backend.manifest_sha256,
                         "schema": backend.manifest.get("schema"),
                         "status": backend.manifest.get("status")},
            "verified_release_files": verified_files,
            "native_encoder_binary_sha256": {
                str(service_root / "optimizations/conditioning-resident-v1" / name): digest
                for name, digest in native_binary_hashes.items()},
            "assets": backend.expected_assets,
            "actual_producers": {
                "raw_condition_client": {
                    "path": str(source_paths["raw_encoder"]),
                    "sha256": source_hashes["raw_encoder"]},
                "refiner_client": {
                    "path": str(source_paths["conditioning_backend_refiner_client"]),
                    "sha256": source_hashes["conditioning_backend_refiner_client"]},
                "python_worker": {
                    "path": str(source_paths["resident_python_worker"]),
                    "sha256": source_hashes["resident_python_worker"]},
                "native_encoder_source": {
                    "path": str(source_paths["resident_native_encoder_source"]),
                    "sha256": source_hashes["resident_native_encoder_source"]},
                "native_encoder_binary_sha256": {
                    str(service_root / "optimizations/conditioning-resident-v1" / name): digest
                    for name, digest in native_binary_hashes.items()},
                "worker_config": {
                    "path": str(source_paths["resident_worker_config"]),
                    "sha256": source_hashes["resident_worker_config"]},
            },
        })
    return {
        "schema": "h3-condition-source-contracts-v1",
        "source_sha256": source_hashes,
        "runtime_asset_stats": stat_records,
        "capture_build_receipt_sha256": sha256_file(receipt_path),
        "asset_receipt_sha256": assets["asset_receipt_sha256"],
        "larry_receipt_sha256": assets["larry_receipt_sha256"],
        "encoder_family": runtime["encoder"]["family"],
        "conditioning_backend": backend_contract,
    }


def _vae_command(runtime: dict[str, Any], ref: dict[str, Any], output_prefix: Path,
                 values: dict[str, Any]) -> list[str]:
    return [str(runtime["vae_probe"]), "--vae", str(runtime["video_vae"]),
            "--image-prefix", ref["image_prefix"], "--output-prefix", str(output_prefix),
            "--target-w", str(values["width"]), "--target-h", str(values["height"]),
            "--seed", str(values["seed"]), "--threads", "4", "--fa"]


def _load_latent(finalizer, ref: dict[str, Any], index: int, bundle: Path,
                 seed: int) -> dict[str, Any]:
    resize_meta = read_json(Path(ref["resized_path"] + ".json"))
    if resize_meta.get("output_sha256") != sha256_file(Path(ref["resized_path"])):
        raise ValueError(f"VAE source image changed before latent validation at order {index}")
    image_size = tuple(map(int, resize_meta["resized_size"]))
    row = finalizer._load_latent(
        Path(ref["vae_prefix"]), bundle / f"ref-latent-{index:02d}.f32",
        image_size, seed)
    row.update({"order": index, "role": ref["role"],
                "source_image": ref["source_path"],
                "source_sha256": ref["source_sha256"],
                "resized_image": ref["resized_path"],
                "resized_sha256": ref["resized_sha256"]})
    if ref.get("asset_id"):
        row["asset_id"] = ref["asset_id"]
    return row


def _refiner_command(root: Path, runtime: dict[str, Any], assets: dict[str, Any],
                     bundle: Path, profile_id: str | None = None,
                     backend: ConditioningBackendPolicy | None = None) -> list[str]:
    if backend is not None and backend.enabled:
        if profile_id not in SUPPORTED_PROFILES:
            raise ValueError("resident Refiner command requires a canonical profile ID")
        client = SERVICE_ROOT / "optimizations/conditioning-resident-v1/refiner_client.py"
        if not client.is_file():
            raise FileNotFoundError(client)
        return [str(runtime["python"]), str(client),
                "--service-root", str(SERVICE_ROOT), "--root", str(root),
                "--profile-id", profile_id, "--bundle", str(bundle),
                "--output-dir", str(bundle / "refiner")]
    native = root / "larry-native"
    q4_map = assets["q4_map"]
    q4_prep = q4_map.parent
    ggml_helper = q4_prep / "lightx2v_ggml_tensor_reference.py"
    old_runtime = q4_prep.parent / "lightx2v-q4-runtime"
    old_refiner_api = old_runtime / "diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py"
    if not ggml_helper.is_file() or not old_refiner_api.is_file():
        raise FileNotFoundError("the accepted Q4 Refiner helper/API tree is incomplete")
    code = "\n".join((
        "import sys",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(native)!r})",
        "import run_larry_refiner as runner",
        f"sys.path.insert(0, {str(SERVICE_ROOT)!r})",
        "from service.payload_io import request_sha256",
        "runner._sha = request_sha256()",
        f"runner.PROJECT = Path({str(native)!r})",
        f"runner.EXPECTED_GGUF_SHA256 = {assets['base']['sha256']!r}",
        f"runner.GGUF = Path({str(assets['base']['path'])!r})",
        f"runner.Q4_MAP = Path({str(q4_map)!r})",
        f"runner.GGML_HELPER = Path({str(ggml_helper)!r})",
        f"runner.OLD_REF_API = Path({str(old_refiner_api)!r})",
        f"runner.RUNTIME = Path({str(old_runtime)!r})",
        "import prepare_inputs as prep",
        f"prep.PROJECT = Path({str(native)!r})",
        f"prep.BASE_SHA256 = {assets['base']['sha256']!r}",
        "runner.main()",
    ))
    return [str(runtime["python"]), "-c", code,
            "--bundle", str(bundle), "--adapter", str(assets["adapter"]),
            "--q4-gguf", str(assets["base"]["path"]),
            "--q4-map", str(q4_map), "--ggml-helper", str(ggml_helper),
            "--old-refiner-api", str(old_refiner_api),
            "--output-dir", str(bundle / "refiner"), "--min-free-mib", "256"]


def _write_bundle_inputs(root: Path, job: Path, bundle: Path,
                         values: dict[str, Any], profile: dict[str, Any],
                         assets: dict[str, Any], prompt_sha256: str,
                         identity: dict[str, Any], condition_fingerprint: str,
                         request_identity: dict[str, Any], request_fingerprint: str,
                         source_contracts: dict[str, Any],
                         raw: dict[str, Any], capture_native: dict[str, Any]) -> list[dict[str, Any]]:
    tokens = raw["tokens"]
    raw_manifest = raw.get("manifest") or {}
    expected_hashes = {
        "context.bin": raw_manifest.get("condition_f32", {}).get("sha256"),
        "text_tags.bin": raw_manifest.get("token_tags_i32", {}).get("sha256"),
    }
    records = {}
    for name, source in (("context.bin", raw["condition"]),
                         ("text_tags.bin", raw["tags"]),
                         ("encoder_token_ids.i32", raw["token_ids"]),
                         ("encoder_qwen_positions.i32", raw["positions"])):
        records[name] = _copy_checked(source, bundle / name, expected_hashes.get(name))
    prompt_copy = bundle / "effective-prompt.txt"
    records[prompt_copy.name] = _copy_checked(job / "prompt.txt", prompt_copy, prompt_sha256)
    for name in ("packed_input.bin", "model_input.bin"):
        path = bundle / name
        if not path.is_file():
            raise FileNotFoundError(f"CPU capture omitted {path}")
    packed_expected = 25 * values["latent_w"] * values["latent_h"] * values["latent_t"] * 4
    for name, expected in (("context.bin", tokens * CONDITION_WIDTH * 4),
                           ("text_tags.bin", tokens * 4),
                           ("encoder_token_ids.i32", tokens * 4),
                           ("encoder_qwen_positions.i32", tokens * 16)):
        if (bundle / name).stat().st_size != expected:
            raise ValueError(f"captured raw condition sidecar has the wrong size: {name}")
    packed_shape = list(capture_native["packed_shape"])
    copied_hashes = {name: record["sha256"] for name, record in records.items()}
    captured_sidecars = {
        "context": _validate_capture_sidecar(
            bundle, "context", dtype="float32",
            shape=[CONDITION_WIDTH, tokens], expected_bytes=tokens * CONDITION_WIDTH * 4,
            verified_hashes=copied_hashes),
        "text_tags": _validate_capture_sidecar(
            bundle, "text_tags", dtype="int32", shape=[tokens], expected_bytes=tokens * 4,
            verified_hashes=copied_hashes),
        "packed_input": _validate_capture_sidecar(
            bundle, "packed_input", dtype="float32", shape=packed_shape,
            expected_bytes=packed_expected),
        "model_input": _validate_capture_sidecar(
            bundle, "model_input", dtype="float32", shape=packed_shape,
            expected_bytes=packed_expected),
        "timestep": _validate_capture_sidecar(
            bundle, "timestep", dtype="float32", shape=[1], expected_bytes=4),
    }
    for name in ("packed_input", "model_input"):
        records[name + ".bin"] = {
            "bytes": packed_expected, "sha256": captured_sidecars[name]["payload_sha256"]}
    if records["packed_input.bin"]["sha256"] != records["model_input.bin"]["sha256"]:
        raise ValueError("captured sigma-one input has the wrong dynamic size or payload")
    raw_manifest_sha = sha256_file(raw["manifest_path"])
    raw_manifest_in_bundle = bundle / "raw-condition-manifest.json"
    records[raw_manifest_in_bundle.name] = _copy_checked(
        raw["manifest_path"], raw_manifest_in_bundle, raw_manifest_sha)
    raw["manifest_origin_path"] = raw["manifest_path"]
    raw["manifest_path"] = raw_manifest_in_bundle
    producer_sidecars = {
        "prepared-context.json": {
            "dtype": "float32-le", "layout": "token-major",
            "shape": [tokens, CONDITION_WIDTH], **records["context.bin"],
            "producer": "prepare_job.py", "capture_sidecar": "context.json",
            "capture_sidecar_sha256": captured_sidecars["context"]["sha256"],
        },
        "prepared-text-tags.json": {
            "dtype": "int32-le", "shape": [tokens], **records["text_tags.bin"],
            "producer": "prepare_job.py", "capture_sidecar": "text_tags.json",
            "capture_sidecar_sha256": captured_sidecars["text_tags"]["sha256"],
        },
        "prepared-packed-input.json": {
            "dtype": "float32-le", "shape": packed_shape,
            **records["packed_input.bin"], "seed": values["seed"], "sigma0": 1.0,
            "audio_length": values["audio_length"], "producer": "prepare_job.py",
            "capture_sidecar": "packed_input.json",
            "capture_sidecar_sha256": captured_sidecars["packed_input"]["sha256"],
        },
    }
    for name, metadata in producer_sidecars.items():
        metadata_path = bundle / name
        write_json_idempotent(metadata_path, metadata)
        records[name] = {"bytes": metadata_path.stat().st_size,
                         "sha256": sha256_file(metadata_path)}
    write_json_idempotent(bundle / "condition-identity.json", identity)
    records["condition-identity.json"] = {
        "bytes": (bundle / "condition-identity.json").stat().st_size,
        "sha256": sha256_file(bundle / "condition-identity.json")}

    capture_path = bundle / "sampler-cpu-capture-manifest.json"
    capture_native_path = bundle / "sampler-cpu-capture-native-manifest.json"
    if capture_native_path.exists():
        if read_json(capture_native_path) != capture_native:
            raise ValueError("preserved native CPU capture differs from the selected request")
    else:
        if read_json(bundle / "sampler-manifest.json") != capture_native:
            raise ValueError("sampler manifest is not the native CPU capture being assembled")
        shutil.copyfile(bundle / "sampler-manifest.json", capture_native_path)
    native_sha256 = sha256_file(capture_native_path)
    capture = dict(capture_native)
    capture.update({"profile_id": values["profile_id"], "mode": values["mode"],
                    "task": values["task"], "conditioning_mode": values["conditioning_mode"],
                    "identity": identity, "condition_identity": identity,
                    "condition_fingerprint": condition_fingerprint,
                    "request_identity": request_identity,
                    "request_fingerprint": request_fingerprint,
                    "capture_sidecars": captured_sidecars,
                    "native_capture_manifest_sha256": native_sha256,
                    "audio_model_scale_override": 1.0 if values["task"] == "T2V" else None})
    if capture_path.exists():
        old_capture = read_json(capture_path)
        if old_capture.get("native_capture_manifest_sha256") != native_sha256:
            raise ValueError("existing enriched CPU capture belongs to another native capture")
        write_json_atomic(capture_path, capture)
    else:
        write_json_exclusive(capture_path, capture)
    (bundle / "sampler-manifest.json").unlink()

    references = []
    if values["references"]:
        finalizer_path = root / "conditioning/finalize_dynamic_bundle.py"
        sys.path.insert(0, str(root / "conditioning"))
        sys.path.insert(0, str(root / "conditioning/vendor"))
        import importlib.util
        spec = importlib.util.spec_from_file_location("h3_prepare_job_finalizer", finalizer_path)
        if spec is None or spec.loader is None:
            raise ImportError(finalizer_path)
        finalizer = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = finalizer
        spec.loader.exec_module(finalizer)
        for index, ref in enumerate(raw["images"]):
            prefix = job / "vae" / f"latent-{index:02d}"
            ref["vae_prefix"] = str(prefix)
            latent_row = _load_latent(finalizer, ref, index, bundle, values["seed"])
            references.append(latent_row)
    ref_index = {
        "schema": "h3-ref2va-image-latents-v2",
        "profile_id": values["profile_id"],
        "task": values["task"], "reference_count": len(references),
        "reference_identity": {
            "ordered_source_sha256": [row["source_sha256"] for row in references],
            "ordered_resized_sha256": [row["resized_sha256"] for row in references],
        "vae_model_path": assets["video_vae_path"],
            "latent_reuse_is_pixel_identity_checked": True,
        },
        "references": references,
    }
    write_json_idempotent(bundle / "ref-latents.json", ref_index)

    condition_tokens = sum((row["latent_h"] // 2) * (row["latent_w"] // 2)
                           for row in references)
    target_video_tokens = values["latent_t"] * (values["latent_h"] // 2) * (values["latent_w"] // 2)
    identity_hash = condition_fingerprint
    base_family = assets["base"]["family"]
    sampler: dict[str, Any] = {
        "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
        "profile_id": values["profile_id"], "mode": values["mode"],
        "task": values["task"], "task_mode": values["task"],
        "task_family": "Ref2VA", "base_family": base_family,
        "conditioning_mode": values["conditioning_mode"],
        "request_id": job.name, "status": "REFINER_NOT_RUN",
        "identity": identity, "condition_identity": identity,
        "condition_fingerprint": identity_hash,
        "condition_identity_file": str(bundle / "condition-identity.json"),
        "request_identity": request_identity,
        "request_fingerprint": request_fingerprint,
        "source_contracts": source_contracts,
        "prompt": {"path": str(prompt_copy), "sha256": prompt_sha256},
        "prompt_sha256": prompt_sha256, "seed": values["seed"],
        **{key: values[key] for key in ("width", "height", "frames", "fps", "steps")},
        "geometry": _geometry(values),
        "audio_length": values["audio_length"],
        "video_channels": VIDEO_CHANNELS, "audio_channels": AUDIO_CHANNELS,
        "sampling": {"nfe": values["steps"], "nfe_source": values["nfe_source"],
                     "scheduler": values["scheduler"], "video_shift": values["video_shift"],
                     "audio_shift": values["audio_shift"], "cfg": values["cfg"]},
        "geometry_qualification": "profile_pixel_budget_and_32_multiple",
        "base_model": {"path": assets["base"]["path"],
                        "sha256": assets["base"]["sha256"], "branch": base_family},
        "lora": {"path": str(assets["adapter"]), "sha256": assets["lora"]["sha256"],
                 "declared_nfe": values["steps"], "scale": values["lora_strength"]},
        "encoder": {
            "family": assets["encoder"]["family"],
            "text_gguf": assets["encoder"]["text_gguf"],
            "vision_gguf": assets["encoder"]["vision_gguf"],
            "mlp_head": assets["encoder"]["mlp_head"],
            "mlp_head_sha256": assets["encoder"]["mlp_head_sha256"],
            "tap_layer": int(assets["encoder"]["tap_layer"])},
        "references": references, "reference_count": len(references),
        "condition_dimensions": {"text_tokens": tokens,
                                 "reference_tokens": condition_tokens,
                                 "target_video_tokens": target_video_tokens},
        "condition_tokens": condition_tokens, "text_token_count": tokens,
        "context_sha256": records["context.bin"]["sha256"],
        "text_tags_sha256": records["text_tags.bin"]["sha256"],
        "bundle_files": records,
        "capture": {"model_forward": False, "vae_forward": False,
                    "request_geometry_noise": True, "sigma0": 1.0,
                    "source": str(capture_path),
                    "source_sha256": sha256_file(capture_path),
                    "audio_length": values["audio_length"],
                    "video_channels": VIDEO_CHANNELS,
                    "audio_channels": AUDIO_CHANNELS,
                    "audio_model_scale_override": 1.0 if values["task"] == "T2V" else None},
        "source": {"raw_condition_manifest": str(raw["manifest_path"]),
                   "raw_condition_manifest_sha256": sha256_file(raw["manifest_path"]),
                   "ordered_source_sha256": [row["source_sha256"] for row in values["references"]],
                   "ordered_resized_sha256": [row["resized_sha256"] for row in raw["images"]],
                   "reference_count": len(references),
                   "initial_state_sha256": records["packed_input.bin"]["sha256"],
                   "request_identity": request_identity,
                   "request_fingerprint": request_fingerprint},
        "refiner": {"status": "NOT_RUN", "adapter_sha256": assets["lora"]["sha256"],
                    "static_pair_count": STATIC_REFINER_PAIRS,
                    "static_modules_per_block": list(STATIC_REFINER_MODULES)},
        "quality_verified": False, "main_dit_run": False,
    }
    if values["task"] == "T2V":
        sampler["audio_model_scale_override"] = 1.0
    write_json_atomic(bundle / "sampler-manifest.json", sampler)

    write_json_idempotent(bundle / "input-preparation.json", {
        "schema": "h3-larry-dynamic-input-preparation-v1",
        "status": "LARRY_INPUTS_READY_FOR_MATCHED_SAMPLER",
        "request_id": job.name, "profile_id": values["profile_id"],
        "task": values["task"], "conditioning_mode": values["conditioning_mode"],
        "request": {key: values[key] for key in (
            "width", "height", "frames", "fps", "steps", "seed", "audio_length",
            "requested_duration_seconds", "effective_duration_seconds", "cfg",
            "lora_strength", "video_shift", "audio_shift", "scheduler")},
        "condition_identity": identity, "condition_fingerprint": condition_fingerprint,
        "request_identity": request_identity, "request_fingerprint": request_fingerprint,
        "source_contracts": source_contracts,
        "prompt_sha256": prompt_sha256,
        "raw_condition_shape": [tokens, CONDITION_WIDTH],
        "raw_condition_dtype": "float32-le",
        "raw_condition_sha256": records["context.bin"]["sha256"],
        "text_tags_shape": [tokens], "text_tags_dtype": "int32-le",
        "text_tags_sha256": records["text_tags.bin"]["sha256"],
        "reference_count": len(references),
        "reference_source_sha256": [row["source_sha256"] for row in references],
        "reference_resized_sha256": [row["resized_sha256"] for row in references],
        "reference_latent_sha256": [row["sha256"] for row in references],
        "capture_manifest_sha256": sha256_file(capture_path),
        "initial_state_sha256": records["packed_input.bin"]["sha256"],
        "audio_model_scale_override": 1.0 if values["task"] == "T2V" else None,
        "refiner_run": False, "dit_run": False,
        "vae_run": bool(references), "gpu_used": True,
        "quality_verified": False, "file_records": records,
    })
    return references


def _validate_refiner(bundle: Path, values: dict[str, Any], assets: dict[str, Any],
                      identity: dict[str, Any], condition_fingerprint: str,
                      request_identity: dict[str, Any], request_fingerprint: str,
                      tokens: int) -> dict[str, Any]:
    refiner_manifest_path = bundle / "refiner/manifest.json"
    refined_path = bundle / "refiner/refined_context.f32"
    if not refiner_manifest_path.is_file() or not refined_path.is_file():
        raise FileNotFoundError("Larry refiner omitted its context or output manifest")
    manifest = read_json(refiner_manifest_path)
    expected_bytes = tokens * REFINER_WIDTH * 4
    if refined_path.stat().st_size != expected_bytes:
        raise ValueError("Larry refined context does not have token-major F32 [tokens,5376] size")
    refined_sha = scan_float32(refined_path, expected_bytes=expected_bytes)
    weights = manifest.get("weights", {})
    input_condition = manifest.get("input_condition", {})
    if (manifest.get("finite") is not True
            or manifest.get("identity") != identity
            or manifest.get("condition_identity") != identity
            or manifest.get("condition_fingerprint") != condition_fingerprint
            or manifest.get("profile_id") != values["profile_id"]
            or weights.get("family") != "Ref2V"
            or weights.get("dit_sha256") != assets["base"]["sha256"]
            or weights.get("adapter_sha256") != assets["lora"]["sha256"]
            or float(weights.get("effective_scale", -1)) != values["lora_strength"]
            or input_condition.get("sha256") != sha256_file(bundle / "context.bin")
            or input_condition.get("tags_sha256") != sha256_file(bundle / "text_tags.bin")
            or input_condition.get("token_ids_sha256") != sha256_file(bundle / "encoder_token_ids.i32")
            or input_condition.get("positions_sha256") != sha256_file(bundle / "encoder_qwen_positions.i32")
            or manifest.get("output_sha256") != refined_sha):
        raise ValueError("Refiner finite output hash/identity/asset receipt differs from request")
    output = manifest.get("output", {})
    if output and (output.get("shape") != [tokens, REFINER_WIDTH]
                   or output.get("sha256") != refined_sha):
        raise ValueError("Refiner output record differs from the checked F32 output")

    # Retain the exact runner receipt, then add request geometry/NFE provenance
    # without changing the legacy identity consumed by the accepted checker.
    runner_manifest_path = bundle / "refiner/runner-manifest.json"
    if runner_manifest_path.exists():
        raise FileExistsError(runner_manifest_path)
    runner_manifest_sha = sha256_file(refiner_manifest_path)
    shutil.copyfile(refiner_manifest_path, runner_manifest_path)
    if sha256_file(runner_manifest_path) != runner_manifest_sha:
        raise ValueError("preserved Refiner runner manifest hash changed during copy")
    manifest["runner_manifest"] = str(runner_manifest_path)
    manifest["runner_manifest_sha256"] = runner_manifest_sha
    manifest["request_identity"] = request_identity
    manifest["request_fingerprint"] = request_fingerprint
    write_json_atomic(refiner_manifest_path, manifest)
    manifest_sha = sha256_file(refiner_manifest_path)
    sampler_path = bundle / "sampler-manifest.json"
    sampler = read_json(sampler_path)
    sampler["status"] = "CONDITION_READY_QUALITY_UNVERIFIED"
    sampler["refiner"] = {
        "status": "PASS", "manifest": str(refiner_manifest_path),
        "manifest_sha256": manifest_sha, "context": str(refined_path),
        "context_sha256": refined_sha,
        "runner_manifest": str(runner_manifest_path),
        "runner_manifest_sha256": runner_manifest_sha,
        "adapter_sha256": assets["lora"]["sha256"],
        "static_pair_count": STATIC_REFINER_PAIRS,
        "static_modules_per_block": list(STATIC_REFINER_MODULES),
    }
    sampler["refiner_manifest_sha256"] = manifest_sha
    sampler["refined_context_sha256"] = refined_sha
    sampler["request_identity"] = request_identity
    sampler["request_fingerprint"] = request_fingerprint
    write_json_atomic(sampler_path, sampler)
    prep_path = bundle / "input-preparation.json"
    prep = read_json(prep_path)
    prep.update(status="LARRY_INPUTS_READY_FOR_MATCHED_SAMPLER",
                refiner_run=True, refiner_manifest_sha256=manifest_sha,
                refined_context_sha256=refined_sha)
    prep["file_records"]["refiner/manifest.json"] = {
        "bytes": refiner_manifest_path.stat().st_size, "sha256": manifest_sha}
    prep["file_records"]["refiner/runner-manifest.json"] = {
        "bytes": runner_manifest_path.stat().st_size,
        "sha256": runner_manifest_sha}
    prep["file_records"]["refiner/refined_context.f32"] = {
        "bytes": refined_path.stat().st_size, "sha256": refined_sha}
    write_json_atomic(prep_path, prep)
    return {"manifest": refiner_manifest_path, "manifest_sha256": manifest_sha,
            "runner_manifest": runner_manifest_path,
            "runner_manifest_sha256": runner_manifest_sha,
            "context": refined_path, "context_sha256": refined_sha}


def _cache_dir(root: Path, request_fingerprint: str) -> Path:
    return root / "var/larry-condition-bundle-cache" / request_fingerprint


def _cache_file_records(bundle: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in bundle.rglob("*") if item.is_file()):
        relative = path.relative_to(bundle).as_posix()
        records[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return records


def _verify_complete_cache(cache: Path, values: dict[str, Any],
                           request_identity: dict[str, Any], request_fingerprint: str,
                           condition_identity: dict[str, Any], condition_fingerprint: str,
                           assets: dict[str, Any]) -> Path:
    marker_path = cache / "cache-manifest.json"
    bundle = cache / "bundle"
    if not marker_path.is_file() or not bundle.is_dir():
        raise ValueError(f"condition cache entry is incomplete and will not be overwritten: {cache}")
    marker = read_json(marker_path)
    if (marker.get("schema") != "h3-larry-complete-condition-cache-v1"
            or marker.get("request_identity") != request_identity
            or marker.get("request_fingerprint") != request_fingerprint
            or marker.get("condition_identity") != condition_identity
            or marker.get("condition_fingerprint") != condition_fingerprint):
        raise ValueError(f"condition cache identity mismatch; refusing to reuse/overwrite: {cache}")
    records = marker.get("bundle_files")
    if not isinstance(records, dict):
        raise ValueError(f"condition cache has no file ledger: {cache}")
    actual_paths = {item.relative_to(bundle).as_posix(): item
                    for item in bundle.rglob("*") if item.is_file()}
    if set(actual_paths) != set(records):
        raise ValueError(f"condition cache file set differs from its ledger: {cache}")
    fingerprints = {}
    for name, record in records.items():
        path = actual_paths[name]
        digest, identity = sha256_with_identity(path)
        if (identity[2] != int(record.get("bytes", -1))
                or digest != record.get("sha256")):
            raise ValueError(f"condition cache payload hash mismatch: {path}")
        fingerprints[name] = identity
    checked_hashes = {name: record["sha256"] for name, record in records.items()}

    def checked_json(name):
        data = actual_paths[name].read_bytes()
        if hashlib.sha256(data).hexdigest() != checked_hashes[name]:
            raise ValueError(f"condition cache metadata changed while verifying: {name}")
        document = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError(f"condition cache metadata is not an object: {name}")
        return document

    sampler = checked_json("sampler-manifest.json")
    if (sampler.get("schema") != "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1"
            or sampler.get("profile_id") != values["profile_id"]
            or sampler.get("request_fingerprint") != request_fingerprint
            or sampler.get("request_identity") != request_identity
            or sampler.get("source_contracts") != request_identity.get("source_contracts")
            or sampler.get("condition_identity") != condition_identity
            or sampler.get("condition_fingerprint") != condition_fingerprint
            or sampler.get("base_model", {}).get("sha256") != assets["base"]["sha256"]
            or sampler.get("lora", {}).get("sha256") != assets["lora"]["sha256"]
            or sampler.get("geometry") != _geometry(values)
            or sampler.get("reference_count") != len(values["references"])
            or sampler.get("audio_length") != values["audio_length"]
            or sampler.get("video_channels") != VIDEO_CHANNELS
            or sampler.get("audio_channels") != AUDIO_CHANNELS):
        raise ValueError(f"condition cache sampler manifest differs from request: {cache}")
    if (sampler.get("source", {}).get("raw_condition_manifest")
            != str(bundle / "raw-condition-manifest.json")
            or sampler.get("source", {}).get("raw_condition_manifest_sha256")
            != checked_hashes.get("raw-condition-manifest.json")
            or "raw-condition-manifest.json" not in checked_hashes):
        raise ValueError(f"condition cache raw source manifest is not bundle-local: {cache}")
    if checked_json("condition-identity.json") != condition_identity:
        raise ValueError(f"condition cache legacy Refiner identity file differs: {cache}")
    capture_path = bundle / "sampler-cpu-capture-manifest.json"
    capture = checked_json(capture_path.name)
    _validate_capture(capture, values)
    if ("sampler-cpu-capture-native-manifest.json" not in checked_hashes
            or capture.get("native_capture_manifest_sha256") != checked_hashes[
                "sampler-cpu-capture-native-manifest.json"]):
        raise ValueError(f"condition cache native capture receipt mismatch: {cache}")
    expected_packed_bytes = (25 * values["latent_w"] * values["latent_h"]
                             * values["latent_t"] * 4)
    expected_sidecars = {
        "context": {"dtype": "float32", "shape": [CONDITION_WIDTH,
                                                     int(sampler["text_token_count"])],
                    "bytes": int(sampler["text_token_count"]) * CONDITION_WIDTH * 4},
        "text_tags": {"dtype": "int32", "shape": [int(sampler["text_token_count"])],
                      "bytes": int(sampler["text_token_count"]) * 4},
        "packed_input": {"dtype": "float32", "shape": capture["packed_shape"],
                          "bytes": expected_packed_bytes},
        "model_input": {"dtype": "float32", "shape": capture["packed_shape"],
                         "bytes": expected_packed_bytes},
        "timestep": {"dtype": "float32", "shape": [1], "bytes": 4},
    }
    recorded_sidecars = capture.get("capture_sidecars")
    if not isinstance(recorded_sidecars, dict):
        raise ValueError(f"condition cache has no preserved capture sidecar ledger: {cache}")
    for name, expected in expected_sidecars.items():
        actual = _validate_capture_sidecar(
            bundle, name, dtype=expected["dtype"], shape=expected["shape"],
            expected_bytes=expected["bytes"], verified_hashes=checked_hashes,
            verified_metadata=checked_json(f"{name}.json"))
        if recorded_sidecars.get(name) != actual:
            raise ValueError(f"condition cache capture sidecar ledger differs for {name}: {cache}")
    refiner_path = bundle / "refiner/manifest.json"
    runner_manifest_path = bundle / "refiner/runner-manifest.json"
    refined_path = bundle / "refiner/refined_context.f32"
    refiner = checked_json("refiner/manifest.json")
    weights = refiner.get("weights", {})
    tokens = int(sampler.get("text_token_count", -1))
    if (tokens <= 0 or refiner.get("finite") is not True
            or refiner.get("identity") != condition_identity
            or refiner.get("condition_identity") != condition_identity
            or refiner.get("condition_fingerprint") != condition_fingerprint
            or refiner.get("request_identity") != request_identity
            or refiner.get("request_fingerprint") != request_fingerprint
            or not runner_manifest_path.is_file()
            or refiner.get("runner_manifest_sha256") != checked_hashes[
                "refiner/runner-manifest.json"]
            or weights.get("family") != "Ref2V"
            or weights.get("dit_sha256") != assets["base"]["sha256"]
            or weights.get("adapter_sha256") != assets["lora"]["sha256"]
            or float(weights.get("effective_scale", -1)) != values["lora_strength"]
            or refined_path.stat().st_size != tokens * REFINER_WIDTH * 4
            or refiner.get("output_sha256") != checked_hashes["refiner/refined_context.f32"]
            or sampler.get("refiner_manifest_sha256") != checked_hashes["refiner/manifest.json"]):
        raise ValueError(f"condition cache has no complete matching Refiner output: {cache}")
    refs = checked_json("ref-latents.json").get("references")
    if not isinstance(refs, list) or len(refs) != len(values["references"]):
        raise ValueError(f"condition cache reference count differs from request: {cache}")
    for row, current in zip(refs, values["references"], strict=True):
        relative = Path(str(row.get("file", ""))).as_posix()
        if (row.get("order") != current["order"]
                or row.get("source_sha256") != current["source_sha256"]
                or row.get("role") != current["role"]
                or relative not in checked_hashes
                or checked_hashes[relative] != row.get("sha256")):
            raise ValueError(f"condition cache ordered reference differs from request: {cache}")
    for name, identity in fingerprints.items():
        if file_identity(actual_paths[name].stat()) != identity:
            raise ValueError(f"condition cache payload changed while verifying: {actual_paths[name]}")
    return bundle


def _link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def _copy_cached_bundle(source: Path, destination: Path, job: Path,
                        values: dict[str, Any], identity: dict[str, Any],
                        request_identity: dict[str, Any], request_fingerprint: str) -> dict[str, Any]:
    shutil.copytree(source, destination, copy_function=_link_or_copy)
    sampler_path = destination / "sampler-manifest.json"
    sampler = read_json(sampler_path)
    sampler["request_id"] = job.name
    sampler["prompt"]["path"] = str(destination / "effective-prompt.txt")
    sampler["condition_identity_file"] = str(destination / "condition-identity.json")
    sampler["request_identity"] = request_identity
    sampler["request_fingerprint"] = request_fingerprint
    sampler["source"]["raw_condition_manifest"] = str(
        destination / "raw-condition-manifest.json")
    sampler["source"]["raw_condition_manifest_sha256"] = sha256_file(
        destination / "raw-condition-manifest.json")
    sampler["capture"]["source"] = str(
        destination / "sampler-cpu-capture-manifest.json")
    sampler_refs = sampler.get("references", [])
    for row, current in zip(sampler_refs, values["references"], strict=True):
        row["role"] = current["role"]
        row["source_image"] = current["source_path"]
        row["source_path"] = current["source_path"]
        if current.get("asset_id"):
            row["asset_id"] = current["asset_id"]
    ref_index_path = destination / "ref-latents.json"
    ref_index = read_json(ref_index_path)
    for row, current in zip(ref_index.get("references", []), values["references"], strict=True):
        row["role"] = current["role"]
        row["source_image"] = current["source_path"]
        row["source_path"] = current["source_path"]
        if current.get("asset_id"):
            row["asset_id"] = current["asset_id"]
    write_json_atomic(ref_index_path, ref_index)
    refiner_path = destination / "refiner/manifest.json"
    runner_manifest_path = destination / "refiner/runner-manifest.json"
    refiner = read_json(refiner_path)
    refiner["request_identity"] = request_identity
    refiner["request_fingerprint"] = request_fingerprint
    refiner["runner_manifest"] = str(runner_manifest_path)
    input_condition = refiner.get("input_condition", {})
    input_condition["path"] = str(destination / "context.bin")
    output = refiner.get("output", {})
    if output:
        output["path"] = str(destination / "refiner/refined_context.f32")
    write_json_atomic(refiner_path, refiner)
    manifest_sha = sha256_file(refiner_path)
    refined_path = destination / "refiner/refined_context.f32"
    refined_sha = sha256_file(refined_path)
    runner_sha = sha256_file(runner_manifest_path)
    sampler["refiner_manifest_sha256"] = manifest_sha
    sampler["refined_context_sha256"] = refined_sha
    sampler["refiner"] = {
        "status": "PASS", "manifest": str(refiner_path),
        "manifest_sha256": manifest_sha,
        "context": str(refined_path), "context_sha256": refined_sha,
        "runner_manifest": str(runner_manifest_path),
        "runner_manifest_sha256": runner_sha,
        "adapter_sha256": sampler["lora"]["sha256"],
        "static_pair_count": STATIC_REFINER_PAIRS,
        "static_modules_per_block": list(STATIC_REFINER_MODULES),
    }
    write_json_atomic(sampler_path, sampler)
    prep_path = destination / "input-preparation.json"
    prep = read_json(prep_path)
    prep["request_id"] = job.name
    prep["request_identity"] = request_identity
    prep["request_fingerprint"] = request_fingerprint
    prep["cache_reused"] = True
    prep["refiner_manifest_sha256"] = manifest_sha
    prep["refined_context_sha256"] = refined_sha
    prep["file_records"]["refiner/manifest.json"] = {
        "bytes": refiner_path.stat().st_size, "sha256": manifest_sha}
    prep["file_records"]["refiner/runner-manifest.json"] = {
        "bytes": runner_manifest_path.stat().st_size,
        "sha256": runner_sha}
    prep["file_records"]["refiner/refined_context.f32"] = {
        "bytes": refined_path.stat().st_size,
        "sha256": refined_sha}
    write_json_atomic(prep_path, prep)
    return {"manifest": refiner_path, "manifest_sha256": manifest_sha,
            "runner_manifest": runner_manifest_path, "runner_manifest_sha256": runner_sha,
            "context": refined_path, "context_sha256": refined_sha}


def _publish_complete_cache(root: Path, bundle: Path,
                            identity: dict[str, Any], condition_fingerprint: str,
                            request_identity: dict[str, Any], request_fingerprint: str) -> Path:
    cache = _cache_dir(root, request_fingerprint)
    if cache.exists():
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{request_fingerprint[:12]}-",
                                     dir=cache.parent))
    try:
        cached_bundle = temporary / "bundle"
        published_bundle = cache / "bundle"
        shutil.copytree(bundle, cached_bundle, copy_function=_link_or_copy)
        sampler_path = cached_bundle / "sampler-manifest.json"
        sampler = read_json(sampler_path)
        sampler["prompt"]["path"] = str(published_bundle / "effective-prompt.txt")
        sampler["condition_identity_file"] = str(published_bundle / "condition-identity.json")
        sampler["source"]["raw_condition_manifest"] = str(
            published_bundle / "raw-condition-manifest.json")
        sampler["capture"]["source"] = str(
            published_bundle / "sampler-cpu-capture-manifest.json")
        refiner_path = cached_bundle / "refiner/manifest.json"
        published_refiner = published_bundle / "refiner/manifest.json"
        runner_manifest_path = cached_bundle / "refiner/runner-manifest.json"
        published_runner_manifest = published_bundle / "refiner/runner-manifest.json"
        refined_path = cached_bundle / "refiner/refined_context.f32"
        published_refined = published_bundle / "refiner/refined_context.f32"
        refiner = read_json(refiner_path)
        refiner["runner_manifest"] = str(published_runner_manifest)
        refiner["input_condition"]["path"] = str(published_bundle / "context.bin")
        if refiner.get("output"):
            refiner["output"]["path"] = str(published_refined)
        write_json_atomic(refiner_path, refiner)
        refiner_sha = sha256_file(refiner_path)
        refined_sha = sha256_file(refined_path)
        sampler["refiner_manifest_sha256"] = refiner_sha
        sampler["refined_context_sha256"] = refined_sha
        sampler["refiner"] = {
            "status": "PASS", "manifest": str(published_refiner),
            "manifest_sha256": refiner_sha,
            "context": str(published_refined),
            "context_sha256": refined_sha,
            "runner_manifest": str(published_runner_manifest),
            "runner_manifest_sha256": sha256_file(runner_manifest_path),
            "adapter_sha256": sampler["lora"]["sha256"],
            "static_pair_count": STATIC_REFINER_PAIRS,
            "static_modules_per_block": list(STATIC_REFINER_MODULES),
        }
        write_json_atomic(sampler_path, sampler)
        prep_path = cached_bundle / "input-preparation.json"
        prep = read_json(prep_path)
        prep["refiner_manifest_sha256"] = refiner_sha
        prep["refined_context_sha256"] = refined_sha
        prep["file_records"]["refiner/manifest.json"] = {
            "bytes": refiner_path.stat().st_size, "sha256": refiner_sha}
        write_json_atomic(prep_path, prep)
        marker = {
            "schema": "h3-larry-complete-condition-cache-v1",
            "condition_identity": identity,
            "condition_fingerprint": condition_fingerprint,
            "request_identity": request_identity,
            "request_fingerprint": request_fingerprint,
            "bundle_files": _cache_file_records(cached_bundle),
        }
        write_json_exclusive(temporary / "cache-manifest.json", marker)
        try:
            os.rename(temporary, cache)
        except FileExistsError:
            shutil.rmtree(temporary)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return cache


def _result_reference(row: dict[str, Any], bundle: Path) -> dict[str, Any]:
    source_path = row.get("source_path") or row.get("source_image")
    resized_path = row.get("resized_path") or row.get("resized_image")
    if not isinstance(source_path, str) or not isinstance(resized_path, str):
        raise ValueError("prepared reference latent row has no original/resized image path")
    return {"order": row["order"], "role": row["role"],
            "asset_id": row.get("asset_id"), "source_path": source_path,
            "source_sha256": row["source_sha256"], "resized_path": resized_path,
            "resized_sha256": row["resized_sha256"],
            "latent_path": str(bundle / row["file"]),
            "latent_sha256": row["sha256"]}


def _build_result(job: Path, bundle: Path, values: dict[str, Any],
                  raw: dict[str, Any], identity: dict[str, Any],
                  condition_fingerprint: str, request_identity: dict[str, Any],
                  request_fingerprint: str, refiner: dict[str, Any],
                  cache_reused: bool) -> dict[str, Any]:
    sampler_path = bundle / "sampler-manifest.json"
    refined_path = bundle / "refiner/refined_context.f32"
    result = {
        "schema": "h3-prepared-dynamic-condition-job-v1",
        "status": "READY_FOR_MATCHED_SAMPLER",
        "request_id": job.name, "profile_id": values["profile_id"],
        "task": values["task"], "conditioning_mode": values["conditioning_mode"],
        "request": {**{key: values[key] for key in (
            "profile_id", "mode", "task", "conditioning_mode", "width", "height",
            "frames", "fps", "steps", "seed", "audio_length", "cfg", "lora_strength",
            "video_shift", "audio_shift", "scheduler", "requested_duration_seconds",
            "effective_duration_seconds")},
            "profile": values["profile_id"],
            "prompt": {"path": str(bundle / "effective-prompt.txt"),
                       "sha256": sha256_file(bundle / "effective-prompt.txt")},
            "refs": [row["source_path"] for row in values["references"]],
            "reference_assets": [
                {"order": row["order"], "role": row["role"],
                 "asset_id": row.get("asset_id"),
                 "path": row["source_path"], "sha256": row["source_sha256"]}
                for row in values["references"]],
        },
        "references": [_result_reference(row, bundle) for row in
                       read_json(bundle / "ref-latents.json")["references"]],
        "reference_count": len(values["references"]),
        "condition_identity": identity, "condition_fingerprint": condition_fingerprint,
        "request_identity": request_identity, "request_fingerprint": request_fingerprint,
        "source_contracts": request_identity.get("source_contracts", {}),
        "raw_condition_manifest": str(raw["manifest_path"]),
        "raw_condition_manifest_sha256": sha256_file(raw["manifest_path"]),
        "raw_condition_f32": str(bundle / "context.bin"),
        "raw_condition_sha256": sha256_file(bundle / "context.bin"),
        "raw_condition_dtype": "float32-le",
        "raw_condition_shape": [raw["tokens"], CONDITION_WIDTH],
        "text_tags_i32": str(bundle / "text_tags.bin"),
        "text_tags_sha256": sha256_file(bundle / "text_tags.bin"),
        "bundle": str(bundle), "bundle_manifest": str(sampler_path),
        "bundle_manifest_sha256": sha256_file(sampler_path),
        "refined_context": str(refined_path),
        "refined_context_sha256": sha256_file(refined_path),
        "refiner_manifest": str(refiner["manifest"]),
        "refiner_manifest_sha256": refiner["manifest_sha256"],
        "runner_refiner_manifest": str(refiner["runner_manifest"]),
        "runner_refiner_manifest_sha256": refiner["runner_manifest_sha256"],
        "audio_length": values["audio_length"],
        "video_channels": VIDEO_CHANNELS, "audio_channels": AUDIO_CHANNELS,
        "audio_model_scale_override": 1.0 if values["task"] == "T2V" else None,
        "static_refiner_pairs": STATIC_REFINER_PAIRS,
        "static_refiner_modules_per_block": list(STATIC_REFINER_MODULES),
        "cache_reused": cache_reused,
        "main_dit_run": False, "quality_verified": False,
        "gpu_used": True, "vae_run": bool(values["references"]),
    }
    return result


def _metadata_resume_identity_matches(old: Any, current: dict[str, Any]) -> bool:
    if not isinstance(old, dict):
        return False
    old_value, current_value = dict(old), dict(current)
    # These fields were added to make the identity directly consumable by the
    # current worker validator. The already verified nested geometry and
    # ordered_references fields carry the same values in the failed capture.
    for key in ("references", "latent_w", "latent_h"):
        old_value.pop(key, None)
        current_value.pop(key, None)
    old_sources = old_value.get("source_contracts")
    current_sources = current_value.get("source_contracts")
    if not isinstance(old_sources, dict) or not isinstance(current_sources, dict):
        return False
    old_sources = json.loads(json.dumps(old_sources))
    current_sources = json.loads(json.dumps(current_sources))
    old_source_hashes = old_sources.get("source_sha256")
    current_source_hashes = current_sources.get("source_sha256")
    if not isinstance(old_source_hashes, dict) or not isinstance(current_source_hashes, dict):
        return False
    if ("prepare_job" not in old_source_hashes
            or "prepare_job" not in current_source_hashes):
        return False
    old_source_hashes["prepare_job"] = current_source_hashes["prepare_job"]
    if "payload_io" not in old_source_hashes and "payload_io" in current_source_hashes:
        # Older captured jobs predate the extraction of the byte validators.
        old_source_hashes["payload_io"] = current_source_hashes["payload_io"]
    old_stats = old_sources.get("runtime_asset_stats", {})
    current_stats = current_sources.get("runtime_asset_stats", {})
    old_grid, current_grid = old_stats.get("time_grid"), current_stats.get("time_grid")
    if isinstance(old_grid, dict) and isinstance(current_grid, dict):
        if ("sha256" not in old_grid
                and {key: value for key, value in old_grid.items() if key != "sha256"}
                == {key: value for key, value in current_grid.items() if key != "sha256"}):
            old_grid["sha256"] = current_grid["sha256"]
    old_value["source_contracts"] = old_sources
    current_value["source_contracts"] = current_sources
    return old_value == current_value


def _resume_captured_job(args: argparse.Namespace) -> dict[str, Any]:
    """Resume only the approved metadata-collision T2V768 job from its CPU capture."""
    service_root = Path(__file__).resolve().parents[1]
    root, job = args.root.resolve(strict=True), args.job.resolve(strict=True)
    result_path = args.result_file.resolve()
    state_path = job / "request-state.json"
    jobs_root = (service_root / "data/jobs").resolve()
    if (job.name != "preflight-custom-t2v768-20261104"
            or not job.is_relative_to(jobs_root)):
        raise ValueError("--resume-captured is limited to preflight-custom-t2v768-20261104")
    if result_path.parent.resolve() != job:
        raise ValueError("captured-job resume result must be written inside the selected job")
    if result_path.exists():
        raise FileExistsError(result_path)
    if not state_path.is_file():
        raise FileNotFoundError("captured-job resume requires the original failed request state")
    state = read_json(state_path)
    if state.get("status") != "FAILED" or state.get("request_id") != job.name:
        raise ValueError("captured-job resume requires this request's original FAILED state")
    if state.get("resume_history") or (job / "resume-history.json").exists():
        raise FileExistsError("this failed capture already has a resume attempt")
    error = str(state.get("error", ""))
    if "context.json" not in error:
        raise ValueError("resume only applies to the recorded capture-sidecar collision")
    stages = state.get("stages")
    if not isinstance(stages, list):
        raise ValueError("failed request state has no stage ledger")
    passed = {row.get("name") for row in stages if isinstance(row, dict)
              and row.get("status") == "PASS"}
    if not {"raw_4b_vision_clipproj", "cpu_capture_sigma1_geometry_noise"}.issubset(passed):
        raise ValueError("resume requires verified PASS records for raw 4B and CPU capture")

    request = read_json(job / "request.json")
    prompt_path = job / "prompt.txt"
    if not prompt_path.is_file() or not prompt_path.stat().st_size:
        raise ValueError("failed request prompt is missing")
    prompt_sha256 = sha256_file(prompt_path)
    profile_id = request.get("profile", request.get("profile_id"))
    if profile_id != "larry-t2v768":
        raise ValueError("selected failed request is not the T2V768 profile")
    profile = read_json(service_root / "config/profiles/larry-t2v768.json")
    values = validate_request(request, profile, job)
    if values["task"] != "T2V" or values["references"]:
        raise ValueError("captured-job resume is limited to zero-reference T2V")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != GPU2_UUID:
        raise RuntimeError("captured-job resume must run inside the parent physical-GPU2 guard")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("captured-job resume requires CUDA_DEVICE_ORDER=PCI_BUS_ID")

    runtime = read_json(root / "conditioning/runtime_assets.json")
    assets = _profile_assets(service_root, root, runtime, profile)
    backend = load_backend_policy(service_root, runtime, profile, assets,
                                  legacy_root=root)
    source_contracts = _source_contracts(service_root, root, runtime, profile, assets,
                                         backend)
    identity, condition_fingerprint, request_identity, request_fingerprint = make_condition_identity(
        values, profile, assets["base"], assets["lora"], prompt_sha256,
        source_contracts)
    if (state.get("condition_identity") != identity
            or state.get("condition_fingerprint") != condition_fingerprint
            or not _metadata_resume_identity_matches(state.get("request_identity"),
                                                    request_identity)):
        raise ValueError("failed job source/profile identity differs from the requested resume")

    bundle = job / "bundle"
    raw_result_path = job / "condition-raw-result.json"
    native_capture_path = bundle / "sampler-cpu-capture-native-manifest.json"
    capture_path = bundle / "sampler-cpu-capture-manifest.json"
    sampler_path = bundle / "sampler-manifest.json"
    for path in (bundle, raw_result_path, native_capture_path, capture_path, sampler_path):
        if not path.exists():
            raise FileNotFoundError(f"verified partial capture artifact is missing: {path}")
    if ((bundle / "refiner/manifest.json").exists()
            or (bundle / "refiner/refined_context.f32").exists()):
        raise ValueError("resume refuses to overwrite any existing Refiner output")
    raw = _load_raw_condition(job, raw_result_path, values, prompt_sha256)
    native_capture = read_json(native_capture_path)
    _validate_capture(native_capture, values)
    previous_capture = read_json(capture_path)
    if (previous_capture.get("native_capture_manifest_sha256")
            != sha256_file(native_capture_path)
            or previous_capture.get("condition_identity") != identity
            or not _metadata_resume_identity_matches(
                previous_capture.get("request_identity"), request_identity)):
        raise ValueError("failed CPU capture manifest differs from the selected request source")
    partial_manifest = read_json(sampler_path)
    if (partial_manifest.get("profile_id") != values["profile_id"]
            or partial_manifest.get("condition_identity") != identity
            or not _metadata_resume_identity_matches(
                partial_manifest.get("request_identity"), request_identity)):
        raise ValueError("failed partial sampler manifest has a different source identity")
    packed_expected = (25 * values["latent_w"] * values["latent_h"]
                       * values["latent_t"] * 4)
    packed, model_input = bundle / "packed_input.bin", bundle / "model_input.bin"
    if (not packed.is_file() or not model_input.is_file()
            or packed.stat().st_size != packed_expected
            or sha256_file(packed) != sha256_file(model_input)):
        raise ValueError("existing CPU capture payload is incomplete or differs from its request")
    if not all(path.is_file() for path in (
            bundle / "context.bin", bundle / "text_tags.bin",
            bundle / "encoder_token_ids.i32", bundle / "encoder_qwen_positions.i32")):
        raise FileNotFoundError("existing CPU capture raw condition sidecars are incomplete")

    partial_copy = job / "failed-partial-sampler-manifest.json"
    capture_copy = job / "sampler-cpu-capture-before-resume.json"
    partial_refs = bundle / "ref-latents.json"
    refs_copy = job / "failed-partial-ref-latents.json"
    if partial_copy.exists() or capture_copy.exists():
        raise FileExistsError("captured-job resume evidence already exists; refusing a second attempt")
    old_refs = None
    if partial_refs.exists():
        old_refs = read_json(partial_refs)
        if old_refs.get("references") != []:
            raise ValueError("captured T2V resume found a nonempty partial reference index")
        if refs_copy.exists():
            raise FileExistsError(refs_copy)

    old_failure = {"status": "FAILED", "error": error,
                   "stages": stages,
                   "logs": [row.get("log") for row in stages if isinstance(row, dict)
                            and row.get("log")]}
    write_json_exclusive(job / "resume-history.json", old_failure)
    shutil.copyfile(sampler_path, partial_copy)
    if old_refs is not None:
        shutil.copyfile(partial_refs, refs_copy)
        partial_refs.unlink()
    shutil.copyfile(capture_path, capture_copy)
    state["status"] = "RESUMING"
    state["resume_history"] = {"file": str(job / "resume-history.json"),
                                "source_identity_matched": True,
                                "encoder_rerun": False, "cpu_capture_rerun": False}
    state["resume_partial_sampler_manifest"] = str(partial_copy)
    state["resume_previous_capture_manifest"] = str(capture_copy)
    state["error_before_resume"] = error
    state.pop("error", None)
    write_json_atomic(state_path, state)
    (job / "logs").mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(root / "conditioning"))
    sys.path.insert(0, str(root / "conditioning/vendor"))
    import request_executor

    try:
        _write_bundle_inputs(
            root, job, bundle, values, profile, assets, prompt_sha256,
            identity, condition_fingerprint, request_identity, request_fingerprint,
            source_contracts, raw, native_capture)
        lock_fd, ddr_bound_mib = request_executor._lock_gpu2(runtime)
        state["gpu2_ddr_bound_before_refiner_mib"] = ddr_bound_mib
        write_json_atomic(state_path, state)
        try:
            request_executor._run(
                _refiner_command(root, runtime, assets, bundle,
                                 profile_id=values["profile_id"], backend=backend),
                "larry_static_8_pair_token_refiner", job, state, runtime)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        refiner = _validate_refiner(
            bundle, values, assets, identity, condition_fingerprint,
            request_identity, request_fingerprint, raw["tokens"])
        cache = _publish_complete_cache(root, bundle, identity,
                                        condition_fingerprint, request_identity,
                                        request_fingerprint)
        _verify_complete_cache(cache, values, request_identity, request_fingerprint,
                               identity, condition_fingerprint, assets)
        result = _build_result(job, bundle, values, raw, identity,
                               condition_fingerprint, request_identity,
                               request_fingerprint, refiner, False)
        write_json_exclusive(result_path, result)
        state.update(status=result["status"], bundle=str(bundle), result=result,
                     cache_path=str(cache), cache_reused=False,
                     resume_completed=True)
        write_json_atomic(state_path, state)
        return result
    except Exception as exc:
        state.update(status="FAILED", resume_error=f"{type(exc).__name__}: {exc}")
        write_json_atomic(state_path, state)
        raise


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "resume_captured", False):
        return _resume_captured_job(args)
    service_root = Path(__file__).resolve().parents[1]
    root, job = args.root.resolve(strict=True), args.job.resolve(strict=True)
    result_path = args.result_file.resolve()
    if not job.is_dir():
        raise NotADirectoryError(job)
    if result_path.exists():
        raise FileExistsError(result_path)
    state_path = job / "request-state.json"
    if state_path.exists():
        raise FileExistsError(f"existing request state prevents retry or overwrite: {state_path}")
    bundle = job / "bundle"
    if bundle.exists():
        raise FileExistsError(f"existing bundle prevents retry or overwrite: {bundle}")
    request_path = job / "request.json"
    prompt_path = job / "prompt.txt"
    request = read_json(request_path)
    if not prompt_path.is_file() or not prompt_path.stat().st_size:
        raise ValueError(f"custom request prompt is missing or empty: {prompt_path}")
    prompt_sha256 = sha256_file(prompt_path)
    profile_id = request.get("profile", request.get("profile_id"))
    if profile_id not in SUPPORTED_PROFILES:
        raise ValueError(f"request profile must be one of {sorted(SUPPORTED_PROFILES)}")
    profile_path = service_root / "config/profiles" / f"{profile_id}.json"
    profile = read_json(profile_path)
    if profile.get("id") != profile_id:
        raise ValueError("selected profile configuration ID differs from request")
    values = validate_request(request, profile, job)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != GPU2_UUID:
        raise RuntimeError("prepare_job must run inside the parent physical-GPU2 guard")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise RuntimeError("prepare_job requires CUDA_DEVICE_ORDER=PCI_BUS_ID")

    runtime = read_json(root / "conditioning/runtime_assets.json")
    assets = _profile_assets(service_root, root, runtime, profile)
    backend = load_backend_policy(service_root, runtime, profile, assets,
                                  legacy_root=root)
    source_contracts = _source_contracts(service_root, root, runtime, profile, assets,
                                         backend)
    identity, condition_fingerprint, request_identity, request_fingerprint = make_condition_identity(
        values, profile, assets["base"], assets["lora"], prompt_sha256,
        source_contracts)
    state: dict[str, Any] = {
        "schema": "h3-larry-dynamic-condition-job-v1", "status": "PREPARING",
        "request_id": job.name, "profile_id": values["profile_id"],
        "task": values["task"], "mode": values["mode"],
        "conditioning_mode": values["conditioning_mode"],
        "request_identity": request_identity,
        "request_fingerprint": request_fingerprint,
        "source_contracts": source_contracts,
        "condition_identity": identity, "condition_fingerprint": condition_fingerprint,
        "prompt_sha256": prompt_sha256, "reference_count": len(values["references"]),
        "geometry": _geometry(values), "steps": values["steps"], "seed": values["seed"],
        "assets": {"base": assets["base"], "lora": assets["lora"],
                   "q4_map": str(assets["q4_map"])},
        "stages": [], "cache_reused": False,
    }
    write_json_exclusive(state_path, state)
    (job / "logs").mkdir(parents=True, exist_ok=True)
    try:
        cache = _cache_dir(root, request_fingerprint)
        if cache.exists():
            cached_bundle = _verify_complete_cache(
                cache, values, request_identity, request_fingerprint,
                identity, condition_fingerprint, assets)
            refiner = _copy_cached_bundle(cached_bundle, bundle, job, values, identity,
                                          request_identity, request_fingerprint)
            sampler = read_json(bundle / "sampler-manifest.json")
            raw_manifest = sampler["source"]["raw_condition_manifest"]
            raw_manifest_path = Path(raw_manifest)
            raw_manifest_path = _resolve_path(raw_manifest_path, relative_to=job)
            raw = {"manifest_path": raw_manifest_path, "tokens": int(sampler["text_token_count"])}
            state.update(status="CACHE_REUSED", cache_reused=True,
                         bundle=str(bundle), cache_path=str(cache))
            write_json_atomic(state_path, state)
            result = _build_result(job, bundle, values, raw, identity,
                                   condition_fingerprint, request_identity,
                                   request_fingerprint, refiner, True)
            write_json_exclusive(result_path, result)
            state.update(status=result["status"], result=result)
            write_json_atomic(state_path, state)
            return result

        sys.path.insert(0, str(root / "conditioning"))
        sys.path.insert(0, str(root / "conditioning/vendor"))
        import request_executor

        capture_source = Path(runtime.get("capture_source", ""))
        if not capture_source.is_file():
            capture_source = root / "conditioning/vendor/sampler_input_ref2v_cpu.cpp"
        source_text = capture_source.read_text(encoding="utf-8")
        if ("steps >= 2 && steps <= 32" not in source_text
                or "latent_t = ((frames - 5) / 17) * 5 + 2" not in source_text
                or "frames) * 40.0 / fps" not in source_text):
            raise ValueError("selected CPU capture source does not implement dynamic frames/NFE/audio")
        runtime["capture_binary"] = str(Path(runtime["capture_binary"]).resolve(strict=True))
        raw_encoder_command, raw_job, raw_result_path = _load_runtime_inputs(
            root, runtime, job, values, prompt_sha256, backend)
        request_executor._run(raw_encoder_command, "raw_4b_vision_clipproj", job,
                              state, runtime)
        raw = _load_raw_condition(job, raw_result_path, values, prompt_sha256)
        capture_command = _capture_command(runtime, job, bundle, raw, values)
        request_executor._run(capture_command, "cpu_capture_sigma1_geometry_noise", job,
                              state, runtime)
        native_capture = read_json(bundle / "sampler-manifest.json")
        _validate_capture(native_capture, values)
        if values["references"]:
            (job / "vae").mkdir(parents=True, exist_ok=False)
        lock_fd, ddr_bound_mib = request_executor._lock_gpu2(runtime)
        state["gpu2_ddr_bound_before_condition_finalization_mib"] = ddr_bound_mib
        write_json_atomic(state_path, state)
        try:
            if raw["images"]:
                for index, ref in enumerate(raw["images"]):
                    prefix = job / "vae" / f"latent-{index:02d}"
                    ref["vae_prefix"] = str(prefix)
                encode_prepared_references(
                    raw["images"], runtime=runtime, job=job, state=state,
                    request_executor=request_executor, width=values["width"],
                    height=values["height"], seed=values["seed"],
                    single_encode=lambda ref, prefix, index: request_executor._run(
                        _vae_command(runtime, ref, prefix, values),
                        f"visual_vae_image_{index + 1}", job, state, runtime))
            _write_bundle_inputs(
                root, job, bundle, values, profile, assets, prompt_sha256,
                identity, condition_fingerprint, request_identity, request_fingerprint,
                source_contracts, raw, native_capture)
            refiner_command = _refiner_command(
                root, runtime, assets, bundle,
                profile_id=values["profile_id"], backend=backend)
            request_executor._run(refiner_command, "larry_static_8_pair_token_refiner",
                                  job, state, runtime)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

        tokens = raw["tokens"]
        refiner = _validate_refiner(bundle, values, assets, identity,
                                    condition_fingerprint, request_identity,
                                    request_fingerprint, tokens)
        prep_path = bundle / "input-preparation.json"
        prep = read_json(prep_path)
        prep["reference_count"] = len(values["references"])
        prep["reference_source_sha256"] = [row["source_sha256"] for row in values["references"]]
        prep["reference_resized_sha256"] = [row["resized_sha256"] for row in raw["images"]]
        prep["reference_latent_sha256"] = [row["sha256"] for row in read_json(bundle / "ref-latents.json")["references"]]
        prep["refiner_run"] = True
        write_json_atomic(prep_path, prep)
        cache = _publish_complete_cache(root, bundle, identity,
                                        condition_fingerprint, request_identity,
                                        request_fingerprint)
        # Publish only after the cache's complete on-disk ledger can be reread.
        cached_bundle = _verify_complete_cache(
            cache, values, request_identity, request_fingerprint,
            identity, condition_fingerprint, assets)
        del cached_bundle
        result = _build_result(job, bundle, values, raw, identity,
                               condition_fingerprint, request_identity,
                               request_fingerprint, refiner, False)
        write_json_exclusive(result_path, result)
        state.update(status=result["status"], bundle=str(bundle), result=result,
                     cache_path=str(cache), cache_reused=False)
        write_json_atomic(state_path, state)
        return result
    except Exception as exc:
        state.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        try:
            write_json_atomic(state_path, state)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True,
                        help="normalized API job directory with request.json and prompt.txt")
    parser.add_argument("--result-file", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="existing h3-fleet-20261102 GPU2 runtime root")
    parser.add_argument("--resume-captured", action="store_true",
                        help="resume only the failed T2V768 metadata-sidecar collision from verified raw/capture files")
    args = parser.parse_args()
    result = prepare(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

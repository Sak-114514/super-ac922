"""Strict request/profile contracts for the private H3 Ref2VA sampler.

Mirrors ``native1024_contract.validate_refiner_bundle`` from the promoted
release but replaces the pinned Mars-prompt hashes with structural checks plus
recorded provenance, and adds the Ref2VA IMAGE reference-latent bundle files.
The shared release tree is never modified; this copy lives only in the private
i2v candidate directory.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

# Width and height are startup defaults only. Every task carries its own shape
# and is checked against the trusted selected-profile pixel range.
import os
WIDTH = int(os.environ.get("H3_I2V_WIDTH", "960"))
HEIGHT = int(os.environ.get("H3_I2V_HEIGHT", "544"))
FRAMES, FPS = 124, 24  # 124f fork of the 10s-544p contract (was 243)
LATENT_W, LATENT_H, LATENT_T = WIDTH // 16, HEIGHT // 16, 37  # 124f fork (was 72)
VIDEO_CHANNELS, AUDIO_CHANNELS, AUDIO_LENGTH = 24, 32, 207  # 124f fork (was 405)
HIDDEN = 5376
VISUAL_COND_TIMESTEP = 0.999
REF_INDEX_NAME = "ref-latents.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected object in {path}")
    return value


def load_reference_index(bundle: Path) -> list[dict[str, Any]]:
    index = read_json(bundle / REF_INDEX_NAME)
    refs = index.get("references")
    if not isinstance(refs, list):
        raise ValueError(f"{REF_INDEX_NAME} must list references as an array")
    # t2v variant (2026-11-02): an EMPTY references list is the pure-text form
    # (no reference images; condition = pure-TE text tokens). The non-empty
    # ref2v checks below are unchanged; every existing bundle keeps its exact
    # validation behavior.
    for item in refs:
        for key in ("file", "latent_h", "latent_w", "channels", "source_image"):
            if key not in item:
                raise ValueError(f"reference entry missing {key!r}: {item}")
        if int(item["channels"]) != VIDEO_CHANNELS:
            raise ValueError("reference latent channel contract mismatch")
        latent = bundle / item["file"]
        values = VIDEO_CHANNELS * int(item["latent_h"]) * int(item["latent_w"])
        if not latent.is_file() or latent.stat().st_size != values * 4:
            raise ValueError(f"reference latent payload mismatch: {latent}")
        if int(item["latent_h"]) % 2 or int(item["latent_w"]) % 2:
            raise ValueError("reference latent h/w must be even for the 2x2 patch")
    return refs


def resolve_request_geometry(width: Any, height: Any, profile: dict[str, Any],
                             seed: Any = 42) -> dict[str, int]:
    """Validate a request shape inside this resident profile's pixel budget."""
    if type(width) is not int or type(height) is not int:
        raise ValueError("request width and height must be integers")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("request seed must be a nonnegative signed 64-bit integer")
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("request width and height must be multiples of 32")
    budget = profile.get("max_pixels")
    minimum = profile.get("min_pixels", 32 * 32)
    if type(budget) is not int or budget < 32 * 32:
        raise ValueError("active profile has no valid pixel budget")
    if type(minimum) is not int or minimum < 32 * 32 or minimum > budget:
        raise ValueError("active profile has an invalid pixel range")
    if not minimum <= width * height <= budget:
        raise ValueError(f"request uses {width * height} pixels, outside this LoRA profile's allowed pixel range")
    return {"width": width, "height": height, "latent_w": width // 16,
            "latent_h": height // 16, "latent_t": LATENT_T,
            "frames": FRAMES, "fps": FPS, "seed": seed,
            "pixels": width * height}


def validate_i2v_bundle(input_bundle: Path, refiner_manifest_path: Path,
                        refined_context_path: Path, *, profile: str | None = None,
                        geometry: dict[str, int] | None = None,
                        profile_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate the i2v input bundle geometry, refined context and references."""
    bundle = Path(input_bundle)
    refined_path = Path(refined_context_path)
    sampler = read_json(bundle / "sampler-manifest.json")
    if profile_config is None:
        profile_config = {"profile": profile or "legacy",
                          "max_pixels": WIDTH * HEIGHT,
                          "task_family": "ref2va"}
    profile_name = str(profile_config["profile"])
    if profile is not None and profile != profile_name:
        raise ValueError(f"request profile {profile!r} does not match loaded profile {profile_name!r}")
    if geometry is None:
        geometry = resolve_request_geometry(WIDTH, HEIGHT, profile_config)
    if type(geometry.get("seed")) is not int:
        raise ValueError("request bundle seed must be an integer")
    if sampler.get("schema") != "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1":
        raise ValueError("unsupported sampler bundle schema")
    bundle_profile = sampler.get("profile_id")
    if profile is not None and bundle_profile != profile_name:
        raise ValueError(f"input bundle profile {bundle_profile!r} differs from requested profile {profile_name!r}")
    if str(profile_config.get("task_family", "ref2va")).lower() != "ref2va":
        raise ValueError("this resident runner only accepts the loaded Ref2VA model family")
    if sampler.get("task_family") != "Ref2VA":
        raise ValueError("sampler bundle is not a Ref2VA condition bundle")
    task = sampler.get("task", sampler.get("task_mode"))
    conditioning_mode = sampler.get("conditioning_mode")
    if task == "T2V" and conditioning_mode != "text_only":
        raise ValueError("T2V bundles must explicitly declare text_only conditioning")
    bundle_geometry = sampler.get("geometry")
    if not isinstance(bundle_geometry, dict):
        raise ValueError("Ref2VA bundle is missing its geometry record")
    for key in ("width", "height", "frames", "fps", "latent_w", "latent_h", "latent_t"):
        if int(bundle_geometry.get(key, -1)) != int(geometry[key]):
            raise ValueError(f"i2v input geometry {key}={bundle_geometry.get(key)!r}, expected {geometry[key]!r}")
    if sampler.get("seed") != geometry["seed"]:
        raise ValueError("i2v input seed differs from the requested Philox seed")
    capture = sampler.get("capture", {})
    if capture.get("model_forward") is not False or capture.get("vae_forward") is not False:
        raise ValueError("initial sampler bundle must be a CPU capture, not a model/VAE forward result")
    if "request_geometry_noise" in capture and capture.get("request_geometry_noise") is not True:
        raise ValueError("capture does not attest request-shaped initial noise")

    # The bundle retains the pre-finalization CPU capture manifest. Recheck its
    # actual seed and shape so a matching fingerprint cannot bless stale noise.
    capture_path = bundle / "sampler-cpu-capture-manifest.json"
    if capture_path.is_file():
        raw_capture = read_json(capture_path)
        for key in ("seed", "width", "height", "frames", "fps"):
            if int(raw_capture.get(key, -1)) != int(geometry[key]):
                raise ValueError(f"CPU capture {key} does not match this request")
        if int(raw_capture.get("steps", -1)) < 2:
            raise ValueError("CPU capture omits its initial denoising schedule")
        if (float(raw_capture.get("sigma0", -1)) != 1.0
                or raw_capture.get("model_forward") is not False
                or raw_capture.get("vae_forward") is not False):
            raise ValueError("CPU capture did not attest an unmodified sigma=1 initial state")
        if (int(raw_capture.get("video_channels", -1)) != VIDEO_CHANNELS
                or int(raw_capture.get("audio_channels", -1)) != AUDIO_CHANNELS
                or int(raw_capture.get("audio_length", -1)) != AUDIO_LENGTH):
            raise ValueError("CPU capture channel/audio geometry differs from the resident H3 contract")

    tags_path = bundle / "text_tags.bin"
    tags_bytes = tags_path.stat().st_size
    if tags_bytes % 4:
        raise ValueError("text tags byte length must be a multiple of 4")
    text_tokens = tags_bytes // 4
    refined_size = refined_path.stat().st_size
    if refined_size != text_tokens * HIDDEN * 4:
        raise ValueError(f"refined context size {refined_size} != {text_tokens}x{HIDDEN} F32")

    refs = load_reference_index(bundle)
    if task == "T2V" and (refs or int(sampler.get("reference_count", -1)) != 0):
        raise ValueError("T2V bundles must carry exactly zero references")
    if task not in (None, "Ref2V", "T2V"):
        raise ValueError(f"unsupported sampler task {task!r}")
    cond_tokens = sum((int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2) for r in refs)
    prompt_path = bundle / "effective-prompt.txt"
    if not prompt_path.is_file():
        raise FileNotFoundError("profile bundle is missing effective-prompt.txt")
    prompt_sha = sha256_file(prompt_path)
    prompt_record_sha = sampler.get("prompt", {}).get("sha256", sampler.get("prompt_sha256"))
    if prompt_record_sha != prompt_sha:
        raise ValueError("bundle prompt SHA differs from its manifest")
    ordered_references = []
    for index, item in enumerate(refs):
        if int(item.get("order", -1)) != index:
            raise ValueError("reference image order is not explicitly recorded")
        image = Path(item["source_image"]).resolve(strict=True)
        expected_sha = item.get("source_sha256")
        if not isinstance(expected_sha, str) or sha256_file(image) != expected_sha:
            raise ValueError(f"reference source image SHA differs for order {index}")
        ordered_references.append(expected_sha)
    condition_identity = {
        "profile": profile_name,
        "base_sha256": profile_config["base"]["sha256"],
        "lora_sha256": profile_config["lora"]["sha256"],
        "prompt_sha256": prompt_sha,
        "ordered": ordered_references,
        "width": geometry["width"],
        "height": geometry["height"],
        "seed": geometry["seed"],
    }
    fingerprint = hashlib.sha256(json.dumps(
        condition_identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    bundle_identity = sampler.get("condition_identity")
    if bundle_identity != condition_identity:
        raise ValueError("bundle condition identity does not match this request")
    if sampler.get("condition_fingerprint") != fingerprint:
        raise ValueError("bundle conditions do not match the selected profile/request")
    if sampler.get("base_model", {}).get("sha256") != profile_config["base"]["sha256"]:
        raise ValueError("bundle base-model SHA differs from the selected profile")
    if (sampler.get("lora", {}).get("sha256") != profile_config["lora"]["sha256"]
            or float(sampler.get("lora", {}).get("scale", -1)) != float(profile_config["lora_scale"])):
        raise ValueError("bundle LoRA SHA or scale differs from the selected profile")
    if int(sampler.get("reference_count", -1)) != len(ordered_references):
        raise ValueError("bundle reference count differs from the ordered VAE inputs")
    if sampler.get("identity") != condition_identity:
        raise ValueError("bundle identity alias differs from its condition identity")
    identity_file = bundle / "condition-identity.json"
    if (not identity_file.is_file()
            or json.loads(identity_file.read_text(encoding="utf-8")) != condition_identity):
        raise ValueError("condition identity file differs from the selected request")
    refiner = read_json(Path(refiner_manifest_path))
    if refiner.get("finite") is not True or "input_condition" not in refiner:
        raise ValueError("refiner manifest is not a finite completed TokenRefiner run")
    refiner_weights = refiner.get("weights", {})
    if (refiner_weights.get("family") != "Ref2V"
            or refiner_weights.get("dit_sha256") != profile_config["base"]["sha256"]
            or refiner_weights.get("adapter_sha256") != profile_config["lora"]["sha256"]
            or float(refiner_weights.get("effective_scale", -1)) != float(profile_config["lora_scale"])):
        raise ValueError("refiner weights or strength do not match the selected Ref2VA recipe")
    for key, expected in (("condition_identity", condition_identity),
                          ("condition_fingerprint", fingerprint),
                          ("output_sha256", sha256_file(refined_path))):
        if refiner.get(key) != expected:
            raise ValueError(f"refiner {key} does not match the prepared conditions")
    if refiner.get("identity") != condition_identity:
        raise ValueError("refiner identity alias differs from its condition identity")
    refiner_sha = sampler.get("refiner_manifest_sha256")
    if refiner_sha != sha256_file(Path(refiner_manifest_path)):
        raise ValueError("sampler bundle references a different Refiner manifest")

    # Validate any file-level hashes the producer recorded. This is an
    # additional consistency check; runtime always hashes the consumed files.
    file_records = sampler.get("bundle_files", {})
    expected_packed_bytes = 25 * int(geometry["latent_t"]) * int(geometry["latent_h"]) * int(geometry["latent_w"]) * 4
    if ((bundle / "packed_input.bin").stat().st_size != expected_packed_bytes
            or int(file_records.get("packed_input.bin", {}).get("bytes", -1)) != expected_packed_bytes):
        raise ValueError("packed initial-state size differs from the requested video geometry")
    for name in ("context.bin", "text_tags.bin", "packed_input.bin"):
        record = file_records.get(name)
        if record is not None and (int(record.get("bytes", -1)) != (bundle / name).stat().st_size
                                   or record.get("sha256") != sha256_file(bundle / name)):
            raise ValueError(f"bundle file record does not match consumed {name}")
    packed_record = file_records.get("packed_input.bin", {})
    model_input_record = file_records.get("model_input.bin", {})
    if (packed_record.get("sha256") != model_input_record.get("sha256")
            or int(packed_record.get("bytes", -1)) != int(model_input_record.get("bytes", -2))):
        raise ValueError("captured sigma=1 model input does not match the packed initial state")

    return {
        "profile": profile_name,
        "geometry": geometry,
        "text_tokens": text_tokens,
        "condition_references": len(refs),
        "condition_tokens": cond_tokens,
        "condition_time_step": VISUAL_COND_TIMESTEP,
        "sampler_manifest_sha256": sha256_file(bundle / "sampler-manifest.json"),
        "packed_input_sha256": sha256_file(bundle / "packed_input.bin"),
        "condition_sha256": sha256_file(bundle / "context.bin"),
        "text_tags_sha256": sha256_file(tags_path),
        "prompt_sha256": prompt_sha,
        "condition_fingerprint": fingerprint,
        "refiner_manifest_sha256": sha256_file(Path(refiner_manifest_path)),
        "refined_context_sha256": sha256_file(refined_path),
        "reference_latents_sha256": {
            item["file"]: sha256_file(bundle / item["file"]) for item in refs
        },
        "reference_sources": [
            {"source_image": item.get("source_image"),
             "source_sha256": item.get("source_sha256"),
             "pixel_size": [item.get("pixel_w"), item.get("pixel_h")],
             "latent_size": [int(item["latent_w"]), int(item["latent_h"])]}
            for item in refs
        ],
    }


def reference_token_total(refs: list[dict[str, Any]]) -> int:
    return sum((int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2) for r in refs)

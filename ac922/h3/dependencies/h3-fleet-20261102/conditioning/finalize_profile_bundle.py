"""Attach ordered Ref2VA IMAGE latents to an arbitrary same-area CPU capture."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np


def sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_latent(prefix: Path, target: Path, pixel_size: tuple[int, int], *, seed: int) -> dict[str, Any]:
    data = Path(str(prefix) + ".f32")
    sidecar = Path(str(prefix) + ".json")
    if not data.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"missing VAE latent or metadata: {data}")
    meta = json.loads(sidecar.read_text())
    out = meta.get("output")
    width, height = pixel_size
    latent_w, latent_h = width // 16, height // 16
    shape = [latent_w, latent_h, 1, 24, 1]
    if (meta.get("status") != "encode_complete" or not isinstance(out, dict)
            or out.get("shape") != shape or Path(out.get("file", "")).resolve() != data.resolve()
            or width % 16 or height % 16):
        raise ValueError(f"VAE latent shape/metadata mismatch for {data}")
    expected_bytes = math.prod(shape) * 4
    if data.stat().st_size != expected_bytes:
        raise ValueError(f"VAE latent byte count mismatch for {data}")
    values = np.memmap(data, mode="r", dtype="<f4", shape=(24, latent_h, latent_w))
    if not np.isfinite(values).all():
        raise FloatingPointError(f"VAE latent contains nonfinite values: {data}")
    noise = meta.get("visual_noise")
    expected_formula = "latent * 0.999 + PhiloxRNG(seed).randn_like * 0.001"
    if (not isinstance(noise, dict) or noise.get("applied") is not True
            or noise.get("fresh_rng_per_image") is not True
            or int(noise.get("seed", -1)) != seed
            or " ".join(str(noise.get("formula", "")).split()) != expected_formula):
        raise ValueError(f"wrong Ref2VA VAE visual-noise contract: {sidecar}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data, target)
    return {"file": target.name, "channels": 24, "latent_w": latent_w,
            "latent_h": latent_h, "pixel_w": width, "pixel_h": height,
            "shape": shape, "latent_sha256": sha256(target),
            "vae_manifest_sha256": sha256(sidecar), "visual_noise": noise}


def finalize_capture(capture: Path, *, prompt: Path, profile: dict,
                     refs: list[dict[str, Any]], request: dict[str, Any]) -> dict[str, Any]:
    capture, prompt = Path(capture), Path(prompt)
    source_capture = capture / "sampler-manifest.json"
    if not source_capture.is_file():
        raise FileNotFoundError(source_capture)
    raw = json.loads(source_capture.read_text())
    width, height, frames, fps = request["width"], request["height"], request["frames"], request["fps"]
    if (raw.get("width"), raw.get("height"), raw.get("frames"), raw.get("fps"), raw.get("steps")) != (
            width, height, frames, fps, request["nfe"]):
        raise ValueError("CPU capture geometry or NFE differs from this request")
    latent_w, latent_h = width // 16, height // 16
    latent_t = ((frames - 5) // 17) * 5 + 2
    expected_packed_values = 25 * latent_w * latent_h * latent_t
    packed = capture / "packed_input.bin"
    model_input = capture / "model_input.bin"
    if (not packed.is_file() or not model_input.is_file()
            or packed.stat().st_size != expected_packed_values * 4
            or model_input.stat().st_size != expected_packed_values * 4
            or sha256(packed) != sha256(model_input)):
        raise ValueError("capture noise/input shape or sigma=1 identity failed")
    context = capture / "context.bin"
    tags, ids, positions = (capture / "text_tags.bin", capture / "encoder_token_ids.i32",
                            capture / "encoder_qwen_positions.i32")
    prompt_hash = sha256(prompt)
    text_tokens = tags.stat().st_size // 4
    if (not tags.is_file() or tags.stat().st_size <= 0 or tags.stat().st_size % 4
            or context.stat().st_size != text_tokens * 5120 * 4
            or ids.stat().st_size != text_tokens * 4
            or positions.stat().st_size != text_tokens * 4 * 4
            or context.stat().st_size == 0):
        raise ValueError("prompt condition/tags/IDs/position byte sizes disagree")
    tags_array = np.memmap(tags, mode="r", dtype="<i4", shape=(text_tokens,))
    if not set(np.unique(tags_array).tolist()).issubset({0, 1}):
        raise ValueError("encoder tag file contains tags outside text/vision [0,1]")
    condition = np.memmap(context, mode="r", dtype="<f4", shape=(text_tokens, 5120))
    for start in range(0, text_tokens, 256):
        if not np.isfinite(condition[start:start + 256]).all():
            raise FloatingPointError(f"nonfinite encoder condition at token {start}")
    if raw.get("prompt_sha256") not in (None, prompt_hash):
        raise ValueError("capture prompt SHA differs from requested prompt")

    latent_rows = []
    sources = []
    for index, ref in enumerate(refs):
        resized = Path(ref["resized_path"])
        resized_hash = sha256(resized)
        prep = json.loads(Path(ref["resize_manifest"]).read_text())
        if prep.get("output_sha256") != resized_hash:
            raise ValueError(f"resized image manifest mismatch at reference {index}")
        latent_target = capture / f"ref-latent-{index:02d}.f32"
        row = _read_latent(Path(ref["vae_prefix"]), latent_target,
                           (int(prep["resized_size"][0]), int(prep["resized_size"][1])),
                           seed=request["seed"])
        row.update({"order": index, "role": ref["role"],
                    "source_image": ref["source_path"],
                    "source_sha256": ref["source_sha256"],
                    "resized_image": str(resized), "resized_sha256": resized_hash})
        latent_rows.append(row)
        sources.append({k: row[k] for k in
                        ("order", "role", "source_image", "source_sha256", "resized_image", "resized_sha256")})
    if not 1 <= len(latent_rows) <= 4:
        raise ValueError("this local Ref2VA profile currently supports 1 to 4 reference images")
    ref_index = {"schema": "h3-ref2va-image-latents-v2", "profile_id": profile["id"],
                 "references": latent_rows}
    ref_index_path = capture / "ref-latents.json"
    ref_index_path.write_text(json.dumps(ref_index, indent=2, ensure_ascii=False) + "\n")

    refiner_manifest_path = Path(request["refiner_manifest"])
    refiner = json.loads(refiner_manifest_path.read_text())
    refiner_weights = refiner.get("weights", {})
    expected_adapter = profile["refiner"]["adapter_sha256"]
    if (refiner.get("finite") is not True or refiner_weights.get("adapter_sha256") != expected_adapter
            or refiner_weights.get("dit_sha256") != profile["dit"]["sha256"]
            or refiner_weights.get("family") != "Ref2V"):
        raise ValueError("TokenRefiner output does not match the selected Ref2VA profile")

    condition_tokens = sum((r["latent_h"] // 2) * (r["latent_w"] // 2) for r in latent_rows)
    video_tokens = latent_t * (latent_h // 2) * (latent_w // 2)
    manifest = {
        "schema": "H3_DYNAMIC_REF2VA_CAPTURE_V1",
        "profile_id": profile["id"], "task_family": "Ref2VA",
        "request_id": request["request_id"], "status": "CONDITION_READY_QUALITY_UNVERIFIED",
        "prompt_sha256": prompt_hash, "seed": request["seed"],
        "width": width, "height": height, "frames": frames, "fps": fps,
        "nfe": request["nfe"], "nfe_source": request["nfe_source"],
        "cfg": profile["cfg"], "video_shift": profile["video_shift"],
        "audio_shift": profile["audio_shift"],
        "geometry_status": request["geometry_status"],
        "base_model": {"path": profile["dit"]["path"], "sha256": profile["dit"]["sha256"]},
        "lora": {"path": profile["refiner"]["adapter_path"],
                 "sha256": profile["refiner"]["adapter_sha256"],
                 "declared_nfe": profile["nfe"]["recommended"],
                 "effective_scale": profile["refiner"]["effective_scale"]},
        "encoder": {"text_model": profile["encoder"]["text_model"],
                    "vision_model": profile["encoder"]["vision_model"],
                    "projector": profile["encoder"]["projector"],
                    "projector_sha256": profile["encoder"]["projector_sha256"],
                    "encoder_tap": 24},
        "prompt": {"path": str(prompt), "sha256": prompt_hash},
        "references": sources, "reference_count": len(latent_rows),
        "text_tokens": text_tokens, "condition_tokens": condition_tokens,
        "target_video_tokens": video_tokens,
        "bundle_files": {name: {"bytes": (capture / name).stat().st_size,
                                "sha256": sha256(capture / name)}
                         for name in ("context.bin", "text_tags.bin", "encoder_token_ids.i32",
                                      "encoder_qwen_positions.i32", "packed_input.bin", "model_input.bin")},
        "refiner": {"manifest": str(refiner_manifest_path), "manifest_sha256": sha256(refiner_manifest_path),
                    "output": request["refined_context"],
                    "output_sha256": sha256(Path(request["refined_context"]))},
        "capture_model_forward": False, "capture_vae_forward": False,
        "quality_verified": False
    }
    final_path = capture / "sampler-manifest.json"
    final_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return {"bundle": str(capture), "manifest": str(final_path),
            "refined": request["refined_context"],
            "refiner_manifest": str(refiner_manifest_path),
            "references": len(latent_rows), "condition_tokens": condition_tokens,
            "actual_lora_sha256": expected_adapter, "profile_id": profile["id"]}

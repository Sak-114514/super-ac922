"""Finalize the CPU capture with ordered VAE-encoded Ref2VA IMAGE latents."""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from condition_identity import fingerprint, make_identity


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_latent(prefix: Path, target: Path, pixel_wh: tuple[int, int], seed: int) -> dict:
    latent = Path(str(prefix) + ".f32")
    sidecar = Path(str(prefix) + ".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    width, height = pixel_wh
    latent_w, latent_h = width // 16, height // 16
    shape = [latent_w, latent_h, 1, 24, 1]
    out = meta.get("output", {})
    if (meta.get("status") != "encode_complete" or out.get("shape") != shape
            or Path(out.get("file", "")).resolve() != latent.resolve()
            or latent.stat().st_size != math.prod(shape) * 4):
        raise ValueError(f"Ref2VA VAE latent size or metadata mismatch: {latent}")
    values = np.memmap(latent, mode="r", dtype="<f4", shape=(24, latent_h, latent_w))
    if not np.isfinite(values).all():
        raise FloatingPointError(f"nonfinite Ref2VA VAE latent: {latent}")
    noise = meta.get("visual_noise", {})
    if (noise.get("applied") is not True or noise.get("fresh_rng_per_image") is not True
            or noise.get("seed") != seed
            or " ".join(str(noise.get("formula", "")).split())
            != "latent * 0.999 + PhiloxRNG(seed).randn_like * 0.001"):
        raise ValueError(f"VAE visual-noise/seed contract mismatch: {sidecar}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(latent, target)
    return {"file": target.name, "shape": shape, "channels": 24,
            "latent_w": latent_w, "latent_h": latent_h, "pixel_w": width,
            "pixel_h": height, "sha256": sha256(target),
            "vae_manifest_sha256": sha256(sidecar), "visual_noise": noise}


def finalize(capture: Path, profile: dict, request: dict, refs: list[dict]) -> dict:
    capture = Path(capture)
    prompt = Path(request["prompt_path"])
    native_path = capture / "sampler-manifest.json"
    if not native_path.is_file():
        raise FileNotFoundError(native_path)
    native = json.loads(native_path.read_text())
    width, height, frames, fps, nfe = (request[k] for k in ("width", "height", "frames", "fps", "nfe"))
    if tuple(native.get(k) for k in ("width", "height", "frames", "fps", "steps")) != (width, height, frames, fps, nfe):
        raise ValueError("capture geometry or NFE differs from the selected request")
    latent_w, latent_h = width // 16, height // 16
    latent_t = ((frames - 5) // 17) * 5 + 2
    packed = capture / "packed_input.bin"
    model_input = capture / "model_input.bin"
    expected_packed_bytes = 25 * latent_w * latent_h * latent_t * 4
    if (not packed.is_file() or not model_input.is_file()
            or packed.stat().st_size != expected_packed_bytes
            or model_input.stat().st_size != expected_packed_bytes
            or sha256(packed) != sha256(model_input)):
        raise ValueError("captured H3 initial noise/shape or sigma=1 check failed")
    prompt_sha = sha256(prompt)
    if request["prompt_sha256"] != prompt_sha:
        raise ValueError("prompt changed after the text encoder stage")
    identity = request.get("condition_identity")
    expected_identity = make_identity(
        profile=profile["id"], base_sha256=profile["dit"]["sha256"],
        lora_sha256=profile["refiner"]["adapter_sha256"], prompt_sha256=prompt_sha,
        ordered=[row["source_sha256"] for row in refs], width=width,
        height=height, seed=request["seed"])
    identity_hash = fingerprint(expected_identity)
    if (identity != expected_identity or request.get("condition_fingerprint") != identity_hash):
        raise ValueError("request condition identity does not match prompt, ordered images, profile or geometry")
    identity_path = capture / "condition-identity.json"
    identity_path.write_text(json.dumps(identity, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    context, tags, ids, positions = (capture / "context.bin", capture / "text_tags.bin",
                                      capture / "encoder_token_ids.i32", capture / "encoder_qwen_positions.i32")
    if (not tags.is_file() or tags.stat().st_size == 0 or tags.stat().st_size % 4
            or context.stat().st_size != tags.stat().st_size // 4 * 5120 * 4
            or ids.stat().st_size != tags.stat().st_size
            or positions.stat().st_size != tags.stat().st_size * 4):
        raise ValueError("prompt tags, conditions, token IDs and positions do not match")
    text_tokens = tags.stat().st_size // 4
    tag_values = np.memmap(tags, mode="r", dtype="<i4", shape=(text_tokens,))
    if not set(np.unique(tag_values).tolist()).issubset({0, 1}):
        raise ValueError("dual-channel Qwen tags contain a value outside text/vision")
    condition = np.memmap(context, mode="r", dtype="<f4", shape=(text_tokens, 5120))
    for start in range(0, text_tokens, 256):
        if not np.isfinite(condition[start:start + 256]).all():
            raise FloatingPointError(f"nonfinite text/vision condition at token {start}")

    latent_rows = []
    for index, ref in enumerate(refs):
        image_manifest = json.loads(Path(ref["resize_manifest"]).read_text())
        image = Path(ref["resized_path"])
        if image_manifest.get("output_sha256") != sha256(image):
            raise ValueError(f"reference {index + 1} resize-manifest SHA mismatch")
        row = _load_latent(Path(ref["vae_prefix"]), capture / f"ref-latent-{index:02d}.f32",
                           tuple(image_manifest["resized_size"]), request["seed"])
        row.update({"order": index, "role": ref["role"],
                    "source_image": ref["source_path"], "source_sha256": ref["source_sha256"],
                    "resized_image": str(image), "resized_sha256": sha256(image)})
        latent_rows.append(row)
    if len(latent_rows) != len(refs) or not latent_rows:
        raise ValueError("one ordered IMAGE VAE latent is required for every source image")
    ref_index = {"schema": "h3-ref2va-image-latents-v2", "profile_id": profile["id"],
                 "references": latent_rows}
    (capture / "ref-latents.json").write_text(json.dumps(ref_index, indent=2, ensure_ascii=False) + "\n")

    refiner_path = Path(request["refiner_manifest"])
    refiner = json.loads(refiner_path.read_text())
    weights = refiner.get("weights", {})
    expected = profile["refiner"]
    if (refiner.get("finite") is not True or weights.get("adapter_sha256") != expected["adapter_sha256"]
            or weights.get("dit_sha256") != profile["dit"]["sha256"]
            or weights.get("family") != "Ref2V"
            or weights.get("effective_scale") != expected["effective_scale"]
            or refiner.get("identity") != identity
            or refiner.get("condition_identity") != identity
            or refiner.get("condition_fingerprint") != identity_hash):
        raise ValueError("TokenRefiner weights do not match the selected Ref2VA recipe")
    refined_context = Path(request["refined_context"])
    if (refiner.get("output_sha256") != sha256(refined_context)
            or (refiner.get("output_hidden_file") or {}).get("sha256") != sha256(refined_context)):
        raise ValueError("TokenRefiner output hash does not match the hidden context file")

    condition_tokens = sum((row["latent_h"] // 2) * (row["latent_w"] // 2) for row in latent_rows)
    target_video_tokens = latent_t * (latent_h // 2) * (latent_w // 2)
    manifest = {
        "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
        "profile_id": profile["id"], "task_family": "Ref2VA",
        "request_id": request["request_id"], "status": "CONDITION_READY_QUALITY_UNVERIFIED",
        "identity": identity,
        "condition_identity": identity, "condition_fingerprint": identity_hash,
        "condition_identity_file": str(identity_path),
        "prompt": {"path": str(prompt), "sha256": prompt_sha},
        "seed": request["seed"], "geometry": {"width": width, "height": height,
            "frames": frames, "fps": fps, "latent_w": latent_w,
            "latent_h": latent_h, "latent_t": latent_t},
        "sampling": {"nfe": nfe, "nfe_source": request["nfe_source"],
                     "video_shift": profile["video_shift"], "audio_shift": profile["audio_shift"],
                     "cfg": profile["cfg"]},
        "geometry_qualification": request["geometry_qualification"],
        "base_model": {"path": profile["dit"]["path"], "sha256": profile["dit"]["sha256"]},
        "lora": {"path": profile["refiner"]["adapter_path"],
                 "sha256": profile["refiner"]["adapter_sha256"],
                 "declared_nfe": profile["nfe"]["declared"],
                 "scale": profile["refiner"]["effective_scale"],
                 "refiner_output_sha256": sha256(refined_context)},
        "encoder": {"family": profile["encoder"]["family"],
                    "text_gguf": profile["encoder"]["text_gguf"],
                    "vision_gguf": profile["encoder"]["vision_gguf"],
                    "mlp_head": profile["encoder"]["mlp_head"],
                    "mlp_head_sha256": profile["encoder"]["mlp_head_sha256"],
                    "tap_layer": 24},
        "references": latent_rows, "reference_count": len(latent_rows),
        "condition_dimensions": {"text_tokens": text_tokens,
                                 "reference_tokens": condition_tokens,
                                 "target_video_tokens": target_video_tokens},
        "bundle_files": {name: {"bytes": (capture / name).stat().st_size,
                                "sha256": sha256(capture / name)}
                         for name in ("context.bin", "text_tags.bin", "encoder_token_ids.i32",
                                      "encoder_qwen_positions.i32", "packed_input.bin", "model_input.bin",
                                      "condition-identity.json")},
        "refiner": {"manifest": str(refiner_path), "manifest_sha256": sha256(refiner_path),
                    "context": request["refined_context"],
                    "context_sha256": sha256(Path(request["refined_context"])),
                    "output_sha256": refiner["output_sha256"]},
        "refiner_manifest_sha256": sha256(refiner_path),
        "capture": {"model_forward": False, "vae_forward": False,
                    "request_geometry_noise": True},
        "quality_verified": False,
    }
    (capture / "sampler-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return {"bundle": str(capture), "manifest": str(capture / "sampler-manifest.json"),
            "refined": request["refined_context"], "refiner_manifest": str(refiner_path),
            "condition_fingerprint": identity_hash,
            "actual_lora": profile["refiner"]["adapter_path"],
            "actual_lora_sha256": expected["adapter_sha256"]}

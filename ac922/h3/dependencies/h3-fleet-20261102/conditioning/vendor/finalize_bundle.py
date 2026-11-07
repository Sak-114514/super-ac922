#!/usr/bin/env python3
"""Finish a fresh H3 seed capture with explicit Ref2VA IMAGE latents."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _copy_exclusive(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _read_latent(latent_prefix: Path, output_path: Path,
                 pixel_size: tuple[int, int], *, seed: int) -> dict[str, Any]:
    data = Path(str(latent_prefix) + ".f32")
    meta_path = Path(str(latent_prefix) + ".json")
    if not data.is_file():
        raise FileNotFoundError(data)
    if not meta_path.is_file():
        raise FileNotFoundError(f"VAE encode/noise provenance sidecar missing: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out_meta = meta.get("output")
    if not isinstance(out_meta, dict) or meta.get("status") != "encode_complete":
        raise ValueError(f"VAE encode probe did not complete: {meta_path}")
    # The source model's VAE downsampling is 16 in each spatial dimension.
    width, height = pixel_size
    latent_w = width // 16
    latent_h = height // 16
    output_shape = out_meta.get("shape")
    expected_shape = [latent_w, latent_h, 1, 24, 1]
    output_file = out_meta.get("file")
    if (output_shape != expected_shape or not isinstance(output_file, str)
            or Path(output_file).resolve() != data.resolve()):
        raise ValueError(f"VAE encoder output metadata shape/path mismatch: {meta_path}")
    channels = int(output_shape[3])
    if (width % 16 or height % 16 or channels != 24
            or latent_w != width // 16 or latent_h != height // 16):
        raise ValueError(f"reference VAE geometry mismatch: pixels={pixel_size}, metadata={meta}")
    expected = channels * latent_w * latent_h * 4
    if data.stat().st_size != expected:
        raise ValueError(f"reference latent bytes {data.stat().st_size} != expected {expected}: {data}")
    check = np.memmap(data, mode="r", dtype="<f4", shape=(channels, latent_h, latent_w))
    if not np.isfinite(check).all():
        raise FloatingPointError(f"non-finite reference latent: {data}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    noise = meta.get("visual_noise")
    # The source separately re-seeds Philox for every IMAGE block. Require the
    # exact operation and seed from the probe sidecar; never infer it from CLI
    # arguments, a latent file's existence, or a missing metadata default.
    if (not isinstance(noise, dict) or noise.get("applied") is not True
            or int(noise.get("seed", -1)) != seed
            or " ".join(str(noise.get("formula", "")).split()) !=
            "latent * 0.999 + PhiloxRNG(seed).randn_like * 0.001"
            or noise.get("fresh_rng_per_image") is not True):
        raise ValueError(f"VAE probe manifest lacks exact encoder-v3 visual noise/seed contract: {meta_path}")
    _copy_exclusive(data, output_path)
    return {"file": output_path.name, "channels": channels,
            "latent_w": latent_w, "latent_h": latent_h,
            "pixel_w": width, "pixel_h": height,
            "output_shape": output_shape,
            "latent_sha256": sha256(output_path),
            "vae_probe_manifest_sha256": sha256(meta_path) if meta_path.is_file() else None,
            "visual_noise": noise}


def finalize(capture: Path, refs_json: str, prompt: Path, *, prompt_sha256: str,
             seed: int = 42, flow_shift: float = 6.0,
             audio_shift: float = 3.0, width: int = 1280,
             height: int = 736, frames: int = 124, fps: int = 24,
             nfe: int = 8, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    capture = Path(capture).resolve()
    if not capture.is_dir():
        raise FileNotFoundError(capture)
    refs_in = json.loads(refs_json)
    if not isinstance(refs_in, list) or not refs_in:
        raise ValueError("--refs-json must be a non-empty JSON array")
    if len(refs_in) > 4:
        raise ValueError("this candidate admits at most 4 reference images")
    tags = capture / "text_tags.bin"
    context = capture / "context.bin"
    ids = capture / "encoder_token_ids.i32"
    pos = capture / "encoder_qwen_positions.i32"
    # Some capture binaries name these sidecars differently; they must be
    # supplied/renamed explicitly by the calling encoder bridge, never guessed.
    for p in (tags, context, ids, pos, capture / "packed_input.bin",
              capture / "model_input.bin", prompt):
        if not p.is_file():
            raise FileNotFoundError(p)
    manifest_path = capture / "sampler-manifest.json"
    raw_path = capture / "sampler-cpu-capture-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if raw_path.exists():
        raise FileExistsError(raw_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    shutil.copyfile(manifest_path, raw_path)

    if (width <= 0 or height <= 0 or width % 16 or height % 16
            or frames <= 5 or (frames - 5) % 17 or fps <= 0):
        raise ValueError("H3 bundle canvas/frame geometry is invalid")
    latent_w, latent_h = width // 16, height // 16
    latent_t = ((frames - 5) // 17) * 5 + 2
    tags_bytes = tags.stat().st_size
    if tags_bytes <= 0 or tags_bytes % 4:
        raise ValueError("text tags must be a non-empty i32 vector")
    ntext = tags_bytes // 4
    if sha256(prompt) != prompt_sha256:
        raise ValueError("prompt hash changed since encoder condition capture")
    if context.stat().st_size != ntext * 5120 * 4:
        raise ValueError("MLP condition must be token-major [N,5120] F32")
    for path, axes in ((ids, 1), (pos, 4)):
        if path.stat().st_size != ntext * axes * 4:
            raise ValueError(f"prompt sidecar length mismatch for {path.name}")
    if (capture / "packed_input.bin").read_bytes() != (capture / "model_input.bin").read_bytes():
        raise ValueError("sigma=1 captured initial input must exactly equal the packed Philox state")
    packed_expected = 25 * latent_t * latent_h * latent_w * 4
    if (capture / "packed_input.bin").stat().st_size != packed_expected:
        raise ValueError("packed target shape does not match 1280x736/124f H3 geometry")
    tag_values = np.memmap(tags, mode="r", dtype="<i4", shape=(ntext,))
    if not set(np.unique(tag_values).tolist()).issubset({0, 1}):
        raise ValueError("Qwen dual-channel text tags must contain only source tags 0/1")
    cond_values = np.memmap(context, mode="r", dtype="<f4", shape=(ntext, 5120))
    for start in range(0, ntext, 256):
        if not np.isfinite(cond_values[start:start + 256]).all():
            raise FloatingPointError(f"non-finite MLP condition at tokens {start}..{start + 255}")

    references = []
    sources = []
    for i, item in enumerate(refs_in, 1):
        image = Path(item["resized"]).resolve()
        im_meta = json.loads(Path(item["image_meta"]).read_text(encoding="utf-8"))
        if im_meta.get("output_sha256") != sha256(image):
            raise ValueError(f"ref {i} resized image SHA differs from preprocessing manifest")
        if not isinstance(im_meta.get("resized_size"), list) or len(im_meta["resized_size"]) != 2:
            raise ValueError(f"ref {i} malformed resized_size metadata")
        pixel_w, pixel_h = (int(v) for v in im_meta["resized_size"])
        latent_out = capture / f"ref-latent-{i-1:02d}.f32"
        entry = _read_latent(Path(item["latent_prefix"]), latent_out, (pixel_w, pixel_h), seed=seed)
        entry.update({"source_image": item["source"],
                      "source_sha256": item["source_sha256"],
                      "resized_image": str(image),
                      "resized_image_sha256": sha256(image),
                      "order": i - 1})
        references.append(entry)
        sources.append({"source": item["source"], "source_sha256": item["source_sha256"],
                        "resized_sha256": sha256(image), "latent_sha256": entry["latent_sha256"]})
    ref_index = capture / "ref-latents.json"
    if ref_index.exists():
        raise FileExistsError(ref_index)
    ref_index.write_text(json.dumps({"schema": "h3-ref2va-image-latents-v2",
                                     "references": references}, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    refs_tokens = sum((r["latent_h"] // 2) * (r["latent_w"] // 2) for r in references)
    audio_length = max(1, math.floor(frames * 40.0 / fps + 0.5))
    total_tokens = ntext + refs_tokens + 2 * audio_length + latent_t * (latent_h // 2) * (latent_w // 2)
    manifest = {
        "schema": "H3_NATIVE_SHAPE_SPECIFIC_PHILOX_INPUT_V1",
        "execution": "4B Qwen3-VL dual-channel tap24 + NicoLab28 v3.1 MLP condition; CPU capture for target noise; no DiT or VAE forward",
        "rng": raw.get("rng"), "seed": seed,
        "seed_semantics": f"independent encoder-v3 PhiloxRNG draw for {width}x{height}x{frames} seed={seed}",
        "width": width, "height": height, "frames": frames, "fps": fps,
        "vae_scale_factor": 16, "latent_w": latent_w, "latent_h": latent_h,
        "latent_t": latent_t, "video_channels": 24, "audio_channels": 32,
        "audio_length": audio_length,
        "video_values": 24 * latent_w * latent_h * latent_t,
        "audio_values": 32 * 2 * audio_length,
        "packed_values": 25 * latent_t * latent_h * latent_w,
        "packed_shape": [latent_w, latent_h, latent_t,
                         int(raw.get("packed_shape", [0, 0, 0, 25, 1])[3]), 1],
        "packed_input_sha256": sha256(capture / "packed_input.bin"),
        "model_input_sha256": sha256(capture / "model_input.bin"),
        "condition_sha256": sha256(context), "text_tags_sha256": sha256(tags),
        "token_ids_sha256": sha256(ids), "qwen_positions_sha256": sha256(pos),
        "prompt_sha256": prompt_sha256, "text_tokens": ntext,
        "reference_count": len(references), "reference_tokens": refs_tokens,
        "estimated_total_sequence_tokens": total_tokens,
        "model_forward": False,
        "vae_forward": False,
        "initial_video_noise_is_new_shape_specific_philox_draw": True,
        "independent_480x288_crop_used": False,
        "source_rng_manifest_sha256": sha256(raw_path),
        "target_schedule": {"scheduler": "encoder-v3 DiscreteScheduler capture", "nfe": nfe,
                                 "video_shift": flow_shift, "audio_shift": audio_shift,
                                 "initial_video_sigma": 1.0, "initial_audio_sigma": 1.0,
                                 "terminal_zero_is_not_an_extra_nfe": True},
        "reference_blocks": sources,
        "scheduler": {"name": "encoder-v3 DiscreteScheduler capture", "steps": nfe,
                      "video_shift": flow_shift, "audio_shift": audio_shift,
                      "cfg": 1.0, "negative_prompt": None,
                      "nfe_calls": 8, "terminal_zero_is_not_extra_nfe": True},
        "dit_stack": {"profile": profile, "architecture": "Ref2VA", "adapter_family": "Ref2V",
                       "lora_scale_rule": "verified through the selected profile adapter loader"},
        "capture": {"rng_manifest_sha256": sha256(raw_path),
                    "model_forward": False, "vae_forward": False,
                    "resized_pixels_shared_between_vision_and_vae": True},
        "downstream_geometry": {"native_decode": [width, height],
                                "postprocess": "not applied by condition preparation"},
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    if tmp.exists():
        raise FileExistsError(tmp)
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--refs-json", required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--prompt-sha256", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flow-shift", type=float, default=6.0)
    p.add_argument("--audio-shift", type=float, default=3.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=736)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--nfe", type=int, default=8)
    a = p.parse_args()
    result = finalize(a.capture, a.refs_json, a.prompt,
                      prompt_sha256=a.prompt_sha256, seed=a.seed,
                      flow_shift=a.flow_shift, audio_shift=a.audio_shift,
                      width=a.width, height=a.height, frames=a.frames,
                      fps=a.fps, nfe=a.nfe)
    print(json.dumps({"status": "REF2VA_BUNDLE_FINALIZED", **result}, indent=2,
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

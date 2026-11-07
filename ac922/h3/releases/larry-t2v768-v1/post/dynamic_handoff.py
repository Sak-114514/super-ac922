#!/usr/bin/env python3
"""Build a native LightVAE request from a trusted profile and actual run shape.

CPU only. This replaces geometry-by-filename branching for new profile jobs.
It accepts any VAE-compatible canvas inside that profile's pixel/32-pixel
contract; different pixel budgets and model/LoRA profiles stay isolated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/debian/research/h3-fleet-20261102")
RECIPES_DEFAULT = ROOT / "larry-native/recipes.json"
ASSET_RECEIPT = ROOT / "larry-native/asset-receipt.json"
RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
COMMON_HOME = Path("/home/debian/h3-clipproj-interop-20261028/diagnostics/h3-onehit-vae-handoff-v1")
for p in (RUNTIME, COMMON_HOME):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import h3_8step_vae_handoff_onehit_cpu as common

VIDEO_HEADER = common.VIDEO_VAE_SOURCE
AUDIO_HEADER = common.AUDIO_VAE_SOURCE


def sha256(path: Path) -> str:
    return common.sha256_file(Path(path))


def _finite(name: str, record: dict[str, Any]) -> None:
    if record.get("finite") is not True:
        raise ValueError(f"{name} is not attested finite")


def require_asset_receipt(profile: dict[str, Any],
                          receipt_path: Path = ASSET_RECEIPT) -> dict[str, Any]:
    """Trust boot-time hashes and check cheap file identity per output job."""
    rows = {row.get("path"): row for row in json.loads(receipt_path.read_text())
            if isinstance(row, dict)}
    verified = {}
    for role in ("base", "lora"):
        asset = profile.get(role) or {}
        path, expected = asset.get("path"), asset.get("sha256")
        row = rows.get(path)
        if not path or not row or row.get("sha256") != expected:
            raise ValueError(f"startup asset receipt differs from recipe {role} SHA")
        file_path = Path(path)
        stat = file_path.stat()
        if (str(file_path.resolve()) != row.get("resolved")
                or stat.st_size != row.get("bytes") or stat.st_ino != row.get("inode")):
            raise ValueError(f"recipe {role} changed since boot receipt; reload profile before use")
        verified[role] = row
    return verified


def profile_and_validate(manifest: dict[str, Any], guard: dict[str, Any],
                         recipes_path: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    gp = manifest.get("generation_parameters") or {}
    eff = gp.get("effective") or {}
    profile_id = eff.get("profile")
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("new-format sampler manifest must name its recipe profile")
    all_recipes = json.loads(recipes_path.read_text())
    profile = all_recipes.get(profile_id)
    if not isinstance(profile, dict) or not profile.get("enabled", False):
        raise ValueError(f"recipe profile is absent or disabled: {profile_id}")
    asset_receipt = require_asset_receipt(profile)

    source = manifest.get("source") or {}
    width, height = source.get("resolution", [None, None])
    frames, fps = source.get("frames"), source.get("fps")
    multiple = 32
    pixels = width * height if type(width) is int and type(height) is int else -1
    if (type(width) is not int or type(height) is not int
            or width < multiple or height < multiple
            or width % multiple or height % multiple
            or not int(profile["min_pixels"]) <= pixels <= int(profile["max_pixels"])):
        raise ValueError(f"actual canvas {width}x{height} is outside profile {profile_id}")
    if frames != profile.get("frames") or fps != profile.get("fps"):
        raise ValueError("sampler duration/FPS differs from the selected recipe")
    if [eff.get("width"), eff.get("height"), eff.get("frames"), eff.get("fps")] != [
            width, height, frames, fps]:
        raise ValueError("effective request dimensions differ from sampler source dimensions")

    mode = profile.get("mode")
    i2v = manifest.get("i2v") or {}
    nrefs = i2v.get("reference_count")
    sources = (manifest.get("source") or {}).get("refiner_provenance", {}).get(
        "reference_sources", [])
    if type(nrefs) is not int or len(sources) != nrefs or nrefs > int(profile.get("max_references", 0)):
        raise ValueError("actual reference count/source list differs from profile limits")
    if mode == "ref2v" and nrefs == 0:
        raise ValueError("Ref2VA profile has no visual reference conditions")
    if mode == "t2v" and nrefs != 0:
        raise ValueError("text-only profile contains visual reference conditions")
    for item in sources:
        image_sha = item.get("source_sha256")
        if not isinstance(image_sha, str) or len(image_sha) != 64:
            raise ValueError("a reference source is missing its image SHA-256")

    weights = manifest.get("weights") or {}
    params_base = gp.get("base_model") or {}
    params_lora = gp.get("lora") or {}
    base, lora = profile.get("base") or {}, profile.get("lora") or {}
    if (weights.get("q4_base_path") != base.get("path")
            or weights.get("q4_base_expected_sha256") != base.get("sha256")
            or params_base.get("path") != base.get("path")
            or params_base.get("sha256") != base.get("sha256")):
        raise ValueError("sampled base path/SHA differs from trusted profile")
    if (weights.get("adapter_path") != lora.get("path")
            or weights.get("adapter_file_sha256") != lora.get("sha256")
            or params_lora.get("path") != lora.get("path")
            or params_lora.get("sha256") != lora.get("sha256")):
        raise ValueError("sampled LoRA path/file SHA differs from trusted profile")
    if weights.get("adapter_scale") != profile.get("lora_scale"):
        raise ValueError("LoRA effective strength differs from the trusted profile")
    for field, recipe_key in (("video_shift", "video_shift"),
                              ("audio_shift", "audio_shift"), ("cfg", "cfg")):
        if eff.get(field) != profile.get(recipe_key):
            raise ValueError(f"effective {field} differs from the trusted profile")

    schedule = manifest.get("schedule") or {}
    steps = manifest.get("execution", {}).get("steps", [])
    nfe = schedule.get("model_calls")
    if type(nfe) is not int or not 2 <= nfe <= 32 or len(steps) != nfe:
        raise ValueError("actual sampler calls do not match the step trace")
    if eff.get("steps") != nfe:
        raise ValueError("effective request steps differ from model calls")
    if (not profile.get("variable_steps", False)
            and nfe != int(profile["default_steps"])):
        raise ValueError("fixed-step profile ran outside its declared schedule")
    verify = manifest.get("verification") or {}
    if (verify.get("gpu_execution") is not True or verify.get("step_states_finite") is not True
            or manifest.get("execution", {}).get("previous_hidden_reused") is not False
            or any(s.get("all_layers_finite") is not True for s in steps)):
        raise ValueError("sampler manifest lacks full finite execution proof")
    if (guard.get("status") != "PASS" or guard.get("guard_fault") is not None
            or guard.get("returncode") not in (None, 0)):
        raise ValueError("sampler guard is not PASS")
    return profile_id, profile, {"width": width, "height": height, "frames": frames,
                                  "fps": fps, "steps": nfe, "references": nrefs,
                                  "base_asset_receipt": asset_receipt["base"],
                                  "lora_asset_receipt": asset_receipt["lora"]}


def build(manifest_path: Path, guard_path: Path, output_dir: Path,
          recipes_path: Path = RECIPES_DEFAULT) -> dict[str, Any]:
    manifest_path, guard_path, output_dir = map(Path, (manifest_path, guard_path, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    manifest, guard = json.loads(manifest_path.read_text()), json.loads(guard_path.read_text())
    profile_id, profile, actual = profile_and_validate(manifest, guard, recipes_path)

    out = manifest.get("outputs") or {}
    video_rec, audio_rec, packed_rec = (out.get("video_latent") or {},
                                        out.get("audio_latent") or {},
                                        out.get("packed_final_latent") or {})
    video_shape = tuple(video_rec.get("shape", ()))
    audio_shape = tuple(audio_rec.get("shape", ()))
    packed_shape = tuple(packed_rec.get("shape", ()))
    width, height, frames = actual["width"], actual["height"], actual["frames"]
    # H3's VAE has 24 visual channels, one visual latent for every four-frame
    # group with its causal prefix, and 16x spatial compression.
    latent_t = video_shape[2] if len(video_shape) == 5 else -1
    expected_video = (1, 24, latent_t, height // 16, width // 16)
    expected_packed = (1, 25, latent_t, height // 16, width // 16)
    if video_shape != expected_video or packed_shape != expected_packed:
        raise ValueError(f"manifest latent shapes do not correspond to {width}x{height}: "
                         f"video={video_shape}, packed={packed_shape}")
    if frames != 124 or latent_t != 37:
        raise ValueError("this resident VAE recipe requires 124 frames / 37 temporal latents")
    if audio_shape != (1, 32, 2, 207):
        raise ValueError(f"unexpected H3 audio latent shape {audio_shape}")
    _finite("video latent", video_rec)
    _finite("audio latent", audio_rec)
    _finite("packed latent", packed_rec)
    video_path = common._resolve_output_path(manifest_path, video_rec)
    audio_path = common._resolve_output_path(manifest_path, audio_rec)
    packed_path = common._resolve_output_path(manifest_path, packed_rec)
    video = common._verify_tensor_file(video_path, video_rec, video_shape)
    audio = common._verify_tensor_file(audio_path, audio_rec, audio_shape)
    packed = common._verify_tensor_file(packed_path, packed_rec, packed_shape)
    nv, na = math.prod(video_shape), math.prod(audio_shape)
    if not np.array_equal(packed.reshape(-1)[:nv], video.reshape(-1)):
        raise ValueError("video latent is not the video prefix of packed output")
    if not np.array_equal(packed.reshape(-1)[nv:nv + na], audio.reshape(-1)):
        raise ValueError("audio latent is not the packed audio suffix")

    video_mean = common.parse_channel_constants(VIDEO_HEADER.read_text(), "latents_mean")
    video_std = common.parse_channel_constants(VIDEO_HEADER.read_text(), "latents_std")
    if video_mean.shape != (24,) or video_std.shape != (24,) or np.any(video_std <= 0):
        raise ValueError("invalid VideoVAE channel normalization")
    denorm = (video * video_std.reshape(1, 24, 1, 1, 1)
              + video_mean.reshape(1, 24, 1, 1, 1)).astype("<f4", copy=False)
    if not np.isfinite(denorm).all():
        raise FloatingPointError("nonfinite denormalized VideoVAE input")
    common._validate_audio_vae_internal_normalization(AUDIO_HEADER)

    output_dir.mkdir(parents=True)
    video_input = output_dir / "video_vae_input.f32"
    audio_input = output_dir / "audio_vae_input.f32"
    denorm.tofile(video_input)
    shutil.copyfile(audio_path, audio_input)
    request_dir = output_dir / "lightvae"
    request_dir.mkdir()
    output_mp4 = request_dir / f"native-{width}x{height}-{frames}f.mp4"
    request_meta = request_dir / "request.json"
    input_meta = request_dir / "video_vae_input.json"
    video_input_meta = {
        "dtype": "float32", "shape": [width // 16, height // 16, latent_t, 24, 1],
        "bytes": video_input.stat().st_size, "sha256": sha256(video_input),
        "kind": "h3-profile-native-video-vae-input-v1",
        "profile": profile_id, "recipe_sha256": sha256(recipes_path),
        "source_manifest_sha256": sha256(manifest_path),
    }
    input_meta.write_text(json.dumps(video_input_meta, indent=2) + "\n")
    request = {"id": output_dir.name, "input_bin": str(video_input),
               "input_meta": str(input_meta), "output_mp4": str(output_mp4),
               "output_meta": str(request_meta),
               "expected_output_wh_t": [width, height, frames],
               "fps": actual["fps"], "h264_crf": 0, "h264_preset": "ultrafast",
               "h264_threads": 2, "quality_verified": False}
    request_path = request_dir / "worker-request.jsonl"
    request_path.write_text(json.dumps(request) + "\n")

    audio_prefix = output_dir / "audio_probe"
    audio_bin = audio_prefix.with_suffix(".bin")
    audio_sidecar = audio_prefix.with_suffix(".json")
    shutil.copyfile(audio_path, audio_bin)
    audio_sidecar.write_text(json.dumps({
        "dtype": "float32", "shape": [207, 2, 32, 1],
        "bytes": audio_bin.stat().st_size, "sha256": sha256(audio_bin),
        "AudioVAE_decode_normalizes_internally": True,
        "source_manifest_sha256": sha256(manifest_path),
    }, indent=2) + "\n")
    result = {"status": "PREPARED_PROFILE_VERIFIED_CPU_ONLY",
              "recipe_profile": profile_id, "recipe_file": str(recipes_path),
              "recipe_sha256": sha256(recipes_path),
              "asset_receipt_file": str(ASSET_RECEIPT),
              "asset_receipt_sha256": sha256(ASSET_RECEIPT),
              "base": {"path": profile["base"]["path"], "sha256": profile["base"]["sha256"]},
              "lora": {"path": profile["lora"]["path"], "sha256": profile["lora"]["sha256"],
                       "scale": profile["lora_scale"]},
              "actual": actual,
              "source_manifest": str(manifest_path), "source_manifest_sha256": sha256(manifest_path),
              "source_guard": str(guard_path), "source_guard_sha256": sha256(guard_path),
              "video_vae_input": str(video_input), "video_vae_input_sha256": sha256(video_input),
              "audio_prefix": str(audio_prefix), "audio_prefix_sha256": sha256(audio_bin),
              "lightvae_request": str(request_path), "worker_mp4": str(output_mp4),
              "approximate": False, "decoded": False}
    (output_dir / "prepared-profile.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler-manifest", required=True, type=Path)
    parser.add_argument("--guard-result", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--recipe-file", type=Path, default=RECIPES_DEFAULT)
    args = parser.parse_args()
    print(json.dumps(build(args.sampler_manifest, args.guard_result,
                           args.output_dir, args.recipe_file),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


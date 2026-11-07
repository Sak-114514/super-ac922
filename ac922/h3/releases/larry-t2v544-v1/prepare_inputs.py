#!/usr/bin/env python3
"""Prepare the Larry six-step native bundle from frozen raw/seed assets.

This CPU-only command never runs the encoder, VAE, refiner, sampler, or GPU.
It copies the verified raw 4B condition/tags, matching bootstrap image latents,
and sigma=1 seed-42 input into a new request directory. No old refined context
is reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


PROJECT = Path("/home/debian/research/h3-fleet-20261102")
LARRY_JOB = PROJECT / "larry-evidence/pilot6-20261103-121331-director-v2"
BOOT_BUNDLE = PROJECT / "jobs/bootstrap-ref768-1344x768-a1aba102/condition/bundle"
BOOT_REFERENCES = PROJECT / "jobs/bootstrap-ref768-1344x768-a1aba102/condition/references"
LARRY_RAW = LARRY_JOB / "raw-condition"
ROOT_VAE = Path("/home/user1/ac922-h3-sdcpp-20261024/models/minimax_h3_video_vae_fp16.safetensors")
BASE_SHA256 = "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"
LORA_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
HIDDEN = 5376
CONDITION_WIDTH = 5120


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def prepare(bundle: Path, *, project: Path = PROJECT) -> dict[str, Any]:
    bundle = Path(bundle).resolve()
    if bundle.exists():
        raise FileExistsError(bundle)
    larry_job = project / "larry-evidence/pilot6-20261103-121331-director-v2"
    raw_root = larry_job / "raw-condition"
    clip_root = raw_root / "clip"
    boot_bundle = project / "jobs/bootstrap-ref768-1344x768-a1aba102/condition/bundle"
    boot_refs = project / "jobs/bootstrap-ref768-1344x768-a1aba102/condition/references"
    recipe_path = project / "larry-native/recipes.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))["larry-ref768"]
    if (recipe["default_steps"], recipe["video_shift"], recipe["audio_shift"],
            float(recipe["lora_scale"])) != (6, 12.0, 3.0, 1.0):
        raise ValueError("Larry recipe changed from its frozen six-step 12/3 author contract")
    if recipe.get("trained_steps") is not None:
        raise ValueError("do not infer a Larry training ladder from another recipe field")
    if recipe["base"]["sha256"] != BASE_SHA256 or recipe["lora"]["sha256"] != LORA_SHA256:
        raise ValueError("selected Larry base or LoRA hash differs from the pinned request")

    request = json.loads((larry_job / "request.json").read_text(encoding="utf-8"))
    if (request["width"], request["height"], request["frames"], request["fps"],
            request["steps"], request["seed"], len(request["refs"])) != (
            1344, 768, 124, 24, 6, 42, 4):
        raise ValueError("six-step source request no longer matches the locked native inputs")
    prompt = larry_job / "prompt.txt"
    prompt_sha = _sha(prompt)
    raw_manifest = json.loads((raw_root / "raw-clip.json").read_text(encoding="utf-8"))
    raw_result = json.loads((larry_job / "raw-result.json").read_text(encoding="utf-8"))
    if raw_manifest.get("prompt_sha256") != prompt_sha:
        raise ValueError("cached 4B raw condition belongs to another director prompt")
    ref_hashes = list(raw_manifest.get("reference_sha256s", ()))
    image_paths = list(raw_result.get("images", ()))
    if len(ref_hashes) != 4 or len(image_paths) != 4:
        raise ValueError("cached 4B condition is not tied to exactly four ordered references")
    condition_path = clip_root / "fa-0-condition.f32"
    tag_path = clip_root / "fa-0-tags.i32"
    token_ids_path = clip_root / "fa-0-token-ids.i32"
    positions_path = clip_root / "fa-0-qwen-positions.i32"
    input_condition_manifest = json.loads((clip_root / "manifest.json").read_text(encoding="utf-8"))
    tokens = int(input_condition_manifest["condition_shape"][0])
    if (tuple(input_condition_manifest["condition_shape"]) != (4679, CONDITION_WIDTH)
            or _sha(condition_path) != input_condition_manifest["condition_sha256"]
            or _sha(tag_path) != input_condition_manifest["sidecars_sha256"]["tags.i32"]):
        raise ValueError("actual cached 4B raw context/tags do not match their producer manifest")
    if condition_path.stat().st_size != tokens * CONDITION_WIDTH * 4 or tag_path.stat().st_size != tokens * 4:
        raise ValueError("raw 4B condition or tags have the wrong token-major byte length")
    # Qwen-VL position IDs are four signed int32 axes per token.
    if token_ids_path.stat().st_size != tokens * 4 or positions_path.stat().st_size != tokens * 16:
        raise ValueError("4B token IDs or Qwen positions have an unexpected shape")

    ref_index = json.loads((boot_bundle / "ref-latents.json").read_text(encoding="utf-8"))
    refs = ref_index.get("references")
    if not isinstance(refs, list) or len(refs) != 4:
        raise ValueError("bootstrap must contain exactly four VAE reference latents")
    if [item.get("resized_sha256") for item in refs] != ref_hashes:
        raise ValueError("bootstrap VAE latents use different resized pixels/order than the current 4B cache")
    if any(item.get("visual_noise", {}).get("seed") != 42
           or item.get("visual_noise", {}).get("formula") != "latent * 0.999 + PhiloxRNG(seed).randn_like * 0.001"
           for item in refs):
        raise ValueError("bootstrap VAE latent noise recipe differs from the frozen seed-42 references")
    source_hashes = list(raw_manifest["source_reference_sha256s"])
    if [item.get("source_sha256") for item in refs] != source_hashes:
        raise ValueError("bootstrap source images/order differ from the current raw 4B cache")

    input_ref_latents = json.loads((boot_bundle / "ref-latents.json").read_text(encoding="utf-8"))
    if any(int(item["channels"]) != 24 for item in refs):
        raise ValueError("H3 reference latent must have 24 channels")
    vae_logs = [project / f"jobs/bootstrap-ref768-1344x768-a1aba102/condition/logs/{5+i:02d}-visual_vae_image_{i}.log"
                for i in range(1, 5)]
    if any(not log.is_file() or str(ROOT_VAE) not in log.read_text(errors="replace") for log in vae_logs):
        raise ValueError("bootstrap latents do not attest use of the pinned official H3 VAE path")

    source_sampler = json.loads((boot_bundle / "sampler-manifest.json").read_text(encoding="utf-8"))
    if (source_sampler.get("schema") != "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1"
            or source_sampler.get("task_family") != "Ref2VA"
            or source_sampler.get("seed") != 42
            or source_sampler.get("geometry") != {
                "width": 1344, "height": 768, "frames": 124, "fps": 24,
                "latent_w": 84, "latent_h": 48, "latent_t": 37}):
        raise ValueError("bootstrap initial sampler state does not match 1344x768x124 seed42")
    if (source_sampler.get("capture", {}).get("model_forward") is not False
            or source_sampler.get("capture", {}).get("vae_forward") is not False):
        raise ValueError("bootstrap packed initial state is not an untouched capture")

    width, height, frames, fps = request["width"], request["height"], request["frames"], request["fps"]
    identity = {
        "profile": "larry-ref768",
        "base_sha256": BASE_SHA256,
        "lora_sha256": LORA_SHA256,
        "prompt_sha256": prompt_sha,
        "ordered": source_hashes,
        "width": width,
        "height": height,
        "seed": 42,
    }
    identity_sha = hashlib.sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    bundle.mkdir(parents=True, exist_ok=False)
    (bundle / "references").mkdir()
    (bundle / "refiner").mkdir()

    copied: dict[str, dict[str, Any]] = {}

    def copy_checked(source: Path, name: str, expected_sha: str | None = None) -> None:
        destination = bundle / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        digest = _sha(destination)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError(f"copied source hash changed for {name}")
        copied[name] = {"bytes": destination.stat().st_size, "sha256": digest}

    copy_checked(prompt, "effective-prompt.txt", prompt_sha)
    copy_checked(condition_path, "context.bin", input_condition_manifest["condition_sha256"])
    copy_checked(tag_path, "text_tags.bin", input_condition_manifest["sidecars_sha256"]["tags.i32"])
    copy_checked(token_ids_path, "encoder_token_ids.i32", input_condition_manifest["sidecars_sha256"]["token-ids.i32"])
    copy_checked(positions_path, "encoder_qwen_positions.i32", input_condition_manifest["sidecars_sha256"]["qwen-positions.i32"])
    copy_checked(boot_bundle / "packed_input.bin", "packed_input.bin")
    copy_checked(boot_bundle / "model_input.bin", "model_input.bin")
    copy_checked(boot_bundle / "timestep.bin", "timestep.bin")
    copy_checked(boot_bundle / "timestep.json", "timestep.json")
    for index, item in enumerate(refs):
        latent_name = str(item["file"])
        copy_checked(boot_bundle / latent_name, latent_name, str(item["sha256"]))
        image_source = Path(image_paths[index])
        png_name = f"references/ref-{index:02d}.png"
        copy_checked(image_source, png_name, ref_hashes[index])
        item["profile_id"] = "larry-ref768"
        item["resized_image"] = str(bundle / png_name)
    input_ref_latents["profile_id"] = "larry-ref768"
    input_ref_latents["reference_identity"] = {
        "ordered_source_sha256": source_hashes,
        "ordered_resized_sha256": ref_hashes,
        "vae_model_path": str(ROOT_VAE),
        "vae_source_bundle": str(boot_bundle),
        "latent_reuse_is_pixel_identity_checked": True,
    }
    _write_json(bundle / "ref-latents.json", input_ref_latents)
    _write_json(bundle / "condition-identity.json", identity)
    _write_json(bundle / "context.json", {
        "dtype": "float32", "layout": "token-major", "shape": [tokens, CONDITION_WIDTH],
        "bytes": copied["context.bin"]["bytes"], "sha256": copied["context.bin"]["sha256"],
        "producer": "Larry current pilot6 raw4B ClipProj cache; refiner not yet run"})
    _write_json(bundle / "text_tags.json", {
        "dtype": "int32", "shape": [tokens], "bytes": copied["text_tags.bin"]["bytes"],
        "sha256": copied["text_tags.bin"]["sha256"], "producer": "same raw4B cache"})
    _write_json(bundle / "packed_input.json", {
        "dtype": "float32", "shape": [84, 48, 37, 25, 1],
        "bytes": copied["packed_input.bin"]["bytes"],
        "sha256": copied["packed_input.bin"]["sha256"],
        "source_bundle": str(boot_bundle), "seed": 42, "sigma0": 1.0})

    sampler = {
        "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
        "task_family": "Ref2VA",
        "profile_id": "larry-ref768",
        "geometry": {"width": width, "height": height, "frames": frames, "fps": fps,
                     "latent_w": 84, "latent_h": 48, "latent_t": 37},
        "width": width, "height": height, "frames": frames, "fps": fps,
        "seed": 42,
        "capture": {"model_forward": False, "vae_forward": False,
                    "request_geometry_noise": True, "source": str(boot_bundle)},
        "prompt": {"path": str(bundle / "effective-prompt.txt"), "sha256": prompt_sha},
        "prompt_sha256": prompt_sha,
        "base_model": {"path": recipe["base"]["path"], "sha256": BASE_SHA256},
        "lora": {"path": recipe["lora"]["path"], "sha256": LORA_SHA256,
                 "scale": 1.0, "declared_nfe": 6},
        "nfe": 6, "scheduler": "simple", "sampler": "MiniMaxH3TurboSampler",
        "video_shift": 12.0, "audio_shift": 3.0,
        "reference_count": 4,
        "condition_identity": identity,
        "condition_fingerprint": identity_sha,
        "identity": identity,
        "condition_tokens": sum(int(x["latent_h"]) // 2 * (int(x["latent_w"]) // 2) for x in refs),
        "text_token_count": tokens,
        "context_sha256": copied["context.bin"]["sha256"],
        "text_tags_sha256": copied["text_tags.bin"]["sha256"],
        "bundle_files": {
            name: record for name, record in copied.items()
            if name in ("context.bin", "text_tags.bin", "packed_input.bin", "model_input.bin")
        },
    }
    _write_json(bundle / "sampler-manifest.json", sampler)
    prep = {
        "status": "LARRY_NATIVE_INPUTS_PREPARED_CPU_ONLY",
        "bundle": str(bundle),
        "profile_id": "larry-ref768",
        "prompt_sha256": prompt_sha,
        "raw_condition_shape": [tokens, CONDITION_WIDTH],
        "raw_condition_sha256": copied["context.bin"]["sha256"],
        "raw4b_cache_reused": True,
        "reference_count": 4,
        "reference_source_sha256": source_hashes,
        "reference_resized_sha256": ref_hashes,
        "reference_latent_sha256": [str(item["sha256"]) for item in refs],
        "reference_latents_reused_from": str(boot_bundle),
        "initial_state_sha256": copied["packed_input.bin"]["sha256"],
        "steps": 6,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "refiner_run": False,
        "dit_run": False,
        "vae_run": False,
        "gpu_used": False,
        "file_records": copied,
    }
    _write_json(bundle / "input-preparation.json", prep)
    return prep


def finalize_refiner(bundle: Path, refined_context: Path, refiner_manifest: Path) -> dict[str, Any]:
    """Attach one completed Larry refiner result to this native bundle."""
    bundle = Path(bundle)
    refined_context = Path(refined_context)
    refiner_manifest = Path(refiner_manifest)
    sampler_path = bundle / "sampler-manifest.json"
    sampler = json.loads(sampler_path.read_text(encoding="utf-8"))
    identity = sampler["condition_identity"]
    raw_tokens = int(sampler["text_token_count"])
    if refined_context.stat().st_size != raw_tokens * HIDDEN * 4:
        raise ValueError("refined context byte length must be token_count*5376*F32")
    manifest = json.loads(refiner_manifest.read_text(encoding="utf-8"))
    expected = {
        "condition_identity": identity,
        "identity": identity,
        "condition_fingerprint": sampler["condition_fingerprint"],
        "output_sha256": _sha(refined_context),
    }
    if manifest.get("finite") is not True:
        raise ValueError("refiner manifest does not attest finite output")
    if manifest.get("weights", {}).get("family") != "Ref2V":
        raise ValueError("Larry refiner manifest must identify the Ref2V family")
    if (manifest.get("weights", {}).get("dit_sha256") != BASE_SHA256
            or manifest.get("weights", {}).get("adapter_sha256") != LORA_SHA256
            or float(manifest.get("weights", {}).get("effective_scale", -1)) != 1.0):
        raise ValueError("refiner manifest base/adapter/strength differs from Larry recipe")
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"refiner manifest {key} does not match this prepared request")
    sampler["refiner_manifest_sha256"] = _sha(refiner_manifest)
    tmp = sampler_path.with_name("sampler-manifest.json.tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(sampler, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(tmp, sampler_path)
    return {"status": "REFINER_ATTACHED", "bundle": str(bundle),
            "refined_context_sha256": expected["output_sha256"],
            "refiner_manifest_sha256": sampler["refiner_manifest_sha256"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", type=Path, help="new output bundle directory")
    modes.add_argument("--finalize-refiner", action="store_true")
    parser.add_argument("--bundle", type=Path, help="bundle for refiner finalization")
    parser.add_argument("--refined-context", type=Path)
    parser.add_argument("--refiner-manifest", type=Path)
    args = parser.parse_args()
    if args.prepare is not None:
        print(json.dumps(prepare(args.prepare), indent=2))
        return 0
    if not args.bundle or not args.refined_context or not args.refiner_manifest:
        parser.error("--finalize-refiner requires --bundle, --refined-context and --refiner-manifest")
    print(json.dumps(finalize_refiner(args.bundle, args.refined_context, args.refiner_manifest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

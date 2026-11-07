"""GPU2-guard child execution for one immutable Ref2VA request profile."""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import prepare_condition as api


def _run(command: list[str], name: str, out: Path, state: dict[str, Any],
         runtime: dict[str, Any]) -> None:
    if shutil.disk_usage("/home/debian").free < int(runtime["minimum_disk_free_bytes"]):
        raise OSError("server disk headroom is below the existing 24GiB floor")
    entry = {"name": name, "status": "RUNNING", "argv": [str(x) for x in command]}
    state["stages"].append(entry)
    api.write_json(out / "request-state.json", state)
    log = out / "logs" / f"{len(state['stages']) - 1:02d}-{name}.log"
    with log.open("x", encoding="utf-8") as f:
        f.write("$ " + " ".join(str(x) for x in command) + "\n")
        f.flush()
        rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, text=True).returncode
    entry.update(status="PASS" if rc == 0 else "FAIL", returncode=rc, log=str(log))
    api.write_json(out / "request-state.json", state)
    if rc:
        raise subprocess.CalledProcessError(rc, command)


def _lock_gpu2(runtime: dict[str, Any]):
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("run --execute as a child of the parent-owned GPU2 guard")
    fd = os.open(api.GPU2_LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RuntimeError("GPU2 is busy; queue this request") from exc
    try:
        probe = subprocess.run([runtime["python"], runtime["ddr_bound_script"]],
                               capture_output=True, text=True)
        match = re.search(r"node0\+8 bound\s*=\s*(\d+)\s*MiB", probe.stdout)
        minimum = int(runtime["minimum_ddr_bound_mib"])
        if probe.returncode or not match or int(match.group(1)) < minimum:
            raise MemoryError(f"GPU2 admission refused below the existing {minimum}MiB DDR floor")
        return fd, int(match.group(1))
    except Exception:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        raise


def _asset_files_exist(profile: dict) -> None:
    enc = profile["encoder"]
    dit = profile["dit"]
    lora = profile["refiner"]
    runtime = profile["runtime"]
    fixed = [enc["text_gguf"], enc["vision_gguf"], enc["mlp_head"],
             dit["path"], dit["q4_map"], dit["cpu_asset_receipt"],
             lora["adapter_path"], lora["loader_path"],
             profile["video_vae_path"], runtime["python"], runtime["vae_probe"],
             runtime["mlp_script"], runtime["capture_binary"], runtime["ddr_bound_script"]]
    missing = [path for path in set(fixed) if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("profile asset missing: " + ", ".join(missing))
    receipt = json.loads(Path(dit["cpu_asset_receipt"]).read_text(encoding="utf-8"))
    files = receipt.get("files", {})
    if (receipt.get("status") != "CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED"
            or files.get("dit", {}).get("path") != dit["path"]
            or files.get("dit", {}).get("sha256") != dit["sha256"]
            or files.get("q4_map", {}).get("path") != dit["q4_map"]
            or files.get("q4_map", {}).get("sha256") != dit["q4_map_sha256"]):
        raise ValueError("canonical base/Q4 map do not match the frozen local asset receipt")


def _prepared_references(out: Path, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for ref in refs:
        index = ref["order"]
        prefix = out / "references" / f"ref-{index:02d}"
        image = out / "references" / f"ref-{index:02d}.png"
        resize_manifest = Path(str(image) + ".json")
        f32_manifest = Path(str(prefix) + ".json")
        resize = json.loads(resize_manifest.read_text(encoding="utf-8"))
        f32 = json.loads(f32_manifest.read_text(encoding="utf-8"))
        if (resize.get("output_sha256") != api.sha(image)
                or resize.get("source_sha256") != ref["source_sha256"]
                or api.sha(Path(ref["source_path"])) != ref["source_sha256"]
                or f32.get("image_sha256") != api.sha(image)
                or f32.get("output_sha256") != api.sha(Path(str(prefix) + ".f32"))):
            raise ValueError(f"prepared reference hashes do not match source {index + 1}")
        prepared.append({**ref, "resized_path": str(image),
                         "resize_manifest": str(resize_manifest),
                         "resized_sha256": resize["output_sha256"],
                         "resized_size": resize["resized_size"],
                         "image_prefix": str(prefix),
                         "image_f32_sha256": f32["output_sha256"],
                         "vae_prefix": str(out / "references" / f"latent-{index:02d}")})
    return prepared


def _verify_resume_gpu_outputs(out: Path, profile: dict[str, Any], req: dict[str, Any],
                               refs: list[dict[str, Any]], prepared: list[dict[str, Any]]) -> None:
    import numpy as np

    encoder = out / "encoder"
    for suffix in ("-0-tap.f32", "-0-tags.i32", "-0-token-ids.i32", "-0-qwen-positions.i32"):
        path = encoder / ("fa" + suffix)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"completed vision encoder output missing: {path}")
    condition = encoder / "condition/fa-0-condition.f32"
    tags = encoder / "condition/fa-0-tags.i32"
    ids = encoder / "fa-0-token-ids.i32"
    positions = encoder / "fa-0-qwen-positions.i32"
    qwen_tags = encoder / "fa-0-tags.i32"
    if not condition.is_file() or not tags.is_file() or condition.stat().st_size == 0 or tags.stat().st_size == 0:
        raise FileNotFoundError("completed ClipProj condition/tags are missing")
    token_count = tags.stat().st_size // 4
    if (tags.stat().st_size % 4 or condition.stat().st_size != token_count * 5120 * 4
            or ids.stat().st_size != tags.stat().st_size
            or positions.stat().st_size != tags.stat().st_size * 4
            or qwen_tags.stat().st_size % 4):
        raise ValueError("completed condition and token sidecar shapes disagree")
    if not np.isfinite(np.memmap(condition, mode="r", dtype="<f4", shape=(token_count, 5120))).all():
        raise FloatingPointError("completed condition contains nonfinite values")
    if not set(np.unique(np.memmap(tags, mode="r", dtype="<i4", shape=(token_count,))).tolist()).issubset({0, 1}):
        raise ValueError("completed ClipProj tags contain an unsupported value")

    refiner_path = out / "refiner/manifest.json"
    refined = out / "refiner/refined_context.f32"
    refiner = json.loads(refiner_path.read_text(encoding="utf-8"))
    weights = refiner.get("weights", {})
    input_condition = refiner.get("input_condition", {})
    hidden = refiner.get("output_hidden_file") or {}
    if (refiner.get("finite") is not True
            or refiner.get("identity") != req["condition_identity"]
            or refiner.get("condition_identity") != req["condition_identity"]
            or refiner.get("condition_fingerprint") != req["condition_fingerprint"]
            or weights.get("adapter_sha256") != profile["lora"]["sha256"]
            or weights.get("dit_sha256") != profile["dit"]["sha256"]
            or weights.get("effective_scale") != profile["lora"]["effective_scale"]
            or input_condition.get("sha256") != api.sha(condition)
            or input_condition.get("tags_sha256") != api.sha(tags)
            or input_condition.get("token_ids_sha256") != api.sha(ids)
            or input_condition.get("positions_sha256") != api.sha(encoder / "fa-0-qwen-positions.i32")
            or not refined.is_file() or refiner.get("output_sha256") != api.sha(refined)
            or hidden.get("sha256") != api.sha(refined)
            or hidden.get("shape") != [token_count, 5376]
            or refined.stat().st_size != token_count * 5376 * 4):
        raise ValueError("completed Refiner output or its input/output hashes do not match this request")
    if not np.isfinite(np.memmap(refined, mode="r", dtype="<f4", shape=(token_count, 5376))).all():
        raise FloatingPointError("completed Refiner context contains nonfinite values")

    for ref, staged in zip(refs, prepared, strict=True):
        image_manifest = json.loads(Path(staged["resize_manifest"]).read_text(encoding="utf-8"))
        image_w, image_h = map(int, image_manifest["resized_size"])
        latent = Path(staged["vae_prefix"] + ".f32")
        sidecar = Path(staged["vae_prefix"] + ".json")
        if not latent.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"completed VAE output missing for reference {ref['order'] + 1}")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        shape = [image_w // 16, image_h // 16, 1, 24, 1]
        output = meta.get("output", {})
        expected_bytes = math.prod(shape) * 4
        noise = meta.get("visual_noise", {})
        if (meta.get("status") != "encode_complete" or output.get("shape") != shape
                or Path(output.get("file", "")).resolve() != latent.resolve()
                or latent.stat().st_size != expected_bytes
                or noise.get("applied") is not True or noise.get("fresh_rng_per_image") is not True
                or noise.get("seed") != req["seed"]
                or " ".join(str(noise.get("formula", "")).split())
                != "latent * 0.999 + PhiloxRNG(seed).randn_like * 0.001"):
            raise ValueError(f"completed VAE latent metadata does not match reference {ref['order'] + 1}")
        latent_values = np.memmap(latent, mode="r", dtype="<f4", shape=(24, image_h // 16, image_w // 16))
        if not np.isfinite(latent_values).all():
            raise FloatingPointError(f"completed VAE latent contains nonfinite values: {latent}")


def _capture_command(out: Path, req: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    runtime = profile["runtime"]
    prompt = out / "prompt.txt"
    return [str(runtime["capture_binary"]),
            f"--condition={out/'encoder/condition/fa-0-condition.f32'}",
            f"--tags={out/'encoder/condition/fa-0-tags.i32'}",
            f"--token-ids={out/'encoder/fa-0-token-ids.i32'}",
            f"--qwen-positions={out/'encoder/fa-0-qwen-positions.i32'}",
            f"--prompt={prompt}", f"--output-dir={out/'bundle'}",
            f"--width={req['width']}", f"--height={req['height']}",
            f"--frames={req['frames']}", f"--fps={req['fps']}",
            f"--steps={req['nfe']}", f"--seed={req['seed']}",
            f"--flow-shift={profile['video_shift']}",
            f"--audio-shift={profile['audio_shift']}"]


def _build_result(out: Path, req: dict[str, Any], profile: dict[str, Any],
                  prepared: list[dict[str, Any]]) -> dict[str, Any]:
    identity_path = out / "condition-identity.json"
    return {"schema": "h3-prepared-ref2va-condition-v1",
            "status": "READY_FOR_MATCHED_SAMPLER", "request_id": req["request_id"],
            "profile_id": profile["id"], "request": req,
            "identity": req["condition_identity"],
            "condition_fingerprint": req["condition_fingerprint"],
            "condition_identity": req["condition_identity"],
            "condition_identity_path": str(identity_path),
            "recipe_catalog": profile["recipe_catalog_path"],
            "recipe_catalog_sha256": profile["recipe_catalog_sha256"],
            "base": {"path": profile["dit"]["path"], "sha256": profile["dit"]["sha256"]},
            "lora": {"path": profile["lora"]["path"], "sha256": profile["lora"]["sha256"],
                     "declared_nfe": profile["lora"]["declared_nfe"],
                     "scale": profile["lora"]["effective_scale"],
                     "actual_file_bytes": Path(profile["lora"]["path"]).stat().st_size},
            "references": [{"order": x["order"], "role": x["role"],
                            "source_path": x["source_path"],
                            "source_sha256": x["source_sha256"],
                            "resized_path": x["resized_path"],
                            "resized_sha256": x["resized_sha256"],
                            "vision_f32_path": x["image_prefix"] + ".f32",
                            "vision_f32_sha256": x["image_f32_sha256"],
                            "latent_path": x["vae_prefix"] + ".f32"} for x in prepared],
            "input_hashes": {"prompt_sha256": req["prompt_sha256"],
                             "refs_json_sha256": req["refs_json_sha256"],
                             "recipe_catalog_sha256": profile["recipe_catalog_sha256"],
                             "condition_identity_sha256": api.sha(identity_path),
                             "condition_sha256": api.sha(out / "encoder/condition/fa-0-condition.f32"),
                             "text_tags_sha256": api.sha(out / "encoder/condition/fa-0-tags.i32"),
                             "token_ids_sha256": api.sha(out / "encoder/fa-0-token-ids.i32"),
                             "qwen_positions_sha256": api.sha(out / "encoder/fa-0-qwen-positions.i32"),
                             "refiner_manifest_sha256": api.sha(out / "refiner/manifest.json"),
                             "refined_context_sha256": api.sha(out / "refiner/refined_context.f32")},
            "actual_lora": {"path": profile["lora"]["path"],
                            "sha256": profile["lora"]["sha256"],
                            "effective_scale": profile["lora"]["effective_scale"],
                            "declared_nfe": profile["lora"]["declared_nfe"]},
            "bundle": str(out / "bundle"),
            "bundle_manifest": str(out / "bundle/sampler-manifest.json"),
            "refined": str(out / "refiner/refined_context.f32"),
            "refined_context": str(out / "refiner/refined_context.f32"),
            "refiner_manifest": str(out / "refiner/manifest.json"),
            "outputs": {"bundle": str(out / "bundle"),
                        "refined": str(out / "refiner/refined_context.f32"),
                        "refiner_manifest": str(out / "refiner/manifest.json")},
            "quality_verified": False}


def _finish_conditioning(out: Path, req: dict[str, Any], profile: dict[str, Any],
                         refs: list[dict[str, Any]], prepared: list[dict[str, Any]],
                         state: dict[str, Any], *, capture_stage: str) -> dict[str, Any]:
    _run(_capture_command(out, req, profile), capture_stage, out, state, profile["runtime"])
    request = {**req,
               "prompt_path": str(out / "prompt.txt"),
               "refiner_manifest": str(out / "refiner/manifest.json"),
               "refined_context": str(out / "refiner/refined_context.f32")}
    from finalize_dynamic_bundle import finalize
    finalize(out / "bundle", profile, request, prepared)
    result = _build_result(out, request, profile, prepared)
    state.update(status=result["status"], result=result)
    api.write_json(out / "request-state.json", state)
    api.write_json(out / "result.json", result)
    return result


def execute(args) -> dict:
    req, profile, refs = api.resolve_request(args)
    runtime = profile["runtime"]
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to reuse request output: {out}")
    _asset_files_exist(profile)
    out.mkdir(parents=True)
    for name in ("references", "encoder", "refiner", "logs"):
        (out / name).mkdir()
    state = {"schema": "h3-condition-request-v1", "status": "PREPARING",
             "request": req, "profile_id": profile["id"], "stages": []}
    api.write_json(out / "request-state.json", state)
    identity_path = out / "condition-identity.json"
    api.write_json(identity_path, req["condition_identity"])

    prompt = out / "prompt.txt"
    shutil.copyfile(req["prompt_path"], prompt)
    if api.sha(prompt) != req["prompt_sha256"]:
        raise ValueError("prompt content changed while staging the request")
    req = {**req, "prompt_path": str(prompt)}

    # CPU preparation happens before contending for GPU2.
    from prepare_reference import prepare as resize
    from write_reference_f32 import prepare as write_rgb_f32
    prepared = []
    for source in refs:
        i = source["order"]
        prefix = out / "references" / f"ref-{i:02d}"
        png = out / "references" / f"ref-{i:02d}.png"
        resize_record = resize(Path(source["source_path"]), png,
                               canvas_w=req["width"], canvas_h=req["height"], multiple=32)
        f32_record = write_rgb_f32(png, prefix)
        prepared.append({**source, "resized_path": str(png),
                         "resize_manifest": str(png) + ".json",
                         "resized_sha256": resize_record["output_sha256"],
                         "resized_size": resize_record["resized_size"],
                         "image_prefix": str(prefix),
                         "image_f32_sha256": f32_record["output_sha256"],
                         "vae_prefix": str(out / "references" / f"latent-{i:02d}")})
        state["stages"].append({"name": f"cpu_prepare_reference_{i+1}", "status": "PASS",
                                "source_sha256": source["source_sha256"],
                                "resized_sha256": resize_record["output_sha256"],
                                "raw_f32_sha256": f32_record["output_sha256"]})

    mlp_manifest = out / "encoder/mlp-input-manifest.json"
    enc = profile["encoder"]
    api.write_json(mlp_manifest, {
        "schema": "h3-ref2va-clipproj-inputs-v1", "profile_id": profile["id"],
        "prompt_path": str(prompt), "prompt_sha256": req["prompt_sha256"],
        "tap_layer": 24, "tap_width": 2560, "mlp_head": enc["mlp_head"],
        "mlp_head_sha256": enc["mlp_head_sha256"], "reference_order_is_token_order": True,
        "references": [{"order": x["order"], "role": x["role"],
                        "source_path": x["source_path"], "source_sha256": x["source_sha256"],
                        "image_path": x["resized_path"], "image_sha256": x["resized_sha256"],
                        "image_match_manifest_path": x["resize_manifest"],
                        "image_match_manifest_sha256": api.sha(Path(x["resize_manifest"]))}
                       for x in prepared]})
    api.write_json(out / "request-state.json", state)

    lockfd, ddr_mib = _lock_gpu2(runtime)
    state["gpu2_ddr_before_load_mib"] = ddr_mib
    api.write_json(out / "request-state.json", state)
    try:
        vision = [enc["vision_probe"], "--backend", "cuda0", "--residency", "disk",
                  "--max-vram-gib", "12", "--threads", "4",
                  "--llm", enc["text_gguf"], "--vision", enc["vision_gguf"],
                  "--tap-layer", "24", "--dump-tap", "--out", str(out / "encoder/fa")]
        for ref in prepared:
            vision += ["--image", ref["image_prefix"] + ".f32"]
        vision += ["--prompt-file", str(prompt)]
        _run(vision, "qwen4b_vision_and_text_tap24", out, state, runtime)
        for suffix in ("-0-tap.f32", "-0-tags.i32", "-0-token-ids.i32", "-0-qwen-positions.i32"):
            if not (out / "encoder" / ("fa" + suffix)).is_file():
                raise FileNotFoundError(out / "encoder" / ("fa" + suffix))

        mlp = [runtime["python"], runtime["mlp_script"], "--tap", str(out / "encoder/fa-0-tap.f32"),
               "--head", enc["mlp_head"], "--out-dir", str(out / "encoder/condition"),
               "--backend", "torch", "--device", "cuda", "--chunk-rows", "64",
               "--inputs-manifest", str(mlp_manifest)]
        _run(mlp, "clipproj_v31_condition", out, state, runtime)

        for ref in prepared:
            vae = [runtime["vae_probe"], "--vae", str(profile["video_vae_path"]),
                   "--image-prefix", ref["image_prefix"], "--output-prefix", ref["vae_prefix"],
                   "--target-w", str(req["width"]), "--target-h", str(req["height"]),
                   "--seed", str(req["seed"]), "--threads", "4", "--fa"]
            _run(vae, f"visual_vae_image_{ref['order']+1}", out, state, runtime)

        private_profile = {"id": profile["id"], "dit": profile["dit"], "refiner": profile["refiner"]}
        profile_json = out / "refiner/profile.json"
        api.write_json(profile_json, private_profile)
        ref = profile["refiner"]
        refiner = [runtime["python"], str(api.VENDOR / "ref2va_token_refiner_probe.py"),
                   "--profile-json", str(profile_json), "--gguf", profile["dit"]["path"],
                   "--adapter", ref["adapter_path"], "--q4-map", profile["dit"]["q4_map"],
                   "--adapter-loader", ref["loader_path"], "--input-dir", str(out / "encoder/condition"),
                   "--condition-identity-json", str(identity_path),
                   "--output", str(out / "refiner/manifest.json"),
                   "--output-hidden", str(out / "refiner/refined_context.f32")]
        _run(refiner, "profile_matched_token_refiner", out, state, runtime)
    finally:
        fcntl.flock(lockfd, fcntl.LOCK_UN)
        os.close(lockfd)
    return _finish_conditioning(out, req, profile, refs, prepared, state,
                                capture_stage="cpu_capture_seed_specific_noise")


def _validate_resume(out: Path, catalog: Path, assets_path: Path):
    state_path = out / "request-state.json"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("schema") != "h3-condition-request-v1" or state.get("status") != "FAILED":
        raise ValueError("resume requires a failed request-state from the conditioning pipeline")
    prior_request = state.get("request", {})
    profile_id = state.get("profile_id")
    steps = prior_request.get("nfe") if prior_request.get("nfe_source") == "request_override" else None
    args = type("ResumeArgs", (), {
        "catalog": catalog, "assets": assets_path, "profile": profile_id,
        "prompt_file": Path(prior_request["prompt_path"]),
        "refs_json": Path(prior_request["refs_json_path"]),
        "width": prior_request["width"], "height": prior_request["height"],
        "seed": prior_request["seed"], "steps": steps, "out": out})()
    req, profile, refs = api.resolve_request(args)
    for key in ("request_id", "profile_id", "prompt_sha256", "refs_json_sha256",
                "width", "height", "frames", "fps", "seed", "nfe",
                "nfe_source", "condition_identity", "condition_fingerprint"):
        if prior_request.get(key) != req.get(key):
            raise ValueError(f"saved request no longer matches current input: {key}")
    if api.sha(out / "prompt.txt") != req["prompt_sha256"]:
        raise ValueError("staged prompt changed after the original GPU stages")
    identity_path = out / "condition-identity.json"
    if (json.loads(identity_path.read_text(encoding="utf-8")) != req["condition_identity"]
            or api.fingerprint(req["condition_identity"]) != req["condition_fingerprint"]):
        raise ValueError("saved condition identity is missing or inconsistent")
    if (out / "result.json").exists():
        raise FileExistsError("request already has result.json; refusing to overwrite")

    stages = state.get("stages", [])
    failed_capture = [row for row in stages if row.get("name") == "cpu_capture_seed_specific_noise"]
    if len(failed_capture) != 1 or failed_capture[0].get("status") != "FAIL":
        raise ValueError("resume requires exactly one failed original CPU capture stage")
    fail_log = Path(failed_capture[0].get("log", ""))
    if not fail_log.is_file() or "output directory already exists" not in fail_log.read_text(errors="replace"):
        raise ValueError("original capture failure was not the known precreated-empty-bundle issue")
    for row in stages:
        if row is failed_capture[0]:
            continue
        if row.get("status") != "PASS":
            raise ValueError(f"cannot resume with a non-PASS prerequisite stage: {row.get('name')}")
        if row.get("name") in {"qwen4b_vision_and_text_tap24", "clipproj_v31_condition",
                               "profile_matched_token_refiner"}:
            log_path = Path(row.get("log", ""))
            if not log_path.is_file():
                raise FileNotFoundError(f"passing GPU stage log missing: {log_path}")
    if any(row.get("name") == "cpu_capture_seed_specific_noise_resume" for row in stages):
        raise ValueError("a CPU-only resume was already attempted for this request")
    bundle = out / "bundle"
    if not bundle.is_dir() or any(bundle.iterdir()):
        raise ValueError("resume only removes the known empty precreated bundle directory")

    # Recheck the original image list and the already-produced dual-channel,
    # MLP, VAE, and Refiner artifacts before doing any CPU recovery work.
    prepared = _prepared_references(out, refs)
    manifest_path = out / "encoder/mlp-input-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_refs = manifest.get("references", [])
    if (manifest.get("prompt_sha256") != req["prompt_sha256"]
            or manifest.get("profile_id") != profile_id
            or len(manifest_refs) != len(prepared)
            or any(row.get("order") != ref["order"] or row.get("role") != ref["role"]
                   or row.get("image_sha256") != ref["resized_sha256"]
                   or Path(row.get("image_path", "")).resolve() != Path(ref["resized_path"]).resolve()
                   or (row.get("source_sha256") is not None
                       and row.get("source_sha256") != ref["source_sha256"])
                   for row, ref in zip(manifest_refs, prepared, strict=True))):
        raise ValueError("MLP manifest prompt SHA differs from this request")
    _verify_resume_gpu_outputs(out, profile, req, refs, prepared)
    _asset_files_exist(profile)
    return state, req, profile, refs, prepared


def resume_finalize(out: Path, catalog: Path, assets_path: Path) -> dict[str, Any]:
    out = Path(out).resolve()
    state_path = out / "request-state.json"
    state, req, profile, refs, prepared = _validate_resume(out, Path(catalog), Path(assets_path))
    state["resume_mode"] = "CPU_ONLY_AFTER_ALL_GPU_STAGES_PASSED"
    state["status"] = "RESUMING_CPU_FINALIZE"
    api.write_json(state_path, state)
    # Remove only the empty directory created by the old version. Preserve all
    # previous files and the original failing capture log.
    (out / "bundle").rmdir()
    try:
        return _finish_conditioning(out, req, profile, refs, prepared, state,
                                    capture_stage="cpu_capture_seed_specific_noise_resume")
    except Exception as exc:
        state["status"] = "FAILED_RESUME"
        state["resume_error"] = f"{type(exc).__name__}: {exc}"
        api.write_json(state_path, state)
        raise

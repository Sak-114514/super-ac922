from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SERVICE_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "h3_service_prepare_job_test", SERVICE_ROOT / "service/prepare_job.py")
assert SPEC and SPEC.loader
prepare_job = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_job)
CONTRACT_SPEC = importlib.util.spec_from_file_location(
    "h3_worker_contracts_test", SERVICE_ROOT / "service/worker_runtime/contracts.py")
assert CONTRACT_SPEC and CONTRACT_SPEC.loader
worker_contracts = importlib.util.module_from_spec(CONTRACT_SPEC)
sys.modules[CONTRACT_SPEC.name] = worker_contracts
CONTRACT_SPEC.loader.exec_module(worker_contracts)


def profile(profile_id: str) -> dict:
    return json.loads((SERVICE_ROOT / "config/profiles" / f"{profile_id}.json").read_text())


CATALOG_SPEC = importlib.util.spec_from_file_location(
    "h3_service_catalog_test", SERVICE_ROOT / "service/catalog.py")
assert CATALOG_SPEC and CATALOG_SPEC.loader
service_catalog = importlib.util.module_from_spec(CATALOG_SPEC)
sys.modules[CATALOG_SPEC.name] = service_catalog
CATALOG_SPEC.loader.exec_module(service_catalog)


def source_asset(directory: Path, name: str, data: bytes) -> tuple[Path, str]:
    path = directory / name
    path.write_bytes(data)
    return path.resolve(), hashlib.sha256(data).hexdigest()


def request_for(profile_id: str, *, refs=None, **updates) -> dict:
    selected = profile(profile_id)
    request = {
        "profile": profile_id,
        "mode": selected["mode"],
        "width": selected["defaults"]["width"],
        "height": selected["defaults"]["height"],
        "frames": selected["defaults"]["frames"],
        "fps": selected["defaults"]["fps"],
        "steps": selected["defaults"]["steps"],
        "seed": 901234,
        "prompt": "A user supplied prompt with ordinary custom content.",
        "refs": [] if refs is None else refs,
    }
    request.update(updates)
    return request


class RequestContractTests(unittest.TestCase):
    def test_544_duration_snaps_up_to_valid_dynamic_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            source, digest = source_asset(job, "ref.png", b"ordered input")
            request = request_for(
                "larry-ref544", refs=[str(source)],
                reference_assets=[{"role": "opening", "sha256": digest}],
                requested_duration_seconds=5.0, effective_duration_seconds=5.166667)
            values = prepare_job.validate_request(request, profile("larry-ref544"), job)
            self.assertEqual((values["frames"], values["latent_t"], values["audio_length"]),
                             (124, 37, 207))
            self.assertEqual(values["references"][0]["role"], "opening")
            self.assertEqual(values["references"][0]["source_sha256"], digest)

            request.update(requested_duration_seconds=10.0,
                           effective_duration_seconds=10.125,
                           frames=243, steps=4)
            values = prepare_job.validate_request(request, profile("larry-ref544"), job)
            self.assertEqual((values["frames"], values["latent_t"], values["audio_length"],
                              values["steps"]), (243, 72, 405, 4))

    def test_544_landscape_and_portrait_are_canvas_choices_not_profile_locks(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            path, digest = source_asset(job, "ref.bin", b"same reference")
            for width, height in ((960, 544), (544, 960)):
                request = request_for("larry-ref544", refs=[str(path)],
                                      reference_assets=[{"sha256": digest}],
                                      width=width, height=height)
                values = prepare_job.validate_request(request, profile("larry-ref544"), job)
                self.assertEqual((values["width"], values["height"]), (width, height))

    def test_all_four_profiles_keep_correct_task_and_empty_reference_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            for profile_id in ("larry-t2v544", "larry-t2v768"):
                selected = profile(profile_id)
                request = request_for(profile_id, width=768, height=1344) if profile_id.endswith("768") else request_for(profile_id)
                if profile_id.endswith("768"):
                    request["effective_duration_seconds"] = round(124 / 24, 6)
                values = prepare_job.validate_request(request, selected, job)
                self.assertEqual(values["task"], "T2V")
                self.assertEqual(values["conditioning_mode"], "text_only")
                self.assertEqual(values["references"], [])
                self.assertEqual(values["frames"], 124)

            source, digest = source_asset(job, "ref.png", b"reference")
            for profile_id in ("larry-ref544", "larry-ref768"):
                selected = profile(profile_id)
                request = request_for(profile_id, refs=[str(source)],
                                      reference_assets=[{"sha256": digest}])
                values = prepare_job.validate_request(request, selected, job)
                self.assertEqual(values["task"], "Ref2V")
                self.assertEqual(values["conditioning_mode"], "reference_images")
                self.assertEqual(values["references"][0]["source_sha256"], digest)

    def test_rejects_nonempty_t2v_refs_and_empty_ref2v_refs(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            source, digest = source_asset(job, "ref.png", b"reference")
            t2v = request_for("larry-t2v544", refs=[str(source)],
                              reference_assets=[{"sha256": digest}])
            with self.assertRaisesRegex(ValueError, "reference count"):
                prepare_job.validate_request(t2v, profile("larry-t2v544"), job)
            ref2v = request_for("larry-ref544", refs=[])
            with self.assertRaisesRegex(ValueError, "reference count"):
                prepare_job.validate_request(ref2v, profile("larry-ref544"), job)

    def test_rejects_wrong_pixels_steps_frames_seed_recipe_and_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            invalid = (
                {"width": 544, "height": 544},
                {"steps": 3}, {"steps": 9}, {"frames": 125},
                {"seed": -1}, {"cfg": 2.0}, {"lora_strength": 0.5},
                {"scheduler": "euler"},
                {"requested_duration_seconds": 10.0, "frames": 124},
            )
            for changes in invalid:
                with self.subTest(changes=changes):
                    request = request_for("larry-t2v544", **changes)
                    with self.assertRaises(ValueError):
                        prepare_job.validate_request(request, profile("larry-t2v544"), job)

            wrong_768 = request_for("larry-t2v768", frames=243)
            with self.assertRaisesRegex(ValueError, "124 frames"):
                prepare_job.validate_request(wrong_768, profile("larry-t2v768"), job)

    def test_custom_prompt_is_not_bound_to_an_example_or_exact_line(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            request = request_for("larry-t2v544")
            request["prompt"] = "A custom scene with no named person and no exact dialogue."
            values = prepare_job.validate_request(request, profile("larry-t2v544"), job)
            self.assertEqual(values["profile_id"], "larry-t2v544")

    def test_api_normalized_requests_are_accepted_without_example_prompt_rules(self):
        assets_map = json.loads((SERVICE_ROOT / "config/assets.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            (job / "prompt.txt").write_text(
                "A custom portrait scene with no fixed transcript.\n")
            source, digest = source_asset(job, "reference.bin", b"uploaded reference")
            for profile_id, changes in (
                    ("larry-ref544", {"duration_seconds": 10.0, "steps": 4,
                                       "width": 544, "height": 960}),
                    ("larry-t2v768", {"orientation": "portrait", "seed": 481,
                                       "steps": 6})):
                selected = profile(profile_id)
                normalized = service_catalog.resolve_request(
                    selected, {"profile": profile_id, "prompt": "A custom portrait scene with no fixed transcript.",
                               "seed": 481, **changes}, assets_map)
                normalized["requested_profile"] = profile_id
                normalized["refs"] = ([str(source)] if profile_id == "larry-ref544" else [])
                normalized["reference_assets"] = ([{"role": "source", "sha256": digest}]
                                                   if profile_id == "larry-ref544" else [])
                normalized["prompt"] = "A custom portrait scene with no fixed transcript."
                values = prepare_job.validate_request(normalized, selected, job)
                self.assertEqual(values["profile_id"], profile_id)
                self.assertEqual(values["task"], "Ref2V" if "ref" in profile_id else "T2V")
                if profile_id == "larry-ref544":
                    self.assertEqual((values["frames"], values["steps"]), (243, 4))
                else:
                    self.assertEqual((values["width"], values["height"], values["frames"]),
                                     (768, 1344, 124))


class IdentityAndCaptureTests(unittest.TestCase):
    def test_dynamic_request_identity_binds_geometry_steps_mode_assets_and_reference_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            first, first_sha = source_asset(job, "first.bin", b"one")
            second, second_sha = source_asset(job, "second.bin", b"two")
            profile_data = profile("larry-ref544")
            base = {"family": "Ref2VA", "sha256": "base-hash"}
            lora = {"sha256": prepare_job.LARRY_SHA256}
            request = request_for("larry-ref544", refs=[str(first), str(second)],
                                  reference_assets=[{"role": "a", "sha256": first_sha},
                                                    {"role": "b", "sha256": second_sha}])
            values = prepare_job.validate_request(request, profile_data, job)
            ids = prepare_job.make_condition_identity(values, profile_data, base, lora, "prompt-hash")
            identity, condition_fp, request_id, request_fp = ids
            self.assertEqual(identity["ordered"], [first_sha, second_sha])
            self.assertIn("frames", request_id["geometry"])
            self.assertEqual(request_id["steps"], 6)

            changed_values = dict(values, frames=243, latent_t=72, audio_length=405, steps=8)
            changed = prepare_job.make_condition_identity(
                changed_values, profile_data, base, lora, "prompt-hash")
            self.assertEqual(changed[1], condition_fp)  # Legacy Refiner wire ID stays compatible.
            self.assertNotEqual(changed[3], request_fp)  # Full cache/request ID binds NFE and frames.

            swapped_request = request_for("larry-ref544", refs=[str(second), str(first)],
                                          reference_assets=[{"role": "b", "sha256": second_sha},
                                                            {"role": "a", "sha256": first_sha}])
            swapped_values = prepare_job.validate_request(swapped_request, profile_data, job)
            swapped = prepare_job.make_condition_identity(
                swapped_values, profile_data, base, lora, "prompt-hash")
            self.assertNotEqual(swapped[1], condition_fp)
            self.assertNotEqual(swapped[3], request_fp)

    def test_metadata_resume_accepts_only_the_sidecar_patch_identity_delta(self):
        current = {
            "schema": "h3-dynamic-condition-request-identity-v1",
            "mode": "text-video", "profile_id": "larry-t2v768",
            "task": "T2V", "conditioning_mode": "text_only",
            "task_family": "Ref2VA", "base_family": "FL2VA",
            "base_sha256": "base", "lora_sha256": "larry", "lora_strength": 1.0,
            "prompt_sha256": "prompt", "ordered_references": [], "references": [],
            "width": 768, "height": 1344, "frames": 124, "fps": 24,
            "latent_w": 48, "latent_h": 84, "latent_t": 37, "audio_length": 207,
            "geometry": {"width": 768, "height": 1344, "frames": 124, "fps": 24,
                         "latent_w": 48, "latent_h": 84, "latent_t": 37,
                         "audio_length": 207},
            "steps": 6, "seed": 481, "cfg": 1.0,
            "video_shift": 12.0, "audio_shift": 3.0, "scheduler": "simple",
            "source_contracts": {
                "source_sha256": {"prepare_job": "new-code", "capture": "same"},
                "runtime_asset_stats": {"time_grid": {
                    "path": "/grid", "bytes": 10, "inode": 2, "mtime_ns": 3,
                    "sha256": "grid-sha"}},
            },
        }
        old = json.loads(json.dumps(current))
        old.pop("references")
        old.pop("latent_w")
        old.pop("latent_h")
        old["source_contracts"]["source_sha256"]["prepare_job"] = "old-metadata-code"
        old["source_contracts"]["runtime_asset_stats"]["time_grid"].pop("sha256")
        self.assertTrue(prepare_job._metadata_resume_identity_matches(old, current))
        old["seed"] = 482
        self.assertFalse(prepare_job._metadata_resume_identity_matches(old, current))

    def test_result_serializer_accepts_real_ref_latent_row_path_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            bundle = job / "bundle"
            (bundle / "refiner").mkdir(parents=True)
            job.mkdir(exist_ok=True)
            selected = profile("larry-ref544")
            source, source_sha = source_asset(job, "source.png", b"source image")
            resized, resized_sha = source_asset(job, "resized.png", b"resized image")
            request = request_for("larry-ref544", refs=[str(source)],
                                  reference_assets=[{"role": "portrait", "sha256": source_sha}])
            values = prepare_job.validate_request(request, selected, job)
            latent = bundle / "ref-latent-00.f32"
            latent.write_bytes(bytes(24 * 2 * 2 * 4))
            latent_sha = prepare_job.sha256_file(latent)
            (bundle / "ref-latents.json").write_text(json.dumps({"references": [{
                "file": latent.name, "shape": [2, 2, 1, 24, 1],
                "channels": 24, "latent_w": 2, "latent_h": 2,
                "order": 0, "role": "portrait", "source_image": str(source),
                "source_sha256": source_sha, "resized_image": str(resized),
                "resized_sha256": resized_sha, "sha256": latent_sha,
            }]}))
            (bundle / "effective-prompt.txt").write_text("custom prompt\n")
            (bundle / "sampler-manifest.json").write_text("{}\n")
            (bundle / "context.bin").write_bytes(bytes(4))
            (bundle / "text_tags.bin").write_bytes(bytes(4))
            (bundle / "refiner/refined_context.f32").write_bytes(bytes(4))
            raw_manifest = job / "raw.json"
            raw_manifest.write_text("{}\n")
            identity = {"profile": "larry-ref544"}
            request_identity = {"profile_id": "larry-ref544", "frames": 124,
                                "steps": 6, "seed": values["seed"]}
            refiner = {
                "manifest": bundle / "refiner/manifest.json", "manifest_sha256": "refiner",
                "runner_manifest": bundle / "refiner/runner-manifest.json",
                "runner_manifest_sha256": "runner", "context": bundle / "refiner/refined_context.f32",
                "context_sha256": "context",
            }
            result = prepare_job._build_result(
                job, bundle, values, {"manifest_path": raw_manifest, "tokens": 1},
                identity, "condition-fingerprint", request_identity, "request-fingerprint",
                refiner, False)
            self.assertEqual(result["references"][0]["source_path"], str(source))
            self.assertEqual(result["references"][0]["resized_path"], str(resized))
            self.assertEqual(result["references"][0]["latent_sha256"], latent_sha)

    def test_cpu_capture_validation_accepts_243_frames_and_request_steps(self):
        values = {"width": 544, "height": 960, "frames": 243, "fps": 24,
                  "steps": 4, "seed": 7, "latent_w": 34, "latent_h": 60,
                  "latent_t": 72, "audio_length": 405}
        capture = {**values, "video_channels": 24, "audio_channels": 32,
                   "sigma0": 1.0, "model_forward": False, "vae_forward": False,
                   "packed_shape": [34, 60, 72, 25, 1]}
        prepare_job._validate_capture(capture, values)
        with self.assertRaisesRegex(ValueError, "geometry/NFE/audio"):
            prepare_job._validate_capture({**capture, "steps": 6}, values)

    def test_capture_command_uses_request_frames_steps_and_passes_no_image_placeholder(self):
        values = {"width": 544, "height": 960, "frames": 243, "fps": 24,
                  "steps": 8, "seed": 91, "video_shift": 12.0, "audio_shift": 3.0}
        raw = {"condition": Path("condition.f32"), "tags": Path("tags.i32"),
               "token_ids": Path("ids.i32"), "positions": Path("positions.i32")}
        command = prepare_job._capture_command(
            {"capture_binary": "/capture"}, Path("job"), Path("job/bundle"), raw, values)
        self.assertIn("--frames=243", command)
        self.assertIn("--steps=8", command)
        self.assertFalse(any("--image" in item for item in command))

    def test_bundle_assembly_preserves_all_real_capture_sidecars(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            root, job = work / "runtime", work / "job"
            root.mkdir()
            job.mkdir()
            selected = profile("larry-t2v544")
            request = request_for("larry-t2v544", seed=17)
            values = prepare_job.validate_request(request, selected, job)
            prompt = b"Any custom T2V prompt.\n"
            (job / "prompt.txt").write_bytes(prompt)
            prompt_sha = hashlib.sha256(prompt).hexdigest()
            assets_map = json.loads((SERVICE_ROOT / "config/assets.json").read_text())
            base = assets_map[selected["assets"]["base"]]
            lora = assets_map[selected["assets"]["lora"]]
            identity, condition_fp, request_identity, request_fp = (
                prepare_job.make_condition_identity(values, selected, base, lora,
                                                   prompt_sha, {"test": "capture-sidecars"}))
            bundle = job / "bundle"
            bundle.mkdir()
            tokens = 1
            raw = work / "raw"
            raw.mkdir()
            source_files = {}
            for name, payload in (
                    ("context.bin", bytes(5120 * 4)),
                    ("text_tags.bin", bytes(4)),
                    ("encoder_token_ids.i32", bytes(4)),
                    ("encoder_qwen_positions.i32", bytes(16))):
                source = raw / name
                source.write_bytes(payload)
                source_files[name] = source
                (bundle / name).write_bytes(payload)
            (bundle / "effective-prompt.txt").write_bytes(prompt)
            capture_bytes = (25 * values["latent_w"] * values["latent_h"]
                             * values["latent_t"] * 4)
            for name in ("packed_input.bin", "model_input.bin"):
                (bundle / name).write_bytes(bytes(capture_bytes))
            (bundle / "timestep.bin").write_bytes(bytes(4))
            actual_metadata = {
                "context": {"dtype": "float32", "shape": [5120, tokens],
                            "bytes": 5120 * 4},
                "text_tags": {"dtype": "int32", "shape": [tokens], "bytes": 4},
                "packed_input": {"dtype": "float32",
                                 "shape": [values["latent_w"], values["latent_h"],
                                           values["latent_t"], 25, 1],
                                 "bytes": capture_bytes},
                "model_input": {"dtype": "float32",
                                "shape": [values["latent_w"], values["latent_h"],
                                          values["latent_t"], 25, 1],
                                "bytes": capture_bytes},
                "timestep": {"dtype": "float32", "shape": [1], "bytes": 4},
            }
            sidecar_hashes = {}
            for name, metadata in actual_metadata.items():
                sidecar = bundle / f"{name}.json"
                sidecar.write_text(json.dumps(metadata) + "\n")
                sidecar_hashes[sidecar.name] = prepare_job.sha256_file(sidecar)
            native = {
                **{key: values[key] for key in (
                    "width", "height", "frames", "fps", "steps", "seed",
                    "latent_w", "latent_h", "latent_t", "audio_length")},
                "video_channels": 24, "audio_channels": 32, "sigma0": 1.0,
                "model_forward": False, "vae_forward": False,
                "packed_shape": [values["latent_w"], values["latent_h"],
                                 values["latent_t"], 25, 1],
            }
            (bundle / "sampler-manifest.json").write_text(json.dumps(native))
            raw_manifest = raw / "raw-clip.json"
            raw_manifest.write_text(json.dumps({"schema": "raw-test"}))
            raw_inputs = {
                "tokens": tokens, "condition": source_files["context.bin"],
                "tags": source_files["text_tags.bin"],
                "token_ids": source_files["encoder_token_ids.i32"],
                "positions": source_files["encoder_qwen_positions.i32"],
                "manifest_path": raw_manifest, "images": [],
            }
            encoder = {
                "family": "Qwen3-VL-4B tap24 + ClipProj v3.1 MLP",
                "text_gguf": "/models/text.gguf", "vision_gguf": "/models/vision.gguf",
                "mlp_head": "/models/mlp.safetensors", "mlp_head_sha256": "head-sha",
                "tap_layer": 24,
            }
            runtime_assets = {"base": base, "lora": lora,
                              "adapter": Path(lora["path"]),
                              "video_vae_path": "/models/video-vae.safetensors",
                              "encoder": encoder}
            prepare_job._write_bundle_inputs(
                root, job, bundle, values, selected, runtime_assets, prompt_sha,
                identity, condition_fp, request_identity, request_fp,
                {"test": "capture-sidecars"}, raw_inputs, native)
            for sidecar, expected_sha in sidecar_hashes.items():
                self.assertEqual(prepare_job.sha256_file(bundle / sidecar), expected_sha)
            self.assertEqual(json.loads((bundle / "context.json").read_text())["shape"],
                             [5120, tokens])
            self.assertTrue((bundle / "prepared-context.json").is_file())
            self.assertTrue((bundle / "prepared-text-tags.json").is_file())
            self.assertTrue((bundle / "prepared-packed-input.json").is_file())

    def test_raw_reference_png_hash_and_rgb_f32_hash_are_validated_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            source, source_sha = source_asset(job, "source.png", b"source image bytes")
            prompt = b"custom prompt\n"
            (job / "prompt.txt").write_bytes(prompt)
            prompt_sha = hashlib.sha256(prompt).hexdigest()
            request = request_for(
                "larry-ref544", refs=[str(source)],
                reference_assets=[{"role": "input", "sha256": source_sha}])
            values = prepare_job.validate_request(request, profile("larry-ref544"), job)

            raw_root = job / "raw-condition"
            (raw_root / "tap").mkdir(parents=True)
            (raw_root / "clip").mkdir()
            (raw_root / "references").mkdir()
            image = raw_root / "references/ref-00.png"
            image.write_bytes(b"PNG bytes and F32 bytes intentionally differ")
            image_sha = prepare_job.sha256_file(image)
            pixel_prefix = image.with_suffix("")
            pixels = Path(str(pixel_prefix) + ".f32")
            pixels.write_bytes(b"\x00\x00\x80?\x00\x00\x00@")
            pixels_sha = prepare_job.sha256_file(pixels)
            self.assertNotEqual(image_sha, pixels_sha)
            (Path(str(pixel_prefix) + ".json")).write_text(json.dumps({
                "image_sha256": image_sha, "output_sha256": pixels_sha,
            }))
            sidecar = image.with_name(image.name + ".json")
            sidecar.write_text(json.dumps({"output_sha256": image_sha,
                                            "resized_size": [32, 32]}))

            condition = raw_root / "clip/fa-0-condition.f32"
            tags = raw_root / "clip/fa-0-tags.i32"
            token_ids = raw_root / "tap/fa-0-token-ids.i32"
            positions = raw_root / "tap/fa-0-qwen-positions.i32"
            condition.write_bytes(bytes(5120 * 4))
            tags.write_bytes((1).to_bytes(4, "little", signed=True))
            token_ids.write_bytes(bytes(4))
            positions.write_bytes(bytes(16))
            raw_manifest = {
                "prompt_sha256": prompt_sha,
                "source_reference_sha256s": [source_sha],
                "reference_sha256s": [image_sha],
                "reference_pixel_sha256s": [pixels_sha],
                "token_count": 1,
                "condition_f32": {"path": str(condition), "shape": [1, 5120],
                                  "sha256": prepare_job.sha256_file(condition)},
                "token_tags_i32": {"path": str(tags), "shape": [1],
                                   "sha256": prepare_job.sha256_file(tags)},
            }
            manifest_path = raw_root / "raw-clip.json"
            manifest_path.write_text(json.dumps(raw_manifest))
            result_path = job / "condition-raw-result.json"
            result_path.write_text(json.dumps({
                "raw_clip_manifest": str(manifest_path),
                "images": [str(image)], "reference_sha256s": [image_sha],
            }))

            loaded = prepare_job._load_raw_condition(job, result_path, values, prompt_sha)
            self.assertEqual(loaded["images"][0]["resized_sha256"], image_sha)
            self.assertEqual(loaded["images"][0]["image_f32_sha256"], pixels_sha)
            (Path(str(pixel_prefix) + ".json")).write_text(json.dumps({
                "image_sha256": image_sha, "output_sha256": "wrong-f32-hash",
            }))
            with self.assertRaisesRegex(ValueError, "resized VAE pixel input"):
                prepare_job._load_raw_condition(job, result_path, values, prompt_sha)

    def test_pinned_cpu_capture_source_has_dynamic_frames_nfe_and_audio_contract(self):
        capture_root = SERVICE_ROOT / "dependencies/h3-fleet-20261102/conditioning"
        source = capture_root / "vendor/sampler_input_ref2v_cpu.cpp"
        receipt = json.loads((capture_root / "receipt/capture-build-nfe-v2.json").read_text())
        source_text = source.read_text()
        self.assertIn("steps >= 2 && steps <= 32", source_text)
        self.assertIn("frames > 5", source_text)
        self.assertIn("latent_t = ((frames - 5) / 17) * 5 + 2", source_text)
        self.assertIn("frames) * 40.0 / fps", source_text)
        self.assertEqual(receipt["status"], "CPU_BUILD_PASS_NOT_GPU_VALIDATED")
        self.assertEqual(receipt["source_sha256"], prepare_job.sha256_file(source))

    def test_worker_identity_handshake_accepts_all_four_prepared_profile_shapes(self):
        assets_map = json.loads((SERVICE_ROOT / "config/assets.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary)
            source, digest = source_asset(job, "shared-ref.bin", b"same bytes")
            for profile_id in ("larry-ref544", "larry-ref768",
                               "larry-t2v544", "larry-t2v768"):
                selected = profile(profile_id)
                refs = [str(source)] if selected["mode"] == "reference-video" else []
                metadata = ([{"role": "source", "sha256": digest}]
                            if refs else [])
                request = request_for(profile_id, refs=refs, reference_assets=metadata)
                values = prepare_job.validate_request(request, selected, job)
                base = assets_map[selected["assets"]["base"]]
                lora = assets_map[selected["assets"]["lora"]]
                identity, _condition_fp, request_identity, request_fp = (
                    prepare_job.make_condition_identity(
                        values, selected, base, lora, "custom-prompt-sha",
                        {"source_sha256": {"prepare_job": "test"}}))
                expected_refs = [{"order": row["order"], "role": row["role"],
                                  "source_sha256": row["source_sha256"]}
                                 for row in values["references"]]
                bundle = job / f"{profile_id}-bundle"
                bundle.mkdir()
                (bundle / "ref-latents.json").write_text(json.dumps({"references": [
                    {"order": row["order"], "role": row["role"],
                     "source_sha256": row["source_sha256"]}
                    for row in values["references"]]}))
                runtime_profile = {
                    "id": profile_id, "profile": profile_id,
                    "base_sha256": base["sha256"],
                    "base": {"family": base["family"], "sha256": base["sha256"]},
                    "base_family": base["family"], "lora_sha256": lora["sha256"],
                    "request_mode": selected["mode"],
                }
                geometry = {key: values[key] for key in (
                    "width", "height", "frames", "fps", "latent_w", "latent_h",
                    "latent_t", "audio_length")}
                geometry["seed"] = values["seed"]
                worker_contracts._validate_request_identity(
                    {"request_identity": request_identity,
                     "request_fingerprint": request_fp},
                    runtime_profile, geometry, values["steps"], "custom-prompt-sha",
                    bundle, task=values["task"],
                    conditioning=values["conditioning_mode"])
                self.assertEqual(request_identity["references"], expected_refs)
                self.assertEqual(identity["ordered"], [row["source_sha256"]
                                                       for row in values["references"]])

    def test_verified_complete_cache_rebinds_for_a_new_job_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "runtime"
            job_one = Path(temporary) / "job-one"
            job_two = Path(temporary) / "job-two"
            root.mkdir()
            job_one.mkdir()
            job_two.mkdir()
            selected = profile("larry-t2v544")
            values = prepare_job.validate_request(
                request_for("larry-t2v544", seed=33), selected, job_one)
            assets_map = json.loads((SERVICE_ROOT / "config/assets.json").read_text())
            base = assets_map[selected["assets"]["base"]]
            lora = assets_map[selected["assets"]["lora"]]
            identity, condition_fp, request_identity, request_fp = (
                prepare_job.make_condition_identity(
                    values, selected, base, lora, "prompt-hash",
                    {"test_source": "unchanged"}))
            bundle = job_one / "bundle"
            bundle.mkdir()
            (bundle / "refiner").mkdir()
            (bundle / "effective-prompt.txt").write_text("custom prompt\n")
            (bundle / "condition-identity.json").write_text(json.dumps(identity))
            (bundle / "ref-latents.json").write_text(json.dumps({"references": []}))
            (bundle / "raw-condition-manifest.json").write_text(json.dumps({"test": True}))
            tokens = 1
            (bundle / "context.bin").write_bytes(bytes(prepare_job.CONDITION_WIDTH * 4))
            (bundle / "text_tags.bin").write_bytes(bytes(4))
            (bundle / "encoder_token_ids.i32").write_bytes(bytes(4))
            (bundle / "encoder_qwen_positions.i32").write_bytes(bytes(16))
            packed_bytes = (25 * values["latent_w"] * values["latent_h"]
                            * values["latent_t"] * 4)
            (bundle / "packed_input.bin").write_bytes(bytes(packed_bytes))
            (bundle / "model_input.bin").write_bytes(bytes(packed_bytes))
            (bundle / "timestep.bin").write_bytes(bytes(4))
            capture_sidecar_meta = {
                "context": {"dtype": "float32", "shape": [5120, tokens],
                            "bytes": tokens * 5120 * 4},
                "text_tags": {"dtype": "int32", "shape": [tokens], "bytes": tokens * 4},
                "packed_input": {"dtype": "float32",
                                 "shape": [values["latent_w"], values["latent_h"],
                                           values["latent_t"], 25, 1],
                                 "bytes": packed_bytes},
                "model_input": {"dtype": "float32",
                                "shape": [values["latent_w"], values["latent_h"],
                                          values["latent_t"], 25, 1],
                                "bytes": packed_bytes},
                "timestep": {"dtype": "float32", "shape": [1], "bytes": 4},
            }
            for name, metadata in capture_sidecar_meta.items():
                (bundle / f"{name}.json").write_text(json.dumps(metadata))

            native_capture = {
                **{key: values[key] for key in (
                    "width", "height", "frames", "fps", "steps", "seed",
                    "latent_w", "latent_h", "latent_t", "audio_length")},
                "video_channels": 24, "audio_channels": 32, "sigma0": 1.0,
                "model_forward": False, "vae_forward": False,
                "packed_shape": [values["latent_w"], values["latent_h"],
                                 values["latent_t"], 25, 1],
            }
            (bundle / "sampler-cpu-capture-native-manifest.json").write_text(
                json.dumps(native_capture))
            capture = {**native_capture,
                       "native_capture_manifest_sha256": prepare_job.sha256_file(
                           bundle / "sampler-cpu-capture-native-manifest.json"),
                       "capture_sidecars": {
                           name: prepare_job._validate_capture_sidecar(
                               bundle, name, dtype=metadata["dtype"],
                               shape=metadata["shape"], expected_bytes=metadata["bytes"])
                           for name, metadata in capture_sidecar_meta.items()}}
            (bundle / "sampler-cpu-capture-manifest.json").write_text(json.dumps(capture))

            refined_path = bundle / "refiner/refined_context.f32"
            refined_path.write_bytes(bytes(tokens * prepare_job.REFINER_WIDTH * 4))
            runner_manifest = bundle / "refiner/runner-manifest.json"
            runner_manifest.write_text(json.dumps({"finite": True}))
            refined_sha = prepare_job.sha256_file(refined_path)
            refiner = {
                "finite": True, "profile_id": values["profile_id"],
                "identity": identity, "condition_identity": identity,
                "condition_fingerprint": condition_fp,
                "request_identity": request_identity,
                "request_fingerprint": request_fp,
                "runner_manifest": str(runner_manifest),
                "runner_manifest_sha256": prepare_job.sha256_file(runner_manifest),
                "input_condition": {"path": str(bundle / "context.bin")},
                "weights": {"family": "Ref2V", "dit_sha256": base["sha256"],
                            "adapter_sha256": lora["sha256"], "effective_scale": 1.0},
                "output_sha256": refined_sha,
                "output": {"path": str(refined_path), "shape": [tokens, 5376],
                           "sha256": refined_sha},
            }
            refiner_path = bundle / "refiner/manifest.json"
            refiner_path.write_text(json.dumps(refiner))
            refiner_sha = prepare_job.sha256_file(refiner_path)
            sampler = {
                "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
                "profile_id": values["profile_id"], "task": "T2V",
                "task_family": "Ref2VA", "base_family": "FL2VA",
                "conditioning_mode": "text_only", "request_id": "job-one",
                "identity": identity, "condition_identity": identity,
                "condition_fingerprint": condition_fp,
                "request_identity": request_identity,
                "request_fingerprint": request_fp,
                "source_contracts": request_identity["source_contracts"],
                "condition_identity_file": str(bundle / "condition-identity.json"),
                "prompt": {"path": str(bundle / "effective-prompt.txt"),
                           "sha256": "prompt-hash"},
                "geometry": {key: values[key] for key in (
                    "width", "height", "frames", "fps", "latent_w", "latent_h",
                    "latent_t", "audio_length")},
                "seed": values["seed"], "audio_length": values["audio_length"],
                "text_token_count": tokens,
                "video_channels": 24, "audio_channels": 32,
                "base_model": {"sha256": base["sha256"]},
                "lora": {"sha256": lora["sha256"], "scale": 1.0},
                "reference_count": 0,
                "capture": {"source": str(bundle / "sampler-cpu-capture-manifest.json")},
                "source": {"raw_condition_manifest": str(bundle / "raw-condition-manifest.json"),
                           "raw_condition_manifest_sha256": prepare_job.sha256_file(
                               bundle / "raw-condition-manifest.json")},
                "refiner_manifest_sha256": refiner_sha,
            }
            (bundle / "sampler-manifest.json").write_text(json.dumps(sampler))
            prep = {"request_id": "job-one", "file_records": {
                "refiner/manifest.json": {"bytes": refiner_path.stat().st_size,
                                           "sha256": refiner_sha},
                "refiner/runner-manifest.json": {
                    "bytes": runner_manifest.stat().st_size,
                    "sha256": prepare_job.sha256_file(runner_manifest)},
                "refiner/refined_context.f32": {
                    "bytes": refined_path.stat().st_size, "sha256": refined_sha},
            }}
            (bundle / "input-preparation.json").write_text(json.dumps(prep))

            cache = prepare_job._publish_complete_cache(
                root, bundle, identity, condition_fp, request_identity, request_fp)
            with patch.object(prepare_job, "sha256_with_identity",
                              wraps=prepare_job.sha256_with_identity) as checks:
                cached = prepare_job._verify_complete_cache(
                    cache, values, request_identity, request_fp, identity, condition_fp,
                    {"base": base, "lora": lora})
            checked_paths = [call.args[0] for call in checks.call_args_list]
            self.assertEqual(len(checked_paths), len(set(checked_paths)))
            self.assertEqual(set(checked_paths), {p for p in cached.rglob("*") if p.is_file()})
            copied = job_two / "bundle"
            prepare_job._copy_cached_bundle(
                cached, copied, job_two, values, identity, request_identity, request_fp)
            copied_sampler = json.loads((copied / "sampler-manifest.json").read_text())
            copied_refiner = json.loads((copied / "refiner/manifest.json").read_text())
            self.assertEqual(copied_sampler["request_id"], "job-two")
            self.assertEqual(copied_sampler["source"]["raw_condition_manifest"],
                             str(copied / "raw-condition-manifest.json"))
            self.assertEqual(copied_refiner["request_fingerprint"], request_fp)
            self.assertEqual(copied_sampler["refiner_manifest_sha256"],
                             prepare_job.sha256_file(copied / "refiner/manifest.json"))


if __name__ == "__main__":
    unittest.main()

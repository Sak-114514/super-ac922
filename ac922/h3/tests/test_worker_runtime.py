"""CPU regression coverage for the unified resident worker contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from service.worker_runtime.bindings import install_input_sequence_adapter, request_shape
from service.worker_runtime.contracts import (
    ContractError,
    load_profile_catalog,
    temporal_shape,
    validate_geometry,
    validate_job,
    validate_profile_capabilities,
)
from service.worker_runtime.provenance import source_tree_sha256
from service.worker_runtime.provenance import verify_asset_receipts
from service import prepare_job


SERVICE_ROOT = Path(__file__).resolve().parents[1]
Q4_MAP = Path("/not-read-by-cpu-tests/q4-map.json")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _make_bundle(root: Path, profile: dict, *, width: int, height: int,
                 frames: int, steps: int, seed: int, refs: int = 0) -> dict:
    bundle = root / "bundle"
    bundle.mkdir(parents=True)
    latent_t, audio_length = temporal_shape(frames, 24, profile_id=profile["profile"])
    geometry = {"width": width, "height": height, "frames": frames, "fps": 24,
                "latent_w": width // 16, "latent_h": height // 16,
                "latent_t": latent_t, "audio_length": audio_length}
    prompt_path = bundle / "effective-prompt.txt"
    prompt_path.write_text("a moving subject in soft light", encoding="utf-8")
    prompt_sha = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    reference_entries = []
    request_references = []
    for index in range(refs):
        (bundle / f"ref-{index}.f32").write_bytes(b"\0\0\0\0")
        ref_sha = _sha(f"reference-{index}")
        entry = {"file": f"ref-{index}.f32", "order": index,
                 "role": f"reference_{index + 1}", "source_sha256": ref_sha,
                 "latent_h": 2, "latent_w": 2, "channels": 24,
                 "source_image": f"reference-{index}.png"}
        reference_entries.append(entry)
        request_references.append({"order": index, "role": entry["role"],
                                   "source_sha256": ref_sha})
    _write_json(bundle / "ref-latents.json", {"references": reference_entries})
    (bundle / "refiner" / "refined_context.f32").parent.mkdir(parents=True)
    (bundle / "refiner" / "refined_context.f32").write_bytes(b"context")
    _write_json(bundle / "refiner" / "manifest.json", {"finite": True})
    _write_json(bundle / "sampler-cpu-capture-manifest.json", {
        "seed": seed, "width": width, "height": height, "frames": frames, "fps": 24,
        "latent_w": geometry["latent_w"], "latent_h": geometry["latent_h"],
        "latent_t": latent_t,
        "steps": steps, "sigma0": 1.0, "model_forward": False,
        "vae_forward": False, "video_channels": 24, "audio_channels": 32,
        "audio_length": audio_length, "audio_model_scale_override": 1.0,
    })
    padded_values = 25 * geometry["latent_w"] * geometry["latent_h"] * latent_t
    (bundle / "packed_input.bin").write_bytes(b"\0" * (padded_values * 4))
    task = profile["task"]
    conditioning = "text_only" if task == "T2V" else "reference_images"
    base_family = "FL2VA" if profile["base_family"] == "fl2va" else "Ref2VA"
    identity = {
        "schema": "h3-full-request-identity-v1",
        "mode": profile["request_mode"],
        "profile_id": profile["profile"],
        "task": task,
        "conditioning_mode": conditioning,
        "task_family": "Ref2VA",
        "base_family": base_family,
        "base_sha256": profile["base_sha256"],
        "lora_sha256": profile["lora_sha256"],
        "lora_strength": 1.0,
        "prompt_sha256": prompt_sha,
        "ordered_references": request_references,
        "references": request_references,
        **geometry,
        "steps": steps,
        "seed": seed,
        "cfg": 1.0,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "scheduler": "simple",
        "source_contracts": {},
    }
    identity["geometry"] = dict(geometry)
    sampler = {
        "schema": "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1",
        "profile_id": profile["profile"], "task_family": "Ref2VA",
        "task": task, "conditioning_mode": conditioning,
        "geometry": geometry, "seed": seed,
        "base_model": {"branch": base_family, "sha256": profile["base_sha256"]},
        "lora": {"sha256": profile["lora_sha256"], "scale": 1.0},
        "sampling": {"nfe": steps, "scheduler": "simple",
                     "video_shift": 12.0, "audio_shift": 3.0},
        "capture": {"sigma0": 1.0, "model_forward": False,
                    "vae_forward": False, "video_channels": 24,
                    "audio_channels": 32, "audio_length": audio_length,
                    "audio_model_scale_override": 1.0},
        "audio_length": audio_length,
        "audio_model_scale_override": 1.0,
        "reference_count": refs,
        "prompt": {"sha256": prompt_sha},
        "request_identity": identity,
        "request_fingerprint": hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    _write_json(bundle / "sampler-manifest.json", sampler)
    return {"bundle": bundle, "geometry": geometry, "sampler": sampler}


class WorkerRuntimeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_profile_catalog(
            SERVICE_ROOT,
            profile_ids=("larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768"),
            q4_map=Q4_MAP,
        )

    def test_capabilities_reject_wrong_base_family(self):
        ref_profiles = {"larry-ref768": self.catalog["larry-ref768"]}
        with self.assertRaises(ContractError):
            validate_profile_capabilities(ref_profiles, base_family="fl2va")
        t2v_profiles = {"larry-t2v768": self.catalog["larry-t2v768"]}
        with self.assertRaises(ContractError):
            validate_profile_capabilities(t2v_profiles, base_family="ref2va")

    def test_temporal_contract_accepts_544p_124_and_243_and_fixes_768p(self):
        self.assertEqual(temporal_shape(124, 24, profile_id="larry-ref544"), (37, 207))
        self.assertEqual(temporal_shape(243, 24, profile_id="larry-ref544"), (72, 405))
        self.assertEqual(temporal_shape(243, 24, profile_id="larry-t2v544"), (72, 405))
        self.assertEqual(temporal_shape(124, 24, profile_id="larry-ref768"), (37, 207))
        with self.assertRaises(ContractError):
            temporal_shape(141, 24, profile_id="larry-ref768")
        with self.assertRaises(ContractError):
            temporal_shape(242, 24, profile_id="larry-ref544")

    def test_canvas_accepts_landscape_and_portrait_without_profile_orientation_binding(self):
        ref544 = self.catalog["larry-ref544"]
        landscape = validate_geometry(ref544, width=960, height=544,
                                      frames=124, fps=24, seed=701)
        portrait = validate_geometry(ref544, width=544, height=960,
                                     frames=124, fps=24, seed=902)
        self.assertEqual((landscape["width"], landscape["height"]), (960, 544))
        self.assertEqual((portrait["width"], portrait["height"]), (544, 960))

    def test_t2v_243f_uses_actual_capture_audio_and_preserves_seed_steps(self):
        profile = self.catalog["larry-t2v544"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = _make_bundle(root, profile, width=544, height=960,
                                   frames=243, steps=8, seed=881240, refs=0)
            envelope = {
                "task_id": "t2v-243f",
                "profile": "larry-t2v544",
                "bundle": str(fixture["bundle"]),
                "output_dir": str(root / "sampling"),
                "width": 544, "height": 960, "frames": 243, "fps": 24,
                "seed": 881240,
                "params": {"steps": 8, "chunk_tokens": 1024},
            }
            request = validate_job(envelope, profile,
                                   allowed_profiles={profile["profile"]: profile},
                                   loaded_family="fl2va",
                                   loaded_base_sha256=profile["base_sha256"])
            self.assertEqual(request.audio_length, 405)
            self.assertEqual(request.latent_t, 72)
            self.assertEqual(request.seed, 881240)
            self.assertEqual(request.steps, 8)
            self.assertEqual(request.reference_count, 0)

    def test_ref2v_544_243f_accepts_four_steps_and_ordered_reference_positions(self):
        profile = self.catalog["larry-ref544"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = _make_bundle(root, profile, width=960, height=544,
                                   frames=243, steps=4, seed=119, refs=2)
            envelope = {
                "task_id": "ref-243f",
                "profile_id": profile["profile"],
                "bundle": str(fixture["bundle"]),
                "output_dir": str(root / "sampling"),
                "width": 960, "height": 544, "frames": 243, "fps": 24,
                "seed": 119,
                "params": {"steps": 4, "chunk_tokens": 1024},
            }
            request = validate_job(envelope, profile,
                                   allowed_profiles={profile["profile"]: profile},
                                   loaded_family="ref2va",
                                   loaded_base_sha256=profile["base_sha256"])
            self.assertEqual(request.reference_count, 2)
            self.assertEqual(request.steps, 4)
            self.assertEqual(request.audio_length, 405)

    def test_t2v_and_ref_768_profiles_accept_portrait_geometry(self):
        cases = (
            (self.catalog["larry-t2v768"], "fl2va", 0),
            (self.catalog["larry-ref768"], "ref2va", 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for profile, family, refs in cases:
                fixture_root = root / profile["profile"]
                fixture = _make_bundle(fixture_root, profile, width=768, height=1344,
                                       frames=124, steps=6, seed=701, refs=refs)
                envelope = {
                    "task_id": f"portrait-{profile['profile']}",
                    "profile": profile["profile"], "bundle": str(fixture["bundle"]),
                    "output_dir": str(fixture_root / "sampling"),
                    "width": 768, "height": 1344, "frames": 124, "fps": 24,
                    "seed": 701, "params": {"steps": 6, "chunk_tokens": 1024},
                }
                with self.subTest(profile=profile["profile"]):
                    request = validate_job(
                        envelope, profile,
                        allowed_profiles={profile["profile"]: profile},
                        loaded_family=family, loaded_base_sha256=profile["base_sha256"])
                    self.assertEqual((request.width, request.height), (768, 1344))
                    self.assertEqual(request.reference_count, refs)
                    self.assertEqual(request.audio_length, 207)

    def test_t2v_rejects_nonempty_references_and_ref_profile_rejects_empty(self):
        t2v = self.catalog["larry-t2v544"]
        ref = self.catalog["larry-ref544"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            t2v_fixture = _make_bundle(root / "t2v", t2v, width=544, height=960,
                                       frames=124, steps=6, seed=2, refs=1)
            ref_fixture = _make_bundle(root / "ref", ref, width=544, height=960,
                                       frames=124, steps=6, seed=3, refs=0)
            cases = (
                (t2v_fixture, t2v, "fl2va"),
                (ref_fixture, ref, "ref2va"),
            )
            for fixture, profile, family in cases:
                envelope = {
                    "task_id": "bad-refs", "profile": profile["profile"],
                    "bundle": str(fixture["bundle"]),
                    "output_dir": str(root / f"{profile['profile']}-out"),
                    "width": fixture["geometry"]["width"],
                    "height": fixture["geometry"]["height"],
                    "frames": fixture["geometry"]["frames"], "fps": 24,
                    "seed": fixture["sampler"]["seed"],
                    "params": {"steps": 6, "chunk_tokens": 1024},
                }
                with self.subTest(profile=profile["profile"]), self.assertRaises(ContractError):
                    validate_job(envelope, profile,
                                 allowed_profiles={profile["profile"]: profile},
                                 loaded_family=family,
                                 loaded_base_sha256=profile["base_sha256"])

    def test_request_rejects_wrong_family_mismatched_audio_and_non_author_steps(self):
        profile = self.catalog["larry-t2v544"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = _make_bundle(root, profile, width=544, height=960,
                                   frames=124, steps=6, seed=70, refs=0)
            envelope = {
                "task_id": "mismatch", "profile": profile["profile"],
                "bundle": str(fixture["bundle"]), "output_dir": str(root / "sampling"),
                "width": 544, "height": 960, "frames": 124, "fps": 24,
                "seed": 70, "params": {"steps": 6, "chunk_tokens": 1024},
            }
            with self.assertRaises(ContractError):
                validate_job(envelope, profile,
                             allowed_profiles={profile["profile"]: profile},
                             loaded_family="ref2va")
            with self.assertRaises(ContractError):
                validate_job(envelope, profile,
                             allowed_profiles={profile["profile"]: profile},
                             loaded_family="fl2va",
                             loaded_base_sha256="0" * 64)
            bad_audio = json.loads((fixture["bundle"] / "sampler-cpu-capture-manifest.json").read_text())
            bad_audio["audio_length"] = 206
            _write_json(fixture["bundle"] / "sampler-cpu-capture-manifest.json", bad_audio)
            with self.assertRaises(ContractError):
                validate_job(envelope, profile,
                             allowed_profiles={profile["profile"]: profile},
                             loaded_family="fl2va",
                             loaded_base_sha256=profile["base_sha256"])
            bad_audio["audio_length"] = 207
            bad_audio["steps"] = 5
            _write_json(fixture["bundle"] / "sampler-cpu-capture-manifest.json", bad_audio)
            with self.assertRaises(ContractError):
                validate_job(envelope, profile,
                             allowed_profiles={profile["profile"]: profile},
                             loaded_family="fl2va",
                             loaded_base_sha256=profile["base_sha256"])
            bad_audio["steps"] = 6
            _write_json(fixture["bundle"] / "sampler-cpu-capture-manifest.json", bad_audio)
            envelope["params"]["steps"] = 9
            with self.assertRaises(ContractError):
                validate_job(envelope, profile,
                             allowed_profiles={profile["profile"]: profile},
                             loaded_family="fl2va",
                             loaded_base_sha256=profile["base_sha256"])

    def test_actual_prepare_identity_passes_the_worker_contract(self):
        profile_path = SERVICE_ROOT / "config/profiles/larry-ref544.json"
        profile_raw = json.loads(profile_path.read_text(encoding="utf-8"))
        assets = json.loads((SERVICE_ROOT / "config/assets.json").read_text(encoding="utf-8"))
        base = assets[profile_raw["assets"]["base"]]
        lora = assets[profile_raw["assets"]["lora"]]
        profile = self.catalog["larry-ref544"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "prepared-job"
            job.mkdir()
            reference = job / "reference.png"
            reference.write_bytes(b"cpu fixture reference image")
            reference_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
            prompt = "A calm subject looks toward the camera."
            prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
            normalized = prepare_job.validate_request({
                "profile": "larry-ref544", "mode": "reference-video",
                "width": 960, "height": 544, "frames": 243, "fps": 24,
                "steps": 4, "seed": 90210,
                "requested_duration_seconds": 10.0,
                "effective_duration_seconds": round(243 / 24, 6),
                "refs": [str(reference)],
                "reference_assets": [{"role": "portrait_subject", "sha256": reference_sha}],
            }, profile_raw, job)
            (job / "prompt.txt").write_text(prompt, encoding="utf-8")
            condition_id, condition_fingerprint, request_id, request_fingerprint = (
                prepare_job.make_condition_identity(
                    normalized, profile_raw, base, lora, prompt_sha,
                    source_contracts={"cpu_fixture": "actual prepare_job helpers"},
                )
            )
            fixture = _make_bundle(root, profile, width=960, height=544,
                                   frames=243, steps=4, seed=90210, refs=1)
            bundle = fixture["bundle"]
            (bundle / "effective-prompt.txt").write_text(prompt, encoding="utf-8")
            ref_index = json.loads((bundle / "ref-latents.json").read_text())
            ref_index["references"][0]["role"] = normalized["references"][0]["role"]
            ref_index["references"][0]["source_sha256"] = reference_sha
            ref_index["references"][0]["source_image"] = str(reference)
            _write_json(bundle / "ref-latents.json", ref_index)
            sampler = json.loads((bundle / "sampler-manifest.json").read_text())
            sampler["prompt"]["sha256"] = prompt_sha
            sampler["request_identity"] = request_id
            sampler["request_fingerprint"] = request_fingerprint
            sampler["condition_identity"] = condition_id
            sampler["condition_fingerprint"] = condition_fingerprint
            _write_json(bundle / "sampler-manifest.json", sampler)
            envelope = {
                "task_id": "actual-prepare-fixture",
                "profile_id": "larry-ref544", "bundle": str(bundle),
                "output_dir": str(root / "sampling"),
                "width": normalized["width"], "height": normalized["height"],
                "frames": normalized["frames"], "fps": normalized["fps"],
                "steps": normalized["steps"], "seed": normalized["seed"],
                "params": {"steps": normalized["steps"], "chunk_tokens": 1024},
            }
            parsed = validate_job(envelope, profile,
                                  allowed_profiles={profile["profile"]: profile},
                                  loaded_family="ref2va",
                                  loaded_base_sha256=profile["base_sha256"])
            self.assertEqual(parsed.reference_count, 1)
            self.assertEqual(parsed.frames, 243)
            self.assertEqual(parsed.steps, 4)
            self.assertEqual(parsed.audio_length, 405)
            envelope["params"]["steps"] = 9
            with self.assertRaises(ContractError):
                validate_job(envelope, profile,
                             allowed_profiles={profile["profile"]: profile},
                             loaded_family="fl2va",
                             loaded_base_sha256=profile["base_sha256"])

    def test_source_digest_covers_the_runtime_tree(self):
        first = source_tree_sha256(SERVICE_ROOT)
        second = source_tree_sha256(SERVICE_ROOT)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)

    def test_split_raw_asset_receipts_bind_base_adapter_and_current_inode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "fl2va.gguf"
            adapter = root / "larry.safetensors"
            base.write_bytes(b"accepted base bytes")
            adapter.write_bytes(b"accepted larry adapter bytes")
            base_sha = hashlib.sha256(base.read_bytes()).hexdigest()
            adapter_sha = hashlib.sha256(adapter.read_bytes()).hexdigest()
            base_receipt = root / "base-receipt.json"
            adapter_receipt = root / "larry-receipt.json"
            _write_json(base_receipt, {"files": {"dit": {
                "path": str(base), "bytes": base.stat().st_size,
                "sha256": base_sha, "inode": base.stat().st_ino,
            }}})
            _write_json(adapter_receipt, {"lora": {"header_inspection": {
                "filename": adapter.name, "bytes": adapter.stat().st_size,
                "sha": adapter_sha,
            }}})
            verified = verify_asset_receipts({
                "base": {"path": str(base), "sha256": base_sha},
                "lora": {"path": str(adapter), "sha256": adapter_sha},
            }, [base_receipt, adapter_receipt])
            self.assertEqual(verified["base"]["inode"], base.stat().st_ino)
            self.assertEqual(verified["adapter"]["inode"], adapter.stat().st_ino)
            self.assertEqual(verified["receipt_paths"],
                             [str(base_receipt.resolve()), str(adapter_receipt.resolve())])

    def test_request_shape_binds_capture_audio_and_restores_all_runtime_state(self):
        def build_callbacks():
            audio_values = 32 * 2 * 207

            def model_call():
                return audio_values

            def sample_once():
                return model_call()

            return model_call, sample_once

        model_call, sample_once = build_callbacks()
        probe_namespace = {
            "load_resident": lambda: None,
            "i2v_contract_prod124f": type("Contract", (), {
                "FRAMES": 124, "FPS": 24, "LATENT_T": 37, "AUDIO_LENGTH": 207,
            })(),
        }
        geometry = {"width": 544, "height": 960, "frames": 243, "fps": 24,
                    "latent_w": 34, "latent_h": 60, "latent_t": 72,
                    "audio_length": 405, "video_channels": 24, "audio_channels": 32}
        with request_shape(probe_namespace, {"sample_once": sample_once}, geometry=geometry):
            self.assertEqual(model_call(), 32 * 2 * 405)
            contract = probe_namespace["i2v_contract_prod124f"]
            self.assertEqual((contract.FRAMES, contract.LATENT_T, contract.AUDIO_LENGTH),
                             (243, 72, 405))
        self.assertEqual(model_call(), 32 * 2 * 207)
        contract = probe_namespace["i2v_contract_prod124f"]
        self.assertEqual((contract.FRAMES, contract.LATENT_T, contract.AUDIO_LENGTH),
                         (124, 37, 207))

    def test_input_adapter_updates_runpy_function_globals_and_routes_by_refs(self):
        actual_globals = {"prepare_h3_reference_input": lambda **kwargs: "original"}
        exec("def load_resident():\n    return None\n", actual_globals)
        namespace_copy = {
            "load_resident": actual_globals["load_resident"],
            "prepare_h3_reference_input": actual_globals["prepare_h3_reference_input"],
        }
        calls = []

        def t2v_builder(*args, condition_latents, **kwargs):
            calls.append(("t2v", list(condition_latents)))
            return "t2v"

        def ref_builder(*args, condition_latents, **kwargs):
            calls.append(("ref", list(condition_latents)))
            return "ref"

        install_input_sequence_adapter(namespace_copy, t2v_builder=t2v_builder,
                                       reference_builder=ref_builder)
        live_builder = actual_globals["prepare_h3_reference_input"]
        self.assertEqual(live_builder(condition_latents=[]), "t2v")
        self.assertEqual(live_builder(condition_latents=["latent"]), "ref")
        self.assertEqual(calls, [("t2v", []), ("ref", ["latent"])])


if __name__ == "__main__":
    unittest.main()

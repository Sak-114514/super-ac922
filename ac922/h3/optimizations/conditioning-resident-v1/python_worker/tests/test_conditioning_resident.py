from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import conditioning_resident as worker_mod


def fingerprint(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeSink:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeMLP:
    HEAD_SHA256 = "projector-test-sha"

    def __init__(self) -> None:
        self.load_count = 0
        self.prepare_count = 0

    def load_head(self, path: Path):
        self.load_count += 1
        return types.SimpleNamespace(metadata={"fixture": "cpu-mock"}), {
            "sink_out": FakeSink(np.full((5120,), 11, dtype=np.float32))
        }

    def prepare_torch_head(self, head, device):
        self.prepare_count += 1
        head["_prepared_device"] = str(device)
        return head

    def _sidecars(self, tap_path: Path, _tokens: int):
        prefix = tap_path.name.removesuffix("-tap.f32")
        sidecar = tap_path.with_name(f"{prefix}-tags.i32")
        return prefix, {"tags.i32": sidecar}

    def apply_torch_chunk(self, tap: np.ndarray, head: dict, device: str):
        if head.get("_prepared_device") != str(device):
            self.prepare_torch_head(head, device)
        return np.full((tap.shape[0], 5120), 7, dtype=np.float32)

    @staticmethod
    def _copy_hash(source: Path, target: Path) -> None:
        shutil.copyfile(source, target)

    @staticmethod
    def sha256_file(path: Path) -> str:
        return sha(path)


class FakeFinalizer:
    def __init__(self, expected_base_sha: str) -> None:
        self.expected_base_sha = expected_base_sha
        self.calls = 0

    def finalize_refiner(self, bundle: Path, refined: Path, manifest_path: Path):
        self.calls += 1
        manifest = json.loads(manifest_path.read_text())
        sampler_path = bundle / "sampler-manifest.json"
        sampler = json.loads(sampler_path.read_text())
        self.assert_canonical(manifest, sampler, refined)
        sampler["refiner_manifest_sha256"] = sha(manifest_path)
        sampler_path.write_text(json.dumps(sampler, indent=2, sort_keys=True) + "\n")
        return {"status": "REFINER_ATTACHED", "bundle": str(bundle)}

    def assert_canonical(self, manifest: dict, sampler: dict, refined: Path) -> None:
        self_identity = sampler["condition_identity"]
        assert manifest["condition_identity"] == self_identity
        assert manifest["identity"] == self_identity
        assert manifest["condition_fingerprint"] == sampler["condition_fingerprint"]
        assert manifest["weights"]["dit_sha256"] == self.expected_base_sha
        assert manifest["output_sha256"] == sha(refined)
        assert manifest["output"]["path"] == str(refined)


class FakeTorch:
    def __init__(self) -> None:
        self.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            set_device=lambda _device: None,
            get_device_capability=lambda _device: (7, 0),
            mem_get_info=lambda _device: (4 << 30, 16 << 30),
            synchronize=lambda _device: None,
        )
        self.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)))

    @staticmethod
    def device(value: str) -> str:
        return value

    @staticmethod
    def set_grad_enabled(_enabled: bool) -> None:
        return None


class FakeFamily:
    def __init__(self, profile: worker_mod.ProfileBinding) -> None:
        self.profile = profile
        self.finalizer = FakeFinalizer(profile.base_sha256)
        self.calls = 0

    def refine(self, raw_path: Path, tokens: int):
        raw = np.fromfile(raw_path, dtype="<f4").reshape(tokens, 5120)
        if not np.isfinite(raw).all():
            raise FloatingPointError("test fixture should be finite")
        self.calls += 1
        return np.full((tokens, 5376), 2.5, dtype=np.float32), {
            "forward_ms": 12.5,
            "static_fold_calls": 12,
            "device": {"device_mode": "cpu_mock"},
            "memory": {"execution_mode": "cpu_mock"},
            "q4_folded_projections": {"fixture": {"larry_fold_ops": 6}},
        }


class ConditioningResidentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="conditioning-resident-test-")
        self.root = Path(self.temp.name)
        self.mlp = FakeMLP()
        self.loader_calls: list[worker_mod.ProfileBinding] = []
        self.states: dict[str, FakeFamily] = {}

        def load_family(profile, _settings, _torch, _device, _visible, _extension, _extension_sha256):
            self.loader_calls.append(profile)
            state = FakeFamily(profile)
            self.states[profile.key] = state
            return state

        self.settings = worker_mod.WorkerSettings()
        self.worker = worker_mod.ConditioningResident(
            self.settings, mlp_module=self.mlp, family_loader=load_family, cpu_mock=True)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def make_bundle(self, profile_id: str, *, tokens: int = 2) -> Path:
        profile = self.worker.profile_bindings[profile_id]
        bundle = self.root / f"bundle-{profile_id}"
        bundle.mkdir()
        identity = {
            "profile": profile_id,
            "base_sha256": profile.base_sha256,
            "lora_sha256": worker_mod.LARRY_SHA256,
            "prompt_sha256": "prompt-sha",
            "ordered": [],
            "width": 960,
            "height": 544,
            "seed": 7,
        }
        (bundle / "condition-identity.json").write_text(json.dumps(identity), encoding="utf-8")
        raw = bundle / "context.bin"
        np.full((tokens, 5120), 1234.0, dtype="<f4").tofile(raw)
        tags = bundle / "text_tags.bin"
        np.arange(tokens, dtype="<i4").tofile(tags)
        ids = bundle / "encoder_token_ids.i32"
        np.arange(tokens, dtype="<i4").tofile(ids)
        positions = bundle / "encoder_qwen_positions.i32"
        np.zeros((tokens, 4), dtype="<i4").tofile(positions)
        (bundle / "input-preparation.json").write_text(json.dumps({
            "raw_condition_sha256": sha(raw),
            "file_records": {
                "context.bin": {"sha256": sha(raw)},
                "text_tags.bin": {"sha256": sha(tags)},
            },
        }), encoding="utf-8")
        sampler = {
            "profile_id": profile_id,
            "condition_identity_file": str(bundle / "condition-identity.json"),
            "condition_identity": identity,
            "identity": identity,
            "condition_fingerprint": fingerprint(identity),
            "text_token_count": tokens,
            "text_tags_sha256": sha(tags),
            "context_sha256": sha(raw),
            "base_model": {"sha256": profile.base_sha256},
            "lora": {"sha256": worker_mod.LARRY_SHA256},
        }
        (bundle / "sampler-manifest.json").write_text(json.dumps(sampler), encoding="utf-8")
        return bundle

    def test_profile_bindings_are_family_specific_and_lazy(self) -> None:
        ref = self.worker.profile_bindings["larry-ref544"]
        t2v = self.worker.profile_bindings["larry-t2v544"]
        self.assertEqual(ref.base_sha256, worker_mod.REF2VA_SHA256)
        self.assertEqual(t2v.base_sha256, worker_mod.FL2VA_SHA256)
        self.assertNotEqual(ref.key, t2v.key)
        self.assertNotEqual(ref.gguf, t2v.gguf)
        self.assertNotEqual(ref.q4_map, t2v.q4_map)
        self.assertFalse(self.worker.readiness("larry-ref544")["ready"])
        self.assertFalse(self.worker.readiness("larry-t2v544")["ready"])
        self.assertEqual(self.loader_calls, [])

    def test_server_config_pins_all_profile_family_and_asset_paths(self) -> None:
        config_path = self.root / "worker-config.json"
        config = {
            "service_root": str(self.root / "service"),
            "legacy_root": str(self.root / "legacy"),
            "flash_extension_sha256": "a15c71e254a9875e31658aca9f8fbabe3d2035f47fe8a188c45609f436ad1b4d",
            "warm_profiles": ["larry-ref768", "larry-t2v544"],
            "profiles": {
                "larry-ref544": {"base_family": "Ref2VA", "base_sha256": worker_mod.REF2VA_SHA256,
                                 "gguf": "models/ref2va.gguf", "q4_map": "maps/ref2va.json"},
                "larry-ref768": {"base_family": "Ref2VA", "base_sha256": worker_mod.REF2VA_SHA256,
                                 "gguf": "models/ref2va.gguf", "q4_map": "maps/ref2va.json"},
                "larry-t2v544": {"base_family": "FL2VA", "base_sha256": worker_mod.FL2VA_SHA256,
                                 "gguf": "fasth3/fl2va.gguf", "q4_map": "fasth3/fl2va-map.json"},
                "larry-t2v768": {"base_family": "FL2VA", "base_sha256": worker_mod.FL2VA_SHA256,
                                 "gguf": "fasth3/fl2va.gguf", "q4_map": "fasth3/fl2va-map.json"},
            },
        }
        config_path.write_text(json.dumps(config), encoding="utf-8")
        settings = worker_mod.settings_from_config(config_path)
        self.assertEqual(settings.flash_extension_sha256,
                         "a15c71e254a9875e31658aca9f8fbabe3d2035f47fe8a188c45609f436ad1b4d")
        self.assertEqual(settings.warm_profiles, ("larry-ref768", "larry-t2v544"))
        self.assertEqual(settings.service_root, (self.root / "service").resolve())
        self.assertEqual(settings.legacy_root, (self.root / "legacy").resolve())
        self.assertEqual(settings.profiles()["larry-t2v768"].gguf,
                         (self.root / "legacy/fasth3/fl2va.gguf").resolve())
        self.assertEqual(settings.profiles()["larry-t2v768"].q4_map,
                         (self.root / "legacy/fasth3/fl2va-map.json").resolve())
        config["profiles"]["larry-ref768"]["q4_map"] = "maps/other-ref2va.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "profiles in ref2va must share"):
            worker_mod.settings_from_config(config_path)
        config["profiles"]["larry-ref768"]["q4_map"] = "maps/ref2va.json"
        config["warm_profiles"] = ["unknown-profile"]
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "warm_profiles contains unknown"):
            worker_mod.settings_from_config(config_path)
        config["warm_profiles"] = ["larry-ref768", "larry-t2v544"]
        config["profiles"]["larry-t2v768"]["base_sha256"] = "untrusted-sha"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "pinned base family/SHA"):
            worker_mod.settings_from_config(config_path)

    def test_ref2va_and_fl2va_load_separate_states_and_keep_profile_metadata(self) -> None:
        ref_bundle = self.make_bundle("larry-ref544")
        ref_out = self.root / "ref-output"
        ref_result = self.worker.run_job(ref_bundle, ref_out, profile_id="larry-ref544")
        self.assertEqual(ref_result["base_family"], "Ref2VA")
        self.assertTrue(json.loads((ref_out / "manifest.json").read_text())["mock_execution"])
        self.assertEqual(self.worker.readiness("larry-ref544")["profiles"]["larry-ref544"]["ready"], False)
        self.assertTrue(self.worker.family_flags["ref2va"]["loaded"])
        self.assertFalse(self.worker.family_flags["fl2va"].get("loaded", False))

        ref768_bundle = self.make_bundle("larry-ref768")
        self.worker.run_job(ref768_bundle, self.root / "ref768-output", profile_id="larry-ref768")
        self.assertEqual([row.key for row in self.loader_calls], ["ref2va"])
        self.assertEqual(self.states["ref2va"].calls, 2)

        t2v_bundle = self.make_bundle("larry-t2v544")
        t2v_out = self.root / "t2v-output"
        t2v_result = self.worker.run_job(t2v_bundle, t2v_out, profile_id="larry-t2v544")
        self.assertEqual(t2v_result["base_family"], "FL2VA")
        self.assertEqual([row.key for row in self.loader_calls], ["ref2va", "fl2va"])
        self.assertIsNot(self.states["ref2va"], self.states["fl2va"])
        self.assertEqual(self.states["ref2va"].profile.gguf, self.worker.profile_bindings["larry-ref544"].gguf)
        self.assertEqual(self.states["fl2va"].profile.gguf, self.worker.profile_bindings["larry-t2v544"].gguf)
        self.assertEqual(self.states["ref2va"].finalizer.expected_base_sha, worker_mod.REF2VA_SHA256)
        self.assertEqual(self.states["fl2va"].finalizer.expected_base_sha, worker_mod.FL2VA_SHA256)

    def test_native_extension_uses_pinned_hash_and_canonical_pybind_name_once(self) -> None:
        extension = self.root / "_h3_flashattn_C.cpython-test.so"
        extension.write_bytes(b"pinned-test-extension")
        expected_sha = sha(extension)
        loaded_module = None

        def load_module(path: Path, name: str):
            nonlocal loaded_module
            self.assertEqual(name, "_h3_flashattn_C")
            loaded_module = types.ModuleType(name)
            loaded_module.__file__ = str(path)
            sys.modules[name] = loaded_module
            return loaded_module

        old = sys.modules.pop("_h3_flashattn_C", None)
        try:
            with patch.object(worker_mod, "_load_module", side_effect=load_module) as loader:
                first, first_sha = worker_mod._load_extension(str(self.root / "*.so"), expected_sha)
                second, second_sha = worker_mod._load_extension(str(self.root / "*.so"), expected_sha)
            self.assertIs(first, second)
            self.assertEqual(first_sha, expected_sha)
            self.assertEqual(second_sha, expected_sha)
            loader.assert_called_once()
        finally:
            sys.modules.pop("_h3_flashattn_C", None)
            if old is not None:
                sys.modules["_h3_flashattn_C"] = old

    def test_refiner_output_preserves_canonical_metadata_and_finalizes_once(self) -> None:
        bundle = self.make_bundle("larry-ref768")
        output = self.root / "out"
        result = self.worker.run_job(bundle, output, profile_id="larry-ref768")
        manifest = json.loads((output / "manifest.json").read_text())
        sampler = json.loads((bundle / "sampler-manifest.json").read_text())
        self.assertEqual(result["shape"], [2, 5376])
        self.assertEqual(manifest["condition_identity"], sampler["condition_identity"])
        self.assertEqual(manifest["identity"], sampler["condition_identity"])
        self.assertEqual(manifest["condition_fingerprint"], sampler["condition_fingerprint"])
        self.assertEqual(manifest["condition_identity_file"], sampler["condition_identity_file"])
        self.assertEqual(manifest["input_condition"]["path"], str(bundle / "context.bin"))
        self.assertEqual(manifest["weights"]["adapter_rank"], 64)
        self.assertEqual(manifest["weights"]["effective_scale"], 1.0)
        self.assertEqual(manifest["weights"]["static_fold_calls"], 12)
        self.assertEqual(manifest["status"], "CPU_MOCK")
        self.assertEqual(self.states["ref2va"].finalizer.calls, 1)

    def test_mismatched_profile_or_changed_input_is_rejected_before_family_load(self) -> None:
        bundle = self.make_bundle("larry-t2v768")
        with self.assertRaisesRegex(ValueError, "profile_id"):
            self.worker.run_job(bundle, self.root / "wrong-profile", profile_id="larry-ref768")
        self.assertEqual(self.loader_calls, [])

        raw = bundle / "context.bin"
        raw.write_bytes(raw.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "raw context"):
            self.worker.run_job(bundle, self.root / "changed-input", profile_id="larry-t2v768")
        self.assertEqual(self.loader_calls, [])

    def test_condition_fingerprint_mismatch_is_rejected(self) -> None:
        bundle = self.make_bundle("larry-ref768")
        sampler_path = bundle / "sampler-manifest.json"
        sampler = json.loads(sampler_path.read_text())
        sampler["condition_fingerprint"] = "0" * 64
        sampler_path.write_text(json.dumps(sampler), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "condition_fingerprint"):
            self.worker.run_job(bundle, self.root / "bad-fingerprint", profile_id="larry-ref768")
        self.assertEqual(self.loader_calls, [])

    def test_mlp_head_loads_once_and_preserves_sink_and_sidecar_fields(self) -> None:
        tap = self.root / "fixture-tap.f32"
        np.full((3, 2560), 1.0, dtype="<f4").tofile(tap)
        sidecar = self.root / "fixture-tags.i32"
        np.arange(3, dtype="<i4").tofile(sidecar)
        provenance = self.root / "input.json"
        provenance.write_text(json.dumps({"tap_layer": 24, "tap_width": 2560, "tokens": 3}),
                              encoding="utf-8")
        result = self.worker.run_mlp({
            "tap": str(tap), "out_dir": str(self.root / "mlp-out"),
            "inputs_manifest": str(provenance), "chunk_rows": 2,
        })
        output_dir = self.root / "mlp-out"
        manifest = json.loads((output_dir / "manifest.json").read_text())
        condition = np.fromfile(output_dir / manifest["condition_file"], dtype="<f4").reshape(3, 5120)
        self.assertEqual(self.mlp.load_count, 1)
        self.assertEqual(self.mlp.prepare_count, 1)
        self.assertEqual(condition[0, 0], 11.0)
        self.assertEqual(condition[1, 0], 7.0)
        self.assertIn("tags.i32", manifest["sidecars_sha256"])
        self.assertEqual(manifest["status"], "CPU_MOCK")
        self.assertEqual(manifest["device"], "cpu")
        self.assertEqual(result["tokens"], 3)

    def test_preload_rejects_unknown_profile_and_loads_a_family_once(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported conditioning profile_id"):
            self.worker.ensure_profile("unknown-profile")
        ref768 = self.worker.ensure_profile("larry-ref768")
        ref544 = self.worker.ensure_profile("larry-ref544")
        self.assertIs(ref768, ref544)
        self.assertEqual([profile.profile_id for profile in self.loader_calls], ["larry-ref768"])

    def test_cuda_device_string_matches_the_prepared_head_marker(self) -> None:
        mlp = FakeMLP()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            worker = worker_mod.ConditioningResident(
                mlp_module=mlp, torch_module=FakeTorch())
        self.assertEqual(worker.apply_device, "cuda:0")
        self.assertEqual(worker.head["_prepared_device"], "cuda:0")
        before_prepare = mlp.prepare_count
        result = mlp.apply_torch_chunk(np.zeros((1, 2560), dtype=np.float32),
                                       worker.head, worker.apply_device)
        self.assertEqual(result.shape, (1, 5120))
        self.assertEqual(mlp.prepare_count, before_prepare)

    def test_socket_ping_reports_cold_family_and_shutdown(self) -> None:
        sock_path = self.root / "worker.sock"
        thread = threading.Thread(target=worker_mod.serve, args=(self.worker, sock_path), daemon=True)
        thread.start()
        deadline = time.time() + 3
        while not sock_path.exists() and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(sock_path.exists())

        def rpc(request: dict) -> dict:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(sock_path))
                client.sendall((json.dumps(request) + "\n").encode())
                data = b""
                while b"\n" not in data:
                    data += client.recv(65536)
                return json.loads(data.split(b"\n", 1)[0])

        ping = rpc({"op": "ping", "profile_id": "larry-ref768"})
        self.assertTrue(ping["ok"])
        self.assertFalse(ping["ready"])
        self.assertEqual(ping["stage"], "ready")
        self.assertEqual(ping["family_stage"], "cold")
        self.assertFalse(ping["gpu_ready"])
        self.assertTrue(rpc({"op": "shutdown"})["ok"])
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(sock_path.exists())

    def test_socket_startup_does_not_unlink_an_active_worker(self) -> None:
        sock_path = self.root / "active.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(sock_path))
        listener.listen(1)
        try:
            with self.assertRaisesRegex(FileExistsError, "already accepting"):
                worker_mod.serve(self.worker, sock_path)
            self.assertTrue(sock_path.exists())
        finally:
            listener.close()
            sock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import struct
import unittest


SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))
RELEASE_ROOT = SERVICE_ROOT / "optimizations/conditioning-resident-v1"
if str(RELEASE_ROOT) not in sys.path:
    sys.path.insert(0, str(RELEASE_ROOT))

from service import conditioning_backend as backend_mod
import raw_condition

SPEC = importlib.util.spec_from_file_location(
    "h3_service_prepare_job_backend_test", SERVICE_ROOT / "service/prepare_job.py")
assert SPEC and SPEC.loader
prepare_job = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_job)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record(path: Path, digest: str | None = None) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": digest or sha(path)}


class BackendFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.service = root / "h3-service"
        self.release = self.service / "optimizations/conditioning-resident-v1"
        self.legacy = root / "legacy"
        self.profile_id = "larry-ref544"
        self.profiles = {}
        for profile_id in ("larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768"):
            source = SERVICE_ROOT / "config/profiles" / f"{profile_id}.json"
            target = self.service / "config/profiles" / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            self.profiles[profile_id] = json.loads(source.read_text())

        self.text = self._file("assets/text.gguf", b"text")
        self.vision = self._file("assets/vision.gguf", b"vision")
        self.clipproj = self._file("assets/clipproj.safetensors", b"clipproj")
        self.adapter = self._file("assets/larry.safetensors", b"adapter")
        self.ref2va = self._file("assets/ref2va.gguf", b"ref2va")
        self.fl2va = self._file("assets/fl2va.gguf", b"fl2va")
        self.q4_map = self._file("assets/q4-map.json", b"q4 map")
        self.time_grid = self._file("assets/time-grid.safetensors", b"time grid")
        self.assets = {
            "h3-ref2va-q4": {**record(self.ref2va), "family": "Ref2VA"},
            "h3-fl2va-q4": {**record(self.fl2va), "family": "FL2VA"},
            "larry-v4-600": {**record(self.adapter), "bytes": self.adapter.stat().st_size},
            "h3-time-grid": {**record(self.time_grid)},
        }
        write_json(self.service / "config/assets.json", self.assets)
        write_json(self.service / "config/service.json", {
            "target_server_root": str(self.service.resolve()),
            "legacy_runtime_root": str(self.legacy.resolve()),
        })
        self.runtime = {
            "python": "/fake/python", "video_vae": "/fake/vae",
            "vae_probe": "/fake/vae-probe", "mlp_script": "/fake/mlp.py",
            "capture_binary": "/fake/capture", "ddr_bound_script": "/fake/ddr.py",
            "minimum_disk_free_bytes": 1,
            "encoder": {
                "text_gguf": str(self.text), "vision_gguf": str(self.vision),
                "vision_probe": "/fake/vision-probe", "mlp_head": str(self.clipproj),
                "mlp_head_sha256": sha(self.clipproj),
                "family": "Qwen3-VL-4B tap24 + ClipProj v3.1 MLP",
            },
            "dit_runtime": {"q4_map": str(self.q4_map), "q4_map_sha256": sha(self.q4_map)},
        }
        write_json(self.legacy / "conditioning/runtime_assets.json", self.runtime)

        file_paths = [
            "raw_condition.py", "refiner_client.py", "client.py",
            "python_worker/conditioning_resident.py",
            "python_worker/worker-config.json",
            "native_encoder/h3_vision_dual_probe_server_dynamic.cpp",
            "native_encoder/h3_vision_dual_probe_server_dynamic",
        ]
        files = {}
        for relative in file_paths:
            target = self.release / relative
            if relative in {"raw_condition.py", "refiner_client.py", "client.py"}:
                source = SERVICE_ROOT / "optimizations/conditioning-resident-v1" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            elif relative == "python_worker/worker-config.json":
                profile_bindings = {}
                for profile_id, profile in self.profiles.items():
                    base = self.assets[profile["assets"]["base"]]
                    profile_bindings[profile_id] = {
                        "base_family": base["family"],
                        "base_sha256": base["sha256"],
                        "gguf": base["path"],
                        "q4_map": str(self.q4_map.resolve()),
                    }
                write_json(target, {
                    "schema": "h3-conditioning-worker-v1",
                    "service_root": str(self.service.resolve()),
                    "legacy_root": str(self.legacy.resolve()),
                    "q4_maps": {"ref2va": str(self.q4_map.resolve()),
                                "fl2va": str(self.q4_map.resolve())},
                    "profiles": profile_bindings,
                })
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(("fixture " + relative).encode())
            files[relative] = sha(target)

        self.manifest_assets = {
            "text_gguf": record(self.text, "1" * 64),
            "vision_gguf": record(self.vision, "2" * 64),
            "clipproj": record(self.clipproj),
            "adapter": record(self.adapter),
            "base_families": {
                "Ref2VA": record(self.ref2va), "FL2VA": record(self.fl2va),
            },
            "q4_map": record(self.q4_map),
        }
        self.manifest = {
            "schema": backend_mod.MANIFEST_SCHEMA,
            "release": backend_mod.RELEASE_ID,
            "status": backend_mod.QUALIFIED_STATUS,
            "files": files,
            "assets": self.manifest_assets,
        }
        self.write_manifest()
        self.config_path = self.service / "config/conditioning_backend.json"
        self.write_policy(enabled=True)

    def _file(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def write_manifest(self) -> None:
        write_json(self.release / "MANIFEST.json", self.manifest)

    def write_policy(self, *, enabled: bool) -> None:
        manifest_path = self.release / "MANIFEST.json"
        write_json(self.config_path, {
            "schema": backend_mod.POLICY_SCHEMA,
            "enabled": enabled,
            "release": backend_mod.RELEASE_ID,
            "manifest_sha256": sha(manifest_path) if manifest_path.exists() else "pending",
            "sockets": {"encoder": f"/tmp/h3cb-{os.getpid()}-encoder.sock",
                        "python": f"/tmp/h3cb-{os.getpid()}-python.sock"},
            "timeout_s": 900,
        })

    def policy(self, profile_id: str | None = None):
        selected = self.profiles[profile_id or self.profile_id]
        return backend_mod.load_backend_policy(
            self.service, self.runtime, selected, self.assets,
            legacy_root=self.legacy)


class ConditioningBackendPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="conditioning-backend-test-")
        self.root = Path(self.temp.name)
        self.fixture = BackendFixture(self.root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_missing_or_false_policy_keeps_legacy_commands(self) -> None:
        missing = backend_mod.load_backend_policy(
            self.root / "missing-service", self.fixture.runtime,
            self.fixture.profiles["larry-ref544"])
        self.assertFalse(missing.enabled)
        self.assertIsNone(missing.manifest)

        self.fixture.write_policy(enabled=False)
        policy = self.fixture.policy()
        self.assertFalse(policy.enabled)
        self.assertIsNone(policy.manifest)
        legacy = self.fixture.legacy
        (legacy / "control").mkdir(parents=True)
        old_encoder = legacy / "control/prepare_larry_condition.py"
        old_encoder.write_text("# legacy\n")
        job = self.root / "job"
        job.mkdir()
        (job / "prompt.txt").write_text("user prompt\n")
        refs = []
        values = {"profile_id": "larry-t2v544", "mode": "text-video",
                  "width": 544, "height": 960, "references": refs}
        command, staged, _result = prepare_job._load_runtime_inputs(
            legacy, self.fixture.runtime, job, values,
            sha(job / "prompt.txt"), policy)
        self.assertEqual(command, ["/fake/python", str(old_encoder), "--root", str(legacy),
                                   "--job", str(staged), "--result-file",
                                   str(job / "condition-raw-result.json")])

    def test_manifest_is_hash_checked_and_cross_base_bindings_fail_closed(self) -> None:
        policy = self.fixture.policy()
        self.assertTrue(policy.enabled)
        self.fixture.manifest["assets"]["base_families"]["Ref2VA"]["sha256"] = "f" * 64
        self.fixture.write_manifest()
        self.fixture.write_policy(enabled=True)
        with self.assertRaisesRegex(backend_mod.ConditioningBackendError, "Ref2VA base"):
            self.fixture.policy("larry-ref544")

    def test_enabled_policy_requires_release_file_hash_and_qualified_status(self) -> None:
        source = self.fixture.release / "client.py"
        original = source.read_bytes()
        source.write_bytes(original + b"changed\n")
        with self.assertRaisesRegex(backend_mod.ConditioningBackendError, "file hash mismatch"):
            self.fixture.policy()
        source.write_bytes(original)

        self.fixture.manifest["status"] = "STAGED_CPU_ONLY"
        self.fixture.write_manifest()
        self.fixture.write_policy(enabled=True)
        with self.assertRaisesRegex(backend_mod.ConditioningBackendError, "not qualified"):
            self.fixture.policy()

    def test_each_canonical_profile_routes_raw_and_refiner_to_resident_clients(self) -> None:
        backend = self.fixture.policy()
        for profile_id in ("larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768"):
            with self.subTest(profile=profile_id):
                policy = self.fixture.policy(profile_id)
                job = self.root / f"job-{profile_id}"
                job.mkdir()
                (job / "prompt.txt").write_text("A profile-specific prompt.\n")
                references = []
                if profile_id.startswith("larry-ref"):
                    reference = self.root / f"{profile_id}.png"
                    reference.write_bytes(profile_id.encode())
                    references = [{"source_path": str(reference)}]
                values = {"profile_id": profile_id,
                          "mode": self.fixture.profiles[profile_id]["mode"],
                          "width": 960, "height": 544, "references": references}
                command, _staged, _result = prepare_job._load_runtime_inputs(
                    self.fixture.legacy, self.fixture.runtime, job, values,
                    sha(job / "prompt.txt"), policy)
                self.assertEqual(Path(command[1]), SERVICE_ROOT /
                                 "optimizations/conditioning-resident-v1/raw_condition.py")
                self.assertIn("--service-root", command)
                refiner = prepare_job._refiner_command(
                    self.fixture.legacy, self.fixture.runtime,
                    {"base": {"path": str(self.fixture.ref2va), "sha256": "a" * 64},
                     "adapter": self.fixture.adapter,
                     "q4_map": self.fixture.q4_map},
                    job / "bundle", profile_id=profile_id, backend=policy)
                self.assertEqual(Path(refiner[1]), SERVICE_ROOT /
                                 "optimizations/conditioning-resident-v1/refiner_client.py")
                self.assertEqual(refiner[refiner.index("--profile-id") + 1], profile_id)
        self.assertTrue(backend.enabled)

    def test_encoder_request_keeps_prompt_and_zero_one_or_four_reference_order(self) -> None:
        prompt = self.root / "prompt.txt"
        output = self.root / "tap/fa-0"
        prompt.write_text("prompt text\n")
        for count in (0, 1, 4):
            images = [self.root / f"reference-{index}.f32" for index in range(count)]
            request = backend_mod.build_encode_request(prompt, output, images)
            self.assertEqual(request, {
                "v": 1, "op": "encode", "prompt_file": str(prompt.resolve()),
                "out_prefix": str(output.resolve()),
                "images": [str(image.resolve()) for image in images],
            })

    def test_encoder_fingerprint_matches_native_order_and_sidecar_contract(self) -> None:
        prompt = self.root / "fingerprint-prompt.txt"
        prompt.write_text("A prompt for native fingerprinting.\n")
        first = self.root / "first.f32"
        second = self.root / "second.f32"
        first.write_bytes(b"first pixels")
        second.write_bytes(b"second pixels")
        first.with_suffix(".json").write_text('{"width":1}\n')
        second.with_suffix(".json").write_text('{"width":2}\n')

        empty_fingerprint = raw_condition.encoder_request_fingerprint(prompt, [])
        self.assertEqual(empty_fingerprint, f"prompt={sha(prompt)}|count=0")
        ordered = [first, second]
        fingerprint = raw_condition.encoder_request_fingerprint(prompt, ordered)
        self.assertEqual(fingerprint, raw_condition.encoder_request_fingerprint(prompt, ordered))
        self.assertNotEqual(
            fingerprint, raw_condition.encoder_request_fingerprint(prompt, list(reversed(ordered))))

        reply = {
            "op": "encode_result", "prompt_sha": sha(prompt), "image_count": 2,
            "tokens": 7, "request_fingerprint": fingerprint,
        }
        self.assertEqual(raw_condition.validate_encode_reply(reply, prompt, ordered), fingerprint)
        reply["request_fingerprint"] = "mismatched-native-fingerprint"
        with self.assertRaisesRegex(ValueError, "request fingerprint"):
            raw_condition.validate_encode_reply(reply, prompt, ordered)

        first.with_suffix(".json").write_text('{"width":3}\n')
        self.assertNotEqual(fingerprint,
                            raw_condition.encoder_request_fingerprint(prompt, ordered))

    def test_raw_manifest_records_the_verified_encoder_fingerprint(self) -> None:
        prompt = self.root / "manifest-prompt.txt"
        prompt.write_text("manifest prompt\n")
        condition = self.root / "condition.f32"
        condition.write_bytes(struct.pack("<5120f", *([0.5] * 5120)))
        tags = self.root / "tags.i32"
        tags.write_bytes(struct.pack("<i", 1))
        fingerprint = "prompt=fixture|count=0"
        manifest = raw_condition.make_manifest(prompt, [], [], condition, tags, fingerprint)
        self.assertEqual(manifest["encoder_request_fingerprint"], fingerprint)

    def test_raw_manifest_parser_keeps_ordered_roles_ids_tags_ids_and_positions(self) -> None:
        job = self.root / "raw-job"
        output = job / "raw-condition"
        (output / "references").mkdir(parents=True)
        (output / "tap").mkdir()
        (output / "clip").mkdir()
        prompt = job / "prompt.txt"
        prompt.write_text("Four ordered references.\n")
        references = []
        resized_paths = []
        reference_shas = []
        pixel_shas = []
        for index, role in enumerate(("opening", "subject", "detail", "ending")):
            source = job / f"source-{index}.png"
            source.write_bytes(f"source-{index}".encode())
            resized = output / "references" / f"ref-{index:02d}.png"
            resized.write_bytes(f"resized-{index}".encode())
            pixel_path = resized.with_suffix(".f32")
            pixel_path.write_bytes(struct.pack("<3f", index, index + 0.5, index + 1.0))
            pixel_sha = sha(pixel_path)
            write_json(resized.with_suffix(".json"), {
                "image_sha256": sha(resized), "output_sha256": pixel_sha,
                "resized_size": [1, 1],
            })
            references.append({
                "source_path": str(source), "source_sha256": sha(source),
                "role": role, "asset_id": f"asset-{index}",
            })
            resized_paths.append(str(resized))
            reference_shas.append(sha(resized))
            pixel_shas.append(pixel_sha)

        tokens = 2
        condition = output / "clip/fa-0-condition.f32"
        condition.write_bytes(struct.pack("<10240f", *([1.0] * 10240)))
        tags = output / "clip/fa-0-tags.i32"
        tags.write_bytes(struct.pack("<2i", 0, 1))
        token_ids = output / "tap/fa-0-token-ids.i32"
        token_ids.write_bytes(struct.pack("<2i", 42, 7))
        positions = output / "tap/fa-0-qwen-positions.i32"
        positions.write_bytes(struct.pack("<8i", *range(8)))
        raw_manifest_path = output / "raw-clip.json"
        write_json(raw_manifest_path, {
            "prompt_sha256": sha(prompt),
            "source_reference_sha256s": [row["source_sha256"] for row in references],
            "reference_sha256s": reference_shas,
            "reference_pixel_sha256s": pixel_shas,
            "token_count": tokens,
            "condition_f32": {"path": str(condition), "shape": [tokens, 5120],
                               "sha256": sha(condition)},
            "token_tags_i32": {"path": str(tags), "shape": [tokens], "sha256": sha(tags)},
        })
        result_path = job / "raw-result.json"
        write_json(result_path, {"raw_clip_manifest": str(raw_manifest_path),
                                "images": resized_paths,
                                "reference_sha256s": reference_shas})
        raw = prepare_job._load_raw_condition(job, result_path, {"references": references},
                                              sha(prompt))
        self.assertEqual([row["role"] for row in raw["images"]],
                         ["opening", "subject", "detail", "ending"])
        self.assertEqual([row["asset_id"] for row in raw["images"]],
                         [f"asset-{index}" for index in range(4)])
        self.assertEqual(raw["token_ids"], token_ids.resolve())
        self.assertEqual(raw["positions"], positions.resolve())

    def test_mlp_and_refiner_requests_keep_the_fixed_rpc_fields(self) -> None:
        request = backend_mod.build_mlp_request(
            self.root / "tap.f32", self.root / "clip", self.root / "input.json")
        self.assertEqual(request["op"], "mlp")
        self.assertEqual(request["chunk_rows"], 64)
        self.assertEqual(request["inputs_manifest"], str((self.root / "input.json").resolve()))
        refiner = backend_mod.build_refiner_request(
            "larry-t2v768", self.root / "bundle", self.root / "bundle/refiner")
        self.assertEqual(refiner, {
            "v": 1, "op": "refiner", "profile_id": "larry-t2v768",
            "bundle": str((self.root / "bundle").resolve()),
            "output_dir": str((self.root / "bundle/refiner").resolve()),
        })

    def test_rpc_failure_is_not_retried(self) -> None:
        sock_path = Path(f"/tmp/h3cb-{os.getpid()}-fail-once.sock")
        sock_path.unlink(missing_ok=True)
        accepted = []
        listening = threading.Event()

        def serve_once():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(sock_path))
                listener.listen(2)
                listening.set()
                conn, _ = listener.accept()
                accepted.append(True)
                with conn:
                    conn.recv(4096)
                    conn.sendall(b'{"v":1,"op":"job_error","ok":false,"error":"fixture"}\n')

        thread = threading.Thread(target=serve_once)
        thread.start()
        self.assertTrue(listening.wait(timeout=2))
        with self.assertRaisesRegex(backend_mod.ConditioningBackendError, "fixture"):
            backend_mod.rpc_once(sock_path, {"v": 1, "op": "encode"}, 1)
        thread.join(timeout=2)
        self.assertEqual(len(accepted), 1)

    def test_actor_metadata_must_match_the_selected_profile_and_assets(self) -> None:
        policy = self.fixture.policy("larry-ref768")
        profile = self.fixture.profiles["larry-ref768"]
        encoder_status = {
            "v": 1, "op": "ping_result", "ok": True, "stage": "ready",
            "tap_layer": 24, "weights_loaded": True, "residency": "resident",
            "model_paths": {"llm": str(self.fixture.text), "vision": str(self.fixture.vision)},
        }
        encoder_stats = dict(encoder_status, op="stats_result")
        def check_actor_identity(base_sha256: str, *, should_pass: bool) -> None:
            profile_state = {
                "ready": True, "base_family": "Ref2VA", "base_sha256": base_sha256,
            }
            python_status = {
                "v": 1, "op": "ping_result", "ok": True, "stage": "ready",
                "ready": True, "mlp_ready": True, "gpu_ready": True,
                "device_mode": "cuda", "head_sha256": sha(self.fixture.clipproj),
                "adapter_sha256": sha(self.fixture.adapter),
                "profiles": {"larry-ref768": profile_state},
            }
            responses = {
                "encoder": [encoder_status, encoder_stats],
                "python": ([python_status, dict(python_status, op="stats_result")]
                           if should_pass else [python_status]),
            }
            threads = []
            ready_events = []
            for endpoint in ("encoder", "python"):
                sock_path = Path(policy.sockets[endpoint])
                reply_rows = responses[endpoint]
                listening = threading.Event()
                ready_events.append(listening)

                def serve(path=sock_path, rows=reply_rows, ready=listening):
                    path.unlink(missing_ok=True)
                    try:
                        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                            listener.bind(str(path))
                            listener.listen(4)
                            ready.set()
                            for reply in rows:
                                conn, _ = listener.accept()
                                with conn:
                                    conn.recv(65536)
                                    conn.sendall((json.dumps(reply) + "\n").encode())
                    finally:
                        path.unlink(missing_ok=True)

                thread = threading.Thread(target=serve)
                thread.start()
                threads.append(thread)
            for event in ready_events:
                self.assertTrue(event.wait(timeout=2))
            if should_pass:
                backend_mod.check_backend_ready(policy, profile, self.fixture.runtime)
            else:
                with self.assertRaisesRegex(backend_mod.ConditioningBackendError,
                                            "identity/readiness"):
                    backend_mod.check_backend_ready(policy, profile, self.fixture.runtime)
            for thread in threads:
                thread.join(timeout=2)

        ref2va_sha = self.fixture.assets["h3-ref2va-q4"]["sha256"]
        check_actor_identity(ref2va_sha, should_pass=True)
        wrong_base_sha = self.fixture.assets["h3-fl2va-q4"]["sha256"]
        check_actor_identity(wrong_base_sha, should_pass=False)


if __name__ == "__main__":
    unittest.main()

"""CPU-only GPU2 resident conditioning lifecycle and registry tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from service import operations


class ConditioningLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.root = base / "service"
        self.legacy = base / "fleet"
        self.runtime = self.legacy / "conditioning"
        self.release = self.root / "optimizations" / "conditioning-resident-v1"
        self.commands_path = self.legacy / "commands.json"
        self.runtime.mkdir(parents=True)
        (self.root / "service").mkdir(parents=True)
        (self.root / "service" / "prepare_job.py").write_text("# prepare")
        (self.root / "service" / "post_job.py").write_text("# post")
        (self.release / "native_encoder" / "bin").mkdir(parents=True)
        (self.release / "python_worker").mkdir(parents=True)
        (self.legacy / "control").mkdir(parents=True)
        self.text_model = base / "text.gguf"
        self.vision_model = base / "vision.gguf"
        self.text_model.write_bytes(b"text")
        self.vision_model.write_bytes(b"vision")
        (self.runtime / "runtime_assets.json").write_text(json.dumps({
            "encoder": {"text_gguf": str(self.text_model), "vision_gguf": str(self.vision_model)}
        }))
        (self.release / "native_encoder" / "bin" / "h3_vision_dual_probe_server_dynamic").write_bytes(b"elf")
        (self.release / "python_worker" / "conditioning_resident.py").write_text("# worker")
        (self.release / "python_worker" / "worker-config.json").write_text("{}\n")
        self.manifest = self.release / "MANIFEST.json"
        self.manifest.write_text(json.dumps({"schema": "h3-conditioning-resident-release-v1"}) + "\n")
        policy = {
            "schema": "h3-conditioning-backend-v1", "enabled": False,
            "release": "conditioning-resident-v1",
            "manifest_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "sockets": {"encoder": str(self.root / "encoder.sock"),
                        "python": str(self.root / "python.sock")},
        }
        self.policy_path = self.root / "config" / "conditioning_backend.json"
        self.policy_path.parent.mkdir(parents=True)
        self.policy_path.write_text(json.dumps(policy, indent=2) + "\n")
        self.config = {
            "root": self.root,
            "legacy_root": self.legacy,
            "workers": {"shared": {"python": "/venv/bin/python"}},
        }
        self.original = {
            "condition": ["old-condition"], "mux": ["old-mux"],
            "gpu2_services": [
                {"name": "lightvae", "socket": "/tmp/lightvae.sock", "command": ["vae"]},
                {"name": "audio", "socket": "/tmp/audio.sock", "command": ["audio"]},
            ],
        }
        self.commands_path.write_text(json.dumps(self.original, indent=2) + "\n")

    def tearDown(self):
        self.temp.cleanup()

    def _enable(self):
        policy = json.loads(self.policy_path.read_text())
        policy["enabled"] = True
        self.policy_path.write_text(json.dumps(policy, indent=2) + "\n")

    def test_disabled_policy_preserves_existing_gpu2_services(self):
        rows = operations.gpu2_conditioning_services(self.config)
        self.assertEqual(rows, [])
        result = operations.install_gpu2_registry(self.config)
        current = json.loads(self.commands_path.read_text())
        self.assertEqual(current["gpu2_services"], self.original["gpu2_services"])
        self.assertEqual(result["state"], "ready")

    def test_enabled_policy_adds_two_ordered_services_and_keeps_legacy_entries(self):
        self._enable()
        services = operations.gpu2_conditioning_services(self.config)
        self.assertEqual([row["name"] for row in services], [
            "conditioning-encoder-resident-v1", "conditioning-python-resident-v1"])
        self.assertEqual(services[0]["command"][:8], [
            str(self.release / "native_encoder/bin/h3_vision_dual_probe_server_dynamic"),
            "--backend", "cuda0", "--residency", "resident", "--max-vram-gib", "12", "--threads"])
        self.assertEqual(services[0]["command"][-2:], ["--sock", str(self.root / "encoder.sock")])
        self.assertEqual(services[1]["command"], [
            "/venv/bin/python", str(self.release / "python_worker/conditioning_resident.py"),
            "--config", str(self.release / "python_worker/worker-config.json"),
            "--sock", str(self.root / "python.sock")])

        result = operations.install_gpu2_registry(self.config)
        current = json.loads(self.commands_path.read_text())
        self.assertEqual(current["condition"], self.original["condition"])
        self.assertEqual(current["mux"], self.original["mux"])
        self.assertEqual(current["gpu2_services"][:2], self.original["gpu2_services"])
        self.assertEqual(current["gpu2_services"][2:], services)
        self.assertEqual(result["state"], "ready")
        self.assertEqual(operations.install_gpu2_registry(self.config)["action"], "unchanged")

    def test_disabled_rollback_removes_only_owned_conditioning_entries(self):
        self._enable()
        operations.install_gpu2_registry(self.config)
        current = json.loads(self.commands_path.read_text())
        current["gpu2_services"].append({"name": "other-owned-service", "socket": "/tmp/other.sock"})
        self.commands_path.write_text(json.dumps(current, indent=2) + "\n")
        policy = json.loads(self.policy_path.read_text())
        policy["enabled"] = False
        self.policy_path.write_text(json.dumps(policy, indent=2) + "\n")

        result = operations.install_gpu2_registry(self.config)
        after = json.loads(self.commands_path.read_text())
        names = [row["name"] for row in after["gpu2_services"]]
        self.assertNotIn("conditioning-encoder-resident-v1", names)
        self.assertNotIn("conditioning-python-resident-v1", names)
        self.assertIn("other-owned-service", names)
        self.assertEqual(result["state"], "ready")

    def test_enabled_policy_requires_exact_pinned_manifest_before_registry_write(self):
        self._enable()
        before = self.commands_path.read_bytes()
        self.manifest.write_text('{"changed":true}\n')
        with self.assertRaisesRegex(operations.OperationsError, "manifest SHA"):
            operations.install_gpu2_registry(self.config)
        self.assertEqual(self.commands_path.read_bytes(), before)

    def test_registry_status_detects_missing_or_changed_resident_services(self):
        self._enable()
        operations.install_gpu2_registry(self.config)
        self.assertEqual(operations.gpu2_registry_status(self.config)["state"], "ready")
        current = json.loads(self.commands_path.read_text())
        current["gpu2_services"][-1]["command"][-1] = "/tmp/wrong.sock"
        self.commands_path.write_text(json.dumps(current))
        status = operations.gpu2_registry_status(self.config)
        self.assertEqual(status["state"], "needs_update")
        self.assertIn("conditioning-python-resident-v1", status["missing_or_mismatched"])

    def test_busy_gpu2_uses_owned_children_and_never_pings_synchronous_actors(self):
        self._enable()
        resident = operations.gpu2_conditioning_services(self.config)
        vae_socket = str(self.root / "lightvae.sock")
        audio_socket = str(self.root / "audio.sock")
        self.config["workers"]["shared"].update({
            "lightvae_socket": vae_socket, "audio_socket": audio_socket,
        })
        sockets = []
        socket_paths = []
        expected_paths = [vae_socket, audio_socket,
                          resident[0]["socket"], resident[1]["socket"]]
        for path in expected_paths:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        for name, path in (("lightvae", vae_socket), ("audio", audio_socket),
                           (resident[0]["name"], resident[0]["socket"]),
                           (resident[1]["name"], resident[1]["socket"])):
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(path)
            sockets.append(listener)
            socket_paths.append(path)
        try:
            services = [
                {"name": "lightvae", "socket": vae_socket,
                 "command": ["/venv/bin/python", "/srv/lightvae.py"]},
                {"name": "audio", "socket": audio_socket,
                 "command": ["/srv/audio-server"]},
                *resident,
            ]
            self.commands_path.write_text(json.dumps({"gpu2_services": services}))
            (self.legacy / "var").mkdir(parents=True)
            (self.legacy / "var" / "gpu2-ready").touch()
            (self.legacy / "var" / "gpu2-service.json").write_text(json.dumps({
                "pid": 1, "state": "ready", "children": [11, 12, 13, 14, 20],
            }))
            (self.legacy / "var" / "gpu2-executor.json").write_text(json.dumps({
                "pid": 20, "state": "busy", "task_id": "job-1",
            }))
            paths_by_pid = {
                1: [str(self.legacy / "control" / "gpu2_supervisor.py")],
                20: [str(self.legacy / "control" / "gpu2_executor.py")],
                11: ["/venv/bin/python", "/srv/lightvae.py"],
                12: ["/srv/audio-server"],
                13: [resident[0]["command"][0]],
                14: [resident[1]["command"][0], resident[1]["command"][1]],
            }

            def matches(pid, *needles):
                argv = paths_by_pid.get(pid, [])
                return all(any(needle in arg for arg in argv) for needle in needles)

            with patch.object(operations, "process_matches", side_effect=matches), \
                 patch.object(operations, "rpc", side_effect=AssertionError("busy actor ping")):
                result = operations.gpu2_status(self.config)
            self.assertEqual(result["state"], "busy", result)
            self.assertEqual(result["guardian_pid"], 1)
            self.assertEqual(result["active_task_id"], "job-1")
            self.assertEqual(result["services"]["lightvae"]["state"], "busy-owned")
            self.assertEqual(result["services"]["audio"]["state"], "busy-owned")
            self.assertEqual(result["services"]["conditioning_encoder"]["state"], "busy-owned")
            self.assertEqual(result["services"]["conditioning_python"]["state"], "busy-owned")
        finally:
            for listener, path in zip(sockets, socket_paths):
                listener.close()
                Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

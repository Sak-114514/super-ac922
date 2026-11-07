"""CPU-only lifecycle tests; no CUDA, nvidia-smi, remote SSH, or live actors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import Mock, patch

from service import operations


class OperationsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "service"
        (self.root / "config" / "profiles").mkdir(parents=True)
        (self.root / "service" / "worker_runtime").mkdir(parents=True)
        (self.root / "service" / "worker_runtime" / "daemon.py").write_text("# test source\n")
        self.legacy = Path(self.temp.name) / "old"
        self.legacy.mkdir()
        asset_dir = Path(self.temp.name) / "assets"
        asset_dir.mkdir()
        self.base_ref = {"path": str(asset_dir / "ref.gguf"), "sha256": "ref-base-sha",
                         "family": "Ref2VA", "bytes": 11}
        self.base_fl = {"path": str(asset_dir / "fl.gguf"), "sha256": "fl-base-sha",
                        "family": "FL2VA", "bytes": 12}
        self.lora = {"path": str(asset_dir / "larry.safetensors"), "sha256": "larry-sha", "bytes": 100}
        self.grid = {"path": str(asset_dir / "grid.safetensors"), "sha256": "grid-sha", "bytes": 50}
        for asset, content in ((self.base_ref, b"ref-base-11"), (self.base_fl, b"fl-base-1234"),
                               (self.lora, b"l" * 100), (self.grid, b"g" * 50)):
            Path(asset["path"]).write_bytes(content)
        assets = {"ref": self.base_ref, "fl": self.base_fl, "larry": self.lora, "grid": self.grid}
        profiles = {
            "larry-ref544": self._profile("larry-ref544", "reference-video", "ref"),
            "larry-ref768": self._profile("larry-ref768", "reference-video", "ref"),
            "larry-t2v544": self._profile("larry-t2v544", "text-video", "fl"),
            "larry-t2v768": self._profile("larry-t2v768", "text-video", "fl"),
        }
        for profile_id, profile in profiles.items():
            (self.root / "config" / "profiles" / f"{profile_id}.json").write_text(json.dumps(profile))
        (self.root / "config" / "assets.json").write_text(json.dumps(assets))
        (self.root / "config" / "service.json").write_text(json.dumps({
            "api_port": 8765, "legacy_runtime_root": str(self.legacy),
        }))
        self.receipt_ref = self._receipt("ref-receipt.json", [
            {"path": self.base_ref["path"], "sha256": self.base_ref["sha256"]},
            {"path": self.lora["path"], "sha256": self.lora["sha256"], "bytes": 100},
            {"path": self.grid["path"], "sha256": self.grid["sha256"], "bytes": 50},
        ])
        self.receipt_fl = self._receipt("fl-receipt.json", [
            {"path": self.base_fl["path"], "sha256": self.base_fl["sha256"]},
            {"path": self.lora["path"], "sha256": self.lora["sha256"], "bytes": 100},
            {"path": self.grid["path"], "sha256": self.grid["sha256"], "bytes": 50},
        ])
        self.bootstrap_ref = self._bundle("ref544-cats-001", "larry-ref544", self.base_ref)
        self.bootstrap_fl = self._bundle("t2v544-kobe-001", "larry-t2v544", self.base_fl,
                                         branch="FL2VA")
        self.gpu1_guard_out = Path(self.temp.name) / "old-gpu1-guard"
        self.gpu1_adoption_record = Path(self.temp.name) / "gpu1-adoption.json"
        self.gpu1_adoption_record.write_text(json.dumps({
            "gpu": 1, "gpu_uuid": "GPU-test-1", "profile": "larry-t2v544",
            "socket": "/dev/shm/h3-trial-larry-t2v544-gpu1.sock", "guard_pid": 987654,
            "guard_command": [sys.executable, str(self.legacy / "control" / "fleet_guard.py"),
                              "--gpu", "1", "--out", str(self.gpu1_guard_out)],
        }))
        generators = [
            self._worker(0, "adopt_existing_ref544", ["larry-ref544"], "larry-ref544",
                         "/dev/shm/h3-trial-larry-ref544-gpu0.sock", self.receipt_ref),
            self._worker(1, "upgrade_existing_t2v", ["larry-t2v544", "larry-t2v768"],
                         "larry-t2v544", "/dev/shm/h3-trial-larry-t2v544-gpu1.sock", self.receipt_fl),
            self._worker(3, "adopt_existing_ref544", ["larry-ref544"], "larry-ref544",
                         "/dev/shm/h3-trial-larry-ref544-gpu3.sock", self.receipt_ref),
            self._worker(4, "managed", ["larry-ref768", "larry-ref544"], "larry-ref768",
                         "/dev/shm/h3-managed-gpu4.sock", self.receipt_ref),
            self._worker(5, "managed", ["larry-ref768", "larry-ref544"], "larry-ref768",
                         "/dev/shm/h3-managed-gpu5.sock", self.receipt_ref),
        ]
        generators[1]["adoption_record"] = str(self.gpu1_adoption_record)
        (self.root / "config" / "workers.json").write_text(json.dumps({
            "generators": generators,
            "shared": {"gpu": 2, "lightvae_socket": "/tmp/lightvae.sock",
                       "audio_socket": "/tmp/audio.sock"},
            "limits": {"temperature_c": 65, "min_free_gpu_mib": 256,
                       "power_limit_w": 300, "min_free_physical_ddr_mib": 8192},
            "receipts": {
                "ref2va": {"path": str(self.receipt_ref), "base_sha256": "ref-base-sha",
                           "lora_sha256": "larry-sha"},
                "fl2va": {"path": str(self.receipt_fl), "base_sha256": "fl-base-sha",
                          "lora_sha256": "larry-sha"},
            },
            "bootstrap_bundles": {
                "ref2va": {"path": str(self.bootstrap_ref), "profile": "larry-ref544"},
                "fl2va": {"path": str(self.bootstrap_fl), "profile": "larry-t2v544"},
            },
        }))
        self.config = operations.load_configuration(self.root, self.legacy)

    def tearDown(self):
        self.temp.cleanup()

    def _profile(self, profile_id, mode, base_id):
        return {
            "id": profile_id, "mode": mode, "assets": {"base": base_id, "lora": "larry", "time_grid": "grid"},
            "defaults": {"lora_strength": 1.0, "video_shift": 12.0, "audio_shift": 3.0},
            "sampling": {"scheduler": "simple"},
        }

    def _worker(self, gpu, deployment, profiles, default, sock, receipt):
        return {"id": f"gpu{gpu}", "gpu": gpu,
                "uuid": f"GPU-test-{gpu}", "profiles": profiles,
                "default_profile": default, "socket": sock,
                "spool": f"/dev/shm/spool-{gpu}", "deployment": deployment,
                "chunk_tokens": 1024, "asset_receipt": str(receipt)}

    def _receipt(self, name, assets):
        path = Path(self.temp.name) / name
        path.write_text(json.dumps({"assets": assets}))
        return path

    def _bundle(self, job_id, profile_id, base, branch=None):
        bundle = self.root / "data" / "jobs" / job_id / "bundle"
        (bundle / "refiner").mkdir(parents=True)
        base_record = {"path": base["path"], "sha256": base["sha256"]}
        if branch:
            base_record["branch"] = branch
        manifest = {"schema": "test-bundle", "profile_id": profile_id,
                    "base_model": base_record,
                    "lora": {"path": self.lora["path"], "sha256": self.lora["sha256"]},
                    "geometry": {"width": 960, "height": 544, "frames": 124, "fps": 24},
                    "seed": 44, "sampling": {"nfe": 6}}
        (bundle / "sampler-manifest.json").write_text(json.dumps(manifest))
        for path, content in (("context.bin", b"ctx"), ("text_tags.bin", b"tag"),
                              ("ref-latents.json", b"{}"),
                              ("refiner/refined_context.f32", b"refined"),
                              ("refiner/manifest.json", b"{}")):
            (bundle / path).write_bytes(content)
        return bundle

    def test_source_version_uses_stable_sorted_paths_and_nul_framing(self):
        tree = self.root / "service" / "worker_runtime"
        (tree / "b.py").write_bytes(b"b\n")
        (tree / "a.py").write_bytes(b"a\n")
        digest = hashlib.sha256()
        for path in sorted(path for path in tree.glob("*.py")):
            digest.update(path.relative_to(self.root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        self.assertEqual(operations.source_version(self.root), digest.hexdigest())

    def test_plan_is_explicitly_non_mutating_and_marks_legacy_limits(self):
        with patch.object(operations, "gpu_inventory", side_effect=AssertionError("GPU queried")), \
             patch.object(operations, "rpc", side_effect=AssertionError("socket queried")):
            plan = operations.build_plan(self.config)
        self.assertFalse(plan["gpu_started"])
        self.assertFalse(plan["files_written"])
        self.assertEqual(plan["adopt_order"], [0, 3])
        self.assertEqual(plan["load_order"], [1, 4, 5])
        gpu0 = next(row for row in plan["workers"] if row["gpu"] == 0)
        self.assertEqual(gpu0["legacy_capability"]["max_frames"], 124)
        self.assertIn("never reload", gpu0["action"])

    def test_nvidia_smi_inventory_parses_uuid_bdf_safety_fields(self):
        inventory = operations.parse_nvidia_smi_csv(
            "4, GPU-test-4, 00000000:04:00.0, 44, 12000, 300.00, 0\n")
        self.assertEqual(inventory[4]["uuid"], "GPU-test-4")
        self.assertEqual(inventory[4]["pci_bus_id"], "00000000:04:00.0")
        self.assertEqual(inventory[4]["ecc_uncorrected_volatile"], 0)

    def test_preflight_rejects_stale_uuid_ecc_and_low_ddr(self):
        config = self.config
        row = next(row for row in config["workers"]["generators"] if row["gpu"] == 4)
        device = {"uuid": row["uuid"], "pci_bus_id": "00000000:04:00.0",
                  "temperature_c": 50, "free_mib": 5000,
                  "power_limit_w": 300, "ecc_uncorrected_volatile": 0}
        self.assertEqual(operations.device_preflight(row, {4: device}, 9000, config)["gpu"], 4)
        for changed, ddr, message in (
                ({**device, "uuid": "GPU-other"}, 9000, "UUID"),
                ({**device, "ecc_uncorrected_volatile": 1}, 9000, "ECC"),
                (device, 8191, "DDR")):
            with self.subTest(message=message), self.assertRaisesRegex(operations.OperationsError, message):
                operations.device_preflight(row, {4: changed}, ddr, config)

    def test_receipts_must_bind_each_profile_asset_from_catalog(self):
        row = next(row for row in self.config["workers"]["generators"] if row["gpu"] == 4)
        recipe = operations.worker_recipe(row, self.config)
        paths = operations.validate_asset_receipts(row, self.config, recipe)
        self.assertEqual(paths, [self.receipt_ref])
        self.receipt_ref.write_text(json.dumps({"assets": [{"path": self.base_ref["path"], "sha256": "wrong"}]}))
        with self.assertRaisesRegex(ValueError, "does not bind"):
            operations.validate_asset_receipts(row, self.config, recipe)

    def test_bootstrap_must_be_same_base_and_larry_and_is_load_only(self):
        row = next(row for row in self.config["workers"]["generators"] if row["gpu"] == 4)
        recipe = operations.worker_recipe(row, self.config)
        bootstrap = operations.validate_bootstrap_bundle(self.config, recipe)
        self.assertEqual(bootstrap["profile"], "larry-ref544")
        self.assertIn("never", bootstrap["use"])
        manifest = json.loads((self.bootstrap_ref / "sampler-manifest.json").read_text())
        manifest["lora"]["sha256"] = "wrong"
        (self.bootstrap_ref / "sampler-manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "base/Larry identity"):
            operations.validate_bootstrap_bundle(self.config, recipe)

    def test_gpu2_registry_adds_only_trusted_operations_and_preserves_existing(self):
        for name in ("prepare_job.py", "post_job.py"):
            (self.root / "service" / name).write_text("# trusted test script\n")
        command_file = self.legacy / "commands.json"
        original = {"condition": ["legacy-condition"], "mux": ["legacy-mux"],
                    "gpu2_services": [{"name": "audio", "socket": "/tmp/audio.sock"}]}
        command_file.write_text(json.dumps(original))
        previous = command_file.read_bytes()
        updated = operations.install_gpu2_registry(self.config)
        commands = json.loads(command_file.read_text())
        self.assertEqual(updated["state"], "ready")
        self.assertEqual(commands["condition"], original["condition"])
        self.assertEqual(commands["mux"], original["mux"])
        self.assertEqual(commands["gpu2_services"], original["gpu2_services"])
        self.assertEqual(commands["h3-prepare-v2"][-4:], ["--result-file", "{result_file}", "--root", str(self.legacy)])
        self.assertEqual(commands["h3-post-v2"][-4:], ["--result-file", "{result_file}", "--root", str(self.legacy)])
        self.assertEqual(Path(updated["backup"]).read_bytes(), previous)
        self.assertEqual(operations.install_gpu2_registry(self.config)["action"], "unchanged")

    def test_gpu2_cold_start_uses_existing_script_once(self):
        script = self.legacy / "control" / "start_gpu2.sh"
        script.parent.mkdir(parents=True)
        script.write_text("#!/bin/sh\nexit 0\n")
        ready = {"state": "ready", "guardian_pid": 1, "executor_pid": 2}
        run = Mock(return_value=operations.subprocess.CompletedProcess([], 0))
        with patch.object(operations, "gpu2_status", side_effect=[{"state": "unavailable"}, ready]), \
             patch.object(operations, "_gpu2_guardian_live", return_value=False), \
             patch.object(operations.subprocess, "run", run):
            result = operations.ensure_gpu2(self.config, 3, run=run)
        self.assertEqual(result["action"], "started")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["bash", str(script)])

    def test_gpu1_guard_wait_requires_old_pid_exit_and_exact_card_lock_release(self):
        lock_dir = Path(self.temp.name) / "locks"
        lock_dir.mkdir()
        self.config["workers"]["card_guard_lock_dir"] = str(lock_dir)
        path = lock_dir / "GPU1.lock"
        path.write_text("")
        with patch.object(operations, "process_matches", side_effect=[True, False, False]) as process_check, \
             patch.object(operations, "card_guard_lock_is_free", side_effect=[False, False, True]) as lock_check, \
             patch.object(operations.time, "sleep", return_value=None):
            result = operations.wait_for_card_guard_release(
                self.config, 1, 987654, str(self.gpu1_guard_out), 2)
        self.assertEqual(result["state"], "released")
        self.assertEqual(result["lock_path"], str(path))
        self.assertEqual(process_check.call_count, 3)
        self.assertEqual(lock_check.call_count, 3)

    def test_gpu1_retry_with_closed_socket_still_waits_old_guard_lock(self):
        row = next(row for row in self.config["workers"]["generators"] if row["gpu"] == 1)
        row["legacy_socket"] = str(Path(self.temp.name) / "already-closed.sock")
        release = {"state": "released", "gpu": 1, "guard_pid": 987654}
        with patch.object(operations, "wait_for_card_guard_release", return_value=release) as wait:
            result = operations._upgrade_legacy_gpu1(self.config, row, 10)
        self.assertEqual(result, release)
        wait.assert_called_once_with(self.config, 1, 987654,
                                     str(self.gpu1_guard_out), 10)

    def test_worker_readiness_fails_fast_with_guard_log_tail(self):
        row = next(row for row in self.config["workers"]["generators"] if row["gpu"] == 4)
        recipe = operations.worker_recipe(row, self.config)
        log = Path(self.temp.name) / "failed-guard.log"
        log.write_text("load was refused\nper-card lock is held\n")

        class ExitedGuard:
            returncode = 1

            def poll(self):
                return 1

        with patch.object(operations, "get_worker_status", side_effect=AssertionError("must fail before socket polling")):
            with self.assertRaisesRegex(operations.OperationsError, "guard exited 1") as raised:
                operations._wait_worker_ready(row, self.config, recipe, 10,
                                              guard_process=ExitedGuard(), guard_log=log)
        self.assertIn("per-card lock is held", str(raised.exception))

    def test_legacy_ref544_adoption_records_capability_and_never_launches(self):
        row = next(row for row in self.config["workers"]["generators"] if row["gpu"] == 0)
        expected = operations.worker_recipe(row, self.config)
        identity = {"gpu_uuid": row["uuid"], "source_path": "/old/daemon.py",
                    "source_sha256": "old-source-sha",
                    "asset_receipt_verified": {
                        "base": {"sha256": expected["base_sha256"]},
                        "adapter": {"sha256": expected["lora_sha256"]},
                    }}
        reply = {"ok": True, "stats": {"gpu": 0, "pid": 1234,
                 "profile": "larry-ref544", "loaded": True, "stage": "ready",
                 "profile_identity": identity, "busy_task_id": None}}
        device = {"gpu": 0, "uuid": row["uuid"], "pci_bus_id": "00000000:01:00.0",
                  "temperature_c": 40, "free_mib": 4000, "power_limit_w": 300,
                  "ecc_uncorrected_volatile": 0}
        with patch.object(Path, "is_socket", return_value=True), \
             patch.object(operations, "rpc", return_value=reply), \
             patch.object(operations, "numa_node_for", return_value=0), \
             patch.object(operations.subprocess, "Popen", side_effect=AssertionError("adoption must not launch")):
            outcome = operations.start_one(row, self.config, 1,
                                           devices_fn=lambda: {0: device}, ddr_fn=lambda: 9000)
        self.assertEqual(outcome["action"], "adopted")
        self.assertFalse(outcome["owned_by_operations"])
        self.assertEqual(outcome["capability_limit"]["max_seconds"], 5)
        state = operations.read_json(operations.row_state_path(self.config, row))
        self.assertFalse(state["owned"])
        self.assertEqual(state["max_frames"], 124)
        reply["stats"].update(stage="sampling", busy_task_id="existing-request")
        with patch.object(Path, "is_socket", return_value=True), \
             patch.object(operations, "rpc", return_value=reply):
            live = operations.worker_health(row, self.config, device)
        self.assertEqual(live["state"], "ready")
        self.assertFalse(live["available"])
        self.assertEqual(live["busy_task_id"], "existing-request")

    def test_worker_recipe_rejects_cross_base_or_lora_family(self):
        row = next(row for row in self.config["workers"]["generators"] if row["gpu"] == 4)
        original = self.config["profiles"]["larry-ref544"]["defaults"]["video_shift"]
        self.config["profiles"]["larry-ref544"]["defaults"]["video_shift"] = 13.0
        with self.assertRaisesRegex(ValueError, "not a single compatible"):
            operations.worker_recipe(row, self.config)
        self.config["profiles"]["larry-ref544"]["defaults"]["video_shift"] = original


if __name__ == "__main__":
    unittest.main()

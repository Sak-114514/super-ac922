#!/usr/bin/env python3
"""CPU-only GPU5 FastH3 T2VA spool service with per-job guarded one-shot runs.

The service itself never imports Torch or initializes CUDA. It claims one root
queue job at a time, starts the physical-GPU5 guard for exactly that job, then
records DONE/FAILED with both the guard and sampler evidence paths. Model weights
are loaded and released in each child process (`loaded` remains false here).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

PROFILE_ID = "fasth3-t2v"
GPU = 5
GPU_UUID = "GPU-d3558623-deca-c702-3cc0-01b4aa9c667a"
DEFAULT_ROOT = Path("/home/debian/research/h3-fleet-20261102/fasth3")
DEFAULT_PYTHON = Path("/home/user1/ac922-video-a14b-research-20261024/venv/bin/python")
DEFAULT_GUARD = Path("/home/debian/research/h3-fleet-20261102/control/fleet_guard.py")
DEFAULT_CANDIDATE = Path("/home/debian/research/h3-fleet-20261102/fasth3/candidate")
DEFAULT_SPOOL = Path("/dev/shm/resident-gpu5-fasth3")
DEFAULT_SOCKET = Path("/dev/shm/resident-gpu5-fasth3.sock")
BASE_SHA = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
ADAPTER_SHA = "4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12"
MIN_DISK_FREE_BYTES = 24 << 30


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _gpu_free_mib() -> float | None:
    """Read physical GPU5 free memory without creating a CUDA context."""
    try:
        value = subprocess.check_output(
            ["nvidia-smi", "-i", GPU_UUID, "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True, timeout=5).strip().splitlines()[0]
        return float(value)
    except Exception:
        return None


def readiness(root: Path, adapter: Path, q4_map: Path, prepared: Path,
              assets: Path) -> tuple[bool, str, dict[str, Any]]:
    binding: dict[str, Any] = {
        "assets_verified": False,
        "tables_verified": False,
        "receipt_path": str(assets),
        "receipt_sha256": None,
        "prepared_manifest_path": str(prepared),
        "prepared_manifest_sha256": None,
        "root_base_receipt_path": None,
        "root_base_receipt_sha256": None,
        "asset_verification_scope": (
            "receipt-bound publisher/full-file SHA evidence plus current path/size; "
            "the 11.4 GB base is not re-read during service startup"),
    }
    try:
        dit = root / "assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf"
        expected = {
            "dit": (dit, 11_420_663_904, BASE_SHA),
            "adapter": (adapter, 1_485_626_152, ADAPTER_SHA),
        }
        for name, (path, size, digest) in expected.items():
            if not path.is_file() or path.stat().st_size != size:
                return False, f"{name}_not_ready", binding
        if not q4_map.is_file() or not prepared.is_file():
            return False, "map_or_prepared_tables_not_ready", binding
        rec_path = assets
        if not rec_path.is_file():
            return False, "cpu_asset_receipt_missing", binding
        binding["receipt_sha256"] = _sha(rec_path)
        rec = json.loads(rec_path.read_text())
        if rec.get("status") != "CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED":
            return False, "cpu_asset_receipt_not_pass", binding
        if rec.get("profile_id") != PROFILE_ID or rec.get("base_branch") != "FL2VA":
            return False, "cpu_asset_receipt_wrong_profile_or_branch", binding

        # Bind the large base to the already verified, small root receipt. This
        # avoids an 11.4 GB startup reread while rejecting stale or wrong-branch
        # receipts and confirms the staged file still has the recorded size.
        root_receipt = Path(rec.get("root_base_receipt", ""))
        binding["root_base_receipt_path"] = str(root_receipt)
        expected_root_receipt_sha = rec.get("root_base_receipt_sha256")
        if (not root_receipt.is_file() or not isinstance(expected_root_receipt_sha, str)
                or _sha(root_receipt) != expected_root_receipt_sha):
            return False, "root_base_receipt_missing_or_changed", binding
        root_rec = json.loads(root_receipt.read_text())
        if (root_rec.get("status") != "FULL_FILE_SHA256_VERIFIED"
                or root_rec.get("sha256") != BASE_SHA
                or root_rec.get("bytes") != expected["dit"][1]
                or root_rec.get("repo") != "leejet/MiniMax-H3-GGUF"):
            return False, "root_base_receipt_not_verified_for_fl2va", binding
        binding["root_base_receipt_sha256"] = expected_root_receipt_sha

        # Verify the prepared tables from their manifest. The manifest itself
        # is a small binding; each of its four runtime artifacts is hashed here.
        prepared_manifest_sha = _sha(prepared)
        binding["prepared_manifest_sha256"] = prepared_manifest_sha
        if (Path(rec.get("prepared_table_manifest", "")).resolve() != prepared.resolve()
                or rec.get("prepared_table_manifest_sha256") != prepared_manifest_sha):
            return False, "prepared_manifest_receipt_mismatch", binding
        table_manifest = json.loads(prepared.read_text())
        if (table_manifest.get("adapter_sha256") != ADAPTER_SHA
                or table_manifest.get("adapter_sha_verified_full_file") is not True
                or Path(table_manifest.get("adapter_path", "")).resolve()
                != adapter.resolve()):
            return False, "prepared_manifest_adapter_identity_mismatch", binding
        artifacts = table_manifest.get("artifacts") or {}
        if not artifacts:
            return False, "prepared_manifest_has_no_artifacts", binding
        table_root = prepared.parent
        for name, artifact in artifacts.items():
            artifact_path = table_root / name
            if (not artifact_path.is_file()
                    or artifact_path.stat().st_size != int(artifact.get("bytes", -1))
                    or _sha(artifact_path) != artifact.get("sha256")):
                return False, f"prepared_artifact_not_verified:{name}", binding
        binding["tables_verified"] = True

        inventory = rec.get("fl2va_pruned_index", {})
        expected_index = Path(__file__).resolve().parent.parent / "fl2va-pruned-index.json"
        if (inventory.get("q4_map_type_shape_match") is not True
                or inventory.get("tensor_count") != 532
                or Path(inventory.get("path", "")).resolve() != expected_index.resolve()
                or not expected_index.is_file()
                or inventory.get("sha256") != _sha(expected_index)):
            return False, "fl2va_inventory_not_bound_to_q4_map", binding
        for name, (path, _size, digest) in expected.items():
            record = rec.get("files", {}).get(name, {})
            if Path(record.get("path", "")).resolve() != path.resolve() or record.get("sha256") != digest:
                return False, f"cpu_asset_receipt_{name}_mismatch", binding
            if int(record.get("bytes", -1)) != path.stat().st_size:
                return False, f"cpu_asset_receipt_{name}_size_mismatch", binding
        q4_record = rec.get("files", {}).get("q4_map", {})
        if (Path(q4_record.get("path", "")).resolve() != q4_map.resolve()
                or q4_record.get("sha256") != _sha(q4_map)):
            return False, "cpu_asset_receipt_q4_map_mismatch", binding
        if int(q4_record.get("bytes", -1)) != q4_map.stat().st_size:
            return False, "cpu_asset_receipt_q4_map_size_mismatch", binding
        adapter_record = rec.get("files", {}).get("adapter", {})
        if (Path(adapter_record.get("path", "")).resolve() != adapter.resolve()
                or adapter_record.get("sha256") != ADAPTER_SHA
                or int(adapter_record.get("bytes", -1)) != adapter.stat().st_size):
            return False, "cpu_asset_receipt_adapter_mismatch", binding
        binding["assets_verified"] = True
        return True, "ok", binding
    except Exception as exc:
        return False, f"readiness_error:{type(exc).__name__}:{exc}", binding


def validate_envelope(env: dict[str, Any]) -> dict[str, Any]:
    task_id = env.get("task_id", env.get("id"))
    if not isinstance(task_id, str) or not (1 <= len(task_id) <= 128):
        raise ValueError("bad task_id")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", task_id) or ".." in task_id:
        raise ValueError("task_id contains unsafe path characters")
    profile = env.get("profile_id") or env.get("profile")
    params = env.get("params") or {}
    profile = profile or params.get("profile_id")
    if profile not in (None, PROFILE_ID):
        raise ValueError(f"wrong profile: {profile!r}")
    if env.get("type") not in (None, "t2_sample"):
        raise ValueError(f"unsupported job type: {env.get('type')!r}")
    task = str(env.get("task", env.get("task_branch", "T2VA"))).upper()
    if task not in ("T2V", "T2VA"):
        raise ValueError(f"unsupported FastH3 task: {task!r}")
    steps = env.get("steps", params.get("steps", env.get("nfe", params.get("nfe", 4))))
    if isinstance(steps, bool) or int(steps) != 4:
        raise ValueError("FastH3 Dense4 T2VA requires exactly four denoiser forwards")
    width = env.get("width", params.get("width", 1344))
    height = env.get("height", params.get("height", 768))
    if isinstance(width, bool) or isinstance(height, bool) or (int(width), int(height)) != (1344, 768):
        raise ValueError("the current FastH3 T2VA candidate is pinned to 1344x768")
    meta = env.get("meta") or {}
    seed = env.get("seed", params.get("seed", meta.get("seed", 42)))
    if isinstance(seed, bool) or int(seed) != 42:
        raise ValueError("this frozen FastH3 T2VA bundle profile is pinned to seed 42")
    refs = env.get("references", env.get("ordered", []))
    if refs != [] or int(env.get("reference_count", 0)) != 0:
        raise ValueError("FastH3 T2VA requires zero reference images")
    for key in ("bundle", "refined_context", "refiner_manifest", "output_dir"):
        value = env.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    if Path(env["output_dir"]).exists():
        raise FileExistsError("requested output_dir already exists")
    output_parent = Path(env["output_dir"]).parent
    if not output_parent.exists() or shutil.disk_usage(output_parent).free < MIN_DISK_FREE_BYTES:
        raise OSError("server disk free space is below the 24 GiB floor or output parent is missing")
    for name in ("sampler-manifest.json", "packed_input.bin", "model_input.bin",
                 "text_tags.bin", "ref-latents.json"):
        path = Path(env["bundle"]) / name
        if not path.is_file():
            raise FileNotFoundError(path)
    for key in ("refined_context", "refiner_manifest"):
        if not Path(env[key]).is_file():
            raise FileNotFoundError(env[key])
    return {**env, "task_id": task_id, "profile_id": PROFILE_ID, "params": params}


class Service:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.jobs_root = args.spool_root / "jobs"
        for name in ("NEW", "CLAIMED", "DONE", "FAILED"):
            (self.jobs_root / name).mkdir(parents=True, exist_ok=True)
        self.log_root = args.spool_root / "logs"
        self.log_root.mkdir(parents=True, exist_ok=True)
        self.sock_path = args.sock_path
        self.state_lock = threading.RLock()
        self.state = {
            "service": "fasth3-t2v", "profile": PROFILE_ID,
            "profile_id": PROFILE_ID, "pid": os.getpid(), "gpu": GPU,
            "gpu_uuid": GPU_UUID, "stage": "initializing", "loaded": False,
            "available": False, "execution_mode": "guarded-oneshot",
            "started_ts": time.time(), "busy_task_id": None,
            "jobs_completed": 0, "jobs_failed": 0, "shutdown_requested": False,
            "fatal": None,
        }
        self.stop = threading.Event()
        self.server: socket.socket | None = None
        self.status_path = args.spool_root / "LIVE.json"
        self.heartbeat_path = args.spool_root / "heartbeat.json"
        self.process_marker_path = args.spool_root / "process-marker.json"
        self.available, self.readiness_reason, binding = readiness(
            args.root, args.adapter, args.q4_map, args.prepared, args.cpu_assets)
        self.state.update(stage="ready" if self.available else "disabled",
                          available=self.available,
                          readiness_reason=self.readiness_reason,
                          assets_verified=binding["assets_verified"],
                          tables_verified=binding["tables_verified"],
                          receipt_path=binding["receipt_path"],
                          receipt_sha256=binding["receipt_sha256"],
                          prepared_manifest_path=binding["prepared_manifest_path"],
                          prepared_manifest_sha256=binding["prepared_manifest_sha256"],
                          root_base_receipt_path=binding["root_base_receipt_path"],
                          root_base_receipt_sha256=binding["root_base_receipt_sha256"],
                          asset_verification_scope=binding["asset_verification_scope"])

    def snapshot(self) -> dict[str, Any]:
        with self.state_lock:
            result = dict(self.state)
        result.update({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "uptime_s": round(time.time() - result["started_ts"], 1),
                       "free_mib_now": _gpu_free_mib(),
                       "process_marker": str(self.process_marker_path),
                       "new_jobs": len(list((self.jobs_root / "NEW").glob("*.json"))),
                       "claimed_jobs": len(list((self.jobs_root / "CLAIMED").glob("*.json")))})
        return result

    def _handle_control(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(3.0)
            buf = b""
            request = None
            while len(buf) < (1 << 16):
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                line = buf.split(b"\n", 1)[0]
                try:
                    request = json.loads(line.decode())
                    break  # supports both one JSON object per connection and newline framing
                except json.JSONDecodeError:
                    continue
            if request is None:
                raise ValueError("control request ended before one complete JSON object")
            op = str(request.get("op", ""))
            if op == "ping":
                response = {"ok": True, "op": "pong", "profile": PROFILE_ID,
                            "profile_id": PROFILE_ID, "pid": os.getpid(),
                            "gpu": GPU, "available": self.available, "loaded": False,
                            "execution_mode": "guarded-oneshot"}
            elif op == "stats":
                response = {"ok": True, "stats": self.snapshot()}
            elif op == "shutdown":
                with self.state_lock:
                    self.state["shutdown_requested"] = True
                response = {"ok": True, "draining": True,
                            "note": "current guarded one-shot finishes; no resident model is loaded"}
                self.stop.set()
            else:
                response = {"ok": False, "error": "bad_op", "ops": ["ping", "stats", "shutdown"]}
            conn.sendall((json.dumps(response, allow_nan=False) + "\n").encode())
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n").encode())
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve_socket(self) -> None:
        if self.sock_path.exists():
            raise FileExistsError(f"refusing to unlink/replace existing control socket: {self.sock_path}")
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o660)
        server.listen(16)
        server.settimeout(0.5)
        self.server = server
        while not self.stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            threading.Thread(target=self._handle_control, args=(conn,), daemon=True).start()
        try:
            server.close()
        finally:
            try:
                self.sock_path.unlink()
            except OSError:
                pass

    def _heartbeat(self) -> None:
        atomic_json(self.status_path, self.snapshot())
        atomic_json(self.heartbeat_path, {"ts": time.time(), "daemon_pid": os.getpid(),
                                         "profile_id": PROFILE_ID, "gpu": GPU,
                                         "loaded": False, "available": self.available,
                                         "stage": self.state.get("stage"),
                                         "busy_task_id": self.state.get("busy_task_id")})

    def _claim(self) -> Path | None:
        for path in sorted((self.jobs_root / "NEW").glob("*.json")):
            claimed = self.jobs_root / "CLAIMED" / path.name
            try:
                os.replace(path, claimed)
                return claimed
            except FileNotFoundError:
                continue
        return None

    def _write_terminal(self, claimed: Path, status: str, payload: dict[str, Any]) -> None:
        record = {"v": 0, "task_id": payload.get("task_id", claimed.stem),
                  "profile_id": PROFILE_ID, "status": status,
                  "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "service_pid": os.getpid(), "execution_mode": "guarded-oneshot"}
        record.update(payload)
        target = self.jobs_root / status / claimed.name
        if target.exists():
            raise FileExistsError(f"terminal job receipt already exists; refusing to replace {target}")
        atomic_json(target, record)
        try:
            claimed.unlink()
        except FileNotFoundError:
            pass

    def _guard_argv(self, env: dict[str, Any], claimed: Path,
                    guard_dir: Path, runner_result: Path) -> list[str]:
        params = env["params"]
        cmd = [str(self.args.python), str(self.args.guard), "--gpu", "5",
               "--out", str(guard_dir), "--timeout", str(self.args.guard_timeout_s),
               "--ddr-launch-window-s", "0", "--orphan-tolerance-mib", str(self.args.orphan_tolerance_mib),
               "--job-marker-file", str(guard_dir / "job-markers.jsonl"),
               "--watch-source", str(self.args.candidate_root), "--",
               str(self.args.python), str(self.args.runner),
               "--job-json", str(claimed), "--guard-dir", str(guard_dir),
               "--runner-result", str(runner_result), "--gguf", str(self.args.root / "assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf"),
               "--adapter", str(self.args.adapter), "--q4-map", str(self.args.q4_map),
               "--prepared", str(self.args.prepared), "--python", str(self.args.python)]
        return cmd

    def _process_one(self, claimed: Path) -> None:
        task_id = claimed.stem
        guard_dir = self.args.guard_root / task_id
        runner_result = self.log_root / f"{task_id}.runner-result.json"
        log_path = self.log_root / f"{task_id}.guard.log"
        start = time.monotonic()
        try:
            env = validate_envelope(json.loads(claimed.read_text()))
            if not self.available:
                raise RuntimeError(f"assets_not_ready:{self.readiness_reason}")
            if guard_dir.exists() or runner_result.exists() or log_path.exists():
                raise FileExistsError("job evidence path already exists; refusing overwrite")
            guard_dir.parent.mkdir(parents=True, exist_ok=True)
            runner_cmd = self._guard_argv(env, claimed, guard_dir, runner_result)
            with self.state_lock:
                self.state.update(stage="sampling", busy_task_id=task_id)
            with log_path.open("x", encoding="utf-8") as stream:
                stream.write("$ " + " ".join(runner_cmd) + "\n")
                stream.flush()
                result = subprocess.run(runner_cmd, stdout=stream, stderr=subprocess.STDOUT,
                                        text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            guard_result_path = guard_dir / "guard-result.json"
            guard_result = json.loads(guard_result_path.read_text()) if guard_result_path.is_file() else {}
            runner_result_record = json.loads(runner_result.read_text()) if runner_result.is_file() else {}
            if result.returncode != 0:
                raise RuntimeError(f"gpu5_guarded_child_returncode:{result.returncode}")
            if guard_result.get("status") != "PASS":
                raise RuntimeError(f"gpu5_guard_status_not_pass:{guard_result.get('status')!r}")
            if runner_result_record.get("status") != "PASS":
                raise RuntimeError(f"t2va_runner_status_not_pass:{runner_result_record.get('status')!r}")
            job_record = {"task_id": task_id, "status": "DONE", "profile_id": PROFILE_ID,
                          "output_dir": env["output_dir"], "bundle": env["bundle"],
                          "guard_dir": str(guard_dir), "guard_result": str(guard_result_path),
                          "sampler_dir": runner_result_record.get("sampler_dir", env["output_dir"]),
                          "manifest_path": runner_result_record.get("manifest"),
                          "manifest": runner_result_record.get("manifest"),
                          "route_b_evidence": runner_result_record.get("route_b_evidence"),
                          "wall_s": round(time.monotonic() - start, 3),
                          "runner_result": str(runner_result)}
            self._write_terminal(claimed, "DONE", {"task_id": task_id, "job": job_record,
                                                     "guard_dir": str(guard_dir),
                                                     "output_dir": env["output_dir"],
                                                     "manifest_path": runner_result_record.get("manifest"),
                                                     "manifest": runner_result_record.get("manifest"),
                                                     "guard_status": "PASS",
                                                     "runner_result": runner_result_record})
            with self.state_lock:
                self.state["jobs_completed"] += 1
                self.state["busy_task_id"] = None
                self.state["stage"] = "ready" if self.available else "disabled"
                self.state["last_job"] = job_record
        except BaseException as exc:
            failure = {"task_id": task_id, "profile_id": PROFILE_ID,
                       "error_class": type(exc).__name__, "error": str(exc),
                       "traceback": traceback.format_exc(),
                       "guard_dir": str(guard_dir) if guard_dir.exists() else None,
                       "guard_result": str(guard_dir / "guard-result.json") if guard_dir.exists() else None,
                       "runner_result": str(runner_result) if runner_result.exists() else None,
                       "log": str(log_path) if log_path.exists() else None,
                       "wall_s": round(time.monotonic() - start, 3)}
            self._write_terminal(claimed, "FAILED", failure)
            with self.state_lock:
                self.state["jobs_failed"] += 1
                self.state["busy_task_id"] = None
                self.state["stage"] = "ready" if self.available else "disabled"
                self.state["last_failure"] = failure
        finally:
            self._heartbeat()

    def run(self) -> int:
        lock_path = self.args.spool_root / "service.lock"
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lock_fd)
            raise RuntimeError("another fasth3-t2v CPU service owns this spool")
        socket_thread = threading.Thread(target=self._serve_socket, name="fasth3-control", daemon=True)
        socket_thread.start()
        signal.signal(signal.SIGTERM, lambda *_: self.stop.set())
        signal.signal(signal.SIGINT, lambda *_: self.stop.set())
        marker = {"schema": "fasth3-t2v-process-marker-v1", "status": "RUNNING",
                  "profile": PROFILE_ID, "profile_id": PROFILE_ID,
                  "pid": os.getpid(), "gpu": GPU,
                  "gpu_uuid": GPU_UUID, "spool_root": str(self.args.spool_root),
                  "control_socket": str(self.sock_path), "loaded": False,
                  "execution_mode": "guarded-oneshot", "started_unix_s": self.state["started_ts"],
                  "stage": self.state["stage"], "available": self.available,
                  "assets_verified": self.state["assets_verified"],
                  "tables_verified": self.state["tables_verified"],
                  "receipt_path": self.state["receipt_path"],
                  "receipt_sha256": self.state["receipt_sha256"],
                  "prepared_manifest_path": self.state["prepared_manifest_path"],
                  "prepared_manifest_sha256": self.state["prepared_manifest_sha256"],
                  "source_script": str(Path(__file__).resolve()),
                  "source_sha256": _sha(Path(__file__).resolve())}
        atomic_json(self.process_marker_path, marker)
        self._heartbeat()
        print(json.dumps({"event": "service_start", **self.snapshot()}), flush=True)
        try:
            # On shutdown, stop accepting new control requests, finish the
            # current child, then consume all jobs already atomically queued.
            while True:
                claimed = self._claim()
                if claimed is None:
                    if self.stop.is_set():
                        break
                    self._heartbeat()
                    self.stop.wait(1.0)
                    continue
                self._process_one(claimed)
        finally:
            self.stop.set()
            if self.server is not None:
                try:
                    self.server.close()
                except OSError:
                    pass
            socket_thread.join(timeout=3)
            self.sock_path.unlink(missing_ok=True)
            with self.state_lock:
                self.state["stage"] = "stopped"
                self.state["busy_task_id"] = None
            marker.update(status="STOPPED", stopped_unix_s=time.time())
            atomic_json(self.process_marker_path, marker)
            self._heartbeat()
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--spool-root", type=Path, default=DEFAULT_SPOOL)
    p.add_argument("--sock-path", type=Path, default=DEFAULT_SOCKET)
    p.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    p.add_argument("--guard", type=Path, default=DEFAULT_GUARD)
    p.add_argument("--runner", type=Path, default=DEFAULT_CANDIDATE / "runtime/fasth3_t2v_gpu5_once.py")
    p.add_argument("--candidate-root", type=Path, default=DEFAULT_CANDIDATE)
    p.add_argument("--guard-root", type=Path, default=DEFAULT_ROOT / "guards")
    p.add_argument("--adapter", type=Path, default=Path("/home/debian/research/20261028/h3-three-gpu-replica/official-fasth3-4step-20261031/weights/dense-datafree/adapter_model.safetensors"))
    p.add_argument("--q4-map", type=Path, default=Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json"))
    p.add_argument("--prepared", type=Path, default=DEFAULT_ROOT / "prepared-fl2va-t2va-dense4/manifest.json")
    p.add_argument("--cpu-assets", type=Path, default=DEFAULT_CANDIDATE / "CPU_ASSETS_FL2VA_T2VA.json")
    p.add_argument("--guard-timeout-s", type=int, default=7200)
    p.add_argument("--orphan-tolerance-mib", type=int, default=1024)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.python, args.guard, args.runner, args.root, args.adapter,
                 args.q4_map, args.prepared, args.cpu_assets, args.candidate_root):
        if not path.exists():
            print(json.dumps({"status": "disabled", "missing": str(path),
                              "profile_id": PROFILE_ID}), file=sys.stderr, flush=True)
            return 2
    return Service(args).run()


if __name__ == "__main__":
    raise SystemExit(main())

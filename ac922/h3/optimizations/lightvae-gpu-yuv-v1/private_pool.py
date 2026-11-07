#!/usr/bin/env python3
"""Resident GPU2 LightVAE worker pool (2026-11-02, resident-services-20261102).

Module B / C-P1 part 1. Holds the existing pinned worker
(lightvae-sm70/lightvae_sm70_worker.py) as a LONG-LIVED child process: the
worker already speaks a multi-request JSONL stdin/stdout protocol ("one model
load, JSONL requests on stdin/stdout"), so residency = spawn once at boot,
validate the READY contract (weights sha + compute capability 7.0), then
forward one request line per job and relay the worker's single result line.

Private variant of the existing pool. A request-level decoder error is
returned once and is never retried. A worker-process crash may use one restart
for the next queued request. This copy does not replace the online service.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

LIGHT_PY = "/home/user1/ac922-h3-lightvae-20261025/venv/bin/python"
WORKER_PATH = Path("/home/debian/research/h3-service/optimizations/lightvae-gpu-yuv-v1/lightvae_worker.py")
DEFAULT_WEIGHTS = Path("/home/user1/ac922-h3-lightvae-20261025/weights/lightvae-lite-h3-decoder.safetensors")
DEFAULT_SOURCE_ROOT = Path("/home/user1/ac922-h3-lightvae-20261025/sources/upstream_lightvae")
WEIGHTS_SHA256 = "d060ad616a33f422fcb8395f525d6d71185b5ddb3e016b31cc210ba2c9c06ee9"
WORKER_ENV_EXTRA = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": "/home/debian/ac922-vllm/1Cat-vLLM/flash-attention-v100:"
                  "/home/debian/h3-clipproj-interop-20261028/lightvae-sm70",
}

g_shutdown = 0
OOM_MARKERS = ("out of memory", "cuda_error_out_of_memory", "cuda out of memory")


def on_signal(_signum, _frame):
    global g_shutdown
    g_shutdown = 1


class WorkerDied(Exception):
    pass


def is_oom(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in OOM_MARKERS)


class Pool:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.proc: subprocess.Popen | None = None
        self.spawns = 0
        self.jobs_done = 0
        self.jobs_failed = 0
        self.busy = ""
        self.ready_contract: dict | None = None
        self.restart_used = False
        self.worker_stderr_path: Path | None = None

    def _spawn(self) -> subprocess.Popen:
        if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
            raise RuntimeError("LightVAE worker may run only inside the parent GPU guard")
        env = dict(os.environ)
        env.update(WORKER_ENV_EXTRA)
        self.spawns += 1
        err_path = self.log_dir / f"lightvae-worker-{time.strftime('%Y%m%d-%H%M%S')}-{self.spawns}.stderr.log"
        self.worker_stderr_path = err_path
        errf = open(err_path, "wb")
        argv = [LIGHT_PY, str(WORKER_PATH), "--weights", str(DEFAULT_WEIGHTS),
                "--expected-weights-sha256", WEIGHTS_SHA256,
                "--source-root", str(DEFAULT_SOURCE_ROOT),
                "--device", "cuda:0", "--input-already-denormalized"]
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=errf, text=True, bufsize=1, env=env)
        print(f"LIGHTVAE_POOL_SPAWN pid={self.proc.pid} attempt={self.spawns} stderr={err_path}", flush=True)

    def ensure_ready(self, timeout_s: float = 600.0) -> dict:
        """Spawn if needed and wait for the pinned READY line."""
        if self.proc is None:
            self._spawn()
        assert self.proc is not None and self.proc.stdout is not None
        if self.ready_contract is not None and self.proc.poll() is None:
            return self.ready_contract
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                code = self.proc.poll()
                raise WorkerDied(f"worker exited before READY (code={code}); see pool logs")
            line = line.strip()
            if not line:
                continue
            ready = json.loads(line)
            if (ready.get("type") != "ready" or ready.get("status") != "READY"
                    or ready.get("weights_sha256") != WEIGHTS_SHA256
                    or ready.get("compute_capability") != "7.0"):
                raise RuntimeError(f"worker does not match pinned V100 contract: {ready}")
            self.ready_contract = ready
            print("LIGHTVAE_POOL_READY", json.dumps(ready), flush=True)
            return ready
        raise WorkerDied("timeout waiting for worker READY")

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _recover_once(self) -> bool:
        if self.restart_used:
            return False
        self.restart_used = True
        self.kill()
        self._spawn()
        self.ensure_ready()
        return True

    def _crash_message(self) -> str:
        if self.worker_stderr_path is None or not self.worker_stderr_path.is_file():
            return "worker exited before returning a result"
        try:
            with self.worker_stderr_path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                stream.seek(max(0, size - 65536))
                return stream.read().decode(errors="replace")
        except OSError:
            return "worker exited; stderr could not be read"

    def decode(self, request: dict) -> dict:
        """Never repeat a decode request; recover a crashed child once for later jobs."""
        if not self._alive():
            if self.proc is not None and self.restart_used:
                self.jobs_failed += 1
                raise WorkerDied("LightVAE worker is down; its one restart was already used")
            try:
                if self.proc is not None:
                    # Never replay the job that observed the crash; this
                    # restart is for the newly dequeued request.
                    self._recover_once()
                else:
                    self._spawn()
                    self.ensure_ready()
            except Exception as exc:
                self.jobs_failed += 1
                raise WorkerDied(f"LightVAE worker unavailable: {exc}") from exc

        try:
            self.ensure_ready()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except Exception as exc:
            self.jobs_failed += 1
            raise WorkerDied(f"LightVAE request transport failed; request was not replayed: {exc}") from exc

        if not line:
            message = self._crash_message()
            self.jobs_failed += 1
            if is_oom(message):
                raise WorkerDied("LightVAE worker exited after OOM; request failed and was not replayed")
            if self.proc is not None and self.proc.poll() is not None and not self.restart_used:
                try:
                    self._recover_once()
                    print("LIGHTVAE_WORKER_RECOVERED_FOR_NEXT_JOB", flush=True)
                except Exception as exc:
                    print(f"LIGHTVAE_WORKER_RECOVERY_FAILED {type(exc).__name__}: {exc}", flush=True)
            raise WorkerDied("LightVAE worker exited; this request failed and was not replayed")

        try:
            result = json.loads(line)
        except json.JSONDecodeError as exc:
            self.jobs_failed += 1
            raise WorkerDied(f"LightVAE worker returned invalid JSON: {exc}") from exc
        if result.get("type") != "result" or result.get("status") != "PASS":
            self.jobs_failed += 1
            reason = json.dumps(result, ensure_ascii=False)
            # A deterministic/OOM request failure leaves the healthy service
            # alive and is never retried with the same bad payload.
            raise RuntimeError(f"LightVAE request failed without retry: {reason}")
        self.jobs_done += 1
        return result

    def kill(self) -> None:
        self.ready_contract = None
        if self.proc is not None:
            try:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=30)
            except Exception:
                pass
            self.proc = None

    def shutdown(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            assert self.proc.stdin is not None
            try:
                self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline() if self.proc.stdout else ""
                ack = json.loads(line) if line.strip() else {}
                if ack.get("type") != "shutdown" or ack.get("status") != "ACK":
                    raise RuntimeError(f"shutdown not acked: {ack}")
                self.proc.stdin.close()
                if self.proc.wait(timeout=60) != 0:
                    raise RuntimeError("worker exited unsuccessfully after shutdown")
            finally:
                self.proc = None


def serve(pool: Pool, sock_path: str) -> int:
    t_start = time.perf_counter()
    listen_fd = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listen_fd.settimeout(2.0)
    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        pass
    listen_fd.bind(sock_path)
    listen_fd.listen(4)
    pool.ensure_ready()
    print("LIGHTVAE_POOL_LOAD_DONE", json.dumps(
        {"load_wall_s": round(time.perf_counter() - t_start, 1)}), flush=True)
    print("LIGHTVAE_POOL_SERVING", json.dumps({"sock": sock_path, "spawns": pool.spawns}), flush=True)
    while not g_shutdown:
        try:
            conn, _ = listen_fd.accept()
        except socket.timeout:
            continue
        with conn:
            conn.settimeout(1800.0)
            body = b""
            while b"\n" not in body and len(body) < (1 << 20):
                chunk = conn.recv(65536)
                if not chunk:
                    break
                body += chunk
            line = body.split(b"\n", 1)[0].decode(errors="replace").strip()
            reply: dict = {"ok": False, "error": "bad_request"}
            t0 = time.perf_counter()
            try:
                req = json.loads(line) if line else {}
                op = req.get("op")
                if op == "ping":
                    reply = {"v": 1, "op": "ping_result", "ok": True, "stage": "ready"}
                elif op == "stats":
                    reply = {"v": 1, "op": "stats_result", "ok": True,
                             "stage": "draining" if g_shutdown else "ready",
                             "jobs_done": pool.jobs_done, "jobs_failed": pool.jobs_failed,
                             "worker_spawns": pool.spawns,
                             "worker_alive": pool._alive(), "busy": pool.busy}
                elif op == "shutdown":
                    globals()["g_shutdown"] = 1
                    reply = {"v": 1, "op": "shutdown_ack", "ok": True}
                elif op == "decode":
                    request = req.get("request")
                    if not isinstance(request, dict):
                        raise ValueError("decode needs a request object")
                    pool.busy = str(request.get("output_mp4", "decode"))
                    result = pool.decode(request)
                    reply = {"v": 1, "op": "decode_result", "ok": True, "worker_result": result,
                             "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
                    pool.busy = ""
                else:
                    reply = {"v": 1, "op": "error", "ok": False, "error": "unknown_op"}
            except Exception as exc:
                pool.busy = ""
                reply = {"v": 1, "op": "decode_error", "ok": False,
                         "error": f"{type(exc).__name__}: {exc}"}
                print("LIGHTVAE_POOL_JOB_FAIL", reply["error"], flush=True)
            try:
                conn.sendall((json.dumps(reply) + "\n").encode())
            except BrokenPipeError:
                print("LIGHTVAE_POOL_CLIENT_GONE", flush=True)
    try:
        pool.shutdown()
    except Exception as exc:
        print(f"LIGHTVAE_POOL_SHUTDOWN_WARN {exc}", flush=True)
        pool.kill()
    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        pass
    print("LIGHTVAE_POOL_STOPPED", json.dumps(
        {"jobs_done": pool.jobs_done, "jobs_failed": pool.jobs_failed,
         "g_shutdown": g_shutdown, "spawns": pool.spawns}), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sock", default="/dev/shm/lightvae-worker-gpu2.sock")
    parser.add_argument("--log-dir", default="/home/debian/research/resident-services-20261102/logs")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    pool = Pool(Path(args.log_dir))
    return serve(pool, args.sock)


if __name__ == "__main__":
    raise SystemExit(main())

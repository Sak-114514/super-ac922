#!/usr/bin/env python3
"""Per-card resident sampler service daemon (load once, serve many jobs).

Fork of ``full4_i2v_launcher_4step124f.py`` (lane-544p124f-v01, 2026-11-01):
the route-B interception (h3_block0 pdmd2_lora=None + adapter bind + fold
route B), the source/module-path discipline and the route-report checks are
byte-faithful to the one-shot launcher; the one-shot ``runpy`` trampoline is
replaced by a service loop around the resident probe fork
(``i2v_native1344_probe_4step124f_resident.py``: ``load_resident`` once, then
``sample_once`` per job).

Lifecycle (judgment form: console-film2r2.log):
  * started by ``guards/gpu{N}_guard.py --timeout 0 --daemon`` under
    ``numactl --cpunodebind=8 --membind=8`` with the judgment env set
    (PYTHONUNBUFFERED, OMP_NUM_THREADS=4, PYTORCH_CUDA_ALLOC_CONF,
    H3_Q4_RUNTIME, H3_I2V_BUNDLE/REFINED/REFINER_MANIFEST, judgment
    PYTHONPATH); the guard owns locks/GPU{N}.lock for the whole service life
    (see docs/GUARD-COMPAT.md for why guard-wraps-daemon was chosen over
    guard-wraps-load + nohup).
  * the Q4 GGUF load window is serialized world-wide through
    ``watcher/bringup_load_watcher.py hold`` (same lock/gate/settle as the
    judgment), started here as a fence subprocess that exits when the load
    completes; the global bringup lock is therefore held only for
    load+settle, not for the service life.
  * jobs arrive as spool envelopes (spool README section 7.1 semantics):
    /dev/shm/resident-gpu{N}/jobs/NEW/{task_id}.json atomically renamed to
    CLAIMED by this daemon, results written to DONE/FAILED. Heartbeat
    (5 s cadence) at /dev/shm/resident-gpu{N}/heartbeat.json.
  * control socket /dev/shm/resident-gpu{N}.sock (unix stream, one JSON line
    per connection): op = ping | stats | shutdown. shutdown drains: the
    current job finishes, the loop exits, CUDA arenas are released, sock and
    spool lock removed, exit code 0.

Budget discipline (unchanged floors): DDR >= 8192 MiB checked before every
job (plus the probe's per-step gates), GPU free floor 256 MiB via the probe's
safety-monitor-compatible _guard_free calls, deterministic failures are never
retried, anomalous jobs are isolated (per-job try/except, scratch reset), a
GPU OOM buys exactly one resident reload (empty_cache + reload), a second OOM
or a reload failure terminates the daemon with an on-disk fatal record.
Same-bundle+seed latent sha256 divergence across jobs is treated as resident
state pollution and terminates the daemon (exit 5).
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
import runpy
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
FLEET_CONTROL = Path("/home/debian/research/h3-fleet-20261102/control")
if str(FLEET_CONTROL) not in sys.path:
    sys.path.insert(0, str(FLEET_CONTROL))
from ddr_available import available_mib as fleet_ddr_available_mib  # noqa: E402

CANDIDATE_LAUNCHER = HERE / "i2v_sampler_launcher_4step124f_resident.py"
SIDECAR_SUFFIX = "-native1024-i2v-qcache-sm70-sidecar.json"
ROUTE_REPORT_NAME = "full4-124f-i2v-route-b.json"
SERVICE_SUMMARY_NAME = "resident-service-summary.json"
JOB_RESULT_NAME = "job-result.json"
SERVICE_NFE = int(os.environ.get("H3_STEPS", "4"))   # 2026-11-02: NFE env-bound (default 4 = baseline)
# The resident's H3_STEPS value is a per-job default; request NFE overrides it.
_FOLDS_PER_CALL = 50
SERVICE_PROFILE = os.environ.get("H3_PROFILE")
RECIPE_FILE = Path(os.environ.get(
    "H3_PROFILE_FILE", "/home/debian/research/h3-fleet-20261102/recipes.json"))
FLEET_FILE = Path(os.environ.get(
    "H3_FLEET_FILE", "/home/debian/research/h3-fleet-20261102/fleet.json"))
ASSET_RECEIPT = Path(os.environ.get(
    "H3_ASSET_RECEIPT", "/home/debian/research/h3-fleet-20261102/var/actual-asset-hashes.json"))
DEFAULT_Q4_MAP = Path(
    "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json")
WATCHER_HOLD = HERE / "fleet_bringup_load_watcher.py"
PYTHON = sys.executable

EXIT_OK = 0
EXIT_LOAD_FAILED = 2
EXIT_OOM_FATAL = 3
EXIT_CONSECUTIVE_FAULTS = 4
EXIT_DETERMINISM_FATAL = 5
FLEET_DDR_MODE = "free_plus_clean_active_inactive_file_cache"
MIN_DDR_BOUND_MIB = 8192


class FatalService(Exception):
    def __init__(self, code: int, reason: str, detail: str = ""):
        super().__init__(f"[{code}] {reason}: {detail}")
        self.code = code
        self.reason = reason
        self.detail = detail


def _bind_one_fleet_ddr_snapshot(module: Any, available_mib_fn) -> None:
    """Override one private helper instance while retaining the old estimate."""
    snapshot = getattr(module, "_ddr_gate_snapshot", None)
    if not callable(snapshot):
        raise TypeError("private sampler helper does not expose _ddr_gate_snapshot")
    if getattr(snapshot, "_h3_fleet_ddr_mode", None) == FLEET_DDR_MODE:
        return

    def fleet_snapshot() -> dict[str, Any]:
        payload = snapshot()
        if not isinstance(payload, dict):
            raise TypeError("private DDR snapshot must return a dictionary")
        conservative = payload.get("conservative_available_bound_mib",
                                   payload.get("available_bound_mib"))
        payload["conservative_available_bound_mib"] = conservative
        payload["available_bound_mib"] = float(available_mib_fn())
        payload["mode"] = FLEET_DDR_MODE
        return payload

    fleet_snapshot._h3_fleet_ddr_mode = FLEET_DDR_MODE
    module._ddr_gate_snapshot = fleet_snapshot


def _bind_private_fleet_ddr_accounting(base_module: Any,
                                       available_mib_fn=fleet_ddr_available_mib) -> None:
    """Bind the fleet measure to the private BASE snapshot the probe calls.

    The current underlying CORE module has no DDR snapshot entry point; all
    sampler DDR gates call BASE._ddr_gate_snapshot directly. Do not invent or
    require a CORE gate that is not part of the real execution path.
    """
    _bind_one_fleet_ddr_snapshot(base_module, available_mib_fn)


for path in (HERE,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import h3_fold_fa1_ab_runtime as ab_runtime  # noqa: E402
from h3_fourstep_schedule_gate import resolve_nfe  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _adapter_loader_for_profile(profile: dict[str, Any]) -> str:
    name = Path(profile["lora"]["path"]).name
    if (name == "minimax_h3_turbo_v4_step600_ema.safetensors"
            and profile.get("profile_lora_kind") in (None, "larry_v4_600")):
        # Native loader lives beside the frozen author schedule and static
        # fold mapping; the Comfy node is deliberately not used by this lane.
        return str(Path(__file__).resolve().parent.parent / "folding.py")
    if name == "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors":
        return "/home/debian/research/resident-services-20261102/portrait-t2v/loader-8step/adapter_ref2v_8step_v1.py"
    if name == "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors":
        return "/home/debian/research/prod-launch-phase2-20261101/lane-544p124f-v01/runtime/adapter_ref2v_4step.py"
    raise ValueError(f"no approved Ref2VA loader for LoRA artifact {name}")


def check_asset_receipt(profile: dict[str, Any]) -> dict[str, Any]:
    """Bind only this worker's approved GGUF and LoRA to the hashed receipt."""
    receipt = json.loads(ASSET_RECEIPT.read_text())
    rows = receipt if isinstance(receipt, list) else receipt.get("assets", [])
    checked = {}
    for name, asset_key in (("base", "base"), ("adapter", "lora")):
        asset = profile[asset_key]
        approved = Path(asset["path"]).resolve(strict=True)
        row = next((item for item in rows if
                    Path(item.get("resolved", item.get("path", ""))).resolve() == approved),
                   None)
        if row is None:
            raise RuntimeError(f"asset receipt has no entry for profile {name}: {approved}")
        st = approved.stat()
        expected = {"bytes": int(row["bytes"]), "sha256": asset["sha256"]}
        if row.get("sha256") != expected["sha256"]:
            raise RuntimeError(f"recipe {name} SHA disagrees with the asset receipt")
        if st.st_size != expected["bytes"] or st.st_ino != int(row["inode"]):
            raise RuntimeError(f"profile {name} file identity changed after its asset receipt")
        checked[name] = {"path": str(approved), "bytes": st.st_size,
                         "inode": st.st_ino, "sha256": expected["sha256"]}

    q4_map = Path(profile.get(
        "q4_map", "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json"
    )).resolve(strict=True)
    if sha256_file(q4_map) != "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a":
        raise RuntimeError("profile Q4 tensor map SHA changed")
    checked["q4_map"] = {"path": str(q4_map), "bytes": q4_map.stat().st_size,
                         "sha256": "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a"}
    return checked


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _force_candidate_module_paths(candidate_launcher: Any) -> list[Path]:
    ordered = [Path(path).resolve() for path in candidate_launcher._module_paths()]
    if not ordered or ordered[0] != HERE.resolve():
        raise RuntimeError(f"candidate directory is not first in module search order: {ordered}")
    ordered_strings = [str(path) for path in ordered]
    sys.path[:] = ordered_strings + [item for item in sys.path if item not in set(ordered_strings)]
    return ordered


def _expected_fa_calls_b(sequence_tokens: int, chunk_tokens: int = 512,
                          nfe: int = SERVICE_NFE) -> int:
    """Estimate route-B calls from the completed sampler manifest's sequence size."""
    import math
    if type(sequence_tokens) is not int or sequence_tokens <= 0:
        raise ValueError("sequence_tokens must be a positive integer")
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be a positive integer")
    if type(nfe) is not int or nfe <= 0:
        raise ValueError("nfe must be a positive integer")
    return nfe * 50 * math.ceil(sequence_tokens / chunk_tokens)


def _install_block0_intercept(stats: dict[str, Any]) -> dict[str, Any]:
    """full4's intercept_every_block, installed directly on ``h3_block0`` for
    the whole service life (the one-shot installed it around the probe's
    runpy ``__main__`` execution; the resident service binds the intercepted
    forward_h3_block0 into the probe namespace by running the probe module
    top-level AFTER this patch)."""
    import h3_block0
    import fold_fa1_support as support_local
    original_forward = h3_block0.forward_h3_block0

    def intercept_every_block(*forward_args: Any, **forward_kwargs: Any) -> Any:
        if forward_kwargs.get("lora") is not None:
            stats["lora_none_violations"] += 1
            raise RuntimeError("nativekeys lora unexpectedly non-None at interception")
        adapter = forward_kwargs.get("pdmd2_lora")
        if adapter is None:
            raise RuntimeError("selected native adapter (pdmd2_lora) missing from the real call")
        support_local.bind_current_adapter(adapter)
        forward_kwargs["pdmd2_lora"] = None
        stats["forward_h3_block0_calls"] += 1
        stats["pdmd2_lora_dropped"] += 1
        return original_forward(*forward_args, **forward_kwargs)

    h3_block0.forward_h3_block0 = intercept_every_block
    return {"module": h3_block0, "original": original_forward}


def _gpu_free_mib() -> float:
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    query = ["nvidia-smi"]
    if uuid:
        query += ["-i", uuid]
    query += ["--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        return float(subprocess.check_output(query, text=True, timeout=8).strip().splitlines()[0])
    except Exception:
        return -1.0


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class ServiceFace(threading.Thread):
    """Control socket + heartbeat writer (spool README section 7.1 cadence)."""

    def __init__(self, state: dict[str, Any], lock: threading.Lock,
                 sock_path: Path, heartbeat_path: Path):
        super().__init__(name="resident-service-face", daemon=True)
        self.state = state
        self.lock = lock
        self.sock_path = sock_path
        self.heartbeat_path = heartbeat_path
        self.stop_flag = threading.Event()
        self.server: socket.socket | None = None
        self.last_beat = 0.0

    def _snapshot(self) -> dict[str, Any]:
        with self.lock:
            state = dict(self.state)
        state.pop("determinism_records", None)
        state["free_mib_now"] = _gpu_free_mib()
        state["utc"] = _utc()
        state["uptime_s"] = round(time.time() - state.get("started_ts", time.time()), 1)
        return state

    def _heartbeat(self) -> None:
        with self.lock:
            payload = {
                "ts": time.time(), "utc": _utc(),
                "gpu": self.state.get("gpu"),
                "daemon_pid": os.getpid(),
                "busy_task_id": self.state.get("busy_task_id"),
                "stage": self.state.get("stage"),
                "free_mib": _gpu_free_mib(),
                "healthy": self.state.get("fatal") is None,
            }
            self.state["heartbeat_ts"] = payload["ts"]
        _atomic_write_json(self.heartbeat_path, payload)

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(2.0)
            raw = conn.recv(65536)
            request = json.loads(raw.decode("utf-8"))
            op = str(request.get("op", ""))
            if op == "ping":
                response = {"ok": True, "pong_utc": _utc(), "pid": os.getpid(),
                            "service": "resident-sampler-v1"}
            elif op == "stats":
                response = {"ok": True, "stats": self._snapshot()}
            elif op == "shutdown":
                with self.lock:
                    already = self.state.get("shutdown_requested")
                    self.state["shutdown_requested"] = True
                response = {"ok": True, "draining": True,
                            "already_requested": bool(already),
                            "note": "current job finishes, then clean exit"}
            else:
                response = {"ok": False, "error": f"unknown op {op!r}",
                            "ops": ["ping", "stats", "shutdown"]}
            conn.sendall(json.dumps(response, allow_nan=False).encode("utf-8"))
        except Exception as exc:  # socket errors never kill the service
            try:
                conn.sendall(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"))
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def run(self) -> None:
        if self.sock_path.exists():
            self.sock_path.unlink()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.sock_path))
        self.server.listen(4)
        self.server.settimeout(0.5)
        while not self.stop_flag.is_set():
            now = time.time()
            if now - self.last_beat >= 5.0:
                self._heartbeat()
                self.last_beat = now
            try:
                conn, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle(conn)
        self._heartbeat()
        try:
            self.server.close()
        except Exception:
            pass
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass

    def stop(self) -> None:
        self.stop_flag.set()
        self.join(timeout=10)
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass


def _classify_failure(exc: BaseException) -> str:
    name = type(exc).__name__
    text = str(exc)
    if name == "OutOfMemoryError" or "CUDA out of memory" in text or "out of memory" in text.lower():
        return "gpu_oom"
    if name == "MemoryError" and ("DDR" in text or "memory" in text.lower()):
        return "host_ddr"
    if name in ("ValueError", "TypeError", "KeyError", "FileNotFoundError",
                "FileExistsError", "AssertionError", "FloatingPointError",
                "ImportError", "RuntimeError"):
        return "deterministic"
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--spool-root", type=Path, required=True,
                        help="e.g. /dev/shm/resident-gpu0 (jobs/NEW..., heartbeat.json)")
    parser.add_argument("--sock-path", type=Path, required=True)
    parser.add_argument("--service-out", type=Path, required=True,
                        help="fresh service output dir (sidecar, summary, logs)")
    parser.add_argument("--guard-dir", type=Path, required=True,
                        help="guard output for this sampler lifetime; forwarded in every job result")
    parser.add_argument("--load-sentinel", type=Path, required=True,
                        help="file whose creation releases the bringup hold fence")
    parser.add_argument("--bringup-mode", default="ref2v_544p_v01")
    parser.add_argument("--gate-wait-s", type=int, default=3600)
    parser.add_argument("--load-fence-timeout-s", type=int, default=1500)
    parser.add_argument("--job-marker-file", type=Path, default=None,
                        help="job_window jsonl forwarded by the guard (R4)")
    parser.add_argument("--max-jobs", type=int, default=0,
                        help="exit after this many finished jobs (0 = unlimited)")
    parser.add_argument("--idle-exit-s", type=int, default=0,
                        help="exit after this many idle seconds (0 = never)")
    parser.add_argument("--oom-reload-budget", type=int, default=1)
    parser.add_argument("--consecutive-fault-limit", type=int, default=3)
    # judgment sampler argv parity (console-film2r2.log)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--decode-rows", type=int, default=512)
    parser.add_argument("--h3-query-tile", type=int, default=64)
    parser.add_argument("--resident-preflight-mib", type=int, default=448)
    parser.add_argument("--min-free-mib", type=int, default=256)
    args = parser.parse_args()

    if not SERVICE_PROFILE:
        raise RuntimeError("H3_PROFILE must identify the loaded recipe")
    recipes = json.loads(RECIPE_FILE.read_text())
    fleet = json.loads(FLEET_FILE.read_text())
    profile_config = recipes.get(SERVICE_PROFILE)
    cards = {int(item["gpu"]): item for item in fleet.get("sampler_cards", [])}
    card = cards.get(args.gpu)
    if not isinstance(profile_config, dict) or card is None:
        raise RuntimeError(f"unknown recipe or GPU slot: {SERVICE_PROFILE!r}/{args.gpu}")
    if not profile_config.get("enabled") or not card.get("enabled"):
        raise RuntimeError(profile_config.get("unavailable_reason", f"profile {SERVICE_PROFILE!r} is disabled"))
    if card.get("profile") != SERVICE_PROFILE:
        raise RuntimeError(f"GPU {args.gpu} is assigned to {card.get('profile')!r}, not {SERVICE_PROFILE!r}")
    actual_uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=8).strip()
    if actual_uuid != card["uuid"]:
        raise RuntimeError(f"sampler slot {args.gpu} UUID changed: {actual_uuid}")
    profile_config = dict(profile_config)
    profile_config["profile"] = SERVICE_PROFILE
    profile_config["max_pixels"] = int(profile_config["max_pixels"])
    profile_config["nfe_default"] = int(profile_config["default_steps"])
    profile_config["default_width"] = int(card["width"])
    profile_config["default_height"] = int(card["height"])
    profile_config["gpu_uuid"] = card["uuid"]
    if profile_config.get("mode") != "ref2v":
        raise RuntimeError(f"this sampler profile requires unsupported mode {profile_config.get('mode')!r}")
    profile_config["task_family"] = "ref2va"
    profile_config["max_reference_images"] = int(profile_config.get("max_references", 0))
    profile_config["base_gguf"] = profile_config["base"]["path"]
    profile_config["base_sha256"] = profile_config["base"]["sha256"]
    profile_config["adapter"] = profile_config["lora"]["path"]
    profile_config["adapter_sha256"] = profile_config["lora"]["sha256"]
    profile_config["lora_sha256"] = profile_config["lora"]["sha256"]
    profile_config["lora_scale"] = float(profile_config["lora_scale"])
    larry_profile = (profile_config.get("profile_lora_kind") == "larry_v4_600"
                     or Path(profile_config["lora"]["path"]).name
                     == "minimax_h3_turbo_v4_step600_ema.safetensors")
    if larry_profile:
        if profile_config["default_steps"] != 6 or profile_config["lora_scale"] != 1.0:
            raise RuntimeError("Larry v4-600 resident profile must default to 6 steps at strength 1.0")
        if (float(profile_config.get("video_shift", -1.0)) != 12.0
                or float(profile_config.get("audio_shift", -1.0)) != 3.0):
            raise RuntimeError("Larry v4-600 resident profile must use author shifts 12/3")
        if not isinstance(profile_config.get("adaln_grid"), dict):
            raise RuntimeError("Larry v4-600 resident profile lacks its pinned AdaLN grid")
    profile_config["q4_map"] = str(DEFAULT_Q4_MAP)
    profile_config["q4_map_sha256"] = "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a"
    profile_config["adapter_loader"] = _adapter_loader_for_profile(profile_config)
    profile_config["gpu_slots"] = [int(item["gpu"]) for item in fleet["sampler_cards"]
                                    if item.get("enabled") and item.get("profile") == SERVICE_PROFILE]
    if args.gpu not in profile_config["gpu_slots"]:
        raise RuntimeError(f"GPU {args.gpu} is not enabled for recipe {SERVICE_PROFILE!r}")
    asset_receipt = check_asset_receipt(profile_config)
    profile_config["asset_receipt_verified"] = asset_receipt
    profile_config["asset_receipt"] = str(ASSET_RECEIPT)
    profile_config["base_bytes"] = asset_receipt["base"]["bytes"]
    profile_config["adapter_bytes"] = asset_receipt["adapter"]["bytes"]
    expected_environment = {
        "H3_I2V_ADAPTER": profile_config["adapter"],
        "H3_I2V_ADAPTER_LOADER": profile_config["adapter_loader"],
        "H3_I2V_WIDTH": profile_config["default_width"],
        "H3_I2V_HEIGHT": profile_config["default_height"],
        "H3_STEPS": profile_config["default_steps"],
        "H3_VIDEO_SHIFT": profile_config["video_shift"],
        "H3_AUDIO_SHIFT": profile_config["audio_shift"],
    }
    for key, expected in expected_environment.items():
        if os.environ.get(key) != str(expected):
            raise RuntimeError(f"loaded {key} does not match selected profile {SERVICE_PROFILE!r}")
    if SERVICE_NFE != profile_config["nfe_default"]:
        raise RuntimeError("loaded sampler NFE default does not match the selected profile")
    if Path(os.environ.get("H3_I2V_BUNDLE", "")).resolve() == Path("/").resolve():
        raise RuntimeError("H3_I2V_BUNDLE is missing")
    contract_spec = importlib.util.spec_from_file_location(
        "h3_profile_geometry_contract", HERE / "i2v_contract_prod124f.py")
    if contract_spec is None or contract_spec.loader is None:
        raise RuntimeError("profile geometry contract not found")
    contract = importlib.util.module_from_spec(contract_spec)
    sys.modules[contract_spec.name] = contract
    contract_spec.loader.exec_module(contract)
    default_width = int(profile_config["default_width"])
    default_height = int(profile_config["default_height"])
    profile_geometry = contract.resolve_request_geometry(default_width, default_height, profile_config)

    if "H3_I2V_BUNDLE" not in os.environ or "H3_I2V_REFINED" not in os.environ \
            or "H3_I2V_REFINER_MANIFEST" not in os.environ:
        raise RuntimeError("H3_I2V_BUNDLE/H3_I2V_REFINED/H3_I2V_REFINER_MANIFEST must be exported")
    bundle_env = Path(os.environ["H3_I2V_BUNDLE"])
    refined_env = Path(os.environ["H3_I2V_REFINED"])
    refiner_manifest_env = Path(os.environ["H3_I2V_REFINER_MANIFEST"])

    service_out: Path = args.service_out
    if service_out.exists():
        raise FileExistsError(service_out)
    service_out.parent.mkdir(parents=True, exist_ok=True)
    service_out.mkdir()
    sidecar_path = service_out.parent / (service_out.name + SIDECAR_SUFFIX)
    if sidecar_path.exists():
        raise FileExistsError(sidecar_path)

    spool = args.spool_root
    for sub in ("NEW", "CLAIMED", "DONE", "FAILED"):
        (spool / "jobs" / sub).mkdir(parents=True, exist_ok=True)
    spool_lock_path = spool / "spool.lock"
    spool_lock = spool_lock_path.open("a+")
    try:
        fcntl.flock(spool_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise RuntimeError(f"another daemon already owns {spool}")

    marker_stream = None
    if args.job_marker_file is not None:
        marker_stream = args.job_marker_file.open("a")

    def marker(payload: dict[str, Any]) -> None:
        if marker_stream is None:
            return
        marker_stream.write(json.dumps(payload, allow_nan=False) + "\n")
        marker_stream.flush()

    lock = threading.Lock()
    guard_dir = args.guard_dir.resolve()
    source_identity = {
        "profile": SERVICE_PROFILE,
        "gpu": args.gpu,
        "gpu_uuid": actual_uuid,
        "profile_file": str(RECIPE_FILE),
        "profile_sha256": sha256_file(RECIPE_FILE),
        "asset_receipt": str(profile_config["asset_receipt"]),
        "asset_receipt_verified": asset_receipt,
        "source_path": str(Path(__file__).resolve()),
        "source_sha256": sha256_file(Path(__file__).resolve()),
        "ddr_accounting": {
            "mode": FLEET_DDR_MODE, "floor_mib": MIN_DDR_BOUND_MIB,
            "source_path": str(FLEET_CONTROL / "ddr_available.py"),
            "source_sha256": sha256_file(FLEET_CONTROL / "ddr_available.py"),
            "guard_wrapper_path": str(FLEET_CONTROL / "fleet_guard.py"),
            "guard_wrapper_sha256": sha256_file(FLEET_CONTROL / "fleet_guard.py"),
            "load_watcher_path": str(WATCHER_HOLD),
            "load_watcher_sha256": sha256_file(WATCHER_HOLD),
        },
        "guard_dir": str(guard_dir),
    }
    state: dict[str, Any] = {
        "service": "resident-sampler-v1", "gpu": args.gpu, "pid": os.getpid(),
        "profile": SERVICE_PROFILE, "profile_identity": source_identity,
        "started_utc": _utc(), "started_ts": time.time(), "stage": "loading",
        "loaded": False, "jobs_completed": 0, "jobs_failed": 0,
        "jobs_seen": 0, "busy_task_id": None, "shutdown_requested": False,
        "fatal": None, "oom_reloads_left": args.oom_reload_budget,
        "last_activity_ts": time.time(), "load_stats": None,
        "determinism_records": {},
    }

    fatal_record: dict[str, Any] | None = None
    service: dict[str, Any] | None = None
    face: ServiceFace | None = None
    fence_proc: subprocess.Popen | None = None
    intercept: dict[str, Any] | None = None
    exit_code = EXIT_OK
    jobs: list[dict[str, Any]] = []
    determinism: dict[str, dict[str, Any]] = {}
    consecutive_faults = 0

    import fold_fa1_support as support
    if Path(support.__file__).resolve() != (HERE / "fold_fa1_support.py").resolve():
        raise RuntimeError("combo support module did not resolve to this candidate directory")
    if support.ROUTE != "A":
        raise RuntimeError("combo support module must start on the default A route")
    import h3_attention_query_cache as qcache
    if Path(qcache.__file__).resolve() != (HERE / "h3_attention_query_cache.py").resolve():
        raise RuntimeError("combo run did not resolve its candidate-local chunk1024 Q-cache module")

    pdmd2_counter = ab_runtime._install_pdmd2_counter()
    stats: dict[str, Any] = {"forward_h3_block0_calls": 0, "pdmd2_lora_dropped": 0,
                             "lora_none_violations": 0, "route_at_sampler_end": None}
    candidate = _load_module(CANDIDATE_LAUNCHER, "h3_native1024_fold_fa1_candidate_launcher_resident_service")
    _force_candidate_module_paths(candidate)
    intercept = _install_block0_intercept(stats)
    support.set_route("B")

    def _guided_load() -> dict[str, Any]:
        """bringup hold fence (judgment serial-load discipline) around one
        load_resident call; the fence exits when the sentinel appears, then
        the watcher settles and releases the global bringup lock."""
        nonlocal fence_proc
        sentinel: Path = args.load_sentinel
        if sentinel.exists():
            sentinel.unlink()
        fence_cmd = [PYTHON, str(WATCHER_HOLD), "hold", "--gpu", str(args.gpu),
                     "--mode", args.bringup_mode, "--gate-wait-s", str(args.gate_wait_s),
                     "--", "bash", "-c",
                     "for i in $(seq 1 %d); do [ -e '%s' ] && exit 0; sleep 1; done; exit 1"
                     % (int(args.load_fence_timeout_s), sentinel)]
        fence_log = open(service_out / "bringup-fence.log", "w")
        fence_proc = subprocess.Popen(fence_cmd, stdout=fence_log,
                                      stderr=subprocess.STDOUT)
        try:
            loaded = probe_ns["load_resident"](load_ns)
        except BaseException:
            sentinel.write_text(json.dumps({"load": "failed", "utc": _utc()}) + "\n")
            raise
        sentinel.write_text(json.dumps({
            "load": "complete", "utc": _utc(), "gpu": args.gpu,
            "load_wall_seconds": loaded["load_stats"]["load_wall_seconds"],
            "gpu_free_after_resident_bytes": loaded["load_stats"]["gpu_free_after_resident_bytes"],
        }) + "\n")
        return loaded

    def _route_b_checks(sequence_tokens: int, pdmd2_before: int,
                        stats_before: dict[str, int], nfe: int) -> dict[str, Any]:
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        combo_stats = support.harvest_trial_stats()
        support.FA_EVENT_PAIRS.clear()
        support.FOLD_EVENT_PAIRS.clear()
        fa_calls = dict(combo_stats.get("fa_calls", {}))
        fold_counts = dict(combo_stats.get("fold_branch_counts", {}))
        expected_forward_calls = int(nfe) * 50
        expected_fold_counts = {k: int(nfe) * _FOLDS_PER_CALL
                                for k in ("fc1", "fc2", "k", "out", "q", "v")}
        forward_delta = stats["forward_h3_block0_calls"] - stats_before["forward_h3_block0_calls"]
        checks = {
            "forward_h3_block0_calls": forward_delta,
            "forward_calls_expected": expected_forward_calls,
            "forward_calls_ok": forward_delta == expected_forward_calls,
            "lora_none_violations": stats["lora_none_violations"],
            "pdmd2_lora_dropped": stats["pdmd2_lora_dropped"] - stats_before["pdmd2_lora_dropped"],
            "pdmd2_calls_this_job": int(pdmd2_counter["count"]) - pdmd2_before,
            "pdmd2_calls_expected_B": 0,
            "route_during_service": support.ROUTE,
            "route_is_B": support.ROUTE == "B",
            "fa_calls": fa_calls,
            "fa_calls_B_expected": _expected_fa_calls_b(sequence_tokens, args.chunk_tokens, nfe),
            "fa_canon_calls_on_B": int(fa_calls.get("A", 0)),
            "fa1_fallback_calls": int(combo_stats.get("fa1_fallback_calls", -1)),
            "fa1_available": bool(combo_stats.get("fa1_available")),
            "fa1_load_error": support.FA1_LOAD_ERROR,
            "fold_branch_counts": fold_counts,
            "fold_counts_expected": expected_fold_counts,
            "fold_counts_ok": fold_counts == expected_fold_counts,
        }
        checks["all_route_b_gates_ok"] = bool(
            checks["forward_calls_ok"] and checks["pdmd2_calls_this_job"] == 0
            and checks["lora_none_violations"] == 0 and checks["route_is_B"]
            and checks["fa_canon_calls_on_B"] == 0 and checks["fa1_fallback_calls"] == 0
            and checks["fa1_available"] and checks["fold_counts_ok"]
            and checks["fa_calls"].get("B", 0) == checks["fa_calls_B_expected"])
        checks["combo_stats"] = combo_stats
        return checks

    def _finish_job(env: dict[str, Any], claimed: Path, status: str,
                    payload: dict[str, Any]) -> None:
        dst = spool / "jobs" / ("DONE" if status == "DONE" else "FAILED")
        record = {"v": 0, "task_id": env.get("task_id"), "status": status,
                  "utc": _utc(), "service_pid": os.getpid()}
        record.update(payload)
        _atomic_write_json(dst / (claimed.stem + ".json"), record)
        try:
            claimed.unlink()
        except FileNotFoundError:
            pass

    def _fail_job(env: dict[str, Any], claimed: Path, reason: str,
                  detail: str) -> None:
        with lock:
            state["jobs_failed"] += 1
            state["busy_task_id"] = None
            state["last_activity_ts"] = time.time()
        marker({"event": "job_window", "phase": "close", "task_id": env.get("task_id"),
                "status": "failed", "reason": reason})
        _finish_job(env, claimed, "FAILED",
                    {"error_class": reason, "error": detail[:4000],
                     "traceback": traceback.format_exc()[-8000:] if sys.exc_info()[0] else None})

    signal_request = {"flag": False}

    def _on_term(signum, frame):
        signal_request["flag"] = True
        with lock:
            state["shutdown_requested"] = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    try:
        # ---- one-time candidate setup (source pins, module paths, qcache) --
        candidate_args = argparse.Namespace(chunk_tokens=args.chunk_tokens)
        setup = candidate.setup_runtime(candidate_args, service_out, sidecar_path)
        probe_ns = runpy.run_path(str(candidate.PROBE),
                                  run_name="h3_native1024_manifest_source_preflight")
        _bind_private_fleet_ddr_accounting(probe_ns["_BASE"])
        ab_runtime.configure_sampler_guard(probe_ns["_BASE"])
        load_ns = probe_ns["build_arg_parser"]().parse_args([
            "--input-bundle", str(bundle_env),
            "--refined-context", str(refined_env),
            "--refiner-manifest", str(refiner_manifest_env),
            "--profile", SERVICE_PROFILE,
            "--width", str(profile_geometry["width"]),
            "--height", str(profile_geometry["height"]),
            "--pixel-budget", str(profile_config["max_pixels"]),
            "--chunk-tokens", str(args.chunk_tokens),
            "--decode-rows", str(args.decode_rows),
            "--h3-query-tile", str(args.h3_query_tile),
            "--resident-preflight-mib", str(args.resident_preflight_mib),
            "--min-free-mib", str(args.min_free_mib)])
        load_ns.profile = SERVICE_PROFILE
        load_ns.profile_config = profile_config
        if str(Path(load_ns.gguf).resolve()) != str(Path(profile_config["base_gguf"]).resolve()):
            raise RuntimeError("sampler GGUF path does not match the selected profile")
        if str(Path(load_ns.q4_map).resolve()) != str(Path(profile_config["q4_map"]).resolve()):
            raise RuntimeError("sampler tensor map path does not match the selected profile")
        if str(Path(load_ns.adapter).resolve()) != str(Path(profile_config["adapter"]).resolve()):
            raise RuntimeError("sampler LoRA path does not match the selected profile")
        if str(Path(load_ns.adapter_loader).resolve()) != str(Path(profile_config["adapter_loader"]).resolve()):
            raise RuntimeError("sampler LoRA loader does not match the selected profile")
        # The shared helper source was first pinned against an FL2VA GGUF.
        # Bind that integrity assertion to this private Ref2VA profile only;
        # keep its size, Q4-map, tensor-name, shape and adapter-loader checks.
        base_sha = profile_config["base_sha256"]
        probe_ns["_BASE"].Q4_SHA256 = base_sha
        probe_ns["_BASE"]._CORE.Q4_SHA256 = base_sha
        probe_ns["_BASE"]._CORE.Q4_SIZE = int(profile_config["base_bytes"])
        probe_ns["_BASE"]._CORE.Q4_MAP_SHA256 = profile_config["q4_map_sha256"]
        probe_ns["_BASE"].ADAPTER_SHA256 = profile_config["lora_sha256"]

        t_load = time.monotonic()
        service = _guided_load()
        with lock:
            state["loaded"] = True
            state["stage"] = "ready"
            state["load_stats"] = service["load_stats"]
            state["last_activity_ts"] = time.time()
        sidecar = json.loads(sidecar_path.read_text())
        sidecar.update({"status": "RESIDENT_SERVICE_READY",
                        "resident_service": {"gpu": args.gpu, "pid": os.getpid(),
                                             "load_wall_seconds": service["load_stats"]["load_wall_seconds"],
                                             "started_utc": state["started_utc"]}})
        _atomic_write_json(sidecar_path, sidecar)
        print(json.dumps({"event": "resident_load_complete", "gpu": args.gpu,
                          "load_wall_seconds": round(time.monotonic() - t_load, 3),
                          "load_stats": service["load_stats"]}), flush=True)

        face = ServiceFace(state, lock, args.sock_path, spool / "heartbeat.json")
        face.start()

        # ---------------- job loop ----------------------------------------
        while True:
            with lock:
                requested = state["shutdown_requested"] or signal_request["flag"]
            if requested:
                with lock:
                    state["stage"] = "draining"
                break
            if args.max_jobs and state["jobs_seen"] >= args.max_jobs:
                break
            new_dir = spool / "jobs" / "NEW"
            claimed_dir = spool / "jobs" / "CLAIMED"
            claimed = None
            for envelope in sorted(new_dir.glob("*.json")):
                target = claimed_dir / envelope.name
                try:
                    os.rename(envelope, target)
                    claimed = target
                    break
                except FileNotFoundError:
                    continue
                except OSError:
                    break
            if claimed is None:
                if args.idle_exit_s and time.time() - state["last_activity_ts"] >= args.idle_exit_s:
                    print(json.dumps({"event": "idle_exit", "idle_exit_s": args.idle_exit_s}), flush=True)
                    break
                time.sleep(0.5)
                continue

            try:
                env = json.loads(claimed.read_text())
            except ValueError as exc:
                with lock:
                    state["jobs_seen"] += 1
                _finish_job({"task_id": claimed.stem}, claimed, "FAILED",
                            {"error_class": "deterministic",
                             "error": f"envelope json: {exc}"})
                continue
            with lock:
                state["jobs_seen"] += 1
                state["busy_task_id"] = env.get("task_id")
                state["stage"] = "sampling"
                state["last_activity_ts"] = time.time()
            marker({"event": "job_window", "phase": "open", "task_id": env.get("task_id"),
                    "bundle": env.get("bundle")})
            t_job = time.monotonic()
            try:
                bundle_path = Path(env["bundle"])
                params = env.get("params", {})
                request_profile = env.get("profile")
                if request_profile != SERVICE_PROFILE:
                    raise ValueError(f"request profile {request_profile!r} does not match loaded profile {SERVICE_PROFILE!r}")
                requested_steps = params.get("steps")
                nfe = resolve_nfe(requested_steps)
                if larry_profile and not 4 <= nfe <= 8:
                    raise ValueError("Larry v4-600 supports the author 4-8 step range")
                requested_seed = env.get("seed")
                request_width, request_height = env.get("width"), env.get("height")
                if type(request_width) is not int or type(request_height) is not int:
                    raise ValueError("each job must provide integer width and height")
                refined_path = Path(env["refined_context"])
                refiner_manifest_path = Path(env["refiner_manifest"])
                output_dir = Path(env["output_dir"])
                if not output_dir.is_absolute():
                    raise ValueError("output_dir must be absolute")
                job_ns = argparse.Namespace(
                    input_bundle=bundle_path, refined_context=refined_path,
                    refiner_manifest=refiner_manifest_path, output_dir=output_dir,
                    chunk_tokens=int(params.get("chunk_tokens", args.chunk_tokens)),
                    steps=nfe, requested_steps=requested_steps, seed=requested_seed,
                    width=request_width, height=request_height,
                    profile=SERVICE_PROFILE, profile_config=profile_config)
                pdmd2_before = int(pdmd2_counter["count"])
                stats_before = dict(stats)
                support.reset_trial_stats()
                manifest = service["sample_once"](job_ns, nfe=nfe)
                checks = _route_b_checks(int(manifest["i2v"]["sequence_tokens"]),
                                         pdmd2_before, stats_before, nfe)
                packed_path = output_dir / "packed_final_latent.f32"
                packed_sha = sha256_file(packed_path)
                source = manifest.get("source", {})
                dkey = "|".join([*(str(source.get(k)) for k in
                                    ("packed_x_t_sha256", "condition_sha256", "text_tags_sha256")),
                                  f"profile={SERVICE_PROFILE}",
                                  f"width={request_width}", f"height={request_height}",
                                  f"seed={source.get('seed')}", f"nfe={nfe}"])
                step_shas = [row.get("raw_velocity_sha256")
                             for row in manifest["execution"]["steps"]]
                record = {"packed_final_sha256": packed_sha,
                          "per_step_raw_velocity_sha256": step_shas,
                          "nfe": nfe,
                    "profile": SERVICE_PROFILE,
                    "width": request_width,
                    "height": request_height,
                    "seed": source.get("seed"),
                          "schedule": manifest.get("schedule", {}).get("name")}
                prior = determinism.get(dkey)
                if prior is not None and (prior["packed_final_sha256"] != packed_sha
                                          or prior["per_step_raw_velocity_sha256"] != step_shas):
                    raise FatalService(
                        EXIT_DETERMINISM_FATAL, "resident_state_pollution",
                        f"same bundle+seed produced divergent latents: prior={prior} now={record}")
                determinism[dkey] = record
                route_report = {
                    "schema": ("h3-larry-v4-600-native-fold-full6-124f-route-b-resident-v1"
                               if larry_profile else
                               "h3-native1024-i2v-fold-fa1-combo-full4-124f-route-b-resident-v1"),
                    # Preserve the established status label for existing post
                    # readers; requested_nfe and the counts below are the source
                    # of truth when a request overrides the lane default.
                    "status": (("LARRY6_124F_ROUTE_B_OK" if checks["all_route_b_gates_ok"]
                                else "LARRY6_124F_ROUTE_B_FAILED") if larry_profile else
                               ("FULL4_124F_ROUTE_B_OK" if checks["all_route_b_gates_ok"]
                                else "FULL4_124F_ROUTE_B_FAILED")),
                    "requested_nfe": nfe,
                    "route": ("B (Larry v4-600 static LoRA folded into decoded FP16; "
                              "dynamic AdaLN applied on the author curve path; per-chunk "
                              "static PDMD2 bypass; private FA1)" if larry_profile else
                              "B (LoRA fold into decoded FP16 + per-chunk PDMD2 bypass via "
                              "pdmd2_lora=None + private fa1-prefetch FA); route held for the "
                              "service lifetime, restored to A at teardown"),
                    "checks": checks,
                    "harness_sources": {
                        "daemon": {"path": str(Path(__file__).resolve()),
                                   "sha256": sha256_file(Path(__file__).resolve())},
                        "candidate_launcher": {"path": str(CANDIDATE_LAUNCHER),
                                               "sha256": sha256_file(CANDIDATE_LAUNCHER)},
                        "probe_fork": {"path": str(candidate.PROBE),
                                       "sha256": sha256_file(Path(candidate.PROBE))},
                    },
                }
                _atomic_write_json(output_dir / ROUTE_REPORT_NAME, route_report)
                t_done = time.monotonic()
                job_record = {
                    "task_id": env.get("task_id"), "status": "DONE",
                    "profile": SERVICE_PROFILE,
                    "width": source.get("resolution", [None, None])[0],
                    "height": source.get("resolution", [None, None])[1],
                    "frames": source.get("frames"), "fps": source.get("fps"),
                    "seed": source.get("seed"), "condition_fingerprint": source.get("condition_fingerprint"),
                    "profile_identity": source_identity,
                    "guard_dir": str(guard_dir),
                    "job_marker_file": str(args.job_marker_file) if args.job_marker_file else None,
                    "output_dir": str(output_dir), "bundle": str(bundle_path),
                    "wall_s": round(t_done - t_job, 3),
                    "sampler_s": round(float(manifest["execution"]["seconds"]), 3),
                    "wall_minus_sampler_s": round(t_done - t_job - float(manifest["execution"]["seconds"]), 3),
                    "min_free_gpu_bytes": manifest["execution"]["min_free_gpu_bytes_observed"],
                    "packed_final_latent_sha256": packed_sha,
                    "route_b_status": route_report["status"],
                }
                jobs.append(job_record)
                with lock:
                    state["jobs_completed"] += 1
                    state["busy_task_id"] = None
                    state["stage"] = "ready"
                    state["last_activity_ts"] = time.time()
                    state["last_job"] = job_record
                marker({"event": "job_window", "phase": "close",
                        "task_id": env.get("task_id"), "status": "completed"})
                _finish_job(env, claimed, "DONE", {
                    "job": job_record,
                    "manifest_path": str(output_dir / "manifest.json"),
                    "route_report": str(output_dir / ROUTE_REPORT_NAME)})
                consecutive_faults = 0
                print(json.dumps({"event": "job_done", **job_record}), flush=True)
            except FatalService:
                with lock:
                    state["jobs_failed"] += 1
                    state["busy_task_id"] = None
                try:
                    _finish_job(env, claimed, "FAILED", {"error_class": "determinism_fatal"})
                except Exception:
                    pass
                raise
            except BaseException as exc:
                klass = _classify_failure(exc)
                try:
                    service["reset_job_scratch"]()
                    gc.collect()
                    import torch
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception as recovery_exc:
                    print(json.dumps({"event": "recovery_partial",
                                      "error": f"{type(recovery_exc).__name__}: {recovery_exc}"}),
                          flush=True)
                _fail_job(env, claimed, klass, f"{type(exc).__name__}: {exc}")
                print(json.dumps({"event": "job_failed", "task_id": env.get("task_id"),
                                  "class": klass, "error": str(exc)[:500]}), flush=True)
                if klass == "gpu_oom":
                    with lock:
                        budget = state["oom_reloads_left"]
                    if budget <= 0:
                        raise FatalService(EXIT_OOM_FATAL, "oom_after_reload",
                                           "GPU OOM after the reload budget was spent")
                    with lock:
                        state["oom_reloads_left"] = budget - 1
                        state["stage"] = "reloading"
                    print(json.dumps({"event": "oom_reload", "attempt": budget}), flush=True)
                    service = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    service = _guided_load()
                    with lock:
                        state["stage"] = "ready"
                elif klass == "unknown":
                    consecutive_faults += 1
                    if consecutive_faults >= args.consecutive_fault_limit:
                        raise FatalService(EXIT_CONSECUTIVE_FAULTS, "consecutive_faults",
                                           f"{consecutive_faults} consecutive unclassified failures")
                elif klass == "host_ddr":
                    # machine-face condition: the guard/probe DDR gates own this;
                    # stop sampling attempts until the bound recovers or the
                    # guard faults us out.
                    time.sleep(10)
            finally:
                with lock:
                    if state["stage"] == "sampling":
                        state["stage"] = "ready"
    except FatalService as fatal:
        exit_code = fatal.code
        fatal_record = {"code": fatal.code, "reason": fatal.reason,
                        "detail": fatal.detail, "utc": _utc(),
                        "traceback": traceback.format_exc()}
        with lock:
            state["fatal"] = fatal_record
        print(json.dumps({"event": "fatal", **fatal_record}), flush=True)
    except BaseException as exc:
        exit_code = EXIT_LOAD_FAILED
        fatal_record = {"code": EXIT_LOAD_FAILED, "reason": f"{type(exc).__name__}",
                        "detail": str(exc), "utc": _utc(),
                        "traceback": traceback.format_exc()}
        with lock:
            state["fatal"] = fatal_record
        print(json.dumps({"event": "fatal", **fatal_record}), flush=True)
    finally:
        with lock:
            state["stage"] = "stopped"
            state["busy_task_id"] = None
        if face is not None:
            face.stop()
        # release any leftover CLAIMED envelope (service is going away)
        for leftover in (spool / "jobs" / "CLAIMED").glob("*.json"):
            try:
                env = json.loads(leftover.read_text())
            except Exception:
                env = {"task_id": leftover.stem}
            _finish_job(env, leftover, "FAILED",
                        {"error_class": "service_shutdown",
                         "error": "daemon exiting; re-submit the job"})
        try:
            if intercept is not None:
                intercept["module"].forward_h3_block0 = intercept["original"]
            support.set_route("A")
            support.bind_current_adapter(None)
            ab_runtime.restore_pdmd2_runtime()
        except Exception:
            pass
        try:
            if service is not None:
                service["reset_job_scratch"]()
                service = None
            gc.collect()
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        if args.load_sentinel.exists() is False and fence_proc is not None:
            args.load_sentinel.write_text('{"load": "teardown"}\n')
        if fence_proc is not None:
            try:
                fence_proc.wait(timeout=660)
            except Exception:
                fence_proc.terminate()
        summary = {
            "schema": "resident-sampler-service-summary-v1",
            "service": "resident-sampler-v1", "gpu": args.gpu, "pid": os.getpid(),
            "started_utc": state["started_utc"], "stopped_utc": _utc(),
            "exit_code": exit_code, "fatal": fatal_record,
            "jobs": jobs,
            "jobs_completed": len([j for j in jobs if j["status"] == "DONE"]),
            "jobs_failed": state["jobs_failed"],
            "determinism_records": determinism,
            "load_stats": state.get("load_stats"),
            "spool_root": str(spool), "sock_path": str(args.sock_path),
            "service_out": str(service_out),
            "argv": sys.argv[1:],
            "bringup_mode": args.bringup_mode,
        }
        _atomic_write_json(service_out / SERVICE_SUMMARY_NAME, summary)
        try:
            sidecar = json.loads(sidecar_path.read_text())
            sidecar.update({"status": "RESIDENT_SERVICE_STOPPED",
                            "resident_service_stop": {"exit_code": exit_code,
                                                      "jobs_completed": summary["jobs_completed"],
                                                      "jobs_failed": summary["jobs_failed"],
                                                      "utc": _utc()}})
            _atomic_write_json(sidecar_path, sidecar)
        except Exception:
            pass
        if marker_stream is not None:
            marker_stream.close()
        try:
            fcntl.flock(spool_lock, fcntl.LOCK_UN)
        except OSError:
            pass
        spool_lock.close()
        try:
            spool_lock_path.unlink()
        except OSError:
            pass
        print(json.dumps({"event": "service_stopped", "exit_code": exit_code,
                          "jobs_completed": summary["jobs_completed"],
                          "jobs_failed": summary["jobs_failed"]}), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

"""Unified, single-GPU Larry resident worker.

The worker adopts one fixed Q4 base family and the accepted Larry v4-600
adapter. Jobs are serialized through the existing NEW/CLAIMED/DONE/FAILED
spool and call the pinned resident sampler. No model, sampler, or CUDA kernel
is reimplemented here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Any

from . import profile_fastpath
from .bindings import (bind_loaded_profile, contract_shape,
                       install_input_sequence_adapter, request_shape,
                       restore_loaded_profile)
from .contracts import (ContractError, RequestContract, load_profile_catalog,
                        normalize_family, read_json_object, validate_job,
                        validate_bootstrap_bundle, validate_profile_capabilities)
from .provenance import (TRIAL_RELEASE, verify_accepted_sources,
                         verify_asset_receipts, verify_runtime_source_version)


SERVICE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OLD_ROOT = Path("/home/debian/research/h3-fleet-20261102")
DEFAULT_Q4_MAP = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json")
DEFAULT_Q4_RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
DEFAULT_PROFILES = "larry-ref544,larry-ref768,larry-t2v544,larry-t2v768"
MIN_FREE_DDR_MIB = 8192
MIN_FREE_GPU_MIB = 256
MAX_TEMPERATURE_C = 65
FIXED_STEPS = {4, 5, 6, 7, 8}


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                              indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _profile_ids(raw: str | None) -> list[str]:
    values = [value.strip() for value in (raw or DEFAULT_PROFILES).split(",") if value.strip()]
    if not values or len(values) != len(set(values)):
        raise ContractError("--profiles must be a non-empty, duplicate-free comma-separated list")
    return values


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, choices=range(6))
    parser.add_argument("--base-family", required=True, choices=("ref2va", "fl2va", "Ref2VA", "FL2VA"))
    parser.add_argument("--profiles", default=DEFAULT_PROFILES)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--spool", "--job-root", dest="spool", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="fresh per-worker run-artifact directory")
    parser.add_argument("--old-root", "--asset-root", dest="old_root", type=Path,
                        default=DEFAULT_OLD_ROOT,
                        help="existing h3-fleet-20261102 tree containing larry-native/ and control/")
    parser.add_argument("--asset-receipt", type=Path, action="append", required=True,
                        help="persisted asset receipt; repeat for separate base and adapter receipts")
    parser.add_argument("--source-version", default=None,
                        help="expected worker_runtime tree SHA from the ops launch receipt")
    parser.add_argument("--bootstrap-bundle", type=Path, default=None,
                        help="source-bound condition bundle used only for resident model initialization")
    parser.add_argument("--bootstrap-profile", default=None,
                        help="profile identity for --bootstrap-bundle")
    parser.add_argument("--q4-map", type=Path, default=DEFAULT_Q4_MAP)
    parser.add_argument("--q4-runtime", type=Path, default=DEFAULT_Q4_RUNTIME)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--guard-dir", type=Path, default=None)
    parser.add_argument("--job-marker-file", type=Path, default=None,
                        help="job-window JSONL shared with the enclosing fleet_guard")
    parser.add_argument("--bringup-mode", default="ref2v_544p_v01")
    parser.add_argument("--gate-wait-s", type=int, default=3600)
    parser.add_argument("--load-fence-timeout-s", type=int, default=1500)
    parser.add_argument("--chunk-tokens", type=int, default=1024, choices=(1024,))
    parser.add_argument("--decode-rows", type=int, default=512, choices=(512,))
    parser.add_argument("--h3-query-tile", type=int, default=128, choices=(128,))
    parser.add_argument("--resident-preflight-mib", type=int, default=448)
    parser.add_argument("--min-free-mib", type=int, default=MIN_FREE_GPU_MIB)
    parser.add_argument("--max-jobs", type=int, default=0,
                        help="exit after this many completed/failed jobs (0 = unlimited)")
    return parser


class WorkerServiceFace(threading.Thread):
    """Unix socket health/control endpoint compatible with the native facade."""

    def __init__(self, state: dict[str, Any], lock: threading.Lock,
                 sock_path: Path, heartbeat_path: Path):
        super().__init__(name="unified-resident-service-face", daemon=True)
        self.state = state
        self.lock = lock
        self.sock_path = sock_path
        self.heartbeat_path = heartbeat_path
        self.stop_flag = threading.Event()
        self.server: socket.socket | None = None

    def _snapshot(self) -> dict[str, Any]:
        with self.lock:
            payload = dict(self.state)
        payload.pop("determinism_records", None)
        payload["utc"] = _utc()
        payload["uptime_s"] = round(time.time() - payload.get("started_ts", time.time()), 1)
        payload["identity"] = payload.get("profile_identity")
        return payload

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(2.0)
            request = json.loads(conn.recv(65536).decode("utf-8"))
            operation = str(request.get("op", ""))
            if operation in ("ping", "health"):
                state = self._snapshot()
                identity = state.get("profile_identity") or {}
                conn.sendall(json.dumps({
                    "ok": bool(state.get("loaded")) and state.get("fatal") is None,
                    "pong_utc": _utc(), "pid": os.getpid(),
                    "service": "unified-larry-resident-v1",
                    "stage": state.get("stage"), "loaded": bool(state.get("loaded")),
                    "identity": identity,
                }, allow_nan=False).encode("utf-8"))
            elif operation == "stats":
                conn.sendall(json.dumps({"ok": True, "stats": self._snapshot()},
                                        allow_nan=False).encode("utf-8"))
            elif operation == "shutdown":
                with self.lock:
                    already = self.state.get("shutdown_requested")
                    self.state["shutdown_requested"] = True
                conn.sendall(json.dumps({"ok": True, "draining": True,
                                         "already_requested": bool(already)}).encode("utf-8"))
            else:
                conn.sendall(json.dumps({"ok": False, "error": f"unknown op {operation!r}",
                                         "ops": ["ping", "stats", "shutdown"]}).encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall(json.dumps({"ok": False,
                                         "error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"))
            except Exception:
                pass
        finally:
            conn.close()

    def run(self) -> None:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sock_path.exists():
            raise FileExistsError(f"refusing to replace an existing worker socket: {self.sock_path}")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.sock_path))
        self.server.listen(4)
        self.server.settimeout(0.5)
        while not self.stop_flag.is_set():
            with self.lock:
                snapshot = {key: self.state.get(key) for key in
                            ("gpu", "stage", "busy_task_id", "loaded", "fatal")}
            _atomic_json(self.heartbeat_path, {"ts": time.time(), "utc": _utc(),
                                                "daemon_pid": os.getpid(), **snapshot})
            try:
                conn, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle(conn)
        try:
            self.server.close()
        finally:
            try:
                self.sock_path.unlink()
            except FileNotFoundError:
                pass

    def stop(self) -> None:
        self.stop_flag.set()
        if self.server is not None:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(0.2)
                    client.connect(str(self.sock_path))
                    client.sendall(b'{"op":"ping"}')
            except OSError:
                pass
        self.join(timeout=10)


def _claim_job(spool: Path) -> Path | None:
    new_dir = spool / "jobs" / "NEW"
    claimed_dir = spool / "jobs" / "CLAIMED"
    for envelope in sorted(new_dir.glob("*.json")):
        target = claimed_dir / envelope.name
        try:
            os.rename(envelope, target)
            return target
        except FileNotFoundError:
            continue
        except OSError:
            return None
    return None


def _finish_job(spool: Path, env: dict[str, Any], claimed: Path,
                status: str, payload: dict[str, Any]) -> None:
    destination = spool / "jobs" / status
    record = {"v": 0, "task_id": env.get("task_id") or env.get("job_id"),
              "status": status, "utc": _utc(), "service_pid": os.getpid()}
    record.update(payload)
    _atomic_json(destination / f"{claimed.stem}.json", record)
    try:
        claimed.unlink()
    except FileNotFoundError:
        pass


def _read_envelope(path: Path) -> dict[str, Any]:
    envelope = read_json_object(path)
    if not isinstance(envelope, dict):
        raise ContractError("spool envelope must be an object")
    return envelope


def _gpu_identity(gpu: int) -> tuple[str, float | None]:
    output = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=8).strip()
    fields = [part.strip() for part in output.split(",", maxsplit=1)]
    if len(fields) != 2 or not fields[0]:
        raise RuntimeError(f"nvidia-smi returned an invalid GPU identity for {gpu}")
    try:
        temperature = float(fields[1])
    except ValueError:
        temperature = None
    return fields[0], temperature


def _load_accepted_backend(args: argparse.Namespace, service_root: Path,
                           runtime_root: Path, profile: dict[str, Any],
                           request: RequestContract, source_identity: dict[str, Any],
                           gpu_uuid: str) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Load one accepted Q4/Larry base through the private trial launcher."""
    old_root = Path(args.old_root).resolve(strict=True)
    old_native = old_root / "larry-native"
    candidate_root = old_native / "candidate"
    trial_candidate = service_root / "trials" / TRIAL_RELEASE / "runtime" / "candidate"
    os.environ.update({
        "H3_LARRY_NATIVE_ROOT": str(old_native),
        "H3_LARRY_CANDIDATE_ROOT": str(candidate_root),
        "H3_PROFILE": profile["profile"],
        "H3_Q4_RUNTIME": str(args.q4_runtime),
        "H3_I2V_WIDTH": str(request.width),
        "H3_I2V_HEIGHT": str(request.height),
        "H3_STEPS": str(profile["default_steps"]),
        "H3_VIDEO_SHIFT": "12.0",
        "H3_AUDIO_SHIFT": "3.0",
        "H3_PROFILE_MAX_PIXELS": str(profile["max_pixels"]),
        "H3_PROFILE_FILE": str(runtime_root / "profiles.json"),
        "H3_BASE_GGUF": str(profile["base_gguf"]),
        "H3_I2V_ADAPTER": str(profile["adapter"]),
        "H3_I2V_ADAPTER_LOADER": str(profile["adapter_loader"]),
        "H3_Q4_MAP": str(args.q4_map),
        "H3_I2V_BUNDLE": str(request.bundle),
        "H3_I2V_REFINED": str(request.refined_context),
        "H3_I2V_REFINER_MANIFEST": str(request.refiner_manifest),
    })
    for path in (trial_candidate, candidate_root, old_native,
                 Path(args.q4_runtime), Path(args.q4_runtime) / "diagnostics" / "sm70-h3-nextbatch-adaln-v1"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    launcher_path = trial_candidate / "larry_t2v544_sampler_launcher.py"
    launcher = _load_module(launcher_path, "h3_unified_larry_sampler_launcher")
    launcher._verify_probe_sources()
    source_identity["accepted_sampler_launcher"] = {
        "path": str(launcher_path), "sha256": _sha256_file(launcher_path),
    }
    source_identity["accepted_sampler_probe"] = {
        "path": str(launcher.PROBE), "sha256": _sha256_file(Path(launcher.PROBE)),
    }
    import h3_fold_fa1_ab_runtime as ab_runtime

    service_dir = runtime_root / "service"
    sidecar = runtime_root / "service-launcher.json"
    if service_dir.exists() or sidecar.exists():
        raise FileExistsError(f"worker runtime directory is not fresh: {runtime_root}")
    setup = launcher.setup_runtime(
        argparse.Namespace(chunk_tokens=args.chunk_tokens), service_dir, sidecar)
    import fold_fa1_support as support
    if Path(support.__file__).resolve() != (candidate_root / "fold_fa1_support.py").resolve():
        raise RuntimeError("accepted fold/FA1 support module resolved from the wrong source path")
    if support.ROUTE != "A":
        raise RuntimeError("accepted fold/FA1 support must start on route A")
    import h3_attention_query_cache as qcache
    if Path(qcache.__file__).resolve() != (candidate_root / "h3_attention_query_cache.py").resolve():
        raise RuntimeError("accepted Q-cache module resolved from the wrong source path")

    helper_daemon_path = trial_candidate / "larry_t2v544_resident_daemon.py"
    helper_daemon = _load_module(helper_daemon_path, "h3_unified_accepted_runtime_helpers")
    route_stats: dict[str, Any] = {
        "forward_h3_block0_calls": 0,
        "pdmd2_lora_dropped": 0,
        "lora_none_violations": 0,
        "route_at_sampler_end": None,
    }
    intercept = helper_daemon._install_block0_intercept(route_stats)
    support.set_route("B")
    pdmd2_counter = ab_runtime._install_pdmd2_counter()

    # Install the callsite intercept before this import binds the sampler's
    # global forward_h3_block0 reference, matching the accepted daemon order.
    probe_namespace = runpy.run_path(str(launcher.PROBE),
                                     run_name="h3_unified_resident_sampler")
    if not callable(probe_namespace.get("load_resident")):
        raise RuntimeError("pinned resident sampler does not expose load_resident")

    ref_input_path = candidate_root / "h3_i2v_input_sequence_author.py"
    ref_input_module = _load_module(ref_input_path, "h3_unified_author_reference_input")
    t2v_input_path = trial_candidate / "t2v_input_sequence.py"
    t2v_input_module = _load_module(t2v_input_path, "h3_unified_author_t2v_input")
    install_input_sequence_adapter(
        probe_namespace,
        t2v_builder=t2v_input_module.prepare_h3_reference_input,
        reference_builder=ref_input_module.prepare_h3_reference_input,
    )
    source_identity["input_sequence_sources"] = {
        "t2v": {"path": str(t2v_input_path), "sha256": _sha256_file(t2v_input_path)},
        "ref2v": {"path": str(ref_input_path), "sha256": _sha256_file(ref_input_path)},
        "dispatch": "prepared reference list only; no condition position for text_only T2V",
    }

    from . import ddr as ddr_guard
    ddr_guard.bind_live_ddr(probe_namespace["_BASE"], old_root / "control")
    ab_runtime.configure_sampler_guard(probe_namespace["_BASE"])
    probe_namespace["DEFAULT_Q4_MAP"] = Path(args.q4_map)

    probe_args = probe_namespace["build_arg_parser"]().parse_args([
        "--input-bundle", str(request.bundle),
        "--refined-context", str(request.refined_context),
        "--refiner-manifest", str(request.refiner_manifest),
        "--profile", request.profile_id,
        "--width", str(request.width), "--height", str(request.height),
        "--pixel-budget", str(profile["max_pixels"]),
        "--chunk-tokens", str(args.chunk_tokens),
        "--decode-rows", str(args.decode_rows),
        "--h3-query-tile", str(args.h3_query_tile),
        "--resident-preflight-mib", str(args.resident_preflight_mib),
        "--min-free-mib", str(args.min_free_mib),
    ])
    probe_args.profile = request.profile_id
    probe_args.profile_config = profile
    if Path(probe_args.gguf).resolve() != Path(profile["base_gguf"]).resolve():
        raise ContractError("sampler GGUF path differs from the selected profile base")
    if Path(probe_args.q4_map).resolve() != Path(profile["q4_map"]).resolve():
        raise ContractError("sampler Q4 map path differs from the pinned map")
    if Path(probe_args.adapter).resolve() != Path(profile["adapter"]).resolve():
        raise ContractError("sampler LoRA path differs from the selected Larry adapter")
    if Path(probe_args.adapter_loader).resolve() != Path(profile["adapter_loader"]).resolve():
        raise ContractError("sampler Larry loader path differs from the accepted native loader")

    # The original probe initializes its family-specific hash constants from
    # the selected profile. Keep the checks explicit for the adopted family.
    helpers = probe_namespace["_BASE"]
    helpers.Q4_SHA256 = profile["base_sha256"]
    helpers._CORE.Q4_SHA256 = profile["base_sha256"]
    helpers._CORE.Q4_SIZE = Path(profile["base_gguf"]).stat().st_size
    helpers._CORE.Q4_MAP_SHA256 = profile["q4_map_sha256"]
    helpers.ADAPTER_SHA256 = profile["lora_sha256"]

    # Bind explicit family/profile assets to the private trial launcher. Both
    # families share the same Larry adapter and tensor map; only the loaded
    # Q4 base family differs.
    launcher._verify_probe_sources()
    candidate_launcher = launcher
    source_identity["candidate_launcher"] = {
        "path": str(launcher_path), "sha256": _sha256_file(launcher_path),
    }
    source_identity["native_base"] = {
        "path": str(Path(profile["base_gguf"]).resolve(strict=True)),
        "sha256": profile["base_sha256"],
        "bytes": Path(profile["base_gguf"]).stat().st_size,
    }
    source_identity["native_adapter"] = {
        "path": str(Path(profile["adapter"]).resolve(strict=True)),
        "sha256": profile["lora_sha256"],
        "bytes": Path(profile["adapter"]).stat().st_size,
    }
    source_identity["gpu_uuid"] = gpu_uuid

    runtime_modules = (support, ab_runtime, candidate_launcher, helper_daemon,
                       route_stats, pdmd2_counter, intercept)
    return setup, probe_namespace, probe_args, runtime_modules


def _bind_live_load(probe_namespace: dict[str, Any], probe_args: Any,
                    support: Any, args: argparse.Namespace,
                    service_dir: Path, load_sentinel: Path,
                    runtime_root: Path, guard_dir: Path) -> dict[str, Any]:
    """Run the established per-card serial-load fence around one cold load."""
    old_root = Path(args.old_root).resolve()
    candidate_root = old_root / "larry-native" / "candidate"
    watcher = candidate_root / "fleet_bringup_load_watcher.py"
    if not watcher.is_file():
        raise FileNotFoundError(f"accepted load watcher is missing: {watcher}")
    if load_sentinel.exists():
        load_sentinel.unlink()
    service_dir.mkdir(parents=True, exist_ok=True)
    fence_log = (service_dir / "bringup-fence.log").open("w", encoding="utf-8")
    command = [str(args.python), str(watcher), "hold", "--gpu", str(args.gpu),
               "--mode", args.bringup_mode, "--gate-wait-s", str(args.gate_wait_s), "--",
               "bash", "-c", "for i in $(seq 1 %d); do [ -e '%s' ] && exit 0; sleep 1; done; exit 1"
               % (int(args.load_fence_timeout_s), load_sentinel)]
    fence = subprocess.Popen(command, stdout=fence_log, stderr=subprocess.STDOUT)
    try:
        loaded = probe_namespace["load_resident"](probe_args)
    except BaseException:
        load_sentinel.write_text(json.dumps({"load": "failed", "utc": _utc()}) + "\n")
        try:
            fence.wait(timeout=660)
        except subprocess.TimeoutExpired:
            fence.terminate()
            try:
                fence.wait(timeout=10)
            except subprocess.TimeoutExpired:
                fence.kill()
                fence.wait(timeout=10)
        finally:
            fence_log.close()
        raise
    load_sentinel.write_text(json.dumps({"load": "complete", "utc": _utc(),
                                         "gpu": args.gpu,
                                         "load_wall_seconds": loaded["load_stats"].get("load_wall_seconds")}) + "\n")
    try:
        fence.wait(timeout=660)
    except subprocess.TimeoutExpired:
        fence.terminate()
        fence.wait(timeout=10)
        raise RuntimeError("per-card load fence did not exit after sampler load")
    finally:
        fence_log.close()
    return loaded


def _route_checks(support: Any, stats: dict[str, Any], stats_before: dict[str, Any],
                  pdmd2_counter: dict[str, int], pdmd2_before: int,
                  sequence_tokens: int, nfe: int, chunk_tokens: int,
                  fastpath: dict[str, Any] | None = None) -> dict[str, Any]:
    import math
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    combo = support.harvest_trial_stats()
    support.FA_EVENT_PAIRS.clear()
    support.FOLD_EVENT_PAIRS.clear()
    fa_calls = dict(combo.get("fa_calls", {}))
    folds = dict(combo.get("fold_branch_counts", {}))
    expected_forward = nfe * 50
    expected_folds = {name: nfe * 50 for name in ("fc1", "fc2", "k", "out", "q", "v")}
    forward_delta = stats["forward_h3_block0_calls"] - stats_before["forward_h3_block0_calls"]
    expected_fa = nfe * 50 * math.ceil(sequence_tokens / chunk_tokens)
    if fastpath is not None:
        expected_fa = profile_fastpath.expected_fa_calls(fastpath, sequence_tokens, nfe, chunk_tokens)
    checks = {
        "forward_calls": forward_delta,
        "forward_calls_expected": expected_forward,
        "forward_calls_ok": forward_delta == expected_forward,
        "lora_none_violations": stats["lora_none_violations"],
        "pdmd2_calls_this_job": pdmd2_counter["count"] - pdmd2_before,
        "route": support.ROUTE,
        "fa_calls": fa_calls,
        "fa_calls_b_expected": expected_fa,
        "fa1_fallback_calls": int(combo.get("fa1_fallback_calls", -1)),
        "fa1_available": bool(combo.get("fa1_available")),
        "fold_branch_counts": folds,
        "fold_counts_expected": expected_folds,
        "fold_counts_ok": folds == expected_folds,
        "combo_stats": combo,
    }
    if fastpath is not None:
        checks["fastpath"] = fastpath
    checks["all_route_b_gates_ok"] = bool(
        checks["forward_calls_ok"] and checks["pdmd2_calls_this_job"] == 0
        and checks["lora_none_violations"] == 0 and checks["route"] == "B"
        and checks["fa1_available"] and checks["fa1_fallback_calls"] == 0
        and folds == expected_folds
        and fa_calls.get("A", 0) == 0
        and fa_calls.get("B", 0) == checks["fa_calls_b_expected"]
    )
    return checks


def _write_manifest_identity(output_dir: Path, request: RequestContract,
                             source_identity: dict[str, Any], route_report: dict[str, Any]) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    manifest = read_json_object(manifest_path)
    manifest["profile_id"] = request.profile_id
    manifest["base_family"] = request.base_family
    manifest["worker_identity"] = {
        "gpu": source_identity.get("gpu"),
        "gpu_uuid": source_identity.get("gpu_uuid"),
        "source_version": source_identity.get("source_version"),
        "loaded_source_sha256": source_identity.get("loaded_source_sha256"),
        "asset_receipt": source_identity.get("asset_receipt"),
        "base_sha256": request.base_sha256,
        "lora_sha256": request.lora_sha256,
    }
    manifest["worker_route_checks"] = route_report["checks"]
    _atomic_json(manifest_path, manifest)
    return manifest


def _guard_identity(args: argparse.Namespace, source_identity: dict[str, Any]) -> dict[str, Any]:
    return {
        **source_identity,
        "guard_dir": str((args.guard_dir or args.runtime_root / "guard").resolve()),
        "guard_policy": {"max_temperature_c": MAX_TEMPERATURE_C,
                         "min_free_gpu_mib": args.min_free_mib,
                         "min_free_physical_ddr_mib": MIN_FREE_DDR_MIB,
                         "external_fleet_guard_required": True},
    }


def _parse_job_args(probe_namespace: dict[str, Any], request: RequestContract,
                    profile: dict[str, Any], args: argparse.Namespace) -> Any:
    parsed = probe_namespace["build_arg_parser"]().parse_args([
        "--input-bundle", str(request.bundle),
        "--refined-context", str(request.refined_context),
        "--refiner-manifest", str(request.refiner_manifest),
        "--profile", request.profile_id,
        "--width", str(request.width), "--height", str(request.height),
        "--pixel-budget", str(profile["max_pixels"]),
        "--chunk-tokens", str(args.chunk_tokens),
        "--decode-rows", str(args.decode_rows),
        "--h3-query-tile", str(args.h3_query_tile),
        "--resident-preflight-mib", str(args.resident_preflight_mib),
        "--min-free-mib", str(args.min_free_mib),
        "--output-dir", str(request.output_dir),
    ])
    parsed.profile = request.profile_id
    parsed.profile_config = profile
    parsed.seed = request.seed
    parsed.requested_steps = request.steps
    parsed.steps = request.steps
    parsed.width = request.width
    parsed.height = request.height
    return parsed


def _process_job(envelope: dict[str, Any], claimed: Path, args: argparse.Namespace,
                 profile_catalog: dict[str, dict[str, Any]], base_family: str,
                 loaded_base_sha: str | None, service_root: Path,
                 runtime_root: Path, source_identity: dict[str, Any],
                 gpu_uuid: str, state: dict[str, Any], lock: threading.Lock,
                 spool_lock: Any, face: WorkerServiceFace,
                 backend: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Claim-time validation, cold load on first accepted job, then one sample."""
    profile_id = envelope.get("profile_id", envelope.get("profile"))
    profile = profile_catalog.get(str(profile_id))
    if profile is None:
        raise ContractError(f"request profile {profile_id!r} is not allowed on this actor")
    request = validate_job(envelope, profile, allowed_profiles=profile_catalog,
                           loaded_family=base_family, loaded_base_sha256=loaded_base_sha)
    if backend is None:
        _profile_config_file(runtime_root, profile_catalog)
        setup, probe_namespace, load_args, runtime_modules = _load_accepted_backend(
            args, service_root, runtime_root, profile, request, source_identity, gpu_uuid)
        support, ab_runtime, launcher, helper_daemon, stats, pdmd2_counter, intercept = runtime_modules
        state["stage"] = "loading"
        state["active_profile"] = request.profile_id
        _atomic_json(runtime_root / "worker-state.json", state)
        service = _bind_live_load(
            probe_namespace, load_args, support, args,
            runtime_root / "service", runtime_root / "load-done",
            runtime_root, Path(args.guard_dir or runtime_root / "guard"),
        )
        loaded = {
            "launcher_setup": setup,
            "probe_namespace": probe_namespace,
            "load_args": load_args,
            "service": service,
            "support": support,
            "ab_runtime": ab_runtime,
            "launcher": launcher,
            "helper_daemon": helper_daemon,
            "stats": stats,
            "pdmd2_counter": pdmd2_counter,
            "intercept": intercept,
        }
        loaded_base_sha = request.base_sha256
        identity = dict(source_identity)
        identity.update({
            "gpu_uuid": gpu_uuid,
            "loaded": True,
            "loaded_base_family": base_family,
            "loaded_base_sha256": loaded_base_sha,
            "loaded_adapter_sha256": request.lora_sha256,
            "loaded_profile": request.profile_id,
            "allowed_profiles": sorted(profile_catalog),
            "capability_profiles": sorted(profile_catalog),
            "profiles": sorted(profile_catalog),
            "load_stats": service.get("load_stats"),
        })
        source_identity.update(identity)
        with lock:
            state["loaded"] = True
            state["stage"] = "sampling"
            state["profile_identity"] = identity
            state["loaded_base_sha256"] = loaded_base_sha
            state["loaded_adapter_sha256"] = request.lora_sha256
            state["active_profile"] = request.profile_id
            state["load_stats"] = service.get("load_stats")
        _atomic_json(runtime_root / "worker-state.json", state)
        backend = loaded

    if loaded_base_sha is None:
        loaded_base_sha = request.base_sha256
    if request.base_sha256 != loaded_base_sha:
        raise ContractError("job would require replacing the immutable resident base")

    service = backend["service"]
    probe_namespace = backend["probe_namespace"]
    load_args = backend["load_args"]
    support = backend["support"]
    profile_prev = bind_loaded_profile(load_args, profile)
    job_args = _parse_job_args(probe_namespace, request, profile, args)
    geometry = {
        "width": request.width, "height": request.height,
        "frames": request.frames, "fps": request.fps,
        "latent_w": request.latent_w, "latent_h": request.latent_h,
        "latent_t": request.latent_t, "audio_length": request.audio_length,
        "video_channels": 24, "audio_channels": 32,
    }
    stats = backend["stats"]
    pdmd2_counter = backend["pdmd2_counter"]
    pdmd2_before = int(pdmd2_counter["count"])
    stats_before = dict(stats)
    support.reset_trial_stats()
    output_dir = request.output_dir
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    params = envelope.get("params", {})
    if not isinstance(params, dict):
        params = {}
    requested_chunk_tokens = int(params.get("chunk_tokens", args.chunk_tokens))
    if requested_chunk_tokens != args.chunk_tokens:
        raise ContractError("request cannot override the actor attention/MLP chunk size")
    job_args.chunk_tokens = args.chunk_tokens
    job_args.h3_query_tile = args.h3_query_tile
    job_args.decode_rows = args.decode_rows
    job_args.resident_preflight_mib = args.resident_preflight_mib
    job_args.min_free_mib = args.min_free_mib

    candidate_module = None
    candidate_load_reason = "candidate_release_missing"
    candidate_path = (service_root / "optimizations" /
                      "larry-qresident-pair2-v1" / "candidate_binding.py")
    if candidate_path.is_file():
        try:
            candidate_module = _load_module(
                candidate_path, "_h3_larry_qresident_pair2_binding")
            candidate_load_reason = "candidate_binding_loaded"
        except Exception as exc:
            candidate_load_reason = f"candidate_binding_load_failed:{type(exc).__name__}"
    candidate_fastpath_receipt: dict[str, Any] = {"mode": "baseline", "reason": candidate_load_reason}
    try:
        with (request_shape(probe_namespace, service, geometry=geometry),
              profile_fastpath.bind_for_job(service_root, request.profile_id,
                                            request.output_dir.parent / "request.json") as fastpath):
            if candidate_module is None:
                manifest = service["sample_once"](job_args, nfe=request.steps)
            else:
                with candidate_module.bind_candidates_for_job(
                    service_root=service_root, profile=request.profile_id, request=request,
                    request_file=request.output_dir.parent / "request.json", service=service,
                    support=support, fastpath_receipt=fastpath,
                    sampler_path=Path(probe_namespace["__file__"]),
                    sampler_sha256=_sha256_file(Path(probe_namespace["__file__"]))) as candidate_fastpath_receipt:
                    manifest = service["sample_once"](job_args, nfe=request.steps)
                candidate_fastpath_receipt = dict(candidate_fastpath_receipt)
        sequence_tokens = int(manifest.get("i2v", {}).get("sequence_tokens", 0))
        route = _route_checks(support, stats, stats_before, pdmd2_counter,
                              pdmd2_before, sequence_tokens, request.steps,
                              args.chunk_tokens, fastpath)
        route_report = {
            "schema": "h3-unified-larry-resident-route-check-v1",
            "status": "PASS" if route["all_route_b_gates_ok"] else "FAIL",
            "profile": request.profile_id,
            "base_family": request.base_family,
            "steps": request.steps,
            "frames": request.frames,
            "width": request.width,
            "height": request.height,
            "checks": route,
            "source_version": source_identity.get("source_version"),
        }
        _atomic_json(output_dir / "resident-route-checks.json", route_report)
        if not route["all_route_b_gates_ok"]:
            raise RuntimeError("resident SM70 fold/FA1 route checks failed")
        manifest = _write_manifest_identity(output_dir, request, source_identity, route_report)
        manifest["candidate_fastpath"] = candidate_fastpath_receipt
        _atomic_json(output_dir / "manifest.json", manifest)
        if not (output_dir / "packed_final_latent.f32").is_file():
            raise RuntimeError("resident sampler completed without packed final latent")
        sample_result = {
            "task_id": request.task_id,
            "status": "DONE",
            "profile": request.profile_id,
            "task": request.task,
            "conditioning_mode": request.conditioning_mode,
            "base_family": request.base_family,
            "width": request.width, "height": request.height,
            "frames": request.frames, "fps": request.fps,
            "latent_t": request.latent_t, "audio_length": request.audio_length,
            "steps": request.steps, "seed": request.seed,
            "reference_count": request.reference_count,
            "output_dir": str(output_dir),
            "manifest_path": str(output_dir / "manifest.json"),
            "route_report": str(output_dir / "resident-route-checks.json"),
            "sampler_seconds": manifest.get("execution", {}).get("seconds"),
            "packed_final_latent_sha256": _sha256_file(output_dir / "packed_final_latent.f32"),
            "profile_identity": source_identity,
        }
        restore_loaded_profile(load_args, profile_prev)
        return sample_result, backend
    except BaseException:
        restore_loaded_profile(load_args, profile_prev)
        raise


def _profile_config_file(runtime_root: Path,
                         catalog: dict[str, dict[str, Any]]) -> Path:
    path = runtime_root / "profiles.json"
    serializable = {}
    for name, profile in catalog.items():
        serializable[name] = {
            "profile": name,
            "base": profile["base"],
            "lora": profile["lora"],
            "default_steps": 6,
            "lora_scale": 1.0,
            "profile_lora_kind": "larry_v4_600",
            "mode": "t2v" if profile["task"] == "T2V" else "ref2v",
        }
    _atomic_json(path, serializable)
    return path


def _bootstrap_resident(args: argparse.Namespace, service_root: Path,
                        runtime_root: Path, profile_catalog: dict[str, dict[str, Any]],
                        bootstrap_profile: str, source_identity: dict[str, Any],
                        gpu_uuid: str, state: dict[str, Any],
                        lock: threading.Lock) -> tuple[dict[str, Any], str]:
    """Load a source-bound bundle into the resident model without sampling it."""
    profile = profile_catalog.get(bootstrap_profile)
    if profile is None:
        raise ContractError("--bootstrap-profile is not enabled in --profiles")
    request = validate_bootstrap_bundle(args.bootstrap_bundle, profile,
                                       runtime_root=runtime_root)
    setup, probe_namespace, load_args, runtime_modules = _load_accepted_backend(
        args, service_root, runtime_root, profile, request, source_identity, gpu_uuid)
    support, ab_runtime, launcher, helper_daemon, stats, pdmd2_counter, intercept = runtime_modules
    state["stage"] = "loading"
    _atomic_json(runtime_root / "worker-state.json", state)
    geometry = {
        "width": request.width, "height": request.height,
        "frames": request.frames, "fps": request.fps,
        "latent_w": request.latent_w, "latent_h": request.latent_h,
        "latent_t": request.latent_t, "audio_length": request.audio_length,
        "video_channels": 24, "audio_channels": 32,
    }
    with contract_shape(probe_namespace, geometry=geometry):
        service = _bind_live_load(
            probe_namespace, load_args, support, args,
            runtime_root / "service", runtime_root / "load-done",
            runtime_root, Path(args.guard_dir or runtime_root / "guard"),
        )
    loaded_base_sha = request.base_sha256
    identity = dict(source_identity)
    identity.update({
        "gpu": args.gpu,
        "gpu_uuid": gpu_uuid,
        "loaded": True,
        "loaded_base_family": request.base_family,
        "loaded_base_sha256": loaded_base_sha,
        "loaded_adapter_sha256": request.lora_sha256,
        "loaded_profile": bootstrap_profile,
        "allowed_profiles": sorted(profile_catalog),
        "capability_profiles": sorted(profile_catalog),
        "profiles": sorted(profile_catalog),
        "bootstrap_bundle": str(request.bundle),
        "bootstrap_bundle_sha256": _sha256_file(request.bundle / "sampler-manifest.json"),
        "load_stats": service.get("load_stats"),
    })
    source_identity.update(identity)
    backend = {
        "launcher_setup": setup,
        "probe_namespace": probe_namespace,
        "load_args": load_args,
        "service": service,
        "support": support,
        "ab_runtime": ab_runtime,
        "launcher": launcher,
        "helper_daemon": helper_daemon,
        "stats": stats,
        "pdmd2_counter": pdmd2_counter,
        "intercept": intercept,
    }
    with lock:
        state["loaded"] = True
        state["stage"] = "ready"
        state["profile_identity"] = identity
        state["loaded_base_sha256"] = loaded_base_sha
        state["loaded_adapter_sha256"] = request.lora_sha256
        state["loaded_profile"] = bootstrap_profile
        state["capability_profiles"] = sorted(profile_catalog)
        state["profiles"] = sorted(profile_catalog)
        state["load_stats"] = service.get("load_stats")
        state["last_sample"] = None
    _atomic_json(runtime_root / "worker-state.json", state)
    return backend, loaded_base_sha


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    service_root = SERVICE_ROOT
    base_family = normalize_family(args.base_family)
    profile_ids = _profile_ids(args.profiles)
    if base_family == "ref2va" and any("t2v" in item for item in profile_ids):
        raise ContractError("FL2VA T2V profiles cannot be configured on a Ref2VA actor")
    if base_family == "fl2va" and any("ref" in item for item in profile_ids):
        raise ContractError("Ref2VA reference profiles cannot be configured on an FL2VA actor")
    runtime_root = args.runtime_root.resolve()
    runtime_root.mkdir(parents=True, exist_ok=False)
    args.spool = args.spool.resolve()
    args.socket = args.socket.resolve()
    args.old_root = args.old_root.resolve(strict=True)
    args.q4_map = args.q4_map.resolve(strict=True)
    args.q4_runtime = args.q4_runtime.resolve(strict=True)
    if _sha256_file(args.q4_map) != "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a":
        raise ContractError("Q4 tensor map differs from the accepted source pin")

    source_version = verify_runtime_source_version(service_root, args.source_version)
    accepted_sources = verify_accepted_sources(service_root, args.old_root)
    catalog = load_profile_catalog(service_root, profile_ids=profile_ids, q4_map=args.q4_map)
    validate_profile_capabilities(catalog, base_family=base_family)
    for profile in catalog.values():
        profile["q4_map"] = str(args.q4_map)
        profile["adapter_loader"] = str(args.old_root / "larry-native" / "folding.py")
        if not Path(profile["adapter_loader"]).is_file():
            raise FileNotFoundError(profile["adapter_loader"])
    if bool(args.bootstrap_bundle) != bool(args.bootstrap_profile):
        raise ContractError("--bootstrap-bundle and --bootstrap-profile must be supplied together")
    if args.bootstrap_profile and args.bootstrap_profile not in catalog:
        raise ContractError("--bootstrap-profile must be included in --profiles")

    profile_for_receipt = catalog[profile_ids[0]]
    asset_receipt_verified = verify_asset_receipts(profile_for_receipt, args.asset_receipt)
    persisted_receipt_path = runtime_root / "asset-receipt.json"
    persisted_receipt = {
        "schema": "h3-unified-worker-asset-receipt-v1",
        "verified_at": _utc(),
        "source_receipts": asset_receipt_verified["receipt_paths"],
        "assets": [asset_receipt_verified[slot]
                   for slot in ("base", "adapter")],
    }
    _atomic_json(persisted_receipt_path, persisted_receipt)
    try:
        actual_uuid, temp_c = _gpu_identity(args.gpu)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"could not verify GPU {args.gpu} identity through nvidia-smi") from exc
    if temp_c is not None and temp_c >= MAX_TEMPERATURE_C:
        raise RuntimeError(f"GPU {args.gpu} is at {temp_c:g} C, above the {MAX_TEMPERATURE_C} C worker gate")

    for profile in catalog.values():
        profile["asset_receipt_verified"] = asset_receipt_verified
        profile["asset_receipt"] = str(persisted_receipt_path.resolve())
        profile["base_bytes"] = int(asset_receipt_verified["base"]["bytes"])
        profile["adapter_bytes"] = int(asset_receipt_verified["adapter"]["bytes"])
        profile["gpu_uuid"] = actual_uuid

    identity = {
        "worker": "unified-larry-resident-v1",
        "source_path": str(Path(__file__).resolve()),
        "source_sha256": _sha256_file(Path(__file__).resolve()),
        "gpu": args.gpu,
        "gpu_uuid": actual_uuid,
        "base_family": base_family,
        "loaded_base_sha256": None,
        "loaded_adapter_sha256": None,
        "source_version": source_version,
        "loaded_source_sha256": source_version,
        "accepted_backend_sources": accepted_sources,
        "asset_receipt": str(persisted_receipt_path.resolve()),
        "asset_receipt_verified": asset_receipt_verified,
        "allowed_profiles": sorted(catalog),
        "capability_profiles": sorted(catalog),
        "profiles": sorted(catalog),
        "guard_dir": str((args.guard_dir or runtime_root / "guard").resolve()),
        "guard_policy": {"max_temperature_c": MAX_TEMPERATURE_C,
                         "min_free_gpu_mib": args.min_free_mib,
                         "min_free_physical_ddr_mib": MIN_FREE_DDR_MIB,
                         "external_fleet_guard_required": True},
    }
    _profile_config_file(runtime_root, catalog)
    spool = args.spool
    for subdir in ("NEW", "CLAIMED", "DONE", "FAILED"):
        (spool / "jobs" / subdir).mkdir(parents=True, exist_ok=True)
    lock_path = spool / "spool.lock"
    spool_lock = lock_path.open("a+")
    try:
        fcntl.flock(spool_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise RuntimeError(f"another worker owns the spool {spool}") from exc

    state: dict[str, Any] = {
        "service": "unified-larry-resident-v1",
        "gpu": args.gpu, "gpu_uuid": actual_uuid, "pid": os.getpid(),
        "base_family": base_family, "allowed_profiles": sorted(catalog),
        "profile": profile_ids[0], "active_profile": None,
        "capability_profiles": sorted(catalog), "profiles": sorted(catalog),
        "profile_identity": identity,
        "started_utc": _utc(), "started_ts": time.time(),
        "stage": "awaiting_first_job", "loaded": False,
        "jobs_seen": 0, "jobs_completed": 0, "jobs_failed": 0,
        "busy_task_id": None, "shutdown_requested": False, "fatal": None,
        "load_stats": None, "last_activity_ts": time.time(),
    }
    _atomic_json(runtime_root / "worker-state.json", state)
    lock = threading.Lock()
    marker_path = (args.job_marker_file or (runtime_root / "job-markers.jsonl")).resolve()
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_stream = marker_path.open("a", encoding="utf-8")

    def marker(payload: dict[str, Any]) -> None:
        marker_stream.write(json.dumps({"ts": time.time(), "utc": _utc(), **payload},
                                       allow_nan=False) + "\n")
        marker_stream.flush()

    face = WorkerServiceFace(state, lock, args.socket, spool / "heartbeat.json")
    face.start()
    shutdown = {"flag": False}

    def on_signal(signum: int, _frame: Any) -> None:
        shutdown["flag"] = True
        with lock:
            state["shutdown_requested"] = True
            state["stage"] = "draining"

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    backend: dict[str, Any] | None = None
    loaded_base_sha: str | None = None
    exit_code = 0
    try:
        if args.bootstrap_bundle is not None:
            args.bootstrap_bundle = args.bootstrap_bundle.resolve(strict=True)
            bootstrap_profile = str(args.bootstrap_profile)
            with lock:
                state["stage"] = "loading"
            _atomic_json(runtime_root / "worker-state.json", state)
            backend, loaded_base_sha = _bootstrap_resident(
                args, service_root, runtime_root, catalog, bootstrap_profile,
                identity, actual_uuid, state, lock)
        while True:
            with lock:
                requested = bool(state["shutdown_requested"]) or shutdown["flag"]
            if requested:
                with lock:
                    state["stage"] = "draining"
                break
            if args.max_jobs and state["jobs_seen"] >= args.max_jobs:
                break
            claimed = _claim_job(spool)
            if claimed is None:
                time.sleep(0.5)
                continue
            try:
                envelope = _read_envelope(claimed)
            except Exception as exc:
                with lock:
                    state["jobs_seen"] += 1
                    state["jobs_failed"] += 1
                _finish_job(spool, {"task_id": claimed.stem}, claimed, "FAILED",
                            {"error_class": "deterministic", "error": f"invalid envelope: {exc}"})
                continue
            task_id = str(envelope.get("task_id") or envelope.get("job_id") or claimed.stem)
            with lock:
                state["jobs_seen"] += 1
                state["busy_task_id"] = task_id
                state["stage"] = "loading" if backend is None else "sampling"
                state["last_activity_ts"] = time.time()
                state["active_profile"] = envelope.get("profile_id", envelope.get("profile"))
            _atomic_json(runtime_root / "worker-state.json", state)
            marker({"event": "job_window", "phase": "open", "task_id": task_id,
                    "profile": envelope.get("profile_id", envelope.get("profile")),
                    "bundle": envelope.get("bundle")})
            started = time.monotonic()
            try:
                result, backend = _process_job(
                    envelope, claimed, args, catalog, base_family, loaded_base_sha,
                    service_root, runtime_root, identity, actual_uuid, state, lock,
                    spool_lock, face, backend)
                if loaded_base_sha is None:
                    loaded_base_sha = identity.get("loaded_base_sha256")
                result["profile_identity"] = state["profile_identity"]
                result["worker_wall_seconds"] = round(time.monotonic() - started, 3)
                marker({"event": "job_window", "phase": "close", "task_id": task_id,
                        "status": "completed"})
                _finish_job(spool, envelope, claimed, "DONE", result)
                with lock:
                    state["jobs_completed"] += 1
                    state["busy_task_id"] = None
                    state["active_profile"] = None
                    state["stage"] = "ready"
                    state["last_activity_ts"] = time.time()
                    state["last_job"] = result
                _atomic_json(runtime_root / "worker-state.json", state)
            except BaseException as exc:
                deterministic = isinstance(exc, (ContractError, ValueError, TypeError,
                                                 FileNotFoundError, FileExistsError,
                                                 AssertionError, FloatingPointError))
                error = {"error_class": "deterministic" if deterministic else "sampler_failure",
                         "error": f"{type(exc).__name__}: {exc}",
                         "traceback": traceback.format_exc()[-8000:]}
                marker({"event": "job_window", "phase": "close", "task_id": task_id,
                        "status": "failed", "reason": error["error_class"]})
                _finish_job(spool, envelope, claimed, "FAILED", error)
                with lock:
                    state["jobs_failed"] += 1
                    state["busy_task_id"] = None
                    state["active_profile"] = None
                    state["last_activity_ts"] = time.time()
                    state["last_error"] = error
                    state["stage"] = "ready" if backend is not None and deterministic else "failed"
                    if not deterministic:
                        state["fatal"] = error
                _atomic_json(runtime_root / "worker-state.json", state)
                if not deterministic:
                    exit_code = 2
                    break
    except BaseException as exc:
        exit_code = 2
        fatal = {"error_class": type(exc).__name__, "error": str(exc),
                 "traceback": traceback.format_exc()[-8000:]}
        with lock:
            state["fatal"] = fatal
            state["stage"] = "failed"
        _atomic_json(runtime_root / "worker-state.json", state)
    finally:
        with lock:
            state["stage"] = "stopped" if exit_code == 0 else "failed"
            state["busy_task_id"] = None
        face.stop()
        marker_stream.close()
        for leftover in (spool / "jobs" / "CLAIMED").glob("*.json"):
            try:
                envelope = _read_envelope(leftover)
            except Exception:
                envelope = {"task_id": leftover.stem}
            _finish_job(spool, envelope, leftover, "FAILED",
                        {"error_class": "worker_shutdown",
                         "error": "daemon stopped; submit a new API job"})
        if backend is not None:
            try:
                backend["service"]["reset_job_scratch"]()
                import torch
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            fcntl.flock(spool_lock, fcntl.LOCK_UN)
        except OSError:
            pass
        spool_lock.close()
        _atomic_json(runtime_root / "worker-state.json", state)
        summary = {
            "schema": "h3-unified-larry-resident-summary-v1",
            "status": state["stage"], "gpu": args.gpu,
            "pid": os.getpid(), "base_family": base_family,
            "profile_identity": state.get("profile_identity"),
            "jobs_seen": state["jobs_seen"],
            "jobs_completed": state["jobs_completed"],
            "jobs_failed": state["jobs_failed"],
            "exit_code": exit_code,
            "spool": str(spool), "socket": str(args.socket),
            "runtime_root": str(runtime_root),
        }
        _atomic_json(runtime_root / "worker-summary.json", summary)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

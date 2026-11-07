#!/usr/bin/env python3
"""Prepare or start one guarded Larry v4-600 T2V544 resident worker.

The worker is pinned to the isolated pure-text trial. It reuses the live-DDR
resident entry and the accepted Larry/SM70 runtime, and serves at most one job.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any


PROFILE_ID = "larry-t2v544"
GPU_ID = 1
GPU_UUID = "GPU-ac5b33c1-276d-c1ae-15a6-46f7894daefb"
NUMA_NODE = 0
TRIAL_NAME = "larry-t2v544-20261103"
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TRIAL_ROOT = SERVICE_ROOT / "trials" / TRIAL_NAME
RUNTIME_ROOT = TRIAL_ROOT / "runtime"
CONTRACT_FILE = TRIAL_ROOT / "inputs" / "T2V_CONTRACT.json"
JOB_DEFAULT = Path("/home/debian/research/h3-service/data/jobs/t2v544-kobe-001")
FLEET_ROOT_DEFAULT = Path("/home/debian/research/h3-fleet-20261102")
PYTHON_DEFAULT = Path("/home/user1/ac922-video-a14b-research-20261024/venv/bin/python")
Q4_RUNTIME_DEFAULT = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
Q4_MAP_DEFAULT = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json")
MAX_DDR_MIB = 8192


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")


def read_contract(path: Path = CONTRACT_FILE) -> dict[str, Any]:
    contract = read_json(path)
    expected = {
        "schema": "h3-larry-t2v544-input-contract-v1",
        "profile_id": PROFILE_ID,
        "task": "T2V",
        "conditioning_mode": "text_only",
        "references": [],
        "reference_count": 0,
    }
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"T2V contract {key} differs from the pinned pure-text trial")
    request = contract.get("request", {})
    pinned = {"width": 544, "height": 960, "frames": 124, "fps": 24,
              "steps": 6, "seed": 44, "cfg": 1.0, "lora_strength": 1.0,
              "video_shift": 12.0, "audio_shift": 3.0, "scheduler": "simple"}
    for key, value in pinned.items():
        if request.get(key) != value:
            raise ValueError(f"T2V contract request {key} must remain {value!r}")
    base = contract.get("base_model", {})
    larry = contract.get("larry_refiner", {})
    grid = contract.get("adaln_grid", {})
    if (base.get("branch") != "FL2VA"
            or base.get("path") != "/home/debian/research/h3-fleet-20261102/fasth3/assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf"
            or base.get("sha256") != "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
            or larry.get("path") != "/home/debian/research/h3-fleet-20261102/larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors"
            or larry.get("sha256") != "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
            or int(larry.get("static_pair_count", -1)) != 8
            or int(larry.get("blocks", -1)) != 2
            or larry.get("modules_per_block") != ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
            or larry.get("strength") != 1.0
            or grid.get("path") != "/home/debian/research/h3-fleet-20261102/larry-assets/h3_silu_temb_grid.safetensors"
            or grid.get("sha256") != "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"):
        raise ValueError("T2V contract base or Larry adapter identity differs from the pinned trial")
    return contract


def validate_prepared_job(job: Path, result_path: Path | None = None,
                          contract_path: Path = CONTRACT_FILE) -> dict[str, Any]:
    contract = read_contract(contract_path)
    result_file = result_path or job / "prepare-result.json"
    result = read_json(result_file)
    if (result.get("schema") != "h3-larry-t2v-job-v1"
            or result.get("status") != "READY_FOR_MATCHED_SAMPLER"
            or result.get("profile_id") != PROFILE_ID
            or result.get("task") != "T2V"
            or result.get("conditioning_mode") != "text_only"
            or result.get("reference_count") != 0
            or result.get("references") != []):
        raise ValueError("prepared job result does not attest a ready zero-reference Larry T2V job")

    bundle = Path(result["bundle"]).resolve(strict=True)
    manifest_path = bundle / "sampler-manifest.json"
    sampler = read_json(manifest_path)
    request = result.get("request", {})
    requested = contract["request"]
    for key in ("width", "height", "frames", "fps", "steps", "seed"):
        if request.get(key) != requested[key]:
            raise ValueError(f"prepared request {key} differs from T2V_CONTRACT.json")
    if (sampler.get("profile_id") != PROFILE_ID
            or sampler.get("task") != "T2V"
            or sampler.get("conditioning_mode") != "text_only"
            or sampler.get("reference_count") != 0
            or sampler.get("references") != []):
        raise ValueError("sampler manifest does not explicitly declare text-only T2V and zero references")
    geometry = sampler.get("geometry", {})
    if ([int(geometry.get(key, -1)) for key in ("width", "height", "frames", "fps", "latent_w", "latent_h", "latent_t")]
            != [544, 960, 124, 24, 34, 60, 37]):
        raise ValueError("prepared T2V sampler geometry differs from 544x960x124f")
    sampling = sampler.get("sampling", {})
    if (int(sampling.get("nfe", -1)) != 6
            or sampling.get("scheduler") != "simple"
            or float(sampling.get("video_shift", -1)) != 12.0
            or float(sampling.get("audio_shift", -1)) != 3.0
            or float(sampling.get("cfg", -1)) != 1.0
            or int(sampler.get("seed", -1)) != 44):
        raise ValueError("prepared schedule or seed differs from the Larry author T2V contract")
    base = contract["base_model"]
    larry = contract["larry_refiner"]
    if (sampler.get("base_model", {}).get("sha256") != base["sha256"]
            or sampler.get("base_model", {}).get("branch") != "FL2VA"
            or sampler.get("lora", {}).get("sha256") != larry["sha256"]
            or float(sampler.get("lora", {}).get("scale", -1)) != 1.0):
        raise ValueError("prepared sampler base or adapter differs from the pinned FL2VA/Larry recipe")

    references = read_json(bundle / "ref-latents.json")
    if (references.get("references") != []
            or references.get("reference_count", 0) not in (0, None)):
        raise ValueError("T2V bundle must preserve an explicit empty reference index")
    token_count = (bundle / "text_tags.bin").stat().st_size // 4
    condition = bundle / "context.bin"
    if token_count <= 0 or condition.stat().st_size != token_count * 5120 * 4:
        raise ValueError("raw text condition is not token-major F32 [tokens,5120]")
    refined = bundle / "refiner" / "refined_context.f32"
    refiner_manifest_path = bundle / "refiner" / "manifest.json"
    if refined.stat().st_size != token_count * 5376 * 4:
        raise ValueError("Larry refined context is not token-major F32 [tokens,5376]")
    refiner = read_json(refiner_manifest_path)
    refiner_weights = refiner.get("weights", {})
    if (refiner.get("finite") is not True
            or refiner.get("condition_identity", {}).get("ordered") != []
            or refiner.get("input_condition", {}).get("sha256") != sha256_file(condition)
            or refiner.get("input_condition", {}).get("tags_sha256") != sha256_file(bundle / "text_tags.bin")
            or refiner_weights.get("dit_sha256") != base["sha256"]
            or refiner_weights.get("adapter_sha256") != larry["sha256"]
            or float(refiner_weights.get("effective_scale", -1)) != 1.0
            or refiner.get("output_sha256") != sha256_file(refined)):
        raise ValueError("Larry refiner manifest does not bind this zero-reference FL2VA request")
    if sampler.get("refiner_manifest_sha256") != sha256_file(refiner_manifest_path):
        raise ValueError("sampler manifest does not bind the selected Larry refiner manifest")
    prompt = bundle / "effective-prompt.txt"
    if sampler.get("prompt", {}).get("sha256") != sha256_file(prompt):
        raise ValueError("prepared prompt hash differs from the sampler manifest")
    exact_line = contract["required_dialogue_exact"]
    if prompt.read_text(encoding="utf-8").lower().count(exact_line) != 1:
        raise ValueError("prepared prompt does not preserve the exact requested dialogue once")

    files = sampler.get("bundle_files", {})
    for name in ("context.bin", "text_tags.bin", "encoder_token_ids.i32",
                 "encoder_qwen_positions.i32", "packed_input.bin", "model_input.bin"):
        path = bundle / name
        record = files.get(name)
        if (not path.is_file() or not isinstance(record, dict)
                or int(record.get("bytes", -1)) != path.stat().st_size
                or record.get("sha256") != sha256_file(path)):
            raise ValueError(f"prepared bundle file record failed for {name}")
    packed = files["packed_input.bin"]
    if (packed["bytes"] != 25 * 37 * 60 * 34 * 4
            or packed["sha256"] != files["model_input.bin"]["sha256"]):
        raise ValueError("prepared sigma-one input must match the 544x960 H3 tensor shape")
    if result.get("bundle_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("prepare result does not bind the sampler manifest hash")
    return {"job": str(job.resolve()), "result": str(result_file.resolve()),
            "bundle": str(bundle), "sampler_manifest": str(manifest_path),
            "sampler_manifest_sha256": sha256_file(manifest_path),
            "refiner_manifest": str(refiner_manifest_path),
            "refined_context": str(refined), "text_tokens": token_count,
            "reference_count": 0, "request": request,
            "initial_state_sha256": packed["sha256"]}


def build_recipe(contract: dict[str, Any], q4_map: Path) -> dict[str, Any]:
    request = contract["request"]
    width, height = int(request["width"]), int(request["height"])
    return {
        "enabled": True, "mode": "t2v", "task": "T2V",
        "conditioning_mode": "text_only", "base": contract["base_model"],
        "frames": int(request["frames"]), "fps": int(request["fps"]),
        "cfg": float(request["cfg"]), "lora_scale": float(request["lora_strength"]),
        "max_references": 0, "resize": "none", "variable_steps": False,
        "width": width, "height": height, "min_pixels": width * height,
        "max_pixels": width * height, "default_steps": int(request["steps"]),
        "trained_steps": None, "video_shift": float(request["video_shift"]),
        "audio_shift": float(request["audio_shift"]),
        "lora": contract["larry_refiner"], "lora_kind": "larry_v4_600",
        "profile_lora_kind": "larry_v4_600", "max_reference_images": 0,
        "recommended_steps": [6], "schedule": "Larry author TurboSampler / Simple",
        "adaln_grid": contract["adaln_grid"],
        "q4_map": str(q4_map),
        "q4_map_sha256": "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a",
    }


def build_live_identity_receipt(contract: dict[str, Any], cpu_receipt_path: Path,
                                larry_receipt_path: Path) -> dict[str, Any]:
    """Translate the full-file source receipts into the daemon's inode guard."""
    cpu = read_json(cpu_receipt_path)
    if (cpu.get("status") != "CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED"
            or cpu.get("base_branch") != "FL2VA"):
        raise ValueError("pinned FL2VA CPU asset receipt is not a passing source receipt")
    larry = read_json(larry_receipt_path)
    dit = cpu.get("files", {}).get("dit", {})
    adapter_record = larry.get("lora", {})
    contract_base = contract["base_model"]
    contract_lora = contract["larry_refiner"]
    sources = [
        (dit, contract_base["path"], contract_base["sha256"], 11_420_663_904),
        (adapter_record, contract_lora["path"], contract_lora["sha256"], 779_849_816),
    ]
    rows = []
    for source, expected_path, expected_sha, expected_bytes in sources:
        source_path = source.get("path", Path(expected_path).name)
        source_sha = source.get("sha256", source.get("publisher_sha256"))
        source_bytes = source.get("bytes", source.get("header_inspection", {}).get("bytes"))
        source_path_matches = (
            Path(str(source_path)).resolve() == Path(expected_path).resolve()
            if Path(str(source_path)).is_absolute()
            else Path(str(source_path)).name == Path(expected_path).name)
        if (not source_path_matches
                or source_sha != expected_sha or int(source_bytes or -1) != expected_bytes):
            raise ValueError(f"source asset receipt differs from the pinned runtime artifact: {expected_path}")
        path = Path(expected_path).resolve(strict=True)
        stat = path.stat()
        if stat.st_size != expected_bytes:
            raise ValueError(f"runtime asset byte size changed: {path}")
        rows.append({"path": str(path), "resolved": str(path),
                     "bytes": expected_bytes, "sha256": expected_sha,
                     "inode": stat.st_ino,
                     "identity_source": "matching full-file SHA receipt plus current path/size/inode"})
    return {"schema": "larry-t2v544-runtime-asset-identity-v1",
            "profile_id": PROFILE_ID, "task": "T2V", "assets": rows,
            "source_receipts": {
                "fl2va_cpu_receipt": str(cpu_receipt_path),
                "fl2va_cpu_receipt_sha256": sha256_file(cpu_receipt_path),
                "larry_author_receipt": str(larry_receipt_path),
                "larry_author_receipt_sha256": sha256_file(larry_receipt_path)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(GPU_ID,), required=True,
                        help="the reserved, currently idle GPU1 only")
    parser.add_argument("--job", type=Path, default=JOB_DEFAULT)
    parser.add_argument("--prepared-result", type=Path)
    parser.add_argument("--root", type=Path, default=FLEET_ROOT_DEFAULT)
    parser.add_argument("--trial-root", type=Path, default=TRIAL_ROOT)
    parser.add_argument("--python", type=Path, default=PYTHON_DEFAULT)
    parser.add_argument("--q4-runtime", type=Path, default=Q4_RUNTIME_DEFAULT)
    parser.add_argument("--q4-map", type=Path, default=Q4_MAP_DEFAULT)
    parser.add_argument("--asset-receipt", type=Path,
                        default=Path("/home/debian/research/h3-fleet-20261102/fasth3/candidate/CPU_ASSETS_FL2VA_T2VA.json"))
    parser.add_argument("--larry-receipt", type=Path,
                        default=Path("/home/debian/research/h3-fleet-20261102/larry-assets/ASSET_RECEIPT.json"))
    parser.add_argument("--prepare-only", action="store_true",
                        help="write/print a source-bound launch plan without starting the guard or worker")
    args = parser.parse_args()

    contract = read_contract()
    prepared = validate_prepared_job(args.job, args.prepared_result)
    if not args.python.is_file():
        raise FileNotFoundError(f"pinned remote Python runtime is missing: {args.python}")
    if not args.q4_map.is_file():
        raise FileNotFoundError(f"pinned Q4 tensor map is missing: {args.q4_map}")
    if sha256_file(args.q4_map) != "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a":
        raise ValueError("Q4 tensor map differs from the validated SM70 runtime")
    receipt = build_live_identity_receipt(contract, args.asset_receipt, args.larry_receipt)

    profile = build_recipe(contract, args.q4_map)
    runtime_root = args.root.resolve()
    candidate = runtime_root / "larry-native" / "candidate"
    native_root = runtime_root / "larry-native"
    socket_path = Path("/dev/shm/h3-trial-larry-t2v544-gpu1.sock")
    spool = Path("/dev/shm/h3-trial-larry-t2v544-gpu1")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    run = args.trial_root / "runs" / "gpu1" / run_id
    run_config = run / "config"
    run_config.mkdir(parents=True, exist_ok=False)
    recipe_file = run_config / "recipes.json"
    fleet_file = run_config / "fleet.json"
    asset_file = run_config / "asset-receipt.json"
    write_json_exclusive(recipe_file, {PROFILE_ID: profile})
    card = {"gpu": GPU_ID, "uuid": GPU_UUID, "profile": PROFILE_ID,
            "width": int(contract["request"]["width"]),
            "height": int(contract["request"]["height"]),
            "chunk_tokens": 1024, "h3_query_tile": 128,
            "enabled": True, "socket": str(socket_path), "spool": str(spool),
            "numa_node": NUMA_NODE, "bringup_mode": "ref2v_544p_v01",
            "id": "gpu1-larry-t2v544"}
    fleet = {"root": str(runtime_root), "job_timeout_s": 7200,
             "sampler_cards": [card], "python": str(args.python),
             "limits": {"temperature_stop_c": 65, "gpu_min_free_mib": 256,
                        "min_free_physical_ddr_mib": MAX_DDR_MIB}}
    write_json_exclusive(fleet_file, fleet)
    write_json_exclusive(asset_file, receipt)

    marker = run / "job-markers.jsonl"
    guard = run / "guard"
    sentinel = run / "load-done"
    service_out = run / "service"
    child = [str(args.python), str(SERVICE_ROOT / "service" / "resident_entry.py"),
             "--gpu", str(GPU_ID), "--spool-root", str(spool),
             "--sock-path", str(socket_path), "--service-out", str(service_out),
             "--guard-dir", str(guard), "--load-sentinel", str(sentinel),
             "--job-marker-file", str(marker), "--chunk-tokens", "1024",
             "--h3-query-tile", "128", "--resident-preflight-mib", "448",
             "--min-free-mib", "256", "--bringup-mode", card["bringup_mode"],
             "--gate-wait-s", "3600", "--load-fence-timeout-s", "1500",
             "--max-jobs", "0", "--idle-exit-s", "0",
             "--oom-reload-budget", "0", "--consecutive-fault-limit", "1"]
    guard_command = [str(args.python), str(runtime_root / "control" / "fleet_guard.py"),
                     "--gpu", str(GPU_ID), "--out", str(guard), "--timeout", "0",
                     "--daemon", "--no-kill-on-job-fault", "--ddr-launch-window-s", "0",
                     "--defer-bound-raise-on-load-window", "--orphan-tolerance-mib", "1024",
                     "--job-marker-file", str(marker), "--watch-source", str(RUNTIME_ROOT / "candidate"),
                     "--", "numactl", "--cpunodebind", str(NUMA_NODE), "--membind", str(NUMA_NODE),
                     *child]

    pythonpath = [str(RUNTIME_ROOT / "candidate"), str(candidate),
                  "/home/debian/ac922-vllm/venv/lib/python3.11/site-packages",
                  "/home/debian/h3-i2v-entry-20261030/probe",
                  "/home/debian/h3-fold-fa1-20261030/candidate",
                  str(args.q4_runtime)]
    env = {
        "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "H3_PROFILE": PROFILE_ID, "H3_PROFILE_FILE": str(recipe_file),
        "H3_FLEET_FILE": str(fleet_file), "H3_ASSET_RECEIPT": str(asset_file),
        "H3_Q4_RUNTIME": str(args.q4_runtime),
        "H3_RESIDENT_DAEMON": str(RUNTIME_ROOT / "candidate" / "larry_t2v544_resident_daemon.py"),
        "H3_LARRY_NATIVE_ROOT": str(native_root),
        "H3_LARRY_CANDIDATE_ROOT": str(candidate),
        "H3_BASE_GGUF": contract["base_model"]["path"],
        "H3_I2V_BUNDLE": prepared["bundle"],
        "H3_I2V_REFINED": prepared["refined_context"],
        "H3_I2V_REFINER_MANIFEST": prepared["refiner_manifest"],
        "H3_I2V_ADAPTER": contract["larry_refiner"]["path"],
        "H3_I2V_ADAPTER_LOADER": str(native_root / "folding.py"),
        "H3_STEPS": "6", "H3_VIDEO_SHIFT": "12.0", "H3_AUDIO_SHIFT": "3.0",
        "H3_I2V_WIDTH": "544", "H3_I2V_HEIGHT": "960",
        "H3_PROFILE_MAX_PIXELS": str(544 * 960),
        "PYTHONPATH": ":".join(pythonpath),
    }
    tracked = [Path(__file__).resolve(), SERVICE_ROOT / "service" / "resident_entry.py",
               RUNTIME_ROOT / "candidate" / "larry_t2v544_resident_daemon.py",
               RUNTIME_ROOT / "candidate" / "larry_t2v544_sampler_launcher.py",
               RUNTIME_ROOT / "candidate" / "larry_t2v544_resident_sampler.py",
               RUNTIME_ROOT / "candidate" / "larry_t2v544_input_contract.py",
               RUNTIME_ROOT / "candidate" / "t2v_input_sequence.py",
               CONTRACT_FILE]
    for path in tracked:
        if not path.is_file():
            raise FileNotFoundError(f"selected worker source is missing: {path}")
    record = {
        "schema": "h3-larry-t2v544-worker-launch-v1",
        "status": "PREPARED_NO_LAUNCH" if args.prepare_only else "STARTED",
        "task": "T2V", "conditioning_mode": "text_only", "reference_count": 0,
        "gpu": GPU_ID, "gpu_uuid": GPU_UUID, "numa_node": NUMA_NODE,
        "profile": PROFILE_ID, "prepared_job": prepared, "run": str(run),
        "socket": str(socket_path), "spool": str(spool),
        "limits": {"physical_ddr_floor_mib": MAX_DDR_MIB,
                   "gpu_free_floor_mib": 256, "temperature_stop_c": 65,
                   "max_jobs": 0, "idle_exit_s": 0, "oom_reload_budget": 0},
        "job_submission_policy": "worker stays resident; parent submits exactly one explicit queued envelope",
        "source_sha256": {str(path): sha256_file(path) for path in tracked},
        "config_sha256": {str(path): sha256_file(path)
                          for path in (recipe_file, fleet_file, asset_file)},
        "guard_command": guard_command,
    }
    state_path = args.trial_root / "state" / f"gpu1-{run_id}.json"
    write_json_exclusive(state_path, record)
    if args.prepare_only:
        record["state_file"] = str(state_path)
        print(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
        return 0

    log_path = run / "guard.console.log"
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(guard_command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True,
                                   env={**os.environ, **env})
    record.update(guard_pid=process.pid, started_unix=time.time(),
                  guard_console_log=str(log_path), state_file=str(state_path))
    state_path.write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                      sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

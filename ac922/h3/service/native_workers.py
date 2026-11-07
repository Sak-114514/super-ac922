#!/usr/bin/env python3
"""Launch one private Larry-544 resident worker through the existing guard."""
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


TRIAL_NAME = "larry-ref544-20261103"
PROFILE_ID = "larry-ref544"
SERVICE_ROOT = Path(__file__).resolve().parents[1]
TRIAL_ROOT = SERVICE_ROOT / "trials" / TRIAL_NAME
CONFIG_DIR = TRIAL_ROOT / "config"
PROFILE_FILE = CONFIG_DIR / "profile.json"
ASSETS_FILE = CONFIG_DIR / "assets.json"
FLEET_TEMPLATE_FILE = CONFIG_DIR / "fleet-template.json"

SOURCE_FILES = (
    "candidate/resident_sampler_daemon.py",
    "candidate/i2v_contract_prod124f.py",
    "candidate/i2v_sampler_launcher_4step124f_resident.py",
    "candidate/i2v_native1344_probe_4step124f_resident.py",
    "candidate/fold_fa1_support.py",
    "candidate/lora_fold_core.py",
    "candidate/qcache_integration.py",
    "candidate/qcache_memory.py",
    "candidate/h3_attention_query_cache.py",
    "candidate/h3_fourstep_schedule_gate.py",
    "candidate/h3_fourstep_sampler_bridge_gate.py",
    "candidate/h3_fourstep_resident_sampler_gate.py",
    "candidate/fleet_bringup_load_watcher.py",
    "folding.py",
    "author_contract.py",
    "runtime_larry.py",
)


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


def build_recipe(profile: dict[str, Any], assets: dict[str, Any]) -> dict[str, Any]:
    """Translate the private service profile into the resident daemon contract."""
    if profile.get("id") != PROFILE_ID or profile.get("mode") != "reference-video":
        raise ValueError(f"expected the selected {PROFILE_ID} reference-video profile")

    def asset(slot: str) -> dict[str, Any]:
        asset_id = profile.get("assets", {}).get(slot)
        selected = assets.get(str(asset_id))
        if not isinstance(selected, dict) or not selected.get("path") or not selected.get("sha256"):
            raise ValueError(f"profile asset {slot!r} is missing a path or SHA256")
        return {"path": selected["path"], "sha256": selected["sha256"]}

    defaults = profile["defaults"]
    geometry = profile["geometry"]
    sampling = profile["sampling"]
    base = asset("base")
    lora = asset("lora")
    time_grid = asset("time_grid")
    if lora["path"].rsplit("/", 1)[-1] != "minimax_h3_turbo_v4_step600_ema.safetensors":
        raise ValueError("the selected 544p profile must use Larry v4-600 EMA")

    landscape = geometry["presets"]["landscape"]
    return {
        "enabled": True,
        "mode": "ref2v",
        "base": base,
        "frames": int(defaults["frames"]),
        "fps": int(defaults["fps"]),
        "cfg": float(defaults["cfg"]),
        "lora_scale": float(defaults["lora_strength"]),
        "max_references": int(profile["inputs"]["reference_count"][1]),
        "resize": "match",
        "variable_steps": True,
        "width": int(landscape[0]),
        "height": int(landscape[1]),
        "min_pixels": int(geometry["min_pixels"]),
        "max_pixels": int(geometry["max_pixels"]),
        "default_steps": int(defaults["steps"]),
        "trained_steps": None,
        "video_shift": float(defaults["video_shift"]),
        "audio_shift": float(defaults["audio_shift"]),
        "lora": lora,
        "lora_kind": "larry_v4_600",
        "profile_lora_kind": "larry_v4_600",
        "recommended_steps": list(sampling["recommended_steps"]),
        "schedule": "author TurboSampler / Simple",
        "adaln_grid": time_grid,
    }


def read_bundle_geometry(bundle: Path, profile: dict[str, Any], recipe: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    manifest_path = bundle / "sampler-manifest.json"
    sampler = read_json(manifest_path)
    if sampler.get("schema") != "H3_DYNAMIC_REF2VA_CONDITION_BUNDLE_V1":
        raise ValueError(f"unsupported or missing Ref2VA bundle manifest: {manifest_path}")
    if sampler.get("profile_id") != PROFILE_ID or sampler.get("task_family") != "Ref2VA":
        raise ValueError("bundle profile or task family does not match Larry-544 Ref2VA")

    raw_geometry = sampler.get("geometry")
    if not isinstance(raw_geometry, dict):
        raise ValueError("bundle sampler-manifest.json has no geometry object")
    geometry = {key: int(raw_geometry[key]) for key in ("width", "height", "frames", "fps")}
    width, height = geometry["width"], geometry["height"]
    presets = {tuple(int(value) for value in item)
               for item in profile["geometry"]["presets"].values()}
    if (width, height) not in presets:
        raise ValueError(f"bundle geometry {width}x{height} is outside the selected 544p presets")
    if not int(profile["geometry"]["min_pixels"]) <= width * height <= int(profile["geometry"]["max_pixels"]):
        raise ValueError("bundle geometry is outside Larry-544's configured pixel range")
    if (geometry["frames"], geometry["fps"]) != (
            int(profile["defaults"]["frames"]), int(profile["defaults"]["fps"])):
        raise ValueError("bundle frame count or frame rate differs from the Larry-544 profile")

    sampling = sampler.get("sampling", {})
    if int(sampling.get("nfe", -1)) != int(profile["defaults"]["steps"]):
        raise ValueError("bundle denoising step count differs from the six-step Larry recipe")
    # Dynamic bundle V1 stores shifts/NFE under sampling. Its fixed Larry
    # scheduler comes from the selected profile, with an optional explicit value.
    if sampling.get("scheduler", profile["sampling"]["scheduler"]) != profile["sampling"]["scheduler"]:
        raise ValueError("bundle scheduler differs from the selected Larry recipe")
    if float(sampling.get("video_shift", -1)) != float(recipe["video_shift"]):
        raise ValueError("bundle video shift differs from the selected Larry recipe")
    if float(sampling.get("audio_shift", -1)) != float(recipe["audio_shift"]):
        raise ValueError("bundle audio shift differs from the selected Larry recipe")
    if sampler.get("base_model", {}).get("sha256") != recipe["base"]["sha256"]:
        raise ValueError("bundle base-model SHA differs from the private Larry-544 recipe")
    if (sampler.get("lora", {}).get("sha256") != recipe["lora"]["sha256"]
            or float(sampler.get("lora", {}).get("scale", -1)) != float(recipe["lora_scale"])):
        raise ValueError("bundle LoRA SHA or strength differs from the private Larry-544 recipe")

    refined = bundle / "refiner" / "refined_context.f32"
    refiner_manifest = bundle / "refiner" / "manifest.json"
    for path in (refined, refiner_manifest):
        if not path.is_file():
            raise FileNotFoundError(f"Larry refiner output is incomplete: {path}")
    return {**geometry, "seed": int(sampler["seed"])}, manifest_path


def write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True, choices=(0, 3),
                        help="only the two trial cards GPU0 and GPU3 can be selected")
    parser.add_argument("--bundle", type=Path, required=True,
                        help="completed Larry-544 condition bundle with refiner outputs")
    parser.add_argument("--root", type=Path,
                        help="existing h3-fleet-20261102 runtime root")
    parser.add_argument("--trial-root", type=Path, default=TRIAL_ROOT)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--asset-receipt", type=Path,
                        help="existing receipt for the pinned Ref2VA Q4 and Larry v4-600 assets")
    args = parser.parse_args()

    config_dir = args.config_dir.resolve()
    profile = read_json(config_dir / "profile.json")
    assets = read_json(config_dir / "assets.json")
    template = read_json(config_dir / "fleet-template.json")
    recipe = build_recipe(profile, assets)
    bundle = args.bundle.resolve(strict=True)
    geometry, sampler_manifest = read_bundle_geometry(bundle, profile, recipe)

    runtime_root = args.root or Path(template["root"])
    work = runtime_root / "larry-native"
    candidate = work / "candidate"
    card = template["cards"][str(args.gpu)]
    if int(card["gpu"]) != args.gpu or card["profile"] != PROFILE_ID:
        raise ValueError("private trial card mapping is inconsistent")
    receipt = args.asset_receipt or Path(template["asset_receipt"])
    if not receipt.is_file():
        raise FileNotFoundError(f"required existing asset receipt is missing: {receipt}")
    if Path(card["socket"]).exists():
        raise RuntimeError(f"trial socket already exists; inspect ownership before launch: {card['socket']}")
    # The native daemon owns the actual fcntl lock; an old lock file alone
    # does not mean a live worker still owns it.

    tracked = [Path(__file__).resolve(), SERVICE_ROOT / "service/resident_entry.py"]
    for relative in SOURCE_FILES:
        path = work / relative
        if not path.is_file():
            raise FileNotFoundError(f"selected resident backend source is missing: {path}")
        tracked.append(path)
    source_hashes = {str(path): sha256_file(path) for path in tracked}

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    run = args.trial_root / "runs" / f"gpu{args.gpu}" / run_id
    run.mkdir(parents=True, exist_ok=False)
    run_config = run / "config"
    run_config.mkdir()

    runtime_card = {
        "gpu": args.gpu,
        "uuid": card["uuid"],
        "profile": PROFILE_ID,
        "width": geometry["width"],
        "height": geometry["height"],
        "chunk_tokens": int(card["chunk_tokens"]),
        "enabled": True,
        "socket": card["socket"],
        "spool": card["spool"],
        "h3_query_tile": int(card["h3_query_tile"]),
        "id": f"gpu{args.gpu}-larry-ref544",
    }
    runtime_fleet = {
        "root": str(runtime_root),
        "job_timeout_s": 7200,
        "sampler_cards": [runtime_card],
        "python": template["python"],
        "limits": {
            "temperature_stop_c": 65,
            "gpu_min_free_mib": 256,
            "min_free_physical_ddr_mib": 8192,
        },
    }
    recipe_file = run_config / "recipes.json"
    fleet_file = run_config / "fleet.json"
    write_json_exclusive(recipe_file, {PROFILE_ID: recipe})
    write_json_exclusive(fleet_file, runtime_fleet)

    marker = run / "job-markers.jsonl"
    guard = run / "guard"
    sentinel = run / "load-done"
    service_out = run / "service"
    python = str(template["python"])
    child = [
        python, str(SERVICE_ROOT / "service/resident_entry.py"),
        "--gpu", str(args.gpu), "--spool-root", card["spool"],
        "--sock-path", card["socket"], "--service-out", str(service_out),
        "--guard-dir", str(guard), "--load-sentinel", str(sentinel),
        "--job-marker-file", str(marker),
        "--chunk-tokens", str(card["chunk_tokens"]),
        "--h3-query-tile", str(card["h3_query_tile"]),
        "--resident-preflight-mib", "448", "--min-free-mib", "256",
        "--bringup-mode", str(card["bringup_mode"]),
        "--gate-wait-s", "3600", "--load-fence-timeout-s", "1500",
        "--max-jobs", "0", "--idle-exit-s", "0",
        "--oom-reload-budget", "0", "--consecutive-fault-limit", "1",
    ]
    command = [
        python, str(runtime_root / "control/fleet_guard.py"),
        "--gpu", str(args.gpu), "--out", str(guard), "--timeout", "0", "--daemon",
        "--no-kill-on-job-fault", "--ddr-launch-window-s", "0",
        "--defer-bound-raise-on-load-window", "--orphan-tolerance-mib", "1024",
        "--job-marker-file", str(marker), "--watch-source", str(candidate), "--",
        "numactl", "--cpunodebind", str(card["numa_node"]),
        "--membind", str(card["numa_node"]), *child,
    ]
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        H3_PROFILE=PROFILE_ID,
        H3_PROFILE_FILE=str(recipe_file),
        H3_FLEET_FILE=str(fleet_file),
        H3_ASSET_RECEIPT=str(receipt),
        H3_Q4_RUNTIME=str(template["q4_runtime"]),
        H3_I2V_BUNDLE=str(bundle),
        H3_I2V_REFINED=str(bundle / "refiner" / "refined_context.f32"),
        H3_I2V_REFINER_MANIFEST=str(bundle / "refiner" / "manifest.json"),
        H3_I2V_ADAPTER=str(recipe["lora"]["path"]),
        H3_I2V_ADAPTER_LOADER=str(work / "folding.py"),
        H3_STEPS=str(recipe["default_steps"]),
        H3_VIDEO_SHIFT=str(recipe["video_shift"]),
        H3_AUDIO_SHIFT=str(recipe["audio_shift"]),
        H3_I2V_WIDTH=str(geometry["width"]),
        H3_I2V_HEIGHT=str(geometry["height"]),
        H3_PROFILE_MAX_PIXELS=str(recipe["max_pixels"]),
        PYTHONPATH=":".join([
            str(work), str(candidate), *template["pythonpath"],
        ]),
    )
    with (run / "guard.console.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)

    state_dir = args.trial_root / "state"
    state = state_dir / f"gpu{args.gpu}-{run_id}.json"
    record = {
        "guard_pid": proc.pid,
        "gpu": args.gpu,
        "gpu_uuid": card["uuid"],
        "numa_node": card["numa_node"],
        "run": str(run),
        "guard_dir": str(guard),
        "socket": card["socket"],
        "spool": card["spool"],
        "bundle": str(bundle),
        "sampler_manifest": str(sampler_manifest),
        "sampler_manifest_sha256": sha256_file(sampler_manifest),
        "geometry": geometry,
        "profile": PROFILE_ID,
        "bringup_mode": card["bringup_mode"],
        "asset_receipt": str(receipt),
        "command": command,
        "started_unix": time.time(),
        "source_sha256": source_hashes,
        "config_sha256": {
            str(path): sha256_file(path)
            for path in (PROFILE_FILE, ASSETS_FILE, FLEET_TEMPLATE_FILE, recipe_file, fleet_file)
        },
    }
    write_json_exclusive(state, record)
    print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Prepare one Ref2V condition bundle from the canonical fleet recipe.

`--plan-only` validates the request without touching CUDA. `--execute` is
intended to run as a child of the parent-owned GPU2 guard and obtains the
shared GPU2 flock before starting any encoder, VAE, MLP, or TokenRefiner stage.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))
from condition_identity import fingerprint, make_identity
ASSETS_PATH = HERE / "runtime_assets.json"
GPU2_LOCK = Path("/dev/shm/h3-fleet-gpu2.lock")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def default_catalog_path() -> Path:
    env_path = os.environ.get("H3_FLEET_RECIPES")
    if env_path:
        return Path(env_path)
    candidates = (HERE.parent / "recipes.json",
                  HERE.parents[2] / "h3-fleet-20261102" / "recipes.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def read_refs(path: Path, max_count: int) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("references") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not 1 <= len(rows) <= max_count:
        raise ValueError(f"this local encoder path supports 1 through {max_count} ordered reference images")
    result = []
    for order, item in enumerate(rows):
        if isinstance(item, str):
            source, role, expected = Path(item), f"reference_{order + 1}", None
        elif isinstance(item, dict):
            source = Path(item.get("path") or item.get("source_path") or "")
            role, expected = item.get("role") or f"reference_{order + 1}", item.get("sha256")
        else:
            raise ValueError(f"reference {order + 1} must be a path or object")
        if not isinstance(role, str) or not role.strip() or any(ord(char) < 32 for char in role):
            raise ValueError(f"reference {order + 1} has an invalid role")
        source = source.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = sha(source)
        if expected and actual.lower() != str(expected).lower():
            raise ValueError(f"reference {order + 1} SHA does not match request")
        result.append({"order": order, "role": role.strip(), "source_path": str(source),
                       "source_sha256": actual})
    return result


def _load_config(catalog_path: Path, assets_path: Path = ASSETS_PATH) -> tuple[dict, dict]:
    recipes = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    assets = json.loads(Path(assets_path).read_text(encoding="utf-8"))
    if not isinstance(recipes, dict) or not isinstance(assets, dict):
        raise ValueError("recipe catalog and runtime asset map must be JSON objects")
    return recipes, assets


def resolve_request(args: argparse.Namespace) -> tuple[dict, dict, list[dict[str, Any]]]:
    recipes, assets = _load_config(Path(args.catalog), Path(args.assets))
    recipe = recipes.get(args.profile)
    if not isinstance(recipe, dict) or not recipe.get("enabled"):
        raise ValueError(f"recipe {args.profile!r} is missing or disabled")
    if recipe.get("mode") != "ref2v":
        raise ValueError("this condition builder accepts Ref2V recipes only")
    local = assets.get("profile_runtime", {}).get(args.profile)
    if not isinstance(local, dict) or not local.get("adapter_loader"):
        raise ValueError(f"no local TokenRefiner loader is configured for {args.profile}")
    base = recipe.get("base", {})
    lora = recipe.get("lora", {})
    if not base.get("path") or not base.get("sha256") or not lora.get("path") or not lora.get("sha256"):
        raise ValueError("selected recipe must pin its base model and LoRA by path and SHA-256")
    if (args.width is None) != (args.height is None):
        raise ValueError("width and height must be supplied together")
    width = int(recipe["width"] if args.width is None else args.width)
    height = int(recipe["height"] if args.height is None else args.height)
    area = width * height
    min_area, max_area = int(recipe["min_pixels"]), int(recipe["max_pixels"])
    multiple = int(assets.get("resize_multiple", 32))
    if width <= 0 or height <= 0 or width % multiple or height % multiple:
        raise ValueError(f"canvas dimensions must be positive multiples of {multiple}")
    if not min_area <= area <= max_area:
        raise ValueError(f"canvas area {area} must fit recipe pixel budget [{min_area}, {max_area}]")
    if type(args.seed) is not int or args.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    default_steps = int(recipe["default_steps"])
    steps = default_steps if args.steps is None else args.steps
    if type(steps) is not int or not 2 <= steps <= 32:
        raise ValueError("request steps must be an integer in [2,32] for the current CPU sampler")
    if not recipe.get("variable_steps", False) and steps != int(recipe["trained_steps"]):
        raise ValueError("this recipe does not permit a per-request step override")
    prompt = Path(args.prompt_file).expanduser().resolve()
    refs_json = Path(args.refs_json).expanduser().resolve()
    if not prompt.is_file() or not prompt.stat().st_size:
        raise ValueError("prompt file must exist and be nonempty")
    refs = read_refs(refs_json, int(assets["max_local_references"]))

    dit_runtime = assets["dit_runtime"]
    encoder = assets["encoder"]
    runtime = {key: assets[key] for key in ("python", "video_vae", "vae_probe", "mlp_script",
                                             "capture_binary", "capture_base_identity",
                                             "capture_source", "ddr_bound_script",
                                             "minimum_ddr_bound_mib", "minimum_disk_free_bytes")}
    profile = {
        "id": args.profile, "task_family": "Ref2VA", "mode": "ref2v",
        "recipe": recipe, "cfg": float(recipe["cfg"]),
        "frames": int(recipe["frames"]), "fps": int(recipe["fps"]),
        "min_pixels": min_area, "max_pixels": max_area,
        "default_canvas": [int(recipe["width"]), int(recipe["height"])],
        "max_references": min(int(recipe["max_references"]), int(assets["max_local_references"])),
        "resize": recipe["resize"], "variable_steps": bool(recipe["variable_steps"]),
        "trained_steps": int(recipe["trained_steps"]),
        "default_steps": default_steps,
        "nfe": {"declared": int(recipe["trained_steps"]),
                "recommended": int(recipe["trained_steps"]),
                "default": default_steps},
        "video_shift": float(recipe["video_shift"]),
        "audio_shift": float(recipe["audio_shift"]),
        "dit": {"path": base["path"], "sha256": base["sha256"],
                "q4_map": dit_runtime["q4_map"], "q4_map_sha256": dit_runtime["q4_map_sha256"],
                "cpu_asset_receipt": dit_runtime["cpu_asset_receipt"]},
        "lora": {"path": lora["path"], "sha256": lora["sha256"],
                 "effective_scale": float(recipe["lora_scale"]),
                 "declared_nfe": int(recipe["trained_steps"]),
                 "recommended_nfe": int(recipe["trained_steps"])},
        "refiner": {"adapter_path": lora["path"], "adapter_sha256": lora["sha256"],
                    "effective_scale": float(recipe["lora_scale"]),
                    "loader_path": local["adapter_loader"]},
        "encoder": encoder,
        "video_vae_path": runtime["video_vae"], "runtime": runtime,
        "recipe_catalog_path": str(Path(args.catalog).resolve()),
        "recipe_catalog_sha256": sha(Path(args.catalog)),
    }
    geometry = "recipe_default"
    if [width, height] != profile["default_canvas"]:
        geometry = "within_recipe_pixel_budget_needs_visual_qualification"
    request = {
        "request_id": Path(args.out).name,
        "profile_id": args.profile,
        "prompt_path": str(prompt), "prompt_sha256": sha(prompt),
        "refs_json_path": str(refs_json), "refs_json_sha256": sha(refs_json),
        "width": width, "height": height, "pixel_count": area,
        "frames": profile["frames"], "fps": profile["fps"],
        "seed": args.seed, "nfe": steps,
        "nfe_source": "recipe_default" if args.steps is None else "request_override",
        "nfe_qualification": "recipe_trained_default" if steps == profile["trained_steps"]
                             else "experimental_steps_for_this_lora",
        "geometry_qualification": geometry,
        "reference_count": len(refs),
    }
    identity = make_identity(profile=args.profile, base_sha256=base["sha256"],
                             lora_sha256=lora["sha256"], prompt_sha256=request["prompt_sha256"],
                             ordered=[row["source_sha256"] for row in refs],
                             width=width, height=height, seed=args.seed)
    request["condition_identity"] = identity
    request["condition_fingerprint"] = fingerprint(identity)
    return request, profile, refs


def build_plan(request: dict, profile: dict, refs: list[dict[str, Any]], out: Path) -> dict:
    out = Path(out).resolve()
    prompt_copy = out / "prompt.txt"
    refs_output = [{"order": row["order"], "role": row["role"],
                    "source_path": row["source_path"], "source_sha256": row["source_sha256"],
                    "resized_path": str(out / "references" / f"ref-{row['order']:02d}.png"),
                    "image_f32": str(out / "references" / f"ref-{row['order']:02d}.f32"),
                    "vae_latent": str(out / "references" / f"latent-{row['order']:02d}.f32")}
                   for row in refs]
    return {
        "schema": "h3-condition-plan-v1", "request": request,
        "recipe": {"id": profile["id"], "catalog": profile["recipe_catalog_path"],
                   "catalog_sha256": profile["recipe_catalog_sha256"],
                   "base": profile["dit"], "lora": profile["lora"],
                   "cfg": profile["cfg"], "shifts": [profile["video_shift"], profile["audio_shift"]]},
        "ordered_references": refs_output,
        "gpu2_stages": ["Qwen3-VL-4B text+vision tap24",
                        "ClipProj v3.1 MLP", "one VAE encode per ordered image",
                        "LoRA-matched Ref2V TokenRefiner"],
        "cpu_stages": ["resize every source once and reuse those pixels for vision+VAE",
                       "capture request-specific initial noise and sampler geometry",
                       "verify condition/refiner/latent manifests and emit result.json"],
        "outputs": {"bundle": str(out / "bundle"),
                    "refined_context": str(out / "refiner" / "refined_context.f32"),
                    "refiner_manifest": str(out / "refiner" / "manifest.json")},
        "prompt_copy": str(prompt_copy),
        "gpu_execution": "not_started_by_plan_only",
    }


def execute(args: argparse.Namespace) -> dict:
    from request_executor import execute as execute_request
    try:
        return execute_request(args)
    except Exception as exc:
        state_path = args.out.resolve() / "request-state.json"
        if state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                state["status"] = "FAILED"
                state["error"] = f"{type(exc).__name__}: {exc}"
                write_json(state_path, state)
            except OSError:
                pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=default_catalog_path())
    parser.add_argument("--assets", type=Path, default=ASSETS_PATH)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--refs-json", required=True, type=Path)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request, profile, refs = resolve_request(args)
    if args.plan_only:
        print(json.dumps(build_plan(request, profile, refs, args.out), indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(execute(args), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

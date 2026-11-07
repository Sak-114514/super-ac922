"""Validated profile catalog and request normalization for the H3 service."""
from __future__ import annotations

import hashlib
import json
import math
import secrets
from pathlib import Path
from typing import Any


LEGACY_PROFILE_ALIASES = {
    "ref544": "larry-ref544",
    "ref768": "larry-ref768",
}

LEGACY_MODE_TIERS = {
    ("ref2v", "544p-5s"): "larry-ref544",
    ("ref2v", "720p"): "larry-ref768",
    ("t2v", "544p-5s"): "larry-t2v544",
    ("t2v", "720p"): "larry-t2v768",
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _profile_assets(profile: dict[str, Any], assets: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = profile.get("assets", {})
    base_id = selected.get("base")
    lora_id = selected.get("lora")
    if not base_id or base_id not in assets:
        raise ValueError(f"profile {profile.get('id')} has no catalogued base model")
    if not lora_id or lora_id not in assets:
        raise ValueError(f"profile {profile.get('id')} has no catalogued Larry adapter")
    return assets[base_id], assets[lora_id]


def load_catalog(root: str | Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load and cross-check assets, profiles, releases, and generator compatibility."""
    root = Path(root)
    assets = _read_json(root / "config/assets.json")
    profiles: dict[str, Any] = {}
    for path in sorted((root / "config/profiles").glob("*.json")):
        profile = _read_json(path)
        key = profile.get("id")
        if not isinstance(key, str) or not key:
            raise ValueError(f"profile has no id: {path}")
        if key in profiles:
            raise ValueError("duplicate profile: " + key)
        mode = profile.get("mode")
        expected_family = {
            "reference-video": "Ref2VA",
            "text-video": "FL2VA",
            "first-last-video": "FL2VA",
        }.get(mode)
        base_id = profile.get("assets", {}).get("base")
        if base_id is None or base_id not in assets:
            raise ValueError(f"profile {key} references an unknown base asset")
        if expected_family and assets[base_id].get("family") != expected_family:
            raise ValueError(f"{mode} profile must use its {expected_family} stack")
        for role, asset_id in profile.get("assets", {}).items():
            if asset_id is not None and asset_id not in assets:
                raise ValueError(f"profile {key} references unknown asset: {role}={asset_id}")

        if profile.get("enabled"):
            defaults = profile.get("defaults")
            if not isinstance(defaults, dict):
                raise ValueError(f"enabled profile {key} has no defaults")
            if profile.get("lifecycle") == "production":
                release_id = profile.get("release")
                if not release_id:
                    raise ValueError("production profile missing release: " + key)
                release = root / "releases" / release_id
                manifest_path = release / "RELEASE.json"
                if not manifest_path.is_file():
                    raise ValueError("production release manifest missing: " + str(manifest_path))
                manifest = _read_json(manifest_path)
                for record in manifest.get("source_files", []):
                    relative = Path(str(record["release_path"]))
                    file = release / relative
                    if (not file.is_file() or not file.resolve().is_relative_to(release.resolve())
                            or file.stat().st_size != int(record["bytes"])
                            or hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"]):
                        raise ValueError("production release file differs: " + str(relative))
                if not manifest.get("source_files"):
                    raise ValueError("production release has no pinned source files: " + key)
            if not isinstance(profile.get("sampling", {}).get("allowed_steps"), list):
                raise ValueError("enabled profile has no allowed sampling steps: " + key)
            if defaults.get("steps") not in profile["sampling"]["allowed_steps"]:
                raise ValueError("profile default steps are outside its allowed range: " + key)
            for w, h in profile.get("geometry", {}).get("presets", {}).values():
                validate_geometry(profile, w, h)
        profiles[key] = profile

    workers = _read_json(root / "config/workers.json")
    generators = workers.get("generators", [])
    ids = [row.get("id") for row in generators]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate worker id")
    gpu_ids = [row.get("gpu") for row in generators]
    if len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("a generator GPU is assigned more than once")
    for worker in generators:
        default = worker.get("default_profile")
        compatible = worker.get("profiles", [])
        if not isinstance(compatible, list) or not compatible:
            raise ValueError(f"worker {worker.get('id')} has no compatible profiles")
        if default not in compatible:
            raise ValueError(f"worker {worker.get('id')} default profile is not compatible")
        for profile_id in compatible:
            if profile_id not in profiles or not profiles[profile_id].get("enabled"):
                raise ValueError(f"worker has unknown or disabled profile: {profile_id}")
        for profile_id in worker.get("fallback_profiles", []):
            if profile_id not in compatible or profile_id == default:
                raise ValueError(f"invalid fallback profile on {worker.get('id')}: {profile_id}")
            if profiles[default].get("mode") != profiles[profile_id].get("mode"):
                raise ValueError(f"worker fallback changes task mode: {profile_id}")
            default_base, default_lora = _profile_assets(profiles[default], assets)
            candidate_base, candidate_lora = _profile_assets(profiles[profile_id], assets)
            if (default_base.get("sha256") != candidate_base.get("sha256")
                    or default_lora.get("sha256") != candidate_lora.get("sha256")):
                raise ValueError(f"worker fallback changes its base or Larry adapter: {profile_id}")
            for role in ("time_grid",):
                default_id = profiles[default].get("assets", {}).get(role)
                candidate_id = profiles[profile_id].get("assets", {}).get(role)
                if default_id != candidate_id:
                    raise ValueError(f"worker fallback changes its {role}: {profile_id}")
    return assets, profiles, workers


def validate_geometry(profile: dict[str, Any], width: int, height: int) -> None:
    geometry = profile["geometry"]
    alignment = int(geometry["alignment"])
    if (type(width) is not int or type(height) is not int or width < alignment
            or height < alignment or width % alignment or height % alignment):
        raise ValueError(f"canvas edges must be positive multiples of {alignment}")
    if not int(geometry["min_pixels"]) <= width * height <= int(geometry["max_pixels"]):
        raise ValueError("canvas is outside this profile pixel range")


def _effective_frame_count(profile: dict[str, Any], request: dict[str, Any]) -> tuple[int, float | None, float]:
    defaults = profile["defaults"]
    fps = int(defaults["fps"])
    requested_duration = request.get("duration_seconds", request.get("duration"))
    supplied_frames = request.get("frames")
    if request.get("duration_seconds") is not None and request.get("duration") is not None:
        if request["duration_seconds"] != request["duration"]:
            raise ValueError("duration and duration_seconds disagree")
    if requested_duration is not None:
        if isinstance(requested_duration, bool) or not isinstance(requested_duration, (int, float)):
            raise ValueError("duration_seconds must be a number")
        requested_duration = float(requested_duration)
        if not math.isfinite(requested_duration):
            raise ValueError("duration_seconds must be finite")
        duration_range = profile.get("duration_seconds")
        if duration_range:
            low, high = float(duration_range["min"]), float(duration_range["max"])
            if not low <= requested_duration <= high:
                raise ValueError(f"duration must be in [{low:g}, {high:g}] seconds for this profile")
        elif requested_duration <= 0 or requested_duration > int(defaults["frames"]) / fps:
            raise ValueError("this profile currently supports only its fixed 124-frame duration")
        required_frames = math.ceil(requested_duration * fps - 1e-9)
        if profile.get("duration_frames", {}).get("snap") == "17k+5":
            frame_count = max(124, math.ceil((required_frames - 5) / 17) * 17 + 5)
        else:
            frame_count = int(defaults["frames"])
    else:
        frame_count = int(defaults["frames"])
        if supplied_frames is not None:
            frame_count = supplied_frames

    if supplied_frames is not None:
        if type(supplied_frames) is not int or supplied_frames <= 0:
            raise ValueError("frames must be a positive integer")
        if requested_duration is not None and supplied_frames != frame_count:
            raise ValueError("frames conflicts with the snapped duration")
        frame_count = supplied_frames

    frame_contract = profile.get("duration_frames", {})
    if frame_contract.get("snap") == "17k+5":
        minimum = int(frame_contract.get("minimum", 124))
        maximum = int(frame_contract.get("maximum", 243))
        if frame_count < minimum or frame_count > maximum or (frame_count - 5) % 17:
            raise ValueError("544p frame count must be a supported 17k+5 value from 124 to 243")
    elif frame_count != int(defaults["frames"]):
        raise ValueError("this profile currently supports only 124 frames")
    return frame_count, requested_duration, frame_count / fps


def resolve_request(profile: dict[str, Any], request: dict[str, Any],
                    assets: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve requested knobs against a single immutable Larry recipe."""
    if profile.get("lifecycle") == "planned" or not profile.get("enabled"):
        raise ValueError(profile.get("unavailable_reason", "profile is not enabled"))
    if profile.get("mode") not in ("reference-video", "text-video"):
        raise ValueError("profile is not a supported text/video recipe")

    defaults = profile["defaults"]
    if ("width" in request) != ("height" in request):
        raise ValueError("specify width and height together")
    width = request.get("width", defaults["width"])
    height = request.get("height", defaults["height"])
    orientation = request.get("orientation")
    if orientation is not None and orientation not in ("portrait", "landscape"):
        raise ValueError("orientation must be portrait or landscape")
    if "width" not in request and orientation:
        width, height = (min(width, height), max(width, height)) if orientation == "portrait" else (max(width, height), min(width, height))
    if orientation and "width" in request:
        if (orientation == "portrait" and width > height) or (orientation == "landscape" and width < height):
            raise ValueError("orientation conflicts with the explicit width/height")
    validate_geometry(profile, width, height)

    steps = request.get("steps", defaults["steps"])
    if type(steps) is not int or steps not in profile["sampling"]["allowed_steps"]:
        raise ValueError("steps outside selected Larry 4-8 step range")
    requested_refs = request.get("refs", [])
    if not isinstance(requested_refs, list):
        raise ValueError("refs must be an ordered list")
    default_reference_count = int(profile["inputs"]["reference_count"][1])
    reference_count = request.get("reference_count", len(requested_refs) if "refs" in request else default_reference_count)
    low, high = map(int, profile["inputs"]["reference_count"])
    if type(reference_count) is not int or not low <= reference_count <= high:
        raise ValueError("reference count outside selected profile")
    if "refs" in request and len(requested_refs) != reference_count:
        raise ValueError("reference_count must match the ordered refs list")

    fps = request.get("fps", defaults["fps"])
    if type(fps) is not int or fps != int(defaults["fps"]):
        raise ValueError("fps must match the selected profile")
    frames, requested_duration, effective_duration = _effective_frame_count(profile, request)

    for field in ("cfg", "lora_strength", "video_shift", "audio_shift"):
        if field in request and float(request[field]) != float(defaults[field]):
            raise ValueError(field + " must match the selected Larry profile")
    seed = request.get("seed")
    if seed is None:
        seed = secrets.randbelow(2**63)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative integer below 2^63")

    if assets is not None:
        base, lora = _profile_assets(profile, assets)
        profile_assets = {"base": base, "lora": lora}
    else:
        profile_assets = None
    requested_params = {key: request[key] for key in (
        "profile", "mode", "tier", "orientation", "width", "height", "duration_seconds",
        "duration", "frames", "fps", "steps", "seed", "cfg", "lora_strength",
        "video_shift", "audio_shift") if key in request}
    effective_params = {
        "profile": profile["id"], "width": width, "height": height,
        "frames": frames, "fps": fps, "steps": steps, "seed": seed,
        "cfg": float(defaults["cfg"]), "lora_strength": float(defaults["lora_strength"]),
        "video_shift": float(defaults["video_shift"]), "audio_shift": float(defaults["audio_shift"]),
        "scheduler": profile["sampling"]["scheduler"],
    }
    return {
        **defaults,
        "profile": profile["id"], "mode": profile["mode"],
        "width": width, "height": height, "frames": frames, "fps": fps,
        "steps": steps, "seed": seed, "reference_count": reference_count,
        "requested_duration_seconds": requested_duration,
        "effective_duration_seconds": effective_duration,
        "requested_params": requested_params, "effective_params": effective_params,
        "assets": profile_assets,
    }


def choose_worker(profile_id: str, workers: dict[str, Any], live: dict[str, Any],
                  *, explicit_profile: bool = True,
                  frames: int | None = None) -> dict[str, Any] | None:
    """Choose an idle worker, allowing only configured same-stack explicit fallbacks."""
    for worker in workers.get("generators", []):
        if worker.get("enabled", True) is False:
            continue
        if profile_id not in worker.get("profiles", []):
            continue
        if (profile_id in worker.get("fallback_profiles", []) and not explicit_profile):
            continue
        if frames is not None and frames > int(worker.get("max_frames", 10**9)):
            continue
        state = live.get(worker["id"], {})
        if not state.get("ready") or state.get("busy") or state.get("asset_binding_matches") is False:
            continue
        if state.get("profile") not in (None, worker.get("default_profile")):
            continue
        return worker
    return None

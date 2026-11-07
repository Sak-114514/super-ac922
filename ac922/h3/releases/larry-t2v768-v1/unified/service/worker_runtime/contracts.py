"""CPU-side contracts for the unified Larry resident worker.

The runtime deliberately validates a prepared request before it calls the
resident sampler.  This module has no torch/CUDA imports so an API or ops
process can use the same profile, geometry, and capture rules on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


SUPPORTED_PROFILES = frozenset({
    "larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768",
})
LARRY_LORA_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
REF2VA_Q4_SHA256 = "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"
FL2VA_Q4_SHA256 = "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"
Q4_MAP_SHA256 = "7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a"
VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32
FPS = 24
HIDDEN = 5376


class ContractError(ValueError):
    """A request or prepared bundle violates the resident contract."""


@dataclass(frozen=True)
class RequestContract:
    task_id: str
    profile_id: str
    base_family: str
    base_sha256: str
    lora_sha256: str
    task: str
    conditioning_mode: str
    width: int
    height: int
    frames: int
    fps: int
    latent_w: int
    latent_h: int
    latent_t: int
    audio_length: int
    steps: int
    seed: int
    reference_count: int
    bundle: Path
    refined_context: Path
    refiner_manifest: Path
    output_dir: Path


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError(f"expected a JSON object at {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_family(value: str) -> str:
    family = str(value).strip().lower().replace("-", "")
    if family == "ref2va":
        return "ref2va"
    if family == "fl2va":
        return "fl2va"
    raise ContractError(f"unsupported resident base family {value!r}")


def profile_base_family(profile: dict[str, Any]) -> str:
    base = profile.get("base")
    family = base.get("family") if isinstance(base, dict) else None
    if not family:
        raise ContractError(f"profile {profile.get('id')!r} has no explicit base family")
    return normalize_family(str(family))


def build_profile_config(profile: dict[str, Any], assets: dict[str, Any], *,
                         q4_map: Path) -> dict[str, Any]:
    """Translate a public profile plus asset catalog to the sampler contract."""
    profile_id = str(profile.get("id", ""))
    if profile_id not in SUPPORTED_PROFILES:
        raise ContractError(f"unsupported Larry profile {profile_id!r}")
    try:
        base = dict(assets[str(profile["assets"]["base"])])
        lora = dict(assets[str(profile["assets"]["lora"])])
        grid = dict(assets[str(profile["assets"]["time_grid"])])
        defaults = dict(profile["defaults"])
        geometry = dict(profile["geometry"])
        sampling = dict(profile["sampling"])
        reference_range = list(profile["inputs"]["reference_count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"profile {profile_id!r} is incomplete: {exc}") from exc

    family = profile_base_family({**profile, "base": base})
    expected_base_sha = REF2VA_Q4_SHA256 if family == "ref2va" else FL2VA_Q4_SHA256
    if base.get("sha256") != expected_base_sha:
        raise ContractError(f"profile {profile_id!r} has a wrong {family} base SHA")
    if lora.get("sha256") != LARRY_LORA_SHA256:
        raise ContractError(f"profile {profile_id!r} is not bound to Larry v4-600 EMA")
    if Path(str(lora.get("path", ""))).name != "minimax_h3_turbo_v4_step600_ema.safetensors":
        raise ContractError(f"profile {profile_id!r} has the wrong Larry adapter path")
    if (int(defaults.get("steps", -1)) != 6
            or float(defaults.get("cfg", -1)) != 1.0
            or float(defaults.get("lora_strength", -1)) != 1.0
            or float(defaults.get("video_shift", -1)) != 12.0
            or float(defaults.get("audio_shift", -1)) != 3.0
            or sampling.get("scheduler") != "simple"
            or set(int(step) for step in sampling.get("allowed_steps", [])) != {4, 5, 6, 7, 8}):
        raise ContractError(f"profile {profile_id!r} differs from the frozen Larry author recipe")
    if int(defaults.get("fps", -1)) != FPS:
        raise ContractError(f"profile {profile_id!r} must use {FPS} fps")
    if int(geometry.get("alignment", -1)) != 32:
        raise ContractError(f"profile {profile_id!r} must use 32-pixel geometry alignment")
    if not (0 <= int(reference_range[0]) <= int(reference_range[1]) <= 4):
        raise ContractError(f"profile {profile_id!r} has an invalid reference-count range")

    mode = str(profile.get("mode", ""))
    task = "T2V" if mode == "text-video" else "Ref2V" if mode == "reference-video" else None
    if task is None:
        raise ContractError(f"profile {profile_id!r} has unsupported task mode {mode!r}")
    if (task == "T2V") != (family == "fl2va"):
        raise ContractError(f"profile {profile_id!r} task is incompatible with base family {family}")
    if int(reference_range[0]) != (0 if task == "T2V" else 1):
        raise ContractError(f"profile {profile_id!r} has an incompatible reference range")

    presets = geometry.get("presets", {})
    default_width, default_height = int(defaults["width"]), int(defaults["height"])
    if default_width * default_height > int(geometry["max_pixels"]):
        raise ContractError(f"profile {profile_id!r} default canvas exceeds its pixel budget")
    if not any(tuple(item) == (default_width, default_height)
               for item in presets.values()):
        raise ContractError(f"profile {profile_id!r} default canvas is not in its profile presets")

    result = dict(profile)
    result.update({
        "profile": profile_id,
        "request_mode": mode,
        "mode": "t2v" if task == "T2V" else "ref2v",
        "task": task,
        "task_family": "ref2va",  # native validator schema; branch is explicit below
        "base_family": family,
        "base": base,
        "base_gguf": str(base["path"]),
        "base_sha256": str(base["sha256"]),
        "lora": lora,
        "adapter": str(lora["path"]),
        "adapter_sha256": str(lora["sha256"]),
        "lora_sha256": str(lora["sha256"]),
        "lora_scale": 1.0,
        "profile_lora_kind": "larry_v4_600",
        "adaln_grid": grid,
        "default_steps": 6,
        "nfe_default": 6,
        "default_width": default_width,
        "default_height": default_height,
        "min_pixels": int(geometry["min_pixels"]),
        "max_pixels": int(geometry["max_pixels"]),
        "frames": int(defaults["frames"]),
        "fps": FPS,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "cfg": 1.0,
        "max_reference_images": int(reference_range[1]),
        "reference_count_range": [int(reference_range[0]), int(reference_range[1])],
        "q4_map": str(Path(q4_map)),
        "q4_map_sha256": Q4_MAP_SHA256,
        "adapter_loader": "",  # assigned from the pinned old-root Larry loader at startup
        "variable_steps": True,
    })
    return result


def load_profile_catalog(service_root: Path, *, profile_ids: Iterable[str],
                         q4_map: Path) -> dict[str, dict[str, Any]]:
    service_root = Path(service_root)
    assets = read_json_object(service_root / "config" / "assets.json")
    wanted = tuple(dict.fromkeys(str(item) for item in profile_ids))
    if not wanted:
        raise ContractError("at least one allowed profile is required")
    catalog: dict[str, dict[str, Any]] = {}
    for profile_id in wanted:
        if profile_id not in SUPPORTED_PROFILES:
            raise ContractError(f"unsupported Larry profile {profile_id!r}")
        path = service_root / "config" / "profiles" / f"{profile_id}.json"
        if not path.is_file():
            raise ContractError(f"profile configuration is missing: {path}")
        raw = read_json_object(path)
        if raw.get("id") != profile_id:
            raise ContractError(f"profile file identity differs from {profile_id!r}")
        catalog[profile_id] = build_profile_config(raw, assets, q4_map=q4_map)
    return catalog


def validate_profile_capabilities(catalog: dict[str, dict[str, Any]], *,
                                  base_family: str) -> dict[str, dict[str, Any]]:
    expected = normalize_family(base_family)
    if not catalog:
        raise ContractError("no profile capabilities are configured")
    for profile_id, profile in catalog.items():
        if profile_id not in SUPPORTED_PROFILES:
            raise ContractError(f"unsupported profile capability {profile_id!r}")
        if profile_base_family(profile) != expected:
            raise ContractError(
                f"profile {profile_id!r} belongs to {profile_base_family(profile)}, not loaded {expected}")
    return catalog


def temporal_shape(frames: int, fps: int, *, profile_id: str) -> tuple[int, int]:
    """Return H3 latent-T and audio-T for the exact CPU-captured video length."""
    if type(frames) is not int or type(fps) is not int or fps != FPS:
        raise ContractError(f"frames/fps must be integers at {FPS} fps")
    if "544" in profile_id:
        if not 124 <= frames <= 243 or (frames - 5) % 17:
            raise ContractError("544p jobs require an exact 17k+5 frame count from 124 through 243")
    elif frames != 124:
        raise ContractError("768p jobs currently support exactly 124 frames")
    latent_t = ((frames - 5) // 17) * 5 + 2
    audio_length = round(frames / fps * 40)
    if latent_t <= 0 or audio_length <= 0:
        raise ContractError("derived temporal dimensions must be positive")
    return latent_t, audio_length


def validate_geometry(profile: dict[str, Any], *, width: Any, height: Any,
                      frames: Any, fps: Any, seed: Any) -> dict[str, int]:
    profile_id = str(profile["profile"])
    if type(width) is not int or type(height) is not int:
        raise ContractError("request width and height must be integers")
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ContractError("request width and height must be positive multiples of 32")
    minimum, maximum = int(profile["min_pixels"]), int(profile["max_pixels"])
    if not minimum <= width * height <= maximum:
        raise ContractError(f"request canvas {width}x{height} is outside profile {profile_id!r} pixel budget")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ContractError("request seed must be a nonnegative signed 64-bit integer")
    if type(frames) is not int or type(fps) is not int:
        raise ContractError("request frames and fps must be integers")
    latent_t, audio_length = temporal_shape(frames, fps, profile_id=profile_id)
    return {
        "width": width, "height": height, "frames": frames, "fps": fps,
        "latent_w": width // 16, "latent_h": height // 16,
        "latent_t": latent_t, "audio_length": audio_length, "seed": seed,
        "pixels": width * height,
    }


def _bundle_reference_count(bundle: Path) -> int:
    ref_index = read_json_object(bundle / "ref-latents.json")
    references = ref_index.get("references")
    if not isinstance(references, list):
        raise ContractError("ref-latents.json must contain an ordered references list")
    for index, entry in enumerate(references):
        if not isinstance(entry, dict) or int(entry.get("order", -1)) != index:
            raise ContractError("reference entries must retain their explicit order")
        file_path = (bundle / str(entry.get("file", ""))).resolve()
        if not file_path.is_relative_to(bundle.resolve()):
            raise ContractError("reference latent path escapes its condition bundle")
        if not file_path.is_file():
            raise ContractError(f"reference latent is missing: {file_path}")
    return len(references)


def _read_cpu_capture(bundle: Path, sampler: dict[str, Any]) -> dict[str, Any]:
    capture_path = Path(bundle) / "sampler-cpu-capture-manifest.json"
    if capture_path.is_file():
        capture = read_json_object(capture_path)
    else:
        capture = sampler.get("capture")
        if not isinstance(capture, dict):
            raise ContractError("condition bundle has no CPU-capture dimensions")
    return capture


def _task_and_references(profile: dict[str, Any], sampler: dict[str, Any],
                         reference_count: int) -> tuple[str, str]:
    task = sampler.get("task", sampler.get("task_mode"))
    conditioning = sampler.get("conditioning_mode")
    if sampler.get("task_family") != "Ref2VA":
        raise ContractError("native condition bundle must identify the Ref2VA checker schema")
    expected = str(profile["task"])
    if task != expected:
        raise ContractError(f"bundle task {task!r} differs from profile {profile['profile']!r}")
    if expected == "T2V":
        if conditioning != "text_only" or reference_count != 0:
            raise ContractError("T2V requires text_only conditioning and zero references")
        return "T2V", "text_only"
    if conditioning not in ("ref2v", "reference_video", "reference_images"):
        raise ContractError("Ref2V requires explicit reference-video conditioning")
    low, high = map(int, profile["reference_count_range"])
    if not low <= reference_count <= high:
        raise ContractError(f"profile requires {low}..{high} reference images")
    return "Ref2V", str(conditioning)


def validate_job(envelope: dict[str, Any], profile: dict[str, Any], *,
                 allowed_profiles: dict[str, dict[str, Any]],
                 loaded_family: str, loaded_base_sha256: str | None = None) -> RequestContract:
    """Validate the exact API envelope, bundle, and actual captured dimensions."""
    task_id = envelope.get("task_id") or envelope.get("job_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ContractError("spool envelope requires a non-empty task_id")
    profile_id = envelope.get("profile_id", envelope.get("profile"))
    if profile_id != profile.get("profile"):
        raise ContractError(f"envelope profile {profile_id!r} differs from selected profile")
    if profile_id not in allowed_profiles:
        raise ContractError(f"profile {profile_id!r} is not enabled on this resident actor")
    if profile_base_family(profile) != normalize_family(loaded_family):
        raise ContractError("request profile belongs to a different resident base family")
    if loaded_base_sha256 is not None and profile["base_sha256"] != loaded_base_sha256:
        raise ContractError("request base SHA differs from the already loaded resident model")

    bundle_value = envelope.get("bundle") or envelope.get("condition_bundle")
    if not isinstance(bundle_value, str) or not bundle_value:
        raise ContractError("spool envelope requires an absolute condition bundle path")
    bundle = Path(bundle_value).resolve(strict=True)
    if not bundle.is_dir():
        raise ContractError("condition bundle path is not a directory")
    sampler = read_json_object(bundle / "sampler-manifest.json")
    if sampler.get("profile_id") != profile_id:
        raise ContractError("prepared bundle profile differs from the API request")

    raw_geometry = sampler.get("geometry")
    if not isinstance(raw_geometry, dict):
        raise ContractError("sampler manifest has no geometry object")
    requested_width = envelope.get("width", raw_geometry.get("width"))
    requested_height = envelope.get("height", raw_geometry.get("height"))
    requested_frames = envelope.get("frames", raw_geometry.get("frames"))
    requested_fps = envelope.get("fps", raw_geometry.get("fps"))
    params = envelope.get("params", {})
    if not isinstance(params, dict):
        raise ContractError("job params must be a JSON object")
    steps = params.get("steps", envelope.get("steps", profile["default_steps"]))
    if type(steps) is not int or steps not in (4, 5, 6, 7, 8):
        raise ContractError("Larry v4-600 requests support author Simple steps 4 through 8")
    if params.get("scheduler", "simple") != "simple":
        raise ContractError("Larry v4-600 uses the author Simple scheduler")
    if "chunk_tokens" in params and int(params["chunk_tokens"]) != 1024:
        raise ContractError("chunk_tokens is fixed by the resident recipe")
    if "query_tile" in params and int(params["query_tile"]) != 128:
        raise ContractError("query_tile is fixed by the resident recipe")
    if "cfg" in params and float(params["cfg"]) != 1.0:
        raise ContractError("CFG is fixed at 1.0 by the Larry recipe")
    if "lora_strength" in params and float(params["lora_strength"]) != 1.0:
        raise ContractError("Larry v4-600 strength is fixed at 1.0")
    if "video_shift" in params and float(params["video_shift"]) != 12.0:
        raise ContractError("video shift is fixed at 12.0 by the Larry recipe")
    if "audio_shift" in params and float(params["audio_shift"]) != 3.0:
        raise ContractError("audio shift is fixed at 3.0 by the Larry recipe")

    seed = envelope.get("seed", sampler.get("seed"))
    geometry = validate_geometry(profile, width=requested_width, height=requested_height,
                                 frames=requested_frames, fps=requested_fps, seed=seed)
    for key in ("width", "height", "frames", "fps", "latent_w", "latent_h", "latent_t"):
        if int(raw_geometry.get(key, -1)) != geometry[key]:
            raise ContractError(f"prepared bundle geometry {key} differs from the request")
    if int(sampler.get("seed", -1)) != geometry["seed"]:
        raise ContractError("prepared bundle seed differs from the API request")
    if sampler.get("base_model", {}).get("sha256") != profile["base_sha256"]:
        raise ContractError("prepared bundle has the wrong Q4 base SHA")
    base_branch = sampler.get("base_model", {}).get("branch")
    if base_branch and normalize_family(str(base_branch)) != profile_base_family(profile):
        raise ContractError("prepared bundle base family differs from the selected profile")
    if (sampler.get("lora", {}).get("sha256") != profile["lora_sha256"]
            or float(sampler.get("lora", {}).get("scale", -1.0)) != 1.0):
        raise ContractError("prepared bundle has the wrong Larry adapter SHA or strength")
    sampling = sampler.get("sampling", {})
    if int(sampling.get("nfe", -1)) != steps:
        raise ContractError("prepared bundle denoising steps differ from the API request")
    if (sampling.get("scheduler", "simple") != "simple"
            or float(sampling.get("video_shift", -1)) != 12.0
            or float(sampling.get("audio_shift", -1)) != 3.0):
        raise ContractError("prepared bundle schedule differs from the frozen Larry recipe")

    capture = _read_cpu_capture(bundle, sampler)
    for key, expected in {
        "width": geometry["width"], "height": geometry["height"],
        "frames": geometry["frames"], "fps": geometry["fps"],
        "latent_w": geometry["latent_w"], "latent_h": geometry["latent_h"],
        "latent_t": geometry["latent_t"], "steps": steps, "seed": geometry["seed"],
    }.items():
        if int(capture.get(key, -1)) != expected:
            raise ContractError(f"CPU capture {key} differs from the API request")
    if (int(capture.get("video_channels", -1)) != VIDEO_CHANNELS
            or int(capture.get("audio_channels", -1)) != AUDIO_CHANNELS):
        raise ContractError("CPU capture video/audio channel counts differ from the H3 contract")
    audio_length = int(capture.get("audio_length", -1))
    if audio_length != geometry["audio_length"]:
        raise ContractError("CPU capture audio length does not match the actual frame geometry")
    sampler_capture = sampler.get("capture")
    if not isinstance(sampler_capture, dict):
        sampler_capture = {}
    sampler_audio_length = sampler.get("audio_length", sampler_capture.get("audio_length", -1))
    if int(sampler_audio_length) != audio_length:
        raise ContractError("sampler manifest audio length differs from the CPU capture")
    for record in (capture, sampler.get("capture", {})):
        if not isinstance(record, dict):
            continue
        for key, expected in {
            "width": geometry["width"], "height": geometry["height"],
            "frames": geometry["frames"], "fps": geometry["fps"],
            "latent_w": geometry["latent_w"], "latent_h": geometry["latent_h"],
            "latent_t": geometry["latent_t"], "steps": steps, "seed": geometry["seed"],
        }.items():
            if key in record and int(record[key]) != expected:
                raise ContractError(f"bundle capture {key} differs from the API request")
        if record.get("sigma0", 1.0) != 1.0:
            raise ContractError("CPU capture must preserve the sigma-one raw initial state")
        if record.get("model_forward", False) is not False or record.get("vae_forward", False) is not False:
            raise ContractError("CPU capture must not include model or VAE execution")
        scale = record.get("audio_model_scale_override")
        if scale is not None and float(scale) != 1.0:
            raise ContractError("raw initial-state audio scale must remain exactly 1.0")
    if sampler.get("audio_model_scale_override", 1.0) != 1.0:
        raise ContractError("raw initial-state audio scale override must remain exactly 1.0")

    latent_values = VIDEO_CHANNELS * geometry["latent_w"] * geometry["latent_h"] * geometry["latent_t"]
    logical_f32_values = latent_values + AUDIO_CHANNELS * 2 * audio_length
    packed = bundle / "packed_input.bin"
    if not packed.is_file() or packed.stat().st_size % 4:
        raise ContractError("prepared raw sampler state must be a finite-length F32 payload")
    # GGML's combined input uses a padded 25-channel latent-shaped allocation;
    # the live audio payload is smaller and is read using the captured audio-T.
    packed_values = packed.stat().st_size // 4
    padded_values = 25 * geometry["latent_w"] * geometry["latent_h"] * geometry["latent_t"]
    if packed_values != padded_values or packed_values < logical_f32_values:
        raise ContractError("packed initial state size differs from captured video/audio dimensions")

    reference_count = _bundle_reference_count(bundle)
    task, conditioning = _task_and_references(profile, sampler, reference_count)
    if (task == "T2V") != (profile_base_family(profile) == "fl2va"):
        raise ContractError("T2V and Ref2V task families cannot cross a resident base boundary")
    if task == "T2V" and (reference_count != 0 or sampler.get("conditioning_mode") != "text_only"):
        raise ContractError("T2V input sequence must have no reference position or condition block")

    for key, path_value in (("refined_context", envelope.get("refined_context") or bundle / "refiner" / "refined_context.f32"),
                            ("refiner_manifest", envelope.get("refiner_manifest") or bundle / "refiner" / "manifest.json"),
                            ("output_dir", envelope.get("output_dir"))):
        if path_value is None:
            raise ContractError(f"spool envelope has no {key}")
    refined = Path(envelope.get("refined_context") or bundle / "refiner" / "refined_context.f32").resolve(strict=True)
    refiner_manifest = Path(envelope.get("refiner_manifest") or bundle / "refiner" / "manifest.json").resolve(strict=True)
    output_dir = Path(str(envelope["output_dir"]))
    if not output_dir.is_absolute():
        raise ContractError("output_dir must be absolute")
    if output_dir.exists():
        raise ContractError("output_dir must be fresh for this job")

    prompt_path = bundle / "effective-prompt.txt"
    if not prompt_path.is_file():
        raise ContractError("condition bundle has no effective-prompt.txt")
    prompt_sha = sha256_file(prompt_path)
    if sampler.get("prompt", {}).get("sha256", sampler.get("prompt_sha256")) != prompt_sha:
        raise ContractError("effective prompt SHA differs from the prepared bundle")
    _validate_request_identity(sampler, profile, geometry, steps, prompt_sha, bundle,
                               task=task, conditioning=conditioning)

    return RequestContract(
        task_id=task_id, profile_id=str(profile_id),
        base_family=profile_base_family(profile), base_sha256=str(profile["base_sha256"]),
        lora_sha256=str(profile["lora_sha256"]), task=task,
        conditioning_mode=conditioning, width=geometry["width"], height=geometry["height"],
        frames=geometry["frames"], fps=geometry["fps"], latent_w=geometry["latent_w"],
        latent_h=geometry["latent_h"], latent_t=geometry["latent_t"], audio_length=audio_length,
        steps=steps, seed=geometry["seed"], reference_count=reference_count,
        bundle=bundle, refined_context=refined, refiner_manifest=refiner_manifest,
        output_dir=output_dir.resolve(),
    )


def validate_bootstrap_bundle(bundle_path: Path, profile: dict[str, Any], *,
                              runtime_root: Path) -> RequestContract:
    """Validate a source-bound accepted condition bundle for load-only warmup.

    The returned request is only a loader argument. The caller must not invoke
    ``sample_once`` with it or publish it as a completed job.
    """
    bundle = Path(bundle_path).resolve(strict=True)
    if not bundle.is_dir():
        raise ContractError("bootstrap bundle path is not a directory")
    sampler = read_json_object(bundle / "sampler-manifest.json")
    profile_id = str(profile["profile"])
    if sampler.get("profile_id") != profile_id:
        raise ContractError("bootstrap bundle profile differs from --bootstrap-profile")
    if sampler.get("base_model", {}).get("sha256") != profile["base_sha256"]:
        raise ContractError("bootstrap bundle has the wrong Q4 base SHA")
    if sampler.get("lora", {}).get("sha256") != profile["lora_sha256"]:
        raise ContractError("bootstrap bundle has the wrong Larry adapter SHA")
    branch = sampler.get("base_model", {}).get("branch")
    if branch and normalize_family(str(branch)) != profile_base_family(profile):
        raise ContractError("bootstrap bundle resource family differs from its selected base")
    raw = sampler.get("geometry")
    if not isinstance(raw, dict):
        raise ContractError("bootstrap bundle has no geometry")
    seed = sampler.get("seed")
    geometry = validate_geometry(profile, width=raw.get("width"), height=raw.get("height"),
                                 frames=raw.get("frames"), fps=raw.get("fps"), seed=seed)
    for key, expected in geometry.items():
        if key in raw and int(raw[key]) != expected:
            raise ContractError(f"bootstrap geometry {key} differs from the H3 temporal contract")
    capture = _read_cpu_capture(bundle, sampler)
    for key, expected in {
        "width": geometry["width"], "height": geometry["height"],
        "frames": geometry["frames"], "fps": geometry["fps"],
        "latent_w": geometry["latent_w"], "latent_h": geometry["latent_h"],
        "latent_t": geometry["latent_t"],
    }.items():
        if int(capture.get(key, -1)) != expected:
            raise ContractError(f"bootstrap CPU capture {key} differs from its bundle")
    if (int(capture.get("video_channels", -1)) != VIDEO_CHANNELS
            or int(capture.get("audio_channels", -1)) != AUDIO_CHANNELS
            or int(capture.get("audio_length", sampler.get("audio_length", -1))) != geometry["audio_length"]):
        raise ContractError("bootstrap bundle raw CPU capture dimensions are incomplete or stale")
    if int(sampler.get("audio_length", geometry["audio_length"])) != geometry["audio_length"]:
        raise ContractError("bootstrap bundle manifest audio length differs from its captured state")
    # The immutable accepted reference bundles have a compact capture summary
    # without sigma0; the untouched full CPU capture above is authoritative.
    if (float(capture.get("sigma0", -1.0)) != 1.0
            or capture.get("model_forward") is not False
            or capture.get("vae_forward") is not False):
        raise ContractError("bootstrap raw CPU capture is not untouched sigma one")
    for record in (sampler.get("capture", {}),):
        if not isinstance(record, dict):
            continue
        if (("sigma0" in record and float(record["sigma0"]) != 1.0)
                or record.get("model_forward") is not False
                or record.get("vae_forward") is not False):
            raise ContractError("bootstrap bundle must retain the untouched sigma-one CPU capture")
        scale = record.get("audio_model_scale_override")
        if scale is not None and float(scale) != 1.0:
            raise ContractError("bootstrap raw-state audio scale override must be exactly 1.0")
    references = _bundle_reference_count(bundle)
    bootstrap_metadata = dict(sampler)
    if (not bootstrap_metadata.get("task") and profile["task"] == "Ref2V"
            and profile_base_family(profile) == "ref2va" and references > 0):
        bootstrap_metadata.update(task="Ref2V", conditioning_mode="reference_images")
    task, conditioning = _task_and_references(profile, bootstrap_metadata, references)
    sampler_steps = int(sampler.get("sampling", {}).get("nfe", profile["default_steps"]))
    if sampler_steps not in (4, 5, 6, 7, 8):
        raise ContractError("bootstrap bundle does not use an author Simple step count")
    refined = (bundle / "refiner" / "refined_context.f32").resolve(strict=True)
    refiner_manifest = (bundle / "refiner" / "manifest.json").resolve(strict=True)
    return RequestContract(
        task_id=f"bootstrap-{profile_id}", profile_id=profile_id,
        base_family=profile_base_family(profile), base_sha256=str(profile["base_sha256"]),
        lora_sha256=str(profile["lora_sha256"]), task=task,
        conditioning_mode=conditioning, width=geometry["width"], height=geometry["height"],
        frames=geometry["frames"], fps=geometry["fps"], latent_w=geometry["latent_w"],
        latent_h=geometry["latent_h"], latent_t=geometry["latent_t"],
        audio_length=geometry["audio_length"], steps=sampler_steps, seed=geometry["seed"],
        reference_count=references, bundle=bundle, refined_context=refined,
        refiner_manifest=refiner_manifest,
        output_dir=Path(runtime_root).resolve() / "bootstrap-not-sampled",
    )


def _validate_request_identity(sampler: dict[str, Any], profile: dict[str, Any],
                               geometry: dict[str, int], steps: int,
                               prompt_sha: str, bundle: Path, *,
                               task: str, conditioning: str) -> None:
    identity = sampler.get("request_identity")
    fingerprint = sampler.get("request_fingerprint")
    if identity is None and fingerprint is None:
        # Older accepted one-off bundles are still validated by the native
        # condition identity and profile contract. Unified API jobs require the
        # full request identity once the producer has moved to this schema.
        return
    if not isinstance(identity, dict) or not isinstance(fingerprint, str):
        raise ContractError("request identity and fingerprint must be supplied together")
    if identity.get("base_sha256") != profile["base_sha256"]:
        raise ContractError("request identity has the wrong base SHA")
    expected_family = "Ref2VA" if profile_base_family(profile) == "ref2va" else "FL2VA"
    if identity.get("base_family") != expected_family:
        raise ContractError("request identity has the wrong explicit Q4 resource family")
    if identity.get("lora_sha256") != profile["lora_sha256"]:
        raise ContractError("request identity has the wrong Larry adapter SHA")
    if float(identity.get("lora_strength", -1.0)) != 1.0:
        raise ContractError("request identity has the wrong Larry strength")
    if identity.get("task") != task or identity.get("conditioning_mode") != conditioning:
        raise ContractError("request identity task or conditioning mode differs from the prepared bundle")
    if identity.get("task_family") != "Ref2VA":
        raise ContractError("request identity does not retain the native Ref2VA bundle schema")
    if identity.get("mode") != profile.get("request_mode"):
        raise ContractError("request identity mode differs from the selected profile")
    if float(identity.get("cfg", -1.0)) != 1.0:
        raise ContractError("request identity has the wrong CFG")
    if (float(identity.get("video_shift", -1.0)) != 12.0
            or float(identity.get("audio_shift", -1.0)) != 3.0
            or identity.get("scheduler") != "simple"):
        raise ContractError("request identity has different Larry schedule parameters")
    if identity.get("profile_id", identity.get("profile")) != profile["profile"]:
        raise ContractError("request identity profile differs from the API request")
    for key in ("width", "height", "frames", "fps", "latent_w", "latent_h",
                "latent_t", "audio_length", "steps", "seed"):
        expected = steps if key == "steps" else geometry[key]
        if int(identity.get(key, -1)) != expected:
            raise ContractError(f"request identity {key} differs from the API request")
    nested_geometry = identity.get("geometry")
    if not isinstance(nested_geometry, dict):
        raise ContractError("request identity requires a nested geometry object")
    for key in ("width", "height", "frames", "fps", "latent_w", "latent_h", "latent_t", "audio_length"):
        if int(nested_geometry.get(key, -1)) != geometry[key]:
            raise ContractError(f"nested request identity geometry {key} differs from the API request")
    if identity.get("prompt_sha256") != prompt_sha:
        raise ContractError("request identity prompt SHA differs from the prepared prompt")
    reference_index = read_json_object(bundle / "ref-latents.json")
    expected_references = [
        {"order": index, "role": item.get("role", "reference"),
         "source_sha256": item.get("source_sha256")}
        for index, item in enumerate(reference_index.get("references", []))
    ]
    if identity.get("ordered_references", identity.get("references")) != expected_references:
        raise ContractError("request identity ordered reference roles/SHAs differ from the prepared bundle")
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != fingerprint:
        raise ContractError("request identity fingerprint is invalid")

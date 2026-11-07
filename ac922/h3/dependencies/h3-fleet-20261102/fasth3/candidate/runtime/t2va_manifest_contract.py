"""Pure manifest fields required by the shared profile-aware post handoff."""
from __future__ import annotations
import math
from typing import Any

PROFILE_ID = "fasth3-t2v"
EXPECTED_STEPS = 4
EXPECTED_SHIFT_VIDEO = 12.0
EXPECTED_SHIFT_AUDIO = 3.0
EXPECTED_CFG = 1.0
EXPECTED_REFERENCES = 0


def build_dynamic_fields(sampler: dict[str, Any], *, base_path: str, base_sha256: str,
                         lora_path: str, lora_sha256: str) -> dict[str, Any]:
    """Build the common generation_parameters/i2v/weights contract.

    The post adapter consumes these field names to validate profile, geometry,
    schedule, base and LoRA before handing latents to either VAE.
    """
    width, height = int(sampler["width"]), int(sampler["height"])
    frames, fps = int(sampler["frames"]), int(sampler["fps"])
    if (width, height, frames, fps) != (1344, 768, 124, 24):
        raise ValueError("fasth3-t2v manifest geometry differs from its current pinned capture profile")
    if (not base_path.startswith("/") or len(base_sha256) != 64
            or not lora_path.startswith("/") or len(lora_sha256) != 64):
        raise ValueError("base and LoRA must be absolute-path, SHA-bound assets")
    return {
        "generation_parameters": {
            "effective": {"profile": PROFILE_ID, "steps": EXPECTED_STEPS,
                          "video_shift": EXPECTED_SHIFT_VIDEO,
                          "audio_shift": EXPECTED_SHIFT_AUDIO, "cfg": EXPECTED_CFG,
                          "width": width, "height": height, "frames": frames, "fps": fps},
            "base_model": {"path": base_path, "sha256": base_sha256},
            "lora": {"path": lora_path, "sha256": lora_sha256},
        },
        "i2v": {"mode": "t2v", "reference_count": EXPECTED_REFERENCES},
        "weights_profile_fields": {
            "q4_base_path": base_path,
            "q4_base_expected_sha256": base_sha256,
            "adapter_path": lora_path,
            "adapter_file_sha256": lora_sha256,
            "adapter_scale": 1.0,
        },
    }


def validate_post_manifest(manifest: dict[str, Any]) -> None:
    """Fail before publication if any shared post-handoff field is missing."""
    gp = manifest.get("generation_parameters") or {}
    effective = gp.get("effective") or {}
    source = manifest.get("source") or {}
    weights = manifest.get("weights") or {}
    base = gp.get("base_model") or {}
    lora = gp.get("lora") or {}
    if (effective.get("profile") != PROFILE_ID or effective.get("steps") != EXPECTED_STEPS
            or effective.get("video_shift") != EXPECTED_SHIFT_VIDEO
            or effective.get("audio_shift") != EXPECTED_SHIFT_AUDIO
            or effective.get("cfg") != EXPECTED_CFG
            or [effective.get(k) for k in ("width", "height", "frames", "fps")] != [1344, 768, 124, 24]):
        raise ValueError("sampler generation_parameters differ from the fasth3-t2v recipe contract")
    if ([source.get("resolution"), source.get("frames"), source.get("fps")] != [[1344, 768], 124, 24]
            or source.get("seed") != 42
            or (source.get("refiner_provenance") or {}).get("reference_sources") != []):
        raise ValueError("sampler source geometry/seed/refiner references do not match T2VA")
    if (base.get("path") != weights.get("q4_base_path")
            or base.get("sha256") != weights.get("q4_base_expected_sha256")
            or lora.get("path") != weights.get("adapter_path")
            or lora.get("sha256") != weights.get("adapter_file_sha256")
            or weights.get("adapter_scale") != 1.0):
        raise ValueError("generation_parameters and weights base/LoRA identity fields differ")
    if (manifest.get("i2v", {}).get("mode") != "t2v"
            or manifest.get("i2v", {}).get("reference_count") != 0):
        raise ValueError("i2v post-handoff alias must state T2V and zero references")
    if (manifest.get("schedule", {}).get("model_calls") != 4
            or effective.get("steps") != manifest.get("schedule", {}).get("model_calls")):
        raise ValueError("schedule model_calls must equal the FastH3 four-forward NFE")
    execution = manifest.get("execution") or {}
    steps = execution.get("steps") or []
    if (execution.get("previous_hidden_reused") is not False or len(steps) != 4
            or any(step.get("all_layers_finite") is not True for step in steps)):
        raise ValueError("execution trace must contain four finite calls and no hidden reuse")
    verification = manifest.get("verification") or {}
    if (verification.get("gpu_execution") is not True
            or verification.get("step_states_finite") is not True):
        raise ValueError("sampler verification flags do not attest GPU execution and finite step states")
    expected_shapes = {
        "video_latent": (1, 24, 37, 48, 84),
        "audio_latent": (1, 32, 2, 207),
        "packed_final_latent": (1, 25, 37, 48, 84),
    }
    outputs = manifest.get("outputs") or {}
    if set(outputs) != set(expected_shapes):
        raise ValueError("sampler outputs must include exactly video, audio and packed latents")
    for name, shape in expected_shapes.items():
        record = outputs[name]
        if (tuple(record.get("shape", ())) != shape
                or record.get("bytes") != math.prod(shape) * 4
                or record.get("finite") is not True
                or not isinstance(record.get("sha256"), str)
                or len(record["sha256"]) != 64
                or not isinstance(record.get("path"), str)):
            raise ValueError(f"sampler output metadata is incomplete or wrong-shaped: {name}")

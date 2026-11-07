"""CPU contract for FastVideo FastH3 Preview v1's official dense 4-forward recipe.

This describes the published T2VA recipe. It does not assert quality support for
Ref2VA: the released preview was not distilled with the reference transformer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

BASE_TIMESTEPS = (1000, 750, 500, 250)
SCHEDULER_POINTS = (*BASE_TIMESTEPS, 0)
NFE = 4
TRAINING_RUNGS = (999, 749, 500, 250)  # manifest labels, not runtime t values
TRAINED_GUIDANCE = 1.0
VIDEO_SHIFT = 12.0  # MiniMaxAI/MiniMax-H3 paired video scheduler config
AUDIO_SHIFT = 3.0   # MiniMaxAI/MiniMax-H3 paired audio scheduler config
FASTVIDEO_SOURCE_COMMIT = "4d0a10d98914b6f0110454a8dc4ef89662fc3ac0"
BASE_MODEL_REVISION = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
FASTVIDEO_INFERENCE_SOURCE = (
    "https://github.com/hao-ai-lab/FastVideo/blob/"
    + FASTVIDEO_SOURCE_COMMIT
    + "/examples/inference/basic/basic_fasth3.py"
)
MINIMAX_VIDEO_SCHEDULER_SOURCE = (
    "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/"
    + BASE_MODEL_REVISION
    + "/scheduler/scheduler_config.json"
)
MINIMAX_AUDIO_SCHEDULER_SOURCE = (
    "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/"
    + BASE_MODEL_REVISION
    + "/audio_scheduler/scheduler_config.json"
)


def _shift(timestep: int, shift: float) -> float:
    if not 0 <= timestep <= 1000 or shift <= 0.0:
        raise ValueError("timestep must be in [0,1000] and shift must be positive")
    sigma = timestep / 1000.0
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


@dataclass(frozen=True)
class FastH3StepContext:
    step_index: int
    timestep: int
    q: float
    sigma_video: float
    sigma_audio: float
    video_clean_time: float
    audio_clean_time: float
    audio_preprojection_scale: float
    audio_carrier_scale: float

    @property
    def h3_video_time(self) -> float:
        """Existing ref2va_reference_input API name for normalized H3 clean time."""
        return self.video_clean_time

    @property
    def h3_audio_time(self) -> float:
        return self.audio_clean_time


def build_fast4_contract() -> dict:
    """Return the checkpoint's five scheduler points and four transformer calls."""
    video = tuple(_shift(t, VIDEO_SHIFT) for t in SCHEDULER_POINTS)
    audio = tuple(_shift(t, AUDIO_SHIFT) for t in SCHEDULER_POINTS)
    return {
        "schema": "fastvideo-fasth3-preview-v1-official-t2va-schedule-v1",
        "base_timesteps": list(BASE_TIMESTEPS),
        "scheduler_points": list(SCHEDULER_POINTS),
        "training_manifest_rungs": list(TRAINING_RUNGS),
        "training_rungs_are_runtime_timesteps": False,
        "transformer_forwards": NFE,
        "num_inference_steps": NFE + 1,
        "guidance_scale": TRAINED_GUIDANCE,
        "official_source_commit": FASTVIDEO_SOURCE_COMMIT,
        "adapter_base_model_revision": BASE_MODEL_REVISION,
        "official_runtime_source": FASTVIDEO_INFERENCE_SOURCE,
        "paired_video_scheduler_source": MINIMAX_VIDEO_SCHEDULER_SOURCE,
        "paired_audio_scheduler_source": MINIMAX_AUDIO_SCHEDULER_SOURCE,
        "video_shift": VIDEO_SHIFT,
        "audio_shift": AUDIO_SHIFT,
        "video_sigma_boundaries": list(video),
        "audio_sigma_boundaries": list(audio),
        "terminal_zero_is_boundary_not_forward": True,
        "official_audio_schedule_contract": "independent scheduler using shift=3; same five-point base grid",
        "clean_time_input_convention": "transformer AdaLN time = 1 - shifted sigma, normalized [0,1]; not multiplied by 1000",
        "ref2va_packed_audio_bridge": {
            "status": "experimental compatibility mapping; not an official FastVideo producer setting",
            "preprojection_scale": "sigma_audio / sigma_video",
            "carrier_velocity_scale": VIDEO_SHIFT / AUDIO_SHIFT,
            "terminal_audio_rescale": AUDIO_SHIFT / VIDEO_SHIFT,
        },
        "attention_backend": "dense",
        "requires_vsa": False,
        "official_scope": "T2VA only",
        "current_ref2va_quality_supported": False,
    }


def build_t2va_input_schedule_metadata(*, profile_id: str,
                                       adapter_revision: str) -> dict:
    """Build CPU-capture metadata with trained rung labels distinct from t values."""
    contract = build_fast4_contract()
    return {
        "profile_id": profile_id,
        "nfe": contract["transformer_forwards"],
        "training_manifest_rungs": contract["training_manifest_rungs"],
        "training_rungs_are_runtime_timesteps": False,
        "base_timesteps": contract["base_timesteps"],
        "scheduler_points": contract["scheduler_points"],
        "video_sigma_boundaries": contract["video_sigma_boundaries"],
        "audio_sigma_boundaries": contract["audio_sigma_boundaries"],
        "video_shift": contract["video_shift"],
        "audio_shift": contract["audio_shift"],
        "guidance_scale": contract["guidance_scale"],
        "official_adapter_revision": adapter_revision,
        "official_source_commit": contract["official_source_commit"],
        "input_initial_sigma": 1.0,
        "terminal_zero_is_boundary_not_forward": True,
    }


def validate_t2va_input_schedule_metadata(schedule: dict, *, profile_id: str,
                                          adapter_revision: str) -> None:
    """Reject mislabeled input schedules before T2VA bundle publication/consumption."""
    expected = build_t2va_input_schedule_metadata(
        profile_id=profile_id, adapter_revision=adapter_revision)
    for key, value in expected.items():
        if schedule.get(key) != value:
            raise ValueError(f"T2VA input schedule differs from runtime contract: {key}")


def build_fast4_contexts() -> tuple[FastH3StepContext, ...]:
    contract = build_fast4_contract()
    points = contract["scheduler_points"][:-1]
    video = contract["video_sigma_boundaries"]
    audio = contract["audio_sigma_boundaries"]
    if len(points) != NFE or len(video) != NFE + 1 or len(audio) != NFE + 1:
        raise AssertionError("FastH3 Preview v1 requires four calls and five sigma boundaries")
    contexts = tuple(FastH3StepContext(
        step_index=index + 1,
        timestep=timestep,
        q=timestep / 1000.0,
        sigma_video=video[index],
        sigma_audio=audio[index],
        video_clean_time=1.0 - video[index],
        audio_clean_time=1.0 - audio[index],
        # This ratio is only for the local packed-Ref2VA bridge. Native
        # FastVideo keeps audio on its independent scheduler/state path.
        audio_preprojection_scale=audio[index] / video[index],
        audio_carrier_scale=VIDEO_SHIFT / AUDIO_SHIFT,
    ) for index, timestep in enumerate(points))
    if any(context.sigma_video <= 0 or context.sigma_audio <= 0 for context in contexts):
        raise ValueError("all four denoiser calls require positive video/audio sigmas")
    return contexts


def _video_delta_sigma(context: FastH3StepContext) -> float:
    if not 1 <= context.step_index <= NFE:
        raise ValueError("FastH3 step index must be in [1,4]")
    boundaries=build_fast4_contract()["video_sigma_boundaries"]
    i=context.step_index-1
    if context.sigma_video!=boundaries[i]:
        raise ValueError("context does not match the official FastH3 four-forward schedule")
    return boundaries[i+1]-boundaries[i]


def euler_video_update(state: float, velocity: float, context: FastH3StepContext) -> float:
    """Match MiniMaxH3Scheduler.step's data-ward denoise and sigma blend."""
    delta=_video_delta_sigma(context)
    sigma=1.0-context.video_clean_time
    sigma_next=sigma+delta
    denoised=state+sigma*velocity
    ratio=sigma_next/sigma
    return ratio*state+(1.0-ratio)*denoised


def ref2va_packed_audio_carrier_update(state: float, raw_audio_velocity: float,
                                       context: FastH3StepContext) -> float:
    """Experimental local packed-Ref2VA carrier update, separate from FastVideo T2VA."""
    model_input=state*context.audio_preprojection_scale
    carrier_velocity=convert_audio_velocity(model_input,raw_audio_velocity,context)
    return euler_video_update(state,carrier_velocity,context)


def convert_audio_velocity(model_input: float, raw_velocity: float,
                           context: FastH3StepContext) -> float:
    """Apply MiniMax-H3's packed audio carrier derivative for the 12/3 shifts."""
    if context.audio_carrier_scale != VIDEO_SHIFT / AUDIO_SHIFT:
        raise ValueError("audio carrier scale differs from the paired FastH3 base schedule")
    scale = context.audio_carrier_scale
    return model_input * (1.0 - scale) + raw_velocity * (
        1.0 + (scale - 1.0) * context.sigma_audio
    )


def ref2va_terminal_audio_rescale(value: float) -> float:
    """Apply the local H3 packed audio carrier's terminal 3/12 rescale once."""
    return value * (AUDIO_SHIFT / VIDEO_SHIFT)


def context_dict(context: FastH3StepContext) -> dict:
    return asdict(context)

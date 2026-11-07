#!/usr/bin/env python3
"""Four-call H3 Euler bridge for the lx2v 4-step 124f run (2026-11-01).

Four-step twin of ``h3-sixstep-124f-20261101/h3_sixstep_sampler_bridge_gate.py``:
semantics are bit-for-bit the shared eight-step bridge's
(``h3_8step_sampler_bridge.sample_h3_8step``): same audio preprojection
scaling, same source audio-velocity conversion helpers (imported read-only from
the shared bridge), same ``h3_sampler.sample_euler_velocity`` driver, same
terminal ``h3_process_latent_out`` audio-carrier rescale with shifts 6/3.  The
only difference is the step-context grid: the four-NFE SimpleScheduler contract
in ``h3_fourstep_schedule_gate`` (q=[1, 0.75, 0.5, 0.25], shifts 6/3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import h3_sampler
from h3_8step_sampler_bridge import (
    H3StepContext,
    _convert_audio_velocity,
    _scale_audio_model_input,
)
from h3_fourstep_schedule_gate import (
    AUDIO_SHIFT,
    NFE,
    VIDEO_SHIFT,
    build_four_step_contract,
)

VIDEO_CHANNELS = 24


@dataclass(frozen=True)
class H3FourStepResult:
    packed_final_latent: Any
    contexts: tuple[H3StepContext, ...]
    video_sigma_boundaries: tuple[float, ...]
    model_calls: int


def build_four_step_contexts(nfe: int | None = None) -> tuple[H3StepContext, ...]:
    contract = build_four_step_contract(nfe)
    n = contract["nfe"]
    qs = contract["q_values"]
    video = contract["video_sigma_boundaries"]
    audio = contract["audio_sigma_boundaries"]
    if len(qs) != n or len(video) != n + 1 or len(audio) != n + 1:
        raise AssertionError("invalid request NFE context schedule")
    contexts = []
    for i, q in enumerate(qs):
        sigma_v, sigma_a = float(video[i]), float(audio[i])
        if sigma_v <= 0.0 or sigma_a <= 0.0:
            raise ValueError("each H3 denoiser call requires positive sigmas")
        contexts.append(H3StepContext(
            step_index=i + 1,
            q=float(q),
            sigma_video=sigma_v,
            sigma_audio=sigma_a,
            audio_preprojection_scale=sigma_a / sigma_v,
            audio_carrier_scale=VIDEO_SHIFT / AUDIO_SHIFT,
            video_model_timestep=sigma_v * 1000.0,
            audio_model_timestep=sigma_a * 1000.0,
            h3_video_time=1.0 - sigma_v,
            h3_audio_time=1.0 - sigma_a,
        ))
    return tuple(contexts)


def sample_h3_fourstep(
    denoiser_velocity: Callable[[Any, H3StepContext], Any],
    sampler_state: Any,
    *,
    video_channels: int = VIDEO_CHANNELS,
    channel_axis: int = 1,
    video_values: int,
    audio_values: int,
    nfe: int | None = None,
    step_callback: Callable[[H3StepContext, Any], None] | None = None,
) -> H3FourStepResult:
    """Run the requested complete model calls and Euler updates."""
    if not callable(denoiser_velocity):
        raise TypeError("denoiser_velocity must be callable")
    if not hasattr(sampler_state, "shape") or not hasattr(sampler_state, "ndim"):
        raise TypeError("sampler_state must be tensor-like")
    if sampler_state.ndim == 0:
        raise ValueError("sampler_state must have at least one dimension")
    axis = channel_axis % sampler_state.ndim
    if video_channels <= 0 or sampler_state.shape[axis] <= video_channels:
        raise ValueError("packed H3 state must contain video and audio channels")
    outer = 1
    for dim in sampler_state.shape[:axis]:
        outer *= int(dim)
    inner = 1
    for dim in sampler_state.shape[axis + 1:]:
        inner *= int(dim)
    if outer != 1 or video_values != video_channels * inner:
        raise ValueError("packed layout must contain one sample with a contiguous video prefix")
    audio_capacity = outer * (int(sampler_state.shape[axis]) - video_channels) * inner
    total = 1
    for dim in sampler_state.shape:
        total *= int(dim)
    if (audio_values <= 0 or audio_values > audio_capacity or video_values <= 0
            or video_values + audio_values > total):
        raise ValueError("invalid packed H3 video/audio value counts")

    contexts = build_four_step_contexts(nfe)
    contract = build_four_step_contract(nfe)
    n = contract["nfe"]
    sigmas = tuple(float(value) for value in contract["video_sigma_boundaries"])
    calls = 0

    def model_call(state: Any, sigma_video: float, step_index: int) -> Any:
        nonlocal calls
        if not 1 <= step_index <= n:
            raise ValueError(f"unexpected four-step model-call index {step_index}")
        context = contexts[step_index - 1]
        if sigma_video != sigmas[step_index - 1]:
            raise ValueError("Euler sigma differs from the four-step H3 context")
        model_input = _scale_audio_model_input(
            state,
            audio_start=video_values,
            audio_values=audio_values,
            scale=context.audio_preprojection_scale,
        )
        raw = denoiser_velocity(model_input, context)
        if raw is None or raw.shape != state.shape:
            raise ValueError(f"velocity at four-step call {step_index} has wrong shape")
        calls += 1
        return _convert_audio_velocity(
            model_input, raw, audio_start=video_values, audio_values=audio_values,
            context=context,
        )

    def after_euler(index: int, state: Any) -> None:
        if step_callback is not None:
            step_callback(contexts[index - 1], state)

    final = h3_sampler.sample_euler_velocity(
        model_call, sampler_state, sigmas, step_callback=after_euler
    )
    if calls != n:
        raise AssertionError(f"expected {n} denoiser calls, got {calls}")
    if hasattr(final, "scale_range"):
        # CPU contract tests can use a small protocol object. Runtime tensors
        # continue through the original source-layout H3 output helper below.
        carrier_start = video_channels * inner
        final = final.scale_range(
            carrier_start, total - carrier_start, AUDIO_SHIFT / VIDEO_SHIFT
        )
    else:
        final = h3_sampler.h3_process_latent_out(
            final, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,
            video_channels=video_channels, channel_axis=axis,
        )
    if final.shape != sampler_state.shape:
        raise AssertionError("final audio carrier scaling changed packed state shape")
    return H3FourStepResult(final, contexts, sigmas, calls)

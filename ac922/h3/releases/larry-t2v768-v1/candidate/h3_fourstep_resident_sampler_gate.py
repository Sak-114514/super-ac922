#!/usr/bin/env python3
"""Resident H3 four-step wrapper: rebuild each call from the latest Euler state.

Four-step twin of ``h3-sixstep-124f-20261101/h3_sixstep_resident_sampler_gate.py``
(gate twin of ``h3_8step_resident_sampler.run_resident_h3_8step``): identical
cursor discipline (state committed only after the Euler update callback), the
four-call/three-following-step assertions replace the six-call ones.
"""
from __future__ import annotations

from typing import Any, Callable

from h3_fourstep_schedule_gate import resolve_nfe
from h3_fourstep_sampler_bridge_gate import H3FourStepResult, H3StepContext, sample_h3_fourstep


def split_packed_latents(packed_final_state: Any, *, video_values: int,
                         audio_values: int, video_shape: tuple[int, ...],
                         audio_shape: tuple[int, ...]) -> tuple[Any, Any]:
    if video_values <= 0 or audio_values <= 0:
        raise ValueError("video_values and audio_values must be positive")
    if not hasattr(packed_final_state, "reshape"):
        raise TypeError("packed final state must provide reshape")
    flat = packed_final_state.reshape(-1)
    total = int(flat.numel()) if hasattr(flat, "numel") else len(flat.values)
    if video_values + audio_values > total:
        raise ValueError("video/audio payload exceeds packed audio-carrier storage")
    video = flat[:video_values].reshape(video_shape)
    audio = flat[video_values:video_values + audio_values].reshape(audio_shape)
    return video, audio


ModelCall = Callable[[Any, Any, H3StepContext], Any]
StepCallback = Callable[[H3StepContext, Any], None]


def run_resident_h3_fourstep(
    model_call: ModelCall,
    initial_sampler_state: Any,
    *,
    video_values: int,
    audio_values: int,
    nfe: int | None = None,
    video_channels: int = 24,
    channel_axis: int = 1,
    step_callback: StepCallback | None = None,
) -> H3FourStepResult:
    if not callable(model_call) or not hasattr(initial_sampler_state, "shape"):
        raise TypeError("resident four-step runner requires a tensor-like seed and callable model")
    n = resolve_nfe(nfe)
    current = {"state": initial_sampler_state, "expected_step": 1}

    def velocity(model_input: Any, context: H3StepContext) -> Any:
        if context.step_index != current["expected_step"]:
            raise RuntimeError(
                f"four-step state cursor expects {current['expected_step']}, got {context.step_index}"
            )
        return model_call(current["state"], model_input, context)

    def after_euler(context: H3StepContext, state_after: Any) -> None:
        current["state"] = state_after
        current["expected_step"] += 1
        if step_callback is not None:
            step_callback(context, state_after)

    result = sample_h3_fourstep(
        velocity, initial_sampler_state,
        nfe=n,
        video_values=video_values, audio_values=audio_values,
        video_channels=video_channels, channel_axis=channel_axis,
        step_callback=after_euler,
    )
    if result.model_calls != n or current["expected_step"] != n + 1:
        raise AssertionError(f"resident sampler did not execute {n} full calls and Euler updates")
    return result

#!/usr/bin/env python3
"""Integer-grid H3 Turbo schedule, with per-request denoiser-call count.

The historic filename remains for existing imports. H3_STEPS supplies only
the lane default. H3_VIDEO_SHIFT/H3_AUDIO_SHIFT identify that lane's recipe:
544p v0.1 uses 12/3; 768p v1.0 uses 6/3. Changing NFE never changes shifts,
weights or geometry. Artifact identity is recorded by the sampler, not inferred
from this shared schedule module. FastH3's trained custom ladder is separate.
"""
from __future__ import annotations

TIMESTEPS = 1000
# tier shift is caller-bound, not bundle-bound: 544p v0.1 = 12/3 default
# (proven lane contract); the 768 v1.0 tier exports H3_VIDEO_SHIFT=6.0
# (judgment run 20261101-155244 sigma boundaries; official ref2v 4-step
# family contract is shift 6/3)
import os
VIDEO_SHIFT = float(os.environ.get("H3_VIDEO_SHIFT", "12.0"))
AUDIO_SHIFT = float(os.environ.get("H3_AUDIO_SHIFT", "3.0"))
# NFE is caller-bound (2026-11-02 6-step production tier): default "4"
# keeps the proven four-step grid byte-identical; H3_STEPS=6 gives the
# sd.cpp simple-scheduler 6-point grid (same integer indexing as the
# six-step lane twin h3-sixstep-124f-20261101, shifts unchanged).
NFE = int(os.environ.get("H3_STEPS", "4"))
if NFE < 1:
    raise ValueError("H3_STEPS must be a positive integer")


def resolve_nfe(value: int | None = None) -> int:
    nfe = NFE if value is None else value
    if type(nfe) is not int or not 2 <= nfe <= 32:
        raise ValueError("request NFE must be an integer in [2, 32]")
    return nfe


def shift_sigma(q: float, shift: float) -> float:
    if not 0.0 <= q <= 1.0 or shift <= 0.0:
        raise ValueError("q must be in [0,1] and shift must be positive")
    return shift * q / (1.0 + (shift - 1.0) * q)


def simple_scheduler_q(nfe: int = NFE) -> tuple[float, ...]:
    """Mirror ``SimpleScheduler``'s integer 1000-point timestep indexing."""
    if nfe < 1:
        raise ValueError("NFE must be positive")
    factor = float(TIMESTEPS) / float(nfe)
    return tuple(
        float(TIMESTEPS - int(float(i) * factor)) / float(TIMESTEPS)
        for i in range(nfe)
    )


def sigma_schedule(q_values: tuple[float, ...], shift: float) -> tuple[float, ...]:
    return tuple(shift_sigma(q, shift) for q in q_values) + (0.0,)


def build_four_step_contract(nfe: int | None = None) -> dict:
    # NFE is the resident's startup default only. A job may override it
    # without mutating module globals or leaking into the next request.
    n = resolve_nfe(nfe)
    q_values = simple_scheduler_q(n)
    modeltc_continuous = tuple(float(n - i) / n for i in range(n))
    # NFE=4 keeps the historical equality assertion (integer grid is
    # bit-identical to the ModelTC continuous grid per the official README
    # note). At other NFE the integer grid differs by up to ~6.7e-4 in q --
    # recorded truthfully instead of raising, same semantics as the six-step
    # twin h3-sixstep-124f-20261101 (P0 fix 2026-11-02).
    if n == 4 and q_values != modeltc_continuous:
        raise AssertionError("NFE=4 integer grid must equal the ModelTC continuous grid")
    video = sigma_schedule(q_values, VIDEO_SHIFT)
    audio = sigma_schedule(q_values, AUDIO_SHIFT)
    if len(q_values) != n or len(video) != n + 1 or len(audio) != n + 1:
        raise AssertionError(f"NFE={n} grid must have {n} calls and {n + 1} boundaries")
    return {
        "status": f"CPU_NFE_{n}_SIMPLE_SCHEDULER_CONTRACT_PASS",
        "nfe": n,
        "name": f"sd.cpp {n}-NFE SimpleScheduler; H3 shifts video={VIDEO_SHIFT:g}/audio={AUDIO_SHIFT:g}",
        "scheduler_kind": "integer 1000-point SimpleScheduler",
        "q_values": list(q_values),
        "modeltc_continuous_q_values": list(modeltc_continuous),
        "differs_from_continuous_modeltc_q_grid": q_values != modeltc_continuous,
        "video_shift": VIDEO_SHIFT,
        "audio_shift": AUDIO_SHIFT,
        "video_sigmas": list(video),
        "audio_sigmas": list(audio),
        "video_sigma_boundaries": list(video),
        "audio_sigma_boundaries": list(audio),
        "model_calls": n,
        "terminal_zero_is_boundary_only": True,
        "adapter_note": "Actual adapter identity and declared step count are in generation_parameters.",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(build_four_step_contract(), indent=2))

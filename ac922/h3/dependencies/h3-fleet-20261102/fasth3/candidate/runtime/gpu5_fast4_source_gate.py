#!/usr/bin/env python3
"""Frozen fastH3 T2V schedule gate (contracts-fasth3-t2v.md, 口径 b)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h3_fast4_schedule import (  # noqa: E402
    AUDIO_SHIFT,
    BASE_TIMESTEPS,
    NFE,
    SCHEDULER_POINTS,
    TRAINED_GUIDANCE,
    VIDEO_SHIFT,
    build_fast4_contexts,
)


def _r(x):
    return round(float(x), 6)


def main() -> int:
    assert BASE_TIMESTEPS == (1000, 750, 500, 250), BASE_TIMESTEPS
    assert SCHEDULER_POINTS == (1000, 750, 500, 250, 0), SCHEDULER_POINTS
    assert NFE == 4 and TRAINED_GUIDANCE == 1.0
    assert VIDEO_SHIFT == 12.0 and AUDIO_SHIFT == 3.0
    ctxs = build_fast4_contexts()
    sv = tuple(_r(c.sigma_video) for c in ctxs) + (0.0,)
    sa = tuple(_r(c.sigma_audio) for c in ctxs) + (0.0,)
    assert sv == (1.0, 0.972973, 0.923077, 0.8, 0.0), sv
    assert sa == (1.0, 0.9, 0.75, 0.5, 0.0), sa
    assert all(_r(c.audio_carrier_scale) == 4.0 for c in ctxs)
    print("FASTH3_T2V_SCHEDULE_GATE_PASS sv=%s sa=%s guidance=1.0 rungs=%s"
          % (sv, sa, BASE_TIMESTEPS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""No-GPU verification of the 768/544p tier env-ization (2026-11-02)."""
import hashlib
import importlib
import os
import sys
from pathlib import Path

FORK = "/home/debian/research/resident-sampler-20261101/lane-fork"
sys.path.insert(0, FORK)

# --- 544p defaults (no env) ---
g = importlib.import_module("h3_fourstep_schedule_gate")
c = g.build_four_step_contract()
v544 = [round(x, 6) for x in c["video_sigma_boundaries"][:4]]
a544 = [round(x, 6) for x in c["audio_sigma_boundaries"][:4]]
print("544p defaults: shift", g.VIDEO_SHIFT, g.AUDIO_SHIFT)
print("  sigma_v:", v544, " sigma_a:", a544)
assert g.VIDEO_SHIFT == 12.0 and g.AUDIO_SHIFT == 3.0
assert v544 == [1.0, 0.972973, 0.923077, 0.8], v544
assert a544 == [1.0, 0.9, 0.75, 0.5], a544

# --- 768 tier env ---
os.environ["H3_VIDEO_SHIFT"] = "6.0"
os.environ["H3_AUDIO_SHIFT"] = "3.0"
g768 = importlib.reload(g)
c768 = g768.build_four_step_contract()
v768 = [round(x, 6) for x in c768["video_sigma_boundaries"][:4]]
a768 = [round(x, 6) for x in c768["audio_sigma_boundaries"][:4]]
print("768 env: shift", g768.VIDEO_SHIFT, g768.AUDIO_SHIFT)
print("  sigma_v:", v768, " sigma_a:", a768)
assert g768.VIDEO_SHIFT == 6.0
assert v768 == [1.0, 0.947368, 0.857143, 0.666667], v768
assert a768 == [1.0, 0.9, 0.75, 0.5], a768
print("SIGMA_TIERS_VERIFIED (544p 12/3 + 768 6/3 == judgment boundaries)")

# --- probe adapter env defaults (exec the two lines only) ---
src = open(os.path.join(FORK, "i2v_native1344_probe_4step124f_resident.py")).read()
lines = [l for l in src.splitlines() if l.startswith("DEFAULT_ADAPTER")]
ns = {}
exec("from pathlib import Path\nimport os\n" + "\n".join(lines), ns)
print("probe default adapter:", Path(str(ns["DEFAULT_ADAPTER"])).name)
assert "v0.1_bf16" in str(ns["DEFAULT_ADAPTER"])
os.environ["H3_I2V_ADAPTER"] = ("/home/debian/research/h3-lx2v-4step-20261101/weights/"
                                "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors")
os.environ["H3_I2V_ADAPTER_LOADER"] = ("/home/debian/research/h3-lx2v-4step-20261101/"
                                       "runtime/adapter_ref2v_4step.py")
ns2 = {}
exec("from pathlib import Path\nimport os\n" + "\n".join(lines), ns2)
print("probe 768-env adapter:", Path(str(ns2["DEFAULT_ADAPTER"])).name,
      Path(str(ns2["DEFAULT_ADAPTER_LOADER"])).name)
assert "v1.0_768p_bf16" in str(ns2["DEFAULT_ADAPTER"])
assert str(ns2["DEFAULT_ADAPTER_LOADER"]).startswith("/home/debian/research/h3-lx2v")
print("ADAPTER_TIERS_VERIFIED")

# --- launcher enforced pin ---
pin = [l for l in open(os.path.join(FORK, "i2v_sampler_launcher_4step124f_resident.py"))
       if l.startswith("PROBE_SHA256")][0].split('"')[1]
actual = hashlib.sha256(
    open(os.path.join(FORK, "i2v_native1344_probe_4step124f_resident.py"), "rb").read()
).hexdigest()
assert pin == actual, (pin, actual)
print("LAUNCHER_PIN_VERIFIED")
print("ALL_TIER_CHECKS_PASS")

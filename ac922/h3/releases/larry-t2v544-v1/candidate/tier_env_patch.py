#!/usr/bin/env python3
"""768 tier env-ization patch (2026-11-02), all files in the resident-sampler
lane-fork tree (mine). Defaults byte-preserve the proven 544p v0.1 contract:

  1. h3_fourstep_schedule_gate.py : VIDEO_SHIFT/AUDIO_SHIFT become
     H3_VIDEO_SHIFT/H3_AUDIO_SHIFT env-bound (defaults 12.0/3.0 = 544p).
     768 tier truth: judgment run 20261101-155244 sigma boundaries
     [1, 0.947368, 0.857142, 0.666666] = shift 6/3.
  2. i2v_native1344_probe_4step124f_resident.py : DEFAULT_ADAPTER /
     DEFAULT_ADAPTER_LOADER become H3_I2V_ADAPTER / H3_I2V_ADAPTER_LOADER
     env-bound (defaults = v0.1 544p pair 9e642fc8...). 768 tier = v1.0_768p
     pair e470d304... (key_format loader contract; wrong pairing fails loud).
  3. i2v_sampler_launcher_4step124f_resident.py : enforced PROBE_SHA256
     refreshed for the edited probe.
"""
import hashlib
from pathlib import Path

FORK = Path("/home/debian/research/resident-sampler-20261101/lane-fork")

# 1) schedule gate
p = FORK / "h3_fourstep_schedule_gate.py"
s = p.read_text()
old = ("VIDEO_SHIFT = 12.0  # v0.1_544p generation contract (shift 12/3; was 6.0 "
       "for v1.0@544p)\nAUDIO_SHIFT = 3.0")
new = ("# tier shift is caller-bound, not bundle-bound: 544p v0.1 = 12/3 default\n"
       "# (proven lane contract); the 768 v1.0 tier exports H3_VIDEO_SHIFT=6.0\n"
       "# (judgment run 20261101-155244 sigma boundaries; official ref2v 4-step\n"
       "# family contract is shift 6/3)\n"
       "import os\n"
       "VIDEO_SHIFT = float(os.environ.get(\"H3_VIDEO_SHIFT\", \"12.0\"))\n"
       "AUDIO_SHIFT = float(os.environ.get(\"H3_AUDIO_SHIFT\", \"3.0\"))")
assert s.count(old) == 1, "shift block not found: %d" % s.count(old)
p.write_text(s.replace(old, new))
print("GATE_PATCHED")

# 2) resident probe adapter pair
p2 = FORK / "i2v_native1344_probe_4step124f_resident.py"
s2 = p2.read_text()
old2 = ('DEFAULT_ADAPTER = Path("/home/debian/research/prod-launch-phase2-20261101/'
        'lane-544p124f-v01/weights/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors")\n'
        'DEFAULT_ADAPTER_LOADER = Path("/home/debian/research/prod-launch-phase2-20261101/'
        'lane-544p124f-v01/runtime/adapter_ref2v_4step.py")')
new2 = ("# tier adapter pair is caller-bound: 544p default = v0.1 (9e642fc8, alpha-8\n"
        "# no-key_format header, lane loader); the 768 tier exports the v1.0_768p\n"
        "# pair (e470d304, key_format=minimax-h3-diffusers, h3-lx2v loader; the\n"
        "# per-tier loaders reject the wrong file loudly, never a silent wrong fold)\n"
        "DEFAULT_ADAPTER = Path(os.environ.get(\"H3_I2V_ADAPTER\", "
        "\"/home/debian/research/prod-launch-phase2-20261101/lane-544p124f-v01/"
        "weights/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors\"))\n"
        "DEFAULT_ADAPTER_LOADER = Path(os.environ.get(\"H3_I2V_ADAPTER_LOADER\", "
        "\"/home/debian/research/prod-launch-phase2-20261101/lane-544p124f-v01/"
        "runtime/adapter_ref2v_4step.py\"))")
assert s2.count(old2) == 1, "adapter block not found: %d" % s2.count(old2)
p2.write_text(s2.replace(old2, new2))
print("PROBE_PATCHED")
new_sha = hashlib.sha256(p2.read_bytes()).hexdigest()
print("NEW_PROBE_SHA256", new_sha)

# 3) launcher enforced pin refresh
p3 = FORK / "i2v_sampler_launcher_4step124f_resident.py"
s3 = p3.read_text()
old3 = 'PROBE_SHA256 = "b59bb3c0260b77973f0380920dc45608b8194f1ef300d92f639809db75647531"'
new3 = ('PROBE_SHA256 = "%s"  # 20261102: tier env-ization (adapter pair + shifts),'
        " defaults byte-preserved" % new_sha)
assert s3.count(old3) == 1, "launcher pin not found: %d" % s3.count(old3)
p3.write_text(s3.replace(old3, new3))
print("LAUNCHER_PIN_UPDATED")

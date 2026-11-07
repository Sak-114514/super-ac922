#!/usr/bin/env python3
"""768 tier geometry env-ization, part 2 (2026-11-02).

The 768 resident launch exposed two more tier pins:
  - i2v_contract_prod124f.py : WIDTH/HEIGHT/LATENT_*/SEED_SEMANTICS hardcoded
    544p (daemon load validates the bundle against them; the per-film driver
    validation uses the same module)
  - i2v_native1344_probe_4step124f_resident.py : Philox geometry tuple,
    seed-semantics check/write, native_target_resolution, schema labels

768 truth (judgment lane lane-ref2v-512): 1344x768, latent 84x48x37, semantics
"...draw for 1344x768". FRAMES/FPS/LATENT_T/AUDIO identical across tiers;
latent grid = W//16, H//16 for both tiers.

Env: H3_I2V_WIDTH / H3_I2V_HEIGHT (defaults byte-preserve 544p).
"""
import hashlib
import re
from pathlib import Path

FORK = Path("/home/debian/research/resident-sampler-20261101/lane-fork")

# ---- 1) contract module ----
p = FORK / "i2v_contract_prod124f.py"
s = p.read_text()
old = ('WIDTH, HEIGHT, FRAMES, FPS = 960, 544, 124, 24  # 124f fork of the '
       '10s-544p contract (was 243)\n'
       'LATENT_W, LATENT_H, LATENT_T = 60, 34, 37  # 124f fork (was 72)\n'
       'VIDEO_CHANNELS, AUDIO_CHANNELS, AUDIO_LENGTH = 24, 32, 207  # 124f fork (was 405)')
new = ('# tier geometry is caller-bound (same lesson as the adapter/shift pins):\n'
       '# 544p default = 960x544 / latent 60x34 (proven lane contract); the 768 tier\n'
       '# exports H3_I2V_WIDTH=1344 H3_I2V_HEIGHT=768 (latent 84x48 per judgment lane\n'
       '# lane-ref2v-512; grid = W//16, H//16 holds for both tiers)\n'
       'import os\n'
       'WIDTH = int(os.environ.get("H3_I2V_WIDTH", "960"))\n'
       'HEIGHT = int(os.environ.get("H3_I2V_HEIGHT", "544"))\n'
       'FRAMES, FPS = 124, 24  # 124f fork of the 10s-544p contract (was 243)\n'
       'LATENT_W, LATENT_H, LATENT_T = WIDTH // 16, HEIGHT // 16, 37  # 124f fork (was 72)\n'
       'VIDEO_CHANNELS, AUDIO_CHANNELS, AUDIO_LENGTH = 24, 32, 207  # 124f fork (was 405)')
assert s.count(old) == 1, "contract geometry block: %d" % s.count(old)
s = s.replace(old, new)
old2 = 'SEED_SEMANTICS = "independent encoder-v3 PhiloxRNG seed-42 draw for 960x544"'
new2 = ('SEED_SEMANTICS = ("independent encoder-v3 PhiloxRNG seed-42 draw "\n'
        '                   "for %dx%d" % (WIDTH, HEIGHT))')
assert s.count(old2) == 1, "seed semantics: %d" % s.count(old2)
s = s.replace(old2, new2)
p.write_text(s)
print("CONTRACT_PATCHED")

# ---- 2) resident probe literals -> contract-module derived ----
p2 = FORK / "i2v_native1344_probe_4step124f_resident.py"
s2 = p2.read_text()

anchor = "from i2v_contract_prod124f import (validate_i2v_bundle, load_reference_index,"
assert s2.count(anchor) == 1, "import anchor: %d" % s2.count(anchor)
s2 = s2.replace(anchor, "import i2v_contract_prod124f  # tier geometry source (20261102)\n" + anchor)

repl = [
    ('            int(sampler["frames"])) != (60, 34, 37, 960, 544, 124):',
     '            int(sampler["frames"])) != (i2v_contract_prod124f.LATENT_W, i2v_contract_prod124f.LATENT_H, i2v_contract_prod124f.LATENT_T, i2v_contract_prod124f.WIDTH, i2v_contract_prod124f.HEIGHT, i2v_contract_prod124f.FRAMES):'),
    ('    if sampler.get("seed_semantics") != "independent encoder-v3 PhiloxRNG seed-42 draw for 960x544":',
     '    if sampler.get("seed_semantics") != i2v_contract_prod124f.SEED_SEMANTICS:'),
    ('"seed_semantics": "independent encoder-v3 PhiloxRNG seed-42 draw for 960x544",',
     '"seed_semantics": i2v_contract_prod124f.SEED_SEMANTICS,'),
    ('"native_target_resolution": [960, 544],',
     '"native_target_resolution": [i2v_contract_prod124f.WIDTH, i2v_contract_prod124f.HEIGHT],'),
    ('"schema": "h3-seed42-native960x544x124f-4step-resident-i2v-v1"',
     '"schema": "h3-seed42-native%dx%dx124f-4step-resident-i2v-v1" % (i2v_contract_prod124f.WIDTH, i2v_contract_prod124f.HEIGHT)'),
    ('"schema": "h3-seed42-native960x544x124f-4step-resident-sampler-v1"',
     '"schema": "h3-seed42-native%dx%dx124f-4step-resident-sampler-v1" % (i2v_contract_prod124f.WIDTH, i2v_contract_prod124f.HEIGHT)'),
]
for old_x, new_x in repl:
    assert s2.count(old_x) >= 1, "missing: %s" % old_x[:60]
    s2 = s2.replace(old_x, new_x)
p2.write_text(s2)
print("PROBE_PATCHED (%d literal sites)" % len(repl))
new_sha = hashlib.sha256(p2.read_bytes()).hexdigest()
print("NEW_PROBE_SHA256", new_sha)

# ---- 3) launcher pin refresh ----
p3 = FORK / "i2v_sampler_launcher_4step124f_resident.py"
s3 = p3.read_text()
cur = re.search(r'PROBE_SHA256 = "([0-9a-f]{64})"', s3).group(1)
s3 = s3.replace('PROBE_SHA256 = "%s"' % cur, 'PROBE_SHA256 = "%s"' % new_sha)
p3.write_text(s3)
print("LAUNCHER_PIN_UPDATED", cur[:12], "->", new_sha[:12])

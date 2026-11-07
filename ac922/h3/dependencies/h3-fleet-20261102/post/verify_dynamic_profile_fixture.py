#!/usr/bin/env python3
"""CPU-only contract fixture using the live canonical recipes and boot receipt."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import dynamic_handoff as handoff

recipes = json.loads(handoff.RECIPES_DEFAULT.read_text())


def fixture(profile_id, width, height, refs):
    profile = recipes[profile_id]
    base, lora = profile["base"], profile["lora"]
    nfe = 6 if profile_id.startswith("ref") else profile["default_steps"]
    sources = [{"source_sha256": f"{i + 1:064x}"} for i in range(refs)]
    return {
        "schema": f"h3-seed42-native{width}x{height}x124f-{nfe}step-resident-sampler-v1",
        "status": "REAL_4STEP_SAMPLER_FOUR_CALLS_COMPLETE_QUALITY_UNVERIFIED",
        "source": {"resolution": [width, height], "frames": 124, "fps": 24,
                   "seed": 42, "refiner_provenance": {"reference_sources": sources}},
        "generation_parameters": {
            "effective": {"profile": profile_id, "width": width, "height": height,
                          "frames": 124, "fps": 24, "steps": nfe,
                          "video_shift": profile["video_shift"],
                          "audio_shift": profile["audio_shift"], "cfg": profile["cfg"]},
            "base_model": {"path": base["path"], "sha256": base["sha256"]},
            "lora": {"path": lora["path"], "sha256": lora["sha256"]},
        },
        "weights": {"q4_base_path": base["path"],
                    "q4_base_expected_sha256": base["sha256"],
                    "adapter_path": lora["path"],
                    "adapter_file_sha256": lora["sha256"],
                    "adapter_scale": profile["lora_scale"]},
        "i2v": {"reference_count": refs},
        "schedule": {"model_calls": nfe},
        "execution": {"steps": [{"step": i, "all_layers_finite": True}
                                for i in range(1, nfe + 1)],
                      "previous_hidden_reused": False},
        "verification": {"gpu_execution": True, "step_states_finite": True,
                         "all_layers_per_step": True},
    }


guard = {"status": "PASS", "guard_fault": None, "returncode": 0}
cases = [
    ("ref544", 960, 544, 4),
    ("ref544", 544, 960, 1),
    ("ref768", 1344, 768, 4),
    ("ref768", 768, 1344, 1),
    ("ref768", 1024, 832, 4),
    ("ref768", 832, 1024, 1),
]
for profile_id, width, height, refs in cases:
    manifest = fixture(profile_id, width, height, refs)
    name, _, actual = handoff.profile_and_validate(manifest, guard, handoff.RECIPES_DEFAULT)
    assert name == profile_id and actual["width"] == width and actual["height"] == height

bad = fixture("ref768", 1344, 768, 4)
bad["weights"]["adapter_file_sha256"] = "0" * 64
try:
    handoff.profile_and_validate(bad, guard, handoff.RECIPES_DEFAULT)
except ValueError as exc:
    assert "LoRA path/file SHA" in str(exc)
else:
    raise AssertionError("wrong LoRA file SHA was accepted")

print(json.dumps({"status": "CPU_PROFILE_CONTRACT_PASS",
                  "recipes": sorted({c[0] for c in cases}),
                  "native_shapes": len(cases), "wrong_lora_sha_rejected": True,
                  "canonical_recipe_sha256": handoff.sha256(handoff.RECIPES_DEFAULT),
                  "gpu": "not used", "sampler": "fixture manifest, not a generated sample"},
                 indent=2))

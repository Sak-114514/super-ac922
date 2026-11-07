#!/usr/bin/env python3
"""Compare pinned Larry LoRA module shapes with the deployed H3 GGUF header."""
from __future__ import annotations

import argparse
import json

from gguf import GGUFReader
from safetensors import safe_open


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--lora", required=True)
    args = parser.parse_args()

    reader = GGUFReader(args.gguf)
    base_shapes = {
        tensor.name.removeprefix("model.diffusion_model."):
        tuple(reversed(tuple(int(dim) for dim in tensor.shape)))
        for tensor in reader.tensors
    }
    with safe_open(args.lora, framework="np", device="cpu") as model:
        keys = set(model.keys())
        modules = sorted({key.rsplit(".lora_", 1)[0] for key in keys if ".lora_" in key})
        records = []
        for module in modules:
            a_key = module + ".lora_A.weight"
            b_key = module + ".lora_B.weight"
            expected = module + ".weight"
            complete_pair = a_key in keys and b_key in keys
            a_shape = tuple(model.get_slice(a_key).get_shape()) if a_key in keys else None
            b_shape = tuple(model.get_slice(b_key).get_shape()) if b_key in keys else None
            base_shape = base_shapes.get(expected)
            matrix_match = bool(complete_pair and base_shape and len(base_shape) == 2
                                and a_shape and b_shape
                                and len(a_shape) == len(b_shape) == 2
                                and a_shape[0] == b_shape[1]
                                and a_shape[1] == base_shape[1]
                                and b_shape[0] == base_shape[0])
            # Pruned H3 collapses the 2688-dim time embedding to an 8-wide
            # adaln_t_table. Larry's pinned loader reinjects those 51 LoRA
            # residuals from its 2688-wide silu(time-embedding) grid at forward
            # time, so these pairs intentionally cannot be ordinary weight patches.
            curve_match = bool(
                complete_pair and module.endswith("adaln_proj.linear")
                and base_shape and len(base_shape) == 2 and a_shape and b_shape
                and len(a_shape) == len(b_shape) == 2
                and a_shape == (16, 2688)
                and b_shape[1] == a_shape[0]
                and b_shape[0] == base_shape[0]
                and base_shape[1] == 8
                and base_shapes.get("adaln_t_table")
                and base_shapes["adaln_t_table"][1] == 8
            )
            records.append({
                "module": module,
                "pair": complete_pair,
                "a_shape": a_shape,
                "b_shape": b_shape,
                "base_shape": base_shape,
                "base_patch_shape_compatible": matrix_match,
                "pruned_adaln_curve_reinjection_compatible": curve_match,
            })
    summary = {
        "gguf_tensors": len(reader.tensors),
        "lora_tensors": len(keys),
        "lora_modules": len(records),
        "complete_pairs": sum(row["pair"] for row in records),
        "base_modules_present": sum(row["base_shape"] is not None for row in records),
        "direct_base_patch_shapes": sum(row["base_patch_shape_compatible"] for row in records),
        "pruned_adaln_curve_shapes": sum(row["pruned_adaln_curve_reinjection_compatible"] for row in records),
        "unmatched": [row for row in records if not (
            row["base_patch_shape_compatible"] or row["pruned_adaln_curve_reinjection_compatible"]
        )],
    }
    print(json.dumps(summary, indent=2))
    return 0 if (summary["direct_base_patch_shapes"] + summary["pruned_adaln_curve_shapes"]
                 == len(records) and not summary["unmatched"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

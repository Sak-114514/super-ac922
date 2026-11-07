#!/usr/bin/env python3
"""CPU-only smoke for Larry factors against the native 50-layer arena contracts.

This imports no production/core module. It AST-extracts only three existing
read-only functions (validate_adapter_layer, expected_adapter_payload_bytes,
resident_adapter_view) into private namespaces with explicit rank/scale globals.
It loads only Larry transformer block 0's factor tensors from the real staged
safetensors file (header validation, no full-file SHA, no full model), validates
the native projection contract, packs that adapter into a small CPU BF16 arena,
and compares every packed factor byte/shape/module/scale.

CUDA is masked before torch import. No model, GEMM, CUDA context, or GPU is used.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
LANE_FORK = HERE.parent / "sampling" / "lane-fork"
CORE_DEFAULT = Path(
    "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime/"
    "diagnostics/h3-8step-50layer-v1/h3_8step_50layer.py"
)
ASSET_DEFAULT = Path(
    "/home/debian/research/h3-fleet-20261102/larry-assets/"
    "minimax_h3_turbo_v4_step600_ema.safetensors"
)


def extract_native_helpers(core_path: Path, *, rank: int, scale: float, torch, np):
    """Exec only the three named function AST nodes; never import core module."""
    tree = ast.parse(Path(core_path).read_text(encoding="utf-8"), filename=str(core_path))
    wanted = {"validate_adapter_layer", "expected_adapter_payload_bytes",
              "resident_adapter_view", "torch_finite"}
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in wanted]
    found = {node.name for node in nodes}
    if found != wanted:
        raise RuntimeError(f"native helper source functions missing: {sorted(wanted - found)}")
    namespace: dict[str, Any] = {
        "Any": Any,
        "np": np,
        "SimpleNamespace": SimpleNamespace,
        "torch": torch,
        "RANK": int(rank),
        "EFFECTIVE_SCALE": float(scale),
        "HIDDEN": 5376,
        "INNER": 7168,
        "FFN": 14336,
        "LAYERS": 50,
        "ALPHA": 8,
    }
    isolated = ast.Module(body=nodes, type_ignores=[])
    exec(compile(isolated, str(core_path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in wanted})


def block0_static_source_bytes(folding_module) -> int:
    """Count actual source BF16 tensor payload for block0's four static pairs."""
    specs = folding_module.expected_tensor_shapes()
    prefix = "blocks.0."
    total = 0
    for key, shape in specs.items():
        if key.startswith(prefix) and ".adaln_proj." not in key:
            total += 2 * __import__("math").prod(shape)
    return total


def run(core_path: Path, asset_path: Path) -> dict[str, Any]:
    if str(LANE_FORK) not in sys.path:
        sys.path.insert(0, str(LANE_FORK))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import numpy as np
    import torch
    import folding

    torch.set_num_threads(2)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized before CPU compatibility smoke")
    loader = folding.LarryV4600Loader(asset_path, verify_sha=False)
    adapter = loader.load_transformer_block(0, device="cpu")

    legacy = extract_native_helpers(core_path, rank=128, scale=0.0625,
                                    torch=torch, np=np)
    new_globals = extract_native_helpers(core_path, rank=64, scale=1.0,
                                         torch=torch, np=np)

    # Prove the old 8-step assumptions reject the real rank-64/scale-1 object.
    try:
        legacy.validate_adapter_layer(folding, adapter, 0)
    except ValueError as exc:
        legacy_rejected = str(exc)
    else:
        raise AssertionError("legacy rank128/effective-scale1/16 validator accepted Larry")
    block_factor_bytes = new_globals.validate_adapter_layer(folding, adapter, 0)

    # The legacy expected arena calculator now runs with private Larry globals.
    # It counts q/k/v down factors three times because the old native resident
    # packer stores each projection's A into its linear arena in sequence.
    native_50layer_arena_bytes = new_globals.expected_adapter_payload_bytes(folding)
    compat_elements = sum(
        int(getattr(adapter, name).down.numel()) + int(getattr(adapter, name).up.numel())
        for name in ("q", "k", "v", "out", "fc1", "fc2")
    )
    compat_block_bytes = compat_elements * 2
    if block_factor_bytes != compat_block_bytes:
        raise AssertionError("native validator byte count differs from block factor payload")
    if native_50layer_arena_bytes != compat_block_bytes * 50:
        raise AssertionError("native expected 50-layer arena byte count mismatch")

    # Exercise the actual resident arena pack helper on one block only.
    storage = torch.empty(compat_elements, dtype=torch.uint16, device="cpu")
    resident, end = new_globals.resident_adapter_view(adapter, storage, 0)
    if end != compat_elements:
        raise AssertionError(f"resident arena offset mismatch: {end} != {compat_elements}")
    fields = ("q", "k", "v", "out", "fc1", "fc2")
    factor_manifest = {}
    for name in fields:
        source = getattr(adapter, name)
        packed = getattr(resident, name)
        if source.module != packed.module:
            raise AssertionError(f"module metadata changed for {name}")
        if source.effective_scale != 1.0 or packed.effective_scale != 1.0:
            raise AssertionError(f"Larry scale changed for {name}")
        if source.rank != 64 or source.down.dtype != torch.bfloat16 or source.up.dtype != torch.bfloat16:
            raise AssertionError(f"Larry source factor metadata wrong for {name}")
        for side in ("down", "up"):
            src = getattr(source, side)
            dst = getattr(packed, side)
            if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
                raise AssertionError(f"resident {name}.{side} metadata changed")
            if not torch.equal(src, dst):
                raise AssertionError(f"resident {name}.{side} BF16 bits differ")
        factor_manifest[name] = {
            "module": source.module,
            "rank": source.rank,
            "effective_scale": source.effective_scale,
            "down_shape": list(source.down.shape),
            "up_shape": list(source.up.shape),
            "down_up_bytes": (source.down.numel() + source.up.numel()) * 2,
            "down_up_bit_exact": True,
        }

    # The actual Larry qkv loader owns one A tensor; the legacy six-projection
    # resident pack duplicates that A in the q, k, and v slots.
    shared_source_a = adapter.q.down.data_ptr() == adapter.k.down.data_ptr() == adapter.v.down.data_ptr()
    packed_qkv_a_aliases = resident.q.down.data_ptr() == resident.k.down.data_ptr() == resident.v.down.data_ptr()
    if not shared_source_a or packed_qkv_a_aliases:
        raise AssertionError("expected source QKV A sharing and legacy arena A duplication")
    qkv_a_bytes_per_block = adapter.q.down.numel() * 2
    alias_extra_per_block = 2 * qkv_a_bytes_per_block
    alias_extra_50 = alias_extra_per_block * 50
    raw_block_bytes = block0_static_source_bytes(folding)
    if compat_block_bytes - raw_block_bytes != alias_extra_per_block:
        raise AssertionError("QKV split-A arena overhead does not match source payload delta")

    # Refiner static inventory is distinct and uses the real token_refiner.blocks.N keys.
    expected = folding.expected_tensor_shapes()
    refiner_keys = [key for key in expected if key.startswith("token_refiner.blocks.")
                    and ".adaln_proj." not in key]
    if len(refiner_keys) != 2 * 4 * 2:
        raise AssertionError(f"refiner static factor count mismatch: {len(refiner_keys)}")
    if folding.refiner_prefix(0) != "token_refiner.blocks.0":
        raise AssertionError("unexpected Larry refiner source namespace")

    if torch.cuda.is_initialized():
        raise AssertionError("CPU native compatibility smoke initialized CUDA")
    return {
        "status": "LARRY_NATIVE_COMPAT_CPU_PASS",
        "gpu_used": False,
        "cuda_initialized": False,
        "asset": str(asset_path),
        "header_validated": True,
        "full_asset_sha_computed": False,
        "asset_bytes": loader.path.stat().st_size,
        "asset_expected_sha256": folding.EXPECTED_SHA256,
        "factor_tensor_count": folding.EXPECTED_TENSORS,
        "factor_pair_count": folding.EXPECTED_PAIRS,
        "static_module_count": loader.static_module_count,
        "refiner_static_module_count": loader.refiner_static_module_count,
        "dynamic_adaln_module_count": loader.adaln_module_count,
        "old_native_rank128_scale0_0625_validator": "REJECTED: " + legacy_rejected,
        "private_larry_rank64_scale1_validator": "PASS",
        "block0_factor_bytes": int(block_factor_bytes),
        "block0_raw_fused_static_bytes": int(raw_block_bytes),
        "block0_legacy_resident_arena_bytes": int(compat_block_bytes),
        "native_expected_50layer_arena_bytes": int(native_50layer_arena_bytes),
        "qkv_a_shared_in_source_loader": shared_source_a,
        "qkv_a_duplicated_by_existing_resident_adapter_view": not packed_qkv_a_aliases,
        "qkv_a_alias_extra_bytes_per_block": int(alias_extra_per_block),
        "qkv_a_alias_extra_bytes_50_layers": int(alias_extra_50),
        "qkv_a_alias_extra_decimal_mb_50_layers": alias_extra_50 / 1_000_000,
        "factor_manifest": factor_manifest,
        "refiner_static_factor_tensors": len(refiner_keys),
        "adaln_factors_packed_here": False,
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=CORE_DEFAULT)
    parser.add_argument("--asset", type=Path, default=ASSET_DEFAULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.core.is_file() or not args.asset.is_file():
        parser.error("native core source and staged Larry asset are required")
    result = run(args.core, args.asset)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU-only ownership checks for the FastH3 Dense4 runtime consumer split."""
from __future__ import annotations

import re
from typing import Mapping, Sequence

GLOBAL_TARGETS = frozenset({
    "proj_in.weight", "proj_in.bias", "audio_proj_in.weight", "audio_proj_in.bias",
    "proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias",
    "norm_out.norm.weight",
})
MAIN_BRANCHES = frozenset({
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "ff.net.0.proj", "ff.net.2",
})


def classify_fast4_delta_owners(target_by_source: Mapping[str, str]) -> dict[str, set[str]]:
    """Partition all 85 published exact deltas across runtime/refiner/prep."""
    if len(target_by_source) != 85:
        raise ValueError(f"FastH3 adapter must expose 85 exact dense deltas, got {len(target_by_source)}")
    source_by_target: dict[str, str] = {}
    for source, target in target_by_source.items():
        if target in source_by_target:
            raise ValueError(f"two FastH3 exact deltas target {target}")
        source_by_target[target] = source
    norm_targets: set[str] = set()
    for target in target_by_source.values():
        match = re.fullmatch(r"transformer_blocks\.(\d+)\.(norm[12])\.weight", target)
        if match:
            norm_targets.add(target)
    if len(norm_targets) != 18:
        raise ValueError(f"Fast4 main runtime requires 18 norm1/norm2 diffs, got {len(norm_targets)}")
    if not GLOBAL_TARGETS.issubset(source_by_target):
        raise ValueError(f"Fast4 main runtime lacks global/output diffs: {sorted(GLOBAL_TARGETS - set(source_by_target))}")
    main_targets = norm_targets | set(GLOBAL_TARGETS)
    refiner_targets = {"context_embedder.weight", "context_embedder.bias"}
    if not refiner_targets.issubset(source_by_target):
        raise ValueError("Fast4 TokenRefiner context projection lacks exact weight/bias diffs")
    main_sources = {source_by_target[target] for target in main_targets}
    refiner_sources = {source_by_target[target] for target in refiner_targets}
    prepared_sources = set(target_by_source) - main_sources - refiner_sources
    if len(main_sources) != 27 or len(refiner_sources) != 2 or len(prepared_sources) != 56:
        raise ValueError("Fast4 exact dense-delta ownership counts must be 27 main + 2 refiner + 56 prepared")
    unrelated = [target_by_source[key] for key in prepared_sources
                 if not any(tag in target_by_source[key]
                            for tag in ("adaln", "time_embedder", "timestep", "norm_out.linear"))]
    if unrelated:
        raise ValueError(f"prepared AdaLN/time ledger contains unrelated targets: {unrelated[:4]}")
    if main_sources | refiner_sources | prepared_sources != set(target_by_source):
        raise AssertionError("Fast4 exact-delta partition is incomplete")
    return {"main": main_sources, "refiner": refiner_sources, "prepared": prepared_sources}


def partition_fast4_factor_sources(
    factor_index: Mapping[tuple[str, str, str], Sequence[str]],
) -> dict[str, set[str]]:
    """Partition all 724 A/B tensor keys by their actual FastVideo module identity."""
    main: set[str] = set()
    prepared: set[str] = set()
    refiner: set[str] = set()
    for (family, _index, module), pair in factor_index.items():
        if len(pair) != 2:
            raise ValueError(f"Fast4 factor pair must contain A/B keys: {(family, module)}")
        if family == "transformer" and module in MAIN_BRANCHES:
            main.update(pair)
        elif family == "transformer" and module == "adaln_proj.linear":
            prepared.update(pair)
        elif family == "token_refiner":
            refiner.update(pair)
        else:
            raise ValueError(f"Fast4 adapter factor has no runtime owner: {(family, module)}")
    if (len(main), len(refiner), len(prepared)) != (600, 24, 100):
        raise ValueError(f"Fast4 factor ownership must be 600 main + 24 refiner + 100 AdaLN, got {len(main)}/{len(refiner)}/{len(prepared)}")
    if main & refiner or main & prepared or refiner & prepared or len(main | refiner | prepared) != 724:
        raise ValueError("Fast4 factor ownership overlaps or omits a tensor")
    return {"main": main, "refiner": refiner, "prepared": prepared}


def fast4_main_adapter_bytes() -> int:
    """BF16 bytes for the six 64-rank main branches across 50 blocks."""
    widths = ((5376, 7168), (5376, 7168), (5376, 7168),
              (7168, 5376), (5376, 28672), (14336, 5376))
    return 50 * 64 * sum(input_width + output_width for input_width, output_width in widths) * 2



def validate_four_reference_latent_order(refs):
    """The frozen IMAGE latent index is zero-based; user role IDs are separate."""
    order=[int(item.get('order',index)) for index,item in enumerate(refs)]
    if len(refs)!=4 or order!=[0,1,2,3]:
        raise ValueError(f'Fast4 requires four unchanged zero-based reference latents: {order}')
    return order


def bind_runtime_consumption_ledgers(source, refiner_provenance):
    """Publish the already-validated cross-stage ledger at its runtime owner."""
    for key in ('dense_delta_consumers','factor_consumers'):
        value=refiner_provenance.get(key)
        if not isinstance(value,dict):
            raise ValueError('missing verified Fast4 consumption ledger: '+key)
        source[key]=value
    return source

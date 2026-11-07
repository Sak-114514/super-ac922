# Larry v4-600 static LoRA fold mapping

Phase 1 only prepares the pinned BF16 factors and a native-fold-compatible block object. It does not change the sampler, resident daemon, production profile, or Comfy path. The loader's header contract is the staged publisher file from `larry-assets/ASSET_RECEIPT.json`: 779,849,816 bytes, SHA-256 `5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3`, 518 BF16 factor tensors / 259 pairs, exact metadata `application=W_eff = W + lora_B @ lora_A` and `base_model=MiniMax-H3`. `RANK=64`, `MODULES`, and `expected_shapes(branch)` provide the native adapter compatibility surface; returned block projections follow the existing `TransformerAdapter(index, q, k, v, out, fc1, fc2)` field layout.

## Static consumer map

| Native matrix | Larry factor prefix | A / `down` | B / `up` | Mapping |
|---|---|---:|---:|---|
| main `blocks.i.attn.qkv_proj` | `blocks.i.attn.qkv_proj` | `[64,5376]` | `[21504,64]` | Split B into contiguous 7168-row q/k/v views; share the same A view |
| main `blocks.i.attn.out_proj` | `blocks.i.attn.out_proj` | `[64,7168]` | `[5376,64]` | Direct out projection |
| main `blocks.i.mlp.fc1` | `blocks.i.mlp.fc1` | `[64,5376]` | `[28672,64]` | Direct fc1 |
| main `blocks.i.mlp.fc2` | `blocks.i.mlp.fc2` | `[64,14336]` | `[5376,64]` | Direct fc2 |
| refiner `token_refiner.blocks.i.attn.qkv_proj` | `token_refiner.blocks.i.attn.qkv_proj` | `[64,5376]` | `[21504,64]` | Same fused q/k/v split |
| refiner `token_refiner.blocks.i.attn.out_proj` | `token_refiner.blocks.i.attn.out_proj` | `[64,7168]` | `[5376,64]` | Direct out projection |
| refiner `token_refiner.blocks.i.mlp.fc1` | `token_refiner.blocks.i.mlp.fc1` | `[64,5376]` | `[28672,64]` | Direct fc1 |
| refiner `token_refiner.blocks.i.mlp.fc2` | `token_refiner.blocks.i.mlp.fc2` | `[64,14336]` | `[5376,64]` | Direct fc2 |

There are 50 main blocks and 2 refiner blocks, four static source modules per block: 208 static modules / 416 factor tensors. `token_refiner.blocks.i` is the Larry/GGUF namespace; do not use the older ref2v loader's `token_refiner.refiner_blocks.i` key format.

The H3 qcache consumer confirms contiguous Q, K, V output order: it splits fused QKV with `qkv_base.split(inner_size, dim=-1)`, where `inner_size=7168`. Therefore a single Larry fused B factor can be represented to the legacy fold consumer as three B row views plus one shared A factor. No B factor copy is needed.

## Scale and FP16 fold operation

The author checkpoint metadata describes `W_eff = lora_B @ lora_A`; the pinned asset receipt records alpha=rank, so the effective Larry strength is exactly **1.0**. It has no `1/16` multiplier, and the fold must not divide by rank 64 or apply alpha/rank again. The old ref2v eight-step loader uses effective scale `1/16` and is a different LoRA contract.

For each Q4 miss, reuse the existing native insertion point: direct Q4_K→FP16 decode, fold into that FP16 buffer, then place the result in the step-local weight cache and run the existing FP16-input GEMM / F32 output. The cache clears after each Euler step, so this is one fold per matrix cache entry per step, subject to eviction. `folding.fold_dense16_projection` delegates to `lora_fold_core.apply_fold_to_dense16`, retaining the native round sequence: F32 `B @ A`, multiply by strength 1.0, convert the delta to FP16, then add into the FP16 base.

A row-view fold takes `row_start` relative to that projection's B factor and slices the same row interval before calling the native fold engine. For fused QKV, old branch mapping uses local q/k/v row ranges (0–7168, 7168–14336, 14336–21504); it must not apply a whole QKV update three times.

## Dynamic AdaLN excluded from static fold

The remaining 51 factor pairs are rank-16 dynamic AdaLN: 50 `blocks.i.adaln_proj.linear` plus `final_layer.adaln_proj.linear`. Main-block factors are A `[16,2688]`, B `[96768,16]`; final B is `[10752,16]`. The pruned Q4 base stores its AdaLN curve form at an 8-column width, so these 2688-input LoRA deltas cannot be added directly to the pruned static weight. `LarryV4600Loader` exposes them separately through `load_adaln_block`, `load_final_adaln`, and `iter_adaln`; the separate dynamic grid/curve reinjection path must own their application.

The existing resident intercept sets the entire `pdmd2_lora` argument to `None` after binding it to the old fold adapter. That suppresses every runtime LoRA branch, including AdaLN. A Larry consumer must only bypass the four static matrix operators after their decoded weights are folded, while preserving the separately validated AdaLN update. Do not route the Larry static adapter itself back through the per-chunk PDMD2 calls after folding, or the static LoRA would be added twice.

## Integration points and gates

1. Native main DiT: adapt the current resident profile loader to select the pinned Larry asset and create one `LarryV4600Loader` for each sampler worker. Bind the current block adapter by `active_call.layer` and pass its q/k/v/out/fc1/fc2 views to the existing fold interface at the Q4 decode/cache miss.
2. Refiner: the prompt refiner has a separate Q4 `q4_linear` callback in `conditioning/vendor/ref2va_token_refiner_probe.py`; its eight static refiner modules require their own cached-fold hook and keyed `token_refiner.blocks.i` factors.
3. AdaLN: integrate only via the independently owned dynamic grid/curve path; preserve strength 1.0 and the author's exact key namespace.
4. Step gate: use an explicit Larry profile with NFE fixed to 6. The resident schedule supports per-request NFE through `build_four_step_contexts(nfe)` / `run_resident_h3_fourstep(..., nfe=nfe)` despite the historic helper name; production profile default and manifest must say 6.
5. Before GPU: CPU tests must cover exact inventory count/shapes, adapter interface attributes, fused QKV views and shared A, full and partial row folding, refiner key mapping, exact scale 1.0, AdaLN exclusion, and bitwise equality to `lora_fold_core.apply_fold_to_dense16`. No asset payload or full model load is needed for these tests.

No production files are modified by this phase.

## CPU native-compatibility smoke

`native_compat_cpu.py` extracts only `validate_adapter_layer`, `expected_adapter_payload_bytes`, `resident_adapter_view`, and `torch_finite` from the pinned native source into a private namespace; it does not import that core module or initialize CUDA. It reads the real Larry header and only the eight block-0 static factors (about 13 MB with the legacy q/k/v view representation), then compares every packed BF16 factor's bytes, shape, module label, and effective scale.

The original native validator rejects Larry as expected when given its unchanged globals (`RANK=128`, `EFFECTIVE_SCALE=0.0625`). The same validator accepts the same real adapter when its private globals are explicitly set to Larry's `RANK=64`, `EFFECTIVE_SCALE=1.0`. The unmodified `expected_adapter_payload_bytes` function then reports 665,190,400 bytes for its 50-layer main-stack arena.

The source Larry loader aliases one QKV A tensor across q/k/v. The old `resident_adapter_view` copies each projection's A independently, adding exactly 1,376,256 bytes per transformer block, or **68,812,800 bytes (68.8128 decimal MB; 65.63 MiB) across 50 layers**. This is a packing overhead, not extra information in the source checkpoint. If resident memory pressure justifies a later change, an alias-aware arena packer could store that QKV A once and make q/k/v views reference the shared range; any such change needs its own consumer contract and tests. Phase 1 leaves the existing packer untouched.

Most recent CPU smoke result: `LARRY_NATIVE_COMPAT_CPU_PASS`; block-0 legacy-layout factor payload 13,303,808 B, raw fused source factor payload 11,927,552 B, 208 static modules and 51 separate dynamic AdaLN modules in the full checkpoint. Header validation confirmed 779,849,816 B, data offset 57,432 B, payload 779,792,384 B, 518 BF16 factor tensors / 259 pairs and exact pinned metadata. The run used `verify_sha=False` for the full payload by design; the SHA is independently pinned in the local asset receipt. No full model, matrix GEMM, or GPU was used.

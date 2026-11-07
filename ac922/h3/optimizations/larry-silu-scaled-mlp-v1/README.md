# Larry SwiGLU scale MLP overlay (staged)

This release is a small opt-in overlay for the existing chunked MLP. It carries
the current integrated `h3_mlp_chunk.py` copy, the SiLU/scale operator loader,
its CUDA source, tests, and the host-built SM70 extension.
It does not copy the attention cache, trial bundle, FP16 projection helper, or
projection cubin.

The component comparison reported by the lead was a guarded GPU4 MLP-only
replay: baseline 288.078186 ms, candidate 281.303238 ms, all four candidate
samples faster, 965 MB FP32 MLP output with zero bit differences, SHA prefix
`12f2880b`, guard PASS. The receipt path reported by the lead is
`trials/h3-silu-scaled-20261107/integration-runs/runs/h3-qk-lifetime-20261107T063045/qk-layer.json`;
that server receipt has not been copied into this local release. This is
component qualification for the Ref768 fixture, not qualification of full
sampling, generated video, or other profiles.

The production hook lives behind an optional nested `silu_scaled_mlp` policy.
Missing or disabled policy means the existing MLP helper remains in use. The
default nested value is:

```json
{"silu_scaled_mlp": {"enabled": false}}
```

The hook permits the four Larry recipes sharing the verified operator ABI, under route B with folded LoRA, the combined variant
with FP16 scale-store and FP32 writeback callbacks, no per-call runtime LoRA or
PDMD2 adapter, and contiguous CUDA FP32 hidden tensors shaped `[positive_tokens,
5376]` with 1024-token chunks. The kernel operates on each FC1 chunk's fixed
`[M, 28672]` shape, including the partial final chunk; total sequence length
does not have to match the qualification fixture. In-place inference follows
the integrated helper's existing no-grad contract. Ineligible calls temporarily
restore and invoke the original trial MLP entry, then reinstall the candidate
entry in `finally`. Source contracts agree across Ref544/Ref768/T2V544/T2V768. Actual device timing and complete-block bitwise evidence come from Ref768; the other recipes use the same per-call guards and retain baseline fallback.

## Native binary and release status

The host-built binary is `_h3_silu_scale_fp16_sm70_candidate.cpython-311-powerpc64le-linux-gnu.so`
with SHA-256 `f5606d515e8925b0eef30a3ff7d648616315b4b1ab6f9a5d7929b1df9aef3a91`.
`MANIFEST.json` pins it and marks the package ready for guarded overlay
validation. The production `larry_fastpath.json` remains without a
`silu_scaled_mlp` opt-in; this package is not enabled by this preparation.
Full sampler, service, and video qualification remain pending.

## CPU regression

Run from `research/h3-service`:

```sh
PYTHONPATH=.:service python3 -B -m unittest discover \
  -s optimizations/larry-silu-scaled-mlp-v1/tests -v
```

The tests cover default-off policy behavior, the Ref768 folded-LoRA gate,
runtime-LoRA/PDMD2 bypass through the original helper, several positive token
counts, the in-place inference route, counter bridging, restoration on errors,
and the operator input/output ABI using CPU mocks.

## Rollback

No policy is enabled by this preparation. If a future rollout enables the
nested policy, disable it by setting `config/larry_fastpath.json`'s
`silu_scaled_mlp.enabled` to `false` or removing that nested object. The next
job then skips the overlay; the existing `projection_fp16` setting is left
alone. To revert the code, remove the additive `silu_scaled_mlp` hook from
`service/worker_runtime/profile_fastpath.py` and remove this release directory.
The context manager restores both the live MLP wrapper and the bundle's
`trial_mlp` function in `finally`, including on exceptions.

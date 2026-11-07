# Default-off pair2 wiring candidate

This directory is an isolated adapter proposal. Production files are not
modified and do not import it. `apply_pair2_or_fallback()` defaults to
`enabled=False`, which immediately calls the caller-supplied unchanged
production decoder/fold callback without importing torch, loading the pair2
library, or computing a LoRA GEMM.

When explicitly enabled by a future, separately reviewed caller, the adapter
checks Q4_K shape/row span/stride/alignment, factor geometry and device,
output row view, TF32 policy, SM70, stream identity, and the 65,535-row grid
limit before loading the candidate or launching a kernel. Unsupported
conditions and a missing/untrusted library call the original fallback before
any pair2 launch. Once a pair2 invocation is attempted, every exception or
nonzero CUDA status propagates; it never calls the baseline after a partial
launch.

The pair2 path retains the caller-selected production `tile_rows` and
strength. It runs `torch.mm(up_tile.float(), down.float())` once per tile,
then launches pair2 for that tile. Call it for one LoRA projection segment;
QKV must continue to use the caller's existing branch-segment boundaries.
Passing the same torch stream used by `torch.mm` is required. Odd FP16 output
row strides are accepted because the kernel has a scalar-store fallback; Q4
rows must remain 16-bit aligned.

No production or GPU changes are part of this candidate. Run the mock tests
with:

```sh
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s experiments/pair2_half2/wiring/tests -v
```

The guarded task 005 component ABBA measured the actual FC1 1638+3 fixture at
`0.644080 ms` production median and `0.448608 ms` pair2 median. This is one
weight-fold component measurement; it does not predict whole-video latency.
Task 006 is prepared as a second independent ABBA batch using the same 005
controller and a separate task/result path; it later passed bitwise validation
with its own retained outputs and queue receipt. Both results remain limited
to the FC1 fold component.

## Decode source and license provenance

- The candidate's local scalar Q4_K decode source is
  `include/q4k_decode.h` (SHA256 is recorded in the wiring manifest). It is
  byte-identical to
  `research/20261028/h3-three-gpu-replica/diagnostics/h3-q4k-direct-f16-20261030/include/q4k_decode.h`
  (SHA256 `7ad2fc55daa6385fec8e9d25b64ba1aeda4f8dd19fabe1d99dc0b9aedf0e29e9`).
  That reference directory's README attribution identifies this helper as an
  adaptation of the GGML-author Q4_K helper and points to its MIT notice. The
  exact `LICENSE.ggml` file (SHA256
  `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`) is
  included beside this adapter. The pair2 helper is local at
  `experiments/pair2_half2/include/q4k_pair_decode.h` and builds on that
  scalar helper; keep the notice when packaging this candidate.
- The independent CPU oracle used by the Q4 tests is the local
  `lightx2v_ggml_tensor_reference.py` at
  `/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/`, including
  `dequantize_blocks_Q4_K`. No license file or license header was found in
  that local reference directory; its license is **unknown**.
- The installed `gguf` Python package is version 0.19.0 and has a local MIT
  license file at
  `/home/debian/ac922-vllm/venv/lib/python3.11/site-packages/gguf-0.19.0.dist-info/licenses/LICENSE`.
  This package license is recorded as the package's provenance only; it is
  not assumed to cover the other local reference/header/binary files.
- The production direct decoder is available as
  `/home/debian/research/h3-fleet-20261102/sampling/lane-fork/lib/libh3_q4k_direct_f16_sm70.so`
  with SHA256 `37c57b650864da185457a063cf3b6d4b096d36d0a6db7f9cc025289db9a5ddac`.
  A source definition for `h3_q4k_direct_to_f16_async` was not found in the
  searched local research C/CUDA headers and sources. The equal binary hash
  identifies the files as identical, but there is no build receipt in this
  trial proving the production library was built from the byte-identical
  helper above; production decoder source/relationship and license are
  **unknown** in this checkout.

## Rollback

This candidate is contained in `experiments/pair2_half2/wiring/` and has no
production imports. Rollback is to remove that directory and its manifest and
test log `evidence/q4-pair2-wiring-cpu-mock-006.log`. There is no production
route to revert and no queue registration is created by the CPU tests.

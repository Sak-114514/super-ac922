# Optional GGUF mmap retention probe

This is a prepared, uninstalled experiment for the private ComfyUI-GGUF patcher.
The opt-in `H3_LARRY_KEEP_GGUF_MMAP=1` skips only `GGUFModelPatcher.load`'s
post-load `module.to(load_device).to(offload_device)` mmap-release roundtrip.
Tensor loading, patching, unpatching, dequantization, and the default path remain
unchanged. The new flag is private and defaults to off.

`apply_mmap_patch.py --check` verifies the reviewed pre-change SHA-256 and prints
the expected result hash without writing. `apply_mmap_patch.py --apply` first
backs up `nodes.py` into this folder's `backups/`, then atomically applies the
exact byte replacements. The script is staged on the server for review; it has
not been run with `--apply`.

## CPU checks

With the private venv on AC922:

```sh
cd /home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI
../venv/bin/python /home/debian/research/h3-fleet-20261102/larry-memory/mmap-retain/tests/test_mmap_policy.py
../venv/bin/python /home/debian/research/h3-fleet-20261102/larry-memory/mmap-retain/mmap_fixture.py
```

The policy regression proves that an unset flag follows the old release branch,
only the exact value `1` skips it, and no other patcher method or mmap bookkeeping
changes. The CPU fixture opens the real Q4_K GGUF with `GGUFReader`, checks the
target tensor's file-mapped backing, shape, quantization metadata, clone/to
metadata behavior, and backing lifetime after dropping the reader. It does not
import ComfyUI model-management modules or call CUDA.

## Parent-run GPU 3 fixture

The guarded fixture compares the actual target mmap tensor with the stock
`to(cuda).to(cpu)` result, including raw quantized bytes and GGML metadata. It
then calls the private `GGMLOps.Linear` twice per path on one identical FP16
input and requires every output to be finite and bit-exact. It requires exactly
one visible GPU, `CUDA_VISIBLE_DEVICES=3`, an explicit opt-in, and at least
1536 MiB initially free:

```sh
cd /home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI
CUDA_VISIBLE_DEVICES=3 H3_LARRY_MMAP_GPU_TEST=1 \
  ../venv/bin/python /home/debian/research/h3-fleet-20261102/larry-memory/mmap-retain/mmap_fixture.py --gpu
```

Do not run the GPU mode while the parent GPU 1 video job is active. The fixture
is prepared only; no GPU work has been started from this folder.

## Limits and risks

Skipping this roundtrip avoids its explicit CPU replacement copies for the
modules selected by the existing low-VRAM scan. It does not prevent later
ComfyUI offload, pinning, patch, or model-movement paths from creating CPU
copies; it also does not guarantee lower end-to-end time or peak DDR use. The
retained tensors keep the GGUF mapping reachable and can increase mapped-page
pressure. The CPU lifetime check proves only the tested tensor/reference path,
not every ComfyUI unload/reload lifecycle. The GPU fixture proves only one
isolated Linear layer, not model loading, a multi-instance request, or video
performance. Parent review and a guarded GPU run are required before adoption.

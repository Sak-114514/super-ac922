# Process-local host heap trim

`collect_and_trim()` runs `gc.collect()` and then glibc `malloc_trim(0)` in the
calling process. It has no Torch or CUDA imports. It cannot reclaim live CPU
weights; it does not ask Torch to empty its GPU allocator, unload a model, or
change system-wide file cache.

## Safe insertion point

The narrowest useful load-tail hook is the private
`ComfyUI-GGUF.GGUFModelPatcher.load()`: call the helper after
`super().load(...)` has returned, after Comfy's local `loading`, `offloaded`,
and `load_completely` lists have left scope, and after the wrapper has emptied
its temporary mmap module-reference map. The loaded model and its CPU offload
parameters remain owned by the live model. The root agent separately found
that `pin_weight_to_device()` performs the real mmap-to-CUDA-to-CPU copy before
the end-of-load block; skipping that copy under the existing private opt-in is
the operation that can avoid anonymous CPU duplicates. The heap-trim helper
can only return other already-freed allocator pages after that change.

Calling the encoder-only VAE loader before its local Safetensors `state` mapping
leaves scope would keep those references alive and miss much of the reclaim.
Prefer a call after the complete node method returns or at the GGUF load tail.
Never delete live model or VAE state tensors to force a lower RSS.

## CPU tests

```sh
python3 -m unittest discover -s research/h3-fleet-20261102/larry-memory/host-reclaim -p test_host_reclaim.py
```

The test checks that live Python data remains intact and that the helper works
when glibc `malloc_trim` is unavailable. Host RSS reduction is allocator- and
workload-dependent; a supported call can also report no returned pages.
`malloc_trim` does not clear Linux page cache or reclaim live offloaded weights;
the existing DDR accounting already counts clean file-backed pages as
reclaimable.

## Optional guarded GPU retention fixture

Parent execution only; this fixture was not run during the read-only audit. Use
the normal UUID/BDF, thermal, ECC, free-VRAM, DDR, and ownership guard and invoke
it only after the other GPU job has released that card:

```sh
H3_LARRY_HOST_RECLAIM_GPU_TEST=1 CUDA_VISIBLE_DEVICES=GPU-<UUID> \
  python3 gpu_retention_fixture.py --gpu-uuid GPU-<UUID> --out /path/new-result.json
```

It checks V100 identity, samples available DDR through the existing project
helper, and retains a 4 MiB CUDA tensor across host trim. It writes a new result
file exclusively and compares CUDA allocated/reserved bytes and tensor SHA
before and after. It is not a substitute for the outer GPU guard.

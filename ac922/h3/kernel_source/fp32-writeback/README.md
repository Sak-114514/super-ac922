# Isolated FP32 MLP writeback candidate

This directory contains a private CPU contract and an unbuilt SM70 kernel candidate. It is outside the service source tree. The production sampler and pinned source files were copied before candidate work. Their SHA-256 values are in `backup/original/SHA256.json`.

`h3_fp32_writeback` takes contiguous `[rows,width]` base and update arrays and one `[width]` gate for a single modulation span. It evaluates, with an explicit FP32 rounding point after every operator,

```text
restored = round_fp32(update * restore_scale)
gated   = round_fp32(restored * gate[column])
result  = round_fp32(base + gated)
```

The kernel reads the current base element before storing, so `destination == base` is supported. The launcher submits work to the caller-provided stream and returns its immediate CUDA launch status. It does not synchronize. Call once per contiguous video, audio, or text modulation span, using the exact gate values for that span.

The current MLP caller already receives its FC2 result after `_linear` applies the FP32 output rescale. To preserve that call path, pass `restore_scale=1.0f`. The `128.0f` option represents the same scale only when the caller deliberately supplies the pre-rescale FC2 output. Do not pass 128 to an already rescaled tensor.

The device helper uses `__fmul_rn` and `__fadd_rn`, with `--ftz=false` and `--fmad=false`. The host build uses separate volatile float operations, compiled with contraction and fast-math disabled. The test checks exact output bits against an independent host implementation, including signed zero, subnormals, finite extremes, overflow results, three adjacent spans, an in-place base output, 100,000 deterministic random inputs, and an FMA counterexample.

Run the CPU contract with `bash run_cpu_test.sh`. Building the shared library requires a compatible local CUDA toolkit and an explicit `H3_CUDA_ARCH=sm_70`. `bash build_sm70.sh` only compiles the isolated library. It does not install or load the library and does not run inference. The current Mac environment has no `nvcc`, so no CUDA object was produced.

# Exact SM70 norm2 + segmented AdaLN candidate

This is a private, disabled optimization package. It does not modify service files, profile fast paths, or counters. The candidate fuses the stable SM70 F32 RMSNorm reduction with the existing per-span norm2 AdaLN calculation for hidden width 5376.

## Runtime boundary

`temporarily_use_exact_norm(counted_norm_adaln, binary_path=..., expected_binary_sha256=...)` inspects the existing counter closure and only swaps the `sm70_norm_adaln` free-variable cell when all of these match:

- the closure has a callable cell named `sm70_norm_adaln`;
- that callable is the frozen production wrapper, SHA-256 `341f366aab688e35b5a35feafdfabcee37036d25d4033c3db7051d9282b4d097`;
- the private extension file exists and matches the supplied SHA.

It yields a `PatchStatus`. If a check fails, it yields `enabled=False` and leaves the original closure untouched. On exit it restores the exact original callable object. The wrapper keeps the existing counter outside the closure unchanged, so the production `calls`, `tokens`, and `f32_elements` accounting continues to run as it does today.

This closure swap is only safe while the existing worker serializes jobs. Do not use it across concurrent jobs or threads. It is not wired into service startup and is not enabled by this package alone.

## Computation contract

- Only contiguous CUDA F32 `[tokens,5376]` inputs use the candidate.
- All span metadata is validated before deciding whether to fall back. Gaps, overlaps, unknown row IDs, or incomplete coverage raise instead of being hidden by fallback.
- Other shapes, dtypes, or devices call the original frozen Python wrapper.
- Norm weight is converted to contiguous F32 as in the baseline. Per-span modulation scale and shift are converted with `.float()` as in the baseline.
- Candidate receives `dispatch_rows=x.shape[0]` for every span, preserving the full input's 256/1024-thread dispatch even for short spans.
- One span returns its kernel output directly. Multiple spans call one candidate kernel per span and concatenate in order.
- norm2 scale/shift slots are provided by the caller; this wrapper does not change the existing slot contract.

## Source and build

`src/` contains copied CUDA, binding, and `cub_helpers.h` sources. Build the `sm_70` extension with the target host's existing PyTorch/CUDA toolchain:

```sh
python setup.py build_ext --inplace
```

The package needs a pinned extension and build receipt under `artifacts/`; the main agent stages that binary. No CUDA build or GPU execution was run in this implementation task.

## CPU mocks

```sh
python -m unittest discover -s tests -v
```

The CPU tests cover span rejection, unsupported-shape fallback, exact closure restoration, baseline source pinning, and fail-closed behavior when the closure differs. They do not validate device arithmetic or performance.

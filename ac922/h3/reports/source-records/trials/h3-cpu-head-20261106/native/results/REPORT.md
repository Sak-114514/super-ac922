# POWER9 C++ CPU Head-Attention Benchmark

## Scope

This is an isolated CPU-only benchmark of the saved real H3 Ref768 attention head 0 capture: `Q=4096`, `K=44860`, `D=128`, FP16 Q/K/V, FP16 P round-trip, and FP16 output. It uses OpenBLAS SGEMM for QK and PV, FP32 online softmax in K tiles of 128, and POWER9 VSX FP32↔FP16 conversion for P. It does not run or change the production service or use a GPU.

Pinned input provenance is in `input-manifest.json`: QKV capture SHA-256 `7d927fcbf64a5dcce2870c6735c2ff8e7d7c4a2f244aaef52caeaac6dae3121d`; source GPU head output SHA-256 `28d57a7bfd241a428eca40527cf463095fa7c540d6cba868b09a9f2cece21527`.

## Results

| C++ configuration | Wall time | QK SGEMM | Softmax + row sum | P FP16 convert/expand | PV SGEMM | O rescale/add | Output FP16 | FP16 mismatches vs GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qbatch 4096, OpenBLAS 22 threads | 2.0338 s | 0.1720 s | 1.5437 s | 0.0569 s | 0.1780 s | 0.0650 s | 0.0053 s | 277,898 / 524,288 |
| Qbatch 4096, OpenBLAS 1 thread | 4.3450 s | 1.3492 s | 1.5342 s | 0.0568 s | 1.3328 s | 0.0581 s | 0.0053 s | 277,902 / 524,288 |
| Qbatch 128, OpenBLAS 22 threads | 3.2975 s | 0.4185 s | 1.5851 s | 0.2344 s | 0.4327 s | 0.2712 s | 0.0053 s | 277,828 / 524,288 |

The first configuration is about 2.65× faster than the earlier 5.384 s Python CPU reference (about 62% less wall time). Within the C++ run, online softmax and row summation still consume about 76% of measured wall time. VSX lowers FP16 P conversion/expansion to about 57 ms, so matrix multiplication and P conversion are no longer the main CPU cost. The one-thread comparison shows the value of OpenBLAS parallelism: QK and PV each drop from about 1.3 s to about 0.17 s with 22 threads, while the full operation improves 2.14× because softmax remains serial.

Qbatch 128 is slower than Qbatch 4096 in this implementation because every outer query tile repeats conversion of the full K/V arrays from FP16 to FP32 and incurs smaller SGEMMs. It should not be interpreted as an isolated GPU-style occupancy comparison.

## Numeric comparison

For Qbatch 4096 / 22 threads, output RMSE against the saved V100 output is `9.81197e-6`, maximum absolute error is `2.44141e-4`, and `277,898` output half bit patterns differ. Thus the C++ CPU computation is close numerically on this capture but is not bit-identical to the V100 kernel. Different SGEMM reduction trees and softmax evaluation order are expected contributors; this measurement does not isolate them causally.

## POWER9 / library evidence

- The executable is dynamically linked to `/usr/lib/powerpc64le-linux-gnu/openblas-pthread/libopenblas.so.0` (`ldd.txt`).
- `openblas_get_corename()` returned `POWER9`; the library reports OpenBLAS `0.3.21`, dynamic architecture, pthread parallelism, max 64 threads (`vectorization.txt` and runtime backend string in each JSON).
- The binary disassembly contains POWER9 `xvcvsphp` and `xvcvhpsp` instructions for FP32→FP16 and FP16→FP32 conversion (`vsx-disassembly.txt`).
- Parent-side standalone conversion verification compared 61,448 finite values and midpoint neighbors with NumPy RNE, including POWER9 lane ordering. This benchmark also checks scalar binary16 round trips before timing and explicitly sets `FE_TONEAREST`.
- The wrapper pinned to 22 physical cores in NUMA node 8, hid CUDA, and required at least 8192 MiB physical DDR available. Preflight measured 28,692 MiB. After completion, the lock was free, DDR remained 28,688 MiB, and all GPUs reported 0 MiB allocated.

## Interpretation and limits

This is one CPU head processing the full saved attention window. It is not an end-to-end H3 video benchmark and does not show a CPU speedup over V100. It demonstrates that a native POWER9 implementation can cut the Python CPU reference time by roughly 2.65×, while leaving online softmax as the dominant CPU bottleneck. The 22-thread C++ run still takes about 2.03 seconds for one head; the corresponding GPU attention path computes all 56 heads concurrently in roughly 86 ms, so assigning this CPU implementation to production attention would be a latency regression. The C++ result is useful as a diagnostic/prototype and does not justify moving H3 attention math from GPU to CPU.

`q4096-t22.json`, `q4096-t1.json`, `q128-t22.json`, compiler vectorization output, dynamic-link record, disassembly, DDR preflight, and the timed Q4096/t22 output are retained in this directory. All timings exclude process startup, input file reads, output-file writing, and final GPU-difference scan.

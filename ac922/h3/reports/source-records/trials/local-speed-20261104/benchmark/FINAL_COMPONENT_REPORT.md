# MLP 1536 and head-major FA1 component screen

This report combines the guarded GPU2 trials. The unified service remained
ready with five workers, no active or queued API jobs, and an idle GPU2 shared
executor at the final read. All six cards reported 300 W power limits and zero
volatile uncorrected ECC errors. Temperature ranged from 38 to 40 C. The
operation command entries were removed after their queue tasks reached a
terminal state.

## FA1 head-major K/V

The corrected trial used synthetic GPU-resident FP32 Q/K/V tensors at the
production reference-768 dimensions: 44,860 K/V tokens, 56 heads, D128, and a
4,096-token query window. The BTHD baseline used the production
FP32-to-FP16 K/V store from libh3_fp32_writeback_sm70.so. The candidate used
the head-major producer. Both then called the accepted FA1 baseline or its
head-major counterpart. The run used two warmups followed by one ABBA round.

| Measure | BTHD baseline | Head-major candidate |
|---|---:|---:|
| Producer CUDA-event median | 6.047 ms | 6.430 ms |
| FA CUDA-event median | 90.642 ms | 95.282 ms |
| Producer + FA CUDA-event median | 96.689 ms | 101.712 ms |
| Peak process allocated memory | 3.978 GB | 3.978 GB |
| Peak process reserved memory | 4.024 GB | 3.980 GB |

Both canonical FP16 K and V hashes matched between layouts. The FA output was
bitwise equal for the checked Q=4096 window. With the production producer
included, the candidate was **5.20% slower** in this ABBA screen. Its K/V
producer was 6.3% slower and the FA consumer was 5.1% slower by median.
The head-major route should not be combined with the production fast path from
this evidence. Inputs were synthetic and the test did not execute a complete
transformer layer or video.

An earlier screen compared the head-major producer against a generic PyTorch
multiply/cast/copy producer. It showed an apparent 9.31% improvement and is
retained for audit only. The corrected production-store comparison above
supersedes it.

## MLP 1536

The one-layer MLP screen used the actual Ref2VA Q4_K FC1/FC2 matrices, current
Larry v4-600 block-0 factors with their SHA-verified loader, and a deterministic
synthetic FP32 activation of shape [5897,5376]. The kernel path included the
current MLP normalization, SwiGLU, Q4-to-FP16 matrix inputs, FP32 output and
accumulation, current writeback/store kernels, activation reuse, and FC1 early
release. The activation length is shorter than the 44,860-token production
sequence.

| Chunk | CUDA-event samples | Median | Q4 GEMM calls per invocation | Peak allocated |
|---|---|---:|---:|---:|
| 1024 | 52.329, 52.148 ms | 52.238 ms | 12 | 1.172 GB |
| 1536 | 50.583, 52.910 ms | 51.746 ms | 8 | 1.387 GB |

The candidate was 0.94% faster by the two-sample median and used about 215 MB
more peak allocated memory. Its output differed from the 1024-token result by
relative L2 1.3825e-6, maximum absolute error 0.4921875, with finite values.
The difference is small relative to the output, but the timing difference is
also small and has only one ABBA round. The layer-output reference is from a
different saved capture, so its absolute error is diagnostic. Synthetic input
means this result is a component screen, not production quality proof.

The missing binary activation tensors prevented a same-capture MLP run. The
available saved reference directory contains metadata only. Do not use this
result to change the production MLP chunk default.

## Evidence

- [FA ABBA result](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/results/fa-head-major-resident-abba-001/result.json)
- [FA guarded queue result](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/fa-queue-result.json)
- [Corrected FA ABBA result with production store](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/results/fa-head-major-production-store-abba-002/result.json)
- [Corrected FA guarded queue result](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/evidence/fa-queue-result-production-store-rerun01.json)
- [MLP ABBA result](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/rerun03/evidence/mlp-result.json)
- [MLP CPU preflight](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/rerun03/evidence/cpu-preflight.json)
- [MLP guarded queue result](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/rerun03/evidence/queue-result.json)
- [Final service guard status](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/evidence/guard-after.json)
- [Final device telemetry](<LOCAL_SOURCE>/trials/local-speed-20261104/benchmark/evidence/device-state-after.txt)

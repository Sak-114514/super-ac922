# Full H3 M128 Q-resident candidate (compile only)

This folder carries the Q-only alternative into the complete `H3FMHAKernel::operator()` path. The full operator still runs the original key-tile loop, F32 `iterative_softmax`, P-to-shared conversion, PV loop, and epilogue. It loads the Q tile once before the key loop into an independent Volta crosswise shared buffer; each MM0 uses that buffer for operand A and the original global-K iterator for operand B. Q rows outside the final query tile are explicitly zero-filled, then published by `__syncthreads()` before any MM0 read.

The independent PyTorch extension source is `sources/api_forward_q_only.cu`. It retains the production `forward(q,k,v,scale,key_tile=0,query_tile=64)` binding as private module `_h3_flashattn_qresident_fullv2`. Its dynamic-shared opt-in covers `query_tile=128` and any other specialization whose added Q stage raises the shared size above 48 KiB. This is private research code; production files and bindings are unchanged.

## What differs from production MM0

Production `MM0::Mma` comes from `MakeCustomMma<DefaultThreadblockMma,kMaxK>` and resolves to CUTLASS's `CustomMmaPipelined` on SM70. This candidate replaces that threadblock wrapper with `DefaultMmaFromSharedMemory<DefaultThreadblockMma,...>::Mma` (`MmaPipelinedFromSharedMemory`). It keeps the same `DefaultThreadblockMma::Policy::Operator` (Volta FP16 inputs / FP32 HMMA accumulator), M128/N128/ThreadK32 shape, four D=32 iterations, K global B iterator, row-major score tile, softmax code, and PV code. The full candidate has compile-time assertions for the shared warp operator and tile shape.

The two block-level pipelines are not source-identical: the original `CustomMmaPipelined` stages both A and B through its internal shared buffers; this variant reads A from a persistent external Q tile and stages only B. No claim of bitwise parity follows from the common warp operator. The full FP32 score matrix and softmax row state still need a same-input device comparison against FA1 before integration or performance interpretation.

## AC922 compile-only evidence

The full operator and the separate API module compiled with CUDA 12.4, CUTLASS 4.4.2, PyTorch 2.10.0 and `CUDA_VISIBLE_DEVICES=''`. The full operator object SHA-256 is `e7d6ddc1303f8688f5a69f3e0fb02d23b32a8924871e80b6ef2c10dbc7b4ef43`; the importable ppc64le module SHA-256 is `cc9a214b9f509a3d6f39a54c4498fcd290d521685b45a9f5116fe489dd45cff3`. The PyTorch extension emitted the nonfatal warning that its runtime detector found no CUDA runtime and fell back to `CUDA_HOME=/usr/local/cuda`. Its independent-process import test exported the matching `forward` documentation and kept `torch.cuda.is_initialized()` false. No `forward` call or GPU kernel launch occurred.

For the M128/K128 non-fixed kernel, ptxas used 236 registers/thread with stack 0 and no spill loads/stores; the fixed kernel used 224 registers with no stack/spills. Other compiled registrations also had stack/spills 0: M64/K64=199 regs, M64/K128=250/235 regs (non-fixed/fixed), M128/K64=188 regs. `cuobjdump` found an SM70 cubin; SASS includes one prologue Q global-to-shared copy, shared Q loads into F32 HMMA, and the unchanged global K B load path.

Host-only `sizeof` gives M128/K128 `SharedStorage=84,992 B` = 3,072 B softmax state + 32,768 B Q stage + 49,152 B PV/union. It fits under the nominal 96-KiB SM70 block budget with 13,312 B remaining. The 64-query/K128 specialization is separately opted into its actual shared size by the API wrapper.

## Remaining gates

- CPU tests exhaust the Volta crosswise Q layout and zero-fill partial query rows, pin the production-source hashes, check the source diff/softmax/PV bodies, and verify the compiled object, `sm_70` ELF, resources, and SASS.
- No numerical parity, real service integration, GPU timing, or video-quality test has run. The parent process will coordinate any GPU2 validation under its resident-service guard.
- This is a Q-resident alternative. It reduces repeated logical Q reads, not K loads; it does not implement the requested next-K shared stage.

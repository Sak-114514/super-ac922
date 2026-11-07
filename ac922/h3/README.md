# MiniMax H3 on AC922 / V100 SM70

**Production source snapshot, 2026-11-07.** A resident, single-GPU-per-video H3 service for IBM AC922 POWER9 + six V100-SXM2 16GB GPUs. Five generator replicas share one GPU2 preparation/decoding queue. This directory is independent of the parent repository's LLM engine.

这是已经在 AC922 上验收并转正的 H3 服务源码、SM70 算子源文件、四配方配置、CPU 回归和测试台账。它是带外部依赖的**源码发布**，不是附带模型和预编译运行环境的通用安装包。发布没有改动或重启现有生产服务。

## What is production, and what was measured?

| Profile | Base | References | Native presets | Default / allowed steps |
|---|---|---|---|---|
| `larry-ref544` | Ref2VA Q4_K_M | 1–4 | 960×544 / 544×960 | 6 / 4–8 |
| `larry-ref768` | Ref2VA Q4_K_M | 1–4 | 1344×768 / 768×1344 | 6 / 4–8 |
| `larry-t2v544` | FL2VA Q4_K_M | 0 | 960×544 / 544×960 | 6 / 4–8 |
| `larry-t2v768` | FL2VA Q4_K_M | 0 | 1344×768 / 768×1344 | 6 / 4–8 |

All four retain Larry v4-600 EMA, strength 1.0, author TurboSampler/Simple, video/audio shift 12/3 and CFG 1.0. 24 fps; 544p requests span 124–243 frames on the 17k+5 lattice; 768p remains 124 frames. Geometry and recipe compatibility are validated per request, not inherited from a previous job.

- GPU0/3/4/5: independent Ref2VA replicas, each serving both reference profiles.
- GPU1: one FL2VA replica serves both text-only profiles without a model reload.
- GPU2: resident Qwen3-VL-4B text+vision, ClipProj, separate Ref2VA/FL2VA Larry TokenRefiners, LightVAE and AudioVAE. Preparation/post-processing is serialized through the existing supervisor/executor.
- A reasoning/multimodal director supplies the final structured H3 prompt directly. The 4B model only encodes prompt+images. Ordered image identities, tags, token IDs, positions and VAE reference conditions are preserved.

Production selections include Q-resident/pair2, fixed Q/PV groups, P exponent, FP16 projection staging, FP32 writeback, SiLU/FC2 scaling, exact Norm/AdaLN, LightVAE SwiGLU/GPU YUV and AudioVAE valid-tap traversal. Old binaries and rollback manifests remain recorded. Failed D64 no-copy, double-CTA, legacy-FA, sparse SOL and other candidates are **not** defaults.

The fixed four-reference 768×1344 / 124-frame / six-step / seed482 sampler progressed from 533.916s → 501.734s → 497.628s → 488.488s → 465.374s → **459.554s**, with recorded intermediate/final latent equivalence. These are different-time single runs, **sampling only**. Later SiLU/Norm and preparation residency were qualified through component/real-layer/condition tests; the final combined stack has not been rerun end-to-end. Roughly 569s from adding measured preparation+sampler+post stages is an estimate, not a new full-request benchmark.

See [the full 59-record ledger](reports/test-inventory/README.md), [CSV](reports/test-inventory/ALL_TESTS.csv) and [source/result index](reports/test-inventory/SOURCE_INDEX.json). The ledger includes fewer-reference complete videos, exact API queue/stage times, failures and unmeasured combinations. Do not interpret `COMPLETED`, CPU compile, or source preparation as GPU speed/quality qualification.

## Source layout

- `service/`, `operations/`, `tests/`: unified API, scheduling, ownership-aware lifecycle, dynamic request preparation, matched post-processing and CPU tests.
- `config/`: AC922 deployment examples preserving recipe/model bindings; configure paths, devices and a private token file before use.
- `optimizations/`: selected production and rollback source overlays, original measured manifests and build receipts. **Compiled files named in these manifests are deliberately omitted.**
- `kernel_source/`: exact CUDA/C++ sources for the production Attention, writeback, Q4 pair2, FP16 staging and GPU YUV; Norm/SiLU/Audio/encoder sources also reside in their overlay directories.
- `releases/`: accepted source layouts. Source-only export metadata explicitly omits private media; original production manifests are retained under `provenance/production-release-manifests/`.
- `dependencies/`: small frozen compatibility/runtime snapshots and upstream pins, including GPU2's audio client and ClipProj/Refiner helpers. These are needed by the service; this is more than an API facade.
- `docs/`: API/one-click integration and direct director-prompt contract.
- `reports/`: sanitized first-party experiment/acceptance records, without prompts/media or credentials. Original and public-copy hashes are separate.

## Build and deployment boundary

The measured GPU environment was Linux/PPC64LE, PyTorch 2.10, CUDA 12.4 and SM70. Source can be inspected/tested on CPU; GPU builds require the matching toolchain, CUTLASS include tree, GGML/stable-diffusion encoder/audio build inputs, V100 FlashAttention and the listed Torch operators. Obtain your own licensed base/LoRA/Qwen/ClipProj/VAE checkpoints and match `config/assets.json` plus overlay asset hashes. **No GGUF, Safetensors, latent arrays or model vocabulary is included.**

Read [BUILD_AND_DEPENDENCIES.md](BUILD_AND_DEPENDENCIES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). There is no claim that this checkout is a hermetic build or that omitted production binary hashes will match an arbitrary rebuild. Do not disable hash checks to make a fresh build appear device-qualified: run the saved numerical/guarded acceptance and issue a new local build receipt.

On the original configured AC922, the established lifecycle entry remains `operations/start.sh`; it serializes loads and reuses matching live actors. Public deployment examples alone do not establish hardware/model readiness. No credentials are provided. Keep the validated thermal/free-memory/ECC/DDR rules and drain active work before changing a loaded native module.

## CPU verification

From the repository root, use the local environment required by the parent repository's instructions:

```sh
uv venv --system-site-packages .venv
cd ac922/h3
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:service ../../.venv/bin/python -B -m unittest discover -s tests -q
```

The path above should be adjusted to the actual environment location (from `ac922/h3`, repository `.venv` is `../../.venv`). NumPy is needed by the isolated resident-worker CPU mocks; no Torch/CUDA inference is invoked by the service CPU suite. Original device results and the new publication-copy checks are documented separately.

## Scope and limitations

The source release does not publish private reference images, example videos, live process state, API tokens or executables exceeding GitHub blob limits. The production source manifests keep the original binary SHA values for audit; they are receipts, not proof that the missing binaries exist in this checkout. A baseline external Q4 decoder's source binding remains unknown and is explicitly listed as an external, non-redistributed dependency.

“Bitwise equal” applies to the recorded inputs and stages. The P exponent change has a subnormal-domain semantic boundary, not a universal equivalence proof. Legacy NumPy and already-promoted GPU YUV can differ by one output code at a small number of samples. New-model/prompt quality, exact dialogue/lip sync, two-reference and current-Larry three-reference five-second videos are not universally certified.

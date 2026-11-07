# Build/dependency and qualification boundaries

This snapshot records an actual AC922 installation, with absolute deployment paths kept in frozen runtime source and measured receipts. Configure a separate installation; do not run one-click startup against an unprepared host. Public `config/service.json` has a placeholder token-file path. The optional `service/gateway_h3.py` is the original outer-gateway integration and still expects the original internal token-file path; adapt the gateway installation path explicitly, or use the authenticated unified API directly. No token value is included.

## Required environment

- Linux `ppc64le`, V100 SM70; measured PyTorch 2.10 / CUDA 12.4. The framework and CUDA/cuBLAS/standard library ABI must match the build you qualify.
- Matching full ComfyUI checkout `6b904b5fafd062effc1acbc46b1d3196922f7055`, its dependencies, H3 author nodes and local patches. Selected H3 model files and the exact compatibility patch are in `dependencies/h3-fleet-20261102/larry-runtime`; its GPL license is preserved. This is not an entire ComfyUI distribution.
- Original encoder-v3 / stable-diffusion / GGML frozen build inputs used by the dynamic encoder and AudioVAE build scripts. Their build receipts expose the required paths/inputs; the static libraries/objects are not part of this source snapshot.
- The matched V100 FlashAttention and stable Torch `_C` operators used by RMSNorm/SwiGLU. The parent repository contains related SM70 source, but an arbitrary build is not asserted to reproduce the measured binaries.
- Licensed model/adapter files from their publishers. `config/assets.json`, `optimizations/conditioning-resident-v1/MANIFEST.json`, worker config and existing runtime asset map record the actual model bindings/hashes. They are asset identities, not downloaded assets or license grants.

## Production source map

| Feature / measured artifact | Published source/build entry | Boundary |
|---|---|---|
| combined-v2 FP32 writeback | `kernel_source/fp32-writeback/` | Build script and scalar CPU test included |
| Q-resident baseline (`cc9a…cff3`) | `kernel_source/qresident-baseline/` | CUDA/PyTorch build entry and original receipt; requires matching CUTLASS |
| Q/PV fixed-group (`2c972…4873`) | `kernel_source/attention-pv-fixed-group/` | Prepared source plus device build receipt; preparation status alone was not device acceptance |
| P exponent (`7e51…df46`) | `kernel_source/attention-p-exp/` and `trials/h3-op-round2-20261107T1230/` | Four exact sources, patch and BUILD; the original relative-path build entry is retained under trials |
| Q4 pair2 fold | `kernel_source/q4-pair2/` | CUDA decoder, header, host adapter and GGML notice; not a source claim for the distinct external baseline Q4 decoder |
| FP16 projection staging | `kernel_source/projection/scale_fp16_inplace_sm70.cu` | Original RN round-trip retained; rebuild CUBIN and qualify locally |
| SiLU / FC2 scaling | `optimizations/larry-silu-scaled-mlp-v1/src/` | Original CUDA source, Python binding/dispatch and tests |
| Norm / AdaLN | `optimizations/larry-norm-adaln-exact-v2/{src,setup.py}` | Same native math as retained v1 rollback, new host SHA binding |
| LightVAE SwiGLU / GPU YUV | `optimizations/lightvae-swiglu-v1/`, `kernel_source/vae-yuv-only-device-20261106/` | Uses existing Torch operator; original GPU YUV sources/build entry included; D64 no-copy is not enabled |
| AudioVAE valid taps | `optimizations/audio-vae-valid-taps-v1/{source,patches,deploy}` | Source patch/build input recipe; needs frozen GGML/audio runner link inputs |
| Dynamic Qwen text/vision encoder | `optimizations/conditioning-resident-v1/native_encoder/` | Actual C++/JSON header/build receipt; external encoder/GGML link inputs required |
| ClipProj / Larry Refiner | `optimizations/conditioning-resident-v1/python_worker/`, `dependencies/external-runtime/` | Exact deployed helper sources, separate base families, FP32 condition projection |
| GPU2 queue / audio client | `dependencies/h3-fleet-20261102/`, `dependencies/resident-services-20261102/scripts/audio_submit.py` | Current shared-service source captured read-only; preserve one queue and owner |

The `kernel_source/attention-p-exp/BUILD.json` measured binary is SHA-256 `7e51eee5124577539e04c0066260d2b292138e4f3ab039086d3014964ea7df46`. Use the source pins/receipt to identify it; don't infer source identity from a filename. The separately retained full-sampler records validate the tested inputs, not all numerical domains.

## Omitted artifacts and receipts

`provenance/OMITTED_BINARIES.json` lists compiled artifacts intentionally absent from Git. Two executables alone were about 222 MiB and 228 MiB; no truncated binaries or fabricated build results are supplied. Original production overlay manifests retain their measured hashes, so a fresh source checkout is expected to fail a device-artifact readiness check until you build/install/qualify those artifacts.

`provenance/production-release-manifests/` preserves the original accepted source-layout manifests. Public `releases/*/RELEASE.json` records explicitly describe a source-only export and omit private contact-sheet media. Code validation and CPU assertions were not disabled to hide missing private images.

The external `libh3_q4k_direct_f16_sm70.so` baseline has no confirmed source-to-binary binding here. It is not redistributed or relabeled as the known MIT pair2 kernel. All dependent source and measured outcomes remain visible; this is an explicit external reproducibility gap.

## Verify before changing a deployment

1. Prepare assets, external dependencies and local paths; compile with CUDA devices hidden where supported.
2. Check source/ELF/SASS/resource receipts; reject unexpected spills or unsupported SM targets.
3. Run CPU interface/rounding tests, then bounded same-input device tests with your actual guard and ownership.
4. Verify stage-specific bit patterns, finite results, measured peak memory and timings. Use a matched full-sampler fixture for numerical changes; a source/import/compile pass isn't a video-quality result.
5. Generate new honest local artifact receipts and enable the selected features. Keep rollback; don't replace a native library under an already-running process.

The repository does not auto-start the server, change GPU power or manage BMC/network/driver state during CPU verification or publication.

Private bootstrap job inputs and workflow/prompt history are also omitted. A new installation must generate its own geometry/recipe-matched preparation bundles and load receipts. Old acceptance lock files record historical hashes but are not the missing private inputs themselves. Publishing the source does not silently invent a valid bootstrap or bypass provenance checks.

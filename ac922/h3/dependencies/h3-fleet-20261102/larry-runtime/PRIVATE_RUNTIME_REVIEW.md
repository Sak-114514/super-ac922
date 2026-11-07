# Larry private Comfy runtime review

The private Comfy source is pinned to `6b904b5fafd062effc1acbc46b1d3196922f7055`. Its live CPU `/object_info` response confirmed all 12 required workflow nodes, including `MiniMaxH3ReferenceToVideo`, `MiniMaxH3TurboLoRA`, `MiniMaxH3TurboSampler`, `BasicScheduler`, `UnetLoaderGGUF`, `H3CachedClipLoader`, `LightVAELoader`, `VAEDecode`, `VAEDecodeAudio`, `CreateVideo`, and `SaveVideo`. The live choices included the pinned Larry LoRA, existing H3 Q4 GGUF, both original VAEs, LightVAE decoder, Ref2VA `match`, and Simple scheduler. The same live graph validator accepted four references at both 6 and 8 steps.

The local `ComfyUI-GGUF` pin `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` did not accept the installed Q4 H3 GGUF. Its `general.architecture` and `general.type` fields are absent, so the loader's generic conversion whitelist rejects the file before Comfy's native H3 tensor-name detector can inspect it. The private loader adds `minimax_h3` to its supported image architecture list and recognizes an H3 file from the same `video_patch_proj.weight` and `audio_patch_proj.weight` markers used by Comfy's native model detector. It leaves tensor names and payloads unchanged.

The header-only adapter audit found 259 LoRA module pairs and 532 base tensors. All 208 backbone/refiner projections match by module name and matrix shape. The other 51 are pruned AdaLN curve pairs. Their rank-16 LoRA A matrices consume the 2688-wide time embedding and their B matrices match the base projection output; the Q4 base uses the 8-wide `adaln_t_table`. Larry's pinned node restores these adapters from its 2688-wide SiLU time grid. None are unmatched. This proves key/shape coverage; the author node's actual attachment count still needs a guarded model-load log because it does not fail on zero matches.

The CPU media fixture exercised the actual Comfy `CreateVideo.execute` → `VideoFromComponents` → `SaveVideo.execute` path with four 64×64 RGB frames and one second of silent 32 kHz stereo audio. `ffprobe` found four video frames, `yuv420p`, TV range, BT.709 matrix/primaries, IEC61966-2-1 transfer, and 32 kHz stereo audio. A full `ffmpeg` decode passed. This validates the installed PyAV12.2 compatibility path for SDR output. HDR output is untested.

The private Comfy runtime uses the existing H3 PyTorch 2.10/CUDA 12.4 environment through a local `.pth` file and installs Comfy dependencies into `larry-runtime/venv`. Official Comfy torchvision 0.25.0 was built for POWER9 as CPU-only from PyTorch's tagged source, because no compatible wheel was cached. Comfy-Kitchen reports its CUDA extension unavailable and selects its eager backend with this Torch/CUDA combination; Triton is disabled in the CPU smoke. The parent-selected GPU launch uses upstream `--disable-dynamic-vram` to avoid Comfy-Aimdo's CUDA 12.8 requirement while keeping Comfy's normal smart-memory behavior. It does not request `--highvram` or manual between-request unloading.

Two narrowly scoped compatibility edits exist in the pinned Comfy checkout:

- `comfy/utils.py`: use the existing NumPy dtype class when the runtime's NumPy 1.24 lacks `numpy.dtypes.Float64DType`.
- `comfy_api/latest/_input_impl/video_types.py`: retain FFmpeg color enum values and range/matrix tagging on PyAV12; write primary/transfer metadata only when the installed PyAV object exposes those fields.

PyAV17 source was pinned and its private build attempt was retained in `evidence/pyav17-build.log`; it cannot compile against the host's FFmpeg5.1 ABI because that ABI lacks `AVFrame.duration` and `AV_FRAME_FLAG_KEY. The verified fallback uses the existing PyAV12.2, and the actual H.264/AAC media smoke passed with the expected SDR 8-bit color tags. No system FFmpeg, Torch, CUDA, driver, or original Comfy environment was changed.

Evidence files:

- `object-info-result.json` — live Comfy CPU node and graph validation.
- `media-smoke/cpu-media-smoke.json` and MP4 — video/audio encoding and decode check.
- `audit_lora_key_coverage.py` — header-only base/LoRA key and shape accounting.
- `tests/test_h3_gguf_detection.py` — the two-H3-marker architecture gate.
- `comfy-pinned-runtime.diff` — exact changes from the pinned Comfy source.

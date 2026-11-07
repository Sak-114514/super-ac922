# Larry v4-600 native contract

Date: 2026-11-03 (Asia/Shanghai)

This is Phase 1 only. It supplies a CPU-testable mapping for the pinned Larry
v4-600 EMA schedule and its 51 AdaLN adapters. It does not alter the ComfyUI
workflow, the live native sampler, the folded fast path, or any runtime file.

## Pinned source facts

The author node copy used here is
`comfy-larry/vendor/ComfyUI-MiniMax-H3-Turbo/__init__.py`, SHA-256
`a22f222f11dfc337552371f7f288bf5928cb1fa80a6afb3f24075a8315d02f06`.
Its current private e-grid is `h3_silu_temb_grid.safetensors` with 1,025 rows
and 2,688 columns. The node pins 51 AdaLN A/B pairs, multiplies B by the node
strength, and patches each AdaLN projection forward at strength 1.0. The grid
SHA-256 is `30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8`.

The pinned ComfyUI implementation lives under
`/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI`:

- `comfy_extras/nodes_custom_sampler.py` (`BasicScheduler.execute`) calls
  `comfy.samplers.calculate_sigmas(model_sampling, "simple", steps)` and
  returns the selected `steps+1` sigma tensor.
- `comfy/samplers.py` `simple_scheduler` chooses
  `sigmas[-(1 + int(i * len(sigmas) / steps))]`, then appends zero.
- `comfy/model_sampling.py` constructs the 1,000-entry flow sigma ladder from
  the model's video shift; `ModelSamplingAV` also holds `audio_shift` and its
  audio carrier scale.
- `comfy/ldm/minimax/model.py` sets `apply_silu=False` for curve checkpoints,
  registers the `adaln_t_table`, derives video/audio time rows from the model
  timestep, and maps tokens to `time_row*3+modality`.

The source files above were inspected read-only at the pinned private checkout.
Their SHA-256 values are:

- `comfy_extras/nodes_custom_sampler.py`: `b0ba1521c72475e06fed15db004274ed7c8bb2bf73f1d58849faf6f9f9d264fe`
- `comfy/samplers.py`: `2d2dcdee55ff336ad5920a9af9326694ed8e4512390edaf7bbb12590a4ae002a`
- `comfy/model_sampling.py`: `8afdc665272589a567792bb652389df7d4a83f69574c2b7e5b3d533d55592990`
- `comfy/ldm/minimax/model.py`: `bdf1c2121a94ae8ef3da72dba6caf120eb6255457cecf569af32ff91d34c5fda`

## Schedule and two clocks

For the six-call Simple schedule, use the loaded model's actual 1,000-entry
`ModelSamplingAV.sigmas` buffer. Do not substitute a hand-written continuous
ladder or a native lane's old 6/3 constants. Larry's pinned module defaults to
video/audio shifts 12/3, and the actual six-step Comfy run produced boundaries
approximately `[1,.9837,.9601,.9231,.8575,.7064,0]`, matching the integer
index rule with video shift 12.

`author_simple_av_schedule()` uses that exact index rule, preserves F32
rounding through `ModelSamplingAV.timestep` and the model's `timestep/1000`
conversion, and derives `sigma_audio` with the author's `_time_shift_sigma`
operation order. It returns one six-item context per model call; the final zero
is only a boundary. Each context carries the audio preprojection ratio,
video/audio times, and the author's sorted unique conditioning times.

The author sampler with a modern `ModelSamplingAV` performs one packed Euler
update using the video sigma ladder. The existing native bridge exposes video
and audio sigmas separately and updates the audio carrier on its own clock.
The CPU parity test source-extracts the pinned `MiniMaxH3Model.forward`,
`CONST.calculate_denoised`, author Turbo sampler, native `_scale_audio_model_input`,
`_convert_audio_velocity`, and native Euler/output helpers. It feeds both with
the same deterministic float32 stub denoiser for six steps, checks per-step
audio inputs and converted velocities, final state/output with roundoff
tolerance, and verifies audio padding remains unchanged except for the final
carrier scale. A negative control that applies the audio shift twice diverges.
This proves the wrapper/carrier algebra on the test tensors; it does not include
the real DiT or prove a generated video's quality.

## AdaLN rows

The inspected live curve checkpoint selects the author's table-nearest branch:
`apply_silu=False`, `adaln_t_table.shape == (1025,8)`, and the SiLU grid has the
same 1,025-row count. The author first interpolates the 8-D time curve with
`torch.lerp`, then uses `torch.cdist(...).argmin()` to choose the corresponding
2,688-D SiLU grid row. The correction is

```text
delta = (B * strength) @ (A @ silu_t_emb[row].T)
```

in the base projection's output dtype. This delta is added after the base
projection and before the author's modality reshape/chunk. It must stay
separate from the native 8-D effective-curve merge: the 51 Larry corrections
operate on the 2,688-D embedding basis.

The native input builder already provides the same unique time rows and source
span IDs. Its mapping is text `video_row*3+tag`, image-reference `condition_row*3`,
audio `audio_row*3+2`, and target video `video_row*3`. Four IMAGE references
share one condition time row `max(video_t,0.999)`.

`author_larry_adaln_delta_rows()` returns raw `[unique_times, output_width]`
delta values. The 50 main DiT projections reshape to `[M*3,6,5376]`; FinalLayer
uses `[M,2,5376]`. Output width is derived from each A/B pair, so the helper
does not assume every one of the 51 adapters has the main-block geometry.

## CPU evidence and current gate

`test_author_contract.py` extracts and runs the pinned author's pure
`_unique_t`, `_interp_egrid`, `_make_adaln_forward`, and sampler/model wrapper
functions directly from the vendored source. It compares them with the native
helpers for the six-step 12/3 schedule, four shared IMAGE condition rows, the
selected nearest-table mode, the unused interpolation fallback, main-block
geometry, FinalLayer geometry, and the float32 audio-carrier Euler contract.
It does not load the full model or run CUDA.

The local Mac Python has no Torch installation. The four CPU-only tests passed
with the existing AC922 private venv by executing the local source in memory;
no GPU was initialized and no server file was written. Parent integration
should pass precomputed six-step contexts and the existing 51 matched A/B
entries, then add each returned delta to the corresponding native AdaLN output
row before `H3BlockInputs`/`FinalLayer` consumption.

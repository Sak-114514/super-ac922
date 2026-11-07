"""Private i2v extension of the shared H3 input assembly: Ref2VA IMAGE tokens.

This module never modifies the shared runtime tree. It imports the source-order
helpers from ``h3_input_sequence`` and adds the encoder-v3
``MiniMaxH3ReferenceKind::IMAGE`` reference-block branch of
``MiniMaxH3::build_layout`` (minimax_h3.hpp reference_blocks path):

* sequence order  TEXT -> [CONDITION_VIDEO per reference] -> TARGET_AUDIO -> TARGET_VIDEO
* each IMAGE block's tokens sit at time ``cursor`` on the packed time axis and
  advance the cursor by exactly 1.0 (``block_end = cursor + 1``)
* h/w positions use the *reference latent's own* spatial axes
  (``sqrt(cond_h * cond_w)`` area normalisation), not the target's
* the condition timestep row is ``max(video_t, VISUAL_COND_TIMESTEP)`` with
  VISUAL_COND_TIMESTEP = 0.999 and modulation row ``cond_row * 3``
* the packed AdaLN timestep list stays in ascending source order
  (``[video_t, audio_t, cond_t]`` with dedup), matching the sorted-order
  assertion of the resident sampler probe.

Condition latents arrive as diffusion-space, already ``add_visual_noise``-ed
tensors (latent * 0.999 + PhiloxRNG(seed) * 0.001), exactly as the encoder-v3
``add_visual_noise`` lambda produces them before they enter ``ref_latents``.
"""
from __future__ import annotations

from typing import Any, Sequence

from h3_input_sequence import (  # shared, unmodified runtime
    H3InputSequence,
    _spatial_axis,
    _video_span,
    build_h3_rope_pe,
)

VISUAL_COND_TIMESTEP = 0.999  # MiniMaxH3::VISUAL_COND_TIMESTEP


def _time_row(times: list[float], value: float) -> int:
    value = float(value)
    if value not in times:
        times.append(value)
    return times.index(value)


def build_reference_positions(
    text_tokens: int,
    audio_length: int,
    latent_h: int,
    latent_w: int,
    latent_t: int,
    condition_latent_hw: Sequence[tuple[int, int]],
    video_t: float,
    audio_t: float,
    *,
    text_tags: Any | None = None,
    device: Any = "cpu",
):
    """Mirror the reference-blocks branch of MiniMaxH3::build_layout.

    ``condition_latent_hw`` lists each IMAGE reference's (latent_h, latent_w)
    in block order. Returns positions [tokens,3], unique times, sequence
    segments and modulation segments exactly like the shared builder.
    """
    import torch
    if min(text_tokens, audio_length, latent_h, latent_w, latent_t) <= 0:
        raise ValueError("token and latent dimensions must be positive")
    if any(h % 2 or w % 2 for h, w in condition_latent_hw):
        raise ValueError("reference latent h/w must be even (H3 patch is 2x2)")
    h_axis = _spatial_axis(latent_h, (latent_h * latent_w) ** 0.5)
    w_axis = _spatial_axis(latent_w, (latent_h * latent_w) ** 0.5)
    times: list[float] = []
    # Source find_or_add_timestep call order: video, audio, condition. With no
    # reference blocks no span references the condition row, so it is omitted -
    # exactly matching the shared no-condition builder the production sampler
    # validated against (the unused row is numerically inert in the source).
    vrow = _time_row(times, video_t)
    arow = _time_row(times, audio_t)
    crow = _time_row(times, max(video_t, VISUAL_COND_TIMESTEP)) if condition_latent_hw else -1
    if times != sorted(set(times)):
        raise AssertionError("reference-layout timestep rows must stay ascending")

    if text_tags is None:
        tags = [1] * text_tokens
    else:
        tags = [int(v) for v in text_tags.reshape(-1).tolist()]
        if len(tags) != text_tokens or any(tag < 0 or tag > 2 for tag in tags):
            raise ValueError("text_tags must give one source tag in [0,2] per text token")

    positions: list[tuple[float, float, float]] = []
    positions.extend((float(i), 0.0, 0.0) for i in range(text_tokens))
    cursor = float(text_tokens)
    cond_token_counts: list[int] = []
    for cond_h, cond_w in condition_latent_hw:
        area = float(cond_h * cond_w) ** 0.5
        cond_h_axis = _spatial_axis(cond_h, area)
        cond_w_axis = _spatial_axis(cond_w, area)
        # append_video_positions over t in range(shape[2]=1); the IMAGE block
        # end is max(cursor, cursor + 1.0), so the cursor advances exactly 1.0.
        positions.extend((cursor, h, w) for h in cond_h_axis for w in cond_w_axis)
        cond_token_counts.append(len(cond_h_axis) * len(cond_w_axis))
        cursor += 1.0

    for channel in range(2):
        w_pos = w_axis[0] if channel == 0 else w_axis[-1]
        positions.extend((cursor + i, 0.0, w_pos) for i in range(audio_length))
    for frame in range(latent_t):
        positions.extend((cursor, h, w) for h in h_axis for w in w_axis)
        cursor += _video_span(frame)

    total = text_tokens + sum(cond_token_counts) + 2 * audio_length + latent_t * len(h_axis) * len(w_axis)
    if len(positions) != total:
        raise AssertionError("H3 reference position count differs from target sequence")

    cond_start = text_tokens
    audio_start = text_tokens + sum(cond_token_counts)
    video_start = audio_start + 2 * audio_length
    seq = [{"start": 0, "end": text_tokens, "kind": "text"}]
    offset = cond_start
    for index, count in enumerate(cond_token_counts):
        seq.append({"start": offset, "end": offset + count,
                    "kind": "condition_video", "source_index": index})
        offset += count
    seq.append({"start": audio_start, "end": audio_start + 2 * audio_length, "kind": "target_audio"})
    seq.append({"start": video_start, "end": total, "kind": "target_video"})

    mods: list[dict[str, int]] = []
    run_start, current_tag = 0, tags[0]
    for i in range(1, text_tokens + 1):
        tag = tags[i] if i < text_tokens else -1
        if i == text_tokens or tag != current_tag:
            mods.append({"start": run_start, "end_exclusive": i,
                         "adaln_row": vrow * 3 + int(current_tag)})
            run_start, current_tag = i, tag
    offset = cond_start
    for count in cond_token_counts:
        mods.append({"start": offset, "end_exclusive": offset + count,
                     "adaln_row": crow * 3})
        offset += count
    mods.append({"start": audio_start, "end_exclusive": audio_start + 2 * audio_length,
                 "adaln_row": arow * 3 + 2})
    mods.append({"start": video_start, "end_exclusive": total,
                 "adaln_row": vrow * 3})
    check = 0
    for span in mods:
        if span["start"] != check or span["end_exclusive"] <= check:
            raise AssertionError("H3 modulation spans must be contiguous and sorted")
        check = span["end_exclusive"]
    if check != total:
        raise AssertionError("H3 modulation spans must cover every assembled token")
    return (torch.tensor(positions, dtype=torch.float32, device=device),
            times, seq, mods, cond_token_counts)


def prepare_h3_reference_input(
    refined_context: Any,
    packed_input: Any,
    text_tags: Any,
    inv_freq: Any,
    video_patch_weight: Any,
    audio_patch_weight: Any,
    *,
    condition_latents: Sequence[Any],
    latent_shape_wht: tuple[int, int, int],
    audio_length: int,
    video_t: float,
    audio_t: float,
    video_channels: int = 24,
    audio_channels: int = 32,
    patch: tuple[int, int, int] = (1, 2, 2),
    video_patch_bias: Any | None = None,
    audio_patch_bias: Any | None = None,
    audio_model_scale_override: float | None = None,
) -> H3InputSequence:
    """Assemble [text, condition videos, target audio, target video] tokens.

    ``condition_latents`` are diffusion-space image latents shaped
    ``[1, video_channels, 1, h_c, w_c]`` (torch layout, already visual-noised),
    one per encoder-v3 ``MiniMaxH3ReferenceBlock{IMAGE}`` in block order.
    Everything else mirrors ``prepare_h3_unconditional_input``.
    """
    import torch
    import torch.nn.functional as F
    from h3_io_ops import patchify_video_3d, pack_audio_rows

    if refined_context.ndim != 3 or refined_context.shape[0] != 1:
        raise ValueError("refined_context must be [1,text_tokens,hidden]")
    text_tokens, hidden = map(int, refined_context.shape[1:])
    tags = text_tags.reshape(-1)
    if tags.numel() != text_tokens:
        raise ValueError("text_tags must contain one tag per text token")
    width, height, frames = map(int, latent_shape_wht)
    pt, ph, pw = map(int, patch)
    if frames % pt or height % ph or width % pw:
        raise ValueError("latent dimensions must divide evenly by H3 patch size")
    if not condition_latents:
        raise ValueError("i2v input requires at least one reference latent")

    flat = packed_input.reshape(-1)
    video_count = width * height * frames * video_channels
    audio_count = audio_length * 2 * audio_channels
    if flat.numel() < video_count + audio_count:
        raise ValueError("packed sampler input is shorter than the video/audio payload")
    video = flat[:video_count].reshape(1, video_channels, frames, height, width).contiguous()
    audio = flat[video_count:video_count + audio_count].reshape(1, audio_channels, 2, audio_length).contiguous()

    cond_shapes = []
    cond_rows = []
    for index, cond in enumerate(condition_latents):
        if cond.ndim != 5 or tuple(cond.shape[:2]) != (1, video_channels) or int(cond.shape[2]) != 1:
            raise ValueError(f"reference latent {index} must be [1,{video_channels},1,h,w]")
        cond_h, cond_w = int(cond.shape[3]), int(cond.shape[4])
        if cond_h % ph or cond_w % pw:
            raise ValueError("reference latent dimensions must divide evenly by the patch")
        cond_shapes.append((cond_h, cond_w))
        cond_rows.append(patchify_video_3d(cond.contiguous(), patch))
    if tuple(video_patch_weight.shape) != (hidden, int(cond_rows[0].shape[-1])):
        raise ValueError("video patch projection weight shape mismatch")
    if tuple(audio_patch_weight.shape) != (hidden, audio_channels):
        raise ValueError("audio patch projection weight shape mismatch")

    video_rows = patchify_video_3d(video, patch)
    # Source order: every condition's rows first, then the target rows.
    all_video_rows = torch.cat(tuple(cond_rows) + (video_rows,), dim=1)
    video_emb = F.linear(all_video_rows, video_patch_weight, video_patch_bias)
    cond_tokens_total = int(sum(int(rows.shape[1]) for rows in cond_rows))
    cond_emb = video_emb[:, :cond_tokens_total].contiguous()
    target_video_emb = video_emb[:, cond_tokens_total:].contiguous()

    sigma_v, sigma_a = 1.0 - float(video_t), 1.0 - float(audio_t)
    if not (0.0 < sigma_v <= 1.0 and 0.0 < sigma_a <= 1.0):
        raise ValueError("H3 denoiser timestep must map to positive video/audio sigma")
    audio_model_scale = (sigma_a / sigma_v if audio_model_scale_override is None
                         else float(audio_model_scale_override))
    if not 0.0 < audio_model_scale <= 1.0:
        raise ValueError("H3 audio input scale must be positive and at most one")
    audio_model_input = audio * audio_model_scale
    audio_rows = pack_audio_rows(audio_model_input)
    audio_emb = F.linear(audio_rows, audio_patch_weight, audio_patch_bias)

    assembled = torch.cat((refined_context, cond_emb, audio_emb, target_video_emb), dim=1)
    pos, times, seq, mods, cond_counts = build_reference_positions(
        text_tokens, audio_length, height, width, frames // pt,
        cond_shapes, video_t, audio_t, text_tags=tags,
        device=assembled.device,
    )
    if int(assembled.shape[1]) != int(pos.shape[0]):
        raise AssertionError("assembled embeddings and H3 position lengths differ")
    vrow, arow = times.index(float(video_t)), times.index(float(audio_t))
    return H3InputSequence(
        assembled, video, audio, audio_model_scale, video_rows, audio_rows,
        target_video_emb, audio_emb,
        pos, build_h3_rope_pe(pos, inv_freq), times, seq, mods,
        {"start": text_tokens + cond_tokens_total + 2 * audio_length,
         "end": int(assembled.shape[1]), "modulation_row": vrow},
        {"start": text_tokens + cond_tokens_total,
         "end": text_tokens + cond_tokens_total + 2 * audio_length,
         "modulation_row": arow},
    )

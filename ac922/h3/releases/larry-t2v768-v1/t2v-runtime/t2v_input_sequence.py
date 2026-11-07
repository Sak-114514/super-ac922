"""Private target-only H3 input assembly and position/RoPE preparation.

Inputs use conventional Torch layouts. This mirrors encoder-v3 MiniMaxH3
build_graph/build_layout/build_rope. It accepts pre-refined text output and
packed sampler input. It does not load weights, run TokenRefiner, execute the
DiT, apply a scheduler, handle reference conditions, or call a VAE.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass
class H3InputSequence:
    hidden: Any
    video_latent: Any
    audio_carrier: Any           # raw packed sampler state, before H3 scaling
    audio_model_scale: float     # sigma_a/sigma_v before audio patch projection
    video_patch_rows: Any
    audio_patch_rows: Any
    video_embedding: Any
    audio_embedding: Any
    position_ids: Any
    rope_pe: Any
    timestep_values: list[float]
    sequence_segments: list[dict[str, int | str]]
    modulation_segments: list[dict[str, int]]
    video_segment: dict[str, int]
    audio_segment: dict[str, int]


def _spatial_axis(dim: int, sqrt_area: float) -> list[float]:
    count = dim // 2
    if count <= 0:
        raise ValueError("H3 spatial dimensions must be at least two")
    ratio = float(dim) / sqrt_area
    return [((float(i) * ratio / count + (1.0 - ratio) * 0.5) * 32.0)
            for i in range(count)]


def _video_span(frame: int) -> float:
    return (5.0 / 3.0) * (1 if frame % 5 == 0 else 4)


def build_unconditional_positions(text_tokens: int, audio_length: int,
                                  latent_h: int, latent_w: int,
                                  latent_t: int, video_t: float,
                                  audio_t: float, *, text_tags: Any | None = None,
                                  device: Any = "cpu"):
    """Return H3 positions [tokens,3], unique times and target token spans.

    Supports the no-condition T2VA path: text, target audio, target video.
    """
    import torch
    if min(text_tokens, audio_length, latent_h, latent_w, latent_t) <= 0:
        raise ValueError("token and latent dimensions must be positive")
    h_axis = _spatial_axis(latent_h, (latent_h * latent_w) ** 0.5)
    w_axis = _spatial_axis(latent_w, (latent_h * latent_w) ** 0.5)
    times: list[float] = []
    def time_row(value: float) -> int:
        value = float(value)
        if value not in times:
            times.append(value)
        return times.index(value)
    vrow, arow = time_row(video_t), time_row(audio_t)
    if text_tags is None:
        tags = [1] * text_tokens
    else:
        tags = [int(v) for v in text_tags.reshape(-1).tolist()]
        if len(tags) != text_tokens or any(tag < 0 or tag > 2 for tag in tags):
            raise ValueError("text_tags must give one source tag in [0,2] per text token")
    positions: list[tuple[float, float, float]] = []
    positions.extend((float(i), 0.0, 0.0) for i in range(text_tokens))
    cursor = float(text_tokens)
    # Source build_layout appends each stereo channel, then its time positions.
    for channel in range(2):
        w_pos = w_axis[0] if channel == 0 else w_axis[-1]
        positions.extend((cursor + i, 0.0, w_pos) for i in range(audio_length))
    for frame in range(latent_t):
        positions.extend((cursor, h, w) for h in h_axis for w in w_axis)
        cursor += _video_span(frame)
    total = text_tokens + 2 * audio_length + latent_t * len(h_axis) * len(w_axis)
    if len(positions) != total:
        raise AssertionError("H3 position count differs from target sequence")
    audio_start, audio_end = text_tokens, text_tokens + 2 * audio_length
    video_start, video_end = audio_end, total
    seq = [
        {"start": 0, "end": text_tokens, "kind": "text"},
        {"start": audio_start, "end": audio_end, "kind": "target_audio"},
        {"start": video_start, "end": video_end, "kind": "target_video"},
    ]
    # Match MiniMaxH3::build_layout: text tags are run-length encoded, using
    # video_time_row * 3 + tag; target audio uses audio row × 3 + modality 2;
    # target video uses video row × 3. The spans must cover the packed sequence
    # contiguously because every TransformerBlock indexes them by token range.
    mods: list[dict[str, int]] = []
    start, current_tag = 0, tags[0]
    for i in range(1, text_tokens + 1):
        tag = tags[i] if i < text_tokens else -1
        if i == text_tokens or tag != current_tag:
            mods.append({"start": start, "end_exclusive": i,
                         "adaln_row": vrow * 3 + int(current_tag)})
            start, current_tag = i, tag
    mods.extend((
        {"start": audio_start, "end_exclusive": audio_end, "adaln_row": arow * 3 + 2},
        {"start": video_start, "end_exclusive": video_end, "adaln_row": vrow * 3},
    ))
    cursor = 0
    for span in mods:
        if span["start"] != cursor or span["end_exclusive"] <= cursor:
            raise AssertionError("H3 modulation spans must be contiguous, non-empty, and sorted")
        cursor = span["end_exclusive"]
    if cursor != total:
        raise AssertionError("H3 modulation spans must cover every assembled token")
    return torch.tensor(positions, dtype=torch.float32, device=device), times, seq, mods


def build_h3_rope_pe(position_ids: Any, inv_freq: Any) -> Any:
    """Build encoder-v3 three-axis PE planes from positions and real inv_freq."""
    import torch
    if position_ids.ndim != 2 or position_ids.shape[1] != 3:
        raise ValueError("position_ids must be [tokens,3] in time,height,width order")
    if inv_freq.ndim != 1 or inv_freq.numel() == 0:
        raise ValueError("inv_freq must be a non-empty vector")
    pos = position_ids.float()
    freq = inv_freq.to(device=pos.device, dtype=torch.float32)
    angles = torch.cat([pos[:, i:i + 1] * freq[None, :] for i in range(3)], dim=1).T.contiguous()
    cos, sin = torch.cos(angles), torch.sin(angles)
    pe = torch.empty((2, 2, angles.shape[0], angles.shape[1]), dtype=torch.float32, device=angles.device)
    pe[0, 0], pe[0, 1], pe[1, 0], pe[1, 1] = cos, sin, -sin, cos
    return pe


def prepare_h3_unconditional_input(
    refined_context: Any, packed_input: Any, text_tags: Any, inv_freq: Any,
    video_patch_weight: Any, audio_patch_weight: Any, *,
    latent_shape_wht: tuple[int, int, int], audio_length: int,
    video_t: float, audio_t: float,
    video_channels: int = 24, audio_channels: int = 32,
    patch: tuple[int, int, int] = (1, 2, 2),
    video_patch_bias: Any | None = None, audio_patch_bias: Any | None = None,
    audio_model_scale_override: float | None = None,
) -> H3InputSequence:
    """Project target latents and assemble no-condition [text,audio,video] tokens.

    packed_input is flat GGML sampler data: video W,H,T,Cv followed by audio
    L,stereo,Ca. trailing sampler padding is ignored. Projection weights use
    Torch Linear layout [out,in].
    """
    import torch
    import torch.nn.functional as F
    from h3_io_ops import patchify_video_3d, pack_audio_rows
    if refined_context.ndim != 3 or refined_context.shape[0] != 1:
        raise ValueError("refined_context must be [1,text_tokens,hidden]")
    text_tokens, hidden = map(int, refined_context.shape[1:])
    tags = text_tags.reshape(-1)
    if tags.numel() != text_tokens or not bool(((tags >= 0) & (tags <= 2)).all()):
        raise ValueError("text_tags must contain one H3 source tag in [0,2] per token")
    width, height, frames = map(int, latent_shape_wht)
    pt, ph, pw = map(int, patch)
    if min(width, height, frames, audio_length, video_channels, audio_channels, pt, ph, pw) <= 0:
        raise ValueError("latent and patch dimensions must be positive")
    if frames % pt or height % ph or width % pw:
        raise ValueError("latent dimensions must divide evenly by H3 patch size")
    flat = packed_input.reshape(-1)
    video_count, audio_count = width * height * frames * video_channels, audio_length * 2 * audio_channels
    if flat.numel() < video_count + audio_count:
        raise ValueError("packed sampler input is shorter than the video/audio payload")
    video = flat[:video_count].reshape(1, video_channels, frames, height, width).contiguous()
    audio = flat[video_count:video_count + audio_count].reshape(1, audio_channels, 2, audio_length).contiguous()
    video_rows, audio_rows = patchify_video_3d(video, patch), pack_audio_rows(audio)
    if tuple(video_patch_weight.shape) != (hidden, int(video_rows.shape[-1])):
        raise ValueError("video patch projection weight shape mismatch")
    if tuple(audio_patch_weight.shape) != (hidden, audio_channels):
        raise ValueError("audio patch projection weight shape mismatch")
    if video_patch_weight.shape[0] != hidden or audio_patch_weight.shape[0] != hidden:
        raise ValueError("patch projection output width must match refined context")
    video_emb = F.linear(video_rows, video_patch_weight, video_patch_bias)
    sigma_v, sigma_a = 1.0 - float(video_t), 1.0 - float(audio_t)
    if not (0.0 < sigma_v <= 1.0 and 0.0 < sigma_a <= 1.0):
        raise ValueError("H3 denoiser timestep must map to positive video/audio sigma")
    audio_model_scale = (sigma_a / sigma_v if audio_model_scale_override is None
                         else float(audio_model_scale_override))
    if not 0.0 < audio_model_scale <= 1.0:
        raise ValueError("H3 audio input scale must be positive and at most one")
    # MiniMaxH3Runner::build_graph scales the sampler audio carrier by
    # sigma_a/sigma_v before constructing audio patch rows; video is unscaled.
    audio_model_input = audio * audio_model_scale
    audio_rows = pack_audio_rows(audio_model_input)
    audio_emb = F.linear(audio_rows, audio_patch_weight, audio_patch_bias)
    assembled = torch.cat((refined_context, audio_emb, video_emb), dim=1)
    pos, times, seq, mods = build_unconditional_positions(
        text_tokens, audio_length, height, width, frames // pt,
        video_t, audio_t, text_tags=tags, device=assembled.device,
    )
    if int(assembled.shape[1]) != int(pos.shape[0]):
        raise AssertionError("assembled embeddings and H3 position lengths differ")
    vrow, arow = times.index(float(video_t)), times.index(float(audio_t))
    return H3InputSequence(
        assembled, video, audio, audio_model_scale, video_rows, audio_rows, video_emb, audio_emb,
        pos, build_h3_rope_pe(pos, inv_freq), times, seq, mods,
        {"start": text_tokens + 2 * audio_length, "end": int(assembled.shape[1]), "modulation_row": vrow},
        {"start": text_tokens, "end": text_tokens + 2 * audio_length, "modulation_row": arow},
    )


def prepare_h3_reference_input(
    refined_context: Any,
    packed_input: Any,
    text_tags: Any,
    inv_freq: Any,
    video_patch_weight: Any,
    audio_patch_weight: Any,
    *,
    condition_latents: Any,
    **kwargs: Any,
) -> H3InputSequence:
    """Bind this T2V lane to the unconditional text/audio/video input layout."""
    if condition_latents:
        raise ValueError("Larry T2V544 does not accept condition or reference latents")
    return prepare_h3_unconditional_input(
        refined_context, packed_input, text_tags, inv_freq,
        video_patch_weight, audio_patch_weight, **kwargs)

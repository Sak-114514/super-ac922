"""Minimal CPU-testable schedule and AdaLN contract for Larry v4-600 EMA.

The pinned author implementation remains the reference producer. Native H3
consumers can call these helpers after loading the exact author scheduler curve
and the 51 matched A/B pairs. This module does not load weights or run CUDA.
"""
from __future__ import annotations

from typing import Any, Mapping


def author_simple_av_schedule(
    model_sigmas: Any,
    nfe: int,
    *,
    shift_video: float,
    shift_audio: float,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the pinned BasicScheduler(simple) ladder and native AV contexts.

    `model_sigmas` is the actual loaded ModelSamplingAV `sigmas` buffer. The
    author SimpleScheduler indexes that 1000-entry shifted video ladder; using
    it directly preserves the model's configured video shift. Native dual
    clocks then derive audio sigma from the same F32 model timestep, matching
    MiniMaxH3.forward and the author's `_unique_t` path.
    """
    import torch

    if type(nfe) is not int or not 2 <= nfe <= 32:
        raise ValueError("NFE must be an integer from 2 through 32")
    if not (0.0 < float(shift_video) and 0.0 < float(shift_audio)):
        raise ValueError("video/audio shifts must be positive")
    source = torch.as_tensor(model_sigmas, dtype=torch.float32, device="cpu").reshape(-1)
    if source.numel() != 1000:
        raise ValueError("pinned ModelSamplingAV uses the 1000-point flow ladder")

    # This is the pinned comfy.samplers.simple_scheduler indexing, including
    # int truncation and FloatTensor output semantics.
    spacing = len(source) / nfe
    video = [float(source[-(1 + int(i * spacing))]) for i in range(nfe)] + [0.0]
    video_f32 = torch.tensor(video, dtype=torch.float32, device="cpu")
    # ModelSamplingAV.timestep() multiplies the scheduler sigma by its
    # multiplier before MiniMaxH3.forward divides by 1000 again. Retain both
    # float32 roundings because `_unique_t` does the same conversion.
    timestep = video_f32[:-1] * 1000.0
    sigma_v = (timestep.flatten() / 1000.0).float().clamp(min=1e-6)
    # Inline the pinned MiniMaxH3.time_shift_sigma tensor operation order.
    base = sigma_v / (float(shift_video) + sigma_v * (1.0 - float(shift_video)))
    sigma_a = float(shift_audio) * base / (1.0 + (float(shift_audio) - 1.0) * base)
    audio = [float(value) for value in sigma_a] + [0.0]

    request_payload = {} if payload is None else payload
    refs = request_payload.get("refs") or ()
    contexts = []
    for index in range(nfe):
        sv = sigma_v[index]
        sa = sigma_a[index]
        tv = float(1.0 - sv)
        ta = float(1.0 - sa)
        unique = {tv, ta}
        if (request_payload.get("keyframes")
                or any(ref.get("kind") == "image" for ref in refs)):
            unique.add(max(tv, float(request_payload.get("visual_cond_noise_aug", 0.999))))
        if any(ref.get("kind") == "audio" and ref.get("ref_audio_t", 0) > 0
               for ref in refs):
            unique.add(max(ta, float(request_payload.get("audio_cond_noise_aug", 1.0))))
        contexts.append({
            "step_index": index + 1,
            "sigma_video": float(video_f32[index]),
            "sigma_video_model": float(sv),
            "sigma_audio": float(sa),
            "audio_preprojection_scale": float(sa / sv),
            "audio_carrier_scale": float(shift_video / shift_audio),
            "video_model_timestep": float(timestep[index]),
            "audio_model_timestep": float(sa * 1000.0),
            "h3_video_time": tv,
            "h3_audio_time": ta,
            "author_unique_t": tuple(sorted(unique)),
        })
    return {
        "nfe": nfe,
        "video_sigmas": tuple(video),
        "audio_sigmas": tuple(audio),
        "contexts": tuple(contexts),
        "terminal_zero_is_boundary_only": True,
    }


def author_curve_rows(adaln_t_table: Any, timestep_rows: tuple[float, ...] | list[float]) -> Any:
    """Mirror MiniMaxH3._forward's torch.lerp of the native 8-D table."""
    import torch

    if adaln_t_table.ndim != 2 or int(adaln_t_table.shape[1]) != 8:
        raise ValueError("H3 AdaLN curve table must have shape [rows,8]")
    table = adaln_t_table.to(dtype=torch.float32)
    times = torch.tensor(timestep_rows, dtype=torch.float32, device=table.device)
    position = times.clamp(0.0, 1.0) * (table.shape[0] - 1)
    low = position.floor().long().clamp(max=table.shape[0] - 2)
    return torch.lerp(table[low], table[low + 1], (position - low).unsqueeze(1))


def author_larry_adaln_delta_rows(
    timestep_rows: tuple[float, ...] | list[float],
    adaln_t_table: Any,
    silu_t_emb_grid: Any,
    lora_a: Any,
    lora_b: Any,
    *,
    strength: float = 1.0,
    apply_silu: bool = False,
    context_dtype: Any = None,
    output_dtype: Any = None,
    curve_temb: Any = None,
) -> Any:
    """Return the author's low-rank AdaLN correction before native reshaping.

    For the inspected curve-form H3 checkpoint, `apply_silu=False` and both
    the AdaLN table and SiLU grid have 1025 rows. In that selected branch the
    author uses `cdist(t_emb, adaln_t_table).argmin()` to choose a 2688-wide
    SiLU-grid row. The interpolation branch is retained for the author's
    non-curve/missing-table mode and uses `_interp_egrid` semantics.

    Output is `[unique_timesteps, lora_B.out_features]`. Main DiT projections
    reshape it to `[M*3,6,5376]`; FinalLayer reshapes it to `[M,2,5376]`.
    Pass the checkpoint's original A/B tensors; B is multiplied by strength in
    its source dtype, as in `_inject_adaln_egrid`, before both are cast to the
    base projection output dtype.
    """
    import math
    import torch

    egrid = silu_t_emb_grid
    if egrid.ndim != 2 or int(egrid.shape[1]) != 2688:
        raise ValueError("Larry SiLU time-embedding grid must have width 2688")
    if not timestep_rows:
        raise ValueError("at least one AdaLN timestep row is required")
    device = egrid.device
    dtype = output_dtype or torch.float32
    times = torch.tensor(timestep_rows, dtype=torch.float32, device=device)

    if (not apply_silu and adaln_t_table is not None
            and int(adaln_t_table.shape[0]) == int(egrid.shape[0])):
        table = adaln_t_table.to(device=device, dtype=torch.float32)
        # Reuse the exact t_emb passed to the native baseline linear when it is
        # available; otherwise build the author's torch.lerp rows here.
        t_emb = (author_curve_rows(table, timestep_rows) if curve_temb is None
                 else curve_temb).to(device=device, dtype=torch.float32)
        if tuple(t_emb.shape) != (len(timestep_rows), int(table.shape[1])):
            raise ValueError("native curve embedding rows do not match time/table rows")
        row_index = torch.cdist(t_emb.detach().float(), table).argmin(dim=1)
        silu_rows = egrid.to(device)[row_index]
    else:
        n = int(egrid.shape[0])
        rows = []
        for t in timestep_rows:
            position = min(max(float(t), 0.0), 1.0) * (n - 1)
            low = min(int(math.floor(position)), n - 2)
            rows.append(torch.lerp(egrid[low].float(), egrid[low + 1].float(),
                                   position - low))
        silu_rows = torch.stack(rows)
        if context_dtype is not None:
            silu_rows = silu_rows.to(context_dtype)

    a = lora_a.to(device=device, dtype=dtype)
    # The author scales B at injection, before converting it to x.dtype.
    b = (lora_b * float(strength)).to(device=device, dtype=dtype)
    s = silu_rows.to(device=device, dtype=dtype)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or a.shape[1] != s.shape[1]:
        raise ValueError("Larry AdaLN A/B and SiLU embedding dimensions do not match")
    return (b @ (a @ s.T)).T.contiguous()

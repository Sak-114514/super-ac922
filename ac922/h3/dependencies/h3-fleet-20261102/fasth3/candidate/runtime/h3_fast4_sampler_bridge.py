"""Four-forward FastH3 Euler contract and experimental packed-Ref2VA bridge."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any, Callable

from h3_fast4_schedule import (
    AUDIO_SHIFT, NFE, TRAINED_GUIDANCE, VIDEO_SHIFT, FastH3StepContext,
    build_fast4_contract, build_fast4_contexts, euler_video_update,
    ref2va_packed_audio_carrier_update, ref2va_terminal_audio_rescale,
)

VIDEO_CHANNELS = 24

@dataclass(frozen=True)
class H3Fast4Result:
    packed_final_latent: Any
    contexts: tuple[FastH3StepContext, ...]
    video_sigma_boundaries: tuple[float, ...]
    audio_sigma_boundaries: tuple[float, ...]
    model_calls: int
    audio_roundtrip: dict[str, float | int | str]
    # FastVideo's native T2VA adapter isn't officially supported in Ref2VA.
    current_ref2va_quality_supported: bool = False


def _torch_for(value: Any):
    if type(value).__module__.split(".", 1)[0] != "torch":
        return None
    import torch
    return torch


def _flatten(value: Any) -> tuple[Any, tuple[int, ...]]:
    shape=tuple(int(d) for d in value.shape) if hasattr(value,"shape") else (len(value),)
    flat=value.reshape(-1) if hasattr(value,"reshape") else list(value)
    if hasattr(flat,"is_contiguous") and not flat.is_contiguous():
        flat=flat.contiguous()
    return flat,shape


def _copy_slice(flat: Any, start: int, end: int) -> Any:
    part=flat[start:end]
    return part.clone() if callable(getattr(part,"clone",None)) else list(part)


def _scale_audio(values: Any, scale: float) -> Any:
    torch=_torch_for(values)
    if torch is not None:
        return values.to(dtype=torch.float32)*float(scale)
    return [float(x)*float(scale) for x in values]


def _pack(video: Any, audio: Any, padding: Any, *, template: Any, shape: tuple[int,...]) -> Any:
    torch=_torch_for(template)
    if torch is not None:
        return torch.cat((video.reshape(-1),audio.reshape(-1),padding.reshape(-1))).reshape(shape)
    return list(video)+list(audio)+list(padding)


def official_minimax_h3_euler_update(sample: Any, dataward_velocity: Any, *,
                                     clean_time: float, sigma_grid: float,
                                     sigma_next: float) -> Any:
    """Execute MiniMaxH3Scheduler.step in source operation order.

    `clean_time` is the transformer's normalized t=1-sigma; sigma_grid is
    the independently shifted modality schedule.
    """
    sigma_from_time=1.0-float(clean_time)
    ratio=float(sigma_next)/float(sigma_grid)
    torch=_torch_for(sample)
    if torch is not None:
        if sample.dtype is not torch.float32 or dataward_velocity.dtype is not torch.float32:
            raise TypeError("the pinned Ref2VA candidate keeps FP32 sampler state and velocity")
        sigma_tensor=torch.scalar_tensor(sigma_from_time,dtype=torch.float32,device=sample.device)
        ratio_tensor=torch.scalar_tensor(ratio,dtype=torch.float32,device=sample.device)
        denoised=sample+sigma_tensor*dataward_velocity
        return ratio_tensor*sample+(1.0-ratio_tensor)*denoised
    if isinstance(sample,Real) and isinstance(dataward_velocity,Real):
        denoised=float(sample)+sigma_from_time*float(dataward_velocity)
        return ratio*float(sample)+(1.0-ratio)*denoised
    denoised=[float(x)+sigma_from_time*float(v) for x,v in zip(sample,dataward_velocity)]
    return [ratio*float(x)+(1.0-ratio)*float(x0) for x,x0 in zip(sample,denoised)]


def _official_euler(sample: Any, local_velocity: Any, *, clean_time: float,
                    sigma_current: float, sigma_next: float) -> Any:
    """Negate the local final-head convention before the official H3 Euler blend."""
    torch=_torch_for(sample)
    official_velocity=(-local_velocity if torch is not None
                       else [-float(v) for v in local_velocity])
    return official_minimax_h3_euler_update(sample,official_velocity,
            clean_time=clean_time,sigma_grid=sigma_current,sigma_next=sigma_next)

def _roundtrip_error(original_audio: Any, carrier_audio: Any, scale: float) -> dict[str,float|str]:
    """Measure F32 ``(Y / scale) * scale`` without replacing native Y in the state."""
    restored=_scale_audio(carrier_audio,scale)
    torch=_torch_for(original_audio)
    if torch is not None:
        ref=original_audio.to(dtype=torch.float32).reshape(-1)
        diff=restored.reshape(-1)-ref
        denom=ref.double().square().sum().sqrt().item()
        rel=(diff.double().square().sum().sqrt().item()/denom) if denom else 0.0
        return {"dtype":"float32","max_abs":float(diff.abs().max().item()),
                "relative_l2":float(rel)}
    ref=[float(x) for x in original_audio]
    diff=[float(x)-y for x,y in zip(restored,ref)]
    denom=math.sqrt(sum(x*x for x in ref))
    rel=(math.sqrt(sum(x*x for x in diff))/denom) if denom else 0.0
    return {"dtype":"python-double CPU oracle","max_abs":max(map(abs,diff),default=0.0),
            "relative_l2":rel}


def sample_h3_fast4(
    model_call: Callable[[Any,Any,FastH3StepContext],Any], initial_native_packed: Any, *,
    video_values: int, audio_values: int, video_channels: int = VIDEO_CHANNELS,
    step_callback: Callable[[FastH3StepContext,Any],None]|None = None,
) -> H3Fast4Result:
    """Run exactly four complete denoiser calls with independent video/audio sigmas.

    The callback ABI carries the old packed H3 adapter state, plus native packed
    modality input. ``raw_carrier`` temporarily contains U=Y/(sigma_a/sigma_v)
    because the existing Ref2VA builder multiplies that input by sigma_a/sigma_v.
    ``bridge_model_input`` retains the native Y. The model returns the local
    Ref2VA velocity whose two heads have had the official H3 data-ward sign
    negated in their output conversion. Internally the sampler stores native Y,
    independently applies the official video and audio Euler schedules, and
    returns native modality states without a terminal carrier rescale.

    This is a compatibility experiment for the current packed Ref2VA builder;
    it is not the native two-scheduler FastVideo T2VA execution path and carries
    no official Ref2VA four-step quality claim.
    """
    if not callable(model_call): raise TypeError("model_call must be callable")
    flat,shape=_flatten(initial_native_packed)
    total=int(flat.numel()) if callable(getattr(flat,"numel",None)) else len(flat)
    if (video_values<=0 or audio_values<=0 or video_channels<=0
            or video_channels>video_values or video_values+audio_values>total):
        raise ValueError("invalid native packed video/audio lengths")
    video=_copy_slice(flat,0,video_values)
    native_audio=_copy_slice(flat,video_values,video_values+audio_values)
    padding=_copy_slice(flat,video_values+audio_values,total)
    contract=build_fast4_contract();contexts=build_fast4_contexts()
    video_sigmas=tuple(float(x) for x in contract["video_sigma_boundaries"])
    audio_sigmas=tuple(float(x) for x in contract["audio_sigma_boundaries"])
    roundtrip=[]
    for index,ctx in enumerate(contexts):
        if ctx.step_index!=index+1 or ctx.sigma_video!=video_sigmas[index] or ctx.sigma_audio!=audio_sigmas[index]:
            raise ValueError("FastH3 context differs from the pinned five-point/two-shift schedule")
        if (video_sigmas[index]<=0.0 or audio_sigmas[index]<=0.0
                or not 0.0<=ctx.video_clean_time<=1.0 or not 0.0<=ctx.audio_clean_time<=1.0):
            raise ValueError("invalid denoiser sigma or H3 clean-time input")
        # One local SDC++ Ref2VA builder multiplies the audio carrier by this
        # ratio before patchification. Keep Y native in the bridge argument and
        # regenerate only the adapter-facing raw carrier U for each call.
        carrier_audio=_scale_audio(native_audio,1.0/ctx.audio_preprojection_scale)
        raw_carrier=_pack(video,carrier_audio,padding,template=initial_native_packed,shape=shape)
        native_model_input=_pack(video,native_audio,padding,template=initial_native_packed,shape=shape)
        roundtrip.append(_roundtrip_error(native_audio,carrier_audio,ctx.audio_preprojection_scale))
        local_velocity=model_call(raw_carrier,native_model_input,ctx)
        v_count=video_values; a_end=video_values+audio_values
        velocity_flat=local_velocity.reshape(-1) if callable(getattr(local_velocity,"reshape",None)) else list(local_velocity)
        velocity_n=int(velocity_flat.numel()) if callable(getattr(velocity_flat,"numel",None)) else len(velocity_flat)
        if velocity_n!=total: raise ValueError("FastH3 velocity must match the packed state shape")
        local_video=_copy_slice(velocity_flat,0,v_count)
        local_audio=_copy_slice(velocity_flat,v_count,a_end)
        video_next=_official_euler(video,local_video,clean_time=ctx.video_clean_time,
                                   sigma_current=video_sigmas[index],sigma_next=video_sigmas[index+1])
        audio_next=_official_euler(native_audio,local_audio,clean_time=ctx.audio_clean_time,
                                   sigma_current=audio_sigmas[index],sigma_next=audio_sigmas[index+1])
        video,native_audio=video_next,audio_next
        native_state=_pack(video,native_audio,padding,template=initial_native_packed,shape=shape)
        if step_callback is not None:step_callback(ctx,native_state)
    if len(roundtrip)!=NFE:raise AssertionError("FastH3 Preview v1 requires four Euler/model calls")
    audio_errors={"calls":len(roundtrip),"semantics":"FP32 U=Y/r; builder reconstruction U*r; measurement, not a tolerance claim","max_abs":max(float(x['max_abs']) for x in roundtrip),"relative_l2_max":max(float(x['relative_l2']) for x in roundtrip),"per_call":roundtrip}
    final=_pack(video,native_audio,padding,template=initial_native_packed,shape=shape)
    return H3Fast4Result(final,contexts,video_sigmas,audio_sigmas,NFE,audio_errors)

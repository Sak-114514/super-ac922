"""Resident wrapper for the official four-call schedule bridge."""
from __future__ import annotations
from typing import Any, Callable
from h3_fast4_sampler_bridge import H3Fast4Result,FastH3StepContext,sample_h3_fast4

ModelCall=Callable[[Any,Any,FastH3StepContext],Any]
StepCallback=Callable[[FastH3StepContext,Any],None]

def run_resident_h3_fast4(model_call:ModelCall,initial_native_packed:Any,*,
                          video_values:int,audio_values:int,video_channels:int=24,
                          step_callback:StepCallback|None=None)->H3Fast4Result:
    """Keep native video X/audio Y in the sampler cursor across four forwards."""
    if not callable(model_call) or not hasattr(initial_native_packed,"shape"):
        raise TypeError("resident FastH3 sampler requires a tensor state and callable model")
    current={"native":initial_native_packed,"next":1}
    def call(raw_carrier:Any,bridge_model_input:Any,context:FastH3StepContext)->Any:
        if context.step_index!=current["next"]:
            raise RuntimeError(f"FastH3 cursor expects step {current['next']}, got {context.step_index}")
        return model_call(raw_carrier,bridge_model_input,context)
    def after(context:FastH3StepContext,state:Any)->None:
        current["native"]=state
        current["next"]+=1
        if step_callback is not None:step_callback(context,state)
    result=sample_h3_fast4(call,current["native"],video_values=video_values,
                           audio_values=audio_values,video_channels=video_channels,
                           step_callback=after)
    if result.model_calls!=4 or current["next"]!=5:
        raise AssertionError("resident FastH3 schedule did not execute four Euler/model calls")
    return result

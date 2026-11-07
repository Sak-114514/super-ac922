"""Portrait-t2v shadow of the shared ``h3_i2v_input_sequence`` (2026-11-02).

Lane-fork-local module (the resident daemon's module search order puts this
directory first, so the resident probes' ``from h3_i2v_input_sequence import
prepare_h3_reference_input`` resolves HERE). The shared tree is never touched.

Behavior:
  * non-empty ``condition_latents`` -> the SHARED reference-input builder,
    byte-identical call-through (every existing ref2v bundle keeps its exact
    behavior; the shared module is loaded from its original file).
  * EMPTY ``condition_latents`` (the t2v variant: ref-latents.json carries
    ``"references": []`` and the condition is the pure-TE text token stream)
    -> the shared ``prepare_h3_unconditional_input``, i.e. the no-condition
    [text, audio, video] assembly the production sampler validated against
    (the same builder the shared reference module documents as its mirror).
    With no reference blocks the condition timestep row is omitted, exactly
    matching the shared no-condition layout builder.
"""
import importlib.util
import sys
from pathlib import Path

_SHARED_FILE = Path(
    "/home/debian/h3-i2v-entry-20261030/probe/h3_i2v_input_sequence.py")

_spec = importlib.util.spec_from_file_location(
    "_h3_i2v_input_sequence_shared_real", _SHARED_FILE)
_shared = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _shared
_spec.loader.exec_module(_shared)

VISUAL_COND_TIMESTEP = _shared.VISUAL_COND_TIMESTEP
build_reference_positions = _shared.build_reference_positions
prepare_h3_reference_input__shared = _shared.prepare_h3_reference_input


def prepare_h3_reference_input(refined_context, packed_input, text_tags,
                               inv_freq, video_patch_weight,
                               audio_patch_weight, *, condition_latents,
                               **kwargs):
    if condition_latents:
        if "audio_model_scale_override" in kwargs:
            from h3_i2v_input_sequence_author import prepare_h3_reference_input as author_input
            return author_input(
                refined_context, packed_input, text_tags, inv_freq,
                video_patch_weight, audio_patch_weight,
                condition_latents=condition_latents, **kwargs)
        return prepare_h3_reference_input__shared(
            refined_context, packed_input, text_tags, inv_freq,
            video_patch_weight, audio_patch_weight,
            condition_latents=condition_latents, **kwargs)
    from h3_input_sequence import prepare_h3_unconditional_input
    return prepare_h3_unconditional_input(
        refined_context, packed_input, text_tags, inv_freq,
        video_patch_weight, audio_patch_weight, **kwargs)

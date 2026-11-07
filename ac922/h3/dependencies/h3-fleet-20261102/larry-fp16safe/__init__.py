"""V100 safe numeric path for this private Larry H3 workflow."""
from __future__ import annotations

import types
from typing import Any

from . import fp16safe_native as _safe


class LarryFP16SafeDiagnosticComplete(RuntimeError):
    """Expected early stop after one finite model forward, before sampling."""


def _tensor_leaves(value: Any, path: str):
    import torch
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _tensor_leaves(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _tensor_leaves(item, f"{path}.{key}")


def _finite_report(value: Any, path: str):
    import torch
    report = []
    for name, tensor in _tensor_leaves(value, path):
        finite = torch.isfinite(tensor)
        bad = not bool(finite.all().item())
        report.append({"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                       "finite": not bad,
                       "max_abs_finite": float(tensor.detach().abs().max().item())
                           if tensor.numel() and not bad else None})
    return report


def _keep_raw_text_fp32(base):
    """Refine before native extra_conds' FP16 cast, preserving its other payloads."""
    import torch
    # Bind the class implementation to this clone, never a method captured from
    # an earlier cached model. Native preprocess_text_embeds skips hidden-width
    # inputs, so the expensive refiner still executes exactly once.
    native_extra = type(base).extra_conds.__get__(base, type(base))

    def extra_conds(self, **kwargs):
        cross = kwargs.get('cross_attn')
        diffusion = self.diffusion_model
        if cross is not None and cross.shape[-1] != diffusion.hidden_size:
            raw = cross.to(device=kwargs['device'], dtype=torch.float32)
            if not bool(torch.isfinite(raw).all()):
                raise RuntimeError('non-finite raw ClipProj condition')
            refined = diffusion.preprocess_text_embeds(raw)
            converted = refined.to(dtype=self.get_dtype_inference())
            if not bool(torch.isfinite(refined).all() and torch.isfinite(converted).all()):
                raise RuntimeError('non-finite text refiner result or downstream cast')
            kwargs = dict(kwargs, cross_attn=converted)
        return native_extra(**kwargs)

    base.extra_conds = types.MethodType(extra_conds, base)


class MiniMaxH3LarryFP16Safe(_safe.MiniMaxH3FP16Safe):
    """Clone the safe tree before Larry attaches hooks, then check every result."""

    @classmethod
    def INPUT_TYPES(cls):
        definitions = super().INPUT_TYPES()
        definitions["optional"]["probe_forward_only"] = (
            "BOOLEAN", {"default": False,
                        "tooltip": "Diagnostic: run one complete H3 forward and stop before another sample step."})
        return definitions

    def patch(self, model, debug_nan=False, profile=False, probe_forward_only=False):
        import json
        import torch

        patched = super().patch(model, debug_nan=debug_nan, profile=profile)[0]
        inner = getattr(patched, "model", None)
        if (inner is not None and hasattr(inner, 'extra_conds')
                and hasattr(getattr(inner, 'diffusion_model', None), 'preprocess_text_embeds')):
            _keep_raw_text_fp32(inner)
        models = [m for m in inner.modules() if type(m).__name__ == "MiniMaxH3Model"] \
            if inner is not None else []
        if len(models) != 1:
            raise RuntimeError("FP16Safe diagnostic requires one native MiniMaxH3Model")
        diffusion = models[0]
        original_forward = diffusion.forward
        probe = {"calls": 0}

        def one_forward(self, *args, **kwargs):
            if probe_forward_only and probe["calls"]:
                raise RuntimeError("FP16Safe diagnostic cannot run more than one H3 forward")
            probe["calls"] += 1
            inputs = {
                "video_audio_latents": args[0] if args else kwargs.get("x"),
                "context": args[2] if len(args) > 2 else kwargs.get("context"),
                "reference_conditions": kwargs.get("minimax_payload"),
            }
            input_report = ({k: _finite_report(v, k) for k, v in inputs.items()}
                            if probe["calls"] == 1 else {})
            input_bad = [r["name"] for rows in input_report.values() for r in rows if not r["finite"]]
            if input_bad:
                print("[LARRY_FP16SAFE_PROBE] " + json.dumps(
                    {"PASS": False, "stage": "denoiser_inputs", "inputs": input_report},
                    sort_keys=True), flush=True)
                raise RuntimeError("non-finite denoiser input at " + input_bad[0])

            output = original_forward(*args, **kwargs)
            output_report = _finite_report(output, "denoised")
            output_bad = [r["name"] for r in output_report if not r["finite"]]
            print("[LARRY_FP16SAFE_PROBE] " + json.dumps(
                {"PASS": not output_bad, "stage": "one_complete_denoiser_forward"
                    if probe_forward_only else "denoiser_forward",
                 "call": probe["calls"],
                 "inputs": input_report, "outputs": output_report,
                 "FP32_residual": True, "TensorCore_input": "FP16"},
                sort_keys=True), flush=True)
            if output_bad:
                raise RuntimeError("non-finite denoiser output at " + output_bad[0])
            if probe_forward_only:
                raise LarryFP16SafeDiagnosticComplete(
                    "one finite H3 forward completed; stopped before the next sampling step")
            return output

        diffusion.forward = types.MethodType(one_forward, diffusion)
        return (patched,)


NODE_CLASS_MAPPINGS = {"MiniMaxH3LarryFP16Safe": MiniMaxH3LarryFP16Safe}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3LarryFP16Safe": "MiniMax H3 Larry FP16 Safe"}

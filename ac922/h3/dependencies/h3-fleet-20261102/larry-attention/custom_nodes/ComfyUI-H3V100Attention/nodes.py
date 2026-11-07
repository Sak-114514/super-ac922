"""Optional model-local H3 SM70 FlashAttention route."""
from __future__ import annotations

from .fa1_adapter import patch_model
from .fa1_lightvae import patch_lightvae


class MiniMaxH3V100FlashAttention:
    """Apply the verified D128 FA1 route to one H3 MODEL clone."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "MiniMaxH3Turbo"
    DESCRIPTION = (
        "Route unmasked FP16 H3 D128 MHA through the existing SM70 FlashAttention "
        "kernel. Unsupported H3 D128 masks, GQA, dtype, or device fail explicitly."
    )

    def patch(self, model):
        return (patch_model(model),)


class MiniMaxH3V100LightVAED64:
    """Route only this loaded H3 LightVAE decoder's D64 attention instances."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "patch"
    CATEGORY = "MiniMaxH3Turbo"
    DESCRIPTION = (
        "Apply SM70 D64 FlashAttention to this decoder-only LightVAE instance. "
        "Requires encoder=none; keeps FP16 input unchanged."
    )

    def patch(self, vae):
        return (patch_lightvae(vae),)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3V100FlashAttention": MiniMaxH3V100FlashAttention,
    "MiniMaxH3V100LightVAED64": MiniMaxH3V100LightVAED64,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3V100FlashAttention": "MiniMax H3 V100 FlashAttention",
    "MiniMaxH3V100LightVAED64": "MiniMax H3 V100 LightVAE D64",
}

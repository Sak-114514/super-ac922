"""Load only stock H3 video VAE encoder tensors for Ref2VA reference images."""
from __future__ import annotations

import json
from pathlib import Path


_KEEP_EXACT = {"latents_mean", "latents_std"}
_KEEP_PREFIXES = ("encoder.", "quant_conv.")
_H3_MARKER = "encoder.down.5.block.0.nin_shortcut.weight"


def _header(path: Path) -> dict:
    """Read only the Safetensors header; do not touch checkpoint payloads."""
    import struct
    with path.open("rb") as f:
        raw_size = f.read(8)
        if len(raw_size) != 8:
            raise ValueError("truncated Safetensors header length")
        size = struct.unpack("<Q", raw_size)[0]
        if size > min(path.stat().st_size - 8, 128 << 20):
            raise ValueError("invalid or oversized Safetensors header")
        return json.loads(f.read(size))


def select_encoder_keys(header: dict) -> tuple[str, ...]:
    """Select original encoder, quantizer, and latent-normalization tensors."""
    if _H3_MARKER not in header or "encoder.conv_in.weight" not in header:
        raise ValueError("checkpoint is not the stock H3 video VAE encoder")
    keys = tuple(sorted(k for k in header
                        if k in _KEEP_EXACT or k.startswith(_KEEP_PREFIXES)))
    required = {"encoder.conv_in.weight", "quant_conv.weight", "quant_conv.bias",
                "latents_mean", "latents_std"}
    if not required.issubset(keys):
        raise ValueError("original H3 encoder or latent normalization is incomplete")
    forbidden = [k for k in keys if k.startswith(("decoder.", "post_quant_conv."))]
    if forbidden:
        raise AssertionError("encoder filter retained decoder tensors")
    return keys


def encoder_payload_bytes(header: dict, keys: tuple[str, ...] | None = None) -> int:
    keys = select_encoder_keys(header) if keys is None else keys
    return sum(int(header[k]["data_offsets"][1] - header[k]["data_offsets"][0])
               for k in keys)


class H3OriginalEncoderVAELoader:
    """Return native H3 VAE metadata/model with the original encoder only."""
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        choices = [n for n in folder_paths.get_filename_list("vae")
                   if "minimax_h3_video_vae" in n.lower()]
        return {"required": {"vae_name": (choices,)}}

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "load"
    CATEGORY = "MiniMaxH3Turbo"
    DESCRIPTION = ("Load the original stock H3 image encoder only. The original "
                   "decoder is omitted because LightVAE supplies video decoding.")

    def load(self, vae_name: str):
        import comfy.sd
        import folder_paths
        from safetensors import safe_open

        path = Path(folder_paths.get_full_path_or_raise("vae", vae_name))
        meta = _header(path)
        keys = select_encoder_keys(meta)
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            state = {name: handle.get_tensor(name) for name in keys}
        if set(state) != set(keys):
            raise RuntimeError("filtered encoder tensor set changed while loading")
        model = comfy.sd.VAE(state)
        native = model.first_stage_model
        if (native is None or getattr(native, "encoder", None) is None
                or getattr(native, "quant_conv", None) is None
                or getattr(native, "decoder", None) is not None):
            raise RuntimeError("ComfyUI did not construct the expected encoder-only H3 VAE")
        model._h3_encoder_source = str(path)
        model._h3_encoder_source_payload_bytes = encoder_payload_bytes(meta, keys)
        return (model,)


NODE_CLASS_MAPPINGS = {"H3OriginalEncoderVAELoader": H3OriginalEncoderVAELoader}
NODE_DISPLAY_NAME_MAPPINGS = {"H3OriginalEncoderVAELoader": "H3 Original Ref2VA Encoder Only"}

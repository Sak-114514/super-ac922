import importlib.util
import json
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "custom_nodes/ComfyUI-H3EncoderOnlyVAE/vae_encoder_only.py"
spec = importlib.util.spec_from_file_location("h3_encoder_only", SOURCE)
module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def row(begin, end, shape=(1,), dtype="F16"):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": [begin,end]}


class EncoderFilterTests(unittest.TestCase):
    def test_only_original_encoder_latent_quant_and_normalization_are_kept(self):
        header = {
            "encoder.conv_in.weight": row(0,64,(128,3,3,3,3)),
            "encoder.down.5.block.0.nin_shortcut.weight": row(64,128),
            "encoder.norm_out.weight": row(128,132),
            "quant_conv.weight": row(132,136), "quant_conv.bias": row(136,140),
            "latents_mean": row(140,188,(24,)), "latents_std": row(188,236,(24,)),
            "post_quant_conv.weight": row(236,240),
            "decoder.transformer_blocks.0.scale1": row(240,244),
            "decoder.blocks.0.scale1": row(244,248),
        }
        keys = module.select_encoder_keys(header)
        self.assertEqual(keys, tuple(sorted(k for k in header
            if k.startswith(("encoder.","quant_conv.")) or k in ("latents_mean","latents_std"))))
        self.assertEqual(module.encoder_payload_bytes(header,keys), 236)
        self.assertNotIn("decoder.transformer_blocks.0.scale1",keys)
        self.assertNotIn("post_quant_conv.weight",keys)

    def test_rejects_wrong_vae_and_missing_encoder_or_normalization(self):
        for header in ({"decoder.weight": row(0,2)},
                       {"encoder.down.5.block.0.nin_shortcut.weight": row(0,2)},
                       {"encoder.conv_in.weight": row(0,2),
                        "encoder.down.5.block.0.nin_shortcut.weight": row(2,4)}):
            with self.assertRaisesRegex(ValueError,"stock H3|incomplete"):
                module.select_encoder_keys(header)

    def test_safetensors_header_reader_never_requires_payload_copy(self):
        import struct, tempfile
        header = {"encoder.conv_in.weight": row(0,64,(128,3,3,3,3)),
            "encoder.down.5.block.0.nin_shortcut.weight": row(64,128),
            "quant_conv.weight": row(128,132), "quant_conv.bias": row(132,136),
            "latents_mean": row(136,184,(24,)), "latents_std": row(184,232,(24,))}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"fixture.safetensors";data=json.dumps(header).encode()
            p.write_bytes(struct.pack("<Q",len(data))+data+b"\0"*232)
            loaded=module._header(p)
            keys=module.select_encoder_keys(loaded)
            self.assertEqual(module.encoder_payload_bytes(loaded,keys),232)


if __name__ == "__main__":
    unittest.main()

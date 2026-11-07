from pathlib import Path
import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "custom_nodes" / "ComfyUI-H3V100Attention"),
)
from fa1_lightvae import (
    UnsupportedLightVAEAttention,
    bhmd_to_comfy_output,
    patch_lightvae,
    patch_decoder_attention,
    validate_decoder,
    validate_d64_shape,
)


class FakeModule:
    def __init__(self, **children):
        self._modules = dict(children)
        self._parameters = {"weight": object()}
        self._buffers = {}
        self._non_persistent_buffers_set = set()

    def __getattr__(self, name):
        modules = self.__dict__.get("_modules", {})
        if name in modules:
            return modules[name]
        raise AttributeError(name)

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def __getitem__(self, index):
        return self._modules[str(index)]


class FakeAttention(FakeModule):
    def __init__(self):
        super().__init__()
        self.heads = 32
        self.dim_head = 64

        def original(query, key, value):
            return "original"

        self.attention = original


class FakeTensor:
    def __init__(self, shape, *, dtype, device="cuda:0", requires_grad=False, data=None):
        self.shape = shape
        self.ndim = len(shape)
        self.data = list(data) if data is not None else list(range(__import__("math").prod(shape)))
        self.dtype = dtype
        self.device = device
        self.requires_grad = requires_grad
        self.is_cuda = True

    def transpose(self, first, second):
        shape = list(self.shape)
        shape[first], shape[second] = shape[second], shape[first]
        result = [None] * len(self.data)

        def offset(index, dimensions):
            value = 0
            for coordinate, extent in zip(index, dimensions):
                value = value * extent + coordinate
            return value

        for b in range(shape[0]):
            for s in range(shape[1]):
                for h in range(shape[2]):
                    for d in range(shape[3]):
                        target = (b, s, h, d)
                        source = list(target)
                        source[first], source[second] = source[second], source[first]
                        result[offset(target, shape)] = self.data[offset(source, self.shape)]
        return FakeTensor(tuple(shape), dtype=self.dtype, device=self.device, data=result)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return FakeTensor(tuple(shape), dtype=self.dtype, device=self.device, data=self.data)


class LightVAEAttentionTests(unittest.TestCase):
    def test_comfy_node_package_imports_without_torch_or_cuda_init(self):
        package = Path(__file__).resolve().parents[1] / "custom_nodes" / "ComfyUI-H3V100Attention"
        name = "larry_h3_v100_fa1_cpu_import_test"
        spec = importlib.util.spec_from_file_location(
            name, package / "__init__.py", submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        self.assertIn("MiniMaxH3V100LightVAED64", module.NODE_CLASS_MAPPINGS)
        self.assertEqual(module.NODE_CLASS_MAPPINGS["MiniMaxH3V100LightVAED64"].RETURN_TYPES, ("VAE",))

    def test_verified_bhmd_shape_and_rejects_gqa_or_causal(self):
        qkv = (1, 32, 257, 64)
        validate_d64_shape(qkv, qkv, qkv, heads=32, dim_head=64, causal=False)
        with self.assertRaisesRegex(UnsupportedLightVAEAttention, "self-attention"):
            validate_d64_shape(qkv, (1, 8, 257, 64), (1, 8, 257, 64), 32, 64)
        with self.assertRaisesRegex(UnsupportedLightVAEAttention, "noncausal"):
            validate_d64_shape(qkv, qkv, qkv, 32, 64, causal=True)

    def test_flash_bhmd_result_matches_native_comfy_flatten_order(self):
        # BHSD values: heads 0=[0..3], head 1=[10..13].
        out = FakeTensor(
            (1, 2, 2, 2), dtype="fp16", data=[0, 1, 2, 3, 10, 11, 12, 13]
        )
        result = bhmd_to_comfy_output(out)
        self.assertEqual(result.shape, (1, 2, 4))
        self.assertEqual(result.data, [0, 1, 10, 11, 2, 3, 12, 13])

    def test_patch_is_instance_scoped_saves_original_and_leaves_peer_untouched(self):
        attention = FakeAttention()
        block = FakeModule(attn=attention, norm=object())
        blocks = FakeModule()
        blocks._modules["0"] = block
        decoder = FakeModule(transformer_blocks=blocks, x_embedder=object())
        model = FakeModule(decoder=decoder, encoder=object())
        peer_attention = FakeAttention()
        peer_blocks = FakeModule()
        peer_blocks._modules["0"] = FakeModule(attn=peer_attention)
        peer_model = FakeModule(decoder=FakeModule(transformer_blocks=peer_blocks))
        weight_before = attention._parameters["weight"]
        calls = []

        def fake_flash(q, k, v, *, causal):
            calls.append((q, k, v, causal))
            return q

        original_method = attention.attention
        count = patch_decoder_attention(model, [(0, attention)], fake_flash)
        self.assertIs(model.decoder.transformer_blocks[0].attn, attention)
        self.assertIs(attention._h3_v100_d64_fa1_original_attention, original_method)
        self.assertIs(attention._parameters["weight"], weight_before)
        self.assertIs(peer_model.decoder.transformer_blocks[0].attn.attention,
                      peer_attention.attention)
        self.assertEqual(count, 1)

        torch_stub = types.SimpleNamespace(
            float16=object(),
            cuda=types.SimpleNamespace(get_device_capability=lambda _device: (7, 0)),
            nan_to_num=lambda tensor: tensor,
        )
        dtype = torch_stub.float16
        qkv = FakeTensor((1, 32, 257, 64), dtype=dtype)
        with patch.dict(sys.modules, {"torch": torch_stub}):
            result = attention.attention(qkv, qkv, qkv)
        self.assertEqual(result.shape, (1, 257, 32 * 64))
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0][3])

    def test_same_loader_instance_is_idempotent_and_peer_vae_isolated(self):
        class FakeH3VAE(FakeModule):
            def __init__(self, decoder):
                super().__init__(decoder=decoder)
                self.noncausal = False

        def make_vae():
            attn = FakeAttention()
            blocks = FakeModule()
            blocks._modules["0"] = FakeModule(attn=attn)
            stage = FakeH3VAE(FakeModule(transformer_blocks=blocks))
            return types.SimpleNamespace(
                use_decoder=True,
                use_encoder=False,
                base_vae=object(),
                first_stage_model=stage,
            ), attn

        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        ldm = types.ModuleType("comfy.ldm")
        ldm.__path__ = []
        minimax = types.ModuleType("comfy.ldm.minimax")
        minimax.__path__ = []
        vae_module = types.ModuleType("comfy.ldm.minimax.vae")
        vae_module.MiniMaxH3VideoVAE = FakeH3VAE
        comfy.ldm = ldm
        ldm.minimax = minimax
        minimax.vae = vae_module
        vae1, attn1 = make_vae()
        vae2, attn2 = make_vae()
        stage1 = vae1.first_stage_model
        weight1 = attn1._parameters["weight"]
        base_vae1 = vae1.base_vae
        original1 = attn1.attention
        original2 = attn2.attention
        with patch.dict(sys.modules, {
            "comfy": comfy,
            "comfy.ldm": ldm,
            "comfy.ldm.minimax": minimax,
            "comfy.ldm.minimax.vae": vae_module,
        }), patch("fa1_lightvae._checked_attention", return_value=lambda q, k, v, **_kw: q):
            self.assertIs(patch_lightvae(vae1), vae1)
            self.assertIs(vae1.first_stage_model, stage1)
            self.assertIs(vae1.base_vae, base_vae1)
            self.assertIs(attn1._parameters["weight"], weight1)
            patched = vae1.first_stage_model.decoder.transformer_blocks[0].attn.attention
            self.assertIs(patch_lightvae(vae1), vae1)
            self.assertIs(vae1.first_stage_model.decoder.transformer_blocks[0].attn.attention, patched)
            self.assertTrue(vae1._h3_v100_d64_fa1)
            self.assertIs(vae1.first_stage_model.decoder.transformer_blocks[0].attn._h3_v100_d64_fa1_original_attention, original1)
            self.assertIs(vae2.first_stage_model.decoder.transformer_blocks[0].attn.attention, original2)

    def test_validate_rejects_model_without_decoder_blocks(self):
        model = FakeModule(decoder=FakeModule(transformer_blocks=FakeModule()))
        with self.assertRaisesRegex(UnsupportedLightVAEAttention, "block list"):
            validate_decoder(model)

    def test_rejects_non_fp16_without_casting_inputs(self):
        attention = FakeAttention()
        block = FakeModule(attn=attention)
        blocks = FakeModule()
        blocks._modules["0"] = block
        model = FakeModule(decoder=FakeModule(transformer_blocks=blocks))
        patch_decoder_attention(model, [(0, attention)], lambda q, k, v, **_kwargs: q)
        torch_stub = types.SimpleNamespace(
            float16=object(),
            cuda=types.SimpleNamespace(get_device_capability=lambda _device: (7, 0)),
            nan_to_num=lambda tensor: tensor,
        )
        q = FakeTensor((1, 32, 17, 64), dtype=object())
        with patch.dict(sys.modules, {"torch": torch_stub}):
            with self.assertRaisesRegex(UnsupportedLightVAEAttention, "FP16"):
                attention.attention(q, q, q)


if __name__ == "__main__":
    unittest.main()

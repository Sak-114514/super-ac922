"""Use the real Comfy bypass injector on CPU to test FP16Safe tree-clone order."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pathlib
import sys
import unittest
try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"PyTorch is not installed in this local executor: {exc}")
from torch import nn

COMFY = pathlib.Path("/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI")
if COMFY.is_dir():
    sys.path.insert(0, str(COMFY))
sys.argv = ["lora-bypass-clone-test", "--cpu", "--disable-triton-backend"]
import comfy.options
comfy.options.enable_args_parsing()

try:
    from comfy.model_patcher import ModelPatcher
    import comfy.model_management
    from comfy.weight_adapter.bypass import BypassInjectionManager
    from comfy.weight_adapter.lora import LoRAAdapter
except (ImportError, RuntimeError) as exc:
    raise unittest.SkipTest(f"real pinned Comfy CPU runtime unavailable: {exc}")

from fp16safe_native import _structure_clone
comfy.model_management.get_torch_device = lambda: torch.device("cpu")


class TargetLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(2), requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv_proj = TargetLinear()


class TinyH3(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block()])
        self.token_refiner = nn.ModuleList([nn.Module(), nn.Module()])
        for attention in self.token_refiner:
            attention.heads = 56
            attention.head_dim = 128

    def forward(self, x):
        return self.blocks[0].attn.qkv_proj(x)


class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = TinyH3()

    def forward(self, x):
        return self.diffusion_model(x)


def patcher(model):
    cpu = torch.device("cpu")
    return ModelPatcher(model, load_device=cpu, offload_device=cpu)


def add_lora_injection(model_patcher):
    manager = BypassInjectionManager()
    adapter = LoRAAdapter(
        ["mini-test"],
        (torch.tensor([[0.0], [1.0]]),
         torch.tensor([[1.0, 0.0]]),
         1.0, None, None, None),
    )
    manager.add_adapter("diffusion_model.blocks.0.attn.qkv_proj.weight", adapter, strength=1.0)
    injections = manager.create_injections(model_patcher.model)
    model_patcher.set_injections("bypass_lora", injections)
    return manager


class BypassCloneOrderTests(unittest.TestCase):
    def test_real_refiner_geometry_gets_scoped_callback_without_transformer_options(self):
        sys.path.insert(0, str(pathlib.Path(__file__).parent.parent /
            'larry-attention/custom_nodes/ComfyUI-H3V100Attention'))
        from fa1_adapter import patch_model
        original = patcher(BaseModel())
        unrelated = patcher(BaseModel())
        cloned = patch_model(original)
        modules = list(cloned.model.diffusion_model.token_refiner)
        self.assertEqual(len(modules), 2)
        self.assertTrue(all(callable(getattr(m, '_larry_v100_attention', None)) for m in modules))
        self.assertIs(modules[0]._larry_v100_attention, modules[1]._larry_v100_attention)
        self.assertTrue(all(not hasattr(m, '_larry_v100_attention')
                            for m in unrelated.model.diffusion_model.token_refiner))

    def test_safe_clone_must_precede_injection_to_keep_lora_active(self):
        x = torch.tensor([[2.0, 3.0]])
        # Reproduces the bad order: the injection closure owns the original
        # module object, while FP16Safe subsequently replaces the model tree.
        wrong = patcher(BaseModel())
        add_lora_injection(wrong)
        wrong.model.diffusion_model = _structure_clone(wrong.model.diffusion_model)
        wrong.inject_model()
        wrong_output = wrong.model.diffusion_model(x)

        # Correct order: clone first, then the real BypassInjectionManager
        # resolves each LoRA target from that exact model tree.
        right = patcher(BaseModel())
        right.model.diffusion_model = _structure_clone(right.model.diffusion_model)
        add_lora_injection(right)
        right.inject_model()
        right_output = right.model.diffusion_model(x)

        self.assertTrue(torch.equal(wrong_output, x))
        self.assertTrue(torch.equal(right_output, torch.tensor([[2.0, 5.0]])))
        self.assertIsNot(wrong.injections["bypass_lora"][0], right.injections["bypass_lora"][0])


if __name__ == "__main__":
    unittest.main()

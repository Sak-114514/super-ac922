"""CPU behavior checks of the normal and one-forward numerical guards."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
sys.path.insert(0, '/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI')
sys.argv = ['finite-gates', '--cpu', '--disable-triton-backend']
import comfy.options
comfy.options.enable_args_parsing()
source = Path(__file__).parent
spec = importlib.util.spec_from_file_location('larry_safe_test', source / '__init__.py',
                                            submodule_search_locations=[str(source)])
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
spec.loader.exec_module(module)


def make_patcher(output_bad=False):
    class MiniMaxH3Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.calls = 0

        def forward(self, x, timestep=None, context=None, **kwargs):
            self.calls += 1
            return x / 0 if output_bad else x + 1

    root = torch.nn.Module(); root.diffusion_model = MiniMaxH3Model()
    return SimpleNamespace(model=root)


def guarded(patcher, probe=False):
    # This fixture isolates the guard; clone/bypass math is tested separately
    # against the real Comfy injector in test_lora_clone_order.py.
    with patch.object(module._safe.MiniMaxH3FP16Safe, 'patch', return_value=(patcher,)):
        return module.MiniMaxH3LarryFP16Safe().patch(patcher, probe_forward_only=probe)[0]


class FiniteGateTests(unittest.TestCase):
    def test_large_raw_condition_stays_fp32_and_refines_only_once(self):
        class Refiner:
            hidden_size=3
            calls=0
            seen_max=None
            def preprocess_text_embeds(self,x):
                if x.shape[-1]==self.hidden_size:return x
                self.calls+=1
                if not torch.isfinite(x).all():raise RuntimeError('early text cast overflow')
                self.seen_max=float(x.abs().max())
                return torch.tensor([[[1.0,-1.0,0.5]]])
        class Base:
            def __init__(self):self.diffusion_model=Refiner()
            def get_dtype_inference(self):return torch.float16
            def extra_conds(self,**kwargs):
                return self.diffusion_model.preprocess_text_embeds(
                    kwargs['cross_attn'].to(device=kwargs['device'],dtype=self.get_dtype_inference()))
        raw=torch.tensor([[[1532488.0,-1532488.0]]])
        unpatched=Base()
        with self.assertRaisesRegex(RuntimeError,'early text cast overflow'):
            unpatched.extra_conds(cross_attn=raw,device='cpu')
        fixed=Base();module._keep_raw_text_fp32(fixed)
        actual=fixed.extra_conds(cross_attn=raw,device='cpu')
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(fixed.diffusion_model.calls,1)
        self.assertEqual(fixed.diffusion_model.seen_max,1532488.0)
        self.assertTrue(torch.equal(actual,torch.tensor([[[1.0,-1.0,0.5]]],dtype=torch.float16)))

    def test_safe_attention_executes_layout_and_restores_value_scale(self):
        attention = SimpleNamespace(heads=56,head_dim=128,
            qkv_proj=lambda x: torch.cat((x,x,x),dim=-1),
            q_norm=lambda x:x,k_norm=lambda x:x,out_proj=lambda x:x)
        x=torch.ones(5,56*128,dtype=torch.float16)
        with patch.object(module._safe,'_sm70_h3_attention',side_effect=lambda q,k,v,*a:v):
            actual=module._safe._dit_attn_forward(attention,x)
        self.assertEqual(actual.dtype,torch.float32)
        self.assertEqual(actual.shape,x.shape)
        self.assertTrue(torch.equal(actual,x.float()))

    def test_scaled_mlp_executes_both_branches_and_restores_fp32_result(self):
        mlp=SimpleNamespace(fc1=lambda x:torch.cat((x,x),dim=-1),fc2=lambda x:x)
        x=torch.tensor([[-2.0,0.25,8.0]],dtype=torch.float16)
        actual=module._safe._mlp_forward(mlp,x)
        expected=torch.nn.functional.silu(x.float())*x.float()
        self.assertEqual(actual.dtype,torch.float32)
        torch.testing.assert_close(actual,expected,rtol=1e-3,atol=1e-3)

    def test_normal_mode_allows_multiple_finite_calls(self):
        p = guarded(make_patcher()); model = p.model.diffusion_model
        for _ in range(2):
            self.assertTrue(torch.equal(model(torch.ones(2)), torch.full((2,), 2.0)))
        self.assertEqual(model.calls, 2)

    def test_preallocated_mlp_matches_cat_for_ragged_chunks(self):
        mlp=SimpleNamespace(fc1=lambda x:torch.cat((x,x),dim=-1),fc2=lambda x:x)
        x=torch.linspace(-5,5,35).reshape(7,5).half()
        old=[]
        for xc in x.split(3):
            a,b=mlp.fc1(xc).chunk(2,dim=-1)
            act=torch.nn.functional.silu(a)*(b*(1.0/16.0))
            old.append(mlp.fc2(act*(1.0/8.0)).float()*8.0*16.0)
        module._safe._FUSE_FLAG=None
        with patch.object(module._safe,'_MLP_CHUNK',3):
            actual=module._safe._mlp_forward(mlp,x)
        self.assertTrue(torch.equal(actual,torch.cat(old)))
        self.assertTrue(actual.is_contiguous())
        self.assertFalse(bool(module._safe._FUSE_FLAG))

    def test_chunk_fuse_covers_late_nonfinite_rows(self):
        x=torch.ones(7,5,dtype=torch.float16);x[6,4]=float('nan')
        mlp=SimpleNamespace(fc1=lambda x:torch.cat((x,x),dim=-1),fc2=lambda x:x)
        module._safe._FUSE_FLAG=None
        seen=[]
        accumulate=module._safe._accum_fuse
        def track(t):
            seen.append(t.shape[0]);accumulate(t)
        with patch.object(module._safe,'_MLP_CHUNK',3),patch.object(module._safe,'_accum_fuse',side_effect=track):
            actual=module._safe._mlp_forward(mlp,x)
        self.assertEqual(seen,[3,3,1])
        self.assertTrue(torch.isnan(actual[6,4]))
        self.assertTrue(bool(module._safe._FUSE_FLAG))

    def test_bad_input_is_rejected_before_model_execution(self):
        p = guarded(make_patcher()); model = p.model.diffusion_model
        with self.assertRaisesRegex(RuntimeError, 'non-finite denoiser input'):
            model(torch.tensor([float('nan')]))
        self.assertEqual(model.calls, 0)

    def test_bad_output_stops_normal_mode(self):
        p = guarded(make_patcher(output_bad=True))
        with self.assertRaisesRegex(RuntimeError, 'non-finite denoiser output'):
            p.model.diffusion_model(torch.ones(2))

    def test_probe_stops_once_without_poisoning_normal_cached_model(self):
        normal = guarded(make_patcher())
        probe = guarded(make_patcher(), probe=True)
        with self.assertRaises(module.LarryFP16SafeDiagnosticComplete):
            probe.model.diffusion_model(torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, 'more than one'):
            probe.model.diffusion_model(torch.ones(2))
        self.assertEqual(probe.model.diffusion_model.calls, 1)
        self.assertTrue(torch.equal(normal.model.diffusion_model(torch.ones(2)), torch.full((2,),2.0)))


if __name__ == '__main__':unittest.main()

"""One guarded real Larry static-fold + curve-AdaLN check; no denoiser load."""
import ast
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path('/home/debian/research/h3-fleet-20261102')
HERE=ROOT/'larry-native'
sys.path[:0]=[str(HERE),str(ROOT/'sampling/lane-fork')]


def main():
    if not os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'):
        raise RuntimeError('run inside the existing physical-device guard')
    import numpy as np
    import torch
    import torch.nn.functional as F
    import gguf
    from safetensors.torch import load_file
    from folding import LarryV4600Loader, LoraProjection, fold_dense16_projection
    from author_contract import author_curve_rows, author_larry_adaln_delta_rows
    torch.set_grad_enabled(False);torch.set_num_threads(2)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0)
    torch.manual_seed(42600)
    out=Path(sys.argv[1]);assert not out.exists()
    reader=gguf.GGUFReader('/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf')
    tensors={t.name:t for t in reader.tensors}
    def dense(name,shape):
        raw=np.array(tensors[name].data,copy=True).reshape(shape)
        return torch.from_numpy(raw).to(device='cuda',dtype=torch.float32)
    loader=LarryV4600Loader(ROOT/'larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors',verify_sha=False)
    a=loader.load_factor('blocks.0.attn.qkv_proj.lora_A.weight',device='cuda')
    b=loader.load_factor('blocks.0.attn.qkv_proj.lora_B.weight',device='cuda')[:128]
    k=5376;rows=128;rowbytes=k//256*144
    packed=torch.from_numpy(np.array(tensors['blocks.0.attn.qkv_proj.weight'].data,copy=False).reshape(-1)[:rows*rowbytes].copy()).cuda()
    so=ROOT/'sampling/lane-fork/lib/libh3_q4k_direct_f16_sm70.so'
    assert hashlib.sha256(so.read_bytes()).hexdigest()=='37c57b650864da185457a063cf3b6d4b096d36d0a6db7f9cc025289db9a5ddac'
    lib=ctypes.CDLL(str(so));fn=lib.h3_q4k_direct_to_f16_async
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p];fn.restype=ctypes.c_int
    w=torch.empty((rows,k),device='cuda',dtype=torch.float16)
    status=fn(packed.data_ptr(),w.data_ptr(),rows,k,torch.cuda.current_stream().cuda_stream);assert status==0
    torch.cuda.synchronize()
    x=torch.randn((16,k),device='cuda',dtype=torch.float16)*0.05
    base=torch.mm(x,w.T,out_dtype=torch.float32)
    reference=base+F.linear(F.linear(x.float(),a.float()),b.float())
    expected_w=(w+(b.float()@a.float()).half()).half()
    fold=fold_dense16_projection(w.clone(),LoraProjection('qkv:first128',a,b))
    assert torch.equal(fold.view(torch.int16),expected_w.view(torch.int16))
    actual=torch.mm(x,fold.T,out_dtype=torch.float32);assert torch.isfinite(actual).all()
    rel=float((actual-reference).norm()/reference.norm())
    source=(ROOT/'comfy-larry/vendor/ComfyUI-MiniMax-H3-Turbo/__init__.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='_make_adaln_forward')
    ns={'torch':torch,'F':F};exec(compile(ast.Module([node],type_ignores=[]),'<pinned-author>','exec'),ns)
    table=dense('adaln_t_table',(1025,8))
    egrid=load_file(str(ROOT/'larry-assets/h3_silu_temb_grid.safetensors'),device='cuda')['silu_t_emb_grid']
    contexts=json.loads((HERE/'AUTHOR_SCHEDULE_FROZEN.json').read_text())['six_step_contract']['contexts']
    times=contexts[-1]['author_unique_t'];curve=author_curve_rows(table,times)
    checks=[]
    for label,prefix,proj,modalities,expand in [
        ('main','blocks.0',loader.load_adaln_block(0,device='cuda'),3,6),
        ('final','final_layer',loader.load_final_adaln(device='cuda'),1,2)]:
        width=modalities*expand*5376
        weight=dense(prefix+'.adaln_proj.linear.weight',(width,8));bias=dense(prefix+'.adaln_proj.linear.bias',(width,))
        base_obj=SimpleNamespace(apply_silu=False,linear=lambda t:F.linear(t,weight,bias),modalities=modalities,expand=expand,hidden=5376)
        f=ns['_make_adaln_forward'](base_obj,proj.down,proj.up,{},table=table,egrid=egrid)
        expected=torch.stack(f(curve),dim=1)
        delta=author_larry_adaln_delta_rows(times,table,egrid,proj.down,proj.up,curve_temb=curve)
        got=(F.linear(curve,weight,bias)+delta).view(-1,expand,5376)
        assert torch.isfinite(got).all() and torch.equal(got,expected),label
        checks.append({'part':label,'shape':list(got.shape),'author_bit_exact':True})
    result={'status':'REAL_LARRY_COMPONENT_GPU_PASS','gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],
        'static_fold_weight_bits_exact':True,'static_projection_shape':list(actual.shape),
        'fold_vs_unfolded_native_rel_l2':rel,'fold_vs_unfolded_max_abs':float((actual-reference).abs().max()),
        'adaln':checks,'full_model_loaded':False,'full_video_validated':False,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'torch_version':torch.__version__}
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()

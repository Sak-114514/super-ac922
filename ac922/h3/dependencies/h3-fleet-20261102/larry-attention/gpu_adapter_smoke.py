"""One bounded numerical check of the new Comfy-to-existing-FA1 layout bridge."""
import importlib.util
import json
from pathlib import Path
import torch

source = Path(__file__).parent / 'custom_nodes/ComfyUI-H3V100Attention/fa1_adapter.py'
spec = importlib.util.spec_from_file_location('h3_larry_fa1', source)
adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
torch.manual_seed(20261103)
torch.backends.cuda.matmul.allow_tf32 = False


def no_fallback(*args, **kwargs):
    raise AssertionError('target H3 dispatch fell back')


run = adapter.make_attention_override(no_fallback)
rows = []
with torch.inference_mode():
    for length in (257, 2048):
        q, k, v = [torch.randn(1,56,length,128,device='cuda',dtype=torch.float16)*0.3
                   for _ in range(3)]
        result = run(q,k,v,56,skip_reshape=True)
        scores = torch.matmul(q.float(),k.float().transpose(-2,-1)) * (128**-0.5)
        reference = torch.matmul(scores.softmax(-1),v.float()).transpose(1,2).reshape(1,length,7168)
        error = (result.float()-reference).abs()
        row = dict(length=length,shape=list(result.shape),finite=bool(result.isfinite().all()),
                   max_abs=float(error.max()),mean_abs=float(error.mean()))
        assert row['shape']==[1,length,7168] and row['finite'],row
        assert row['max_abs']<1e-3 and row['mean_abs']<1e-5,row
        rows.append(row)
        del q,k,v,result,scores,reference,error
print(json.dumps(dict(status='PASS',device=torch.cuda.get_device_name(),
    capability=list(torch.cuda.get_device_capability()),seed=20261103,rows=rows,
    dispatch=adapter.stats())),flush=True)

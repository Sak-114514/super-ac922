"""Verify the existing generic-head D128 kernel for native H3's text refiner."""
import importlib.util
import json
from pathlib import Path
import torch

path=Path(__file__).parent/'custom_nodes/ComfyUI-H3V100Attention/fa1_adapter.py'
spec=importlib.util.spec_from_file_location('h3_fa1_refiner',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.manual_seed(20261103);torch.backends.cuda.matmul.allow_tf32=False
with torch.inference_mode():
    q,k,v=[torch.randn(1,42,4679,128,device='cuda',dtype=torch.float16)*0.3 for _ in range(3)]
    actual=module._load_fa1().forward(*(x.permute(0,2,1,3) for x in (q,k,v)),128**-0.5,0,64)
    scores=(q.float()@k.float().transpose(-1,-2))*(128**-0.5)
    expected=(scores.softmax(-1)@v.float()).transpose(1,2)
    error=(actual.float()-expected).abs()
    result=dict(status='PASS',shape=list(actual.shape),finite=bool(actual.isfinite().all()),
        max_abs=float(error.max()),mean_abs=float(error.mean()),seed=20261103)
    assert result['shape']==[1,4679,42,128] and result['finite'],result
    assert result['max_abs']<1e-3 and result['mean_abs']<1e-5,result
    print(json.dumps(result),flush=True)

"""Check the new native-LightVAE D64 layout bridge on the existing kernel."""
import importlib.util
import json
from pathlib import Path
import torch

path = Path(__file__).parent / 'custom_nodes/ComfyUI-H3V100Attention/fa1_lightvae.py'
spec = importlib.util.spec_from_file_location('larry_d64',path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
torch.manual_seed(20261103)
torch.backends.cuda.matmul.allow_tf32 = False
run = module._make_attention_method(module._checked_attention(),32,64,0)
with torch.inference_mode():
    q,k,v = [torch.randn(1,32,257,64,device='cuda',dtype=torch.float16)*0.3 for _ in range(3)]
    actual = run(q,k,v)
    scores = (q.float()@k.float().transpose(-1,-2))*(64**-0.5)
    expected = (scores.softmax(-1)@v.float()).transpose(1,2).reshape(1,257,2048)
    error = (actual.float()-expected).abs()
    row = dict(shape=list(actual.shape),finite=bool(actual.isfinite().all()),
        max_abs=float(error.max()),mean_abs=float(error.mean()),seed=20261103)
    assert row['shape']==[1,257,2048] and row['finite'],row
    assert row['max_abs']<1e-3 and row['mean_abs']<1e-5,row
    print(json.dumps(dict(status='PASS',**row)),flush=True)

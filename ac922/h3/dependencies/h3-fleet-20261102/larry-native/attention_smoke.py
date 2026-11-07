"""One bounded comparison of the two existing native FA query tile settings."""
from pathlib import Path
import importlib.util,json,os,sys
import torch
assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0)
torch.set_grad_enabled(False);torch.manual_seed(42600)
p=Path('/home/debian/research/h3-fleet-20261102/sampling/lane-fork/fa1/_h3_flashattn_fa1_prefetch.cpython-311-powerpc64le-linux-gnu.so')
s=importlib.util.spec_from_file_location('_h3_flashattn_fa1_prefetch',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
q=torch.randn((1,1024,56,128),device='cuda',dtype=torch.float16)
k=torch.randn((1,45774,56,128),device='cuda',dtype=torch.float16);v=torch.randn_like(k)
outs={t:m.forward(q,k,v,128**-.5,0,t) for t in (64,128)};torch.cuda.synchronize()
diff=(outs[64].float()-outs[128].float());timings={64:[],128:[]}
for t in (64,128,128,64,128,64):
 a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record();z=m.forward(q,k,v,128**-.5,0,t);b.record();b.synchronize();timings[t].append(a.elapsed_time(b))
assert all(torch.isfinite(o).all() for o in outs.values())
r={'status':'EXISTING_FA_QUERY_TILE_COMPONENT_PASS','shape_q':list(q.shape),'shape_kv':list(k.shape),'event_ms':timings,'bit_exact':torch.equal(outs[64],outs[128]),'relative_l2':float(diff.norm()/outs[64].float().norm()),'max_abs':float(diff.abs().max()),'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES']};Path(sys.argv[1]).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

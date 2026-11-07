#!/usr/bin/env python3
"""Import the built private extension in a fresh CPU-only Python process."""
from __future__ import annotations
import importlib.util, json, os, sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
module_name='_h3_flashattn_qresident_fullv2'
so=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'build/ac922-sm70/extension'/ (module_name+'.cpython-311-powerpc64le-linux-gnu.so')
import torch
before=torch.cuda.is_initialized()
spec=importlib.util.spec_from_file_location(module_name,so)
if spec is None or spec.loader is None: raise RuntimeError('cannot create extension import spec')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if not hasattr(module,'forward'): raise RuntimeError('forward binding missing')
after=torch.cuda.is_initialized()
if before or after: raise RuntimeError('CUDA initialized during CPU-only extension import')
print(json.dumps({
 'status':'INDEPENDENT_PROCESS_IMPORT_PASS',
 'module_name':module_name,
 'path':str(so),
 'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
 'torch_cuda_initialized_before':before,
 'torch_cuda_initialized_after':after,
 'forward_doc':module.forward.__doc__,
},indent=2))

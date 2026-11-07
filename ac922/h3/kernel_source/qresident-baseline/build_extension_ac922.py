#!/usr/bin/env python3
"""Build and import a private Q-resident H3 extension, without running it."""
from __future__ import annotations
import hashlib, json, os, shutil, sysconfig
from pathlib import Path

HERE=Path(__file__).resolve().parent
V2=HERE.parents[1]
CUDA=Path('/usr/local/cuda/bin')
CUTLASS=Path('/home/debian/ac922-vllm/1Cat-vLLM/.deps/cutlass-src')
EXAMPLES=CUTLASS/'examples/41_fused_multi_head_attention'
OUT=HERE/'build/ac922-sm70/extension'

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TORCH_CUDA_ARCH_LIST']='7.0'
os.environ['MAX_JOBS']='2'
os.environ['TORCH_EXTENSIONS_DIR']=str(OUT/'torch-ext')
OUT.mkdir(parents=True,exist_ok=True)

import torch
from torch.utils.cpp_extension import load

if torch.cuda.is_initialized():
    raise RuntimeError('CUDA initialized before build; refusing to continue')
name='_h3_flashattn_qresident_fullv2'
module=load(
    name=name,
    sources=[str(HERE/'sources/api_forward_q_only.cu')],
    extra_include_paths=[str(HERE/'sources'),str(CUTLASS/'include'),str(EXAMPLES)],
    extra_cuda_cflags=['-O3','-Xptxas=-v','-gencode=arch=compute_70,code=sm_70'],
    extra_ldflags=[],
    verbose=True,
)
if torch.cuda.is_initialized():
    raise RuntimeError('CUDA initialized during compile/import')
if not hasattr(module,'forward'):
    raise RuntimeError('private module does not export forward')

binary=OUT/(name+sysconfig.get_config_var('EXT_SUFFIX'))
shutil.copy2(module.__file__,binary)
cuobjdump=CUDA/'cuobjdump'
import subprocess
elfs=subprocess.run([str(cuobjdump),'--list-elf',str(binary)],check=True,text=True,capture_output=True).stdout
resources=subprocess.run([str(cuobjdump),'--dump-resource-usage',str(binary)],check=True,text=True,capture_output=True).stdout
sass=subprocess.run([str(cuobjdump),'--dump-sass',str(binary)],check=True,text=True,capture_output=True).stdout
if '.sm_70.cubin' not in elfs: raise RuntimeError('extension has no sm_70 cubin')
(OUT/'elf-list.txt').write_text(elfs)
(OUT/'resource-usage.txt').write_text(resources)
(OUT/'full-extension-sass.txt').write_text(sass)
record={
 'status':'PRIVATE_FORWARD_EXTENSION_COMPILED_AND_IMPORTED_NO_KERNEL',
 'module_name':name,
 'binary':str(binary.relative_to(V2)),
 'sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
 'torch_version':torch.__version__,
 'cuda_visible_devices':'',
 'torch_cuda_initialized_after_import':torch.cuda.is_initialized(),
 'nvcc':subprocess.run([str(CUDA/'nvcc'),'--version'],check=True,text=True,capture_output=True).stdout.splitlines()[-1],
 'forward_doc':module.forward.__doc__,
 'embedded_sm70_cubins':[line.strip() for line in elfs.splitlines() if '.sm_70.cubin' in line],
 'resource_usage_file':'q_only/full_fa/build/ac922-sm70/extension/resource-usage.txt',
 'sass_file':'q_only/full_fa/build/ac922-sm70/extension/full-extension-sass.txt',
 'note':'The production-compatible forward signature is exported. The module was imported with CUDA_VISIBLE_DEVICES empty; forward was never called.',
}
(HERE/'build/ac922-sm70/extension-build.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))

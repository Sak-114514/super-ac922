#!/usr/bin/env python3
"""CPU-only full-operator SM70 compile for the M128/K128 shared-Q variant."""
from __future__ import annotations
import hashlib, json, os, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
V2=HERE.parents[1]
CUDA=Path('/usr/local/cuda/bin')
CUTLASS=Path('/home/debian/ac922-vllm/1Cat-vLLM/.deps/cutlass-src')
EXAMPLES=CUTLASS/'examples/41_fused_multi_head_attention'
OUT=HERE/'build/ac922-sm70'
os.environ['CUDA_VISIBLE_DEVICES']=''
OUT.mkdir(parents=True,exist_ok=True)
INCLUDES=['-I'+str(HERE/'sources'),'-I'+str(CUTLASS/'include'),'-I'+str(EXAMPLES)]

def run(args):
    try:
        return subprocess.run(args,check=True,text=True,capture_output=True)
    except subprocess.CalledProcessError as exc:
        print(exc.stdout or ''); print(exc.stderr or ''); raise

nvcc=CUDA/'nvcc'
probe=OUT/'size_probe'
probe_compile=run([str(nvcc),'-std=c++17','-O2',*INCLUDES,str(HERE/'size_probe.cu'),'-o',str(probe)])
probe_out=run([str(probe)]).stdout
(OUT/'size-probe.txt').write_text(probe_out)
(OUT/'size-probe-compile.log').write_text(probe_compile.stdout+probe_compile.stderr)
obj=OUT/'q_resident_full_fa.o'
compile=run([str(nvcc),'-std=c++17','-O3','-Xptxas=-v','-gencode=arch=compute_70,code=sm_70',*INCLUDES,'-c',str(HERE/'sources/forward_q_only.cu'),'-o',str(obj)])
(OUT/'ptxas-verbose.log').write_text(compile.stdout+compile.stderr)
cuobjdump=CUDA/'cuobjdump'
resources=run([str(cuobjdump),'--dump-resource-usage',str(obj)]).stdout
sass=run([str(cuobjdump),'--dump-sass',str(obj)]).stdout
elfs=run([str(cuobjdump),'--list-elf',str(obj)]).stdout
if '.sm_70.cubin' not in elfs: raise RuntimeError('missing SM70 cubin')
(OUT/'resource-usage.txt').write_text(resources)
(OUT/'full-operator-sass.txt').write_text(sass)
(OUT/'elf-list.txt').write_text(elfs)
record={
 'status':'FULL_H3_M128_K128_Q_RESIDENT_OBJECT_COMPILED',
 'nvcc':run([str(nvcc),'--version']).stdout.splitlines()[-1],
 'cuda_visible_devices':'',
 'size_probe':probe_out.strip().splitlines(),
 'object':str(obj.relative_to(V2)),
 'object_sha256':hashlib.sha256(obj.read_bytes()).hexdigest(),
 'embedded_sm70_cubins':[l.strip() for l in elfs.splitlines() if '.sm_70.cubin' in l],
 'resource_usage_file':'q_only/full_fa/build/ac922-sm70/resource-usage.txt',
 'sass_file':'q_only/full_fa/build/ac922-sm70/full-operator-sass.txt',
 'note':'Compile only. Full H3FMHA operator is instantiated, no kernel was launched; qk consumer is regular MmaFromSharedMemory, not the original CustomMmaPipelined.',
}
(OUT/'build.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))

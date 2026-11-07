"""Compile the pinned YUV420p CUDA kernel with the GPU hidden."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
HERE = Path(__file__).resolve().parent
source = HERE / "source"
build = HERE / "build"
build.mkdir(parents=True, exist_ok=True)
module = load(
    name="_h3_vae_yuv_pack_sm70_trial",
    sources=[str(source / "launch_sm70.cu"), str(source / "pack_yuv420p.cu")],
    extra_include_paths=[str(source)],
    extra_cuda_cflags=["-O3", "-Xptxas=-v", "-gencode=arch=compute_70,code=sm_70"],
    build_directory=str(build), verbose=True, with_cuda=True,
)
assert not torch.cuda.is_initialized()
path = Path(module.__file__).resolve()
receipt = {"status":"COMPILED_IMPORTED_NO_KERNEL", "module":module.__name__,
           "binary":str(path), "binary_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
           "torch":torch.__version__, "torch_cuda":torch.version.cuda,
           "cuda_visible_devices":"", "cuda_initialized_after_import":False}
(HERE/"build_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2))

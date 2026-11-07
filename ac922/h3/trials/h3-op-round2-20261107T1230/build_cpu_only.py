"""Compile one prepared extension on Linux/PPC64LE with CUDA devices hidden."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sysconfig

from prepare import HERE, PREPARED, read_receipt, sha256, write_receipt


CUDA = Path("/usr/local/cuda-12.4")
CUTLASS = Path("/home/debian/ac922-vllm/1Cat-vLLM/.deps/cutlass-src")
EXAMPLE = CUTLASS / "examples/41_fused_multi_head_attention"
DEPENDENCIES = (
    EXAMPLE / "gemm/mma_from_smem.h",
    EXAMPLE / "gemm/mma_accum_lambda_iterator.h",
    EXAMPLE / "epilogue/epilogue_rescale_output.h",
    EXAMPLE / "iterators/predicated_tile_iterator_residual_last.h",
    CUTLASS / "include/cutlass/gemm/warp/mma_tensor_op_tile_iterator_sm70.h",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "ppc64le":
        parser.error("this build requires AC922 Linux/PPC64LE and the existing CUDA 12.4 toolchain")
    root = args.prepared.resolve(strict=True)
    if root.parent != PREPARED.resolve():
        parser.error("use a direct subdirectory of this trial's prepared/")
    pin = root / "PREPARED.json"
    plan = read_receipt(pin)
    if plan["status"] != "SOURCE_ONLY":
        raise ValueError("expected a prepared source receipt")
    base = read_receipt(HERE / "baseline.json")
    if plan["base_binary_sha256"] != base["binary_sha256"] or plan["base_sources"] != base["files"]:
        raise ValueError("fixed-Q baseline identity differs")
    sources = root / "sources"
    if (set(plan["sources"]) != set(base["files"])
            or any(sha256(sources / name) != digest for name, digest in plan["sources"].items())):
        raise ValueError("prepared sources differ from their receipt")
    if plan["sources"]["api_forward_q_only.cu"] != base["files"]["api_forward_q_only.cu"]:
        raise ValueError("CUDA entry changed")
    tools = {name: CUDA / "bin" / name for name in ("nvcc", "ptxas", "cuobjdump")}
    for tool in tools.values():
        if not os.access(tool, os.X_OK):
            raise FileNotFoundError(tool)
    cutlass_headers = {str(path.relative_to(CUTLASS)): sha256(path) for path in DEPENDENCIES}

    out = root / "build"
    out.mkdir(exist_ok=False)
    (out / "torch-ext").mkdir()
    os.environ.update(CUDA_VISIBLE_DEVICES="", CUDA_HOME=str(CUDA), TORCH_CUDA_ARCH_LIST="7.0",
                      TORCH_EXTENSIONS_DIR=str(out / "torch-ext"), MAX_JOBS="1")
    import torch
    from torch.utils.cpp_extension import load

    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA was initialized during import")
    flags = ["-O3", "-lineinfo", "-Xptxas=-v", "-gencode=arch=compute_70,code=sm_70"]
    module = load(name=plan["module"], sources=[str(sources / "api_forward_q_only.cu")],
                  extra_include_paths=[str(sources), str(CUTLASS / "include"), str(EXAMPLE)],
                  extra_cuda_cflags=flags, verbose=True)
    if torch.cuda.is_initialized() or not all(
            callable(getattr(module, name, None)) for name in ("forward", "resources")):
        raise RuntimeError("build imported the wrong ABI or initialized CUDA")
    binary = out / (plan["module"] + sysconfig.get_config_var("EXT_SUFFIX"))
    shutil.copy2(module.__file__, binary)
    for flag, name in (("--list-elf", "elf.txt"), ("--dump-resource-usage", "resources.txt"),
                       ("--dump-sass", "kernel.sass")):
        with (out / name).open("x", encoding="utf-8") as stream:
            subprocess.run([str(tools["cuobjdump"]), flag, str(binary)],
                           stdout=stream, text=True, check=True)
    write_receipt(out / "BUILD.json", {
        "status": "COMPILE_IMPORT_PASS_NO_KERNEL",
        "module": plan["module"],
        "binary": str(binary),
        "sha256": sha256(binary),
        "base_binary_sha256": plan["base_binary_sha256"],
        "prepared_sha256": sha256(pin),
        "arms": plan["arms"],
        "sources": {str(sources / name): digest for name, digest in plan["sources"].items()},
        "cutlass_header_sha256": cutlass_headers,
        "toolchain": {name: sha256(path) for name, path in tools.items()},
        "cuda_flags": flags,
        "torch_version": torch.__version__,
    })
    print(out / "BUILD.json")


if __name__ == "__main__":
    main()

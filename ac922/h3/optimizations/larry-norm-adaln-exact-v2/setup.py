from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

setup(
    name="larry_norm_adaln_exact_v2",
    ext_modules=[
        CUDAExtension(
            name="norm_exact_ext",
            sources=[str(SRC / "binding.cpp"), str(SRC / "norm_adaln_one_span.cu")],
            include_dirs=[str(SRC)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-gencode=arch=compute_70,code=sm_70"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

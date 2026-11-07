"""Launch the measured SM70 cubin on an owned FP16 Attention scratch buffer."""
from __future__ import annotations

import ctypes as ct
import hashlib


class ProjectionScale:
    def __init__(self, cubin, sha256):
        data = cubin.read_bytes()
        if not data.startswith(b"\x7fELF") or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("FP16 projection cubin identity differs")
        self.image = ct.create_string_buffer(data)
        self.module = ct.c_void_p()
        self.kernel = ct.c_void_p()
        self.context = ct.c_void_p()
        self.api = None

    @staticmethod
    def checked(function, *args):
        status = function(*args)
        if status:
            raise RuntimeError(f"{function.__name__} failed with CUDA driver status {status}")

    def bind(self):
        api = ct.CDLL("libcuda.so.1")
        ptr, uint = ct.c_void_p, ct.c_uint
        for name, signature in {
            "cuCtxGetCurrent": [ct.POINTER(ptr)],
            "cuModuleLoadData": [ct.POINTER(ptr), ptr],
            "cuModuleGetFunction": [ct.POINTER(ptr), ptr, ct.c_char_p],
            "cuLaunchKernel": [ptr, uint, uint, uint, uint, uint, uint, uint, ptr,
                               ct.POINTER(ptr), ct.POINTER(ptr)],
        }.items():
            function = getattr(api, name)
            function.argtypes, function.restype = signature, ct.c_int
        self.checked(api.cuCtxGetCurrent, ct.byref(self.context))
        if not self.context.value:
            raise RuntimeError("FP16 projection requires an active CUDA context")
        self.checked(api.cuModuleLoadData, ct.byref(self.module), ct.cast(self.image, ptr))
        self.checked(api.cuModuleGetFunction, ct.byref(self.kernel), self.module,
                     b"_Z25h3_scale_fp16_inplace_128Pty")
        self.api = api

    def __call__(self, output):
        import torch

        if (output.device.type != "cuda" or output.dtype != torch.float16 or output.ndim != 4
                or output.shape[0] != 1 or tuple(output.shape[2:]) != (56, 128)
                or output.numel() == 0 or not output.is_contiguous() or output.requires_grad
                or torch.is_grad_enabled() or output.device.index != torch.cuda.current_device()
                or torch.cuda.get_device_capability(output.device) != (7, 0)):
            return False
        if self.api is None:
            self.bind()
        context = ct.c_void_p()
        self.checked(self.api.cuCtxGetCurrent, ct.byref(context))
        if context.value != self.context.value:
            raise RuntimeError("FP16 projection worker CUDA context changed")
        count = output.numel()
        data, size = ct.c_void_p(output.data_ptr()), ct.c_uint64(count)
        params = (ct.c_void_p * 2)(ct.addressof(data), ct.addressof(size))
        stream = ct.c_void_p(torch.cuda.current_stream(output.device).cuda_stream)
        self.checked(self.api.cuLaunchKernel, self.kernel, (count + 255) // 256, 1, 1,
                     256, 1, 1, 0, stream, params, None)
        return True

"""Explicit loader for the isolated SM70 FC2 writeback candidate."""
from __future__ import annotations

import ctypes
from pathlib import Path


class CudaWriteback:
    """Enqueue one contiguous FP32 span on the tensors' current CUDA stream."""

    def __init__(self, library: Path):
        self._library = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self._launch = self._library.h3_fp32_writeback
        self._launch.argtypes = [ctypes.c_void_p] * 4 + [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_void_p,
        ]
        self._launch.restype = ctypes.c_int

    def __call__(self, base, update, gate, destination, restore_scale: float) -> None:
        import torch

        if (base.ndim != 2 or min(base.shape) <= 0 or update.shape != base.shape
                or destination.shape != base.shape or gate.shape != (base.shape[1],)):
            raise ValueError("writeback requires equal nonempty [rows, width] spans and a width-sized gate")
        tensors = (base, update, gate, destination)
        if any(not tensor.is_cuda or tensor.dtype != torch.float32
               or tensor.device != base.device or not tensor.is_contiguous()
               for tensor in tensors):
            raise ValueError("writeback tensors must be contiguous FP32 on one CUDA device")
        if restore_scale not in (1.0, 128.0):
            raise ValueError("writeback restore scale must be 1 or 128")

        pointers = tuple(tensor.data_ptr() for tensor in tensors)
        dest_start = pointers[-1]
        dest_end = dest_start + destination.numel() * destination.element_size()
        for index, (tensor, pointer) in enumerate(zip(tensors[:-1], pointers[:-1])):
            if index == 0 and pointer == dest_start:
                continue  # Exact base alias is supported by the native kernel.
            end = pointer + tensor.numel() * tensor.element_size()
            if pointer < dest_end and end > dest_start:
                raise ValueError("writeback destination aliases a source outside exact base aliasing")

        with torch.cuda.device(base.device):
            stream = torch.cuda.current_stream(base.device).cuda_stream
            status = self._launch(*pointers, *base.shape, restore_scale, stream)
        if status:
            raise RuntimeError(f"SM70 FP32 writeback launch failed with CUDA status {status}")


class CudaKVStore:
    """Scale FP32 H3 K/V and write the existing FP16 cache directly."""

    def __init__(self, library: Path):
        self._library = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self._launch = self._library.h3_scaled_fp32_to_fp16_store
        self._launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [
            ctypes.c_int64,
        ] * 5 + [ctypes.c_float, ctypes.c_void_p]
        self._launch.restype = ctypes.c_int

    def __call__(self, source, destination, scale: float = 1.0 / 128.0) -> None:
        import torch

        if (source.ndim != 3 or min(source.shape) <= 0
                or destination.shape != source.shape):
            raise ValueError("K/V store requires equal nonempty [tokens, heads, head_dim] tensors")
        if (not source.is_cuda or source.dtype != torch.float32
                or not destination.is_cuda or destination.dtype != torch.float16
                or source.device != destination.device or not destination.is_contiguous()
                or tuple(source.stride()[1:]) != (source.shape[2], 1)):
            raise ValueError("K/V store requires FP32 source and contiguous FP16 destination on one CUDA device")
        if source.stride(0) < source.shape[1] * source.shape[2]:
            raise ValueError("K/V source token rows must not overlap")
        if float(scale) not in (1.0, 1.0 / 128.0):
            raise ValueError("K/V scale must match the existing FP32 operator contract")
        source_storage = source.untyped_storage().data_ptr()
        destination_storage = destination.untyped_storage().data_ptr()
        if source_storage == destination_storage:
            raise ValueError("K/V source and FP16 cache must not share storage")

        with torch.cuda.device(source.device):
            stream = torch.cuda.current_stream(source.device).cuda_stream
            status = self._launch(
                source.data_ptr(), destination.data_ptr(),
                *source.shape, source.stride(0), source.stride(1), scale, stream)
        if status:
            raise RuntimeError(f"SM70 FP32-to-FP16 K/V store failed with CUDA status {status}")

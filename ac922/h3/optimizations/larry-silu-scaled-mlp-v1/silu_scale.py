"""Verified loader for the private SM70 SwiGLU/FC2-input scaling operator."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any


MODULE_NAME = "_h3_silu_scale_fp16_sm70_candidate"
FC1_WIDTH = 2 * 14336
FFN_SIZE = 14336
MAX_ROWS = 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SiluScaleFP16:
    """Load the hash-pinned extension and enforce its measured H3 MLP ABI."""

    def __init__(self, binary: Path, expected_sha256: str, *, torch_module: Any = None):
        if torch_module is None:
            import torch

            self.torch = torch
        else:
            self.torch = torch_module
        self.binary = Path(binary).resolve(strict=True)
        actual = sha256_file(self.binary)
        if not isinstance(expected_sha256, str) or actual != expected_sha256:
            raise RuntimeError("SwiGLU scale binary SHA-256 differs from the release manifest")
        spec = importlib.util.spec_from_file_location(MODULE_NAME, self.binary)
        if spec is None or spec.loader is None:
            raise ImportError(self.binary)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        forward = getattr(module, "forward", None)
        if not callable(forward):
            raise TypeError("SwiGLU scale binary does not expose forward")
        self._forward = forward
        self.calls = 0
        self._sm70_checked_devices = set()

    @staticmethod
    def _validate_tensor_contract(fc1_output, torch) -> None:
        if (fc1_output.device.type != "cuda" or fc1_output.dtype != torch.float32
                or fc1_output.ndim != 2 or fc1_output.shape[1] != FC1_WIDTH
                or not 1 <= fc1_output.shape[0] <= MAX_ROWS
                or not fc1_output.is_contiguous() or fc1_output.requires_grad
                or torch.is_grad_enabled() or fc1_output.data_ptr() % 16):
            raise RuntimeError("SwiGLU scale input differs from the qualified FP32 SM70 FC1 ABI")

    @staticmethod
    def validate_input(fc1_output, torch) -> None:
        SiluScaleFP16._validate_tensor_contract(fc1_output, torch)
        if torch.cuda.get_device_capability(fc1_output.device) != (7, 0):
            raise RuntimeError("SwiGLU scale input is not on an SM70 device")

    def forward(self, fc1_output):
        torch = self.torch
        self._validate_tensor_contract(fc1_output, torch)
        device_key = (fc1_output.device.type, fc1_output.device.index)
        if device_key not in self._sm70_checked_devices:
            if torch.cuda.get_device_capability(fc1_output.device) != (7, 0):
                raise RuntimeError("SwiGLU scale input is not on an SM70 device")
            self._sm70_checked_devices.add(device_key)
        output = self._forward(fc1_output)
        if (output.device != fc1_output.device or output.dtype != torch.float16
                or tuple(output.shape) != (fc1_output.shape[0], FFN_SIZE)
                or not output.is_contiguous()):
            raise TypeError("SwiGLU scale operator returned the wrong FP16 FC2 operand ABI")
        self.calls += 1
        return output

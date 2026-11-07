"""Default-off, isolated adapter for a future pair2 Q-resident wiring review.

This module is not imported by production. The caller supplies its existing
decoder/fold branch as ``fallback``. Unsupported input and an unavailable or
untrusted pair2 library select that branch before any pair2 kernel launch.
After the first pair2 launch is attempted, errors propagate and never trigger a
second baseline execution over a potentially modified output.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import math
import os
from pathlib import Path
from typing import Any, Callable


PAIR_DIR = Path(__file__).resolve().parents[1]
ROOT = PAIR_DIR.parents[1]
DEFAULT_PAIR2_LIBRARY = PAIR_DIR / "build/libq4k_pair2_half2_sm70.so"
PAIR2_LIBRARY_SHA256 = "9dcfe4bd10d31ebe765471a8d5c718217a9a2f555d201f35f8e0e902e4667a6f"
PAIR2_ENTRY = "h3_q4k_fold_delta_f16_pair2_async"
MAX_GRID_ROWS = 65_535
INT64_MAX = (1 << 63) - 1
TILE_BUDGET_BYTES = 88_080_384
TILE_ROWS_MIN = 256
TILE_ROWS_MAX = 4096


@dataclass(frozen=True)
class FoldOutcome:
    output: Any
    used_pair2: bool
    fallback_reason: str | None


def production_tile_rows_for(columns: int) -> int:
    """Mirror the current H3 fold_fa1_support tile calculation."""
    if type(columns) is not int or columns <= 0:
        raise ValueError("columns must be a positive integer")
    tile = TILE_BUDGET_BYTES // (columns * 10)
    return int(max(TILE_ROWS_MIN, min(TILE_ROWS_MAX, tile)))


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_pair2(path: Path, *, expected_sha256: str = PAIR2_LIBRARY_SHA256):
    path = Path(path).resolve(strict=True)
    actual = _sha256(path)
    if actual != expected_sha256:
        raise RuntimeError(f"pair2 binary hash mismatch: {actual} != {expected_sha256}")
    library = ctypes.CDLL(str(path))
    function = getattr(library, PAIR2_ENTRY)
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                         ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
                         ctypes.c_void_p]
    function.restype = ctypes.c_int
    return library, function


def _unsupported_reason(torch: Any, *, packed_full: Any, up: Any, down: Any,
                        row_start: int, row_stop: int, columns: int,
                        q4_row_stride_bytes: int, tile_rows: int,
                        strength: float, output_f16: Any | None,
                        output_row_stride: int | None, stream: Any | None) -> str | None:
    if type(row_start) is not int or type(row_stop) is not int or row_start < 0 or row_stop <= row_start:
        return "invalid_row_range"
    if type(columns) is not int or columns <= 0 or columns % 256:
        return "unsupported_q4_columns"
    if (columns - 1) // 512 + 1 > (1 << 31) - 1:
        return "pair2_grid_x_exceeds_cuda_limit"
    if type(q4_row_stride_bytes) is not int or q4_row_stride_bytes <= 0:
        return "invalid_q4_row_stride"
    row_bytes = (columns // 256) * 144
    if q4_row_stride_bytes < row_bytes or q4_row_stride_bytes % 2:
        return "unsupported_q4_stride_alignment"
    if type(tile_rows) is not int or tile_rows <= 0:
        return "invalid_production_tile_rows"
    rows = row_stop - row_start
    if min(rows, tile_rows) > MAX_GRID_ROWS:
        return "pair2_grid_y_exceeds_65535"
    if not math.isfinite(float(strength)):
        return "non_finite_strength"
    if packed_full.dtype != torch.uint8 or packed_full.ndim != 1 or not packed_full.is_cuda:
        return "packed_q4_not_cuda_uint8_vector"
    if not packed_full.is_contiguous():
        return "packed_q4_not_contiguous"
    if up.ndim != 2 or down.ndim != 2 or not up.is_cuda or not down.is_cuda:
        return "lora_factors_not_cuda_matrices"
    if not torch.is_floating_point(up) or not torch.is_floating_point(down):
        return "lora_factors_not_floating_point"
    if (up.shape[1] <= 0 or up.shape[1] != down.shape[0] or down.shape[1] != columns or
            row_stop > up.shape[0]):
        return "lora_shapes_do_not_match_projection"
    device = packed_full.device
    if up.device != device or down.device != device:
        return "q4_and_lora_devices_differ"
    byte_start = row_start * q4_row_stride_bytes
    q4_span = (rows - 1) * q4_row_stride_bytes + row_bytes
    if byte_start > INT64_MAX or q4_span > INT64_MAX or byte_start + q4_span > packed_full.numel():
        return "q4_row_view_out_of_bounds"
    if (int(packed_full.data_ptr()) + byte_start) % 2:
        return "q4_view_not_16_bit_aligned"
    if torch.backends.cuda.matmul.allow_tf32:
        return "tf32_not_disabled"

    properties = torch.cuda.get_device_properties(device)
    if (int(properties.major), int(properties.minor)) != (7, 0):
        return "unsupported_device_compute_capability"

    current_stream = torch.cuda.current_stream(device)
    selected_stream = current_stream if stream is None else stream
    if (not isinstance(selected_stream, torch.cuda.Stream) or
            selected_stream.device != device or
            selected_stream.cuda_stream != current_stream.cuda_stream):
        return "pair2_stream_differs_from_torch_mm_stream"

    if output_f16 is not None:
        if (output_f16.dtype != torch.float16 or not output_f16.is_cuda or
                output_f16.device != device or tuple(output_f16.shape) != (rows, columns) or
                output_f16.ndim != 2 or output_f16.stride(1) != 1):
            return "unsupported_output_tensor"
        actual_output_stride = int(output_f16.stride(0))
        if actual_output_stride < columns:
            return "output_stride_shorter_than_row"
        if output_row_stride is not None and output_row_stride != actual_output_stride:
            return "output_row_stride_mismatch"
        if int(output_f16.data_ptr()) % 2:
            return "output_not_half_aligned"
        selected_output_stride = actual_output_stride
    elif output_row_stride is not None and (
            type(output_row_stride) is not int or output_row_stride < columns):
        return "invalid_output_row_stride"
    else:
        selected_output_stride = columns if output_row_stride is None else output_row_stride
    if (selected_output_stride > INT64_MAX or
            (rows - 1) * selected_output_stride + columns > INT64_MAX):
        return "output_row_span_overflow"
    return None


def apply_pair2_or_fallback(
    *,
    packed_full: Any,
    up: Any,
    down: Any,
    row_start: int,
    row_stop: int,
    columns: int,
    q4_row_stride_bytes: int,
    strength: float,
    tile_rows: int,
    fallback: Callable[[], Any],
    enabled: bool = False,
    output_f16: Any | None = None,
    output_row_stride: int | None = None,
    stream: Any | None = None,
    library_path: str | os.PathLike[str] | None = None,
    torch_module: Any | None = None,
) -> FoldOutcome:
    """Run pair2 per original GEMM tile, or call the original path prelaunch.

    The fallback callable must be the caller's unchanged production
    direct-decoder/fold branch for this one LoRA projection segment. When
    enabled, this adapter preserves `torch.mm(up_tile.float(), down.float())`
    ordering, the selected production tile rows, and strength handling in the
    kernel. QKV multi-segment projections must still be split by the caller's
    existing branch-segment logic.
    """
    if not callable(fallback):
        raise TypeError("fallback must be the original production decoder/fold callable")
    if not enabled:
        return FoldOutcome(fallback(), False, "pair2_disabled")

    if torch_module is None:
        import torch as torch_module
    reason = _unsupported_reason(
        torch_module, packed_full=packed_full, up=up, down=down,
        row_start=row_start, row_stop=row_stop, columns=columns,
        q4_row_stride_bytes=q4_row_stride_bytes, tile_rows=tile_rows,
        strength=strength, output_f16=output_f16,
        output_row_stride=output_row_stride, stream=stream)
    if reason is not None:
        return FoldOutcome(fallback(), False, reason)

    try:
        library, fold = _load_pair2(Path(library_path or os.environ.get(
            "H3_Q4K_PAIR2_LIBRARY", DEFAULT_PAIR2_LIBRARY)))
    except (OSError, AttributeError, FileNotFoundError, RuntimeError) as exc:
        # This exception occurs before any GEMM/kernel launch, so the original
        # branch remains safe to call.
        return FoldOutcome(fallback(), False,
                           f"pair2_library_unavailable:{type(exc).__name__}")

    rows = row_stop - row_start
    row_bytes = (columns // 256) * 144
    byte_start = row_start * q4_row_stride_bytes
    q4_span = (rows - 1) * q4_row_stride_bytes + row_bytes
    q4_view = packed_full[byte_start:byte_start + q4_span]
    if output_f16 is None:
        selected_output_stride = columns if output_row_stride is None else output_row_stride
        output_f16 = torch_module.empty_strided(
            (rows, columns), (selected_output_stride, 1),
            dtype=torch_module.float16, device=packed_full.device)
    selected_output_stride = int(output_f16.stride(0))
    selected_stream = torch_module.cuda.current_stream(packed_full.device) if stream is None else stream

    # Before the first pair2 call, an unexpected torch.mm layout is still safe
    # to hand back to the original path. Once any pair2 invocation is
    # attempted, errors propagate to avoid running baseline over partial output.
    launched = False
    for local_start in range(0, rows, tile_rows):
        local_stop = min(local_start + tile_rows, rows)
        up_tile = up[row_start + local_start:row_start + local_stop]
        delta_f32 = torch_module.mm(up_tile.float(), down.float())
        if (delta_f32.dtype != torch_module.float32 or
                tuple(delta_f32.shape) != (local_stop - local_start, columns) or
                delta_f32.stride(1) != 1 or not delta_f32.is_cuda or
                delta_f32.device != packed_full.device):
            if not launched:
                return FoldOutcome(fallback(), False, "torch_mm_result_unsupported_prelaunch")
            raise RuntimeError("torch.mm returned an unsupported delta after a pair2 tile launch")
        q4_tile = q4_view[local_start * q4_row_stride_bytes:
                          (local_stop - 1) * q4_row_stride_bytes + row_bytes]
        output_tile = output_f16[local_start:local_stop]
        status = fold(
            ctypes.c_void_p(q4_tile.data_ptr()),
            ctypes.c_void_p(delta_f32.data_ptr()),
            ctypes.c_void_p(output_tile.data_ptr()),
            local_stop - local_start, columns, q4_row_stride_bytes,
            int(delta_f32.stride(0)), selected_output_stride,
            ctypes.c_float(float(strength)), ctypes.c_void_p(selected_stream.cuda_stream))
        if status:
            raise RuntimeError(f"pair2 CUDA launch failed with status {status}")
        launched = True
        packed_full.record_stream(selected_stream)
        up.record_stream(selected_stream)
        down.record_stream(selected_stream)
        delta_f32.record_stream(selected_stream)
        output_f16.record_stream(selected_stream)

    return FoldOutcome(output_f16, True, None)

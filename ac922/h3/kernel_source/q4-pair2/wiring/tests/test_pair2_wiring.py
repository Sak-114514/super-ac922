from __future__ import annotations

import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

WIRING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIRING_DIR))
from pair2_fold_adapter import FoldOutcome, apply_pair2_or_fallback


class FakeStream:
    def __init__(self, device="cuda:0", cuda_stream=11):
        self.device = device
        self.cuda_stream = cuda_stream


class FakeTensor:
    def __init__(self, shape, *, dtype, device="cuda:0", data_ptr=0x100000,
                 strides=None, is_cuda=True, numel=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = is_cuda
        self._data_ptr = data_ptr
        if strides is None:
            row_major = []
            running = 1
            for size in reversed(self.shape):
                row_major.append(running)
                running *= max(1, size)
            self._strides = tuple(reversed(row_major))
        else:
            self._strides = tuple(strides)
        self._numel = numel if numel is not None else self.numel()
        self.recorded = []

    def numel(self):
        result = 1
        for size in self.shape:
            result *= size
        return result

    def is_contiguous(self):
        expected = 1
        for axis in range(self.ndim - 1, -1, -1):
            if self._strides[axis] != expected:
                return False
            expected *= self.shape[axis]
        return True

    def stride(self, axis):
        return self._strides[axis]

    def data_ptr(self):
        return self._data_ptr

    def __getitem__(self, item):
        if not isinstance(item, slice) or self.ndim == 0:
            raise TypeError("mock only supports row/flat slices")
        start = 0 if item.start is None else item.start
        stop = self.shape[0] if item.stop is None else item.stop
        shape = (max(0, stop - start),) + self.shape[1:]
        offset = start * self._strides[0]
        item_bytes = 1 if self.dtype == "u8" else (2 if self.dtype == "f16" else 4)
        return FakeTensor(shape, dtype=self.dtype, device=self.device,
                          data_ptr=self._data_ptr + offset * item_bytes,
                          strides=self._strides, is_cuda=self.is_cuda)

    def float(self):
        return FakeTensor(self.shape, dtype="f32", device=self.device,
                          data_ptr=self._data_ptr, strides=self._strides,
                          is_cuda=self.is_cuda)

    def record_stream(self, stream):
        self.recorded.append(stream)


class FakeTorch:
    uint8 = "u8"
    float16 = "f16"
    float32 = "f32"

    class _Cuda:
        Stream = FakeStream
        properties = type("Props", (), {"major": 7, "minor": 0})()
        stream = FakeStream()

        @classmethod
        def get_device_properties(cls, _device):
            return cls.properties

        @classmethod
        def current_stream(cls, _device):
            return cls.stream

    cuda = _Cuda()

    def __init__(self):
        self.mm_shapes = []
        self.created = []
        self.backends = SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)))

    @staticmethod
    def is_floating_point(tensor):
        return tensor.dtype in {"f16", "bf16", "f32"}

    def empty_strided(self, shape, strides, *, dtype, device):
        tensor = FakeTensor(shape, dtype=dtype, device=device, strides=strides,
                            data_ptr=0x200000)
        self.created.append(tensor)
        return tensor

    def mm(self, left, right):
        self.mm_shapes.append((left.shape, right.shape))
        rows, columns = left.shape[0], right.shape[1]
        return FakeTensor((rows, columns), dtype="f32", device=left.device,
                          strides=(columns, 1), data_ptr=0x400000 + len(self.mm_shapes) * 0x10000)


def supported_inputs(*, rows=1639, q4_ptr=0x100000, output=None):
    columns, row_bytes = 5376, 3024
    packed = FakeTensor((rows * row_bytes,), dtype="u8", data_ptr=q4_ptr,
                        numel=rows * row_bytes)
    up = FakeTensor((rows, 64), dtype="bf16", strides=(64, 1), data_ptr=0x200000)
    down = FakeTensor((64, columns), dtype="bf16", strides=(columns, 1), data_ptr=0x300000)
    return packed, up, down, row_bytes, columns, output


class Pair2WiringTests(unittest.TestCase):
    def test_default_disabled_calls_baseline_without_import_or_kernel(self):
        calls = []
        result = apply_pair2_or_fallback(
            packed_full=None, up=None, down=None, row_start=0, row_stop=1,
            columns=5376, q4_row_stride_bytes=3024, strength=1.0, tile_rows=1638,
            fallback=lambda: calls.append("baseline") or "baseline-result")
        self.assertEqual(result, FoldOutcome("baseline-result", False, "pair2_disabled"))
        self.assertEqual(calls, ["baseline"])

    def test_unsupported_q4_stride_falls_back_before_library_load_or_gemm(self):
        torch = FakeTorch()
        packed, up, down, _row_bytes, columns, _ = supported_inputs()
        fallback_calls = []
        with mock.patch("pair2_fold_adapter._load_pair2",
                        side_effect=AssertionError("loader must not run")):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
                columns=columns, q4_row_stride_bytes=3025, strength=1.0,
                tile_rows=1638, enabled=True,
                fallback=lambda: fallback_calls.append(1) or "baseline",
                torch_module=torch)
        self.assertEqual(result.fallback_reason, "unsupported_q4_stride_alignment")
        self.assertEqual(fallback_calls, [1])
        self.assertEqual(torch.mm_shapes, [])

    def test_tile_exceeding_grid_y_limit_falls_back_before_kernel(self):
        torch = FakeTorch()
        packed, up, down, row_bytes, columns, _ = supported_inputs(rows=65_536)
        fallback_calls = []
        with mock.patch("pair2_fold_adapter._load_pair2",
                        side_effect=AssertionError("loader must not run")):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0,
                row_stop=65_536, columns=columns,
                q4_row_stride_bytes=row_bytes, strength=1.0,
                tile_rows=65_536, enabled=True,
                fallback=lambda: fallback_calls.append(1) or "baseline",
                torch_module=torch)
        self.assertEqual(result.fallback_reason, "pair2_grid_y_exceeds_65535")
        self.assertEqual(fallback_calls, [1])
        self.assertEqual(torch.mm_shapes, [])

    def test_output_row_span_overflow_falls_back_before_allocation(self):
        torch = FakeTorch()
        packed, up, down, row_bytes, columns, _ = supported_inputs(rows=4)
        with mock.patch("pair2_fold_adapter._load_pair2",
                        side_effect=AssertionError("loader must not run")):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
                columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
                tile_rows=1638, enabled=True, output_row_stride=(1 << 63) - 1,
                fallback=lambda: "baseline", torch_module=torch)
        self.assertEqual(result.fallback_reason, "output_row_span_overflow")
        self.assertEqual(torch.created, [])

    def test_q4_pointer_alignment_and_wrong_device_fall_back_prelaunch(self):
        torch = FakeTorch()
        packed, up, down, row_bytes, columns, _ = supported_inputs(q4_ptr=0x100001)
        with mock.patch("pair2_fold_adapter._load_pair2",
                        side_effect=AssertionError("loader must not run")):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
                columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
                tile_rows=1638, enabled=True, fallback=lambda: "fallback",
                torch_module=torch)
        self.assertEqual(result.fallback_reason, "q4_view_not_16_bit_aligned")

        packed, up, down, row_bytes, columns, _ = supported_inputs()
        FakeTorch._Cuda.properties = type("Props", (), {"major": 8, "minor": 0})()
        result = apply_pair2_or_fallback(
            packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
            columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
            tile_rows=1638, enabled=True, fallback=lambda: "fallback",
            torch_module=torch)
        self.assertEqual(result.fallback_reason, "unsupported_device_compute_capability")
        FakeTorch._Cuda.properties = type("Props", (), {"major": 7, "minor": 0})()

        packed, up, down, row_bytes, columns, _ = supported_inputs()
        unaligned_output = FakeTensor((4, columns), dtype="f16", data_ptr=0x200001,
                                      strides=(columns + 1, 1))
        result = apply_pair2_or_fallback(
            packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
            columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
            tile_rows=1638, enabled=True, output_f16=unaligned_output,
            fallback=lambda: "fallback", torch_module=torch)
        self.assertEqual(result.fallback_reason, "output_not_half_aligned")

    def test_two_tiles_keep_gemm_shape_scale_and_odd_output_stride(self):
        torch = FakeTorch()
        rows, columns, row_bytes = 1639, 5376, 3040
        packed = FakeTensor((rows * row_bytes,), dtype="u8", data_ptr=0x100000,
                            numel=rows * row_bytes)
        up = FakeTensor((rows, 64), dtype="bf16", strides=(64, 1), data_ptr=0x200000)
        down = FakeTensor((64, columns), dtype="bf16", strides=(columns, 1), data_ptr=0x300000)
        calls = []

        def fake_fold(*args):
            calls.append(args)
            return 0

        output = None
        fallback_calls = []
        with mock.patch("pair2_fold_adapter._load_pair2",
                        return_value=(object(), fake_fold)):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0, row_stop=1639,
                columns=columns, q4_row_stride_bytes=row_bytes, strength=0.375,
                tile_rows=1638, enabled=True, output_row_stride=columns + 1,
                fallback=lambda: fallback_calls.append(1) or "baseline",
                torch_module=torch)
        self.assertTrue(result.used_pair2)
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(fallback_calls, [])
        self.assertEqual([shape[0][0] for shape in torch.mm_shapes], [1638, 1])
        self.assertEqual([int(args[3]) for args in calls], [1638, 1])
        self.assertTrue(all(int(args[5]) == row_bytes for args in calls))
        self.assertEqual([float(args[8].value) for args in calls], [0.375, 0.375])
        self.assertTrue(all(int(args[6]) == columns for args in calls))
        self.assertTrue(all(int(args[7]) == columns + 1 for args in calls))
        self.assertEqual(result.output.stride(0), columns + 1)

    def test_postlaunch_status_raises_and_never_falls_back(self):
        torch = FakeTorch()
        packed, up, down, row_bytes, columns, _ = supported_inputs(rows=4)
        fallback_calls = []

        def failed_launch(*_args):
            return 1

        with mock.patch("pair2_fold_adapter._load_pair2",
                        return_value=(object(), failed_launch)):
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                apply_pair2_or_fallback(
                    packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
                    columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
                    tile_rows=1638, enabled=True,
                    fallback=lambda: fallback_calls.append(1) or "baseline",
                    torch_module=torch)
        self.assertEqual(fallback_calls, [])

    def test_pair2_library_failure_falls_back_before_gemm(self):
        torch = FakeTorch()
        packed, up, down, row_bytes, columns, _ = supported_inputs(rows=4)
        with mock.patch("pair2_fold_adapter._load_pair2", side_effect=OSError("missing")):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
                columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
                tile_rows=1638, enabled=True, fallback=lambda: "baseline",
                torch_module=torch)
        self.assertFalse(result.used_pair2)
        self.assertTrue(result.fallback_reason.startswith("pair2_library_unavailable:"))
        self.assertEqual(torch.mm_shapes, [])

    def test_unexpected_mm_layout_falls_back_before_first_kernel(self):
        torch = FakeTorch()
        packed, up, down, row_bytes, columns, _ = supported_inputs(rows=4)
        original_mm = torch.mm
        torch.mm = lambda _left, _right: FakeTensor((4, columns), dtype="f16")
        launches = []
        fallback_calls = []
        with mock.patch("pair2_fold_adapter._load_pair2",
                        return_value=(object(), lambda *args: launches.append(args) or 0)):
            result = apply_pair2_or_fallback(
                packed_full=packed, up=up, down=down, row_start=0, row_stop=4,
                columns=columns, q4_row_stride_bytes=row_bytes, strength=1.0,
                tile_rows=1638, enabled=True,
                fallback=lambda: fallback_calls.append(1) or "baseline",
                torch_module=torch)
        torch.mm = original_mm
        self.assertEqual(result.fallback_reason, "torch_mm_result_unsupported_prelaunch")
        self.assertEqual(fallback_calls, [1])
        self.assertEqual(launches, [])

if __name__ == "__main__":
    unittest.main(verbosity=2)

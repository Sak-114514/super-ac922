import gc
import unittest
import weakref

from lightvae_swiglu import OUTPUT_SHAPE, TARGET_SHAPE, _patch_swiglu


class FakeDevice:
    def __init__(self, kind="cuda", index=0):
        self.type = kind
        self.index = index


class FakeTensor:
    def __init__(self, shape, device=None, dtype="fp16", contiguous=True, label="tensor", ptr=16):
        self.shape = tuple(shape)
        self.device = device or FakeDevice()
        self.dtype = dtype
        self._contiguous = contiguous
        self.label = label
        self.fused = False
        self.ptr = ptr

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self.ptr

    def chunk(self, chunks, dim=-1):
        self.chunk_args = (chunks, dim)
        half = self.shape[-1] // 2
        shape = self.shape[:-1] + (half,)
        return (FakeTensor(shape, self.device, self.dtype, label="value"),
                FakeTensor(shape, self.device, self.dtype, label="gate"))

    def __mul__(self, other):
        return ("product", self.label, other)


class FakeOperatorNamespace:
    def __init__(self, torch):
        self.torch = torch
        self.calls = []

    def mul_and_silu(self, out, z):
        gc.collect()
        scratch = self.torch.scratch_ref() if self.torch.scratch_ref else None
        self.calls.append((out, z, scratch is not None))
        out.fused = True


class FakeTorch:
    float16 = "fp16"

    def __init__(self):
        self.empty_calls = []
        self.scratch_ref = None
        self.ops = type("Ops", (), {})()
        self.ops._C = FakeOperatorNamespace(self)

    def empty(self, shape, device, dtype):
        tensor = FakeTensor(shape, device=device, dtype=dtype, label=f"allocation-{len(self.empty_calls)}")
        self.empty_calls.append((tuple(shape), device, dtype))
        if len(self.empty_calls) == 1:
            self.scratch_ref = weakref.ref(tensor)
        return tensor


class FakeFunctional:
    @staticmethod
    def silu(value):
        return ("silu", value.label)


class FakeSwiGLU:
    def forward(self, x):
        raise AssertionError("hook did not replace the original forward")


class FakeModule(FakeSwiGLU):
    def __init__(self, z):
        self.z = z
        self.projection_calls = 0

    def proj(self, x):
        self.projection_calls += 1
        return self.z


def make_stats():
    return {"projection_calls": 0, "fused_calls": 0, "fallback_calls": 0, "fallback_reasons": {}}


class SwiGLUFusionTests(unittest.TestCase):
    def test_exact_cuda_fp16_contiguous_shape_fuses_with_live_scratch(self):
        torch = FakeTorch()
        stats = make_stats()
        _patch_swiglu(FakeSwiGLU, torch, FakeFunctional, stats)
        z = FakeTensor(TARGET_SHAPE)
        module = FakeModule(z)

        result = module.forward(object())

        self.assertTrue(result.fused)
        self.assertEqual(module.projection_calls, 1)
        self.assertEqual(len(torch.empty_calls), 2)
        self.assertEqual([entry[0] for entry in torch.empty_calls], [OUTPUT_SHAPE, OUTPUT_SHAPE])
        self.assertEqual(len(torch.ops._C.calls), 1)
        self.assertTrue(torch.ops._C.calls[0][2], "scratch must remain alive through the native call")
        gc.collect()
        self.assertIsNone(torch.scratch_ref(), "scratch should be releasable after the native call")
        self.assertEqual(stats["projection_calls"], 1)
        self.assertEqual(stats["fused_calls"], 1)
        self.assertEqual(stats["fallback_calls"], 0)

    def test_other_shapes_fall_back_from_single_materialized_projection(self):
        torch = FakeTorch()
        stats = make_stats()
        _patch_swiglu(FakeSwiGLU, torch, FakeFunctional, stats)
        z = FakeTensor((1, 8, 64))
        module = FakeModule(z)

        result = module.forward(object())

        self.assertEqual(result[0], "product")
        self.assertEqual(module.projection_calls, 1)
        self.assertEqual(torch.empty_calls, [])
        self.assertEqual(torch.ops._C.calls, [])
        self.assertEqual(stats["fallback_reasons"], {"shape": 1})

    def test_matching_shape_on_cpu_falls_back(self):
        torch = FakeTorch()
        stats = make_stats()
        _patch_swiglu(FakeSwiGLU, torch, FakeFunctional, stats)
        z = FakeTensor(TARGET_SHAPE, device=FakeDevice("cpu", None))
        module = FakeModule(z)

        result = module.forward(object())

        self.assertEqual(result[0], "product")
        self.assertEqual(module.projection_calls, 1)
        self.assertEqual(torch.empty_calls, [])
        self.assertEqual(stats["fallback_reasons"], {"device": 1})

    def test_matching_shape_with_wrong_dtype_or_layout_falls_back(self):
        for z, reason in (
            (FakeTensor(TARGET_SHAPE, dtype="fp32"), "dtype"),
            (FakeTensor(TARGET_SHAPE, contiguous=False), "layout"),
            (FakeTensor(TARGET_SHAPE, device=FakeDevice("cuda", 1)), "device"),
            (FakeTensor(TARGET_SHAPE, ptr=8), "alignment"),
        ):
            with self.subTest(reason=reason):
                torch = FakeTorch()
                stats = make_stats()
                _patch_swiglu(FakeSwiGLU, torch, FakeFunctional, stats)
                module = FakeModule(z)

                module.forward(object())

                self.assertEqual(module.projection_calls, 1)
                self.assertEqual(torch.empty_calls, [])
                self.assertEqual(torch.ops._C.calls, [])
                self.assertEqual(stats["fallback_reasons"], {reason: 1})


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import sys
import unittest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "custom_nodes" / "ComfyUI-H3V100Attention"),
)
from fa1_adapter import (
    UnsupportedH3Attention,
    make_attention_override,
    route_decision,
)


def h3_shape(heads=56, seq=45544, dim=128):
    return (1, heads, seq, dim)


class RouteContractTests(unittest.TestCase):
    def test_h3_refiner42_uses_verified_d128_kernel(self):
        self.assertEqual(route_decision((1,42,4679,128),(1,42,4679,128),
            (1,42,4679,128),42,mask_present=False,skip_reshape=True),"fa1")

    def test_pinned_h3_unmasked_d128_mha_uses_fa1(self):
        shape = h3_shape()
        self.assertEqual(route_decision(
            shape, shape, shape, 56, mask_present=False, skip_reshape=True
        ), "fa1")

    def test_other_head_dimension_falls_back(self):
        q, k, v = h3_shape(heads=32, dim=64), h3_shape(heads=32, dim=64), h3_shape(heads=32, dim=64)
        self.assertEqual(route_decision(
            q, k, v, 32, mask_present=False, skip_reshape=True
        ), "fallback")

    def test_h3_mask_is_rejected(self):
        shape = h3_shape()
        with self.assertRaisesRegex(UnsupportedH3Attention, "does not support masks"):
            route_decision(shape, shape, shape, 56, mask_present=True, skip_reshape=True)

    def test_h3_gqa_is_rejected_instead_of_expanding_kv(self):
        q, k, v = h3_shape(), h3_shape(heads=8), h3_shape(heads=8)
        with self.assertRaisesRegex(UnsupportedH3Attention, "GQA"):
            route_decision(q, k, v, 56, mask_present=False, skip_reshape=True)

    def test_changed_h3_layout_is_rejected(self):
        shape = h3_shape()
        with self.assertRaisesRegex(UnsupportedH3Attention, "skip_reshape"):
            route_decision(shape, shape, shape, 56, mask_present=False, skip_reshape=False)

    def test_non_h3_calls_delegate_to_the_previous_backend(self):
        calls = []
        shape = (1, 14, 100, 128)
        q, k, v = (type("TensorShape", (), {"shape": shape})() for _ in range(3))

        def fallback(*args, **kwargs):
            calls.append((args, kwargs))
            return "fallback-result"

        override = make_attention_override(fallback)
        self.assertEqual(override(q, k, v, 14, mask=None), "fallback-result")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], (q, k, v, 14))
        self.assertIs(calls[0][1]["mask"], None)


if __name__ == "__main__":
    unittest.main()

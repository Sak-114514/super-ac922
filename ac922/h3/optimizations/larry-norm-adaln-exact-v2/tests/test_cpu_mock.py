from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import h3_norm_adaln_exact as exact

BASELINE_SOURCE = ROOT / "source" / "h3_norm_adaln_sm70.py"


def load_baseline_module():
    spec = importlib.util.spec_from_file_location("_test_frozen_norm_baseline", BASELINE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counted_wrapper():
    module = load_baseline_module()
    sm70_norm_adaln = module.rmsnorm_adaln_f32
    calls = {"n": 0}

    def counted_norm_adaln(*args, **kwargs):
        result = sm70_norm_adaln(*args, **kwargs)
        calls["n"] += 1
        return result

    return counted_norm_adaln, sm70_norm_adaln, calls


class SpanChecks(unittest.TestCase):
    def test_valid_partition(self):
        row_indexes = {0: 1, 1: 0}
        self.assertEqual(
            exact._validate_spans([(0, 6, 1), (6, 1024, 0)], row_indexes, 1024),
            [(0, 6, 1), (6, 1024, 0)],
        )

    def test_gap_is_not_hidden_by_fallback(self):
        row_indexes = {0: 0}
        with self.assertRaisesRegex(ValueError, "gap/overlap"):
            exact._validate_spans([(0, 6, 0), (7, 1024, 0)], row_indexes, 1024)

    def test_unknown_row_is_not_hidden_by_fallback(self):
        with self.assertRaisesRegex(ValueError, "missing modulation row"):
            exact._validate_spans([(0, 1024, 9)], {0: 0}, 1024)


class ClosurePatchChecks(unittest.TestCase):
    def test_matching_counted_closure_restores_exact_function(self):
        counted, original, _ = counted_wrapper()
        cell_index = counted.__code__.co_freevars.index("sm70_norm_adaln")
        cell = counted.__closure__[cell_index]
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "norm_exact_ext.mock.so"
            binary.write_bytes(b"cpu-mock-extension")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            replacement = lambda *args, **kwargs: ("fused", None)
            fake_module = types.SimpleNamespace(rmsnorm_adaln_one_span=replacement)
            with patch.object(exact, "load_candidate",
                              return_value=(fake_module, replacement, binary, digest)):
                with exact.temporarily_use_exact_norm(
                    counted, binary_path=binary, expected_binary_sha256=digest
                ) as status:
                    self.assertTrue(status.enabled)
                    active = cell.cell_contents
                    self.assertTrue(callable(active))
                    self.assertIsNot(active, original)
                self.assertFalse(status.enabled)
                self.assertTrue(status.restored)
                self.assertIs(cell.cell_contents, original)

    def test_unmatched_closure_skips_without_mutation(self):
        def unrelated():
            return None

        with exact.temporarily_use_exact_norm(unrelated) as status:
            self.assertFalse(status.enabled)
            self.assertIn("no sm70_norm_adaln closure cell", status.reason)

    def test_wrong_baseline_source_skips(self):
        def wrong_baseline():
            return None

        sm70_norm_adaln = wrong_baseline
        def counted():
            return sm70_norm_adaln()

        with exact.temporarily_use_exact_norm(counted) as status:
            self.assertFalse(status.enabled)
            self.assertIn("baseline source SHA mismatch", status.reason)


class FallbackChecks(unittest.TestCase):
    def test_unsupported_width_uses_original(self):
        class FakeTensor:
            dtype = "f32"
            ndim = 2
            shape = (4, 128)
            is_cuda = True
            device = "cuda:0"

            def is_contiguous(self):
                return True

        class FakeTorch:
            Tensor = FakeTensor
            float32 = "f32"

        sentinel = object()
        original = lambda *args, **kwargs: (sentinel, None)
        fused = exact.make_fused_wrapper(original, lambda *args: None)
        with patch.dict(sys.modules, {"torch": FakeTorch}):
            result = fused(FakeTensor(), object(), object(), row_indexes={0: 0},
                           spans=[(0, 4, 0)], shift_index=3, scale_index=4)
        self.assertIs(result[0], sentinel)


if __name__ == "__main__":
    unittest.main()

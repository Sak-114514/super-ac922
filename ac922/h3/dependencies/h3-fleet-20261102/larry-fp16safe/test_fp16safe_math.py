from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


class FP16SafeContractTests(unittest.TestCase):
    def test_upstream_mit_copy_is_pinned_and_private_diff_uses_fa1(self):
        original = (ROOT / "vendor/original_nodes.py").read_bytes()
        expected = (ROOT / "UPSTREAM_SHA256.txt").read_text().split()[0]
        self.assertEqual(hashlib.sha256(original).hexdigest(), expected)
        text = (ROOT / "fp16safe_native.py").read_text()
        self.assertIn("MiniMax H3 FP16Safe V100 attention needs the model-local D128 FA1 node", text)
        attention = next(node for node in ast.parse(text).body
                         if isinstance(node, ast.FunctionDef) and node.name == "_dit_attn_forward")
        dispatches = [n for n in ast.walk(attention) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name) and n.func.id == '_sm70_h3_attention']
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(len(dispatches[0].args), 6)
        self.assertEqual(dispatches[0].args[3].attr, 'heads')
        self.assertEqual(dispatches[0].args[5].func.id, 'getattr')
        self.assertEqual(dispatches[0].args[5].args[1].value, '_larry_v100_attention')
        self.assertFalse(any(isinstance(n, ast.Call)
                             and isinstance(n.func, ast.Attribute)
                             and n.func.attr == "scaled_dot_product_attention"
                             for n in ast.walk(attention)))
        self.assertIn("fail-closed without a validated V100 FP32 attention kernel", text)
        self.assertNotIn("_PROBE_FORWARD_ONLY", text)
        self.assertNotIn("re-running forward in fp32 mode", text)
        module = ast.parse(text)
        self.assertTrue(any(isinstance(node, ast.FunctionDef) and node.name == "_sm70_h3_attention"
                            for node in module.body))
        wrapper = next(node for node in module.body
                       if isinstance(node, ast.FunctionDef) and node.name == "_model_fwd_wrapper")
        inner = next(node for node in wrapper.body
                     if isinstance(node, ast.FunctionDef) and node.name == "wrapper")
        self.assertNotIn("_PROBE_FORWARD_ONLY", text)
        self.assertNotIn("_PROBE_FORWARD_ONLY", next(node for node in inner.body
                           if isinstance(node, ast.Global)).names)
        self.assertIn("MIT License", (ROOT / "vendor/LICENSE").read_text())

    def test_fixed_power_of_two_mlp_scales_preserve_formula_in_fp32(self):
        # Silu(gate) * (value/16), then /8 into FC2, then 16*8 after FC2.
        for gate, value in ((-585.0, 585.0), (585.0, -585.0), (20.0, 100.0)):
            silu = gate / (1.0 + math.exp(-gate))
            staged = silu * (value / 16.0)
            restored = (staged / 8.0) * 128.0
            original = silu * value
            self.assertAlmostEqual(restored, original, delta=max(1e-8, abs(original) * 1e-12))
            self.assertLess(abs(staged), 65504.0)


if __name__ == "__main__":
    unittest.main()

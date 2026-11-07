from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LANE_FORK = HERE.parent / "sampling" / "lane-fork"
sys.path.insert(0, str(LANE_FORK))
sys.path.insert(0, str(HERE))

import folding
import lora_fold_core


class LarryFoldingTests(unittest.TestCase):
    def test_pinned_header_inventory_has_208_static_and_51_dynamic_pairs(self):
        expected = folding.expected_tensor_shapes()
        self.assertEqual(len(expected), 518)
        self.assertEqual((len(expected) - 2 * 51) // 2, 208)
        self.assertEqual(folding.EXPECTED_PAIRS, 259)
        self.assertEqual(folding.MAIN_STATIC_MODULE_COUNT, 200)
        self.assertEqual(folding.REFINER_STATIC_MODULE_COUNT, 8)
        self.assertEqual(folding.RANK, 64)
        self.assertEqual(folding.MODULES, {
            "q": "attn.to_q", "k": "attn.to_k", "v": "attn.to_v",
            "out": "attn.to_out.0", "fc1": "ff.net.0.proj", "fc2": "ff.net.2"})
        self.assertEqual(folding.expected_shapes("q"), ((64, 5376), (7168, 64)))

        header = {"__metadata__": dict(folding.EXPECTED_METADATA)}
        for key, shape in expected.items():
            header[key] = {"dtype": "BF16", "shape": list(shape)}
        folding.validate_header(header)

        self.assertEqual(
            header["blocks.0.attn.qkv_proj.lora_A.weight"]["shape"], [64, 5376])
        self.assertEqual(
            header["blocks.0.attn.qkv_proj.lora_B.weight"]["shape"], [21504, 64])
        self.assertEqual(
            header["token_refiner.blocks.1.mlp.fc2.lora_B.weight"]["shape"],
            [5376, 64])
        self.assertEqual(
            header["blocks.49.adaln_proj.linear.lora_B.weight"]["shape"],
            [96768, 16])
        self.assertEqual(
            header["final_layer.adaln_proj.linear.lora_B.weight"]["shape"],
            [10752, 16])

    def test_actual_staged_lora_header_matches_pinned_contract_without_hashing_payload(self):
        path = Path(os.environ.get(
            "LARRY_V4600_ASSET",
            HERE.parent / "larry-assets" / "minimax_h3_turbo_v4_step600_ema.safetensors",
        ))
        if not path.is_file():
            self.skipTest(f"staged Larry safetensors not present: {path}")
        header, data_start, payload_size = folding.read_safetensors_header(path)
        actual = {key: tuple(int(v) for v in item["shape"])
                  for key, item in header.items() if key != "__metadata__"}
        self.assertEqual(actual, folding.expected_tensor_shapes())
        self.assertEqual(path.stat().st_size, folding.EXPECTED_BYTES)
        self.assertEqual(len(actual), 518)
        self.assertEqual(data_start + payload_size, folding.EXPECTED_BYTES)
        self.assertEqual(header["__metadata__"], {
            "application": "W_eff = W + lora_B @ lora_A",
            "base_model": "MiniMax-H3",
        })

    def test_header_rejects_missing_key_wrong_shape_dtype_and_metadata(self):
        base = {"__metadata__": dict(folding.EXPECTED_METADATA)}
        for key, shape in folding.expected_tensor_shapes().items():
            base[key] = {"dtype": "BF16", "shape": list(shape)}

        missing = dict(base)
        del missing["blocks.0.attn.qkv_proj.lora_A.weight"]
        with self.assertRaisesRegex(ValueError, "count mismatch|inventory mismatch"):
            folding.validate_header(missing)

        wrong_shape = dict(base)
        wrong_shape["blocks.0.attn.qkv_proj.lora_B.weight"] = {
            "dtype": "BF16", "shape": [7168, 64]}
        with self.assertRaisesRegex(ValueError, "shape changed"):
            folding.validate_header(wrong_shape)

        wrong_dtype = dict(base)
        wrong_dtype["blocks.0.mlp.fc1.lora_A.weight"] = {
            "dtype": "F16", "shape": [64, 5376]}
        with self.assertRaisesRegex(ValueError, "dtype changed"):
            folding.validate_header(wrong_dtype)

        wrong_meta = dict(base)
        wrong_meta["__metadata__"] = {
            "application": "W_eff = W + delta", "base_model": "MiniMax-H3"}
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            folding.validate_header(wrong_meta)

    def test_fused_qkv_splits_b_rows_and_shares_one_a_factor(self):
        down = torch.arange(64 * 5376, dtype=torch.float32).reshape(64, 5376).to(torch.bfloat16)
        up = torch.arange(6 * 64, dtype=torch.float32).reshape(6, 64).to(torch.bfloat16)
        q, k, v = folding.split_fused_qkv(
            down, up, module_prefix="blocks.3", inner_size=2)

        self.assertIs(q.down, down)
        self.assertIs(k.down, down)
        self.assertIs(v.down, down)
        self.assertEqual(q.up.data_ptr(), up[:2].data_ptr())
        self.assertEqual(k.up.data_ptr(), up[2:4].data_ptr())
        self.assertEqual(v.up.data_ptr(), up[4:6].data_ptr())
        self.assertEqual([tuple(part.up.shape) for part in (q, k, v)],
                         [(2, 64), (2, 64), (2, 64)])
        self.assertEqual([part.effective_scale for part in (q, k, v)], [1.0, 1.0, 1.0])
        self.assertEqual([part.module for part in (q, k, v)], [
            "blocks.3.attn.to_q", "blocks.3.attn.to_k", "blocks.3.attn.to_v"])

    def test_static_adapter_matches_native_projection_object_shape(self):
        prefix = "blocks.7"
        tensors = {}
        for module, (input_width, output_width, rank) in folding.STATIC_MODULE_SPECS.items():
            tensors[folding.static_factor_key(prefix, module, "A")] = torch.zeros(
                (rank, input_width), dtype=torch.bfloat16)
            tensors[folding.static_factor_key(prefix, module, "B")] = torch.zeros(
                (output_width, rank), dtype=torch.bfloat16)
        adapter = folding.build_static_adapter(7, prefix=prefix, tensors=tensors)
        for projection in (adapter.q, adapter.k, adapter.v, adapter.out,
                           adapter.fc1, adapter.fc2):
            self.assertTrue(hasattr(projection, "up"))
            self.assertTrue(hasattr(projection, "down"))
            self.assertTrue(hasattr(projection, "rank"))
            self.assertTrue(hasattr(projection, "effective_scale"))
            self.assertEqual(projection.rank, 64)
            self.assertEqual(projection.effective_scale, 1.0)
        self.assertIs(adapter.q.down, adapter.k.down)
        self.assertIs(adapter.k.down, adapter.v.down)
        self.assertEqual(tuple(adapter.q.up.shape), (7168, 64))
        self.assertEqual(tuple(adapter.k.up.shape), (7168, 64))
        self.assertEqual(tuple(adapter.v.up.shape), (7168, 64))

    def test_refiner_namespace_uses_blocks_not_older_refiner_blocks(self):
        self.assertEqual(folding.refiner_prefix(0), "token_refiner.blocks.0")
        self.assertEqual(
            folding.static_factor_key("token_refiner.blocks.1", "attn.qkv_proj", "A"),
            "token_refiner.blocks.1.attn.qkv_proj.lora_A.weight")
        with self.assertRaises(IndexError):
            folding.refiner_prefix(2)

    def test_dense16_fold_matches_existing_engine_and_rounding(self):
        generator = torch.Generator(device="cpu").manual_seed(33103)
        down = torch.randn((4, 9), generator=generator).to(torch.bfloat16)
        up = torch.randn((6, 4), generator=generator).to(torch.bfloat16)
        base = torch.randn((6, 9), generator=generator).to(torch.float16)
        projection = folding.LoraProjection(
            module="blocks.0.mlp.fc1", down=down, up=up,
            rank=4, effective_scale=1.0)

        expected = base.clone()
        lora_fold_core.apply_fold_to_dense16(
            expected, up, down, 1.0, tile_rows=2)
        actual = folding.fold_dense16_projection(
            base.clone(), projection, tile_rows=2)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

        # Lock the legacy fold operation: FP32 B@A, strength=1, FP16 delta,
        # then FP16 addition into the decoded base. Larry is not divided by rank.
        delta16 = torch.mm(up.float(), down.float()).to(torch.float16)
        explicit = base.clone()
        explicit.add_(delta16)
        self.assertTrue(torch.equal(actual.view(torch.int16), explicit.view(torch.int16)))
        divided_by_rank = base.clone()
        lora_fold_core.apply_fold_to_dense16(
            divided_by_rank, up, down, 1.0 / projection.rank, tile_rows=2)
        self.assertFalse(torch.equal(actual.view(torch.int16),
                                     divided_by_rank.view(torch.int16)))

    def test_partial_row_view_uses_matching_up_rows(self):
        generator = torch.Generator(device="cpu").manual_seed(33104)
        down = torch.randn((3, 7), generator=generator).to(torch.bfloat16)
        up = torch.randn((8, 3), generator=generator).to(torch.bfloat16)
        base = torch.randn((3, 7), generator=generator).to(torch.float16)
        projection = folding.LoraProjection("fused", down, up, rank=3, effective_scale=1.0)
        expected = base.clone()
        lora_fold_core.apply_fold_to_dense16(
            expected, up[2:5], down, 1.0, tile_rows=2)
        actual = folding.fold_dense16_projection(
            base.clone(), projection, row_start=2, tile_rows=2)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def test_fold_rejects_non_larry_scale_and_bad_geometry(self):
        base = torch.zeros((2, 3), dtype=torch.float16)
        down = torch.zeros((2, 3), dtype=torch.bfloat16)
        up = torch.zeros((2, 2), dtype=torch.bfloat16)
        wrong_scale = folding.LoraProjection("x", down, up, rank=2,
                                             effective_scale=0.0625)
        with self.assertRaisesRegex(ValueError, "exactly 1.0"):
            folding.fold_dense16_projection(base.clone(), wrong_scale)
        wrong_shape = folding.LoraProjection("x", down[:, :2], up, rank=2,
                                             effective_scale=1.0)
        with self.assertRaisesRegex(ValueError, "A shape"):
            folding.fold_dense16_projection(base.clone(), wrong_shape)

    def test_adaln_is_exposed_as_separate_dynamic_inventory(self):
        self.assertEqual(folding.ADALN_RANK, 16)
        self.assertEqual(folding.TRANSFORMER_BLOCKS + 1, 51)
        self.assertEqual(folding.expected_tensor_shapes()[
            "blocks.0.adaln_proj.linear.lora_A.weight"], (16, 2688))
        self.assertEqual(folding.expected_tensor_shapes()[
            "blocks.0.adaln_proj.linear.lora_B.weight"], (96768, 16))
        self.assertEqual(folding.expected_tensor_shapes()[
            "final_layer.adaln_proj.linear.lora_B.weight"], (10752, 16))
        # Static adapters request only their four matrix projection pairs.
        self.assertNotIn("adaln_proj", [
            name for name in folding.STATIC_MODULE_SPECS])


if __name__ == "__main__":
    unittest.main()

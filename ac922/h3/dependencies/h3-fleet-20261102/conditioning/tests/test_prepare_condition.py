from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prepare_condition as api
from condition_identity import fingerprint
from vendor.prepare_reference import match_dimensions


class PrepareConditionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="h3-condition-test-")
        self.root = Path(self.temp.name)
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("test prompt", encoding="utf-8")
        self.images = []
        for index in range(5):
            path = self.root / f"ref-{index}.bin"
            path.write_bytes(f"image-{index}".encode())
            self.images.append(path)
        self.catalog = api.default_catalog_path()
        self.assets = api.ASSETS_PATH

    def tearDown(self) -> None:
        self.temp.cleanup()

    def args(self, *, profile="ref544", refs=4, width=None, height=None, steps=None):
        refs_path = self.root / f"refs-{refs}.json"
        rows = [{"path": str(path), "role": f"role-{index}", "sha256": api.sha(path)}
                for index, path in enumerate(self.images[:refs])]
        refs_path.write_text(json.dumps({"references": rows}), encoding="utf-8")
        return argparse.Namespace(catalog=self.catalog, assets=self.assets, profile=profile,
                                  prompt_file=self.prompt, refs_json=refs_path,
                                  width=width, height=height, seed=42, steps=steps,
                                  out=self.root / "request")

    def test_default_and_explicit_steps_preserve_profile_lora(self):
        default_req, default_profile, _ = api.resolve_request(self.args())
        override_req, override_profile, _ = api.resolve_request(self.args(steps=6))
        self.assertEqual(default_req["nfe"], 4)
        self.assertEqual(override_req["nfe"], 6)
        self.assertEqual(override_req["nfe_qualification"], "experimental_steps_for_this_lora")
        self.assertEqual(default_profile["lora"]["sha256"], override_profile["lora"]["sha256"])
        self.assertEqual(default_req["condition_fingerprint"], override_req["condition_fingerprint"])

    def test_dynamic_width_height_and_ordered_reference_identity(self):
        req, profile, refs = api.resolve_request(self.args(profile="ref768", width=768, height=1344))
        self.assertEqual((req["width"], req["height"]), (768, 1344))
        self.assertEqual([row["order"] for row in refs], [0, 1, 2, 3])
        identity = req["condition_identity"]
        expected = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(fingerprint(identity), expected)
        self.assertEqual(identity["ordered"], [row["source_sha256"] for row in refs])

    def test_reference_limit_and_canvas_budget_are_explicit(self):
        with self.assertRaisesRegex(ValueError, "supports 1 through 4"):
            api.resolve_request(self.args(refs=5))
        with self.assertRaisesRegex(ValueError, "pixel budget"):
            api.resolve_request(self.args(refs=1, width=960, height=576))
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            api.resolve_request(self.args(refs=1, width=959, height=544))

    def test_reference_hash_mismatch_is_rejected(self):
        refs_path = self.root / "bad-hash.json"
        refs_path.write_text(json.dumps({"references": [{"path": str(self.images[0]),
                                                          "role": "logo", "sha256": "0" * 64}]}))
        args = self.args(refs=1)
        args.refs_json = refs_path
        with self.assertRaisesRegex(ValueError, "SHA does not match"):
            api.resolve_request(args)

    def test_profile_disabled_from_canonical_recipe_cannot_execute(self):
        args = self.args(profile="fasth3-t2v", refs=1)
        with self.assertRaisesRegex(ValueError, "missing or disabled"):
            api.resolve_request(args)

    def test_reference_match_uses_area_not_per_side_canvas_bounds(self):
        # The 608px logo is square and fits the 960x544 pixel budget even
        # though its height is greater than the target canvas height.
        self.assertEqual(match_dimensions(608, 608, 960, 544), (608, 608))
        # A portrait mirror has the exact target area and remains portrait.
        self.assertEqual(match_dimensions(544, 960, 960, 544), (544, 960))
        # A wide source may exceed the nominal canvas width, but its aligned
        # pixel area stays inside the budget with no crop or aspect change.
        width, height = match_dimensions(4000, 1000, 960, 544)
        self.assertGreater(width, 960)
        self.assertEqual(width % 32, 0)
        self.assertEqual(height % 32, 0)
        self.assertLessEqual(width * height, 960 * 544)


if __name__ == "__main__":
    unittest.main()

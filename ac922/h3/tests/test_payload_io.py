import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from service import api, post_job, prepare_job
from service.payload_io import read_verified_float32, request_sha256, scan_float32, sha256_with_identity


class PayloadIOTests(unittest.TestCase):
    def test_checked_f32_bytes_and_scalar_fallback(self):
        values = np.array([0., -0., 1., -2., 1e-40], dtype="<f4")
        data = values.tobytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value.f32"
            path.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(scan_float32(path, expected_bytes=len(data)), digest)
            with patch.dict(sys.modules, {"numpy": None}):
                self.assertEqual(scan_float32(path, expected_bytes=len(data)), digest)
            record = {"bytes": len(data), "sha256": digest}
            loaded = read_verified_float32(path, record, (1, 5))
            self.assertEqual(loaded.tobytes(), data)
            path.write_bytes(bytes(len(data)))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_verified_float32(path, record, (1, 5))

    def test_nonfinite_and_truncated_payloads_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.f32"
            for bad in (float("nan"), float("inf"), -float("inf")):
                data = bytes(1 << 20) + np.array([bad], dtype="<f4").tobytes()
                path.write_bytes(data)
                with self.assertRaises(FloatingPointError):
                    scan_float32(path, expected_bytes=len(data))
                record = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                with self.assertRaises(FloatingPointError):
                    read_verified_float32(path, record, (len(data) // 4,))
            path.write_bytes(b"abc")
            with self.assertRaisesRegex(ValueError, "byte count"):
                scan_float32(path)

    def test_pinned_copy_checks_destination_and_publishes_only_on_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "input", root / "output"
            source.write_bytes(b"pinned content")
            digest = prepare_job.sha256_file(source)
            with patch.object(prepare_job, "sha256_file", wraps=prepare_job.sha256_file) as checks:
                record = prepare_job._copy_checked(source, target, digest)
            self.assertEqual(checks.call_count, 1)
            self.assertEqual(record, {"bytes": len(b"pinned content"), "sha256": digest})
            self.assertEqual(target.read_bytes(), source.read_bytes())
            target.unlink()
            source.write_bytes(b"bad replacement")
            with self.assertRaisesRegex(ValueError, "expected receipt"):
                prepare_job._copy_checked(source, target, digest)
            self.assertFalse(target.exists())
            self.assertEqual(list(root.iterdir()), [source])

    def test_denormalization_preserves_rounding_and_reuses_private_array(self):
        rng = np.random.default_rng(284)
        video = rng.normal(size=(1, 24, 3, 5, 7)).astype("<f4")
        mean = rng.normal(size=24).astype("<f4")
        std = rng.normal(size=24).astype("<f4")
        expected = (video * std.reshape(1, 24, 1, 1, 1)
                    + mean.reshape(1, 24, 1, 1, 1)).astype("<f4")
        actual = post_job.denormalize_video(video, mean, std)
        self.assertIs(actual, video)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_refiner_process_receipts_invalidate_when_input_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "refiner.f32"
            path.write_bytes(b"first")
            with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as source:
                digest = request_sha256()
                self.assertEqual(digest(path), digest(path))
                self.assertEqual(source.call_count, 1)
                replacement = path.with_suffix(".tmp")
                replacement.write_bytes(b"other")
                replacement.replace(path)
                self.assertEqual(digest(path), hashlib.sha256(b"other").hexdigest())
                self.assertEqual(source.call_count, 2)

    def test_generated_refiner_command_uses_request_scoped_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "larry-native"
            native.mkdir()
            (native / "prepare_inputs.py").write_text("")
            (native / "run_larry_refiner.py").write_text(
                "import hashlib, json\n"
                "from pathlib import Path\n"
                "reads = []\n"
                "file_digest = hashlib.file_digest\n"
                "def observe(stream, algorithm):\n"
                "    reads.append(stream.name)\n"
                "    return file_digest(stream, algorithm)\n"
                "hashlib.file_digest = observe\n"
                "def _sha(path):\n"
                "    return hashlib.sha256(path.read_bytes()).hexdigest()\n"
                "def main():\n"
                "    path = Path(__file__)\n"
                "    print(json.dumps({'digests': [_sha(path), _sha(path)], 'reads': reads}))\n")
            q4 = root / "q4" / "map.json"
            q4.parent.mkdir()
            helper = q4.parent / "lightx2v_ggml_tensor_reference.py"
            helper.write_text("")
            api = root / "lightx2v-q4-runtime/diagnostics/h3-8step-refiner-v1/h3_8step_refiner.py"
            api.parent.mkdir(parents=True)
            api.write_text("")
            assets = {"q4_map": q4, "adapter": root / "fixture-adapter",
                      "base": {"path": str(root / "fixture-base"), "sha256": "fixture-pin"}}
            command = prepare_job._refiner_command(root, {"python": sys.executable}, assets, root / "bundle")
            result = json.loads(subprocess.check_output(
                command, timeout=5, env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                         "PYTHONDONTWRITEBYTECODE": "1"}))
            self.assertEqual(result["digests"][0], result["digests"][1])
            self.assertEqual([Path(path).resolve() for path in result["reads"]],
                             [(native / "run_larry_refiner.py").resolve()])

    def test_parent_directory_swap_cannot_misassociate_file_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            live, alternative, saved = root / "job", root / "alternative", root / "saved"
            for parent, frames, content in ((live, 124, b"alpha"), (alternative, 243, b"bravo")):
                parent.mkdir()
                (parent / "request.json").write_text(json.dumps({"frames": frames, "explicit_profile": True}))
                (parent / "data").write_bytes(content)

            def temporarily_swapped(read, *args):
                live.rename(saved)
                alternative.rename(live)
                try:
                    return read(*args)
                finally:
                    live.rename(alternative)
                    saved.rename(live)

            instance = api.H3API.__new__(api.H3API)
            instance.jobs_root, instance.routing_cache = root, {}
            load = json.load
            with patch.object(json, "load", side_effect=lambda stream: temporarily_swapped(load, stream)):
                self.assertEqual(instance._routing_options("job"), (True, 124))
            self.assertEqual(instance._routing_options("job"), (True, 124))
            file_digest = hashlib.file_digest
            expected = hashlib.sha256(b"alpha").hexdigest()
            digest = request_sha256()
            with patch.object(hashlib, "file_digest",
                              side_effect=lambda stream, algorithm: temporarily_swapped(file_digest, stream, algorithm)):
                self.assertEqual(digest(live / "data"), expected)
                self.assertEqual(sha256_with_identity(live / "data")[0], expected)
            self.assertEqual(digest(live / "data"), expected)


if __name__ == "__main__":
    unittest.main()

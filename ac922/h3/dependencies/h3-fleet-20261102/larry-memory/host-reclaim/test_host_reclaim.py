"""CPU-only tests for the process-local host heap helper."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).with_name("host_reclaim.py")
SPEC = importlib.util.spec_from_file_location("larry_host_reclaim", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class HostReclaimTests(unittest.TestCase):
    def test_live_python_data_survives_trim(self):
        live = bytearray(b"V100 host weights stay live" * 4096)
        expected = bytes(live)
        result = MODULE.collect_and_trim()
        self.assertEqual(bytes(live), expected)
        self.assertGreaterEqual(result["collected_objects"], 0)
        self.assertIsInstance(result["malloc_trim_supported"], bool)
        self.assertIsInstance(result["malloc_trim_returned_pages"], bool)

    def test_no_torch_or_cuda_imported_by_helper(self):
        # The helper imports only gc and libc bindings; it cannot empty or
        # reconfigure a Torch allocator as a side effect.
        with patch.dict(sys.modules, {"torch": None}), patch(
            "ctypes.CDLL", side_effect=OSError("not glibc")
        ):
            result = MODULE.collect_and_trim()
        self.assertFalse(result["malloc_trim_supported"])
        self.assertNotIn("torch", MODULE.__dict__)


if __name__ == "__main__":
    unittest.main()

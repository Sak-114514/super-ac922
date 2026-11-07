from __future__ import annotations

import ast
import copy
import os
import unittest
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parents[1]
NODE_SOURCE = Path(
    os.environ.get(
        "LARRY_GGUF_NODES",
        "/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI/"
        "custom_nodes/ComfyUI-GGUF/nodes.py",
    )
)
FLAG = "H3_LARRY_KEEP_GGUF_MMAP"
OLD_BLOCK = (
    '            if linked and self.load_device != self.offload_device:\n'
    '                logging.info(f"Attempting to release mmap ({len(linked)})")\n'
    '                for n, m in linked:\n'
    '                    # TODO: possible to OOM, find better way to detach\n'
    '                    m.to(self.load_device).to(self.offload_device)\n'
)
NEW_BLOCK = (
    '            if linked and self.load_device != self.offload_device:\n'
    f'                if os.environ.get("{FLAG}") != "1":\n'
    '                    logging.info(f"Attempting to release mmap ({len(linked)})")\n'
    '                    for n, m in linked:\n'
    '                        # TODO: possible to OOM, find better way to detach\n'
    '                        m.to(self.load_device).to(self.offload_device)\n'
)


def patched_source(source: str) -> str:
    if FLAG in source:
        return source
    if source.count("import collections\n") != 1 or source.count(OLD_BLOCK) != 1:
        raise AssertionError("nodes.py no longer matches the reviewed mmap block")
    return source.replace("import collections\n", "import collections\nimport os\n", 1).replace(
        OLD_BLOCK, NEW_BLOCK, 1
    )


def baseline_source(source: str) -> str:
    if FLAG not in source:
        return source
    restored = source.replace("import os\n", "", 1)
    if restored.count(NEW_BLOCK) != 1:
        raise AssertionError("patched nodes.py no longer matches the reviewed mmap block")
    return restored.replace(NEW_BLOCK, OLD_BLOCK, 1)


def class_methods(source: str) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    module = ast.parse(source)
    cls = next(
        node for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "GGUFModelPatcher"
    )
    return {
        node.name: node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


class MmapReleasePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = NODE_SOURCE.read_text(encoding="utf-8")
        cls.patched = patched_source(cls.source)
        cls.baseline = baseline_source(cls.patched)
        cls.methods_before = class_methods(cls.baseline)
        cls.methods_after = class_methods(cls.patched)

    def test_default_keeps_stock_release_behavior_and_only_exact_one_opts_in(self) -> None:
        guard = ast.parse(f'os.environ.get("{FLAG}") != "1"', mode="eval").body
        evaluate = lambda env: eval(compile(ast.Expression(guard), "<guard>", "eval"), {
            "os": SimpleNamespace(environ=env),
        })
        self.assertTrue(evaluate({}))
        self.assertTrue(evaluate({FLAG: "0"}))
        self.assertTrue(evaluate({FLAG: "true"}))
        self.assertFalse(evaluate({FLAG: "1"}))

    def test_flag_guards_only_the_existing_release_roundtrip(self) -> None:
        tree = ast.parse(self.patched)
        self.assertEqual(sum(isinstance(n, ast.Name) and n.id == "os" for n in ast.walk(tree)), 1)
        self.assertEqual(self.patched.count(f'os.environ.get("{FLAG}")'), 1)

        load = self.methods_after["load"]
        outer = next(
            node for node in ast.walk(load)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "linked and self.load_device != self.offload_device"
        )
        expected_guard = ast.parse(f'os.environ.get("{FLAG}") != "1"', mode="eval").body
        guard = next(
            node for node in outer.body
            if isinstance(node, ast.If)
            and ast.dump(node.test, include_attributes=False)
            == ast.dump(expected_guard, include_attributes=False)
        )
        loop = next(node for node in guard.body if isinstance(node, ast.For))
        self.assertEqual(ast.unparse(loop.iter), "linked")
        self.assertEqual(
            ast.unparse(loop.body[-1].value),
            "m.to(self.load_device).to(self.offload_device)",
        )
        self.assertIn("self.mmap_released = True", ast.unparse(load))
        self.assertIn("self.named_modules_to_munmap = {}", ast.unparse(load))

        before = copy.deepcopy(self.methods_before["load"])
        after = copy.deepcopy(load)
        patched_outer = next(
            node for node in ast.walk(after)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "linked and self.load_device != self.offload_device"
        )
        release_guard = next(node for node in patched_outer.body if isinstance(node, ast.If))
        patched_outer.body = release_guard.body
        self.assertEqual(
            ast.dump(before, include_attributes=False),
            ast.dump(after, include_attributes=False),
        )

    def test_patch_changes_no_other_patcher_method_or_mmap_bookkeeping(self) -> None:
        for name in self.methods_before.keys() | self.methods_after.keys():
            if name == "load":
                continue
            self.assertEqual(
                ast.dump(self.methods_before[name], include_attributes=False),
                ast.dump(self.methods_after[name], include_attributes=False),
                name,
            )
if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Build the existing H3 CPU capture utility with request NFE validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _output_argument(argv: list[str], destination: Path) -> list[str]:
    result = list(argv)
    try:
        index = result.index("-o")
    except ValueError as exc:
        raise ValueError("the frozen capture build command has no -o output") from exc
    result[index + 1] = str(destination)
    return result


def build(identity_path: Path, source: Path, output_dir: Path) -> dict:
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if identity.get("status") != "CPU_SAMPLER_INPUT_GENERATOR_BUILT_NO_GPU":
        raise ValueError("the frozen CPU capture identity receipt is missing or unrecognized")
    if not source.is_file() or "steps >= 2 && steps <= 32" not in source.read_text():
        raise ValueError("capture source must implement the bounded per-request NFE contract")
    output_dir.mkdir(parents=True, exist_ok=False)
    obj = output_dir / "util.cpp.o"
    binary = output_dir / "h3-sampler-input-ref2v-nfe"
    util_cmd = _output_argument(identity["compile_argv_util"], obj)
    link_cmd = _output_argument(identity["compile_argv"], binary)
    source_args = [i for i, value in enumerate(link_cmd)
                   if value.endswith("/sampler_input_capture_cpu.cpp")]
    if len(source_args) != 1:
        raise ValueError("frozen link command did not contain exactly one capture source")
    link_cmd[source_args[0]] = str(source.resolve())
    subprocess.run(util_cmd, check=True)
    subprocess.run(link_cmd, check=True)
    return {"status": "CPU_BUILD_PASS_NOT_GPU_VALIDATED",
            "source": str(source.resolve()), "source_sha256": sha(source),
            "binary": str(binary), "binary_sha256": sha(binary),
            "frozen_base_source": identity["source_sha256"],
            "ggml_archive_sha256": identity["ggml_base_archive_sha256"],
            "commands": [util_cmd, link_cmd]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--identity", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    result = build(a.identity, a.source, a.output_dir)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

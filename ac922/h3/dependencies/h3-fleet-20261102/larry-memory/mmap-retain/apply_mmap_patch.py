#!/usr/bin/env python3
"""Prepare or apply the opt-in GGUF mmap-retention patch on AC922."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


TARGET = Path(
    "/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI/"
    "custom_nodes/ComfyUI-GGUF/nodes.py"
)
EXPECTED_SHA256 = "16be3b08b13de6279fc432addc628320019fcb24963cbc6b52b248de8f06316e"
IMPORT_BEFORE = b"import collections\r\n"
IMPORT_AFTER = b"import collections\r\nimport os\r\n"
BLOCK_BEFORE = (
    b"            if linked and self.load_device != self.offload_device:\r\n"
    b'                logging.info(f"Attempting to release mmap ({len(linked)})")\r\n'
    b"                for n, m in linked:\r\n"
    b"                    # TODO: possible to OOM, find better way to detach\r\n"
    b"                    m.to(self.load_device).to(self.offload_device)\r\n"
)
BLOCK_AFTER = (
    b"            if linked and self.load_device != self.offload_device:\r\n"
    b'                if os.environ.get("H3_LARRY_KEEP_GGUF_MMAP") != "1":\r\n'
    b'                    logging.info(f"Attempting to release mmap ({len(linked)})")\r\n'
    b"                    for n, m in linked:\r\n"
    b"                        # TODO: possible to OOM, find better way to detach\r\n"
    b"                        m.to(self.load_device).to(self.offload_device)\r\n"
)


def prepare(source: bytes) -> bytes:
    if hashlib.sha256(source).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError("nodes.py hash differs from the reviewed baseline")
    if source.count(IMPORT_BEFORE) != 1 or b"import os\r\n" in source:
        raise RuntimeError("nodes.py import anchor differs from the reviewed baseline")
    if source.count(BLOCK_BEFORE) != 1:
        raise RuntimeError("mmap release block differs from the reviewed baseline")
    return source.replace(IMPORT_BEFORE, IMPORT_AFTER, 1).replace(
        BLOCK_BEFORE, BLOCK_AFTER, 1
    )


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"--check", "--apply"}:
        print(f"Usage: {Path(sys.argv[0]).name} --check|--apply", file=sys.stderr)
        return 2

    before = TARGET.read_bytes()
    after = prepare(before)
    print(f"target: {TARGET}")
    print(f"before sha256: {hashlib.sha256(before).hexdigest()}")
    print(f"after sha256:  {hashlib.sha256(after).hexdigest()}")
    if sys.argv[1] == "--check":
        print("check passed; target was not modified")
        return 0

    backup_dir = Path(__file__).resolve().parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = backup_dir / f"nodes.py.pre-mmap-retain-{stamp}.bak"
    shutil.copy2(TARGET, backup)

    mode = TARGET.stat().st_mode & 0o777
    with tempfile.NamedTemporaryFile(
        prefix="nodes.py.mmap-retain-", dir=TARGET.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        output.write(after)
    try:
        os.chmod(temporary, mode)
        os.replace(temporary, TARGET)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"backup: {backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

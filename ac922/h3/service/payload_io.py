"""Read and verify the byte payloads handed between H3 stages."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Callable


def file_identity(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _hash_open_file(stream, identity: tuple[int, int, int, int, int]) -> str:
    value = hashlib.file_digest(stream, "sha256").hexdigest()
    if file_identity(os.fstat(stream.fileno())) != identity:
        raise ValueError(f"payload changed while hashing: {stream.name}")
    return value


def sha256_with_identity(path: Path) -> tuple[str, tuple[int, int, int, int, int]]:
    with path.open("rb") as stream:
        identity = file_identity(os.fstat(stream.fileno()))
        return _hash_open_file(stream, identity), identity


def request_sha256() -> Callable[[Path], str]:
    """Reuse repeated receipts inside one Refiner process."""
    verified: dict[Path, tuple[tuple[int, int, int, int, int], str]] = {}

    def digest(path: Path) -> str:
        source = Path(path)
        with source.open("rb") as stream:
            identity = file_identity(os.fstat(stream.fileno()))
            previous = verified.get(source)
            if previous is not None and previous[0] == identity:
                return previous[1]
            value = _hash_open_file(stream, identity)
            verified[source] = identity, value
            return value

    return digest


def scan_float32(path: Path, *, expected_bytes: int | None = None) -> str:
    """Check little-endian F32 values and hash the same input chunks."""
    try:
        import numpy as np
    except ImportError:
        np = None

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size % 4 or (expected_bytes is not None and before.st_size != expected_bytes):
            raise ValueError(f"F32 payload has an inconsistent byte count: {path}")
        read_bytes = 0
        while chunk := stream.read(1 << 20):
            read_bytes += len(chunk)
            if len(chunk) % 4:
                raise ValueError(f"F32 payload has an inconsistent byte count: {path}")
            if np is None:
                finite = all(math.isfinite(value) for (value,) in struct.iter_unpack("<f", chunk))
            else:
                finite = np.isfinite(np.frombuffer(chunk, dtype="<f4")).all()
            if not finite:
                raise FloatingPointError(f"F32 payload contains NaN or Inf: {path}")
            digest.update(chunk)
        if read_bytes != before.st_size or file_identity(os.fstat(stream.fileno())) != file_identity(before):
            raise ValueError(f"F32 payload changed while it was being checked: {path}")
    return digest.hexdigest()


def read_verified_float32(path: Path, record: dict, shape: tuple[int, ...]):
    """Return the exact array whose bytes were checked against the sampler receipt."""
    import numpy as np

    expected = math.prod(shape) * 4
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != int(record["bytes"]):
            raise ValueError(f"{path.name} file size differs from completed sampler manifest")
        if before.st_size != expected:
            raise ValueError(f"{path.name} byte count does not match required shape")
        data = np.fromfile(stream, dtype="<f4", count=expected // 4)
        if data.nbytes != expected or file_identity(os.fstat(stream.fileno())) != file_identity(before):
            raise ValueError(f"{path.name} changed while it was being read")
    if hashlib.sha256(memoryview(data).cast("B")).hexdigest() != record.get("sha256"):
        raise ValueError(f"{path.name} SHA-256 differs from completed sampler manifest")
    if not np.isfinite(data).all():
        raise FloatingPointError(f"{path.name} contains NaN/Inf")
    return data.reshape(shape)

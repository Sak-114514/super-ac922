"""Load the CPU-prepared eight-point FastH3/FL2VA AdaLN tables for SM70.

The tables bind the published FastH3 T2VA adapter to the matching, unpruned
FL2VA Q4_0 AdaLN weights.  They are a compatibility preparation for this
base-weight path, not a claim that the adapter was trained for Ref2VA.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA = "fasth3-fl2va-q4-0-eight-clean-time-adaln-v1"
TIME_VALUES = (0.0, 1.0 / 37.0, 1.0 / 13.0, 0.1, 0.2, 0.25, 0.5, 0.999)
TIME_TOLERANCE = 1e-6
LAYER_SHAPE = (50, 96768, 8)
FINAL_SHAPE = (10752, 8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Fast4Preparation:
    """Read verified eight-column tables and expose the current AdaLN API."""

    def __init__(self, path: str | Path, *, verify_sha256: bool = True) -> None:
        selected_path = Path(path).expanduser().resolve(strict=True)
        if selected_path.is_file():
            if selected_path.name != "manifest.json":
                raise ValueError("Fast4Preparation file path must name manifest.json")
            manifest_path = selected_path
            self.path = selected_path.parent
        elif selected_path.is_dir():
            self.path = selected_path
            manifest_path = selected_path / "manifest.json"
        else:
            raise ValueError(f"Fast4Preparation path must be a prepared directory or manifest.json: {selected_path}")
        self._manifest: dict[str, Any] = json.loads(manifest_path.read_text())
        if self._manifest.get("schema") != SCHEMA:
            raise ValueError(f"unsupported Fast4 prepared-table schema: {self._manifest.get('schema')!r}")
        if tuple(float(x) for x in self._manifest.get("clean_time_values", ())) != TIME_VALUES:
            raise ValueError("prepared table clean-time order differs from the pinned eight-point contract")
        artifacts = self._manifest.get("artifacts", {})
        required = {"layer_weight_8cols.npy", "layer_bias.npy", "final_weight_8cols.npy", "final_bias.npy"}
        if set(artifacts) != required:
            raise ValueError("prepared-table artifact inventory is incomplete or unexpected")
        if verify_sha256:
            for name, record in artifacts.items():
                artifact_path = self.path / name
                if not artifact_path.is_file() or artifact_path.stat().st_size != record.get("bytes"):
                    raise ValueError(f"prepared artifact missing or wrong-sized: {name}")
                actual = _sha256(artifact_path)
                if actual != record.get("sha256"):
                    raise ValueError(f"prepared artifact SHA-256 mismatch for {name}: {actual}")

        self._layer_weight = np.load(self.path / "layer_weight_8cols.npy", mmap_mode="r", allow_pickle=False)
        self._layer_bias = np.load(self.path / "layer_bias.npy", mmap_mode="r", allow_pickle=False)
        self._final_weight = np.load(self.path / "final_weight_8cols.npy", mmap_mode="r", allow_pickle=False)
        self._final_bias = np.load(self.path / "final_bias.npy", mmap_mode="r", allow_pickle=False)
        expected_shapes = (
            (self._layer_weight, LAYER_SHAPE, "layer weight"),
            (self._layer_bias, (50, 96768), "layer bias"),
            (self._final_weight, FINAL_SHAPE, "final weight"),
            (self._final_bias, (10752,), "final bias"),
        )
        for array, shape, label in expected_shapes:
            if array.shape != shape or array.dtype != np.dtype("<f4"):
                raise ValueError(f"{label} must be little-endian F32 {shape}, got {array.dtype} {array.shape}")

    @property
    def manifest(self) -> dict[str, Any]:
        """The source, hash, dtype, and exact official-consumption ledger."""
        return self._manifest

    @staticmethod
    def _weight(rows: np.ndarray, device: Any) -> Any:
        import torch

        contiguous = np.array(rows, dtype=np.float32, copy=True, order="C")
        if contiguous.ndim != 2 or contiguous.shape[1] != 8:
            raise ValueError(f"prepared AdaLN weight must have eight columns, got {contiguous.shape}")
        return torch.from_numpy(contiguous).to(device)

    def layer_ada(self, index: int, device: Any = "cpu") -> tuple[Any, Any]:
        """Return [96768,8] F32 coefficient columns and [96768] F32 bias."""
        i = int(index)
        if not 0 <= i < 50:
            raise IndexError(index)
        import torch

        weight = self._weight(self._layer_weight[i], device)
        bias = torch.from_numpy(np.array(self._layer_bias[i], dtype=np.float32, copy=True)).to(device)
        return weight, bias

    def final_ada(self, device: Any = "cpu") -> tuple[Any, Any]:
        """Return [10752,8] F32 coefficient columns and [10752] F32 bias."""
        import torch

        weight = self._weight(self._final_weight, device)
        bias = torch.from_numpy(np.array(self._final_bias, dtype=np.float32, copy=True)).to(device)
        return weight, bias

    def curve_rows(self, time_values: Iterable[float], device: Any = "cpu") -> tuple[Any, list[dict[str, float | int]]]:
        """Encode known clean times as one-hot rows; reject every unprepared time."""
        import torch

        if isinstance(time_values, (int, float, np.floating)):
            values = [float(time_values)]
        else:
            values = [float(value) for value in time_values]
        encoded = torch.zeros((len(values), 8), dtype=torch.float32)
        metadata: list[dict[str, float | int]] = []
        for row, value in enumerate(values):
            if not math.isfinite(value):
                raise ValueError(f"non-finite FastH3 clean time: {value}")
            distances = [abs(value - known) for known in TIME_VALUES]
            index = min(range(len(distances)), key=distances.__getitem__)
            error = distances[index]
            if error > TIME_TOLERANCE:
                raise ValueError(
                    f"clean time {value:.9g} is not one of the eight prepared points "
                    f"(nearest {TIME_VALUES[index]:.9g}, error {error:.3g}); interpolation is disabled"
                )
            encoded[row, index] = 1.0
            metadata.append({"time": value, "table_index": index, "matched_time": TIME_VALUES[index], "absolute_error": error})
        return encoded.to(device), metadata


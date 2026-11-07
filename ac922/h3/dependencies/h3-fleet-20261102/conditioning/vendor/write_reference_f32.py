#!/usr/bin/env python3
"""Write RGB F32 in sd::Tensor X-fastest {W,H,C,1} layout.

Do not use the older generic prep_image.py here: its transposed C-order
serialization makes C the fastest changing axis, whereas the Vision probe
indexes x + y*W + c*W*H. This file writes the equivalent contiguous CHW array.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rgb_tensor_x_fastest(rgb_hwc: np.ndarray) -> np.ndarray:
    pixels = np.asarray(rgb_hwc)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("expected HxWx3 RGB pixels")
    # X is dimension 0 in sd::Tensor; C-contiguous C×H×W gives offset
    # x + y*W + c*W*H for every RGB component.
    return np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype="<f4") / np.float32(255.0)


def prepare(image: Path, prefix: Path) -> dict:
    image, prefix = Path(image).resolve(), Path(prefix).resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    data_path = Path(str(prefix) + ".f32")
    meta_path = Path(str(prefix) + ".json")
    if data_path.exists() or meta_path.exists():
        raise FileExistsError(data_path)
    with Image.open(image) as im:
        pixels = np.asarray(im.convert("RGB"), dtype=np.uint8)
    height, width, _ = pixels.shape
    chw = rgb_tensor_x_fastest(pixels)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    chw.tofile(data_path)
    result = {"schema": "h3_ref2va_vision_image_f32_x_fastest_v1",
              "image": str(image), "image_sha256": sha256(image),
              "width": int(width), "height": int(height), "channels": 3,
              "dtype": "float32-le", "layout": "sd::Tensor {W,H,C,1}, x fastest",
              "bytes": data_path.stat().st_size, "output": str(data_path),
              "output_sha256": sha256(data_path),
              "output_values": int(width * height * 3)}
    meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--prefix", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.image, a.prefix), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Prepare one Ref2VA image using H3's match geometry (CPU only).

The resulting PNG is the single shared pixel source for the Qwen vision
encoder and the H3 VAE encoder.  It is resized to pixel dimensions divisible
by 32, as in the current H3 reference path.  This does not claim byte parity
with the upstream C++ area resizer; it records both original and prepared SHA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image


def _round_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(math.floor(value / multiple + 0.5)) * multiple)


def match_dimensions(source_w: int, source_h: int, target_w: int,
                     target_h: int, multiple: int = 32) -> tuple[int, int]:
    if min(source_w, source_h, target_w, target_h, multiple) <= 0:
        raise ValueError("image and canvas dimensions must be positive")
    scale = min(1.0, math.sqrt((target_w * target_h) / (source_w * source_h)))
    width = _round_to_multiple(source_w * scale, multiple)
    height = _round_to_multiple(source_h * scale, multiple)
    target_area = target_w * target_h
    # The upstream match policy constrains total pixel area, not each side
    # independently. Preserve portrait/square references even when one side
    # exceeds the canvas side, while correcting a nearest-grid round-up if it
    # would exceed the actual pixel budget.
    while width * height > target_area:
        if width <= multiple and height <= multiple:
            raise ValueError("canvas area is too small for one aligned image tile")
        width_scale = (width - multiple) / source_w if width > multiple else float("inf")
        height_scale = (height - multiple) / source_h if height > multiple else float("inf")
        if width > multiple and (height <= multiple or width_scale >= height_scale):
            width -= multiple
        else:
            height -= multiple
    return width, height


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(source: Path, output: Path, *, canvas_w: int, canvas_h: int,
            multiple: int = 32, background: tuple[int, int, int] = (0, 0, 0)) -> dict:
    source, output = source.resolve(), output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    meta_path = output.with_suffix(output.suffix + ".json")
    if output.exists() or meta_path.exists():
        raise FileExistsError(output)
    with Image.open(source) as raw:
        rgba = raw.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, background + (255,))
        flattened = Image.alpha_composite(bg, rgba).convert("RGB")
    source_w, source_h = flattened.size
    out_w, out_h = match_dimensions(source_w, source_h, canvas_w, canvas_h, multiple)
    # BOX performs area averaging while reducing. Both encoder branches receive
    # these same pixels; the later VAE probe is told the already-matched size.
    resized = flattened if flattened.size == (out_w, out_h) else flattened.resize((out_w, out_h), Image.Resampling.BOX)
    output.parent.mkdir(parents=True, exist_ok=True)
    resized.save(output, format="PNG", optimize=False)
    result = {
        "schema": "h3_ref2va_match_image_v1",
        "source": str(source),
        "source_sha256": sha256(source),
        "source_size": [source_w, source_h],
        "canvas": [canvas_w, canvas_h],
        "resized_size": [out_w, out_h],
        "alignment_multiple": multiple,
        "resize_rule": "scale=min(1,sqrt(canvas_area/source_area)); round each side to nearest multiple, half-up; reduce grid cells as needed to stay within canvas area",
        "filter": "Pillow BOX for downsampling",
        "shared_input_for_vision_and_vae": True,
        "output": str(output),
        "output_sha256": sha256(output),
    }
    meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--canvas-width", type=int, default=1280)
    p.add_argument("--canvas-height", type=int, default=736)
    p.add_argument("--multiple", type=int, default=32)
    p.add_argument("--background", default="0,0,0")
    a = p.parse_args()
    color = tuple(int(x) for x in a.background.split(","))
    if len(color) != 3 or any(x < 0 or x > 255 for x in color):
        p.error("--background must be three comma-separated bytes")
    print(json.dumps(prepare(a.image, a.out, canvas_w=a.canvas_width,
                             canvas_h=a.canvas_height, multiple=a.multiple,
                             background=color), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

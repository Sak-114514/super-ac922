#!/usr/bin/env python3
"""Write the per-prompt/per-reference provenance input to the 4B MLP head."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prompt", required=True, type=Path)
    p.add_argument("--head", required=True)
    p.add_argument("--head-sha256", required=True)
    p.add_argument("--image", action="append", nargs=2, metavar=("RESIZED_IMAGE", "MATCH_MANIFEST"), required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    refs = []
    for order, (image_raw, meta_raw) in enumerate(a.image):
        image, meta_path = Path(image_raw).resolve(), Path(meta_raw).resolve()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = sha(image)
        if meta.get("output_sha256") != digest:
            raise ValueError(f"image {order + 1} SHA differs from its match manifest")
        refs.append({"order": order + 1, "image_path": str(image), "image_sha256": digest,
                     "image_match_manifest_path": str(meta_path),
                     "image_match_manifest_sha256": sha(meta_path),
                     "resized_size": meta["resized_size"]})
    value = {"schema": "h3_ref2va_4b_v31_mlp_inputs_v1",
             "prompt_path": str(a.prompt.resolve()), "prompt_sha256": sha(a.prompt),
             "tap_layer": 24, "tap_width": 2560, "encoder_tap": 24, "mlp_head": a.head,
             "mlp_head_sha256": a.head_sha256, "references": refs,
             "reference_order_is_token_order": True,
             "one_match_resized_image_used_by_vision_and_vae": True}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "REF2VA_MLP_INPUTS_BOUND", "output": str(a.out),
                      "prompt_sha256": value["prompt_sha256"], "references": len(refs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

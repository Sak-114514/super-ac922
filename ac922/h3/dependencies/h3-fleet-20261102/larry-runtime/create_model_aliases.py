#!/usr/bin/env python3
"""Create private Comfy model-name aliases to existing verified H3 assets."""
from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/home/debian/research/h3-fleet-20261102")
COMFY = ROOT / "larry-runtime/ComfyUI"
BASE = Path("/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf")
LORA = ROOT / "larry-assets/minimax_h3_turbo_v4_step600_ema.safetensors"
LIGHTVAE = Path("/home/user1/ac922-h3-lightvae-20261025/weights/lightvae-lite-h3-decoder.safetensors")


def link(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return
        raise FileExistsError(f"refusing to replace unrelated link {target}")
    if target.exists():
        raise FileExistsError(f"refusing to replace existing file {target}")
    target.symlink_to(source)


def main() -> None:
    assets = json.loads((ROOT / "conditioning/runtime_assets.json").read_text())
    names = {
        "unet": (BASE, COMFY / "models/diffusion_models/larry-ref2va-pruned-Q4_K_M.gguf"),
        "lora": (LORA, COMFY / "models/loras/minimax_h3_turbo_v4_step600_ema.safetensors"),
        "video_vae": (Path(assets["video_vae"]), COMFY / "models/vae/minimax_h3_video_vae_fp16.safetensors"),
        "audio_vae": (Path("/home/user1/ac922-h3-sdcpp-20261024/models/minimax_h3_audio_vae_fp32.safetensors"), COMFY / "models/vae/minimax_h3_audio_vae_fp32.safetensors"),
        "lightvae_decoder": (LIGHTVAE, COMFY / "models/vae/LightVAE/lightvae-lite-h3-decoder.safetensors"),
    }
    for source, target in names.values():
        link(source, target)
    print(json.dumps({key: {"source": str(src), "alias": str(dst),
                            "bytes": src.stat().st_size, "is_symlink": dst.is_symlink()}
                      for key, (src, dst) in names.items()}, indent=2))


if __name__ == "__main__":
    main()

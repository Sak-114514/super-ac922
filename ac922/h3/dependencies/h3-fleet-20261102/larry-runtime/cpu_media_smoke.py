#!/usr/bin/env python3
"""Encode a tiny real Comfy CreateVideo/SaveVideo clip on CPU only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch


ROOT = Path("/home/debian/research/h3-fleet-20261102/larry-runtime")
COMFY = ROOT / "ComfyUI"
OUT = ROOT / "media-smoke"


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.chdir(COMFY)
    sys.path.insert(0, str(COMFY))
    import folder_paths
    from comfy_extras.nodes_video import CreateVideo, SaveVideo

    OUT.mkdir(parents=True, exist_ok=True)
    folder_paths.set_output_directory(str(OUT))
    # Match the real VAEDecodeAudio output contract: [batch, channels, samples].
    audio = {"waveform": torch.zeros((1, 2, 32_000)), "sample_rate": 32_000}
    # Four deterministic, finite RGB frames and one second of silent stereo audio.
    pixels = torch.zeros((4, 64, 64, 3), dtype=torch.float32)
    pixels[:, :, :, 0] = 0.8
    pixels[:, :, :, 1] = torch.linspace(0.0, 0.8, 64).view(1, 1, 64)
    video = CreateVideo.execute(
        images=pixels, fps=4.0, audio=audio, bit_depth=8,
        color_space="sRGB", codec="none", chroma_subsampling="420",
    ).result[0]
    SaveVideo.hidden = SimpleNamespace(extra_pnginfo=None, prompt=None)
    SaveVideo.execute(
        video=video,
        filename_prefix="larry-cpu-media-smoke",
        format="mp4",
        codec={"codec": "h264", "encoding": {"encoding": "re-encode", "crf": 35}},
    )
    clips = sorted(OUT.glob("larry-cpu-media-smoke_*.mp4"), key=lambda p: p.stat().st_mtime)
    if not clips:
        raise FileNotFoundError("Comfy SaveVideo did not produce an MP4")
    clip = clips[-1]
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,nb_frames,sample_rate,channels,pix_fmt,color_range,color_space,color_transfer,color_primaries",
         "-of", "json", str(clip)], check=True, capture_output=True, text=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    video_stream = next(x for x in streams if x["codec_type"] == "video")
    audio_stream = next(x for x in streams if x["codec_type"] == "audio")
    if (video_stream.get("width"), video_stream.get("height"), video_stream.get("nb_frames")) != (64, 64, "4"):
        raise RuntimeError(f"unexpected video stream: {video_stream}")
    expected_sdr = {
        "pix_fmt": "yuv420p",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "iec61966-2-1",
        "color_primaries": "bt709",
    }
    if any(video_stream.get(key) != value for key, value in expected_sdr.items()):
        raise RuntimeError(f"unexpected SDR 8-bit metadata: {video_stream}")
    if (audio_stream.get("sample_rate"), audio_stream.get("channels")) != ("32000", 2):
        raise RuntimeError(f"unexpected audio stream: {audio_stream}")
    decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-f", "null", "-"],
                            check=True, capture_output=True, text=True)
    result = {
        "status": "PASS",
        "backend": "Comfy CreateVideo.execute -> VideoFromComponents -> SaveVideo.execute",
        "input": {"frames": 4, "width": 64, "height": 64, "fps": 4,
                  "audio_sample_rate": 32_000, "audio_channels": 2, "audio_samples": 32_000},
        "streams": streams,
        "full_ffmpeg_decode": "PASS",
        "verified_sdr8": expected_sdr,
        "pyav": __import__("av").__version__,
        "clip": str(clip),
        "bytes": clip.stat().st_size,
    }
    (OUT / "cpu-media-smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

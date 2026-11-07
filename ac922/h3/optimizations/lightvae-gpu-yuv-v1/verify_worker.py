"""Exercise the production pool protocol on an archived 243-frame latent."""
from pathlib import Path
import argparse
import json
import os
import subprocess

import private_pool
from lightvae_fastpath import RELEASE

GPU_UUID = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"
LATENT = Path("/home/debian/research/h3-service/data/jobs/h3-20261104T015213-f995b491/post")
INPUT_SHA = "50c150058a01f036ab7419520d62597e9f4b8aaee9cfaa5e8aa1250bad99bf31"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID or os.getpid() != os.getpgrp()
            or b"fleet_guard.py" not in Path(f"/proc/{os.getppid()}/cmdline").read_bytes()):
        raise RuntimeError("use the existing GPU2 guard")

    args.out.mkdir(parents=True, exist_ok=False)
    parity = args.out / "tensor-parity.json"
    os.environ["H3_VAE_PARITY_RECEIPT"] = str(parity)
    private_pool.WORKER_PATH = Path(__file__).resolve().with_name("parity_worker.py")
    video = args.out / "video.mp4"
    pool = private_pool.Pool(args.out)
    try:
        ready = pool.ensure_ready(timeout_s=90)
        if ready.get("fastpath_release") != RELEASE:
            raise RuntimeError("expected the versioned LightVAE worker")
        result = pool.decode({
            "id": "production-yuv-same-buffer-243f",
            "input_bin": str(LATENT / "video-vae.f32"),
            "input_meta": str(LATENT / "video-vae.json"),
            "output_mp4": str(video),
            "output_meta": str(args.out / "worker-result.json"),
            "expected_output_wh_t": [960, 544, 243],
            "fps": 24, "h264_crf": 0, "h264_preset": "ultrafast", "h264_threads": 2,
        })
    finally:
        pool.shutdown()

    proof = json.loads(parity.read_text())
    decoded = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-map", "0:v:0",
         "-an", "-c:v", "rawvideo", "-pix_fmt", "yuv420p",
         "-f", "hash", "-hash", "sha256", "-"], text=True, timeout=90).strip().split("=")[-1]
    passed = (
        result["input_sha256"] == INPUT_SHA and result["gpu_yuv420p"] is True
        and result["output_finite"] is True
        and proof["frames"] == result["output_video"]["frames"] == 243
        and proof["frames_with_different_bytes"] == proof["yuv_finite_flag"] == 0
        and decoded == proof["yuv_sha256"]
    )
    receipt = {"status": "PASS" if passed else "FAIL", "release": RELEASE, "proof": proof,
               "decoded_sha256": decoded, "input_sha256": result["input_sha256"],
               "actual": result, "timing_scope": "includes same-tensor comparison; not a benchmark"}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "actual"}, indent=2), flush=True)
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())

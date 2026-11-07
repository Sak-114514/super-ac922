"""Test-only comparison of the two exporters on the same decoded tensor."""
from pathlib import Path
import gc
import hashlib
import json
import os
import time

import torch

import lightvae_worker as worker
from lightvae_fastpath import load_yuv_kernel, packed_frames


def main():
    path = Path(os.environ["H3_VAE_PARITY_RECEIPT"])
    yuv = load_yuv_kernel()

    class CheckedPack:
        def pack_yuv420p(self, raw):
            packed, invalid = yuv.pack_yuv420p(raw)
            digest = hashlib.sha256()
            different = 0
            for index, frame in enumerate(packed_frames(packed.cpu(), raw.shape[2])):
                rgb = ((raw[0, :, index].float() + 1.0) * 0.5).clamp(0.0, 1.0)
                expected = worker.rgb_float_to_bt709_yuv420p(
                    rgb.permute(1, 2, 0).contiguous().cpu().numpy()
                )
                different += frame != expected
                digest.update(frame)
            path.write_text(json.dumps({
                "frames": raw.shape[2],
                "frames_with_different_bytes": different,
                "yuv_sha256": digest.hexdigest(),
                "yuv_finite_flag": int(invalid.item()),
            }, indent=2) + "\n")
            return packed, invalid

    worker.load_yuv_kernel = CheckedPack
    worker.main()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    time.sleep(2.5)


if __name__ == "__main__":
    main()

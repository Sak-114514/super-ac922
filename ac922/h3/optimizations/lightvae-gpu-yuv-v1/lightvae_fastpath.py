"""The accepted SM70 video export kernel and its input contract."""
from pathlib import Path
import hashlib
import importlib.util


RELEASE = "lightvae-gpu-yuv-v1"
ROOT = Path(__file__).resolve().parent
YUV_NAME = "_h3_vae_yuv_pack_sm70_trial"
YUV_SHA = "27ae2b905c6110a74a55c713d028e21cd7bc9f08d1f18c35058e92f08c8f2075"


def load_yuv_kernel():
    path = ROOT / (YUV_NAME + ".so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != YUV_SHA:
        raise RuntimeError("LightVAE YUV binary digest differs")
    spec = importlib.util.spec_from_file_location(YUV_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def can_pack_video(raw, torch):
    if (raw.ndim != 5 or raw.dtype not in (torch.float16, torch.float32)
            or not raw.is_contiguous()):
        return False
    batch, channels, frames, height, width = raw.shape
    return (batch == 1 and channels == 3 and 1 <= frames <= 243
            and 0 < height <= 4096 and 0 < width <= 4096
            and height % 2 == 0 and width % 2 == 0 and height * width <= 1 << 20)


def packed_frames(cpu_yuv, frame_count):
    data = memoryview(cpu_yuv.numpy()).cast("B")
    frame_bytes = cpu_yuv.shape[1]
    for index in range(frame_count):
        yield data[index * frame_bytes:(index + 1) * frame_bytes]

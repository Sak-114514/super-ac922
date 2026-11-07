#!/usr/bin/env python3
"""Resident H3 LightVAE worker: one model load, JSONL requests on stdin/stdout."""

from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import time
import traceback

from lightvae_fastpath import RELEASE, can_pack_video, load_yuv_kernel, packed_frames

from lightvae_sm70_decode import (
    RGB_CHANNELS,
    SOURCE_REF,
    SPATIAL_SCALE,
    WEIGHTS_BYTES,
    WEIGHTS_NAME,
    WEIGHTS_SHA256,
    ggml_dims_to_bcthw,
    output_bcthw_to_ggml_dims,
    read_input_sidecar,
    sha256_file,
    verify_upstream_sources,
)
from lightvae_swiglu import install as install_swiglu_fusion
from lightvae_swiglu import reset_stats as reset_swiglu_fusion_stats
from lightvae_swiglu import snapshot_stats as snapshot_swiglu_fusion_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--expected-weights-sha256", default=WEIGHTS_SHA256)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/home/user1/ac922-h3-lightvae-20261025/sources/upstream_lightvae"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-already-denormalized", action="store_true", required=True,
                        help="Required: requests contain raw H3 VAE-domain latents")
    return parser.parse_args()


def validate_job_request(request: object, seen_outputs: set[str]) -> dict:
    if not isinstance(request, dict):
        raise ValueError("each stdin line must be a JSON object")
    required = ("input_bin", "output_meta")
    missing = [key for key in required if not isinstance(request.get(key), str) or not request[key]]
    if missing:
        raise ValueError(f"missing non-empty string fields: {', '.join(missing)}")
    output_f32_value = request.get("output_f32")
    output_mp4_value = request.get("output_mp4")
    if bool(output_f32_value) == bool(output_mp4_value):
        raise ValueError("provide exactly one of output_f32 or output_mp4")
    output_kind = "raw_f32" if output_f32_value else "h264_mp4"
    output_value = output_f32_value if output_f32_value else output_mp4_value
    if not isinstance(output_value, str) or not output_value:
        raise ValueError("selected output path must be a non-empty string")
    input_bin = Path(request["input_bin"]).resolve()
    input_meta = Path(request["input_meta"]).resolve() if request.get("input_meta") else None
    output_path = Path(output_value).resolve()
    output_meta = Path(request["output_meta"]).resolve()
    dims, input_bytes, input_sha, input_meta, sidecar = read_input_sidecar(input_bin, input_meta)
    if output_kind == "h264_mp4":
        if output_path.suffix.lower() != ".mp4":
            raise ValueError("output_mp4 path must end in .mp4")
        fps = request.get("fps")
        if type(fps) not in (int, float) or not math.isfinite(float(fps)) or float(fps) <= 0:
            raise ValueError("MP4 requests require a positive finite fps value")
        crf = request.get("h264_crf", 18)
        if type(crf) is not int or not 0 <= crf <= 51:
            raise ValueError("h264_crf must be an integer from 0 through 51")
        preset = request.get("h264_preset", "veryfast")
        allowed_presets = {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"}
        if not isinstance(preset, str) or preset not in allowed_presets:
            raise ValueError(f"h264_preset must be one of {sorted(allowed_presets)}")
        threads = request.get("h264_threads", 2)
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError("h264_threads must be an integer from 1 through 16")
    else:
        fps, crf, preset, threads = None, None, None, None

    output_paths = {str(output_path), str(output_meta)}
    if len(output_paths) != 2:
        raise ValueError("media output and output_meta must be different paths")
    protected = {str(input_bin), str(input_meta)}
    if output_paths & protected:
        raise ValueError("output path overlaps the input file or sidecar")
    if output_paths & seen_outputs:
        raise ValueError("output path was already used by an earlier request")
    for path in (output_path, output_meta):
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)

    expected = request.get("expected_output_wh_t")
    if expected is not None:
        if (not isinstance(expected, list) or len(expected) != 3
                or any(type(dim) is not int or dim <= 0 for dim in expected)):
            raise ValueError("expected_output_wh_t must be [W,H,T] with three positive integers")
    job_id = request.get("id")
    if job_id is not None and not isinstance(job_id, (str, int)):
        raise ValueError("id must be a string or integer")
    seen_outputs.update(output_paths)
    return {
        "id": job_id,
        "input_bin": input_bin,
        "input_meta": input_meta,
        "input_dims_ggml": dims,
        "input_shape_bcthw": ggml_dims_to_bcthw(dims),
        "input_bytes": input_bytes,
        "input_sha256": input_sha,
        "input_sidecar": sidecar,
        "output_kind": output_kind,
        "output_path": output_path,
        "fps": float(fps) if fps is not None else None,
        "h264_crf": crf,
        "h264_preset": preset,
        "h264_threads": threads,
        "output_meta": output_meta,
        "expected_output_wh_t": expected,
    }


def output_sidecar_fields(dims_ggml: list[int], byte_count: int) -> dict[str, object]:
    if len(dims_ggml) != 5 or any(type(dim) is not int or dim <= 0 for dim in dims_ggml):
        raise ValueError("output GGML shape must contain five positive integer dimensions")
    if byte_count != math.prod(dims_ggml) * 4:
        raise ValueError("output byte count does not match the F32 GGML shape")
    return {"dtype": "float32", "shape": dims_ggml, "bytes": byte_count}


def rgb_float_to_bt709_yuv420p(rgb_frame):
    """Convert one full-range RGB float frame to limited-range BT.709 YUV420p."""
    import numpy as np

    rgb = np.asarray(rgb_frame, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != RGB_CHANNELS:
        raise ValueError(f"expected RGB [H,W,3], got {rgb.shape}")
    height, width, _ = rgb.shape
    if width % 2 or height % 2:
        raise ValueError("YUV420p requires even width and height")
    if not np.isfinite(rgb).all():
        raise ValueError("RGB frame contains NaN/Inf")
    rgb = np.clip(rgb, 0.0, 1.0)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16.0 + 219.0 * (0.2126 * red + 0.7152 * green + 0.0722 * blue)
    cb = 128.0 + 224.0 * (-0.114572 * red - 0.385428 * green + 0.5 * blue)
    cr = 128.0 + 224.0 * (0.5 * red - 0.454153 * green - 0.045847 * blue)
    cb420 = cb.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
    cr420 = cr.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
    planes = (y, cb420, cr420)
    return b"".join(np.rint(np.clip(plane, 0.0, 255.0)).astype(np.uint8).tobytes(order="C")
                     for plane in planes)


def encode_yuv420p_mp4(frames, output_path: Path, width: int, height: int, frame_count: int,
                       fps: float, crf: int, preset: str, threads: int) -> dict[str, object]:
    """Pipe framewise NumPy BT.709 YUV420p directly to x264; no FFmpeg swscale."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("MP4 output requested but ffmpeg is not installed")
    if width % 2 or height % 2:
        raise ValueError("H.264 yuv420p output requires even width and height")
    if output_path.suffix.lower() != ".mp4" or output_path.exists():
        raise ValueError(f"MP4 output path must be a new .mp4 file: {output_path}")
    partial = output_path.with_name(output_path.stem + f".partial.{os.getpid()}.mp4")
    if partial.exists():
        raise FileExistsError(partial)
    argv = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-frames:v", str(frame_count), "-an",
        "-c:v", "libx264", "-threads:v", str(threads), "-preset", preset,
        "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-x264-params", "keyint=1", "-movflags", "+faststart",
        "-f", "mp4", "-n", str(partial),
    ]
    frame_total = 0
    with tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_file)
        try:
            assert process.stdin is not None
            for frame_yuv in frames:
                if not isinstance(frame_yuv, (bytes, bytearray, memoryview)):
                    raise ValueError("YUV420p frame iterator must yield bytes")
                expected_frame_bytes = width * height * 3 // 2
                if len(frame_yuv) != expected_frame_bytes:
                    raise ValueError(f"expected YUV420p frame of {expected_frame_bytes} bytes, got {len(frame_yuv)}")
                process.stdin.write(frame_yuv)
                frame_total += 1
            process.stdin.close()
            return_code = process.wait()
            if frame_total != frame_count:
                raise RuntimeError(f"expected {frame_count} frames, streamed {frame_total}")
            if return_code != 0:
                stderr_file.seek(0)
                message = stderr_file.read(8192).decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg exited {return_code}: {message.strip()}")
            if not partial.is_file() or partial.stat().st_size == 0:
                raise RuntimeError("ffmpeg returned success without an MP4 output")
            os.link(partial, output_path)
            partial.unlink()
        except Exception:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
            raise
        finally:
            if partial.exists():
                partial.unlink()
    return {
        "path": str(output_path),
        "bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
        "frames": frame_total,
        "width": width,
        "height": height,
        "fps": fps,
        "codec": "libx264",
        "container": "mp4",
        "pixel_format": "yuv420p",
        "color_range": "limited/tv",
        "color_primaries": "bt709",
        "color_trc": "bt709",
        "colorspace": "bt709",
        "rgb_input_range": "full/pc",
        "rgb_to_yuv_conversion": "NumPy BT.709 full RGB to limited YUV420p; FFmpeg swscale bypassed",
        "crf": crf,
        "preset": preset,
        "threads": threads,
        "x264_params": "keyint=1",
        "all_intra": True,
        "lossy": True,
    }


def video_tensor_to_yuv420p_frames(video):
    """Yield one CPU BT.709 YUV420p frame at a time from [1,3,T,H,W] RGB."""
    if video.ndim != 5 or video.shape[0] != 1 or video.shape[1] != RGB_CHANNELS:
        raise ValueError("MP4 output requires one RGB video with BCTHW shape [1,3,T,H,W]")
    for frame_index in range(int(video.shape[2])):
        frame_hwc = video[0, :, frame_index].permute(1, 2, 0).contiguous()
        frame_cpu = frame_hwc.to(device="cpu", dtype=frame_hwc.dtype)
        yield rgb_float_to_bt709_yuv420p(frame_cpu.numpy())


def build_raw_input_decoder(decoder_base):
    class RawVaeInputDecoder(decoder_base):
        """Use denormalized GGML latent values but keep upstream tiling/stitching."""

        def _decode_clip(self, latents):
            # The GGML sidecar is already in the VAE latent value space.
            latents = latents.to(self.post_quant_conv.weight.dtype)
            return self.decoder(self.post_quant_conv(latents))

    return RawVaeInputDecoder


def main() -> None:
    args = parse_args()
    if not args.input_already_denormalized:
        raise ValueError("--input-already-denormalized is required")
    if args.expected_weights_sha256.lower() != WEIGHTS_SHA256:
        raise ValueError("worker is pinned to the verified LightVAE checkpoint digest")
    weights = args.weights.resolve()
    source_root = args.source_root.resolve()
    if not weights.is_file() or weights.name != WEIGHTS_NAME:
        raise FileNotFoundError(f"Expected the pinned {WEIGHTS_NAME}: {weights}")

    boot_started = time.monotonic_ns()
    verified_sources = verify_upstream_sources(source_root)
    weights_sha = sha256_file(weights)
    if weights.stat().st_size != WEIGHTS_BYTES or weights_sha.lower() != WEIGHTS_SHA256:
        raise ValueError("LightVAE checkpoint size or SHA-256 mismatch")

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from flash_attn_v100 import flash_attn_bhmd_func
    from lightvae_sm70_decode import WEIGHTS_REPO, WEIGHTS_REVISION

    device = torch.device(args.device)
    if device.type != "cuda" or device.index not in (None, 0):
        raise ValueError("resident worker requires the guard-selected cuda:0 device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    properties = torch.cuda.get_device_properties(device)
    if (properties.major, properties.minor) != (7, 0):
        raise RuntimeError(f"resident H3 FA worker requires V100/SM70, got SM{properties.major}{properties.minor}")

    config_path = source_root / "lightvae" / "config" / "h3-lightvae.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("family") != "h3" or config.get("latent_channels") != 24:
        raise ValueError("Pinned H3 Lite config mismatch")
    sys.path.insert(0, str(source_root))
    from lightvae.h3_lightvae_decoder import Decoder
    swiglu_fusion_stats = install_swiglu_fusion()

    calls: Counter[tuple[int, ...]] = Counter()
    input_layouts: dict[tuple[int, ...], dict[str, object]] = {}
    yuv_kernel = load_yuv_kernel()

    def sm70_h3_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                          is_causal=False, scale=None, enable_gqa=False):
        if query.device.type != "cuda" or query.device.index != 0:
            raise RuntimeError(f"SM70 FA requires guard-selected cuda:0, got {query.device}")
        if properties.major != 7 or properties.minor != 0:
            raise RuntimeError("SM70 FA contract changed during worker lifetime")
        if query.dtype != torch.float16 or key.dtype != torch.float16 or value.dtype != torch.float16:
            raise RuntimeError("H3 SM70 FA requires FP16 Q/K/V")
        if query.shape[-1] != 64 or query.shape != key.shape or query.shape != value.shape:
            raise RuntimeError("H3 LightVAE requires equal D64 dense Q/K/V shapes")
        if attn_mask is not None or dropout_p != 0.0 or is_causal or enable_gqa:
            raise RuntimeError("only unmasked, noncausal H3 self-attention is supported")
        actual_scale = query.shape[-1] ** -0.5 if scale is None else float(scale)
        result = flash_attn_bhmd_func(
            query, key, value, dropout_p=0.0, softmax_scale=actual_scale, causal=False
        )
        shape = tuple(int(dim) for dim in query.shape)
        calls[shape] += 1
        input_layouts[shape] = {
            "q_stride": list(query.stride()),
            "k_stride": list(key.stride()),
            "v_stride": list(value.stride()),
            "qkv_contiguous": bool(query.is_contiguous() and key.is_contiguous() and value.is_contiguous()),
        }
        return result

    functional.scaled_dot_product_attention = sm70_h3_attention
    RawVaeInputDecoder = build_raw_input_decoder(Decoder)
    with torch.inference_mode(), redirect_stdout(sys.stderr):
        decoder = RawVaeInputDecoder(config=config, checkpoint=weights)
        decoder.eval().requires_grad_(False)
        if any(tensor.is_meta for tensor in list(decoder.parameters()) + list(decoder.buffers())):
            raise RuntimeError("checkpoint left meta tensors unresolved")
        for name, tensor in list(decoder.named_parameters()) + list(decoder.named_buffers()):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"checkpoint tensor contains NaN/Inf: {name}")
        decoder.to(device=device, dtype=torch.float16)
        if any(tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
               for tensor in list(decoder.parameters()) + list(decoder.buffers())):
            raise ValueError("FP16 checkpoint contains NaN/Inf after device cast")
        torch.cuda.synchronize(device)

    load_end = time.monotonic_ns()
    total_free, total_device = torch.cuda.mem_get_info(device)
    startup = {
        "type": "ready",
        "status": "READY",
        "fastpath_release": RELEASE,
        "source_ref": SOURCE_REF,
        "verified_source_blobs": len(verified_sources),
        "weights_path": str(weights),
        "weights_bytes": weights.stat().st_size,
        "weights_sha256": weights_sha,
        "weights_repo": WEIGHTS_REPO,
        "weights_revision": WEIGHTS_REVISION,
        "device": str(device),
        "device_name": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "dtype": "float16",
        "decoder_layers": len(decoder.decoder.transformer_blocks),
        "tile_size": decoder.tile_size,
        "tile_overlap": decoder.tile_overlap,
        "model_load_ms": (load_end - boot_started) / 1e6,
        "cuda_allocated_bytes": torch.cuda.memory_allocated(device),
        "cuda_reserved_bytes": torch.cuda.memory_reserved(device),
        "device_free_bytes": total_free,
        "device_total_bytes": total_device,
        "swiglu_fusion": snapshot_swiglu_fusion_stats(swiglu_fusion_stats),
    }
    print(json.dumps(startup, ensure_ascii=False, allow_nan=False), flush=True)

    seen_outputs: set[str] = set()
    processed = 0
    for line_number, line in enumerate(sys.stdin, start=1):
        if not line.strip():
            continue
        request = None
        job_id = None
        job_start = time.monotonic_ns()
        latent_np = latent = raw = video = cpu_video = rgb = None
        try:
            request = json.loads(line)
            if isinstance(request, dict):
                job_id = request.get("id")
                if request.get("cmd") == "shutdown" or request.get("type") == "shutdown":
                    print(json.dumps({"type": "shutdown", "status": "ACK",
                                      "processed_jobs": processed}), flush=True)
                    break
            job = validate_job_request(request, seen_outputs)
            input_read_ms = (time.monotonic_ns() - job_start) / 1e6

            read_start = time.monotonic_ns()
            latent_np = np.fromfile(job["input_bin"], dtype="<f4")
            if latent_np.size != math.prod(job["input_shape_bcthw"]):
                raise ValueError("latent element count differs from sidecar")
            latent_np = latent_np.reshape(job["input_shape_bcthw"])
            if not np.isfinite(latent_np).all():
                raise ValueError("input latent contains NaN/Inf")
            latent = torch.from_numpy(latent_np.copy())
            input_load_ms = (time.monotonic_ns() - read_start) / 1e6

            calls.clear()
            input_layouts.clear()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before_free, _ = torch.cuda.mem_get_info(device)
            h2d_start = time.monotonic_ns()
            latent = latent.to(device=device, dtype=torch.float16)
            torch.cuda.synchronize(device)
            h2d_ms = (time.monotonic_ns() - h2d_start) / 1e6

            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            decode_start = time.monotonic_ns()
            reset_swiglu_fusion_stats(swiglu_fusion_stats)
            with torch.inference_mode(), redirect_stdout(sys.stderr):
                start_event.record()
                raw = decoder(latent)
                gpu_yuv = job["output_kind"] == "h264_mp4" and can_pack_video(raw, torch)
                video = raw if gpu_yuv else ((raw.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                end_event.record()
            end_event.synchronize()
            decode_end = time.monotonic_ns()
            decode_cuda_ms = float(start_event.elapsed_time(end_event))
            decode_wall_ms = (decode_end - decode_start) / 1e6
            output_dims = output_bcthw_to_ggml_dims(tuple(int(dim) for dim in video.shape))
            expected_w = job["input_dims_ggml"][0] * SPATIAL_SCALE
            expected_h = job["input_dims_ggml"][1] * SPATIAL_SCALE
            if output_dims[0] != expected_w or output_dims[1] != expected_h:
                raise ValueError(f"decoded W/H {output_dims[:2]} != H3 spatial scale result {(expected_w, expected_h)}")
            if output_dims[4] != job["input_dims_ggml"][4]:
                raise ValueError("decoded batch dimension differs from input")
            expected_wh_t = job["expected_output_wh_t"]
            if expected_wh_t is not None and output_dims[:3] != expected_wh_t:
                raise ValueError(f"decoded W/H/T {output_dims[:3]} != expected {expected_wh_t}")
            if not gpu_yuv and (not bool(torch.isfinite(raw).all().item())
                                or not bool(torch.isfinite(video).all().item())):
                raise ValueError("decoded output contains NaN/Inf")

            output_shape_bcthw = tuple(int(dim) for dim in video.shape)
            output_path = job["output_path"]
            output_meta = job["output_meta"]
            output_video = None
            export_timings = {}
            if job["output_kind"] == "raw_f32":
                d2h_start = time.monotonic_ns()
                cpu_video = video.to(device="cpu", dtype=torch.float32).contiguous()
                d2h_ms = (time.monotonic_ns() - d2h_start) / 1e6
                rgb = np.asarray(cpu_video.numpy(), dtype="<f4", order="C")
                if not np.isfinite(rgb).all():
                    raise ValueError("host RGB output contains NaN/Inf")
                output_bytes = int(rgb.size) * 4
                output_shape_bcthw = tuple(int(dim) for dim in cpu_video.shape)
                output_dims = output_bcthw_to_ggml_dims(output_shape_bcthw)
                partial = output_path.with_name(output_path.name + f".partial.{os.getpid()}.{line_number}")
                write_start = time.monotonic_ns()
                try:
                    with partial.open("xb") as stream:
                        rgb.tofile(stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    if partial.stat().st_size != output_bytes:
                        raise RuntimeError("raw output byte count mismatch")
                    os.link(partial, output_path)
                    partial.unlink()
                finally:
                    if partial.exists():
                        partial.unlink()
                output_sha = sha256_file(output_path)
                output_write_ms = (time.monotonic_ns() - write_start) / 1e6
                output_sidecar = output_sidecar_fields(output_dims, output_bytes)
            else:
                width, height, frame_count = output_dims[:3]
                mp4_start = time.monotonic_ns()
                if gpu_yuv:
                    packed, invalid = yuv_kernel.pack_yuv420p(raw)
                    if int(invalid.item()):
                        raise FloatingPointError("decoded output contains NaN/Inf")
                    pack_end = time.monotonic_ns()
                    host_yuv = packed.cpu()
                    copy_end = time.monotonic_ns()
                    export_timings = {
                        "gpu_bt709_yuv420p_wall": (pack_end - mp4_start) / 1e6,
                        "packed_yuv_device_to_host": (copy_end - pack_end) / 1e6,
                    }
                    frames = packed_frames(host_yuv, frame_count)
                else:
                    frames = video_tensor_to_yuv420p_frames(video)
                output_video = encode_yuv420p_mp4(
                    frames, output_path, width, height, frame_count,
                    job["fps"], job["h264_crf"], job["h264_preset"], job["h264_threads"],
                )
                if gpu_yuv:
                    output_video["rgb_to_yuv_conversion"] = "SM70 BT.709 limited YUV420p pack"
                    del packed, invalid, host_yuv
                mp4_stream_encode_ms = (time.monotonic_ns() - mp4_start) / 1e6
                output_bytes = output_video["bytes"]
                output_sha = output_video["sha256"]
                output_sidecar = {}
                d2h_ms = None

            cuda_peak_allocated = torch.cuda.max_memory_allocated(device)
            cuda_peak_reserved = torch.cuda.max_memory_reserved(device)
            latent = raw = video = None
            torch.cuda.synchronize(device)
            # Drop cached decode temporaries before the next GPU2 job while
            # keeping the resident decoder model weights allocated.
            torch.cuda.empty_cache()
            cuda_allocated_after_cleanup = torch.cuda.memory_allocated(device)
            cuda_reserved_after_cleanup = torch.cuda.memory_reserved(device)
            after_free, _ = torch.cuda.mem_get_info(device)
            times_ms = {
                "job_validation_and_input_hash": input_read_ms,
                "input_read_and_finite_check": input_load_ms,
                "host_to_device": h2d_ms,
                "decode_and_pixel_map_host_wall": decode_wall_ms,
                "decode_and_pixel_map_cuda_event": decode_cuda_ms,
            }
            if job["output_kind"] == "raw_f32":
                times_ms.update({"device_to_host": d2h_ms, "output_write_and_hash": output_write_ms})
            else:
                if gpu_yuv:
                    times_ms.update(export_timings)
                    times_ms["gpu_yuv420p_and_h264_all_intra_mp4"] = mp4_stream_encode_ms
                else:
                    times_ms["framewise_bt709_yuv420p_and_h264_all_intra_mp4"] = mp4_stream_encode_ms
            times_ms["job_total"] = (time.monotonic_ns() - job_start) / 1e6
            result = {
                "type": "result",
                "status": "PASS",
                "id": job["id"],
                "request_index": processed,
                "phase": "first_request_after_model_load" if processed == 0 else "resident_reuse",
                "input_path": str(job["input_bin"]),
                "input_meta_path": str(job["input_meta"]),
                "input_sha256": job["input_sha256"],
                "input_sidecar": job["input_sidecar"],
                "input_ggml_dims_x_fastest": job["input_dims_ggml"],
                "input_bytes": job["input_bytes"],
                "input_already_denormalized": True,
                "output_format": job["output_kind"],
                "output_path": str(output_path),
                "output_meta_path": str(output_meta),
                "output_sha256": output_sha,
                "output_bytes": output_bytes,
                "output_ggml_dims_x_fastest": output_dims,
                "output_shape_bcthw": list(output_shape_bcthw),
                **output_sidecar,
                "output_video": output_video,
                "output_finite": True,
                "fastpath_release": RELEASE,
                "swiglu_fusion": snapshot_swiglu_fusion_stats(swiglu_fusion_stats),
                "gpu_yuv420p": gpu_yuv,
                "times_ms": times_ms,
                "flash_attention": {
                    "kernel": "flash_attn_v100.flash_attn_bhmd_func",
                    "total_calls": sum(calls.values()),
                    "calls_by_shape_bhmd": {str(shape): count for shape, count in sorted(calls.items())},
                    "input_layouts_by_shape": {str(shape): layout for shape, layout in sorted(input_layouts.items())},
                },
                "memory": {
                    "cuda_peak_allocated_bytes": cuda_peak_allocated,
                    "cuda_peak_reserved_bytes": cuda_peak_reserved,
                    "cuda_allocated_after_cleanup_bytes": cuda_allocated_after_cleanup,
                    "cuda_reserved_after_cleanup_bytes": cuda_reserved_after_cleanup,
                    "device_free_before_job_bytes": before_free,
                    "device_free_after_job_bytes": after_free,
                },
            }
            if not calls:
                raise RuntimeError("decode completed without an SM70 FlashAttention call")
            with output_meta.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
            processed += 1
        except Exception as exc:
            error = {
                "type": "result",
                "status": "ERROR",
                "id": job_id,
                "request_index": processed,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=8),
                "job_elapsed_ms": (time.monotonic_ns() - job_start) / 1e6,
                "swiglu_fusion": snapshot_swiglu_fusion_stats(swiglu_fusion_stats),
            }
            print(json.dumps(error, ensure_ascii=False), flush=True)
        finally:
            latent_np = latent = raw = video = cpu_video = rgb = None

    else:
        print(json.dumps({"type": "shutdown", "status": "EOF", "processed_jobs": processed}), flush=True)


if __name__ == "__main__":
    main()

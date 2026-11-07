#!/usr/bin/env python3
"""Decode the captured H3 VAE input with the pinned standard LightVAE-Lite decoder.

This is a candidate runner, not a completed GPU result. Run only under the
AC922 resource lock with an explicitly selected device and output directory.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
from itertools import chain
import json
import math
import os
from pathlib import Path
import sys
import time


SOURCE_REF = "38b0587d47df9188e3e05973265352962b20ada4"
LATENT_CHANNELS = 24
RGB_CHANNELS = 3
SPATIAL_SCALE = 16
WEIGHTS_NAME = "lightvae-lite-h3-decoder.safetensors"
WEIGHTS_REPO = "lightx2v/LightVAE"
WEIGHTS_REVISION = "4925ea978147b9de492d7a5fd4f9c6d1854ca1cc"
WEIGHTS_BYTES = 3_248_356_840
WEIGHTS_SHA256 = "d060ad616a33f422fcb8395f525d6d71185b5ddb3e016b31cc210ba2c9c06ee9"
WEIGHTS_URL = (f"https://huggingface.co/{WEIGHTS_REPO}/resolve/"
               f"{WEIGHTS_REVISION}/{WEIGHTS_NAME}")
IDENTITY_FIELDS = ("dev", "inode", "size", "mtime_ns", "ctime_ns")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ggml_dims_to_bcthw(dims: list[int]) -> tuple[int, int, int, int, int]:
    """Map GGML x-fastest [W,H,T,C,B] dimensions to model [B,C,T,H,W]."""
    if len(dims) != 5 or any(type(dim) is not int or dim <= 0 for dim in dims):
        raise ValueError("GGML sidecar shape must contain five positive integer dimensions [W,H,T,C,B]")
    width, height, frames, channels, batch = dims
    if channels != LATENT_CHANNELS:
        raise ValueError(f"H3 LightVAE expects {LATENT_CHANNELS} latent channels, got {channels}")
    return batch, channels, frames, height, width


def read_input_sidecar(
    input_bin: Path,
    input_meta: Path | None = None,
) -> tuple[list[int], int, str, Path, dict]:
    """Validate an F32 GGML sidecar and return dimensions, identity, and metadata."""
    input_bin = input_bin.resolve()
    input_meta = (input_meta or input_bin.with_suffix(".json")).resolve()
    if not input_bin.is_file():
        raise FileNotFoundError(input_bin)
    if not input_meta.is_file():
        raise FileNotFoundError(input_meta)
    metadata = json.loads(input_meta.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("dtype") != "float32":
        raise ValueError("GGML sidecar dtype must be float32")
    dims = metadata.get("shape")
    if not isinstance(dims, list):
        raise ValueError("GGML sidecar must contain shape=[W,H,T,C,B]")
    bcthw = ggml_dims_to_bcthw(dims)
    expected_bytes = math.prod(bcthw) * 4
    declared_bytes = metadata.get("bytes")
    if type(declared_bytes) is not int or declared_bytes != expected_bytes:
        raise ValueError(f"GGML sidecar bytes must equal {expected_bytes}, got {declared_bytes!r}")
    actual_bytes = input_bin.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"Latent file has {actual_bytes} bytes; sidecar shape requires {expected_bytes}")
    input_sha = sha256_file(input_bin)
    declared_sha = metadata.get("sha256")
    if declared_sha is not None and str(declared_sha).lower() != input_sha:
        raise ValueError("GGML sidecar SHA-256 does not match the latent file")
    return dims, expected_bytes, input_sha, input_meta, metadata


def output_bcthw_to_ggml_dims(shape: tuple[int, ...]) -> list[int]:
    if len(shape) != 5:
        raise ValueError(f"Decoded RGB tensor must be rank-5 BCTHW, got {shape}")
    batch, channels, frames, height, width = shape
    if channels != RGB_CHANNELS:
        raise ValueError(f"H3 video decoder must produce {RGB_CHANNELS} RGB channels, got {channels}")
    return [width, height, frames, channels, batch]


def git_blob_sha(path: Path) -> str:
    content = path.read_bytes()
    prefix = b"blob " + str(len(content)).encode("ascii") + b"\0"
    return hashlib.sha1(prefix + content).hexdigest()


def verify_upstream_sources(root: Path) -> list[dict]:
    manifest = root.parent / "lightvae_source_provenance.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Pinned source manifest missing: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("repository") != "ModelTC/LightVAE" or data.get("ref") != SOURCE_REF:
        raise ValueError("Pinned source manifest repository/ref mismatch")
    verified = []
    for item in data["files"]:
        path = root / item["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Pinned source file missing: {path}")
        actual = git_blob_sha(path)
        if actual != item["blob_sha"]:
            raise ValueError(f"Pinned source blob mismatch: {path}: {actual}")
        verified.append({"path": item["path"], "blob_sha": actual})
    return verified


def weights_stat_identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"dev": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def verify_prior_weights_record(record_path: Path, weights_path: Path) -> dict[str, int]:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "PASS_DOWNLOAD_AND_IDENTITY_NO_GPU_COMPUTE":
        raise ValueError("Bootstrap record is not a completed verified download")
    manifest = record.get("manifest")
    expected = {"repository": WEIGHTS_REPO, "revision": WEIGHTS_REVISION,
                "filename": WEIGHTS_NAME, "bytes": WEIGHTS_BYTES,
                "sha256": WEIGHTS_SHA256, "url": WEIGHTS_URL}
    if not isinstance(manifest, dict) or any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Bootstrap manifest does not match fixed official weight revision/bytes/SHA")
    if record.get("weights_sha256") != WEIGHTS_SHA256:
        raise ValueError("Bootstrap full-file SHA does not match the official weight SHA")
    recorded = record.get("weights_identity")
    if not isinstance(recorded, dict) or any(type(recorded.get(key)) is not int for key in IDENTITY_FIELDS):
        raise ValueError("Bootstrap weights_identity is incomplete or malformed")
    if recorded["size"] != WEIGHTS_BYTES:
        raise ValueError("Bootstrap weight identity has the wrong byte count")
    current = weights_stat_identity(weights_path)
    if current != {key: recorded[key] for key in IDENTITY_FIELDS}:
        raise ValueError(f"Weight stat identity changed since bootstrap: {current}")
    return current


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bin", type=Path, required=True,
                        help="Raw F32 little-endian GGML latent file with adjacent .json sidecar")
    parser.add_argument("--input-meta", type=Path,
                        help="GGML sidecar JSON; defaults to input-bin with .json suffix")
    parser.add_argument("--weights", type=Path, required=True,
                        help="Standard lightvae-lite-h3-decoder.safetensors checkpoint")
    parser.add_argument("--output-f32", type=Path, required=True,
                        help="Raw F32 little-endian RGB [0,1], matching SD video_vae_decoded geometry")
    parser.add_argument("--output-meta", type=Path, required=True)
    parser.add_argument("--events-jsonl", type=Path, required=True)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/home/user1/ac922-h3-lightvae-20261025/sources/upstream_lightvae"),
                        help="Pinned read-only LightVAE source tree; defaults to the AC922 copy")
    parser.add_argument("--device", default="cuda:0", help="Explicit selected device, e.g. cuda:0")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--attention-backend", choices=("math", "auto"), default="math",
                        help="Restrict PyTorch SDPA to math by default; auto is a separate candidate")
    parser.add_argument("--warmup", type=int, default=1,
                        help="Number of same-process warmup forwards; first is process-cold, not OS-cold")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Number of timed hot forwards after warmup; final output is saved")
    parser.add_argument("--input-already-denormalized", action="store_true",
                        help="Explicitly accept captured raw VAE latents and skip only the upstream latent mean/std step")
    parser.add_argument("--expected-output-wh-t", type=int, nargs=3, metavar=("W", "H", "T"),
                        help="Optional expected decoded geometry; for 832x480x124 use 832 480 124")
    parser.add_argument("--expected-weights-sha256", help="If supplied, hash and verify the checkpoint")
    parser.add_argument("--hash-weights", action="store_true", help="Hash checkpoint even without an expected digest")
    parser.add_argument("--verified-weights-record", type=Path,
                        help="Prior bootstrap-download.json with official full SHA and unchanged stat identity; no rehash")
    return parser.parse_args()


def preflight(args: argparse.Namespace) -> tuple[list[dict], list[int], int, str, dict, str | None, str | None, dict | None]:
    if args.warmup < 1 or args.repeats < 1:
        raise ValueError("--warmup and --repeats must both be >= 1")
    args.input_bin = args.input_bin.resolve()
    if args.input_meta is not None:
        args.input_meta = args.input_meta.resolve()
    args.weights = args.weights.resolve()
    args.source_root = args.source_root.resolve()
    for path in (args.input_bin, args.weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.weights.name != WEIGHTS_NAME:
        raise ValueError(f"Only the standard {WEIGHTS_NAME} is in scope")
    if args.verified_weights_record and (args.hash_weights or args.expected_weights_sha256):
        raise ValueError("Use either prior verified record or current-process weight hash, not both")
    input_dims, input_bytes, input_sha, args.input_meta, input_sidecar = read_input_sidecar(
        args.input_bin, args.input_meta
    )
    input_shape_bcthw = ggml_dims_to_bcthw(input_dims)
    if not args.input_already_denormalized:
        raise ValueError("This raw-latent adapter requires --input-already-denormalized to prevent double normalization")
    if args.expected_output_wh_t is not None and any(dim <= 0 for dim in args.expected_output_wh_t):
        raise ValueError("--expected-output-wh-t values must be positive")
    outputs = (args.output_f32, args.output_meta, args.events_jsonl)
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("Output paths must be distinct")
    protected_inputs = {args.input_bin, args.input_meta, args.weights}
    if any(path.resolve() in protected_inputs for path in outputs):
        raise ValueError("Output path overlaps an input, sidecar, or checkpoint")
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    verified = verify_upstream_sources(args.source_root)
    weights_sha = None
    weights_hash_verification = None
    weights_identity = None
    if args.verified_weights_record:
        args.verified_weights_record = args.verified_weights_record.resolve()
        weights_identity = verify_prior_weights_record(args.verified_weights_record, args.weights)
        weights_sha = WEIGHTS_SHA256
        weights_hash_verification = "prior bootstrap full SHA + unchanged stat identity"
    elif args.hash_weights or args.expected_weights_sha256:
        weights_sha = sha256_file(args.weights)
        if args.expected_weights_sha256 and weights_sha.lower() != args.expected_weights_sha256.lower():
            raise ValueError(f"Checkpoint SHA-256 mismatch: {weights_sha}")
        weights_hash_verification = ("current process full SHA matched expected value"
                                     if args.expected_weights_sha256 else
                                     "current process computed full SHA; no expected value")
    return (verified, input_dims, input_bytes, input_sha, input_sidecar,
            weights_sha, weights_hash_verification, weights_identity)


def main() -> None:
    args = parse_args()
    started = time.monotonic_ns()
    (verified_sources, input_dims_ggml, input_bytes, input_sha, input_sidecar,
     weights_sha, weights_hash_verification, weights_identity) = preflight(args)
    input_shape_bcthw = ggml_dims_to_bcthw(input_dims_ggml)
    # The imports and CUDA context occur only when this script is actually run.
    # Merely syntax-checking this file does not import torch or touch a GPU.
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sys.path.insert(0, str(args.source_root))
    from lightvae.h3_lightvae_decoder import Decoder

    class RawVaeInputDecoder(Decoder):
        """Adapt only the captured latent value space; keep upstream tiling and stitching."""

        def _decode_clip(self, latents):
            # SD captured video_vae_input after diffusion_to_vae_latents, so the
            # upstream Decoder._decode_clip z*std+mean would apply that twice.
            latents = latents.to(self.post_quant_conv.weight.dtype)
            return self.decoder(self.post_quant_conv(latents))

    config_path = args.source_root / "lightvae" / "config" / "h3-lightvae.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("family") != "h3" or config.get("latent_channels") != 24:
        raise ValueError("Pinned H3 Lite config mismatch")
    device = torch.device(args.device)
    compute_dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Only CUDA or CPU devices are supported")

    def emit(stream, stage: str, start_ns: int, *, end_ns: int | None = None, **detail) -> None:
        end_ns = time.monotonic_ns() if end_ns is None else end_ns
        event = {"stage": stage, "start_monotonic_ns": start_ns,
                 "end_monotonic_ns": end_ns, "elapsed_ms": (end_ns - start_ns) / 1e6,
                 "wall_unix_ns": time.time_ns(), **detail}
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()

    sm70_fa_report = os.environ.get("LIGHTVAE_SM70_FA_REPORT")
    if device.type == "cuda" and not sm70_fa_report:
        raise RuntimeError("CUDA decode must run through lightvae_sm70_runner.py so SM70 FA is verified")
    if sm70_fa_report and args.dtype != "fp16":
        raise ValueError("SM70 FA H3 path requires --dtype fp16")

    with args.events_jsonl.open("x", encoding="utf-8") as events:
        monotonic_clock = time.get_clock_info("monotonic")
        clock_info = {"implementation": monotonic_clock.implementation,
                      "resolution_s": monotonic_clock.resolution,
                      "monotonic": monotonic_clock.monotonic,
                      "adjustable": monotonic_clock.adjustable}
        emit(events, "preflight", started, input_sha256=input_sha, input_sidecar=input_sidecar,
             input_sidecar_path=str(args.input_meta), input_ggml_dims_x_fastest=input_dims_ggml,
             input_bytes=input_bytes,
             weights_sha256=weights_sha, weights_hash_verification=weights_hash_verification,
             weights_identity=weights_identity, source_ref=SOURCE_REF,
             clock="time.monotonic_ns", clock_info=clock_info)
        stage = time.monotonic_ns()
        latent_np = np.fromfile(args.input_bin, dtype="<f4")
        if latent_np.size != math.prod(input_shape_bcthw):
            raise ValueError("Latent element count mismatch")
        # GGML x-fastest [W,H,T,C,B] bytes are C-order [B,C,T,H,W].
        latent_np = latent_np.reshape(input_shape_bcthw)
        if not np.isfinite(latent_np).all():
            raise ValueError("Input latent has NaN/Inf")
        latent = torch.from_numpy(latent_np.copy())
        emit(events, "read_input", stage, shape=list(latent.shape))

        stage = time.monotonic_ns()
        weights_identity_after_load = None
        with torch.inference_mode():
            decoder = RawVaeInputDecoder(config=config, checkpoint=args.weights)
            decoder.eval().requires_grad_(False)
            if any(tensor.is_meta for tensor in chain(decoder.parameters(), decoder.buffers())):
                raise RuntimeError("Checkpoint left meta tensors unresolved")
            # Check before the GPU transfer to keep each check bounded by one CPU tensor.
            for name, tensor in chain(decoder.named_parameters(), decoder.named_buffers()):
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"Checkpoint tensor contains NaN/Inf: {name}")
            if args.verified_weights_record:
                weights_identity_after_load = weights_stat_identity(args.weights)
                if weights_identity_after_load != weights_identity:
                    raise ValueError("Weight stat identity changed during checkpoint load")
            emit(events, "load_checkpoint", stage, layers=len(decoder.decoder.transformer_blocks),
                 tile_size=decoder.tile_size, tile_overlap=decoder.tile_overlap,
                 weights_identity_after_load=weights_identity_after_load)

            stage = time.monotonic_ns()
            decoder.to(device=device, dtype=compute_dtype)
            latent = latent.to(device=device, dtype=compute_dtype)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            emit(events, "transfer_to_device", stage, device=str(device), dtype=args.dtype)

            stage = time.monotonic_ns()
            checked_cast_tensors = 0
            for name, tensor in chain(decoder.named_parameters(), decoder.named_buffers()):
                if tensor.is_floating_point():
                    if not bool(torch.isfinite(tensor).all()):
                        raise ValueError(f"Post-cast checkpoint tensor contains NaN/Inf: {name}")
                    checked_cast_tensors += 1
            if not bool(torch.isfinite(latent).all()):
                raise ValueError("Post-cast latent contains NaN/Inf")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            emit(events, "validate_post_cast_finite", stage, checked_tensors=checked_cast_tensors,
                 dtype=args.dtype)

            # Each forward is synchronized and measured independently. The first
            # is process-cold only: a caller must establish OS cold-page state.
            forward_events = []
            sdp_flags = None
            first_cold_host_ready = None

            def validate_raw_output(raw_tensor, forward_index: int, phase: str) -> None:
                check_start = time.monotonic_ns()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                finite = bool(torch.isfinite(raw_tensor).all())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                emit(events, "validate_raw_decoder_output", check_start,
                     forward_index=forward_index, phase=phase, finite=finite,
                     cuda_peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                if device.type == "cuda" else None))
                if not finite:
                    raise ValueError(f"Raw decoder output contains NaN/Inf at forward {forward_index}")

            for index in range(args.warmup + args.repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                attention_context = (nullcontext() if sm70_fa_report else
                                     sdpa_kernel(SDPBackend.MATH) if args.attention_backend == "math" else
                                     nullcontext())
                with attention_context:
                    if sdp_flags is None:
                        names = ("math_sdp_enabled", "flash_sdp_enabled",
                                 "mem_efficient_sdp_enabled", "cudnn_sdp_enabled")
                        sdp_flags = {name: (bool(getattr(torch.backends.cuda, name)())
                                            if callable(getattr(torch.backends.cuda, name, None)) else None)
                                     for name in names}
                    stage = time.monotonic_ns()
                    if device.type == "cuda":
                        start_event.record()
                    # Keep raw decoder output until an out-of-timing finite
                    # check: pixel clamp can hide +/-Inf.
                    raw = decoder(latent)
                    video = ((raw.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                    if device.type == "cuda":
                        end_event.record()
                        end_event.synchronize()
                        cuda_ms = start_event.elapsed_time(end_event)
                        peak_bytes = torch.cuda.max_memory_allocated(device)
                    else:
                        cuda_ms = None
                        peak_bytes = None
                    output_ggml_dims = output_bcthw_to_ggml_dims(tuple(int(dim) for dim in video.shape))
                    expected_width = input_dims_ggml[0] * SPATIAL_SCALE
                    expected_height = input_dims_ggml[1] * SPATIAL_SCALE
                    if output_ggml_dims[0] != expected_width or output_ggml_dims[1] != expected_height:
                        raise ValueError(
                            f"Decoded spatial geometry {output_ggml_dims[:2]} does not match "
                            f"H3 latent spatial scale {SPATIAL_SCALE}x ({expected_width}, {expected_height})"
                        )
                    if output_ggml_dims[4] != input_dims_ggml[4]:
                        raise ValueError("Decoded batch dimension differs from the input sidecar")
                    if args.expected_output_wh_t is not None and output_ggml_dims[:3] != list(args.expected_output_wh_t):
                        raise ValueError(
                            f"Decoded geometry W/H/T={output_ggml_dims[:3]} does not match "
                            f"--expected-output-wh-t {args.expected_output_wh_t}"
                        )
                    forward_end_ns = time.monotonic_ns()
                event = {"forward_index": index, "phase": ("process_cold" if index == 0 else
                         "warmup" if index < args.warmup else "hot"),
                         "start_monotonic_ns": stage, "end_monotonic_ns": forward_end_ns,
                         "host_wall_ms": (forward_end_ns - stage) / 1e6,
                         "cuda_event_ms": cuda_ms, "cuda_peak_allocated_bytes": peak_bytes}
                forward_events.append(event)
                if index != args.warmup + args.repeats - 1:
                    if index == 0:
                        cold_copy_start_ns = time.monotonic_ns()
                        cold_cpu_video = video.to(device="cpu", dtype=torch.float32).contiguous()
                        cold_host_ready_ns = time.monotonic_ns()
                        first_cold_host_ready = {
                            "forward_start_monotonic_ns": stage,
                            "copy_start_monotonic_ns": cold_copy_start_ns,
                            "host_ready_monotonic_ns": cold_host_ready_ns,
                            "forward_plus_d2h_host_wall_ms": (cold_host_ready_ns - stage) / 1e6,
                            "process_start_to_host_ready_ms": (cold_host_ready_ns - started) / 1e6,
                        }
                        emit(events, "cold_first_forward_d2h", cold_copy_start_ns,
                             end_ns=cold_host_ready_ns, output_shape=list(cold_cpu_video.shape))
                        emit(events, "cold_first_forward_plus_d2h_host_ready", stage,
                             end_ns=cold_host_ready_ns, host_wall_ms=first_cold_host_ready[
                                 "forward_plus_d2h_host_wall_ms"],
                             excludes="raw-output validation, file write, SHA-256")
                        emit(events, "cold_start_to_host_ready", started,
                             end_ns=cold_host_ready_ns, host_wall_ms=first_cold_host_ready[
                                 "process_start_to_host_ready_ms"],
                             includes="preflight, imports, checkpoint load and finite checks, H2D, first forward, D2H",
                             excludes="raw-output validation, file write, SHA-256")
                        del cold_cpu_video
                    validate_raw_output(raw, index, event["phase"])
                    emit(events, "decode_forward_and_sd_pixel_map", stage, end_ns=forward_end_ns,
                         shape=list(video.shape), **{key: value for key, value in event.items()
                                                     if key not in ("start_monotonic_ns", "end_monotonic_ns")})
                    del video, raw

            if first_cold_host_ready is None:
                raise RuntimeError("First forward did not produce a cold host-ready readback")
            final_hot_start_ns = forward_events[-1]["start_monotonic_ns"]
            stage = time.monotonic_ns()
            cpu_video = video.to(device="cpu", dtype=torch.float32).contiguous()
            host_ready_ns = time.monotonic_ns()
            final_event = forward_events[-1]
            emit(events, "decode_forward_and_sd_pixel_map", final_hot_start_ns,
                 end_ns=final_event["end_monotonic_ns"], shape=list(video.shape),
                 **{key: value for key, value in final_event.items()
                    if key not in ("start_monotonic_ns", "end_monotonic_ns")})
            emit(events, "transfer_output_d2h", stage, end_ns=host_ready_ns,
                 output_shape=list(cpu_video.shape))
            final_hot_plus_d2h_ms = (host_ready_ns - final_hot_start_ns) / 1e6
            emit(events, "final_hot_forward_plus_d2h_host_ready", final_hot_start_ns,
                 end_ns=host_ready_ns, host_wall_ms=final_hot_plus_d2h_ms,
                 excludes="output validation, file write, SHA-256")
            validate_raw_output(raw, args.warmup + args.repeats - 1, final_event["phase"])
            del raw

            stage = time.monotonic_ns()
            rgb = np.asarray(cpu_video.numpy(), dtype="<f4", order="C")
            if not np.isfinite(rgb).all():
                raise ValueError("Decoded output has NaN/Inf")
            emit(events, "validate_output", stage, output_min=float(rgb.min()), output_max=float(rgb.max()))

        stage = time.monotonic_ns()
        partial = args.output_f32.with_name(args.output_f32.name + f".partial.{os.getpid()}")
        with partial.open("xb") as stream:
            rgb.tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        output_shape_bcthw = tuple(int(dim) for dim in cpu_video.shape)
        output_dims_ggml = output_bcthw_to_ggml_dims(output_shape_bcthw)
        expected_bytes = int(np.prod(output_shape_bcthw)) * 4
        if partial.stat().st_size != expected_bytes:
            raise RuntimeError("Raw output byte count mismatch")
        os.link(partial, args.output_f32)  # atomic create; never overwrites an existing result
        partial.unlink()
        output_sha = sha256_file(args.output_f32)
        emit(events, "write_output", stage, output_bytes=expected_bytes, output_sha256=output_sha)

        report = {
            "status": "DECODE_COMPLETED", "source_repo": "ModelTC/LightVAE", "source_ref": SOURCE_REF,
            "verified_source_blobs": verified_sources,
            "input_path": str(args.input_bin), "input_sidecar_path": str(args.input_meta),
            "input_sha256": input_sha, "input_bytes": input_bytes,
            "input_sidecar": input_sidecar,
            "input_dtype": "float32 little-endian", "input_ggml_dims_x_fastest": input_dims_ggml,
            "input_value_space": "already denormalized raw H3 VAE latent",
            "latent_adapter": "skip only upstream Decoder._decode_clip z*latents_std+latents_mean",
            "input_already_denormalized_explicit": bool(args.input_already_denormalized),
            "model_input_shape_bcthw": list(input_shape_bcthw),
            "weights_path": str(args.weights), "weights_bytes": args.weights.stat().st_size,
            "weights_sha256": weights_sha,
            "weights_hash_verification": weights_hash_verification,
            "verified_weights_record_path": (str(args.verified_weights_record)
                                             if args.verified_weights_record else None),
            "weights_identity_at_preflight": weights_identity,
            "weights_identity_after_load": weights_identity_after_load,
            "device": str(device), "compute_dtype": args.dtype,
            "attention_backend_policy": "SM70 FlashAttention wrapper" if sm70_fa_report else args.attention_backend,
            "attention_sdp_flags_during_forward": sdp_flags,
            "attention_actual_kernel": ("flash_attn_v100.flash_attn_bhmd_func"
                                         if sm70_fa_report else "not observed; policy and flags only"),
            "flash_attention_call_report": sm70_fa_report,
            "ordinary_cudnn_convolution_policy": "unchanged",
            "decoder_layers": len(decoder.decoder.transformer_blocks),
            "tile_size": decoder.tile_size, "tile_overlap": decoder.tile_overlap,
            "output_path": str(args.output_f32), "output_sha256": output_sha,
            "output_bytes": expected_bytes, "output_dtype": "float32 little-endian",
            "shape": output_dims_ggml,
            "bytes": expected_bytes,
            "dtype": "float32",
            "output_ggml_dims_x_fastest": output_dims_ggml,
            "output_shape_bcthw": list(output_shape_bcthw),
            "output_value_space": "RGB [0,1] clamped, comparable to SD video_vae_decoded",
            "warmup_forwards": args.warmup, "hot_repeats": args.repeats,
            "forward_events": forward_events,
            "first_cold_host_ready": first_cold_host_ready,
            "final_hot_forward_plus_d2h_host_ready_ms": final_hot_plus_d2h_ms,
            "final_hot_forward_plus_d2h_start_monotonic_ns": final_hot_start_ns,
            "final_hot_forward_plus_d2h_end_monotonic_ns": host_ready_ns,
            "monotonic_clock_info": clock_info,
            "first_forward_cold_definition": "process-cold only; OS page-cache coldness unverified",
            "performance_events_path": str(args.events_jsonl),
        }
        with args.output_meta.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        emit(events, "write_metadata", time.monotonic_ns(), path=str(args.output_meta))


if __name__ == "__main__":
    main()

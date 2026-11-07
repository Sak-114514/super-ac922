#!/usr/bin/env python3
"""One saved-latent LightVAE run, two pixel-map / x264 outputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TRIAL = Path(__file__).resolve().parent
WORKER = Path('/home/debian/research/h3-fleet-20261102/post/lightvae_worker.py')
SOURCE = Path('/home/user1/ac922-h3-lightvae-20261025/sources/upstream_lightvae')
WEIGHTS = Path('/home/user1/ac922-h3-lightvae-20261025/weights/lightvae-lite-h3-decoder.safetensors')
JOB = Path('/home/debian/research/h3-service/trials/fp16-projection-promote-20261106/runs/fp16proj-20261106T055335/job')
LATENT = JOB / 'post/video-vae.f32'
META = JOB / 'post/video-vae.json'
UUID = 'GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb'
OUT_WIDTH, OUT_HEIGHT, OUT_FRAMES, OUT_FPS = 768, 1344, 124, 24


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def import_path(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_guard(directory: Path):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID or os.getpid() != os.getpgrp():
        raise RuntimeError('run inside the existing guarded GPU2 process group')
    if not any(b'fleet_guard.py' in x for x in Path('/proc/%s/cmdline' % os.getppid()).read_bytes().split(b'\0')):
        raise RuntimeError('the existing GPU2 guard is not the parent')
    receipt = directory / 'owned.json'
    for _ in range(100):
        if receipt.is_file():
            row = json.loads(receipt.read_text())
            if row.get('pid') == os.getpid() and row.get('gpu_uuid') == UUID:
                return row
        time.sleep(.05)
    raise RuntimeError('guard ownership receipt is missing')


def ffprobe(path: Path):
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_entries',
        'format=duration,size:stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate',
        '-of', 'json', str(path)], text=True, timeout=35)
    return json.loads(out)


def check_decode(path: Path):
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path),
                    '-map', '0:v:0', '-map', '0:a:0', '-f', 'null', '-'],
                   check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--guard-dir', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('CPU preflight requires CUDA to be hidden')
        sidecar=json.loads(META.read_text())
        library=list((TRIAL/'build').glob('_h3_vae_yuv_pack_sm70_trial*.so'))
        if sha(LATENT) != sidecar['sha256'] or len(library) != 1:
            raise RuntimeError('latent or staged SM70 extension preflight failed')
        print(json.dumps({'status':'CPU_PREFLIGHT','cuda_visible_devices':'',
                          'latent_bytes':LATENT.stat().st_size,'latent_sha256':sidecar['sha256'],
                          'extension_sha256':sha(library[0])},indent=2))
        return
    if args.guard_dir is None or args.out is None:
        parser.error('--guard-dir and --out are required for a guarded GPU comparison')
    owner = require_guard(args.guard_dir)
    if args.out.exists():
        raise FileExistsError(args.out)
    sidecar = json.loads(META.read_text())
    if sha(LATENT) != sidecar['sha256']:
        raise ValueError('saved production latent SHA mismatch')
    libraries = list((TRIAL / 'build').glob('_h3_vae_yuv_pack_sm70_trial*.so'))
    if len(libraries) != 1:
        raise FileNotFoundError('isolated SM70 pack module missing or ambiguous')
    if 'torch' in sys.modules:
        raise RuntimeError('Torch imported before guard validation')
    sys.path[:0] = [str(WORKER.parent), str(SOURCE),
                    '/home/debian/h3-clipproj-interop-20261028/lightvae-sm70']
    worker = import_path(WORKER, '_h3_yuv_compare_worker')
    import numpy as np
    import torch
    import torch.nn.functional as functional
    import torch.nn.functional as functional
    from lightvae.h3_lightvae_decoder import Decoder
    from lightvae_sm70_decode import (WEIGHTS_BYTES, WEIGHTS_SHA256,
        read_input_sidecar, ggml_dims_to_bcthw, verify_upstream_sources)
    if WEIGHTS.stat().st_size != WEIGHTS_BYTES or sha(WEIGHTS) != WEIGHTS_SHA256:
        raise ValueError('pinned decoder weights differ')
    source_receipt = verify_upstream_sources(SOURCE)
    config = json.loads((SOURCE / 'lightvae/config/h3-lightvae.json').read_text())
    torch.set_num_threads(4)
    load_start = time.perf_counter()
    decoder = worker.build_raw_input_decoder(Decoder)(config=config, checkpoint=WEIGHTS)
    decoder.eval().requires_grad_(False).to(device='cuda:0', dtype=torch.float16)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    dims, input_bytes, input_sha, _, _ = read_input_sidecar(LATENT, META)
    latent_np = np.fromfile(LATENT, dtype='<f4')
    latent_shape = ggml_dims_to_bcthw(dims)
    if latent_np.nbytes != input_bytes or latent_np.size != int(np.prod(latent_shape)):
        raise ValueError('saved latent dimensions differ from its sidecar')
    latent = torch.from_numpy(latent_np.reshape(latent_shape).copy()).to('cuda:0', dtype=torch.float16)
    from flash_attn_v100 import flash_attn_bhmd_func
    calls = {}
    def baseline_attention(q, k, v, *extra, **kwargs):
        shape_key = json.dumps({'shape': list(q.shape), 'stride': list(q.stride())})
        calls[shape_key] = calls.get(shape_key, 0) + 1
        return flash_attn_bhmd_func(q, k, v, dropout_p=0.0,
                                    softmax_scale=64 ** -0.5, causal=False)
    functional.scaled_dot_product_attention = baseline_attention
    with torch.inference_mode():
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        decode_wall_start = time.perf_counter()
        start_event.record()
        decoded = decoder(latent)
        rgb = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)
        end_event.record()
        end_event.synchronize()
        decode_wall_ms = (time.perf_counter() - decode_wall_start) * 1000
        decode_cuda_ms = start_event.elapsed_time(end_event)
    if tuple(rgb.shape) != (1, 3, OUT_FRAMES, OUT_HEIGHT, OUT_WIDTH) or not torch.isfinite(rgb).all().item():
        raise ValueError('saved latent did not produce finite H3 768p RGB')
    rgb_sha = hashlib.sha256(rgb.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    ext = import_path(libraries[0], '_h3_vae_yuv_pack_sm70_trial')
    args.out.mkdir(parents=True, exist_ok=False)
    variants = []
    for label in ('cpu-framewise', 'gpu-pack'):
        directory = args.out / label
        directory.mkdir(parents=True, exist_ok=False)
        yuv_digest = hashlib.sha256()
        if label == 'cpu-framewise':
            def frames():
                for frame in worker.video_tensor_to_yuv420p_frames(rgb):
                    yuv_digest.update(frame)
                    yield frame
            t0 = time.perf_counter()
            encoded = worker.encode_yuv420p_mp4(
                frames(), directory / 'video.mp4', OUT_WIDTH, OUT_HEIGHT, OUT_FRAMES, 24, 0, 'ultrafast', 2)
            total_ms = (time.perf_counter() - t0) * 1000
            row = {'variant': label, 'pack_cuda_ms': 0.0, 'device_to_host_ms': None,
                   'copy_convert_encode_ms': total_ms}
        else:
            pack_start, pack_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            total_start = time.perf_counter()
            pack_start.record()
            yuv_device, invalid = ext.pack_yuv420p(decoded)
            pack_end.record()
            pack_end.synchronize()
            pack_ms = pack_start.elapsed_time(pack_end)
            if int(invalid.item()) != 0:
                raise FloatingPointError('SM70 pack found nonfinite RGB')
            copy_start = time.perf_counter()
            yuv_host = yuv_device.cpu().contiguous()
            torch.cuda.synchronize()
            copy_ms = (time.perf_counter() - copy_start) * 1000
            data = memoryview(yuv_host.numpy()).cast('B')
            frame_bytes = OUT_WIDTH * OUT_HEIGHT * 3 // 2
            def frames():
                for i in range(OUT_FRAMES):
                    frame = bytes(data[i * frame_bytes:(i + 1) * frame_bytes])
                    yuv_digest.update(frame)
                    yield frame
            t0 = time.perf_counter()
            encoded = worker.encode_yuv420p_mp4(
                frames(), directory / 'video.mp4', OUT_WIDTH, OUT_HEIGHT, OUT_FRAMES, 24, 0, 'ultrafast', 2)
            encode_ms = (time.perf_counter() - t0) * 1000
            total_ms = (time.perf_counter() - total_start) * 1000
            row = {'variant': label, 'pack_cuda_ms': pack_ms, 'device_to_host_ms': copy_ms,
                   'x264_ms': encode_ms, 'copy_convert_encode_ms': total_ms}
            del data, yuv_host, yuv_device, invalid
        metadata = ffprobe(directory / 'video.mp4')
        video = [s for s in metadata['streams'] if s.get('codec_type') == 'video']
        if len(video) != 1 or video[0].get('nb_read_frames') != str(OUT_FRAMES):
            raise RuntimeError('encoded H.264 video is missing frames')
        check_decode(directory / 'video.mp4')
        row.update({'yuv420p_sha256': yuv_digest.hexdigest(),
                    'mp4_sha256': encoded['sha256'], 'mp4_bytes': encoded['bytes'],
                    'ffprobe': metadata, 'full_video_decode': True})
        variants.append(row)
    if variants[0]['yuv420p_sha256'] != variants[1]['yuv420p_sha256']:
        raise ValueError('SM70 packed YUV differs bytewise from CPU conversion')
    if variants[0]['mp4_sha256'] != variants[1]['mp4_sha256']:
        raise ValueError('H.264 encoding differs for the identical YUV stream')
    record = {'status': 'PASS_IDENTICAL_YUV', 'guard': owner, 'input': str(LATENT),
              'input_sha256': input_sha, 'input_bytes': input_bytes,
              'weights_sha256': WEIGHTS_SHA256, 'upstream_source_receipt': source_receipt,
              'lightvae_model_load_seconds': load_seconds,
              'full_vae_decode_cuda_ms': decode_cuda_ms,
              'full_vae_decode_wall_ms': decode_wall_ms,
              'decoder_RGB_sha256': rgb_sha, 'D64_FlashAttention_calls': calls,
              'decoder_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'decoder_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'export_comparisons': variants}
    del rgb, decoded, latent, latent_np, decoder
    import gc
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    record['cuda_allocated_after_cleanup_bytes'] = torch.cuda.memory_allocated()
    record['cuda_reserved_after_cleanup_bytes'] = torch.cuda.memory_reserved()
    (args.out / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
    time.sleep(2.5)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()

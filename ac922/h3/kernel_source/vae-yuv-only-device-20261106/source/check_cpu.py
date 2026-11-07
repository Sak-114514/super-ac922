#!/usr/bin/env python3
"""CPU replay of the source-shared YUV420p packing formula and layout."""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE.parent))
from bt709_screen import BASELINE, EXPORTS, existing_converter


def load_candidate(directory):
    library = directory / 'pack_yuv420p.dylib'
    subprocess.run(['clang++', '-std=c++17', '-O3', '-ffp-contract=off', '-dynamiclib',
                    str(SOURCE / 'pack_cpu.cpp'), '-o', str(library)], check=True, timeout=60)
    native = ctypes.CDLL(str(library))
    functions = {}
    for bits in (16, 32):
        function = getattr(native, f'h3_pack_yuv420p_raw_f{bits}')
        function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_void_p]
        function.restype = ctypes.c_int
        functions[bits] = function
    return functions


def candidate_pack(raw, functions):
    assert raw.dtype in (np.dtype('<f2'), np.dtype('<f4'))
    assert raw.ndim == 4 and raw.shape[0] == 3 and raw.flags.c_contiguous
    _, frames, height, width = raw.shape
    yuv = np.full(frames * height * width * 3 // 2 + 64, 0xa5, dtype=np.uint8)
    status = functions[raw.itemsize * 8](raw.ctypes.data, width, height,
                                        frames, yuv.ctypes.data + 32)
    assert (yuv[:32] == 0xa5).all() and (yuv[-32:] == 0xa5).all()
    return status, yuv[32:-32].tobytes()


def reference_pack(raw, original):
    # Same float cast, rounded add, rounded multiply and clip as the worker.
    rgb = np.clip((raw.astype(np.float32) + np.float32(1)) * np.float32(0.5), 0, 1)
    return b''.join(original(np.moveaxis(rgb[:, frame], 0, 2)) for frame in range(raw.shape[1]))


def check_fixtures(functions, original):
    half = np.arange(65536, dtype=np.uint16)
    finite = half[(half & 0x7c00) != 0x7c00]
    channels = np.stack((finite, np.roll(finite, 37), finite[::-1]))
    exhaustive = channels.reshape(3, 2, 16, 1984).view(np.float16)
    rng = np.random.default_rng(1454)
    near_ties = np.resize((np.arange(219, dtype=np.float32) + 0.5) / np.float32(219), (4, 18, 66))
    near_ties = np.stack([near_ties] * 3) * np.float32(2) - np.float32(1)
    near_ties[:, 1] = np.nextafter(near_ties[:, 1], np.float32(-np.inf))
    near_ties[:, 2] = np.nextafter(near_ties[:, 2], np.float32(np.inf))
    random = rng.uniform(-4, 4, (3, 7, 58, 90)).astype(np.float32)
    edge = np.resize(np.array([-np.finfo(np.float32).max, np.finfo(np.float32).max,
                               -0.0, 0.0, -1.0, 1.0], dtype=np.float32), (3, 2, 18, 66))
    cases = [exhaustive, near_ties, random, edge, random.astype(np.float16)]
    for raw in cases:
        assert candidate_pack(raw, functions) == (0, reference_pack(raw, original))
    for bits in (16, 32):
        for bad in (-np.inf, np.inf, np.nan):
            raw = np.zeros((3, 3, 4, 6), dtype=f'<f{bits // 8}')
            raw[2, 2, 3, 5] = bad
            assert candidate_pack(raw, functions)[0] == 2
        raw = np.zeros((3, 1, 2, 5), dtype=f'<f{bits // 8}')
        assert candidate_pack(raw, functions)[0] == 1
    return {'finite_half_bit_patterns': int(finite.size), 'numerical_cases': len(cases),
            'nonfinite_and_odd_shape_rejections': 8, 'all_output_canaries_unchanged': True}


def check_video(path, functions, original):
    probe = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
         'stream=width,height,nb_frames', '-of', 'json', str(path)], timeout=60))
    stream = probe['streams'][0]
    width, height = int(stream['width']), int(stream['height'])
    frame_bytes = width * height * 3
    labels = ('half', 'float')
    digests = {label: hashlib.sha256() for label in labels}
    timings = {label: {'reference': [], 'candidate': []} for label in labels}
    command = ['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(path), '-map', '0:v:0',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '2', 'pipe:1']
    index = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while data := process.stdout.read(frame_bytes):
            assert len(data) == frame_bytes
            rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            raw32 = np.ascontiguousarray(np.moveaxis(rgb, 2, 0)[:, None, :, :], dtype=np.float32)
            raw32 *= np.float32(2.0 / 255.0)
            raw32 -= np.float32(1.0)
            for label, raw in zip(labels, (raw32.astype(np.float16), raw32)):
                calls = {'reference': lambda: (0, reference_pack(raw, original)),
                         'candidate': lambda: candidate_pack(raw, functions)}
                result = {}
                order = ('reference', 'candidate') if index % 2 == 0 else ('candidate', 'reference')
                for key in order:
                    start = time.perf_counter_ns()
                    result[key] = calls[key]()
                    timings[label][key].append((time.perf_counter_ns() - start) / 1e6)
                assert result['reference'] == result['candidate'] and result['candidate'][0] == 0, (
                    path.name, index, label)
                digests[label].update(result['candidate'][1])
            index += 1
        assert process.wait(timeout=20) == 0
    assert index == int(stream['nb_frames'])
    return {'clip': path.name, 'width': width, 'height': height, 'frames': index,
            'full_rgb_f32_bytes': frame_bytes * 4 * index, 'packed_yuv_bytes': frame_bytes * index // 2,
            'compared_yuv_bytes': frame_bytes * index,
            'exact_output_sha256': {key: value.hexdigest() for key, value in digests.items()},
            'cpu_median_ms_per_frame': {label: {key: statistics.median(times[3:]) for key, times in row.items()}
                                       for label, row in timings.items()}}


def main():
    ptx = (SOURCE / 'pack_yuv420p.sm70.ptx').read_text()
    for instruction in ('.target sm_70', '.entry h3_pack_yuv420p_raw_f16',
                        '.entry h3_pack_yuv420p_raw_f32', 'add.rn.f32', 'mul.rn.f32',
                        'cvt.rni.s32.f32', 'cvt.f32.f16', 'red.global.or.b32'):
        assert instruction in ptx
    assert 'fma.' not in ptx
    with tempfile.TemporaryDirectory(prefix='h3-vae-yuv-cpu-') as directory:
        functions = load_candidate(Path(directory))
        original = existing_converter()
        fixtures = check_fixtures(functions, original)
        clips = [check_video(path, functions, original) for path in sorted(EXPORTS.glob('*.mp4'))]
    sources = [SOURCE / name for name in ('pack_cpu.cpp', 'pack_yuv420p.cu', 'pixel_math.h',
                                          'pack_yuv420p.sm70.ptx', 'check_cpu.py')] + [BASELINE]
    print(json.dumps({'scope': 'Mac CPU C++ vs archived-RGB-derived and synthetic NumPy references',
                      'ptx': 'clang device-source compilation only', 'fixtures': fixtures,
                      'frames': sum(row['frames'] for row in clips),
                      'compared_yuv_bytes': sum(row['compared_yuv_bytes'] for row in clips),
                      'clips': clips, 'sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                 for path in sources}}, indent=2))


if __name__ == '__main__':
    main()

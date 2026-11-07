"""Verify one actual sampler result, decode on the shared GPU2, and mux natively."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from service.payload_io import read_verified_float32

LEGACY_ROOT = Path('/home/debian/research/h3-fleet-20261102')
PYTHON = '/home/user1/ac922-video-a14b-research-20261024/venv/bin/python'
LIGHT_SOCKET = '/dev/shm/h3-fleet-lightvae.sock'
AUDIO_SOCKET = '/dev/shm/h3-fleet-audio.sock'
WORK_LOCK = Path('/dev/shm/h3-fleet-gpu2.lock')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rpc(path, payload, timeout=1800):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(timeout)
        conn.connect(path)
        conn.sendall((json.dumps(payload) + '\n').encode())
        data = b''
        while True:
            part = conn.recv(65536)
            if not part:
                break
            data += part
            if b'\n' in data:
                break
        result = json.loads(data.split(b'\n', 1)[0])
    if result.get('ok') is False:
        raise RuntimeError('decoder rejected request: ' + str(result))
    return result


def temporal_shape(frames, fps=24):
    if type(frames) is not int or not 124 <= frames <= 243 or frames % 17 != 5 or fps != 24:
        raise ValueError('native frame contract requires 124..243 on the 17k+5 grid at24fps')
    return ((frames - 5) // 17) * 5 + 2, round(frames / fps * 40)


def _common():
    source = LEGACY_ROOT / 'larry-native/post/dynamic_handoff.py'
    spec = importlib.util.spec_from_file_location('h3_existing_latent_handoff', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.common


def validate(job, request, manifest, guard, worker):
    profile_id = request['profile']
    profile = read(SERVICE_ROOT / 'config/profiles' / (profile_id + '.json'))
    assets = read(SERVICE_ROOT / 'config/assets.json')
    base, lora = (assets[profile['assets'][key]] for key in ('base', 'lora'))
    effective = manifest.get('generation_parameters', {}).get('effective', {})
    for key in ('profile', 'width', 'height', 'frames', 'fps', 'steps', 'seed'):
        if effective.get(key) != request[key]:
            raise ValueError('actual sampler differs from request: ' + key)
    for key in ('cfg', 'video_shift', 'audio_shift'):
        if effective.get(key) != profile['defaults'][key]:
            raise ValueError('sampler differs from selected recipe: ' + key)
    if guard.get('status') != 'PASS' or guard.get('guard_fault') is not None:
        raise ValueError('sampler job guard is not PASS')
    if guard.get('returncode', 0) != 0:
        raise ValueError('sampler job returned nonzero')
    if (manifest.get('verification', {}).get('gpu_execution') is not True
            or manifest.get('verification', {}).get('step_states_finite') is not True
            or len(manifest.get('execution', {}).get('steps', [])) != request['steps']
            or any(step.get('all_layers_finite') is not True for step in manifest['execution']['steps'])):
        raise ValueError('missing actual finite GPU execution evidence')
    refs = request.get('refs', [])
    if manifest.get('i2v', {}).get('reference_count') != len(refs):
        raise ValueError('actual reference count differs')
    if profile['mode'] == 'text-video' and refs:
        raise ValueError('text-only request contains reference images')
    weights = manifest.get('weights', {})
    if (weights.get('q4_base_path') != base['path']
            or weights.get('q4_base_expected_sha256') != base['sha256']
            or weights.get('adapter_path') != lora['path']
            or weights.get('adapter_file_sha256') != lora['sha256']
            or weights.get('adapter_scale') != profile['defaults']['lora_strength']):
        raise ValueError('actual base/LoRA/strength differs from selected recipe')
    sampled_file = job / 'sample-result.json'
    sampled = read(sampled_file) if sampled_file.is_file() else {}
    identity = sampled.get('job', {}).get('profile_identity', {})
    receipt_path = (identity.get('asset_receipt') or worker.get('asset_receipt')
                    or worker.get('profile_identity', {}).get('asset_receipt'))
    if not receipt_path:
        run = worker.get('run')
        if run and (Path(run) / 'config/asset-receipt.json').is_file():
            receipt_path = str(Path(run) / 'config/asset-receipt.json')
    if not receipt_path:
        raise ValueError('actual worker asset receipt pointer is absent')
    if isinstance(receipt_path, dict):
        # Managed actors expose their verified, source-receipt-bound startup
        # identity directly. Adopted legacy actors expose the receipt filename.
        receipt = receipt_path
        paths = receipt.get('receipt_paths', [])
        if not paths or not all(Path(path).is_file() for path in paths):
            raise ValueError('managed worker startup receipt sources are absent')
        rows = [receipt.get('base', {}), receipt.get('adapter', {})]
        receipt_path = paths
    else:
        receipt = read(receipt_path)
        rows = receipt if isinstance(receipt, list) else receipt.get('assets', [])
    by_path = {item['path']: item for item in rows}
    for selected in (base, lora):
        row = by_path.get(selected['path'], {})
        stat = Path(selected['path']).stat()
        if (row.get('sha256') != selected['sha256'] or row.get('bytes') != stat.st_size
                or row.get('inode') != stat.st_ino):
            raise ValueError('asset changed after actual worker load')
    if request['frames'] != 124 and profile_id.endswith('768'):
        raise ValueError('768p is initially limited to124frames')
    temporal_shape(request['frames'], request['fps'])
    return profile, receipt_path


def prepare(job, request, manifest, out):
    import numpy as np
    common = _common()
    source = job / 'sampling/manifest.json'
    outputs = manifest['outputs']
    records = [outputs[key] for key in ('video_latent', 'audio_latent', 'packed_final_latent')]
    width, height, frames, fps = (request[key] for key in ('width', 'height', 'frames', 'fps'))
    latent_t, audio_t = temporal_shape(frames, fps)
    shapes = [(1, 24, latent_t, height // 16, width // 16), (1, 32, 2, audio_t),
              (1, 25, latent_t, height // 16, width // 16)]
    arrays = []
    for rec, shape in zip(records, shapes):
        if tuple(rec.get('shape', [])) != shape or rec.get('finite') is not True:
            raise ValueError('sampled output shape/finite evidence differs from request')
        path = common._resolve_output_path(source, rec)
        arrays.append(read_verified_float32(path, rec, shape))
    video, audio, packed = arrays
    nv, na = video.size, audio.size
    if (not np.array_equal(packed.reshape(-1)[:nv], video.reshape(-1))
            or not np.array_equal(packed.reshape(-1)[nv:nv + na], audio.reshape(-1))):
        raise ValueError('packed latent does not contain the verified video/audio outputs')
    del packed, arrays
    vae_source = common.VIDEO_VAE_SOURCE.read_text()
    mean = common.parse_channel_constants(vae_source, 'latents_mean')
    std = common.parse_channel_constants(vae_source, 'latents_std')
    denorm = denormalize_video(video, mean, std)
    if not np.isfinite(denorm).all():
        raise FloatingPointError('nonfinite video VAE input')
    common._validate_audio_vae_internal_normalization(common.AUDIO_VAE_SOURCE)
    out.mkdir(parents=True, exist_ok=False)
    vpath = out / 'video-vae.f32'; denorm.tofile(vpath)
    vmeta = out / 'video-vae.json'
    write(vmeta, {'dtype': 'float32', 'shape': [width // 16, height // 16, latent_t, 24, 1],
                  'bytes': vpath.stat().st_size, 'sha256': sha(vpath)})
    prefix = out / 'audio-latent'
    apath = prefix.with_suffix('.bin'); audio.tofile(apath)
    write(prefix.with_suffix('.json'), {'dtype': 'float32', 'shape': [audio_t, 2, 32, 1],
          'bytes': apath.stat().st_size, 'sha256': sha(apath), 'AudioVAE_decode_normalizes_internally': True})
    light_request = {'id': job.name, 'input_bin': str(vpath), 'input_meta': str(vmeta),
                     'output_mp4': str(out / 'native-video.mp4'), 'output_meta': str(out / 'lightvae.json'),
                     'expected_output_wh_t': [width, height, frames], 'fps': fps,
                     'h264_crf': 0, 'h264_preset': 'ultrafast', 'h264_threads': 2,
                     'quality_verified': False}
    write(out / 'lightvae-request.json', light_request)
    return light_request, prefix


def denormalize_video(video, mean, std):
    import numpy as np

    # The legacy expression rounds the multiply before the add. The verified
    # input array is private to this handoff and can hold the rounded result.
    mean = mean.reshape(1, 24, 1, 1, 1)
    std = std.reshape(1, 24, 1, 1, 1)
    if mean.dtype == std.dtype == video.dtype:
        np.multiply(video, std, out=video)
        np.add(video, mean, out=video)
        return video
    return (video * std + mean).astype('<f4')


def post(job, result_file):
    import numpy as np
    request = read(job / 'request.json')
    manifest = read(job / 'sampling/manifest.json')
    guard_file = job / 'guardrec/guard-result.json'
    if not guard_file.is_file():
        guard_file = job / 'sampling/guardrec/guard-result.json'
    guard = read(guard_file); worker = read(job / 'worker.json')
    _, receipt = validate(job, request, manifest, guard, worker)
    out = job / 'post'
    started = time.monotonic()
    resume_video = out.exists()
    if resume_video:
        # Explicit API post retry may reuse only a completed, source-matched
        # video decode. Rebuild its inputs on CPU; never sample or decode video
        # again merely because the independent audio stage failed.
        check_dir = out / 'resume-input-check'
        expected, expected_audio = prepare(job, request, manifest, check_dir)
        light_request = read(out / 'lightvae-request.json')
        audio_prefix = out / 'audio-latent'
        meta = read(light_request['output_meta'])
        expected_video_sha = sha(expected['input_bin'])
        if (sha(light_request['input_bin']) != expected_video_sha
                or meta.get('input_sha256') != expected_video_sha
                or sha(audio_prefix.with_suffix('.bin')) != sha(expected_audio.with_suffix('.bin'))
                or meta.get('status') != 'PASS' or meta.get('output_finite') is not True
                or meta.get('output_sha256') != sha(light_request['output_mp4'])
                or meta.get('output_shape_bcthw') != [1, 3, request['frames'], request['height'], request['width']]
                or meta.get('output_video', {}).get('all_intra') is not True):
            raise ValueError('saved video decode does not match the verified sampler outputs')
        if any((out / name).exists() for name in ('audio.f32', 'audio.json', 'native-audio.mp4')):
            raise FileExistsError('post retry refuses to overwrite existing waveform or final video')
        write(out / 'resume-validation.json', {'source_manifest_sha256': sha(job / 'sampling/manifest.json'),
              'input_sha256': expected_video_sha, 'completed_video_sha256': meta['output_sha256'],
              'video_decode_reused': True, 'main_sampler_rerun': False})
    else:
        light_request, audio_prefix = prepare(job, request, manifest, out)
    preparation_s = time.monotonic() - started
    audio_out = out / 'audio'
    with WORK_LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        decode_start = time.monotonic()
        if not resume_video:
            reply = rpc(LIGHT_SOCKET, {'v': 1, 'op': 'decode', 'request': light_request})
            meta = read(light_request['output_meta'])
            if (reply.get('worker_result', {}).get('status') != 'PASS' or meta.get('status') != 'PASS'
                    or meta.get('output_finite') is not True
                    or meta.get('output_sha256') != sha(light_request['output_mp4'])
                    or meta.get('output_shape_bcthw') != [1, 3, request['frames'], request['height'], request['width']]
                    or meta.get('output_video', {}).get('all_intra') is not True):
                raise ValueError('LightVAE did not attest expected native output')
            write(out / 'lightvae-reply.json', reply)
        audio_client = '/home/debian/research/resident-services-20261102/scripts/audio_submit.py'
        with (out / ('audio-resume.log' if resume_video else 'audio.log')).open('x') as log:
            subprocess.run([PYTHON, audio_client, '--sock', AUDIO_SOCKET, 'decode', '--latent-prefix',
                            str(audio_prefix), '--output-prefix', str(audio_out), '--timeout-s', '600'],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=650)
        decode_s = time.monotonic() - decode_start
    audio_meta = read(audio_out.with_suffix('.json'))
    audio_data = np.fromfile(audio_out.with_suffix('.f32'), dtype='<f4')
    shape = audio_meta.get('output', {}).get('shape', [])
    expected_audio_samples = temporal_shape(request['frames'], request['fps'])[1] * 800
    if (audio_meta.get('sample_rate_hz') != 32000 or len(shape) != 4 or shape[1:] != [2, 1, 1]
            or shape[0] != expected_audio_samples
            or audio_data.size != shape[0] * 2 or not np.isfinite(audio_data).all()):
        raise ValueError('AudioVAE waveform size/shape/finite validation failed')
    interleaved = out / 'audio-interleaved.f32'
    audio_data.reshape(2, shape[0]).T.astype('<f4', order='C').tofile(interleaved)
    target = out / 'native-audio.mp4'
    mux_start = time.monotonic()
    with (out / 'mux.log').open('x') as log:
        subprocess.run(['ffmpeg', '-v', 'error', '-i', light_request['output_mp4'], '-f', 'f32le',
                        '-ar', '32000', '-ac', '2', '-i', str(interleaved), '-map', '0:v:0', '-map', '1:a:0',
                        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-threads:a', '2',
                        '-movflags', '+faststart', str(target)], stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=600)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames',
                                               '-show_streams', '-of', 'json', str(target)], timeout=120))
    video_stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
    audio_stream = next(s for s in probe['streams'] if s['codec_type'] == 'audio')
    if ([int(video_stream[key]) for key in ('width', 'height', 'nb_read_frames')]
            != [request['width'], request['height'], request['frames']]
            or audio_stream['sample_rate'] != '32000' or audio_stream['channels'] != 2
            or abs(float(audio_stream.get('duration', -1)) - expected_audio_samples / 32000) > 0.04):
        raise ValueError('muxed native geometry/audio differs from request')
    result = {'status': 'DONE', 'artifact': str(target), 'sha256': sha(target), 'bytes': target.stat().st_size,
              'profile': request['profile'], 'parameters': request, 'actual_worker_receipt': receipt,
              'gpu_execution': True, 'native_output': True, 'upscaled': False,
              'video_decode_reused': resume_video,
              'sample_manifest_sha256': sha(job / 'sampling/manifest.json'),
              'timing': {'prepare_s': preparation_s, 'decode_s': decode_s,
                         'mux_s': time.monotonic() - mux_start, 'post_s': time.monotonic() - started},
              'streams': probe['streams']}
    write(result_file, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--result-file', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=LEGACY_ROOT)
    args = parser.parse_args()
    if shutil.disk_usage('/home/debian').free < 24 << 30:
        raise OSError('server disk reserve below24GiB')
    print(json.dumps(post(args.job.resolve(), args.result_file.resolve()), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

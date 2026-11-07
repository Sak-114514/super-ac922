"""Submit one existing request to the private author-node ComfyUI route."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from common import read_json, write_json


def stage_inputs(job, input_dir, raw):
    """Expose the exact prepared images to LoadImage, preserving order and bytes."""
    from prepare_larry_condition import sha
    manifest = read_json(raw['raw_clip_manifest'])
    names = []
    cache_key = hashlib.sha256(json.dumps(manifest['reference_sha256s'],
        separators=(',', ':')).encode()).hexdigest()
    target = input_dir / ('larry-refs-' + cache_key)
    target.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(raw['images']):
        source = Path(source).resolve()
        if sha(source) != manifest['reference_sha256s'][index]:
            raise ValueError('prepared reference changed after raw encoding')
        link = target / ('ref-%02d.png' % index)
        if link.is_symlink() and link.resolve() != source:
            raise FileExistsError(link)
        if link.is_file() and not link.is_symlink():
            if sha(link) != sha(source):
                raise FileExistsError(link)
        else:
            # Comfy's input sandbox rejects symlinks that resolve outside input/.
            # Copy exact bytes into that sandbox; never write through the old link.
            staged = link.with_suffix('.png.staged-' + uuid.uuid4().hex)
            shutil.copyfile(source, staged)
            if sha(staged) != sha(source):
                raise OSError('reference staging copy changed the image bytes')
            staged.replace(link)
        names.append(str(link.relative_to(input_dir)))
    return tuple(names), tuple(manifest['reference_sha256s'])


def video_from_history(history, output_dir):
    """Require a real saved MP4 from the structured SaveVideo output."""
    outputs = history.get('outputs', {}).get('15', {})
    for rows in outputs.values():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get('type') != 'output':
                continue
            filename = row.get('filename', '')
            if not filename.lower().endswith('.mp4'):
                continue
            artifact = (output_dir / row.get('subfolder', '') / filename).resolve()
            if not artifact.is_relative_to(output_dir.resolve()):
                raise ValueError('Comfy output path escapes its configured output directory')
            if artifact.is_file() and artifact.stat().st_size:
                return artifact
    raise RuntimeError('Comfy history contains no existing saved MP4 for this request')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8189')
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--unet', required=True)
    parser.add_argument('--video-vae', required=True)
    parser.add_argument('--audio-vae', required=True)
    parser.add_argument('--lora', required=True)
    parser.add_argument('--lightvae-decoder')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--probe-forward-only', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / 'comfy-larry'))
    from backend import ComfyApi, ModelFiles, WorkflowRequest, build_workflow, validate_object_info
    spec = read_json(args.job / 'request.json')
    raw = read_json(args.job / 'raw-result.json')
    names, hashes = stage_inputs(args.job, args.input_dir, raw)
    request = WorkflowRequest(prompt=(args.job / 'prompt.txt').read_bytes().decode('utf-8'),
        reference_images=names, reference_sha256s=hashes, steps=spec['steps'],
        seed=spec['seed'], width=spec['width'], height=spec['height'],
        filename_prefix='larry/' + args.job.name, probe_forward_only=args.probe_forward_only)
    models = ModelFiles(unet_name=args.unet, video_vae_name=args.video_vae,
        audio_vae_name=args.audio_vae, lora_name=args.lora,
        cache_manifest_path=raw['raw_clip_manifest'],
        lightvae_decoder_name=args.lightvae_decoder, sm70_attention=True,
        encoder_only_vae=args.lightvae_decoder is not None, fp16_safe=True)
    graph = build_workflow(request, models)
    previous = args.job / 'workflow.api.json'
    if previous.is_file():
        digest = hashlib.sha256(previous.read_bytes()).hexdigest()
        archive = args.job / ('workflow-' + digest + '.api.json')
        if not archive.exists():
            shutil.copyfile(previous, archive)
    write_json(args.job / 'workflow.api.json', graph)
    digest = hashlib.sha256((args.job / 'workflow.api.json').read_bytes()).hexdigest()
    write_json(args.job / ('workflow-' + digest + '.api.json'), graph)
    if args.plan_only:
        print(json.dumps(dict(status='PLAN_ONLY',workflow=str(args.job / 'workflow.api.json'))))
        return
    api = ComfyApi(args.url)
    validate_object_info(api.get_object_info(), graph, models)
    prompt_id = api.submit(graph)
    write_json(args.job / ('comfy-submission-' + prompt_id + '.json'),
               dict(prompt_id=prompt_id,url=args.url,submitted_unix=time.time()))
    result = dict(prompt_id=prompt_id,history=api.wait_for_history(prompt_id))
    write_json(args.job / 'comfy-history.json', result)
    artifact = video_from_history(result['history'], args.output_dir)
    probe = subprocess.run(['ffprobe','-v','error','-show_streams','-of','json',str(artifact)],
        check=True, text=True, capture_output=True, timeout=30)
    streams = json.loads(probe.stdout)['streams']
    video = next(s for s in streams if s.get('codec_type') == 'video')
    if (video['width'], video['height'], int(video.get('nb_frames', 0))) != (
            spec['width'], spec['height'], 124):
        raise ValueError('saved video does not match requested canvas/124 frames')
    subprocess.run(['ffmpeg','-v','error','-i',str(artifact),'-f','null','-'],
        check=True, capture_output=True, timeout=180)
    write_json(args.job / 'larry-result.json',dict(status='DECODE_CHECK_PASS',
        artifact=str(artifact),requested_steps=spec['steps'],streams=streams,
        actual_model_calls='must be verified from author sampler log',
        quality_review='pending visual/audio inspection'))
    print(str(artifact))


if __name__ == '__main__':
    main()

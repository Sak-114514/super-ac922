"""Reuse the existing GPU2 GGUF 4B encoder, before H3's TokenRefiner.

Native ComfyUI owns reference-VAE encoding, TokenRefiner, sampling and decode
in this first author-workflow route. The existing V100 route is untouched.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from common import read_json, write_json

GPU2_UUID='GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def make_manifest(prompt, source_images, prepared, condition, tags):
    n=Path(tags).stat().st_size//4
    if n<=0 or Path(tags).stat().st_size%4 or Path(condition).stat().st_size!=n*5120*4:
        raise ValueError('raw CLIP output must be F32[token,5120] with I32[token] tags')
    return dict(schema='h3-comfy-cached-clip-v1',raw_5120_pre_refiner=True,
        prompt_sha256=sha(prompt),source_reference_sha256s=[sha(p) for p in source_images],
        reference_sha256s=[sha(p['image']) for p in prepared],
        reference_pixel_sha256s=[p['output_sha256'] for p in prepared],
        token_count=n,condition_f32=dict(path=str(condition),sha256=sha(condition),
            shape=[n,5120],dtype='float32',layout='token-major'),
        token_tags_i32=dict(path=str(tags),sha256=sha(tags),shape=[n],dtype='int32'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--job',type=Path,required=True);p.add_argument('--result-file',type=Path,required=True)
    a=p.parse_args();root=a.root;job=a.job;req=read_json(job/'request.json')
    runtime=read_json(root/'conditioning/runtime_assets.json');enc=runtime['encoder']
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU2_UUID:
        raise RuntimeError('raw encoding must execute inside the existing physical GPU2 guard')
    sys.path.insert(0,str(root/'conditioning'));sys.path.insert(0,str(root/'conditioning/vendor'))
    from request_executor import _lock_gpu2
    from prepare_reference import prepare as resize
    from write_reference_f32 import prepare as pixels
    key_input=dict(prompt=sha(job/'prompt.txt'),refs=[sha(x) for x in req['refs']],
        canvas=[req['width'],req['height']],runtime=sha(root/'conditioning/runtime_assets.json'),
        producer=sha(__file__),encoder_stats=[])
    for key in ('text_gguf','vision_gguf','vision_probe','mlp_head'):
        path=Path(enc[key]);st=path.stat()
        key_input['encoder_stats'].append([str(path.resolve()),st.st_size,st.st_ino,st.st_mtime_ns])
    key=hashlib.sha256(json.dumps(key_input,sort_keys=True).encode()).hexdigest()
    cache=root/'var/larry-raw-condition-cache'/(key+'.json')
    if cache.exists():
        result=read_json(cache);manifest=read_json(result['raw_clip_manifest'])
        if all(Path(manifest[k]['path']).is_file() and sha(manifest[k]['path'])==manifest[k]['sha256']
               for k in ('condition_f32','token_tags_i32')):
            write_json(a.result_file,dict(result,cache_hit=True));return
    out=job/'raw-condition'
    out.mkdir();(out/'references').mkdir();(out/'logs').mkdir();(out/'tap').mkdir()
    prepared=[];images=[]
    for i,path in enumerate(req['refs']):
        target=out/'references'/f'ref-{i:02d}.png'
        resize(Path(path),target,canvas_w=req['width'],canvas_h=req['height'],multiple=32)
        prepared.append(pixels(target,target.with_suffix('')));images.append(str(target))
    lock,_=_lock_gpu2(runtime)
    try:
        command=[enc['vision_probe'],'--backend','cuda0','--residency','disk','--max-vram-gib','12',
            '--threads','4','--llm',enc['text_gguf'],'--vision',enc['vision_gguf'],
            '--tap-layer','24','--dump-tap','--out',str(out/'tap/fa'),
            '--prompt-file',str(job/'prompt.txt')]
        for image in images:command+=['--image',str(Path(image).with_suffix('.f32'))]
        mlp=[runtime['python'],runtime['mlp_script'],'--tap',str(out/'tap/fa-0-tap.f32'),
            '--head',enc['mlp_head'],'--out-dir',str(out/'clip'),'--backend','torch',
            '--device','cuda','--chunk-rows','64']
        for name,cmd in (('4b-encode',command),('clipproj',mlp)):
            if shutil.disk_usage('/home/debian').free<int(runtime['minimum_disk_free_bytes']):
                raise OSError('existing server disk floor reached')
            with (out/'logs'/(name+'.log')).open('x') as log:
                subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    finally:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_UN);os.close(lock)
    condition=out/'clip/fa-0-condition.f32';tags=out/'clip/fa-0-tags.i32'
    manifest=make_manifest(job/'prompt.txt',req['refs'],prepared,condition,tags)
    target=out/'raw-clip.json';write_json(target,manifest)
    result=dict(raw_clip_manifest=str(target),images=images,
        reference_sha256s=manifest['reference_sha256s'],cache_hit=False,
        stages_executed=['4B vision/text','ClipProj'],refiner_executed=False,vae_executed=False)
    write_json(cache,result);write_json(a.result_file,result)


if __name__=='__main__':main()

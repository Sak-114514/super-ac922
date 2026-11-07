"""Start or reuse one private, guarded, resident Larry Comfy worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from common import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, choices=(1,3), required=True)
    parser.add_argument('--reserve-vram', type=float, default=2.0)
    args = parser.parse_args()
    root = args.root.resolve(); runtime = root / 'larry-runtime'
    settings = dict(reserve_vram_gib=args.reserve_vram,
        keep_gguf_mmap=os.environ.get('H3_LARRY_KEEP_GGUF_MMAP') == '1',
        allocator=os.environ.get('PYTORCH_ALLOC_CONF'))
    port = {1:8189, 3:8191}[args.gpu]
    state_file = runtime / ('gpu%d-startup.json' % args.gpu)
    if state_file.exists():
        previous = read_json(state_file)
        try:
            command = Path('/proc/%d/cmdline' % previous['guard_pid']).read_bytes()
        except FileNotFoundError:
            command = b''
        if str(root / 'control/fleet_guard.py').encode() in command:
            if previous.get('settings') is not None and previous['settings'] != settings:
                raise RuntimeError('resident worker settings differ; drain and restart the owned worker')
            print(json.dumps(dict(previous,reused=True))); return
    safety = read_json('/run/ac922-inference/safety.json')
    if (not safety.get('healthy') or not safety.get('ready')
            or time.time()-safety.get('unix',0)>20):
        raise RuntimeError('current sensor monitor is not healthy and ready')
    if args.reserve_vram < 0.25:
        raise ValueError('reserve must retain the existing 256MiB floor')
    py = runtime / 'venv/bin/python'; main_path = runtime / 'ComfyUI/main.py'
    if not py.is_file() or not main_path.is_file():
        raise FileNotFoundError('private Comfy runtime is not installed')
    stamp = time.strftime('%Y%m%d-%H%M%S')
    guard = runtime / 'guards' / ('gpu%d-%s' % (args.gpu,stamp))
    for folder in ('input','output','temp/gpu%d'%args.gpu,'users/gpu%d'%args.gpu):
        (runtime / folder).mkdir(parents=True, exist_ok=True)
    comfy = [str(py),str(main_path),'--listen','127.0.0.1','--port',str(port),
        '--disable-dynamic-vram','--disable-triton-backend','--fp16-unet',
        '--dont-upcast-attention','--use-pytorch-cross-attention',
        '--reserve-vram',str(args.reserve_vram),'--preview-method','none',
        '--input-directory',str(runtime/'input'),'--output-directory',str(runtime/'output'),
        '--temp-directory',str(runtime/('temp/gpu%d'%args.gpu)),
        '--user-directory',str(runtime/('users/gpu%d'%args.gpu))]
    config = read_json(root / 'fleet.json')
    cmd = [config['python'],str(root/'control/fleet_guard.py'),'--gpu',str(args.gpu),
        '--out',str(guard),'--timeout','0','--daemon','--no-kill-on-job-fault',
        '--ddr-launch-window-s','0','--watch-source',str(main_path),'--',*comfy]
    env = dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    # No cache eviction or per-request process exit: Comfy keeps usable models resident.
    with (runtime/('gpu%d-launch.log'%args.gpu)).open('a') as log:
        process = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
            env=env,start_new_session=True,cwd=main_path.parent)
    record = dict(gpu=args.gpu,port=port,guard_pid=process.pid,guard_dir=str(guard),
        command=cmd,started_unix=time.time(),ready=False,residency='Comfy smart-memory cache')
    record['settings'] = settings
    write_json(state_file,record);print(json.dumps(record))


if __name__ == '__main__':main()

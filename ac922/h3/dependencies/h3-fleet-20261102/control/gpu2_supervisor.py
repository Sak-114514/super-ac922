"""Own the decoder services and the sequential GPU2 job executor under one guard."""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from common import read_json, write_json, rpc


def wait_ready(sock, proc, timeout=300):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if proc.poll() is not None:
            raise RuntimeError('GPU2 service exited during startup: '+str(sock))
        try:
            reply=rpc(sock,{'v':1,'op':'ping'},timeout=2)
            if reply.get('ok') and reply.get('stage')=='ready':return
        except (OSError,ValueError):pass
        time.sleep(2)
    raise TimeoutError('GPU2 service did not become ready: '+str(sock))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root
    config=read_json(root/'fleet.json');shared=config['gpu2']
    if not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('GPU2 supervisor needs its original hardware guard')
    for d in ('logs','var'):(root/d).mkdir(parents=True,exist_ok=True)
    stop=False
    def stopping(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    services=[]
    try:
        commands=read_json(root/'commands.json')['gpu2_services']
        for entry in commands:
            with (root/'logs'/entry['log']).open('a') as log:
                p=subprocess.Popen(entry['command'],stdout=log,stderr=subprocess.STDOUT)
            services.append((entry,p))
            wait_ready(entry['socket'],p)
        with (root/'logs/gpu2-executor.log').open('a') as log:
            executor=subprocess.Popen([sys.executable,str(root/'control/gpu2_executor.py'),
                                       '--root',str(root)],stdout=log,stderr=subprocess.STDOUT)
        services.append(({'name':'executor'},executor))
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            if executor.poll() is not None:raise RuntimeError('GPU2 executor failed')
            receipt=root/'var/gpu2-executor.json'
            if receipt.exists() and read_json(receipt).get('pid')==executor.pid:break
            time.sleep(.2)
        else:raise RuntimeError('GPU2 executor did not report ready')
        write_json(root/'var/gpu2-service.json',{'pid':os.getpid(),'state':'ready',
                    'children':[p.pid for _,p in services]})
        (root/'var/gpu2-ready').touch()
        while not stop:
            for entry,proc in services:
                if proc.poll() is not None:
                    raise RuntimeError('GPU2 child exited: '+entry.get('name',entry.get('socket','unknown')))
            time.sleep(1)
    finally:
        (root/'var/gpu2-ready').unlink(missing_ok=True)
        for entry,proc in reversed(services):
            if proc.poll() is not None:continue
            if entry.get('socket'):
                try:rpc(entry['socket'],{'v':1,'op':'shutdown'},timeout=3)
                except Exception:proc.terminate()
            else:proc.terminate()
            try:proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()
        write_json(root/'var/gpu2-service.json',{'pid':os.getpid(),'state':'stopped'})


if __name__=='__main__':main()

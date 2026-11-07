"""Start the isolated Larry profile through the existing resident native sampler."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def rpc(path,message):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(3);s.connect(str(path));s.sendall((json.dumps(message)+'\n').encode());data=b''
        while b'\n' not in data:
            part=s.recv(65536)
            if not part:break
            data+=part
    return json.loads(data.split(b'\n',1)[0])


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/debian/research/h3-fleet-20261102'));p.add_argument('--bundle',required=True,type=Path)
    a=p.parse_args();root=a.root;work=root/'larry-native';candidate=work/'candidate'
    card=next(x for x in json.loads((work/'fleet.json').read_text())['sampler_cards'] if x['gpu']==1)
    recipe=json.loads((work/'recipes.json').read_text())['larry-ref768']
    state_file=work/'native-service.json'
    tracked=list(candidate.glob('*.py'))+[work/x for x in ('runtime_larry.py','folding.py','author_contract.py','recipes.json','fleet.json')]
    fingerprint={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in tracked}
    if Path(card['socket']).exists():
        previous=json.loads(state_file.read_text())
        if previous.get('fingerprint') != fingerprint:
            raise RuntimeError('owned resident source/config changed; drain before restart')
        result=rpc(card['socket'],{'op':'stats'})
        assert result.get('ok') and result['stats'].get('profile')=='larry-ref768';print(json.dumps(result));return
    assert (a.bundle/'refiner/manifest.json').is_file(),'Larry refiner must finish before native load'
    run=work/'runs'/time.strftime('native6-%Y%m%d-%H%M%S');run.mkdir(parents=True,exist_ok=False)
    py='/home/user1/ac922-video-a14b-research-20261024/venv/bin/python'
    marker=run/'job-markers.jsonl';guard=run/'guard';sentinel=run/'load-done'
    child=[py,str(candidate/'resident_sampler_daemon.py'),'--gpu','1','--spool-root',card['spool'],'--sock-path',card['socket'],'--service-out',str(run/'service'),'--guard-dir',str(guard),'--load-sentinel',str(sentinel),'--job-marker-file',str(marker),'--chunk-tokens',str(card['chunk_tokens']),'--h3-query-tile',str(card.get('h3_query_tile',64)),'--resident-preflight-mib','448','--min-free-mib','256','--bringup-mode','lx2v_ref2v','--max-jobs','0','--idle-exit-s','0','--oom-reload-budget','0','--consecutive-fault-limit','1']
    command=[py,str(root/'control/fleet_guard.py'),'--gpu','1','--out',str(guard),'--timeout','0','--daemon','--no-kill-on-job-fault','--ddr-launch-window-s','0','--defer-bound-raise-on-load-window','--orphan-tolerance-mib','1024','--job-marker-file',str(marker),'--watch-source',str(candidate),'--','numactl','--cpunodebind','0','--membind','0',*child]
    env=dict(os.environ,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',H3_PROFILE='larry-ref768',H3_PROFILE_FILE=str(work/'recipes.json'),H3_FLEET_FILE=str(work/'fleet.json'),H3_ASSET_RECEIPT=str(work/'asset-receipt.json'),H3_Q4_RUNTIME='/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime',H3_I2V_BUNDLE=str(a.bundle),H3_I2V_REFINED=str(a.bundle/'refiner/refined_context.f32'),H3_I2V_REFINER_MANIFEST=str(a.bundle/'refiner/manifest.json'),H3_I2V_ADAPTER=recipe['lora']['path'],H3_I2V_ADAPTER_LOADER=str(work/'folding.py'),H3_STEPS='6',H3_VIDEO_SHIFT='12.0',H3_AUDIO_SHIFT='3.0',H3_I2V_WIDTH='1344',H3_I2V_HEIGHT='768',H3_PROFILE_MAX_PIXELS=str(recipe['max_pixels']),PYTHONPATH=':'.join([str(work),str(candidate),'/home/debian/ac922-vllm/venv/lib/python3.11/site-packages','/home/debian/h3-i2v-entry-20261030/probe','/home/debian/h3-fold-fa1-20261030/candidate','/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime']))
    with (run/'guard.console.log').open('x') as log:proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
    record={'guard_pid':proc.pid,'run':str(run),'guard_dir':str(guard),'socket':card['socket'],'spool':card['spool'],'bundle':str(a.bundle),'profile':'larry-ref768','command':command,'started_unix':time.time(),'fingerprint':fingerprint}
    state_file.write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

if __name__=='__main__':main()

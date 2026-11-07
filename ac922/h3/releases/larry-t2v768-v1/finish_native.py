"""Wait for one submitted native job, then run the existing decoder/mux chain once."""
import argparse,json,subprocess,time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=Path('/home/debian/research/h3-fleet-20261102');w=r/'larry-native';s=json.loads((w/'native-service.json').read_text());spool=Path(s['spool'])
started=time.time()
for _ in range(3600):
    failed=spool/'jobs/FAILED'/(a.task+'.json')
    if failed.exists():raise RuntimeError(failed.read_text())
    done=spool/'jobs/DONE'/(a.task+'.json')
    if done.exists():break
    time.sleep(1)
else:raise TimeoutError('bounded native job wait expired')
job=w/'requests/larry-ref768-nfe6-seed42-20261103';sample=job/'sampling-fast003';guardrec=job/'guardrec-fast003'
py='/home/user1/ac922-video-a14b-research-20261024/venv/bin/python'
subprocess.run([py,str(r/'../m3-orderform-20261102/tools_res/build_guard_record.py'),'--spool',s['spool'],'--task-id',a.task,'--sock',s['socket'],'--guard-dir',s['guard_dir'],'--out',str(guardrec)],check=True)
post_start=time.time()
with (job/'post-fast003.log').open('x') as log:
    result=subprocess.run([py,str(w/'post/post_existing_native_samples.py'),'--run',str(sample),'--guard',str(guardrec),'--output',str(a.output),'--lightvae-sock','/dev/shm/h3-fleet-lightvae.sock','--audio-sock','/dev/shm/h3-fleet-audio.sock','--execute'],stdout=log,stderr=subprocess.STDOUT)
if result.returncode:raise RuntimeError((job/'post-fast003.log').read_text()[-4000:])
final=json.loads((a.output/'muxed.json').read_text());final['post_wall_seconds']=time.time()-post_start
(job/'FINAL_NATIVE_RESULT.json').write_text(json.dumps(final,indent=2));print(json.dumps({'status':final['status'],'artifact':final['output_mp4'],'bytes':final['output_bytes'],'post_wall_s':final['post_wall_seconds']}),flush=True)

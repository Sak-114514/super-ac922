"""Local API with independent sampling slots and a shared guarded GPU2 queue."""
import argparse
import copy
import fcntl
import hmac
import json
import signal
import os
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from common import read_json, write_json, rpc, wait_completed, normalize_request


class Fleet:
    def __init__(self, root):
        self.root = Path(root)
        self.config = read_json(self.root / 'fleet.json')
        self.recipes = read_json(self.root / 'recipes.json')
        self.token = Path(self.config['api']['token_file']).read_text().strip()
        self.lock = threading.RLock()
        self.draining = False
        self.stop = threading.Event()
        self.slots = {c['gpu']: dict(c, busy=None) for c in self.config['sampler_cards']}
        self.jobs = {}
        self.work = ThreadPoolExecutor(max_workers=12)
        self.mux = ThreadPoolExecutor(max_workers=1)
        (self.root / 'jobs').mkdir(parents=True, exist_ok=True)
        for path in (self.root / 'jobs').glob('*/status.json'):
            row = read_json(path)
            if row['stage'] not in ('queued', 'done', 'failed', 'interrupted'):
                row.update(stage='interrupted', error='service restarted; automatic replay disabled')
                write_json(path, row)
            self.jobs[path.parent.name] = row

    def update(self, jid, stage, **values):
        with self.lock:
            row = self.jobs[jid]
            row.update(values, stage=stage, updated_at=time.time())
            row.setdefault('stage_times',{}).setdefault(stage,row['updated_at'])
            row['status']={'reserved':'queued','preparing':'encoding','waiting_for_decode':'posting',
                           'decoding':'posting','muxing':'posting','interrupted':'failed'}.get(stage,stage)
            row['progress']={'queued':0,'encoding':.05,'sampling':.15,'posting':.8,
                             'done':1,'failed':1}.get(row['status'],0)
            write_json(self.root / 'jobs' / jid / 'status.json', row)

    def submit(self, body):
        spec = normalize_request(body, self.recipes)
        with self.lock:
            if self.draining:
                raise ValueError('service is draining; new jobs are paused')
            if not any(s.get('enabled', True) and s['profile'] == spec['profile'] for s in self.slots.values()):
                raise ValueError('no enabled generator for this LoRA profile')
            jid = 'h3-' + time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
            job = self.root / 'jobs' / jid
            job.mkdir()
            (job / 'prompt.txt').write_text(spec['prompt'])
            write_json(job / 'refs.json', spec['refs'])
            write_json(job / 'request.json', spec)
            self.jobs[jid] = {'job_id': jid, 'stage': 'queued', 'created_at': time.time(),
                              'profile': spec['profile'], 'priority': spec['priority'],
                              'mode':spec['mode'],'dryrun':spec['dryrun']}
            self.update(jid, 'done' if spec['dryrun'] else 'queued',
                        executed_gpu=False if spec['dryrun'] else None,settings=spec)
            return jid

    def queue_position(self, jid):
        with self.lock:
            queued=sorted((x for x in self.jobs.values() if x['stage']=='queued'),
                          key=lambda x:(x['priority'],x['created_at']))
            return next((i for i,row in enumerate(queued,1) if row['job_id']==jid),0)

    def gpu2(self, operation, jid, extra=None):
        job = self.root / 'jobs' / jid
        task_id = jid + '-' + operation
        values = {'root': self.root, 'job': job, 'request': job/'request.json',
                  'prompt': job/'prompt.txt', 'refs': job/'refs.json'}
        values.update(extra or {})
        result_file = job / (operation + '-result.json')
        values['result_file'] = result_file
        task = {'task_id': task_id, 'operation': operation,
                'values': {k:str(v) for k,v in values.items()},
                'result_file': str(result_file), 'log': str(job/(operation+'.log')),
                'timeout_s': self.config.get('job_timeout_s', 7200)}
        queue = self.root/'spool/gpu2'
        write_json(queue/'NEW'/(task_id+'.json'), task)
        return wait_completed(queue, task_id, task['timeout_s'])['result']

    def generate(self, jid, card):
        spec = read_json(self.root/'jobs'/jid/'request.json')
        job = self.root/'jobs'/jid
        self.update(jid, 'preparing', gpu=card['gpu'])
        t0=time.monotonic()
        condition = self.gpu2('condition', jid, {'profile':spec['profile'],
            'width':spec['width'], 'height':spec['height'], 'seed':spec['seed'], 'steps':spec['steps']})
        if self.jobs[jid].get('abort_requested'):raise RuntimeError('aborted before sampling')
        self.update(jid, 'sampling', preparation_seconds=time.monotonic()-t0,
                    run_dir=str(job/'sampling'))
        envelope = {'v':0,'type':'t2_sample','task_id':jid,'profile':spec['profile'],
            'width':spec['width'],'height':spec['height'],'seed':spec['seed'],
            'bundle':condition['bundle'],'refined_context':condition['refined_context'],
            'refiner_manifest':condition['refiner_manifest'],
            'output_dir':str(job/'sampling'),
            'params':{'steps':spec['steps'],'chunk_tokens':card.get('chunk_tokens',512)}}
        write_json(Path(card['spool'])/'jobs/NEW'/(jid+'.json'),envelope)
        sampled = wait_completed(Path(card['spool'])/'jobs',jid,self.config.get('job_timeout_s',7200))
        if card.get('execution_mode')=='guarded-oneshot':
            guard=Path(sampled['guard_dir'])
            evidence=read_json(guard/'guard-result.json')
            if evidence.get('status')!='PASS' or evidence.get('guard_fault') is not None:
                raise RuntimeError('one-shot GPU guard did not pass')
            write_json(job/'sampling/guardrec/guard-result.json',dict(evidence,source_guard=str(guard)))
        else:
            guard=read_json(self.root/'sampling/var'/('gpu'+str(card['gpu'])+'.json'))['guard_dir']
            with (job/'guard-record.log').open('w') as log:
                subprocess.run([self.config['python'],self.config['guard_record_builder'],
                    '--spool',card['spool'],'--task-id',jid,'--sock',card['socket'],
                    '--guard-dir',guard,'--out',str(job/'sampling/guardrec')],
                    check=True,stdout=log,stderr=subprocess.STDOUT)
        manifest=read_json(job/'sampling/manifest.json')
        self.update(jid,'sampling',sampler_execution_seconds=manifest['execution']['seconds'],
                    executed_steps=manifest['schedule']['model_calls'],
                    executed_gpu=manifest.get('verification',{}).get('gpu_execution'))
        return sampled

    def sampled(self, jid, gpu, future):
        with self.lock:
            self.slots[gpu]['busy']=None  # decoding must not reserve the sampler
        try:
            result=future.result()
            if self.jobs[jid].get('abort_requested'):
                self.update(jid,'failed',error='aborted; sampler finished safely, post skipped',error_class='aborted')
                return
            self.update(jid,'waiting_for_decode',sample_result=result)
            self.work.submit(self.decode,jid)
        except Exception as exc:
            self.update(jid,'failed',error=str(exc))

    def decode(self,jid):
        try:
            self.update(jid,'decoding')
            result=self.gpu2('decode',jid,{'run':self.root/'jobs'/jid/'sampling'})
            if self.jobs[jid].get('abort_requested'):
                self.update(jid,'failed',error='aborted after safe decode completion',error_class='aborted')
                return
            self.update(jid,'muxing',decode_result=result)
            self.mux.submit(self.finish,jid)
        except Exception as exc:
            self.update(jid,'failed',error=str(exc))

    def finish(self,jid):
        job=self.root/'jobs'/jid
        try:
            template=read_json(self.root/'commands.json')['mux']
            values={'root':str(self.root),'job':str(job),'result_file':str(job/'mux-result.json')}
            with (job/'mux.log').open('a') as log:
                subprocess.run([s.format_map(values) for s in template],stdout=log,
                    stderr=subprocess.STDOUT,timeout=1800,check=True)
            result=read_json(job/'mux-result.json')
            self.update(jid,'done',artifact=result['artifact'],post_result=result)
        except Exception as exc:
            self.update(jid,'failed',error=str(exc))

    def schedule(self):
        while not self.stop.wait(.5):
            with self.lock:
                if self.draining:
                    continue
                queued=sorted((x for x in self.jobs.values() if x['stage']=='queued'),
                              key=lambda x:(x['priority'],x['created_at']))
                for card in self.slots.values():
                    if not card.get('enabled',True) or card['busy'] is not None:
                        continue
                    try:
                        st=rpc(card['socket'],{'op':'stats'},timeout=2).get('stats',{})
                        available=st.get('available') if card.get('execution_mode')=='guarded-oneshot' else st.get('loaded')
                        if (st.get('stage') not in ('ready','idle') or not available
                                or st.get('gpu') != card['gpu'] or st.get('profile') != card['profile']):
                            continue
                    except Exception:
                        continue
                    match=next((x for x in queued if x['profile']==card['profile']),None)
                    if match is None:
                        continue
                    queued.remove(match);jid=match['job_id'];card['busy']=jid
                    if match.get('abort_requested'):
                        card['busy']=None;self.update(jid,'failed',error='aborted while queued',error_class='aborted');continue
                    self.update(jid,'reserved',gpu=card['gpu'])
                    f=self.work.submit(self.generate,jid,dict(card))
                    f.add_done_callback(lambda f,jid=jid,gpu=card['gpu']:self.sampled(jid,gpu,f))

    def health(self):
        with self.lock:
            active=sum(x['stage'] not in ('queued','done','failed','interrupted') for x in self.jobs.values())
            return {'ok':True,'service_id':'h3-fleet','root':str(self.root),
                    'pid':os.getpid(),'port':getattr(self,'port',self.config['api'].get('port',8766)),
                    'draining':self.draining,'active_jobs':active,
                    'queued_jobs':sum(x['stage']=='queued' for x in self.jobs.values()),
                    'sampler_cards':[{k:v for k,v in c.items() if k in ('gpu','profile','busy','enabled')}
                                     for c in self.slots.values()]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=8766)
    args=p.parse_args();args.root.joinpath('var').mkdir(parents=True,exist_ok=True)
    lock=(args.root/'var/control.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fleet=Fleet(args.root)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_): pass
        def answer(self,status,value):
            raw=json.dumps(value,ensure_ascii=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)))
            self.end_headers();self.wfile.write(raw)
        def authorized(self):
            return hmac.compare_digest(self.headers.get('X-API-Token',''),fleet.token)
        def do_GET(self):
            if not self.authorized():return self.answer(401,{'error':'authentication required'})
            if self.path=='/healthz':return self.answer(200,fleet.health())
            if self.path=='/v1/profiles':
                visible=('enabled','mode','width','height','min_pixels','max_pixels',
                         'default_steps','trained_steps','variable_steps','frames','fps',
                         'cfg','video_shift','audio_shift','max_references','unavailable_reason',
                         'fixed_seed','supported_canvases')
                return self.answer(200,{k:{x:v for x,v in p.items() if x in visible}
                                        for k,p in fleet.recipes.items()})
            prefix='/v1/jobs/'
            if self.path.startswith(prefix):
                jid=self.path[len(prefix):]
                artifact=jid.endswith('/artifact')
                if artifact:jid=jid[:-len('/artifact')]
                with fleet.lock:row=copy.deepcopy(fleet.jobs.get(jid))
                if row and row['stage']=='queued':row['queue_pos']=fleet.queue_position(jid)
                if artifact:
                    if not row or row.get('stage')!='done':
                        return self.answer(404,{'error':'completed video not available'})
                    path=Path(row['artifact']).resolve()
                    if not path.is_relative_to(fleet.root/'jobs'/jid) or not path.is_file():
                        return self.answer(404,{'error':'video is not available'})
                    self.send_response(200);self.send_header('Content-Type','video/mp4')
                    self.send_header('Content-Length',str(path.stat().st_size));self.end_headers()
                    with path.open('rb') as f:shutil.copyfileobj(f,self.wfile)
                    return
                return self.answer(200 if row else 404,row or {'error':'unknown job'})
            return self.answer(404,{'error':'unknown endpoint'})
        def do_POST(self):
            if not self.authorized():return self.answer(401,{'error':'authentication required'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1<<20:raise ValueError('JSON body must be1byte to1MiB')
                body=json.loads(self.rfile.read(size))
                if not isinstance(body,dict):raise ValueError('JSON body must be an object')
                if self.path=='/v1/control/drain':
                    fleet.draining=True
                    return self.answer(200,dict(fleet.health(),accepted=True))
                if self.path=='/v1/jobs':
                    jid=fleet.submit(body);return self.answer(201,{'job_id':jid,'status':fleet.jobs[jid]['status'],
                        'dryrun':fleet.jobs[jid]['dryrun'],'queue_pos':fleet.queue_position(jid)})
                if self.path.startswith('/v1/jobs/') and self.path.endswith('/abort'):
                    jid=self.path[len('/v1/jobs/'):-len('/abort')]
                    with fleet.lock:
                        row=fleet.jobs.get(jid)
                        if row is None:return self.answer(404,{'error':'unknown job'})
                        if row['stage'] in ('done','failed','interrupted'):
                            return self.answer(409,{'error':'job is already terminal'})
                        fleet.update(jid,row['stage'],abort_requested=True)
                        if row['stage']=='queued':fleet.update(jid,'failed',error='aborted while queued',error_class='aborted')
                    return self.answer(200,{'job_id':jid,'abort_requested':True,
                        'note':'in-flight GPU work finishes at a safe boundary'})
                return self.answer(404,{'error':'unknown endpoint'})
            except (ValueError,KeyError) as exc:
                return self.answer(400,{'error':str(exc)})
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    fleet.port=args.port
    write_json(args.root/'var/fleet-api.json',{'pid':os.getpid(),'root':str(args.root),
               'port':args.port,'service_id':'h3-fleet','state':'ready'})
    threading.Thread(target=fleet.schedule,daemon=True).start()
    def stop(*_):
        fleet.draining=True
        threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:server.serve_forever()
    finally:
        fleet.stop.set();fleet.work.shutdown(wait=True);fleet.mux.shutdown(wait=True);server.server_close()


if __name__=='__main__':main()

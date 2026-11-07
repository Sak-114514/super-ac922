"""Prepare/reuse immutable initial inputs before starting resident generators."""
import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path
from common import read_json,write_json,wait_completed

REFS=[
    '/home/debian/h3-i2v-entry-20261030/refs/brand-logo-black-bg.png',
    '/home/debian/h3-i2v-entry-20261030/refs/style-stage.jpg',
    '/home/debian/h3-i2v-entry-20261030/refs/cat-ref.png',
    '/home/debian/h3-i2v-entry-20261030/refs/dog-ref.png',
]
PROMPT='以参考图中的外观为参考，呈现一个安静清晰的室内场景，镜头保持稳定。'


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--card')
    p.add_argument('--adopt-condition-result',type=Path)
    args=p.parse_args();root=args.root
    fleet=read_json(root/'fleet.json');recipes=read_json(root/'recipes.json')
    seen={};outcomes=[]
    for card in fleet['sampler_cards']:
        if args.card and card['id']!=args.card:continue
        profile=recipes[card['profile']]
        if not card.get('enabled',True) or not profile.get('enabled',True):continue
        if profile['mode']!='ref2v':continue  # FastH3 has its own trained T2VA initialization
        payload={'profile':card['profile'],'width':card['width'],'height':card['height'],
                 'recipe':profile,'prompt':PROMPT,
                 'refs':[hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in REFS]}
        key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        boot=Path(card['bootstrap_dir'])
        if args.adopt_condition_result:
            result=read_json(args.adopt_condition_result)
            identity=result['condition_identity']
            expected={'profile':card['profile'],'base_sha256':profile['base']['sha256'],
                      'lora_sha256':profile['lora']['sha256'],
                      'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),
                      'ordered':payload['refs'],'width':card['width'],'height':card['height'],'seed':42}
            if identity!=expected:raise ValueError('recovered inputs do not match this bootstrap')
            condition={k:result[k] for k in ('bundle','refined_context','refiner_manifest')}
            bundle=Path(condition['bundle'])
            for name,source in [('refined_context.f32',condition['refined_context']),
                                ('refiner-manifest.json',condition['refiner_manifest'])]:
                target=bundle/name
                if not target.exists():target.symlink_to(source)
            write_json(bundle/'bootstrap_receipt.json',{'key':key,'condition':condition,
                       'created_at':time.time(),'recovered_result':str(args.adopt_condition_result)})
            from run_condition import condition_cache_path
            request=read_json(args.adopt_condition_result.parent.parent/'request.json')
            write_json(condition_cache_path(root,request,args.adopt_condition_result.parent.parent/'prompt.txt'),condition)
            card['bootstrap_dir']=str(bundle);seen[key]=str(bundle)
            outcomes.append({'gpu':card['gpu'],'status':'adopted-verified-recovered-inputs','bundle':str(bundle)})
            continue
        if key in seen:
            card['bootstrap_dir']=seen[key]
            outcomes.append({'gpu':card['gpu'],'status':'shared_initial_inputs','bundle':seen[key]})
            continue
        receipt=boot/'bootstrap_receipt.json'
        if receipt.exists() and read_json(receipt).get('key')==key:
            seen[key]=str(boot);outcomes.append({'gpu':card['gpu'],'status':'reused','bundle':str(boot)})
            continue
        jid='bootstrap-'+card['profile']+'-'+str(card['width'])+'x'+str(card['height'])+'-'+uuid.uuid4().hex[:8]
        job=root/'jobs'/jid;job.mkdir(parents=True)
        (job/'prompt.txt').write_text(PROMPT);write_json(job/'refs.json',REFS)
        write_json(job/'request.json',{'profile':card['profile'],'prompt':PROMPT,'refs':REFS,
            'width':card['width'],'height':card['height'],'seed':42,'steps':profile['default_steps'],
            'frames':124,'fps':24})
        result_file=job/'condition-result.json'
        task={'task_id':jid,'operation':'condition',
              'values':{'root':str(root),'job':str(job),'result_file':str(result_file)},
              'result_file':str(result_file),'log':str(job/'condition.log'),'timeout_s':3600}
        queue=root/'spool/gpu2';write_json(queue/'NEW'/(jid+'.json'),task)
        print(json.dumps({'gpu':card['gpu'],'status':'preparing','task':jid}),flush=True)
        try:
            condition=wait_completed(queue,jid,3600)['result']
            bundle=Path(condition['bundle'])
            for name,source in [('refined_context.f32',condition['refined_context']),
                                ('refiner-manifest.json',condition['refiner_manifest'])]:
                target=bundle/name
                if not target.exists():target.symlink_to(source)
            write_json(bundle/'bootstrap_receipt.json',{'key':key,'condition':condition,'created_at':time.time()})
            card['bootstrap_dir']=str(bundle);seen[key]=str(bundle)
            outcomes.append({'gpu':card['gpu'],'status':'prepared','bundle':str(bundle)})
        except Exception as exc:
            outcomes.append({'gpu':card['gpu'],'status':'failed','error':str(exc)})
            print(json.dumps(outcomes[-1]),flush=True)
    write_json(root/'fleet.json',fleet)
    write_json(root/'var/bootstrap-results.json',outcomes)
    print(json.dumps({'initial_inputs':outcomes},indent=2))
    return 0 if outcomes and any(x['status']!='failed' for x in outcomes) else 1


if __name__=='__main__':raise SystemExit(main())

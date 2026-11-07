"""Bind the canonical request to the existing H3 condition-preparation CLI."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from common import read_json,write_json


def condition_cache_path(root,request,prompt_file):
    recipe=read_json(root/'recipes.json')[request['profile']]
    runtime = (root/'fasth3/candidate/CPU_ASSETS_FL2VA_T2VA.json'
               if request['profile']=='fasth3-t2v' else root/'conditioning/runtime_assets.json')
    cache_input={'recipe':{k:v for k,v in recipe.items() if k!='default_steps'},
                 'prompt':prompt_file.read_text(),
                 'refs':[(str(Path(x).resolve()),hashlib.sha256(Path(x).read_bytes()).hexdigest())
                         for x in request['refs']],
                 'width':request['width'],'height':request['height'],'seed':request['seed'],
                 'runtime_assets':hashlib.sha256(runtime.read_bytes()).hexdigest()}
    key=hashlib.sha256(json.dumps(cache_input,sort_keys=True).encode()).hexdigest()
    return root/'var/condition-cache'/(key+'.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--job',type=Path,required=True);p.add_argument('--result-file',type=Path,required=True)
    args=p.parse_args();request=read_json(args.job/'request.json')
    # The initial sigma is1 for every NFE. Step-count tuning can reuse the
    # same conditions/noise; changing weights, shifts, inputs or shape cannot.
    cache=condition_cache_path(args.root,request,args.job/'prompt.txt')
    if cache.exists():
        cached=read_json(cache)
        if all(Path(cached[k]).exists() for k in ('bundle','refined_context','refiner_manifest')):
            write_json(args.result_file,dict(cached,cache_hit=True))
            return
    out=args.job/'condition'
    if request['profile']=='fasth3-t2v':
        recipe=read_json(args.root/'recipes.json')[request['profile']]
        command=[sys.executable,str(args.root/'fasth3/candidate/prepare_t2va.py'),
            '--execute','--prompt',str(args.job/'prompt.txt'),'--output-dir',str(out),
            '--request-id',args.job.name,'--steps',str(request['steps']),
            '--dit',recipe['base']['path'],'--adapter',recipe['lora']['path'],
            '--cpu-assets',str(args.root/'fasth3/candidate/CPU_ASSETS_FL2VA_T2VA.json')]
    else:
        command=[sys.executable,str(args.root/'conditioning/prepare_condition.py'),
            '--catalog',str(args.root/'recipes.json'),'--profile',request['profile'],
            '--prompt-file',str(args.job/'prompt.txt'),'--refs-json',str(args.job/'refs.json'),
            '--width',str(request['width']),'--height',str(request['height']),
            '--seed',str(request['seed']),'--steps',str(request['steps']),
            '--out',str(out),'--execute']
    subprocess.run(command,check=True)
    result=read_json(out/'result.json')
    condition={key:result[key] for key in ('bundle','refined_context','refiner_manifest')}
    for name,value in condition.items():
        if not Path(value).exists():raise FileNotFoundError(name+': '+str(value))
    write_json(cache,condition)
    write_json(args.result_file,dict(condition,cache_hit=False))


if __name__=='__main__':main()

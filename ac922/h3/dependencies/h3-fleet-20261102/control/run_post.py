"""Decode under the GPU2 executor; mux later on the CPU executor."""
import argparse
import importlib.util
from pathlib import Path
from common import read_json,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('decode','mux'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--job',type=Path,required=True)
    p.add_argument('--result-file',type=Path,required=True);args=p.parse_args()
    file=args.root/'post/post_existing_native_samples.py'
    spec=importlib.util.spec_from_file_location('fleet_post',file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    if args.mode=='decode':
        gpu2=read_json(args.root/'fleet.json')['gpu2']
        run=args.job/'sampling'
        prep=mod.prepare(run,run/'guardrec',args.job/'post',gpu2['lightvae_sock'],gpu2['audio_sock'])
        result=mod.decode_gpu2(prep)
    else:
        decoded=read_json(args.job/'decode-result.json')
        result=mod.mux_only(decoded)
        result['artifact']=result['output_mp4']
    write_json(args.result_file,result)


if __name__=='__main__':main()

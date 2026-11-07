"""Toggle the qualified Ref768 SiLU/scale overlay without touching other features."""
import argparse,hashlib,json,sys,time
from pathlib import Path
RELEASE=Path(__file__).resolve().parent;ROOT=RELEASE.parents[1]
sys.path.insert(0,str(ROOT))
from service import operations as ops

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def acceptance():
 m=ops.read_json(RELEASE/'MANIFEST.json')
 for n,h in m['files'].items():
  if digest(RELEASE/n)!=h:raise RuntimeError('release file changed: '+n)
 d=ops.read_json(RELEASE/'acceptance/qk-layer.json');g=ops.read_json(RELEASE/'acceptance/guard/guard-result.json');x=d['comparison']
 assert d['status']=='BITWISE' and x['candidate_bitwise_equal'] and x['relative_gain']>.01
 assert g['status']=='PASS' and g['guard_fault'] is None
 assert x['output_hashes']['baseline']==x['output_hashes']['candidate']
 rows=[r for r in x['samples'] if not r['warmup']]
 assert max(r['gpu_ms'] for r in rows if r['arm']=='candidate')<min(r['gpu_ms'] for r in rows if r['arm']=='baseline')
 for r in rows:
  if r['arm']=='candidate':
   actual=r['receipt']['silu_scaled_mlp_release']['file_sha256']
   for name in ('h3_mlp_chunk.py','silu_scale.py','src/h3_silu_scale_fp16.cu','_h3_silu_scale_fp16_sm70_candidate.cpython-311-powerpc64le-linux-gnu.so'):
    assert actual[name]==m['files'][name]
   assert r['receipt']['silu_scaled_mlp']['silu_scale_calls']==44
 return m

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['enable','rollback','status']);a=p.parse_args()
 path=ROOT/'config/larry_fastpath.json';current=ops.read_json(path)
 if a.action=='status':print(json.dumps(current.get('silu_scaled_mlp',{'enabled':False}),indent=2));return
 c=ops.load_configuration(ROOT)
 with ops.operations_lock(ROOT,'silu-scale-'+a.action):
  assert not ops.port_is_open(ops._api_port(c)),'finish active API requests first'
  current=ops.read_json(path);before=digest(path)
  if a.action=='enable':
   acceptance()
   backup=RELEASE/'acceptance/policy-before.json'
   if not backup.exists():backup.write_bytes(path.read_bytes())
   current['silu_scaled_mlp']={'enabled':True,'release':RELEASE.name,'profiles':ops.read_json(RELEASE/'MANIFEST.json')['runtime_eligible_profiles'],'manifest_sha256':digest(RELEASE/'MANIFEST.json')}
  else:
   old=ops.read_json(RELEASE/'acceptance/policy-before.json')
   if 'silu_scaled_mlp' in old:current['silu_scaled_mlp']=old['silu_scaled_mlp']
   else:current.pop('silu_scaled_mlp',None)
  ops.write_json_atomic(path,current);assert ops.read_json(path)==current
  r={'action':a.action,'policy_before_sha256':before,'policy_after_sha256':digest(path),'feature':current.get('silu_scaled_mlp',{'enabled':False}),'time_unix':time.time(),'full_sampler_rerun':False}
  ops.write_json_atomic(RELEASE/'acceptance'/f'{a.action}.json',r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()

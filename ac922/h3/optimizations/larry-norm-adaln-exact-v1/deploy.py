"""Toggle the exact norm overlay while preserving every other fastpath setting."""
import argparse,hashlib,json,sys,time
from pathlib import Path
RELEASE=Path(__file__).resolve().parent;ROOT=RELEASE.parents[1]
sys.path.insert(0,str(ROOT))
from service import operations as ops

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def acceptance():
 m=ops.read_json(RELEASE/'MANIFEST.json')
 for n,h in m['files'].items():assert sha(RELEASE/n)==h,n
 d=ops.read_json(RELEASE/'acceptance/qk-layer.json');g=ops.read_json(RELEASE/'acceptance/layer-guard/guard-result.json')
 assert d['status']=='BITWISE' and d['relative_gain']>0
 assert g['status']=='PASS' and g['guard_fault'] is None
 rows=[r for r in d['rows'] if not r['warmup']]
 assert max(r['gpu_ms'] for r in rows if r['arm']=='B')<min(r['gpu_ms'] for r in rows if r['arm']=='A')
 assert len({r['output_sha256'] for r in d['rows']})==1
 for r in rows:
  if r['arm']=='B':
   n=r['norm_status'];assert n['applied'] and n['restored'] and n['kernel_calls']>0
   assert n['fused_rows']==r['logical_norm_tokens'] and n['binary_sha256']==m['files']['artifacts/norm_exact_ext.cpython-311-powerpc64le-linux-gnu.so']
 assert sha(RELEASE/'h3_norm_adaln_exact.py')==d['norm_helper_sha256']
 e=ops.read_json(RELEASE/'acceptance/components/dispatch-edges.json');eg=ops.read_json(RELEASE/'acceptance/components/edges-guard/guard-result.json')
 assert e['status']=='PASS' and eg['status']=='PASS' and eg['guard_fault'] is None
 assert all(x['bit_differences']==0 for x in e['cases'])
 return m

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['enable','rollback','status']);a=p.parse_args();path=ROOT/'config/larry_fastpath.json'
 if a.action=='status':print(json.dumps(ops.read_json(path).get('norm_adaln_exact',{'enabled':False}),indent=2));return
 c=ops.load_configuration(ROOT)
 with ops.operations_lock(ROOT,'norm-exact-'+a.action):
  assert not ops.port_is_open(ops._api_port(c))
  cfg=ops.read_json(path);before=sha(path)
  if a.action=='enable':
   m=acceptance();backup=RELEASE/'acceptance/policy-before.json'
   if not backup.exists():backup.write_bytes(path.read_bytes())
   cfg['norm_adaln_exact']={'enabled':True,'release':RELEASE.name,'profiles':m['runtime_eligible_profiles'],'manifest_sha256':sha(RELEASE/'MANIFEST.json')}
  else:
   old=ops.read_json(RELEASE/'acceptance/policy-before.json')
   if 'norm_adaln_exact' in old:cfg['norm_adaln_exact']=old['norm_adaln_exact']
   else:cfg.pop('norm_adaln_exact',None)
  ops.write_json_atomic(path,cfg);assert ops.read_json(path)==cfg
  result={'action':a.action,'before_sha256':before,'after_sha256':sha(path),'feature':cfg.get('norm_adaln_exact',{'enabled':False}),'time_unix':time.time(),'whole_video_rerun':False,'device_measured_profile':'larry-ref768'}
  ops.write_json_atomic(RELEASE/'acceptance'/f'deployment-{a.action}.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

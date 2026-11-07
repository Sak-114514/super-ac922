"""Select only the versioned AudioVAE runner while the shared services are idle."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
RELEASE=Path(__file__).resolve().parent;ROOT=RELEASE.parents[1]
sys.path[:0]=[str(ROOT),str(RELEASE)]
from service import operations as ops
import manifest_gate as gate

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['enable','rollback','status']);a=p.parse_args()
 m=ops.read_json(RELEASE/'MANIFEST.json');path=Path(m['deployment']['commands_path'])
 current=ops.read_json(path);rows=[r for r in current['gpu2_services'] if r.get('name')=='audio'];assert len(rows)==1
 old=m['deployment']['old_audio_command0'];new=m['deployment']['new_audio_command0']
 if a.action=='status':print(json.dumps({'selected':rows[0]['command'][0],'current_sha256':sha(path)},indent=2));return
 c=ops.load_configuration(ROOT)
 with ops.operations_lock(ROOT,'audio-valid-taps-'+a.action):
  assert not ops.port_is_open(ops._api_port(c)) and not ops._gpu2_guardian_live(c),'finish shared services first'
  assert not subprocess.check_output(['nvidia-smi','-i',m['acceptance']['gpu2_uuid'],'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
  assert int(subprocess.check_output(['nvidia-smi','-i',m['acceptance']['gpu2_uuid'],'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True))<=4
  if a.action=='enable':
   errors,build,buildsha=gate.verify_static(m)
   errors+=gate.verify_acceptance(RELEASE/m['acceptance']['receipt_local_path'],Path(new),RELEASE/m['acceptance']['guard_result_local_path'],m,buildsha)
   if errors:raise RuntimeError(errors)
  else:assert sha(Path(old))==m['binary']['baseline_sha256']
  current=ops.read_json(path);before=json.loads(json.dumps(current));rows=[r for r in current['gpu2_services'] if r.get('name')=='audio'];assert len(rows)==1
  assert rows[0]['command'][0] in (old,new),'audio ownership changed'
  before_sha=sha(path);rows[0]['command'][0]=new if a.action=='enable' else old
  changed=gate.command_diff(before,current)
  if changed:assert changed==[m['deployment']['json_pointer']],changed
  backup=RELEASE/'evidence'/('commands-before-'+before_sha+'.json')
  if not backup.exists():backup.write_bytes(path.read_bytes())
  ops.write_json_atomic(path,current);assert ops.read_json(path)==current
  result={'action':a.action,'before_sha256':before_sha,'after_sha256':sha(path),'selected':rows[0]['command'][0],'changed_paths':changed,'time_unix':time.time(),'service_restart_performed':False,'effective_on_next_shared_service_start':True}
  ops.write_json_atomic(RELEASE/'evidence'/f'deployment-{a.action}.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()

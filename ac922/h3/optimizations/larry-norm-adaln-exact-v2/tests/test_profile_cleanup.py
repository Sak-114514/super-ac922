import contextlib,hashlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from service.worker_runtime import profile_fastpath as fast

class NormProfileCleanupTests(unittest.TestCase):
 def run_case(self, enabled, fail_body=False, fail_import=False):
  key='_h3_production_exact_norm';before=sys.modules.get(key);sentinel=types.ModuleType('old_norm');sys.modules[key]=sentinel
  try:
   with tempfile.TemporaryDirectory() as directory:
    root=Path(directory);r=root/'optimizations/larry-norm-adaln-exact-v1';(r/'artifacts').mkdir(parents=True)
    binary=r/'artifacts/norm_exact_ext.cpython-311-powerpc64le-linux-gnu.so';binary.write_bytes(b'CPU fixture')
    helper=r/'h3_norm_adaln_exact.py';helper.write_bytes(b'CPU helper fixture')
    build=r/'artifacts/BUILD.json';build.write_bytes(b'CPU build fixture')
    files={str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in (helper,build,binary)}
    manifest=r/'MANIFEST.json';manifest.write_text(json.dumps({'schema':'h3-exact-norm-release-v1',
     'release':r.name,'status':'ACTUAL_PRODUCTION_HOOK_QUALIFIED','files':files}))
    h=files['artifacts/'+binary.name]
    policy={'norm_adaln_exact':{'enabled':True,'release':r.name,'profiles':['larry-ref768'],'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}}
    original=lambda *args:'original';native=types.SimpleNamespace(rmsnorm_adaln_one_span=original)
    state=types.SimpleNamespace(enabled=enabled,restored=False,reason='test')
    @contextlib.contextmanager
    def temporary(*args,**kwargs):
     try:yield state
     finally:state.restored=enabled
    module=types.ModuleType(key);module.load_candidate=lambda *args:(native,original,binary,h);module.temporarily_use_exact_norm=temporary
    class Loader:
     def exec_module(self, current):
      if fail_import:raise RuntimeError('module import failed')
    spec=types.SimpleNamespace(loader=Loader());receipt={}
    with patch.object(fast.importlib.util,'spec_from_file_location',return_value=spec),patch.object(fast.importlib.util,'module_from_spec',return_value=module):
     if fail_import:
      with self.assertRaisesRegex(RuntimeError,'module import failed'):
       with fast._bind_exact_norm(root,'larry-ref768',policy,None,receipt):pass
      self.assertIs(sys.modules[key],sentinel)
     elif fail_body:
      with self.assertRaisesRegex(RuntimeError,'job failed'):
       with fast._bind_exact_norm(root,'larry-ref768',policy,None,receipt):raise RuntimeError('job failed')
      self.assertIs(native.rmsnorm_adaln_one_span,original);self.assertTrue(receipt['norm_adaln_exact']['restored'])
     else:
      with fast._bind_exact_norm(root,'larry-ref768',policy,None,receipt):
       self.assertIs(native.rmsnorm_adaln_one_span,original)
      self.assertTrue(receipt['norm_adaln_exact']['restored']);self.assertFalse(receipt['norm_adaln_exact']['restore_needed'])
  finally:
   if before is None:sys.modules.pop(key,None)
   else:sys.modules[key]=before
 def test_disabled_closure_restores_native_before_baseline_job(self):self.run_case(False)
 def test_job_exception_restores_both_implementations(self):self.run_case(True,fail_body=True)
 def test_import_failure_preserves_previous_module(self):self.run_case(False,fail_import=True)
if __name__=='__main__':unittest.main()

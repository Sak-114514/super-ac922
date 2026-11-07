import unittest
from pathlib import Path
from service.worker_runtime.profile_fastpath import _bind_exact_norm

class ProfileOptInTests(unittest.TestCase):
 def test_absent_and_disabled_are_noops(self):
  for policy in ({},{'norm_adaln_exact':{'enabled':False}}):
   receipt={}
   with _bind_exact_norm(Path('/unused'),'larry-ref768',policy,None,receipt):pass
   self.assertEqual(receipt,{})
 def test_other_profiles_keep_original_path(self):
  receipt={};p={'norm_adaln_exact':{'enabled':True,'release':'larry-norm-adaln-exact-v1','profiles':['larry-ref768']}}
  with _bind_exact_norm(Path('/unused'),'larry-t2v768',p,None,receipt):pass
  self.assertEqual(receipt,{})
 def test_unqualified_enabled_profile_is_rejected(self):
  p={'norm_adaln_exact':{'enabled':True,'release':'larry-norm-adaln-exact-v1','profiles':['larry-unsupported']}}
  with self.assertRaises(RuntimeError):
   with _bind_exact_norm(Path('/unused'),'larry-unsupported',p,None,{}):pass
if __name__=='__main__':unittest.main()

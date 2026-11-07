import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from service import post_job

class PostContracts(unittest.TestCase):
 def test_actual_temporal_geometry(self):
  self.assertEqual(post_job.temporal_shape(124),(37,207))
  self.assertEqual(post_job.temporal_shape(243),(72,405))
  self.assertEqual(post_job.temporal_shape(141),(42,235))
  for frames in (120,240,244):
   with self.assertRaises(ValueError):post_job.temporal_shape(frames)
 def fixture(self,root):
  profile='larry-t2v544';(root/'config/profiles').mkdir(parents=True)
  base=root/'base';lora=root/'lora';base.write_bytes(b'base');lora.write_bytes(b'lora')
  assets={'base':{'path':str(base),'sha256':post_job.sha(base)},'lora':{'path':str(lora),'sha256':post_job.sha(lora)}}
  defaults={'cfg':1,'video_shift':12,'audio_shift':3,'lora_strength':1}
  (root/'config/assets.json').write_text(json.dumps(assets))
  (root/'config/profiles'/f'{profile}.json').write_text(json.dumps({'mode':'text-video','assets':{'base':'base','lora':'lora'},'defaults':defaults}))
  req={'profile':profile,'width':544,'height':960,'frames':243,'fps':24,'steps':4,'seed':317,'refs':[]}
  receipt=root/'receipt.json';receipt.write_text(json.dumps([{'path':str(p),'sha256':post_job.sha(p),'bytes':p.stat().st_size,'inode':p.stat().st_ino} for p in (base,lora)]))
  m={'generation_parameters':{'effective':{**req,**defaults}},'verification':{'gpu_execution':True,'step_states_finite':True},'execution':{'steps':[{'all_layers_finite':True}]*4},'i2v':{'reference_count':0},'weights':{'q4_base_path':str(base),'q4_base_expected_sha256':assets['base']['sha256'],'adapter_path':str(lora),'adapter_file_sha256':assets['lora']['sha256'],'adapter_scale':1}}
  return req,m,{'status':'PASS','guard_fault':None,'returncode':0},{'asset_receipt':str(receipt)}
 def test_source_bound_post_contract(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);req,m,g,w=self.fixture(root)
   with patch.object(post_job,'SERVICE_ROOT',root):
    post_job.validate(root,req,m,g,w)
    bad=copy.deepcopy(m);bad['weights']['q4_base_expected_sha256']='wrong'
    with self.assertRaises(ValueError):post_job.validate(root,req,bad,g,w)
    bad=copy.deepcopy(m);bad['generation_parameters']['effective']['steps']=6
    with self.assertRaises(ValueError):post_job.validate(root,req,bad,g,w)
    with self.assertRaises(ValueError):post_job.validate(root,req,m,{**g,'status':'FAILED'},w)

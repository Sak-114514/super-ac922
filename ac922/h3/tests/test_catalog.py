import copy,json,unittest
from pathlib import Path
from service.catalog import load_catalog,resolve_request,validate_geometry,choose_worker
ROOT=Path(__file__).resolve().parents[1]

class CatalogTests(unittest.TestCase):
 def setUp(self):self.assets,self.profiles,self.workers=load_catalog(ROOT)
 def test_accepted_profile_keeps_exact_author_stack(self):
  p=self.profiles['larry-ref768'];self.assertEqual(self.assets[p['assets']['base']]['family'],'Ref2VA');self.assertEqual(p['defaults']['steps'],6);self.assertEqual(p['defaults']['lora_strength'],1);self.assertEqual((p['defaults']['video_shift'],p['defaults']['audio_shift']),(12,3));self.assertEqual(p['fast_path']['dynamic_adaln_pairs'],51)
 def test_both_orientations_same_profile(self):
  p=self.profiles['larry-ref768']
  for w,h in [(1344,768),(768,1344)]:self.assertEqual(resolve_request(p,{'width':w,'height':h})['width'],w)
 def test_544_does_not_leak_into_768(self):
  with self.assertRaises(ValueError):validate_geometry(self.profiles['larry-ref768'],960,544)
  validate_geometry(self.profiles['larry-ref544'],960,544)
 def test_steps_are_request_parameter_not_new_lora(self):
  p=self.profiles['larry-ref768'];self.assertEqual(resolve_request(p,{'steps':8})['steps'],8)
  with self.assertRaises(ValueError):resolve_request(p,{'steps':2})
 def test_shift_strength_and_frame_count_cannot_mix(self):
  for key,value in [('video_shift',6),('lora_strength',0.0625),('frames',243)]:
   with self.assertRaises(ValueError):resolve_request(self.profiles['larry-ref768'],{key:value})
 def test_firstlast_is_separate_not_faked_ready(self):
  p=self.profiles['firstlast768'];self.assertFalse(p['enabled']);self.assertEqual(self.assets[p['assets']['base']]['family'],'FL2VA')
  with self.assertRaises(ValueError):resolve_request(p,{})
 def test_two_workers_share_pool_and_skip_busy(self):
  live={'gpu0':{'ready':True,'busy':True,'profile':'larry-ref544'},
        'gpu3':{'ready':True,'busy':False,'profile':'larry-ref544'}}
  self.assertEqual(choose_worker('larry-ref544',self.workers,live,frames=124)['gpu'],3)
 def test_model_availability_is_not_readiness(self):
  self.assertIsNone(choose_worker('larry-ref768',self.workers,{'gpu0':{'ready':False},'gpu1':{'ready':False}}))

 def test_text_only_uses_fl2va_and_zero_refs(self):
  p=self.profiles['larry-t2v544']
  self.assertEqual(self.assets[p['assets']['base']]['family'],'FL2VA')
  self.assertEqual(resolve_request(p,{'refs':[]})['reference_count'],0)
  self.assertEqual(resolve_request(p,{})['steps'],6)
  with self.assertRaises(ValueError):resolve_request(p,{'reference_count':1})
 def test_544_user_accepted_release_is_separate(self):
  p=self.profiles['larry-ref544']
  self.assertTrue(p['enabled']);self.assertEqual(p['lifecycle'],'production')
  self.assertEqual(p['release'],'larry-ref544-v1')
  self.assertEqual(p['acceptance']['status'],'user_accepted')

 def test_four_larry_profiles_preserve_family_and_lora_binding(self):
  self.assertEqual(set(k for k in self.profiles if k.startswith('larry-')),
                   {'larry-ref544','larry-ref768','larry-t2v544','larry-t2v768'})
  for profile_id in ('larry-ref544','larry-ref768','larry-t2v544','larry-t2v768'):
   p=self.profiles[profile_id]
   self.assertEqual(p['defaults']['steps'],6)
   self.assertEqual(p['sampling']['scheduler'],'simple')
   self.assertEqual(p['sampling']['allowed_steps'],[4,5,6,7,8])
   self.assertEqual((p['defaults']['cfg'],p['defaults']['lora_strength'],
                     p['defaults']['video_shift'],p['defaults']['audio_shift']),
                    (1.0,1.0,12.0,3.0))
 def test_544_duration_snaps_up_to_valid_17k_plus_5_frame_count(self):
  p=self.profiles['larry-ref544']
  self.assertEqual(resolve_request(p,{'refs':['a'],'duration_seconds':5})['frames'],124)
  self.assertEqual(resolve_request(p,{'refs':['a'],'duration_seconds':10})['frames'],243)
  self.assertEqual(resolve_request(p,{'refs':['a'],'duration_seconds':10})['effective_duration_seconds'],243/24)
  with self.assertRaises(ValueError):resolve_request(p,{'refs':['a'],'duration_seconds':10.1})
  with self.assertRaises(ValueError):resolve_request(p,{'refs':['a'],'frames':200})
 def test_768_profile_uses_fixed_124_frames_and_allows_portrait(self):
  p=self.profiles['larry-t2v768']
  request=resolve_request(p,{'refs':[],'orientation':'portrait','duration_seconds':5})
  self.assertEqual((request['width'],request['height'],request['frames']),(768,1344,124))
  with self.assertRaises(ValueError):resolve_request(p,{'refs':[],'frames':243})
 def test_all_four_reference_workers_share_544_short_and_long(self):
  for frames in (124,243):
   for explicit in (False,True):
    live={row['id']:{'ready':True,'busy':False,'profile':row['default_profile'],'asset_binding_matches':True}
          for row in self.workers['generators']}
    picked=[]
    for _ in range(4):
     worker=choose_worker('larry-ref544',self.workers,live,explicit_profile=explicit,frames=frames)
     self.assertIsNotNone(worker);picked.append(worker['gpu']);live[worker['id']]['busy']=True
    self.assertEqual(set(picked),{0,3,4,5})
    self.assertIsNone(choose_worker('larry-ref544',self.workers,live,explicit_profile=explicit,frames=frames))
 def test_all_four_reference_workers_share_768_and_skip_busy(self):
  for explicit in (False,True):
   live={row['id']:{'ready':True,'busy':False,'profile':row['default_profile'],'asset_binding_matches':True}
         for row in self.workers['generators']}
   picked=[]
   for _ in range(4):
    worker=choose_worker('larry-ref768',self.workers,live,explicit_profile=explicit,frames=124)
    self.assertIsNotNone(worker);picked.append(worker['gpu']);live[worker['id']]['busy']=True
   self.assertEqual(set(picked),{0,3,4,5})
   self.assertIsNone(choose_worker('larry-ref768',self.workers,live,explicit_profile=explicit,frames=124))

if __name__=='__main__':unittest.main()

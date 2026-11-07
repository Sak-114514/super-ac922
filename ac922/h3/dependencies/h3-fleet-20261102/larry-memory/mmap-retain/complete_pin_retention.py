"""Close the separately observed pin-time mmap detachment path, private opt-in."""
import ast
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

TARGET=Path('/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI/custom_nodes/ComfyUI-GGUF/nodes.py')
EXPECTED='d49ec50788812e6b147df451891e521d1a85baa5175503f054c6ca71f95cdb36'
BEFORE=b'    def pin_weight_to_device(self, key):\r\n        op_key = key.rsplit'
AFTER=b'    def pin_weight_to_device(self, key):\r\n        if os.environ.get("H3_LARRY_KEEP_GGUF_MMAP") == "1":\r\n            return  # Keep CPU fallback file-backed; do not detach or pin it.\r\n        op_key = key.rsplit'


def verify_policy(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GGUFModelPatcher')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='pin_weight_to_device')
    body=ast.Module(body=[fn],type_ignores=[]);ast.fix_missing_locations(body)
    class Parent:
        def pin_weight_to_device(self,key):self.events.append(('pin',key))
    class Example(Parent):pass
    scope={'os':os,'super':lambda:ParentProxy}
    ParentProxy=SimpleNamespace(pin_weight_to_device=lambda key:events.append(('pin',key)))
    exec(compile(body,'<reviewed-pin-policy>','exec'),scope)
    for flag,expected in [(None,[('move','cuda'),('move','cpu'),('pin','l.weight')]),('0',[('move','cuda'),('move','cpu'),('pin','l.weight')]),('1',[])]:
        events=[]
        class TensorModule:
            def to(self,device):events.append(('move',device));return self
        obj=SimpleNamespace(mmap_released=False,named_modules_to_munmap={'l':TensorModule()},load_device='cuda',offload_device='cpu')
        env=dict(os.environ);env.pop('H3_LARRY_KEEP_GGUF_MMAP',None)
        if flag is not None:env['H3_LARRY_KEEP_GGUF_MMAP']=flag
        with patch.dict(os.environ,env,clear=True):scope['pin_weight_to_device'](obj,'l.weight')
        assert events==expected,(flag,events)
        if flag=='1':assert 'l' in obj.named_modules_to_munmap
    print('CPU default0/unset old detach+pin; optin1 neither detach nor pin: PASS')


def main():
    source=TARGET.read_bytes();assert hashlib.sha256(source).hexdigest()==EXPECTED
    assert source.count(BEFORE)==1
    after=source.replace(BEFORE,AFTER,1);verify_policy(after.decode())
    print('before',EXPECTED,'after',hashlib.sha256(after).hexdigest())
    if '--apply' in sys.argv:
        backup=Path(__file__).parent/'backups'/('nodes.py.pre-pin-retain-'+time.strftime('%Y%m%dT%H%M%S')+'.bak')
        backup.parent.mkdir(exist_ok=True);shutil.copy2(TARGET,backup)
        tmp=TARGET.with_suffix('.py.pin-retain');tmp.write_bytes(after);tmp.replace(TARGET)
        print('backup',backup)

if __name__=='__main__':main()

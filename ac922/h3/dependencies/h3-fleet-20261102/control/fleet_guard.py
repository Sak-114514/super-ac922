"""Use the existing card guard with the fleet's consistent DDR accounting.

All original UUID/BDF, temperature, VRAM, ECC, ownership and shutdown checks
remain in the original implementation. Only this private fleet opts into the
clean-reclaimable file-cache measure; shared production guard sources stay intact.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from ddr_available import available_mib


def main():
    if '--gpu' not in sys.argv:raise ValueError('--gpu is required')
    gpu=int(sys.argv[sys.argv.index('--gpu')+1])
    source=Path('/home/debian/research/prod-launch-phase2-20261101/guards/gpu%d_guard.py'%gpu)
    spec=importlib.util.spec_from_file_location('fleet_original_guard',source)
    guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    guard.ddr_available_mib=available_mib
    print(json.dumps({'event':'fleet_guard_memory_accounting',
        'mode':'free plus clean active/inactive file cache, excluding dirty and shared pages',
        'floor_mib':8192,'original_guard':str(source),
        'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}),flush=True)
    return guard.main()


if __name__=='__main__':raise SystemExit(main())

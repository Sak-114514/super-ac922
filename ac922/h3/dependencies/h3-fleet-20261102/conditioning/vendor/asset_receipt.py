"""Bind device stages to the full-file hashes measured once by the CPU gate."""
import hashlib
import json
from pathlib import Path

EXPECTED = {
    'dit': '9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e',
    'adapter': '9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2',
    'q4_map': '7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a',
}


def require_cpu_asset_receipt(dit, adapter, q4_map):
    path = Path(__file__).resolve().parent.parent / 'CPU_ASSETS.json'
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if receipt.get('status') != 'CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED':
        raise ValueError('matching full-file CPU asset validation is required')
    files = receipt.get('files', {})
    for key, selected in (('dit', dit), ('adapter', adapter), ('q4_map', q4_map)):
        p = Path(selected).resolve()
        record = files.get(key, {})
        if (Path(record.get('path', '')).resolve() != p
                or record.get('bytes') != p.stat().st_size
                or record.get('sha256') != EXPECTED[key]):
            raise ValueError(f'{key} does not match the selected CPU-verified asset')
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'status': receipt['status'], 'files': files,
            'full_file_digests_verified_by': 'CPU gate before device loading',
            'dit_full_sha_recomputed_by_device_process': False}

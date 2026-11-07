"""Bind device stages to the full-file hashes measured once by the CPU gate."""
import hashlib
import json
from pathlib import Path

EXPECTED = {
    'dit': 'dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10',
    'adapter': '4ce198c83132251b7fd0de2503823aa49c53983f068318f66cb19eaefb7fcc12',
    'q4_map': '7274d63f97e08c2bd7906d2eef6a7219178413fc8ca6c1a53aec385fc6fdd27a',
}
EXPECTED_ADAPTER_BYTES = 1_485_626_152


def require_cpu_asset_receipt(dit, adapter, q4_map, *, adapter_loader=None):
    path = Path(__file__).resolve().parent.parent / 'CPU_ASSETS_FL2VA_T2VA.json'
    raw = path.read_bytes()
    receipt = json.loads(raw)
    if receipt.get('status') != 'CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED':
        raise ValueError('matching full-file CPU asset validation is required')
    inventory = receipt.get('fl2va_pruned_index', {})
    expected_index = Path(__file__).resolve().parent.parent / 'fl2va-pruned-index.json'
    if (inventory.get('q4_map_type_shape_match') is not True
            or inventory.get('tensor_count') != 532
            or Path(inventory.get('path', '')).resolve() != expected_index.resolve()
            or not expected_index.is_file()
            or inventory.get('sha256') != _sha256(expected_index)):
        raise ValueError('FL2VA tensor names/types/shapes have not been bound to the Q4 map')
    files = receipt.get('files', {})
    for key, selected in (('dit', dit), ('q4_map', q4_map)):
        p = Path(selected).resolve()
        record = files.get(key, {})
        if (Path(record.get('path', '')).resolve() != p
                or record.get('bytes') != p.stat().st_size
                or record.get('sha256') != EXPECTED[key]):
            raise ValueError(f'{key} does not match the selected CPU-verified asset')
    adapter_path = Path(adapter).resolve()
    if adapter_path.stat().st_size != EXPECTED_ADAPTER_BYTES:
        raise ValueError('adapter does not match the official FastH3 Dense4 file size')
    if adapter_loader is None:
        adapter_sha = _sha256(adapter_path)
    else:
        if (Path(adapter_loader.path).resolve() != adapter_path
                or adapter_loader.sha256_verified is not True):
            raise ValueError('FastH3 adapter loader did not verify this selected file')
        adapter_sha = adapter_loader.sha256
    if adapter_sha != EXPECTED['adapter']:
        raise ValueError(f'FastH3 official adapter SHA-256 mismatch: {adapter_sha}')
    fast4_adapter_record = {
        'path': str(adapter_path), 'bytes': EXPECTED_ADAPTER_BYTES,
        'sha256': adapter_sha, 'verified_by': 'Fast4LoraLoader' if adapter_loader else 'asset receipt SHA-256 gate',
    }
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'status': receipt['status'],
            'files': {'dit': files['dit'], 'adapter': fast4_adapter_record, 'q4_map': files['q4_map']},
            'fast4_adapter_sha256': adapter_sha,
            'full_file_digests_verified_by': 'CPU gate before device loading; selected Fast4 adapter SHA is mandatory',
            'dit_full_sha_recomputed_by_device_process': False}


def _sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


require_fast4_cpu_asset_receipt = require_cpu_asset_receipt

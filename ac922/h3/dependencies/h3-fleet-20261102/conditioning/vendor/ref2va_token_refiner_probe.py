#!/usr/bin/env python3
"""Guarded real H3 condition projection/TokenRefiner candidate (private i2v copy).

Identical to the shared-runtime probe except the text-token count is read
from the captured tags file instead of being pinned to the 155-token Mars
prompt, so arbitrary-length prompts can be refined. Does not start a GPU
itself; run under the parent GPU2 guard."""
from __future__ import annotations
import argparse
import glob
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import sys
HERE = Path(__file__).resolve().parent
from condition_identity import fingerprint
RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
sys.path.insert(0, str(RUNTIME / "diagnostics/h3-8step-refiner-v1"))
sys.path.insert(0, str(RUNTIME))
import gguf
import numpy as np
import torch

from h3_block0 import sm70_fp16_tc_contract
from h3_token_refiner import refine_h3_context
from h3_8step_refiner import (load_q4_base_token_refiner, load_eight_step_refiner_adapters, refine_h3_context_with_8step_lora)

ROOT = Path('/home/debian/h3-clipproj-interop-20261028')
GGML_REFERENCE = ROOT / 'lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py'
DEFAULT_GGUF = Path('/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2va_pruned-Q4_K_M.gguf')
DEFAULT_ADAPTER = Path('/home/debian/h3-fix2-weights-20261031/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors')
DEFAULT_INPUT_DIR = Path('/home/debian/ac922-vllm/1Cat-vLLM/runs/h3-q4-encoder-fa-log-full36-eager-gpu2-20261028')
Q4_TYPE = gguf.GGMLQuantizationType.Q4_K


def _load_ggml_helper(path: Path) -> Any:
    if importlib.util.find_spec('loguru') is None:
        module = ModuleType('loguru')
        module.logger = SimpleNamespace(warning=lambda *_a, **_kw: None)
        import sys
        sys.modules['loguru'] = module
    spec = importlib.util.spec_from_file_location('ggml_reference_token_refiner', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load GGML quant helper: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile-json', type=Path, required=True,
                        help='the selected Ref2VA recipe with pinned base/adapter hashes')
    parser.add_argument('--condition-identity-json', type=Path, required=True,
                        help='the exact canonical identity shared with the sampler bundle')
    parser.add_argument('--gguf', type=Path, default=DEFAULT_GGUF)
    parser.add_argument('--adapter', type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument('--q4-map', type=Path, default=ROOT / 'lightx2v-q4-prep/gguf-map-v2-qtype-aware.json')
    parser.add_argument('--adapter-loader', type=Path, default=HERE / 'adapter_ref2v.py')
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument('--ggml-helper', type=Path, default=GGML_REFERENCE)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--output-hidden', type=Path, default=None,
                        help='optional token-major F32 refiner output; created exclusively if requested')
    parser.add_argument('--reference-hidden', type=Path, default=None,
                        help='optional matching GGML hidden capture in token-major F32')
    args = parser.parse_args()
    selected_profile = json.loads(args.profile_json.read_text(encoding='utf-8'))
    condition_identity = json.loads(args.condition_identity_json.read_text(encoding='utf-8'))
    condition_fingerprint = fingerprint(condition_identity)
    if (set(condition_identity) != {'profile', 'base_sha256', 'lora_sha256', 'prompt_sha256',
                                    'ordered', 'width', 'height', 'seed'}
            or condition_identity.get('profile') != selected_profile.get('id')
            or condition_identity.get('base_sha256') != selected_profile['dit']['sha256']
            or condition_identity.get('lora_sha256') != selected_profile['refiner']['adapter_sha256']
            or not 1 <= len(condition_identity.get('ordered', [])) <= 4
            or any(not isinstance(value, str) or len(value) != 64
                   for value in condition_identity.get('ordered', []))
            or not isinstance(condition_identity.get('prompt_sha256'), str)
            or len(condition_identity['prompt_sha256']) != 64
            or int(condition_identity.get('width', 0)) <= 0
            or int(condition_identity.get('height', 0)) <= 0
            or int(condition_identity.get('seed', -1)) < 0):
        raise ValueError('condition identity does not match the selected profile assets')
    sys.path.insert(0, str(HERE))
    if (Path(args.gguf).resolve() != Path(selected_profile['dit']['path']).resolve()
            or Path(args.adapter).resolve() != Path(selected_profile['refiner']['adapter_path']).resolve()
            or Path(args.q4_map).resolve() != Path(selected_profile['dit']['q4_map']).resolve()
            or Path(args.adapter_loader).resolve() != Path(selected_profile['refiner']['loader_path']).resolve()):
        raise ValueError('Refiner inputs do not match the selected profile')
    asset_receipt_path = Path(selected_profile['dit']['cpu_asset_receipt'])
    asset_receipt = json.loads(asset_receipt_path.read_text(encoding='utf-8'))
    files = asset_receipt.get('files', {})
    if (asset_receipt.get('status') != 'CPU_REAL_ASSETS_BINDING_PASS_NOT_GPU_VALIDATED'
            or files.get('dit', {}).get('sha256') != selected_profile['dit']['sha256']
            or Path(files.get('dit', {}).get('path', '')).resolve() != Path(args.gguf).resolve()
            or files.get('q4_map', {}).get('sha256') != selected_profile['dit']['q4_map_sha256']
            or Path(files.get('q4_map', {}).get('path', '')).resolve() != Path(args.q4_map).resolve()):
        raise ValueError('base model/Q4-map are not in this profile CPU asset receipt')
    if not args.adapter.is_file():
        raise FileNotFoundError(f'Refiner adapter is missing: {args.adapter}')
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output_hidden is not None and args.output_hidden.exists():
        raise FileExistsError(args.output_hidden)
    if not torch.cuda.is_available():
        raise RuntimeError('run only under a parent-owned CUDA guard')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False

    condition_path = args.input_dir / 'fa-0-condition.f32'
    tags_path = args.input_dir / 'fa-0-tags.i32'
    ids_path = args.input_dir / 'fa-0-token-ids.i32'
    positions_path = args.input_dir / 'fa-0-qwen-positions.i32'
    for path in (condition_path, tags_path, ids_path, positions_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    # The saved ggml context has ne=[5120,tokens], dim0-contiguous; its raw
    # bytes are exactly row-major Torch [tokens,5120]. The token count is read
    # from the captured tags file (the i2v fork drops the 155-token pinning).
    tags_count = tags_path.stat().st_size // 4
    if tags_count < 1 or tags_path.stat().st_size % 4:
        raise ValueError('captured tags file does not contain a positive i32 token count')
    if condition_path.stat().st_size != tags_count * 5120 * 4:
        raise ValueError('condition tensor bytes do not match the tags-derived token count')
    context_cpu = np.fromfile(condition_path, dtype=np.float32).reshape(tags_count, 5120)
    if not np.isfinite(context_cpu).all():
        raise FloatingPointError('condition contains nonfinite values')
    for path, dtype, count in ((tags_path, np.int32, tags_count), (ids_path, np.int32, tags_count)):
        if path.stat().st_size != count * np.dtype(dtype).itemsize:
            raise ValueError(f'{path.name} has unexpected byte length')
    # Keep token IDs/tags/positions as provenance. TokenRefiner itself only
    # consumes condition vectors; later H3 sequence layout consumes tags.
    token_ids = np.fromfile(ids_path, dtype=np.int32)
    token_tags = np.fromfile(tags_path, dtype=np.int32)
    qwen_positions = np.fromfile(positions_path, dtype=np.int32)
    if len(token_ids) != tags_count or len(token_tags) != tags_count or not np.isfinite(context_cpu).all():
        raise ValueError('captured prompt metadata/condition token counts differ')

    binding = load_q4_base_token_refiner(args.gguf, args.q4_map,
                                           runtime_root=RUNTIME, device=device)
    weights = binding.weights
    adapter_loader, adapter_blocks = load_eight_step_refiner_adapters(
        args.adapter, args.adapter_loader, device=device, verify_sha=True)
    loader_module = sys.modules.get(adapter_loader.__class__.__module__)
    verified_adapter_sha = getattr(loader_module, 'EXPECTED_SHA256', None)
    if (verified_adapter_sha != selected_profile['refiner']['adapter_sha256']
            or adapter_loader.effective_scale != selected_profile['refiner']['effective_scale']):
        raise ValueError('TokenRefiner loader SHA/scale differs from the canonical recipe')
    official_modules = [f"token_refiner.blocks.{i}.{name}"
                        for i in range(2) for name in ("q", "k", "v", "out", "fc1", "fc2")]
    helper = _load_ggml_helper(args.ggml_helper)
    context = torch.from_numpy(context_cpu.copy()).to(device=device)
    from dataclasses import replace
    # _linear applies activation_dtype before invoking q4_linear.
    # Preserve F32 at that interface too; Q4 callbacks still explicitly
    # cast their normalized/scaled HMMA operands to FP16.
    contract = replace(sm70_fp16_tc_contract(torch),
                       name="sm70_fp16_q4_with_f32_condition_interface",
                       activation_dtype=torch.float32)
    projection_cache: dict[tuple[int, int, int, int, int], torch.Tensor] = {}
    projection_stats: dict[str, dict[str, Any]] = {}

    def q4_linear(x: Any, weight: Any, name: str, selected_contract: Any) -> torch.Tensor:
        if isinstance(weight, torch.Tensor):
            if name == "condition_proj":
                # The released MLP produces valid F32 conditions above
                # FP16 range at a few sink-like positions. Preserve those
                # values through this dense interface; never clamp them.
                output = torch.mm(x.float(), weight.to(device=device, dtype=torch.float32).T)
                if not bool(torch.isfinite(output).all()):
                    raise FloatingPointError("F32 condition projection is non-finite")
                projection_stats[name] = {"input_dtype": str(x.dtype),
                    "input_max_abs": float(x.abs().max()),
                    "output_max_abs": float(output.abs().max()),
                    "operand_dtype": "float32", "accumulation_dtype": "float32"}
                return output
            w16 = weight.to(device=device, dtype=torch.float16)
            result = torch.mm(x.to(torch.float16), w16.T, out_dtype=torch.float32)
            return result
        key = (id(weight.owner), int(weight.k), int(weight.n), int(weight.row_start), int(weight.row_stop))
        w16 = projection_cache.get(key)
        if w16 is None:
            raw = torch.from_numpy(np.frombuffer(weight.raw, dtype=np.uint8).copy()).to(device)
            q4 = helper.GGMLTensor(data=raw, orig_shape=torch.Size(weight.logical_shape_nk),
                                   gguf_type=Q4_TYPE, aligned=True)
            start = time.perf_counter()
            dense32 = helper.dequantize_tensor(q4, dtype=torch.float32)
            torch.cuda.synchronize(device)
            decode_ms = (time.perf_counter() - start) * 1000
            w16 = dense32.to(dtype=torch.float16).contiguous()
            projection_cache[key] = w16
            projection_stats[name] = {'q4_bytes': weight.nbytes,
                                      'cached_fp16_bytes': w16.numel() * w16.element_size(),
                                      'decode_and_cast_ms': decode_ms}
            del dense32, q4, raw
        result = torch.mm(x.to(torch.float16), w16.T, out_dtype=torch.float32)
        return result

    def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        *, softmax_scale: float, **_kwargs) -> torch.Tensor:
        path = glob.glob('/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so')
        if not path:
            raise FileNotFoundError('installed SM70 D128 H3 FlashAttention extension not found')
        spec = importlib.util.spec_from_file_location('_h3_flashattn_C', path[0])
        if spec is None or spec.loader is None:
            raise ImportError(path[0])
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        # TokenRefiner is D128 MHA. The existing extension accepts all F16 and
        # computes in its native V100 kernel; q is explicitly the approximate F16 path.
        q_bthd = q.permute(0, 2, 1, 3).contiguous()
        k_bthd = k.permute(0, 2, 1, 3).contiguous()
        v_bthd = v.permute(0, 2, 1, 3).contiguous()
        out = ext.forward(q_bthd.to(torch.float16), k_bthd.to(torch.float16),
                          v_bthd.to(torch.float16), float(softmax_scale), 64, 64)
        return out.permute(0, 2, 1, 3).float()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    output = refine_h3_context_with_8step_lora(
        context, weights, adapter_blocks, q4_linear, flash_attention,
        runtime_root=RUNTIME, precision=contract)
    torch.cuda.synchronize(device)
    forward_ms = (time.perf_counter() - start) * 1000
    if not torch.isfinite(output).all():
        raise FloatingPointError('TokenRefiner output contains NaN or Inf')
    output_cpu = output.detach().to('cpu', dtype=torch.float32).contiguous().numpy()
    output_hidden_info = None
    if args.output_hidden is not None:
        args.output_hidden.parent.mkdir(parents=True, exist_ok=True)
        with args.output_hidden.open('xb') as output_file:
            output_cpu.astype(np.dtype('<f4'), copy=False).tofile(output_file)
        expected_bytes = int(output_cpu.size) * 4
        if args.output_hidden.stat().st_size != expected_bytes:
            raise IOError(f"hidden output size {args.output_hidden.stat().st_size} != {expected_bytes}")
        output_hidden_info = {
            'path': str(args.output_hidden),
            'dtype': 'float32-le',
            'layout': 'token-major contiguous [tokens, hidden]',
            'shape': list(output_cpu.shape),
            'bytes': expected_bytes,
            'sha256': _sha(args.output_hidden),
        }
    metrics = None
    if args.reference_hidden is not None:
        expected = np.fromfile(args.reference_hidden, dtype=np.float32)
        if expected.size != output_cpu.size:
            raise ValueError('GGML reference hidden size differs from TokenRefiner output')
        delta = output_cpu.astype(np.float64).reshape(-1) - expected.astype(np.float64)
        denom = max(float(np.linalg.norm(expected.astype(np.float64))), 1e-30)
        metrics = {'relative_l2': float(np.linalg.norm(delta) / denom),
                   'max_abs': float(np.max(np.abs(delta))),
                   'bitwise_equal': bool(np.array_equal(output_cpu, expected.reshape(output_cpu.shape)))}
    result = {
        'scope': 'real Q4 H3 condition projection plus 2 TokenRefiner blocks and final norm; no DiT/FinalLayer/VAE',
        'input_condition': {'path': str(condition_path), 'shape': list(context.shape),
                            'sha256': _sha(condition_path), 'tags_sha256': _sha(tags_path),
                            'token_ids_sha256': _sha(ids_path),
                            'positions_sha256': _sha(positions_path)},
        'official_ref2v_token_refiner_lora_bound': len(adapter_blocks) == 2,
        'official_ref2v_token_refiner_lora_modules': official_modules,
        'attention_query_dtype': 'explicit FP16 fallback; source GGML uses F32 Q',
        'forward_ms': forward_ms,
        'output_shape': list(output_cpu.shape),
        'output_hidden_file': output_hidden_info,
        'output_sha256': None if output_hidden_info is None else output_hidden_info['sha256'],
        'finite': bool(np.isfinite(output_cpu).all()),
        'weights': {'profile_id': selected_profile['id'],
                    'dit_sha256': selected_profile['dit']['sha256'],
                    'adapter_sha256': verified_adapter_sha,
                    'adapter_sha_verified_by_loader': True,
                    'adapter_bytes': args.adapter.stat().st_size,
                    'alpha': adapter_loader.alpha, 'rank': adapter_loader.rank,
                    'effective_scale': adapter_loader.effective_scale, 'family': 'Ref2V',
                    'qkv': 'three independent source branches'},
        'condition_projection_precision': 'FP32 inputs, BF16 weights exactly widened to FP32; FP32 accumulation',
        'asset_preflight': {'profile_id': selected_profile['id'],
                            'cpu_asset_receipt_sha256': _sha(asset_receipt_path),
                            'dit_sha256': selected_profile['dit']['sha256'],
                            'adapter_sha256_verified_by_loader': verified_adapter_sha,
                            'q4_map_sha256': selected_profile['dit']['q4_map_sha256']},
        'reference_metrics': metrics,
        'q4_projection_cache': projection_stats,
        'identity': condition_identity,
        'condition_identity': condition_identity,
        'condition_fingerprint': condition_fingerprint,
        'condition_identity_sha256': _sha(args.condition_identity_json),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

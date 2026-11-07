#!/usr/bin/env python3
"""Private i2v Q-cache + fold/fa1 combo 4-step 124f candidate launcher.

Four-step 124f twin of ``i2v_sampler_launcher_6step124f.py``: identical operator
stack/argv discipline (chunk-128, qt-64, decode-rows 512, reserve-448 as-run
parity), only the probe swaps to the four-NFE 124f twin driving the lightx2v
ref2v_turbo_4step_v1.0_768p adapter.

Fork of the promoted native1024_sampler_launcher: identical operator stack,
but the probe is the private Ref2VA i2v variant whose input bundle carries
encoder-v3 MiniMaxH3ReferenceKind::IMAGE condition latents. The i2v bundle
paths arrive via H3_I2V_BUNDLE / H3_I2V_REFINED / H3_I2V_REFINER_MANIFEST.
This branch intentionally does not import Triton. It uses the installed
libtorch RMSNorm/SiLU ops and the already validated SM70 F32 RMSNorm+RoPE helper.

Combo fork of the chunk1024 fastest-path launcher: the probe pins the route
switch in ``fold_fa1_support`` (default A = unchanged fastest path). Route B
(active only under the fold+fa1 ABBA harness) folds the official 8-step
adapter into decoded FP16 weights, bypasses the per-chunk PDMD2 branch, and
dispatches flash attention to the private fa1-prefetch extension.

RESIDENT-SERVICE FORK (2026-11-01, resident-sampler-20261101 tree): identical
setup machinery (source verification, module-path order, torch ops, qcache
install, MLP wrapper, sidecar report), but ``_main`` is split so the resident
daemon can run the setup ONCE (``setup_runtime``) and then serve the forked
resident probe (``i2v_native1344_probe_4step124f_resident.py``:
load_resident + sample_once) for many jobs instead of the one-shot runpy
``__main__`` trampoline. The one-shot ``--output-dir`` path is preserved
verbatim for parity debugging.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import inspect
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RUNTIME = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime")
BASE = RUNTIME.parent
BASE_PROBE_DIR = RUNTIME / "diagnostics/h3-8step-resident-sampler-v1"
BASE_PROBE = RUNTIME / "diagnostics/h3-8step-resident-sampler-v1/real_h3_8step_resident_sampler_gpu_probe.py"
BASE_PROBE_SHA256 = "7d134d53669d52ebd0c1af1fb2bace799838ad05b3a346f0713954f288ce51cb"  # read-only shared base probe (never changed)
BASE_NEXTBATCH_DIR = RUNTIME / "diagnostics/sm70-h3-nextbatch-adaln-v1"
PROBE = HERE / "i2v_native1344_probe_4step124f_resident.py"
PROBE_SHA256 = "a7972454701d11b926a1e3b067cb1b4ace460e85d410c8bdfffbc209f6348960"  # private dynamic Ref2VA bundle contract and per-request geometry/seed validation
# Pristine chunk1024 fastest-path probe (A baseline) kept beside this fork.
PROBE_BASELINE_SHA256 = "1678eda7dc8f3366bdc79d22cdab12a64a92170b9e6654aa819bf13e3082ab3f"
COMBO_SUPPORT = HERE / "fold_fa1_support.py"
COMBO_SUPPORT_SHA256 = "01c1614ea0e0b5486294f3e6705b52ec860c13a4d9f66a56a4194ad40c152113"
LORA_FOLD_CORE = HERE / "lora_fold_core.py"
LORA_FOLD_CORE_SHA256 = "49385f7941e64bbdb587387d7aa289f1740ff82a3d72388b4837e71e82ca6568"
FA1_SO = HERE / "fa1/_h3_flashattn_fa1_prefetch.cpython-311-powerpc64le-linux-gnu.so"
FA1_SO_SHA256 = "9d4263f5496fb2f7ab1f84a19709ba2d9039456b5035f812231046e32cf830bd"
DIRECT_Q4_F16_SO = HERE / "lib/libh3_q4k_direct_f16_sm70.so"
DIRECT_Q4_F16_SO_SHA256 = "37c57b650864da185457a063cf3b6d4b096d36d0a6db7f9cc025289db9a5ddac"
FAST_MLP_SHA256 = "c97d3d394e0ea8d32ae473a75d0427a4fbbf405264ded0336d37bfb578bf5e72"
FAST_ATTENTION_SHA256 = "2b1f555238e6f598e686ff7db06ba55930638e8fbde9e1047df499c232fc2b7d"
FA_GLOB = "/home/debian/ac922-vllm/latest-build/verify-site/vllm/_h3_flashattn_C*.so"
GGML_HELPER = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/lightx2v_ggml_tensor_reference.py")
STABLE_OPS = Path("/home/debian/ac922-vllm/latest-build/verify-site/vllm/_C_stable_libtorch.abi3.so")
# P1 phase-honest joint gate (audit 20261101 §7.2), attention-phase reserve
# 192 MiB per operator authorization 2026-11-01 (physical tile/fold now
# explicit in the budget; reserve covers allocator fragmentation only;
# step-2 binding checkpoint margin +62.4 MiB at chunk-512). The MLP decode
# train keeps its own per-matrix gate at 448 MiB resident reserve. The
# 256 MiB free floor is never negotiable.
RESERVE_BYTES = 192 << 20
OUTPUT_LIMIT_BYTES = 26 << 20
_ACTIVE_SIDECAR: Path | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_paths(output_dir: Path) -> tuple[Path, Path]:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    sidecar = output_dir.parent / (output_dir.name + "-native1024-qcache-sm70-sidecar.json")
    if sidecar.exists():
        raise FileExistsError(sidecar)
    return output_dir, sidecar


def _module_paths() -> list[Path]:
    bridge = BASE / "h3-8step-port-cpu"
    # The private candidate must resolve the approved SM70 AdaLN/MLP and
    # attention implementations before generic runtime modules.
    return [HERE, BASE_NEXTBATCH_DIR, RUNTIME, BASE_PROBE_DIR, bridge]


def _verify_probe_sources() -> None:
    if not BASE_PROBE.is_file() or sha256_file(BASE_PROBE) != BASE_PROBE_SHA256:
        raise RuntimeError("base read-only sampler probe hash mismatch")
    if PROBE.name != "i2v_native1344_probe_4step124f_resident.py":
        raise RuntimeError(f"unexpected i2v sampler source path: {PROBE}")
    if not PROBE.is_file() or PROBE_SHA256 == "TO_BE_PINNED" or sha256_file(PROBE) != PROBE_SHA256:
        raise RuntimeError("private native1024 sampler source hash mismatch")
    if not DIRECT_Q4_F16_SO.is_file() or sha256_file(DIRECT_Q4_F16_SO) != DIRECT_Q4_F16_SO_SHA256:
        raise RuntimeError("private direct Q4_K-to-FP16 SM70 library hash mismatch")
    for path, expected, label in ((COMBO_SUPPORT, COMBO_SUPPORT_SHA256, "combo support"),
                                  (LORA_FOLD_CORE, LORA_FOLD_CORE_SHA256, "lora fold core"),
                                  (FA1_SO, FA1_SO_SHA256, "private fa1-prefetch extension")):
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"{label} missing or hash mismatch: {path}")
    for name, expected in (("h3_mlp_chunk.py", FAST_MLP_SHA256),
                           ("h3_attention_stream.py", FAST_ATTENTION_SHA256)):
        path = BASE_NEXTBATCH_DIR / name
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"approved SM70 fast-path source hash mismatch: {path}")


def _validate_fast_modules(mlp: Any, attention: Any) -> dict[str, Any]:
    mlp_path = Path(mlp.__file__).resolve()
    expected_mlp = (BASE_NEXTBATCH_DIR / "h3_mlp_chunk.py").resolve()
    mlp_signature = inspect.signature(mlp.h3_swiglu_mlp_chunked)
    if mlp_path != expected_mlp or sha256_file(mlp_path) != FAST_MLP_SHA256:
        raise RuntimeError(f"wrong SM70 MLP import: {mlp_path}; expected {expected_mlp}")
    if "norm_adaln_fn" not in mlp_signature.parameters or not callable(getattr(mlp, "sm70_silu_call_count", None)):
        raise RuntimeError("approved SM70 MLP entry signature/counter is missing")
    attention_path = Path(attention.__file__).resolve()
    expected_attention = (BASE_NEXTBATCH_DIR / "h3_attention_stream.py").resolve()
    attention_signature = inspect.signature(attention.h3_attention_query_chunked)
    required_attention = {"hidden", "query_chunk_tokens", "heads", "head_dim",
                          "cache_layout", "inplace_residual"}
    if attention_path != expected_attention or sha256_file(attention_path) != FAST_ATTENTION_SHA256:
        raise RuntimeError(f"wrong SM70 attention import: {attention_path}; expected {expected_attention}")
    if not required_attention.issubset(attention_signature.parameters):
        raise RuntimeError("approved SM70 attention entry signature is missing required parameters")
    return {
        "mlp": {"path": str(mlp_path), "sha256": sha256_file(mlp_path),
                "norm_adaln_fn": True, "sm70_silu_call_count": True},
        "attention": {"path": str(attention_path), "sha256": sha256_file(attention_path),
                      "required_parameters": sorted(required_attention)},
    }


def cpu_import_smoke() -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        raise RuntimeError("CPU import smoke requires CUDA_VISIBLE_DEVICES empty")
    _verify_probe_sources()
    paths = _module_paths()
    path_strings = {str(path) for path in paths}
    sys.path[:] = [str(path) for path in paths] + [value for value in sys.path if value not in path_strings]
    import torch
    import h3_attention_stream as attention
    import h3_mlp_chunk as mlp

    fast_modules = _validate_fast_modules(mlp, attention)
    namespace = runpy.run_path(str(PROBE), run_name="h3_native1024_import_smoke")
    if not callable(namespace.get("load_resident")):
        raise RuntimeError("resident sampler service entrypoint (load_resident) was not imported")
    if not callable(namespace.get("build_arg_parser")):
        raise RuntimeError("resident sampler arg parser was not imported")
    implementation_sources = namespace["_implementation_sources"]()
    input_bundle = Path(namespace["DEFAULT_INPUT"])
    if not input_bundle.is_dir() or not (input_bundle / "ref-latents.json").is_file():
        raise FileNotFoundError(f"expected the generated i2v input bundle: {input_bundle}")
    sampler = json.loads((input_bundle / "sampler-manifest.json").read_text())
    if (sampler.get("width"), sampler.get("height"), sampler.get("latent_w"),
            sampler.get("latent_h"), sampler.get("latent_t"), sampler.get("frames")) != (960, 544, 60, 34, 37, 124):
        raise ValueError("default input bundle manifest does not match native960x544x124f geometry")
    np = namespace["np"]
    packed = np.fromfile(input_bundle / "packed_input.bin", dtype="<f4")
    model_input = np.fromfile(input_bundle / "model_input.bin", dtype="<f4")
    # 243f packed (1,25,37,34,60) F32 = 1,887,000 (124f@544p: 25*37*34*60) values (124f twin: (1,25,37,48,84) = 3,729,600)
    if packed.size != 1_887_000 or not np.isfinite(packed).all() or not np.array_equal(packed, model_input):
        raise ValueError("default Philox input payload failed shape, finite, or sigma=1 identity check")
    refiner_validation = namespace["validate_i2v_bundle"](
        input_bundle, namespace["DEFAULT_REFINER_MANIFEST"], namespace["DEFAULT_REFINED"]
    )
    if torch.cuda.is_initialized() or torch.cuda.is_available():
        raise RuntimeError("CPU import smoke initialized or exposed CUDA")
    return {"status": "H3_NATIVE1344_I2V_CPU_IMPORT_PASS", "gpu_used": False,
            "cuda_initialized": False, "cuda_available": False,
            "probe": str(PROBE), "probe_sha256": sha256_file(PROBE),
            "input_bundle": str(input_bundle), "input_manifest_sha256": sha256_file(input_bundle / "sampler-manifest.json"),
            "initial_state_sha256": sha256_file(input_bundle / "packed_input.bin"),
            "initial_state_values": int(packed.size), "initial_state_finite": True,
            "refiner_condition_tag_validation": refiner_validation,
            "module_paths": [str(path) for path in paths], "fast_modules": fast_modules,
            "manifest_implementation_sources": implementation_sources}


def _main() -> int:
    global _ACTIVE_SIDECAR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cpu-import-check-only", action="store_true")
    parser.add_argument("--chunk-tokens", type=int, choices=(128, 256, 512, 1024), default=512,
                        help="attention and MLP sequence chunk size (default: 1024)")
    args = parser.parse_args()
    if args.cpu_import_check_only:
        print(json.dumps(cpu_import_smoke(), indent=2), flush=True)
        return 0
    if args.output_dir is None:
        parser.error("--output-dir is required for a guarded GPU run")
    output_dir, sidecar_path = prepare_paths(args.output_dir)
    setup = setup_runtime(args, output_dir, sidecar_path)
    report = setup["report"]

    i2v_bundle = os.environ.get("H3_I2V_BUNDLE")
    i2v_refined = os.environ.get("H3_I2V_REFINED")
    i2v_refiner_manifest = os.environ.get("H3_I2V_REFINER_MANIFEST")
    if not i2v_bundle or not i2v_refined or not i2v_refiner_manifest:
        raise RuntimeError("H3_I2V_BUNDLE/H3_I2V_REFINED/H3_I2V_REFINER_MANIFEST must be set")
    sys.argv = [str(PROBE), "--output-dir", str(output_dir),
                "--chunk-tokens", str(args.chunk_tokens), "--decode-rows", "512",
                "--h3-query-tile", "64", "--resident-preflight-mib", "448",  # as-run parity: baseline 2107 manifest memory.resident_preflight_mib=448
                "--min-free-mib", "256",
                "--input-bundle", i2v_bundle, "--refined-context", i2v_refined,
                "--refiner-manifest", i2v_refiner_manifest]
    start = time.monotonic()
    try:
        runpy.run_path(str(PROBE), run_name="__main__")
    except SystemExit as exc:
        return_code = int(exc.code or 0)
        report["status"] = "SAMPLER_COMPLETED" if return_code == 0 else "SAMPLER_FAILED"
        report["sampler_returncode"] = return_code
    except BaseException as exc:
        report["status"] = "SAMPLER_FAILED"
        report["failure"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        return_code = 1
    else:
        report["status"] = "SAMPLER_COMPLETED"
        report["sampler_returncode"] = 0
        return_code = 0
    report["elapsed_wall_seconds"] = time.monotonic() - start
    report["fused_rmsrope_calls_after_sampler"] = setup["fused_rmsrope"].calls
    report["fused_silu_calls_after_sampler"] = setup["mlp"].sm70_silu_call_count()
    report["qcache_calls_after_sampler"] = setup["qcache"].QUERY_CACHE_CALLS
    report["qkv_fused_base_calls_after_sampler"] = setup["qcache"].QKV_FUSED_BASE_CALLS
    report["qkv_fused_base_calls_per_chunk_expected"] = 1
    report["norm_adaln_counts"] = setup["norm_counts"]
    report["qcache_preflights"] = setup["qcache_preflights"]
    manifest = output_dir / "manifest.json"
    if manifest.is_file():
        payload = json.loads(manifest.read_text())
        report["sampler_manifest_status"] = payload.get("status")
        report["sampler_steps"] = len(payload.get("execution", {}).get("steps", []))
        report["effective_adaln"] = payload.get("effective_adaln")
    with sidecar_path.open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2), flush=True)
    return return_code



def setup_runtime(args: argparse.Namespace, output_dir: Path,
                  sidecar_path: Path) -> dict[str, Any]:
    """Resident-fork addition: the one-shot ``_main`` setup half, callable once
    by the resident daemon. Verbatim body (sidecar PREPARING -> source
    verification -> module paths -> torch ops -> qcache install -> MLP wrapper
    -> full sidecar report); returns every local the daemon or the one-shot
    tail needs."""
    global _ACTIVE_SIDECAR
    _ACTIVE_SIDECAR = sidecar_path
    with sidecar_path.open("x") as stream:
        json.dump({"schema": "h3-native1024-i2v-fold-fa1-combo-four-step-124f-candidate-v1",
                   "status": "PREPARING", "source_probe": str(PROBE),
                   "source_probe_sha256": PROBE_SHA256,
                   "probe_baseline_sha256": PROBE_BASELINE_SHA256,
                   "combo_support_sha256": COMBO_SUPPORT_SHA256,
                   "lora_fold_core_sha256": LORA_FOLD_CORE_SHA256,
                   "fa1_prefetch_so": str(FA1_SO),
                   "fa1_prefetch_so_sha256": FA1_SO_SHA256,
                   "base_probe_sha256": BASE_PROBE_SHA256,
                   "direct_q4k_f16_library": str(DIRECT_Q4_F16_SO),
                   "direct_q4k_f16_library_sha256": DIRECT_Q4_F16_SO_SHA256}, stream, indent=2)
        stream.write("\n")
    _verify_probe_sources()

    module_paths = _module_paths()
    sys.path[:] = [str(path) for path in module_paths] + [
        value for value in sys.path if value not in {str(path) for path in module_paths}
    ]

    import torch
    from h3_norm_adaln_sm70 import rmsnorm_adaln_f32 as sm70_norm_adaln
    from qcache_integration import install_qcache_attention
    import h3_attention_query_cache as qcache
    import h3_attention_stream as attention
    import h3_mlp_chunk as mlp
    fast_module_sources = _validate_fast_modules(mlp, attention)
    import sm70_fused_rmsrope
    import h3_block0
    probe_namespace = runpy.run_path(str(PROBE), run_name="h3_native1024_manifest_source_preflight")
    manifest_implementation_sources = probe_namespace["_implementation_sources"]()

    fa_paths = sorted(Path(value) for value in glob.glob(FA_GLOB))
    if len(fa_paths) != 1 or not GGML_HELPER.is_file():
        raise RuntimeError("expected exactly one active H3 FlashAttention SO and GGML helper")
    if not STABLE_OPS.is_file():
        raise FileNotFoundError(STABLE_OPS)
    try:
        torch.ops._C.rms_norm
        torch.ops._C.silu_and_mul
    except AttributeError:
        torch.ops.load_library(str(STABLE_OPS))
    if not hasattr(torch.ops._C, "rms_norm") or not hasattr(torch.ops._C, "silu_and_mul"):
        raise RuntimeError("validated SM70 libtorch RMSNorm/SiLU ops are unavailable")

    fused_rmsrope = sm70_fused_rmsrope.FusedRmsRope(torch)
    qcache.SM70_RMSROPE = fused_rmsrope
    attention.SM70_RMSROPE = fused_rmsrope

    norm_counts = {"calls": 0, "tokens": 0, "f32_elements": 0}

    def counted_norm_adaln(x: Any, norm_weight: Any, modulation_rows: Any, **kwargs: Any):
        result = sm70_norm_adaln(x, norm_weight, modulation_rows, **kwargs)
        norm_counts["calls"] += 1
        norm_counts["tokens"] += int(x.shape[0])
        norm_counts["f32_elements"] += int(x.numel())
        return result

    qcache_preflights: list[dict[str, int]] = []

    install_qcache_attention(
        attention, qcache, torch, counted_norm_adaln,
        preflight_observer=qcache_preflights.append,
        reserve_bytes=RESERVE_BYTES,
    )
    original_mlp = mlp.h3_swiglu_mlp_chunked

    def sm70_mlp_with_norm(*positional: Any, **kwargs: Any):
        kwargs["norm_adaln_fn"] = counted_norm_adaln
        return original_mlp(*positional, **kwargs)

    mlp.h3_swiglu_mlp_chunked = sm70_mlp_with_norm

    report: dict[str, Any] = {
        "schema": "h3-sm70-qcache-fused-qkv-fold-fa1-combo-four-step-124f-candidate-v1",
        "status": "PREPARING",
        "source_probe": str(PROBE),
        "source_probe_sha256": PROBE_SHA256,
        "fast_module_sources": fast_module_sources,
        "base_probe": str(BASE_PROBE),
        "base_probe_sha256": BASE_PROBE_SHA256,
        "source_files": {
            "manifest_implementation_sources": manifest_implementation_sources,
            "private_launcher": {"path": str(Path(__file__).resolve()),
                                 "sha256": sha256_file(Path(__file__).resolve())},
            "h3_block0_dynamic_entry": {"path": str(Path(h3_block0.__file__).resolve()),
                                        "sha256": sha256_file(Path(h3_block0.__file__).resolve())},
            "private_sampler_probe": {"path": str(PROBE), "sha256": sha256_file(PROBE)},
            "effective_adaln_cache": {"path": str(Path(__import__('effective_adaln').__file__).resolve()),
                                      "sha256": sha256_file(Path(__import__('effective_adaln').__file__).resolve())},
            "effective_adaln_integration": {"path": str(Path(__import__('effective_adaln_integration').__file__).resolve()),
                                           "sha256": sha256_file(Path(__import__('effective_adaln_integration').__file__).resolve())},
            "query_cache": {"path": str(Path(qcache.__file__).resolve()),
                            "sha256": sha256_file(Path(qcache.__file__).resolve())},
            "attention_entry": {"path": str(Path(attention.__file__).resolve()),
                                "sha256": sha256_file(Path(attention.__file__).resolve())},
            "chunked_mlp": {"path": str(Path(mlp.__file__).resolve()),
                            "sha256": sha256_file(Path(mlp.__file__).resolve())},
            "sm70_norm_adaln": {"path": str(Path(__import__('h3_norm_adaln_sm70').__file__).resolve()),
                                "sha256": sha256_file(Path(__import__('h3_norm_adaln_sm70').__file__).resolve())},
            "qcache_memory": {"path": str(Path(__import__('qcache_memory').__file__).resolve()),
                              "sha256": sha256_file(Path(__import__('qcache_memory').__file__).resolve())},
            "qcache_integration": {"path": str(Path(__import__('qcache_integration').__file__).resolve()),
                                   "sha256": sha256_file(Path(__import__('qcache_integration').__file__).resolve())},
            "fused_rmsrope_python": {"path": str(Path(sm70_fused_rmsrope.__file__).resolve()),
                                     "sha256": sha256_file(Path(sm70_fused_rmsrope.__file__).resolve())},
            "fused_rmsrope_so": {"path": str(fused_rmsrope.library), "sha256": fused_rmsrope.sha256},
            "shared_libtorch_ops": {"path": str(STABLE_OPS), "sha256": sha256_file(STABLE_OPS)},
            "q4_direct_to_fp16_cuda": {"path": str(DIRECT_Q4_F16_SO),
                                       "sha256": sha256_file(DIRECT_Q4_F16_SO)},
            "flash_attention_so": {"path": str(fa_paths[0]), "sha256": sha256_file(fa_paths[0])},
            "fa1_prefetch_so": {"path": str(FA1_SO), "sha256": FA1_SO_SHA256,
                                "module_name": "_h3_flashattn_fa1_prefetch"},
            "combo_route_support": {"path": str(COMBO_SUPPORT), "sha256": COMBO_SUPPORT_SHA256,
                                    "default_route": "A"},
            "lora_fold_core": {"path": str(LORA_FOLD_CORE), "sha256": LORA_FOLD_CORE_SHA256},
            "ggml_helper": {"path": str(GGML_HELPER), "sha256": sha256_file(GGML_HELPER)},
        },
        "runtime": {"torch": torch.__version__, "triton": "not imported",
                    "cuda_version": torch.version.cuda,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
        "operator_path": "direct resident Q4_K->FP16 CUDA decode on cache miss, followed by existing FP16-input torch.mm/F32 output; Q/K/V base projection is one full-row call per chunk; no activation quantization or fused Q4 GEMM; existing effective AdaLN, libtorch SM70 RMSNorm/SiLU, and fused SM70 F32 Q/K RMSNorm+RoPE",
        "query_cache_contract": {"dtype": "float16", "layout": "BTHD",
                                 "scope": "one current transformer layer call; released on return",
                                 "cross_step_cache": False, "full_global_kv": True},
        "parameters": {"attention_chunk_tokens": int(args.chunk_tokens),
                       "mlp_chunk_tokens": int(args.chunk_tokens),
                       "q4_decode_rows": 1024, "h3_query_tile": 128,
                       "all_qk_values_f32_before_rope": True,
                       "source_projection_order_and_lora": "fused Q/K/V base GEMM; official LoRA branches retained",
                       "qkv_base_gemm_calls_per_chunk": 1,
                       "fused_qkv_extra_peak_bytes_per_full_chunk": int(args.chunk_tokens) * 2 * 7168 * 4},
        "norm_adaln_counts": norm_counts,
        "qcache_preflights": qcache_preflights,
        "output_limit_bytes": OUTPUT_LIMIT_BYTES,
    }
    with sidecar_path.open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return {"report": report, "norm_counts": norm_counts,
            "qcache_preflights": qcache_preflights, "fused_rmsrope": fused_rmsrope,
            "mlp": mlp, "qcache": qcache,
            "probe_namespace": probe_namespace,
            "manifest_implementation_sources": manifest_implementation_sources,
            "module_paths": module_paths, "fast_module_sources": fast_module_sources,
            "output_dir": output_dir, "sidecar_path": sidecar_path}


def main() -> int:
    try:
        return _main()
    except BaseException as exc:
        if _ACTIVE_SIDECAR is not None and _ACTIVE_SIDECAR.exists():
            try:
                current = json.loads(_ACTIVE_SIDECAR.read_text())
                current.update({"status": "LAUNCHER_FAILED",
                                "failure": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc()})
                with _ACTIVE_SIDECAR.open("w") as stream:
                    json.dump(current, stream, indent=2, allow_nan=False)
                    stream.write("\n")
            except Exception:
                pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())

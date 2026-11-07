#!/usr/bin/env python3
"""Execute one prebuilt FastH3 T2VA bundle under the parent GPU5 guard.

The caller is the CPU spool service. This program never launches a GPU guard;
it refuses to execute unless the exact physical GPU5 UUID is the sole visible
CUDA device. The guard wrapper owns all safety checks and per-job evidence.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

HERE = Path(__file__).resolve().parent
GPU5_UUID = "GPU-d3558623-deca-c702-3cc0-01b4aa9c667a"
PROFILE_ID = "fasth3-t2v"
DEFAULT_GGUF = Path("/home/debian/research/h3-fleet-20261102/fasth3/assets/minimax_h3_fl2va_pruned-Q4_K_M.gguf")
DEFAULT_ADAPTER = Path("/home/debian/research/20261028/h3-three-gpu-replica/official-fasth3-4step-20261031/weights/dense-datafree/adapter_model.safetensors")
DEFAULT_Q4_MAP = Path("/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-prep/gguf-map-v2-qtype-aware.json")
DEFAULT_PREPARED = Path("/home/debian/research/h3-fleet-20261102/fasth3/prepared-fl2va-t2va-dense4/manifest.json")
DEFAULT_PYTHON = Path("/home/user1/ac922-video-a14b-research-20261024/venv/bin/python")


def _atomic_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _validate_job(job_path: Path) -> dict[str, Any]:
    job = json.loads(job_path.read_text())
    profile = job.get("profile_id") or job.get("profile")
    if profile not in (None, PROFILE_ID):
        raise ValueError("job profile is not fasth3-t2v")
    task = str(job.get("task", job.get("task_branch", "T2VA"))).upper()
    if task not in ("T2V", "T2VA"):
        raise ValueError("FastH3 Dense4 runner accepts only T2VA jobs")
    if job.get("reference_count", 0) != 0 or job.get("references", []) != []:
        raise ValueError("FastH3 T2VA jobs must have zero reference images")
    params = job.get("params") or {}
    steps = job.get("steps", params.get("steps", job.get("nfe", params.get("nfe", 4))))
    if isinstance(steps, bool) or int(steps) != 4:
        raise ValueError("the pinned FastH3 Dense4 adapter is trained for four forward calls")
    meta = job.get("meta") or {}
    seed = job.get("seed", params.get("seed", meta.get("seed", 42)))
    if isinstance(seed, bool) or int(seed) != 42:
        raise ValueError("this pinned FastH3 T2VA candidate currently accepts only seed 42")
    for key in ("bundle", "refined_context", "refiner_manifest", "output_dir"):
        value = job.get(key)
        if not isinstance(value, str) or not value.startswith("/"):
            raise ValueError(f"job requires an absolute {key} path")
    bundle = Path(job["bundle"])
    output = Path(job["output_dir"])
    for file in (bundle / "sampler-manifest.json", bundle / "packed_input.bin",
                 bundle / "model_input.bin", bundle / "text_tags.bin", bundle / "ref-latents.json",
                 Path(job["refined_context"]), Path(job["refiner_manifest"])):
        if not file.is_file():
            raise FileNotFoundError(file)
    if output.exists():
        raise FileExistsError(f"T2VA output directory already exists: {output}")
    job["profile_id"] = PROFILE_ID
    return job


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-json", type=Path, required=True)
    p.add_argument("--guard-dir", type=Path, required=True)
    p.add_argument("--runner-result", type=Path, default=None)
    p.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--q4-map", type=Path, default=DEFAULT_Q4_MAP)
    p.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    p.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    args = p.parse_args()
    started = time.time()
    result_path = (args.runner_result.resolve() if args.runner_result is not None
                   else args.job_json.with_name(args.job_json.stem + ".runner-result.json"))
    try:
        if (os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != GPU5_UUID
                or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
            raise RuntimeError("runner must be a child of the GPU5 UUID/PCI_BUS_ID guard")
        job = _validate_job(args.job_json)
        if not args.prepared.is_file():
            raise FileNotFoundError(f"FastH3 FL2VA AdaLN tables are not ready: {args.prepared}")
        os.environ.update({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                           "H3_Q4_RUNTIME": "/home/debian/h3-clipproj-interop-20261028/lightx2v-q4-runtime",
                           "H3_FLEET_CONTROL_ROOT": "/home/debian/research/h3-fleet-20261102/control",
                           "H3_T2VA_BUNDLE": job["bundle"],
                           "H3_T2VA_REFINED": job["refined_context"],
                           "H3_T2VA_REFINER_MANIFEST": job["refiner_manifest"],
                           "FAST4_PREPARED": str(args.prepared)})
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import fasth3_t2v_native1344_probe as probe
        output = Path(job["output_dir"])
        params = job.get("params") or {}
        chunk_tokens = int(params.get("chunk_tokens", 1024))
        decode_rows = int(params.get("decode_rows", 1024))
        query_tile = int(params.get("query_tile", params.get("h3_query_tile", 128)))
        min_free = int(params.get("min_free_mib", 256))
        preflight = int(params.get("preflight_mib", 448))
        if min_free < 256 or preflight < 448:
            raise ValueError("the T2VA profile protects at least 256MiB free and 448MiB preflight")
        sys.argv = [str(probe.__file__), "--input-bundle", job["bundle"],
                    "--refined-context", job["refined_context"],
                    "--refiner-manifest", job["refiner_manifest"],
                    "--gguf", str(args.gguf), "--q4-map", str(args.q4_map),
                    "--adapter", str(args.adapter), "--fast4-prepared", str(args.prepared),
                    "--output-dir", str(output), "--chunk-tokens", str(chunk_tokens),
                    "--decode-rows", str(decode_rows), "--h3-query-tile", str(query_tile),
                    "--resident-preflight-mib", str(preflight), "--min-free-mib", str(min_free)]
        code = int(probe.main())
        manifest_path = output / "manifest.json"
        if code != 0 or not manifest_path.is_file():
            raise RuntimeError(f"FastH3 sampler returned {code} without a complete manifest")
        manifest = json.loads(manifest_path.read_text())
        route_path = output / "route-b.json"
        if not route_path.is_file():
            raise RuntimeError("sampler omitted the route-B folding/FA1 report")
        route = json.loads(route_path.read_text())
        expected_folds = {name: 200 for name in ("q", "k", "v", "out", "fc1", "fc2")}
        if (manifest.get("schema") != "fasth3-fl2va-t2va-native1344x768x124-dense4-gpu5-v1"
                or manifest.get("source", {}).get("native_target_resolution") != [1344, 768]
                or manifest.get("source", {}).get("frames") != 124
                or manifest.get("t2va", {}).get("reference_count") != 0
                or route.get("route") != "B"
                or route.get("fa1_available") is not True
                or int(route.get("fa_fallback_calls", {}).get("count", -1)) != 0
                or route.get("fold_branch_counts") != expected_folds):
            raise ValueError("sampler result does not satisfy the pinned FastH3 T2VA profile")
        payload = {"status": "PASS", "profile_id": PROFILE_ID,
                   "guard_dir": str(args.guard_dir), "sampler_dir": str(output),
                   "manifest": str(manifest_path), "route_b_evidence": str(route_path),
                   "started_unix_s": started, "finished_unix_s": time.time(),
                   "seconds": time.time() - started}
        _atomic_json(result_path, payload)
        print(json.dumps(payload, indent=2), flush=True)
        return 0
    except BaseException as exc:
        payload = {"status": "FAILED", "profile_id": PROFILE_ID,
                   "guard_dir": str(args.guard_dir), "job_json": str(args.job_json),
                   "started_unix_s": started, "failed_unix_s": time.time(),
                   "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()}
        try:
            _atomic_json(result_path, payload)
        except Exception:
            pass
        print(json.dumps(payload, indent=2), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Select or roll back the LightVAE SwiGLU candidate while GPU2 is idle."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time

RELEASE = Path(__file__).resolve().parent
ROOT = RELEASE.parents[1]
POOL = Path("/home/debian/research/h3-fleet-20261102/post/private_pool.py")
CARD_LOCK = Path("/home/debian/research/prod-launch-phase2-20261101/locks/GPU2.lock")
GPU = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"
sys.path.insert(0, str(ROOT))
from service import operations as ops


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_acceptance(manifest):
    gate = manifest.get("production_qualification", {})
    if gate.get("status") != "PASS":
        raise RuntimeError("canonical-base production qualification is pending in MANIFEST.json")
    receipt_path = gate.get("receipt_path")
    if not isinstance(receipt_path, str) or not receipt_path.startswith("acceptance/"):
        raise RuntimeError("MANIFEST production qualification receipt path is invalid")
    report = ops.read_json(RELEASE / receipt_path)
    if (report.get("status") != "PASS" or report.get("release") != RELEASE.name
            or report.get("raw_rgb_bitwise") is not True):
        raise RuntimeError("canonical-base full RGB qualification did not pass")
    decode = report.get("decode", {})
    before, after = decode.get("A", {}), decode.get("B", {})
    if (not isinstance(before.get("gpu_ms"), (int, float))
            or not isinstance(after.get("gpu_ms"), (int, float))
            or not isinstance(before.get("wall_s"), (int, float))
            or not isinstance(after.get("wall_s"), (int, float))
            or after["gpu_ms"] >= before["gpu_ms"]
            or after["wall_s"] >= before["wall_s"]):
        raise RuntimeError("fused full RGB run did not show a measured gain")
    hook = report.get("hook_stats", {})
    expected_library = manifest.get("stable_library", {}).get("sha256")
    if (hook.get("stable_library_sha256") != expected_library
            or hook.get("fused_calls") != 2352 or hook.get("fallback_calls") != 0
            or hook.get("scratch_bytes_per_fused_call") != 29442048):
        raise RuntimeError("qualification did not exercise the pinned SwiGLU hook contract")
    route = ops.read_json(RELEASE / "acceptance/worker-route/receipt.json")
    if (route.get("status") != "PASS" or route.get("release") != RELEASE.name
            or route.get("decoded_yuv_sha256") != route.get("reference_yuv_sha256")
            or route["actual"]["swiglu_fusion"]["fused_calls"] != 2352
            or route["actual"]["swiglu_fusion"]["fallback_calls"] != 0):
        raise RuntimeError("the versioned worker did not preserve the accepted video")
    for name in ("production-control-v2-guard", "worker-route-guard"):
        guard = ops.read_json(RELEASE / "acceptance" / name / "guard-result.json")
        if guard.get("status") != "PASS" or guard.get("guard_fault") is not None:
            raise RuntimeError("the qualification guard did not pass")
    for name, expected in route.get("files", {}).items():
        if manifest["files"].get(name) != expected:
            raise RuntimeError(f"worker routing used a different source: {name}")
    for name, expected in manifest["files"].items():
        if name in report.get("release_sources", {}) and report["release_sources"][name] != expected:
            raise RuntimeError(f"the qualified {name} differs from this release")


def replace_file(source, target):
    mode = stat.S_IMODE(target.stat().st_mode)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".lightvae-pool-", delete=False) as stream:
        staged = Path(stream.name)
        stream.write(source.read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    try:
        staged.chmod(mode)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


def require_idle(config):
    if ops.port_is_open(ops._api_port(config)):
        raise RuntimeError("stop new H3 admission and finish active work before changing the shared worker")
    if ops._gpu2_guardian_live(config):
        raise RuntimeError("the existing GPU2 service is still running")
    used = subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-gpu=memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=8)
    memory_mib, utilization = (int(value.strip()) for value in used.split(","))
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"], text=True, timeout=8)
    # The driver's idle reading after the guarded replay is 1 MiB with no PIDs.
    if memory_mib > 1 or utilization != 0 or apps.strip():
        raise RuntimeError("GPU2 has an active device allocation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enable", "rollback", "status"))
    action = parser.parse_args().action
    manifest = ops.read_json(RELEASE / "MANIFEST.json")
    files = manifest["files"]
    for name, expected in files.items():
        if sha(RELEASE / name) != expected:
            raise RuntimeError(f"release digest differs: {name}")
    accepted, original = files["private_pool.py"], files["baseline/private_pool.py"]
    if action == "status":
        observed = sha(POOL)
        print(json.dumps({"pool_sha256": observed, "selected": {
            accepted: RELEASE.name, original: manifest["derived_from"],
        }.get(observed, "unknown")}, indent=2))
        return
    config = ops.load_configuration(ROOT)
    with ops.operations_lock(ROOT, f"lightvae-swiglu-{action}"), CARD_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_idle(config)
        if action == "enable":
            check_acceptance(manifest)
        before = sha(POOL)
        if before not in (accepted, original):
            raise RuntimeError("production pool changed since the baseline was saved")
        source = RELEASE / ("private_pool.py" if action == "enable" else "baseline/private_pool.py")
        if sha(source) != before:
            replace_file(source, POOL)
        after = sha(POOL)
        if after != sha(source):
            raise RuntimeError("production pool readback differs")
        receipt = {"action": action,
                   "selected": RELEASE.name if action == "enable" else manifest["derived_from"],
                   "pool": str(POOL), "before_sha256": before, "after_sha256": after,
                   "time_unix": time.time(), "gpu2_idle_at_change": True}
        (RELEASE / "acceptance").mkdir(exist_ok=True)
        ops.write_json_atomic(RELEASE / "acceptance" / (action + ".json"), receipt)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

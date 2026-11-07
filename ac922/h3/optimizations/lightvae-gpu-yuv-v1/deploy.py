"""Select or roll back the verified LightVAE worker while GPU2 is offline."""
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
    report = ops.read_json(RELEASE / "acceptance/run/receipt.json")
    guard = ops.read_json(RELEASE / "acceptance/guard/guard-result.json")
    proof = report["proof"]
    if (guard["status"] != "PASS" or guard["guard_fault"] is not None
            or report["status"] != "PASS" or report["release"] != RELEASE.name
            or proof["frames"] != 243 or proof["frames_with_different_bytes"] != 0
            or proof["yuv_sha256"] != report["decoded_sha256"]):
        raise RuntimeError("the production same-buffer export check did not pass")
    sources = ops.read_json(RELEASE / "acceptance/guard/source-at-launch.json")["sources"]
    for name in ("private_pool.py", "lightvae_worker.py", "lightvae_fastpath.py"):
        if sources[name] != manifest[name]:
            raise RuntimeError(f"the tested {name} differs from the release")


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
    manifest = ops.read_json(RELEASE / "MANIFEST.json")["files"]
    for name, expected in manifest.items():
        if sha(RELEASE / name) != expected:
            raise RuntimeError(f"release digest differs: {name}")
    accepted, original = manifest["private_pool.py"], manifest["baseline/private_pool.py"]
    if action == "status":
        observed = sha(POOL)
        print(json.dumps({"pool_sha256": observed, "selected": {
            accepted: RELEASE.name, original: "original",
        }.get(observed, "unknown")}, indent=2))
        return
    config = ops.load_configuration(ROOT)
    with ops.operations_lock(ROOT, f"lightvae-fastpath-{action}"), CARD_LOCK.open("a+") as lock:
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
        receipt = {"action": action, "selected": RELEASE.name if action == "enable" else "original",
                   "pool": str(POOL), "before_sha256": before, "after_sha256": after,
                   "time_unix": time.time(), "gpu2_idle_at_change": True}
        ops.write_json_atomic(RELEASE / "acceptance" / (action + ".json"), receipt)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()

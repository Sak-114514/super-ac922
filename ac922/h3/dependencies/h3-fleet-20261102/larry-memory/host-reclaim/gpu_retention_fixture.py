"""Optional parent-run fixture: prove host trim leaves a small CUDA allocation intact.

Run only inside the already-established physical-GPU guard, with that card idle
or assigned to this fixture. This file has not been run by the audit worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

from host_reclaim import collect_and_trim


def process_rss_bytes() -> int:
    page_size = os.sysconf("SC_PAGE_SIZE")
    resident_pages = int(pathlib.Path("/proc/self/statm").read_text().split()[1])
    return resident_pages * page_size


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    if os.environ.get("H3_LARRY_HOST_RECLAIM_GPU_TEST") != "1":
        raise RuntimeError("set H3_LARRY_HOST_RECLAIM_GPU_TEST=1 in the existing GPU guard")
    if not args.gpu_uuid.startswith("GPU-"):
        raise ValueError("a physical GPU UUID is required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must match the guarded physical GPU UUID")
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("fixture requires one GPU visible through the existing guard")
    device = torch.device("cuda:0")
    prop = torch.cuda.get_device_properties(device)
    visible_uuid = str(getattr(prop, "uuid", ""))
    if visible_uuid and visible_uuid != args.gpu_uuid:
        raise RuntimeError(f"visible UUID {visible_uuid} differs from {args.gpu_uuid}")
    if tuple(torch.cuda.get_device_capability(device)) != (7, 0):
        raise RuntimeError("fixture requires V100 SM70")

    control = pathlib.Path("/home/debian/research/h3-fleet-20261102/control")
    sys.path.insert(0, str(control))
    from ddr_available import available_mib

    payload = torch.arange(1 << 20, dtype=torch.float32, device=device)
    torch.cuda.synchronize(device)
    expected = hashlib.sha256(payload.cpu().numpy().tobytes()).hexdigest()
    before_allocated = torch.cuda.memory_allocated(device)
    before_reserved = torch.cuda.memory_reserved(device)
    before_ddr = available_mib()
    before_rss = process_rss_bytes()
    scratch = bytearray(128 << 20)
    for offset in range(0, len(scratch), 4096):
        scratch[offset] = offset // 4096 & 255
    del scratch
    after_scratch_free_rss = process_rss_bytes()
    outcome = collect_and_trim()
    torch.cuda.synchronize(device)
    after_allocated = torch.cuda.memory_allocated(device)
    after_reserved = torch.cuda.memory_reserved(device)
    after_ddr = available_mib()
    after_rss = process_rss_bytes()
    actual = hashlib.sha256(payload.cpu().numpy().tobytes()).hexdigest()
    result = {
        "physical_gpu_uuid": args.gpu_uuid,
        "compute_capability": [7, 0],
        "host_reclaim": outcome,
        "cuda_allocated_before_after": [before_allocated, after_allocated],
        "cuda_reserved_before_after": [before_reserved, after_reserved],
        "cuda_payload_sha256_before_after": [expected, actual],
        "physical_ddr_available_mib_before_after": [before_ddr, after_ddr],
        "process_rss_bytes_before_after_scratch_free_after_trim": [
            before_rss, after_scratch_free_rss, after_rss
        ],
        "gpu_allocation_unchanged": before_allocated == after_allocated,
        "gpu_reservation_unchanged": before_reserved == after_reserved,
        "gpu_payload_unchanged": expected == actual,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if (result["gpu_allocation_unchanged"]
                 and result["gpu_reservation_unchanged"]
                 and result["gpu_payload_unchanged"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())

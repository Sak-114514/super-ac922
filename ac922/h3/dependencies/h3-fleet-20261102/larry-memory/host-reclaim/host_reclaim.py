"""Return this process's unused Python/glibc heap pages to the host kernel.

This helper has no Torch/CUDA imports and never calls device or model APIs.
It does not release live tensors, module weights, or file-backed model mappings.
"""
from __future__ import annotations


def collect_and_trim() -> dict[str, int | bool]:
    """Collect unreachable Python cycles, then ask glibc to trim free heap pages.

    `malloc_trim_returned_pages` is the glibc success flag, not a byte count.
    On non-glibc systems the collector still runs and `supported` is false.
    """
    import ctypes
    import gc

    collected = gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = libc.malloc_trim
    except (OSError, AttributeError):
        return {
            "collected_objects": collected,
            "malloc_trim_supported": False,
            "malloc_trim_returned_pages": False,
        }
    trim.argtypes = (ctypes.c_size_t,)
    trim.restype = ctypes.c_int
    return {
        "collected_objects": collected,
        "malloc_trim_supported": True,
        "malloc_trim_returned_pages": bool(trim(0)),
    }

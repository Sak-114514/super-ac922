#!/usr/bin/env python3
"""Private CPU-only compile/link for the dynamic H3 AudioVAE serve probe."""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/debian/research/h3-service/native/audio")
SRC = ROOT / "h3_audio_vae_probe_serve_dynamic.cpp"
OUT = ROOT / "build/h3-audio-vae-serve-dynamic"
BINARY = OUT / "h3-audio-vae-serve-dynamic"
OBJECT = OUT / "h3_audio_vae_probe_serve_dynamic.o"
FROZEN_SRC = Path("/home/user1/ac922-h3-clipproj-d-20261025/sources/encoder-v3")
LIB = Path("/home/user1/ac922-h3-clipproj-d-20261025/build/encoder-v3/libstable-diffusion.a")
IDENTITY = Path("/home/user1/ac922-h3-performance-round2-20261025/build/B-v1/identity.json")
OLD_LIB = "/home/user1/ac922-h3-performance-round2-20261025/build/B-v1/libstable-diffusion.a"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(argv: list[str]) -> None:
    print(json.dumps({"command": argv}), flush=True)
    subprocess.run(argv, check=True)


def main() -> int:
    for path in (SRC, FROZEN_SRC, LIB, IDENTITY):
        if not path.exists():
            raise SystemExit(f"missing build input: {path}")
    if BINARY.exists() or OBJECT.exists():
        raise SystemExit(f"refusing to overwrite existing private build output: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    identity = json.loads(IDENTITY.read_text())
    frozen_identity_source = identity["source_path"]
    compile_argv = list(identity["compile_argv"]["stable-diffusion.cpp"])
    compile_argv = [
        item.replace(frozen_identity_source, str(FROZEN_SRC))
        if isinstance(item, str) else item
        for item in compile_argv
    ]
    compile_argv[compile_argv.index("-o") + 1] = str(OBJECT)
    compile_argv[-1] = str(SRC)
    if not any(str(FROZEN_SRC) in item for item in compile_argv if isinstance(item, str)):
        raise SystemExit("compile argv does not reference frozen encoder-v3 sources")

    link_argv = [
        str(OBJECT) if item.endswith("/examples/cli/CMakeFiles/sd-cli.dir/main.cpp.o") else item
        for item in identity["link_argv"]
    ]
    if OLD_LIB not in link_argv:
        raise SystemExit("frozen link identity lacks expected B-v1 archive")
    link_argv = [str(LIB) if item == OLD_LIB else item for item in link_argv]
    link_argv[link_argv.index("-o") + 1] = str(BINARY)
    if str(OBJECT) not in link_argv:
        raise SystemExit("private audio probe object absent from link command")

    library_before = sha(LIB)
    run(compile_argv)
    run(link_argv)
    library_after = sha(LIB)
    if library_before != library_after:
        raise SystemExit("shared encoder-v3 archive unexpectedly changed")
    manifest = {
        "status": "BUILD_PASS",
        "scope": "CPU compile/link only; no audio model, GPU, or service launched",
        "source": str(SRC),
        "source_sha256": sha(SRC),
        "frozen_sources": str(FROZEN_SRC),
        "frozen_identity_source_path": frozen_identity_source,
        "build_identity": str(IDENTITY),
        "build_identity_sha256": sha(IDENTITY),
        "linked_library": str(LIB),
        "linked_library_sha256_before": library_before,
        "linked_library_sha256_after": library_after,
        "binary": str(BINARY),
        "binary_sha256": sha(BINARY),
        "compile_argv": compile_argv,
        "link_argv": link_argv,
        "gpu_test": "not run",
    }
    identity_out = OUT / "identity.json"
    identity_out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"H3_AUDIO_VAE_DYNAMIC_BUILD_PASS binary={BINARY} sha256={manifest['binary_sha256']}", flush=True)
    print(f"BUILD_IDENTITY={identity_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

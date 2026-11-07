"""Materialize independent SM70 source arms from the pinned fixed-Q release."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
PATCHES = HERE / "patches"
PREPARED = HERE / "prepared"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_receipt(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_receipt(path, receipt):
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def materialize(arms):
    identity = read_receipt(HERE / "baseline.json")
    base = HERE / "base/sources"
    for name, expected in identity["files"].items():
        if sha256(base / name) != expected:
            raise ValueError(f"fixed-Q baseline source changed: {name}")

    arms = sorted(arms)
    if len(set(arms)) != len(arms):
        raise ValueError("duplicate candidate arm")
    slug = "+".join(arms) if arms else "baseline"
    destination = PREPARED / slug
    if destination.exists():
        raise FileExistsError(destination)
    PREPARED.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=PREPARED) as temporary:
        staged = Path(temporary)
        sources = staged / "sources"
        sources.mkdir()
        for name in identity["files"]:
            shutil.copyfile(base / name, sources / name)
        patch_hashes = {}
        for arm in arms:
            patch = PATCHES / f"{arm}.patch"
            patch_hashes[arm] = sha256(patch)
            for options in (["--check"], []):
                subprocess.run(
                    ["git", "apply", *options, str(patch)],
                    cwd=staged, check=True, capture_output=True, text=True,
                )
        final_sources = {name: sha256(sources / name) for name in identity["files"]}
        if final_sources["api_forward_q_only.cu"] != identity["files"]["api_forward_q_only.cu"]:
            raise ValueError("candidate changed the CUDA entry, which is out of scope")
        module_key = hashlib.sha256(
            json.dumps([arms, final_sources], sort_keys=True).encode()
        ).hexdigest()[:16]
        write_receipt(staged / "PREPARED.json", {
            "status": "SOURCE_ONLY",
            "arms": arms,
            "base_binary_sha256": identity["binary_sha256"],
            "base_sources": identity["files"],
            "patches": patch_hashes,
            "sources": final_sources,
            "module": f"_h3_sm70_core_{module_key}",
        })
        staged.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = sorted(path.stem for path in PATCHES.glob("*.patch"))
    parser.add_argument("--arm", action="append", default=[], choices=choices,
                        help="repeat to combine independent patches; omit for the fixed-Q baseline")
    args = parser.parse_args()
    try:
        print(materialize(args.arm))
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.strip())


if __name__ == "__main__":
    main()

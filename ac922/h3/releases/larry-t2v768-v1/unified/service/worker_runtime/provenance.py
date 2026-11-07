"""Source and asset identity helpers for guarded resident adoption."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .contracts import ContractError, read_json_object, sha256_file


TRIAL_RELEASE = "larry-t2v544-20261103"
TRIAL_SOURCE_HASHES = {
    "larry_t2v544_input_contract.py": "785f08f94d295f4b679bafbca3ff281577220ac3756778f792c4df41fe4bada9",
    "larry_t2v544_resident_daemon.py": "73b58334e9d1045f6238bbb1d3ae0f19aff80af3502ca97720841d2c47cede52",
    "larry_t2v544_sampler_launcher.py": "c3f610991b23d659d089b2a53302c3c735a3fd5c5adc8992f511a6795a50baf4",
    "larry_t2v544_resident_sampler.py": "f3d7b482720f15be5694fd3c4888fb3daa45e68ee92bb8c5940724f8f4ca767b",
    "t2v_input_sequence.py": "bde0dffea18ce0a80e7e5d981b1a81ac19465b3045784f90fa9504c5227d030e",
}

OLDROOT_PINNED_FILES = (
    "candidate/fleet_bringup_load_watcher.py",
    "candidate/fold_fa1_support.py",
    "candidate/h3_attention_query_cache.py",
    "candidate/h3_fold_fa1_ab_runtime.py",
    "candidate/h3_fourstep_resident_sampler_gate.py",
    "candidate/h3_fourstep_sampler_bridge_gate.py",
    "candidate/h3_fourstep_schedule_gate.py",
    "candidate/h3_i2v_input_sequence.py",
    "candidate/h3_i2v_input_sequence_author.py",
    "candidate/lora_fold_core.py",
    "candidate/qcache_integration.py",
    "candidate/qcache_memory.py",
    "folding.py",
    "author_contract.py",
    "runtime_larry.py",
    "evidence/AUTHOR_SCHEDULE_FROZEN.json",
)


def source_tree_sha256(service_root: Path) -> str:
    """Hash runtime sources using the ops launch-receipt path convention."""
    root = Path(service_root).resolve()
    worker_root = root / "service" / "worker_runtime"
    files = sorted(worker_root.rglob("*.py"), key=lambda path: path.relative_to(root).as_posix())
    if not files:
        raise ContractError(f"no worker runtime sources found below {worker_root}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def verify_runtime_source_version(service_root: Path, expected: str | None) -> str:
    actual = source_tree_sha256(service_root)
    if expected and expected != actual:
        raise ContractError(f"worker runtime source version mismatch: expected {expected}, got {actual}")
    return actual


def verify_accepted_sources(service_root: Path, old_root: Path) -> dict[str, dict[str, str]]:
    """Require the exact accepted T2V fork and Ref2VA/Larry source pins."""
    service_root = Path(service_root).resolve()
    trial_root = service_root / "trials" / TRIAL_RELEASE / "runtime" / "candidate"
    actual: dict[str, dict[str, str]] = {}
    for name, expected_sha in TRIAL_SOURCE_HASHES.items():
        path = trial_root / name
        if not path.is_file():
            raise FileNotFoundError(f"accepted T2V runtime source is missing: {path}")
        got = sha256_file(path)
        if got != expected_sha:
            raise ContractError(f"accepted T2V runtime source hash changed: {path}")
        actual[str(path)] = {"sha256": got, "source": "trial/larry-t2v544-20261103"}

    release_manifest = service_root / "releases" / "larry-ref768-v1" / "RELEASE.json"
    manifest = read_json_object(release_manifest)
    expected_by_path = {
        row["release_path"]: str(row["sha256"])
        for row in manifest.get("source_files", [])
        if isinstance(row, dict) and row.get("release_path") and row.get("sha256")
    }
    old_candidate = Path(old_root).resolve() / "larry-native" / "candidate"
    old_native = old_candidate.parent
    for relative in OLDROOT_PINNED_FILES:
        if relative.startswith("candidate/"):
            path = old_candidate / relative.removeprefix("candidate/")
        elif relative == "evidence/AUTHOR_SCHEDULE_FROZEN.json":
            path = old_native / "AUTHOR_SCHEDULE_FROZEN.json"
        else:
            path = old_native / relative
        expected_sha = expected_by_path.get(relative)
        if not expected_sha:
            raise ContractError(f"accepted release manifest has no source pin for {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"accepted old-root runtime source is missing: {path}")
        got = sha256_file(path)
        if got != expected_sha:
            raise ContractError(f"accepted old-root runtime source hash changed: {path}")
        actual[str(path)] = {"sha256": got, "source": "release/larry-ref768-v1"}
    return actual


def _receipt_rows(path: Path) -> list[dict[str, Any]]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    def visit(item: Any, key_hint: str = "") -> None:
        if isinstance(item, dict):
            row = dict(item)
            if key_hint and not any(name in row for name in ("path", "resolved", "realpath", "filename", "name")):
                row["name"] = key_hint
            if any(name in row for name in ("path", "resolved", "realpath", "filename", "name")):
                rows.append(row)
            for key, child in item.items():
                if isinstance(child, (dict, list)):
                    visit(child, str(key))
        elif isinstance(item, list):
            for child in item:
                visit(child, key_hint)

    visit(value)
    if not rows:
        raise ContractError(f"asset receipt has no identifiable asset rows: {path}")
    return rows


def verify_asset_receipts(profile: dict[str, Any], receipt_paths: Iterable[Path]) -> dict[str, Any]:
    """Bind the loaded Q4 and Larry files to persisted startup receipts.

    Multiple receipts are supported for FL2VA because its Q4 base and Larry
    adapter are inventoried by separate approved producers. Receipts are read
    only and are never combined or rewritten.
    """
    rows: list[dict[str, Any]] = []
    resolved_receipts: list[Path] = []
    for raw in receipt_paths:
        path = Path(raw).resolve(strict=True)
        resolved_receipts.append(path)
        rows.extend(_receipt_rows(path))
    if not rows:
        raise ContractError("at least one persisted asset receipt is required")

    verified: dict[str, Any] = {"receipt_paths": [str(path) for path in resolved_receipts]}
    for slot, asset_key in (("base", "base"), ("adapter", "lora")):
        asset = profile[asset_key]
        path = Path(asset["path"]).resolve(strict=True)
        expected_sha = str(asset["sha256"])
        row = None
        for candidate in rows:
            raw_path = candidate.get("resolved", candidate.get("realpath", candidate.get("path")))
            names = [candidate.get("filename"), candidate.get("name"), raw_path]
            if any(name and Path(str(name)).name == path.name for name in names):
                if raw_path:
                    try:
                        resolved_candidate = Path(str(raw_path))
                        if resolved_candidate.is_absolute() and resolved_candidate.resolve() != path:
                            continue
                    except OSError:
                        continue
                row = candidate
                break
        if row is None:
            raise ContractError(f"persisted asset receipt has no row for {slot}: {path}")
        receipt_sha = row.get("sha256", row.get("sha", row.get("file_sha256")))
        if str(receipt_sha or "") != expected_sha:
            raise ContractError(f"persisted {slot} receipt SHA differs from selected profile")
        stat = path.stat()
        expected_bytes = row.get("bytes", row.get("size"))
        if expected_bytes is not None and int(expected_bytes) != stat.st_size:
            raise ContractError(f"persisted {slot} receipt size differs from the current file")
        expected_inode = row.get("inode")
        if expected_inode is not None and int(expected_inode) != stat.st_ino:
            raise ContractError(f"persisted {slot} receipt inode differs from the current file")
        verified[slot] = {
            "path": str(path), "bytes": stat.st_size, "inode": stat.st_ino,
            "sha256": expected_sha,
        }
    return verified


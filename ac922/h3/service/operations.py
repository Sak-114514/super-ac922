#!/usr/bin/env python3
"""One-click, ownership-aware lifecycle operations for the unified H3 service.

This module only manages actors declared by ``config/workers.json``. It adopts
the two existing Ref544 workers and the shared GPU2 guardian, upgrades the
existing GPU1 T2V worker in place after a clean drain, and starts new actors
serially behind the existing per-card/global fleet guard.

``plan`` (or ``start --plan``) is deliberately CPU-only. It reads the service
catalog but never probes hardware, contacts a socket, creates a file, or starts
a process.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Iterator
from urllib.error import URLError
from urllib.request import Request, urlopen


SERVICE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEGACY_ROOT = Path("/home/debian/research/h3-fleet-20261102")
DEFAULT_PYTHON = Path("/home/user1/ac922-video-a14b-research-20261024/venv/bin/python")
DEFAULT_CARD_GUARD_LOCK_DIR = Path("/home/debian/research/prod-launch-phase2-20261101/locks")
EXPECTED_GENERATOR_GPUS = {0, 1, 3, 4, 5}
ADOPT_DEPLOYMENTS = {"adopt_existing_ref544"}
UPGRADE_DEPLOYMENTS = {"upgrade_existing_t2v"}
MANAGED_DEPLOYMENTS = {"managed"}
LEGACY_REF544_SOCKET = "/dev/shm/h3-trial-larry-ref544-gpu{gpu}.sock"
LEGACY_T2V544_SOCKET = "/dev/shm/h3-trial-larry-t2v544-gpu1.sock"
API_SERVICE_ID = "h3-unified-api"
MAX_REPLY_BYTES = 1 << 20
RESIDENT_CONDITIONING_NAMES = frozenset({
    "conditioning-encoder-resident-v1",
    "conditioning-python-resident-v1",
})


class OperationsError(RuntimeError):
    """An unsafe or incomplete lifecycle transition was refused."""


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True,
                  allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_version(runtime_root: Path) -> str:
    """Match worker_runtime's loaded-source digest contract exactly."""
    package = Path(runtime_root) / "service" / "worker_runtime"
    files = sorted(path for path in package.rglob("*.py") if path.is_file())
    if not files:
        raise FileNotFoundError(f"worker runtime source tree is empty: {package}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(runtime_root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def load_configuration(root: Path, legacy_root: Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    service = read_json(root / "config" / "service.json")
    workers = read_json(root / "config" / "workers.json")
    assets = read_json(root / "config" / "assets.json")
    profiles: dict[str, Any] = {}
    for path in sorted((root / "config" / "profiles").glob("*.json")):
        profile = read_json(path)
        profile_id = profile.get("id")
        if not isinstance(profile_id, str) or profile_id in profiles:
            raise ValueError(f"invalid or duplicate profile id in {path}")
        profiles[profile_id] = profile

    generators = workers.get("generators")
    if not isinstance(generators, list):
        raise ValueError("workers.json must contain a generators array")
    ids: set[str] = set()
    gpus: set[int] = set()
    for row in generators:
        if not isinstance(row, dict):
            raise ValueError("every generator row must be a JSON object")
        worker_id = row.get("id")
        gpu = row.get("gpu")
        profiles_for_worker = row.get("profiles")
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("every generator needs an id")
        if type(gpu) is not int or gpu < 0:
            raise ValueError(f"generator {worker_id} needs a nonnegative GPU index")
        if not isinstance(profiles_for_worker, list) or not profiles_for_worker:
            raise ValueError(f"generator {worker_id} needs a nonempty profiles array")
        if worker_id in ids or gpu in gpus:
            raise ValueError("generator ids and GPU assignments must be unique")
        ids.add(worker_id)
        gpus.add(gpu)
        for profile_id in profiles_for_worker:
            if profile_id not in profiles:
                raise ValueError(f"generator {worker_id} references unknown profile {profile_id!r}")
        if row.get("default_profile") not in profiles_for_worker:
            raise ValueError(f"generator {worker_id} default_profile must be in profiles")
        for key in ("uuid", "socket", "spool", "deployment"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"generator {worker_id} needs {key}")
        deployment = row["deployment"]
        if deployment not in ADOPT_DEPLOYMENTS | UPGRADE_DEPLOYMENTS | MANAGED_DEPLOYMENTS:
            raise ValueError(f"generator {worker_id} has unsupported deployment {deployment!r}")
        if deployment in ADOPT_DEPLOYMENTS and gpu not in (0, 3):
            raise ValueError("only GPU0/GPU3 may use the existing Ref544 adoption lane")
        if deployment in UPGRADE_DEPLOYMENTS and gpu != 1:
            raise ValueError("only GPU1 may use the existing T2V worker upgrade lane")
        if deployment in MANAGED_DEPLOYMENTS and gpu not in (0, 3, 4, 5):
            raise ValueError("managed Ref2VA actors are restricted to GPU0/GPU3/GPU4/GPU5")
    if gpus != EXPECTED_GENERATOR_GPUS:
        raise ValueError(f"generators must declare exactly GPUs {sorted(EXPECTED_GENERATOR_GPUS)}")

    shared = workers.get("shared")
    if not isinstance(shared, dict) or shared.get("gpu") != 2:
        raise ValueError("workers.json must preserve the existing shared GPU2 services")
    # Preserve server-facing absolute paths when planning from macOS; resolving
    # a not-yet-mounted /home path there rewrites it under /System/Volumes/Data.
    old_root = Path(legacy_root or service.get("legacy_runtime_root", DEFAULT_LEGACY_ROOT)).expanduser()
    return {"root": root, "legacy_root": old_root, "service": service,
            "workers": workers, "assets": assets, "profiles": profiles}


def normalized_profiles(row: dict[str, Any]) -> list[str]:
    return list(row["profiles"])


def profile_assets(profile_id: str, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profile = config["profiles"][profile_id]
    assets: dict[str, dict[str, Any]] = {}
    for role, asset_id in profile.get("assets", {}).items():
        if asset_id is None:
            continue
        asset = config["assets"].get(asset_id)
        if not isinstance(asset, dict) or not asset.get("path") or not asset.get("sha256"):
            raise ValueError(f"profile {profile_id} asset {role} is incomplete")
        assets[role] = asset
    if "base" not in assets or "lora" not in assets:
        raise ValueError(f"profile {profile_id} must declare base and Larry assets")
    return assets


def bootstrap_spec(config: dict[str, Any], recipe: dict[str, Any]) -> tuple[Path, str]:
    """Resolve the existing source-bound load-only bootstrap for this family."""
    configured = config["workers"].get("bootstrap_bundles", {})
    entry = configured.get(recipe["base_family"]) if isinstance(configured, dict) else None
    if isinstance(entry, str):
        path, profile_id = Path(entry), None
    elif isinstance(entry, dict):
        path = Path(entry.get("path", entry.get("bundle", "")))
        profile_id = entry.get("profile")
    else:
        defaults = {
            "ref2va": ("data/jobs/ref544-cats-001/bundle", "larry-ref544"),
            "fl2va": ("data/jobs/t2v544-kobe-001/bundle", "larry-t2v544"),
        }
        relative, profile_id = defaults[recipe["base_family"]]
        path = config["root"] / relative
    if not profile_id:
        profile_id = "larry-ref544" if recipe["base_family"] == "ref2va" else "larry-t2v544"
    if profile_id not in recipe["profiles"]:
        raise ValueError(f"bootstrap profile {profile_id!r} is not supported by this worker")
    return path, str(profile_id)


def validate_bootstrap_bundle(config: dict[str, Any], recipe: dict[str, Any]) -> dict[str, Any]:
    bundle, profile_id = bootstrap_spec(config, recipe)
    bundle = bundle.resolve(strict=True)
    manifest_path = bundle / "sampler-manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("profile_id") != profile_id:
        raise ValueError("load-only bootstrap manifest profile differs from its configured profile")
    expected_assets = profile_assets(profile_id, config)
    base_record = manifest.get("base_model") if isinstance(manifest.get("base_model"), dict) else {}
    lora_record = manifest.get("lora") if isinstance(manifest.get("lora"), dict) else {}
    actual_family = str(base_record.get("branch") or expected_assets["base"].get("family", "")).lower()
    if (actual_family != recipe["base_family"]
            or base_record.get("sha256") != recipe["base_sha256"]
            or lora_record.get("sha256") != recipe["lora_sha256"]):
        raise ValueError("load-only bootstrap manifest base/Larry identity differs from this worker")
    for relative in ("context.bin", "text_tags.bin", "ref-latents.json",
                     "refiner/refined_context.f32", "refiner/manifest.json"):
        if not (bundle / relative).is_file():
            raise FileNotFoundError(f"load-only bootstrap is incomplete: {bundle / relative}")
    refiner_manifest = bundle / "refiner" / "manifest.json"
    bound_refiner = manifest.get("refiner_manifest_sha256")
    if bound_refiner and bound_refiner != sha256_file(refiner_manifest):
        raise ValueError("load-only bootstrap refiner manifest hash is not bound by its sampler manifest")
    return {"path": str(bundle), "profile": profile_id,
            "sampler_manifest": str(manifest_path),
            "sampler_manifest_sha256": sha256_file(manifest_path),
            "refiner_manifest_sha256": sha256_file(refiner_manifest),
            "use": "load-only; never enqueued or sampled by operations"}


def worker_recipe(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    profile_ids = normalized_profiles(row)
    expected: dict[str, Any] | None = None
    for profile_id in profile_ids:
        profile = config["profiles"][profile_id]
        selected = profile_assets(profile_id, config)
        family = str(selected["base"].get("family", "")).lower()
        if family not in ("ref2va", "fl2va"):
            raise ValueError(f"profile {profile_id} has unsupported base family {family!r}")
        recipe = {"profile": profile_id, "base_family": family,
                  "base_path": selected["base"]["path"],
                  "base_sha256": selected["base"]["sha256"],
                  "lora_path": selected["lora"]["path"],
                  "lora_sha256": selected["lora"]["sha256"],
                  "lora_strength": profile["defaults"].get("lora_strength"),
                  "video_shift": profile["defaults"].get("video_shift"),
                  "audio_shift": profile["defaults"].get("audio_shift"),
                  "scheduler": profile.get("sampling", {}).get("scheduler")}
        if expected is None:
            expected = recipe
        else:
            for key in ("base_family", "base_sha256", "lora_sha256", "lora_strength",
                        "video_shift", "audio_shift", "scheduler"):
                if recipe[key] != expected[key]:
                    raise ValueError(f"worker {row['id']} profiles are not a single compatible Larry actor ({key})")
    assert expected is not None
    return {**expected, "profiles": profile_ids,
            "source_version": source_version(config["root"])}


def worker_config_digest(row: dict[str, Any], recipe: dict[str, Any],
                         config: dict[str, Any] | None = None) -> str:
    relevant = {key: row.get(key) for key in
                ("id", "gpu", "uuid", "profiles", "default_profile", "socket", "spool",
                 "deployment", "chunk_tokens", "numa_node", "asset_receipt", "receipt_family")}
    relevant["recipe"] = {key: recipe[key] for key in
                           ("base_family", "base_sha256", "lora_sha256", "lora_strength",
                            "video_shift", "audio_shift", "scheduler", "profiles", "source_version")}
    if config is not None:
        relevant["receipt_paths"] = [str(path) for path in
                                      receipt_paths(row, config, recipe["base_family"])]
    body = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def receipt_paths(row: dict[str, Any], config: dict[str, Any], family: str) -> list[Path]:
    mapping = config["workers"].get("receipts", config["workers"].get("asset_receipts", {}))
    selected: Any = mapping.get(family) if isinstance(mapping, dict) else None
    if selected is None:
        selected = row.get("asset_receipt")
    if selected is None and row.get("receipt_family") == family:
        selected = row.get("receipt_paths")
    if selected is None:
        selected = row.get("asset_receipts")
        if isinstance(selected, dict):
            selected = selected.get(family)
    if isinstance(selected, dict):
        selected = selected.get("paths", selected.get("path", selected.get("files")))
    if selected is None:
        raise ValueError(f"workers.json has no configured {family} asset receipts")
    if isinstance(selected, (str, Path)):
        selected = [selected]
    if not isinstance(selected, list) or not selected:
        raise ValueError(f"configured {family} asset receipts must be a nonempty path list")
    return [Path(item) for item in selected]


def _walk_asset_records(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        if any(key in value for key in ("path", "resolved", "filename", "header_inspection")):
            yield value
        for child in value.values():
            yield from _walk_asset_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_asset_records(child)


def _record_names_and_shas(record: dict[str, Any]) -> tuple[set[str], set[str]]:
    names: set[str] = set()
    shas: set[str] = set()
    for key in ("path", "resolved", "filename"):
        value = record.get(key)
        if isinstance(value, str) and value:
            names.add(value)
            names.add(Path(value).name)
    header = record.get("header_inspection")
    if isinstance(header, dict) and isinstance(header.get("filename"), str):
        names.add(header["filename"])
    for key in ("sha256", "publisher_sha256"):
        value = record.get(key)
        if isinstance(value, str):
            shas.add(value)
    if isinstance(header, dict) and isinstance(header.get("sha256"), str):
        shas.add(header["sha256"])
    return names, shas


def validate_asset_receipts(row: dict[str, Any], config: dict[str, Any],
                            recipe: dict[str, Any], *,
                            check_live_files: bool = True) -> list[Path]:
    mapping = config["workers"].get("receipts", config["workers"].get("asset_receipts", {}))
    declaration = mapping.get(recipe["base_family"]) if isinstance(mapping, dict) else None
    if isinstance(declaration, dict):
        if declaration.get("base_sha256") not in (None, recipe["base_sha256"]):
            raise ValueError(f"configured {recipe['base_family']} receipt base SHA differs from config/assets.json")
        if declaration.get("lora_sha256") not in (None, recipe["lora_sha256"]):
            raise ValueError(f"configured {recipe['base_family']} receipt Larry SHA differs from config/assets.json")
    paths = receipt_paths(row, config, recipe["base_family"])
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"asset receipt is missing: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
        records.extend(_walk_asset_records(value))
    expected_assets: dict[str, dict[str, Any]] = {}
    for profile_id in recipe["profiles"]:
        selected = profile_assets(profile_id, config)
        expected_assets.update({role: selected[role] for role in ("base", "lora")})
    for role, asset in expected_assets.items():
        expected_path = str(asset["path"])
        expected_name = Path(expected_path).name
        expected_sha = str(asset["sha256"])
        matched_record: dict[str, Any] | None = None
        for record in records:
            names, shas = _record_names_and_shas(record)
            path_match = expected_path in names or expected_name in names
            if path_match and expected_sha in shas:
                record_bytes = record.get("bytes")
                header = record.get("header_inspection")
                if record_bytes is None and isinstance(header, dict):
                    record_bytes = header.get("bytes")
                expected_bytes = asset.get("bytes")
                if (expected_bytes is not None and record_bytes is not None
                        and int(record_bytes) != int(expected_bytes)):
                    continue
                matched_record = record
                break
        if matched_record is None:
            raise ValueError(f"{recipe['base_family']} receipt set does not bind {role} SHA/path from config/assets.json")
        if check_live_files:
            current_path = Path(expected_path).resolve(strict=True)
            stat = current_path.stat()
            record_bytes = matched_record.get("bytes")
            header = matched_record.get("header_inspection")
            if record_bytes is None and isinstance(header, dict):
                record_bytes = header.get("bytes")
            expected_bytes = asset.get("bytes", record_bytes)
            if expected_bytes is not None and stat.st_size != int(expected_bytes):
                raise ValueError(f"live {role} size differs from its configured receipt")
            expected_inode = matched_record.get("inode")
            if expected_inode is not None and stat.st_ino != int(expected_inode):
                raise ValueError(f"live {role} inode differs from its configured receipt")
    return paths


def rpc(path: Path, message: dict[str, Any], timeout: float = 3.0) -> dict[str, Any]:
    """Send one JSON-line control message and read a bounded JSON reply."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        connection.sendall((json.dumps(message, separators=(",", ":")) + "\n").encode())
        data = bytearray()
        while b"\n" not in data and len(data) < MAX_REPLY_BYTES:
            part = connection.recv(16384)
            if not part:
                break
            data.extend(part)
    if not data:
        raise EOFError(f"empty reply from control socket {path}")
    try:
        reply = json.loads(bytes(data).split(b"\n", 1)[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON reply from control socket {path}") from exc
    if not isinstance(reply, dict):
        raise ValueError(f"control reply from {path} is not an object")
    return reply


def stats_from_reply(reply: dict[str, Any]) -> dict[str, Any]:
    value = reply.get("stats") if isinstance(reply.get("stats"), dict) else reply
    if reply.get("ok") is False or value.get("ok") is False:
        raise OperationsError(str(reply.get("error") or value.get("error") or "worker rejected stats"))
    return value


def _source_identity(stats: dict[str, Any]) -> dict[str, Any]:
    identity = stats.get("profile_identity")
    return identity if isinstance(identity, dict) else {}


def _asset_hashes(stats: dict[str, Any]) -> tuple[str | None, str | None]:
    identity = _source_identity(stats)
    receipt = (identity.get("asset_receipt_verified") or identity.get("asset_receipt")
               or stats.get("asset_receipt_verified") or stats.get("asset_receipt"))
    if not isinstance(receipt, dict):
        receipt = {}
    base = receipt.get("base") if isinstance(receipt.get("base"), dict) else {}
    adapter = receipt.get("adapter") if isinstance(receipt.get("adapter"), dict) else {}
    base_sha = (stats.get("loaded_base_sha256") or stats.get("base_sha256")
                or stats.get("base_sha") or base.get("sha256")
                or identity.get("loaded_base_sha256") or identity.get("base_sha256"))
    adapter_sha = (stats.get("loaded_adapter_sha256") or stats.get("adapter_sha256")
                   or stats.get("larry_sha256")
                   or adapter.get("sha256") or identity.get("adapter_sha256")
                   or identity.get("loaded_adapter_sha256") or identity.get("larry_sha256"))
    return (str(base_sha) if base_sha else None,
            str(adapter_sha) if adapter_sha else None)


def _reported_uuid(stats: dict[str, Any]) -> str | None:
    identity = _source_identity(stats)
    value = stats.get("gpu_uuid") or stats.get("uuid") or identity.get("gpu_uuid")
    return str(value) if value else None


def _reported_source_version(stats: dict[str, Any]) -> str | None:
    identity = _source_identity(stats)
    value = (stats.get("source_version") or stats.get("loaded_source_sha256")
             or identity.get("source_version") or identity.get("source_sha256"))
    return str(value) if value else None


def worker_health(row: dict[str, Any], config: dict[str, Any],
                  observed_device: dict[str, Any] | None = None) -> dict[str, Any]:
    socket_path = Path(row["socket"])
    if not socket_path.is_socket():
        return {"state": "offline", "socket": str(socket_path)}
    try:
        reply = rpc(socket_path, {"v": 1, "op": "stats"})
        stats = stats_from_reply(reply)
    except Exception as exc:
        return {"state": "unhealthy", "socket": str(socket_path), "reason": str(exc)}

    recipe = worker_recipe(row, config)
    gpu = stats.get("gpu")
    loaded = stats.get("loaded") is True
    stage = stats.get("stage", stats.get("state", "unknown"))
    profile = stats.get("profile") or stats.get("active_profile")
    reported_profiles = (stats.get("capability_profiles") or stats.get("allowed_profiles")
                         or stats.get("profiles"))
    if isinstance(reported_profiles, str):
        reported_profiles = [reported_profiles]
    if not isinstance(reported_profiles, list):
        reported_profiles = [profile] if profile else []
    busy = stats.get("busy_task_id", stats.get("current_job"))
    expected_base = recipe["base_sha256"]
    expected_adapter = recipe["lora_sha256"]
    base_sha, adapter_sha = _asset_hashes(stats)
    observed_uuid = _reported_uuid(stats)
    expected_uuid = str(row["uuid"])
    problems: list[str] = []
    if type(gpu) is not int or gpu != int(row["gpu"]):
        problems.append("reported GPU differs from configured slot")
    if observed_uuid != expected_uuid:
        problems.append("loaded GPU UUID differs from configured UUID")
    if observed_device is not None and observed_device.get("uuid") != expected_uuid:
        problems.append("nvidia-smi UUID differs from configured UUID")
    if not loaded or stage not in ("ready", "sampling", "busy"):
        problems.append(f"worker is not loaded and ready (loaded={loaded}, stage={stage})")
    if base_sha != expected_base or adapter_sha != expected_adapter:
        problems.append("loaded base/Larry receipt differs from the selected profile family")
    reported_family = (stats.get("base_family") or stats.get("loaded_base_family")
                       or _source_identity(stats).get("base_family")
                       or _source_identity(stats).get("loaded_base_family"))
    if reported_family and str(reported_family).lower() != recipe["base_family"]:
        problems.append("loaded base family differs from the selected profile family")
    if row["deployment"] in ADOPT_DEPLOYMENTS:
        if profile != "larry-ref544":
            problems.append("legacy GPU0/GPU3 must remain on its loaded Ref544 profile")
        # The old Ref544 daemon exposes a single loaded recipe. Its accepted
        # route is 124 frames (about five seconds); do not claim Ref768 support.
        actual_profiles = ["larry-ref544"]
    elif reported_profiles:
        actual_profiles = [p for p in reported_profiles if p in normalized_profiles(row)]
        if set(actual_profiles) != set(normalized_profiles(row)):
            problems.append("loaded actor capability profiles differ from the configured set")
    else:
        actual_profiles = []
        problems.append("worker did not report its loaded profile capabilities")

    reports_generic_source = ("source_version" in stats or "loaded_source_sha256" in stats)
    if row["deployment"] not in ADOPT_DEPLOYMENTS or reports_generic_source:
        actual_source = _reported_source_version(stats)
        if actual_source != recipe["source_version"]:
            problems.append("loaded worker source version differs from current worker_runtime tree")

    result = {
        "id": row["id"], "gpu": row["gpu"], "socket": str(socket_path),
        "state": "ready" if not problems else "identity-mismatch",
        "loaded": loaded, "stage": stage, "profile": profile,
        "profiles": actual_profiles, "pid": stats.get("pid"),
        "busy_task_id": busy, "uuid": observed_uuid,
        "available": stage == "ready" and not busy,
        "base_sha256": base_sha, "adapter_sha256": adapter_sha,
        "source_version": _reported_source_version(stats),
        "capability_limit": ({"max_frames": 124, "max_seconds": 5,
                               "note": "adopted Ref544 actor; no reload for Ref768 config changes"}
                              if row["deployment"] in ADOPT_DEPLOYMENTS else None),
    }
    identity = _source_identity(stats)
    source_path = identity.get("source_path")
    source_sha = identity.get("source_sha256")
    if isinstance(source_path, str) and source_sha:
        result["loaded_source_path"] = source_path
        result["loaded_source_sha256"] = source_sha
    if observed_device:
        result["pci_bus_id"] = observed_device.get("pci_bus_id")
        result["temperature_c"] = observed_device.get("temperature_c")
        result["free_mib"] = observed_device.get("free_mib")
        result["ecc_uncorrected_volatile"] = observed_device.get("ecc_uncorrected_volatile")
        result["power_limit_w"] = observed_device.get("power_limit_w")
    if problems:
        result["problems"] = problems
    return result


def parse_nvidia_smi_csv(text: str) -> dict[int, dict[str, Any]]:
    """Parse a bounded CSV result from one nvidia-smi inventory query."""
    expected = ("index", "uuid", "pci.bus_id", "temperature.gpu", "memory.free",
                "power.limit", "ecc.errors.uncorrected.volatile.total")
    result: dict[int, dict[str, Any]] = {}
    for columns in csv.reader(text.splitlines(), skipinitialspace=True):
        if not columns:
            continue
        if len(columns) != len(expected):
            raise ValueError("nvidia-smi returned an unexpected column count")
        row = dict(zip(expected, (item.strip() for item in columns)))
        index = int(row["index"])
        result[index] = {
            "gpu": index, "uuid": row["uuid"], "pci_bus_id": row["pci.bus_id"],
            "temperature_c": _number_or_none(row["temperature.gpu"]),
            "free_mib": _number_or_none(row["memory.free"]),
            "power_limit_w": _number_or_none(row["power.limit"]),
            "ecc_uncorrected_volatile": _number_or_none(row["ecc.errors.uncorrected.volatile.total"]),
        }
    return result


def _number_or_none(value: str) -> float | int | None:
    if value.casefold() in {"n/a", "na", "not supported", "[not supported]", ""}:
        return None
    parsed = float(value)
    return int(parsed) if parsed.is_integer() else parsed


def gpu_inventory() -> dict[int, dict[str, Any]]:
    query = ("index,uuid,pci.bus_id,temperature.gpu,memory.free,power.limit,"
             "ecc.errors.uncorrected.volatile.total")
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True, timeout=10)
    return parse_nvidia_smi_csv(output)


def ddr_available_mib(sysfs_root: Path = Path("/sys/devices/system/node")) -> int:
    """Measure only physical DDR nodes 0+8; exclude dirty, writeback and shmem."""
    total_kib = 0
    for node in (0, 8):
        fields: dict[str, int] = {}
        path = Path(sysfs_root) / f"node{node}" / "meminfo"
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"Node\s+\d+\s+(\S+):\s+(\d+)\s+kB", line)
            if match:
                fields[match.group(1)] = int(match.group(2))
        for key in ("MemFree", "Active(file)", "Inactive(file)", "Shmem"):
            if key not in fields:
                raise RuntimeError(f"physical DDR node {node} lacks {key}")
        dirty = fields.get("FileDirty", fields.get("Dirty", 0)) + fields.get("Writeback", 0)
        clean_file = max(0, fields["Active(file)"] + fields["Inactive(file)"] - dirty)
        total_kib += max(0, fields["MemFree"] + clean_file - fields["Shmem"])
    return total_kib // 1024


def normalized_bdf(value: str) -> str:
    match = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value.strip())
    if not match:
        raise ValueError(f"invalid PCI bus id: {value!r}")
    domain = int(match.group(1), 16)
    return f"{domain:04x}:{match.group(2).lower()}:{match.group(3).lower()}.{match.group(4)}"


def device_preflight(row: dict[str, Any], devices: dict[int, dict[str, Any]],
                     available_ddr_mib: int, config: dict[str, Any]) -> dict[str, Any]:
    limits = config["workers"].get("limits", {})
    max_temperature = int(limits.get("temperature_c", 65))
    minimum_free = int(limits.get("min_free_gpu_mib", 256))
    maximum_power = float(limits.get("power_limit_w", 300))
    minimum_ddr = int(limits.get("min_free_physical_ddr_mib", 8192))
    gpu = int(row["gpu"])
    device = devices.get(gpu)
    if device is None:
        raise OperationsError(f"GPU{gpu} is absent from the live nvidia-smi inventory")
    if device.get("uuid") != row["uuid"]:
        raise OperationsError(f"GPU{gpu} UUID differs from the pinned config")
    bdf = device.get("pci_bus_id")
    if not isinstance(bdf, str) or not bdf:
        raise OperationsError(f"GPU{gpu} PCI BDF is unavailable")
    pinned_bdf = row.get("pci_bus_id")
    if pinned_bdf and normalized_bdf(str(pinned_bdf)) != normalized_bdf(bdf):
        raise OperationsError(f"GPU{gpu} PCI BDF differs from config")
    temperature = device.get("temperature_c")
    free = device.get("free_mib")
    ecc = device.get("ecc_uncorrected_volatile")
    power = device.get("power_limit_w")
    if temperature is None or float(temperature) >= max_temperature:
        raise OperationsError(f"GPU{gpu} temperature is unknown or exceeds {max_temperature} C")
    if free is None or float(free) < minimum_free:
        raise OperationsError(f"GPU{gpu} has less than {minimum_free} MiB free")
    if ecc is None or int(ecc) != 0:
        raise OperationsError(f"GPU{gpu} uncorrected volatile ECC count is unknown or nonzero")
    if power is None or float(power) > maximum_power:
        raise OperationsError(f"GPU{gpu} power limit is unknown or exceeds {maximum_power:g} W")
    if available_ddr_mib < minimum_ddr:
        raise OperationsError(f"physical DDR available is below {minimum_ddr} MiB")
    return {**device, "gpu": gpu, "pci_bus_id": normalized_bdf(bdf),
            "available_physical_ddr_mib": available_ddr_mib}


def numa_node_for(device: dict[str, Any], sysfs_root: Path = Path("/sys/bus/pci/devices")) -> int:
    bdf = normalized_bdf(str(device["pci_bus_id"]))
    node_path = Path(sysfs_root) / bdf / "numa_node"
    value = int(node_path.read_text(encoding="utf-8").strip())
    if value < 0:
        raise OperationsError(f"NUMA node is not pinned for GPU BDF {bdf}")
    return value


def process_args(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return None
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def process_matches(pid: int, *needles: str) -> bool:
    args = process_args(pid)
    if args is None:
        return False
    command = "\0".join(args)
    return all(needle in command for needle in needles)


def card_guard_lock_path(config: dict[str, Any], gpu: int) -> Path:
    shared = config["workers"].get("shared", {})
    lock_dir = Path(config["workers"].get("card_guard_lock_dir")
                    or shared.get("card_guard_lock_dir")
                    or DEFAULT_CARD_GUARD_LOCK_DIR)
    return lock_dir / f"GPU{int(gpu)}.lock"


def card_guard_lock_is_free(path: Path) -> bool:
    """Probe the exact per-card guard flock without waiting or altering it."""
    path = Path(path)
    if not path.exists():
        return True
    try:
        with path.open("a+") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            finally:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        return True
    except OSError as exc:
        raise OperationsError(f"cannot inspect GPU guard lock {path}: {exc}") from exc


def wait_for_card_guard_release(config: dict[str, Any], gpu: int, guard_pid: int,
                                guard_out: str, timeout_s: int) -> dict[str, Any]:
    """Wait for both the recorded old guard PID and its per-card flock to clear."""
    old_root = config["legacy_root"]
    guard_script = str(old_root / "control" / "fleet_guard.py")
    lock_path = card_guard_lock_path(config, gpu)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        guard_live = process_matches(guard_pid, guard_script, "--gpu", str(gpu),
                                     "--out", guard_out)
        lock_free = card_guard_lock_is_free(lock_path)
        if not guard_live and lock_free:
            return {"state": "released", "gpu": gpu, "guard_pid": guard_pid,
                    "lock_path": str(lock_path)}
        time.sleep(0.25)
    raise TimeoutError(
        f"GPU{gpu} old guard has not released PID {guard_pid} and lock {lock_path} "
        f"within {timeout_s}s")


def _legacy_guard_identity(row: dict[str, Any], config: dict[str, Any]) -> tuple[int, str]:
    record_path_value = row.get("adoption_record")
    if not record_path_value:
        raise OperationsError("GPU1 upgrade requires its persisted adoption_record guard PID")
    record_path = Path(record_path_value)
    record = read_json(record_path)
    if (int(record.get("gpu", -1)) != int(row["gpu"])
            or record.get("gpu_uuid") != row["uuid"]
            or record.get("profile") != "larry-t2v544"
            or record.get("socket") != row["socket"]):
        raise OperationsError("GPU1 adoption record does not identify the active T2V544 socket")
    try:
        pid = int(record["guard_pid"])
    except (KeyError, TypeError, ValueError) as exc:
        raise OperationsError("GPU1 adoption record has no valid old guard_pid") from exc
    if pid <= 0:
        raise OperationsError("GPU1 adoption record has an invalid old guard_pid")
    command = record.get("guard_command") or record.get("command")
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        raise OperationsError("GPU1 adoption record has no trusted guard argv")
    expected_script = str(config["legacy_root"] / "control" / "fleet_guard.py")
    try:
        gpu_index = command.index("--gpu")
        out_index = command.index("--out")
        command_gpu = int(command[gpu_index + 1])
        guard_out = command[out_index + 1]
    except (ValueError, IndexError, TypeError) as exc:
        raise OperationsError("GPU1 adoption record guard argv lacks GPU/output identity") from exc
    if (command_gpu != int(row["gpu"]) or expected_script not in command
            or not guard_out):
        raise OperationsError("GPU1 adoption record guard argv does not identify its old card guard")
    return pid, guard_out


def _legacy_guard_pid(row: dict[str, Any], config: dict[str, Any]) -> int:
    return _legacy_guard_identity(row, config)[0]


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _api_paths(config: dict[str, Any]) -> tuple[Path, Path]:
    root = config["root"]
    return root / "service" / "api.py", root / "var" / "api.json"


def _api_port(config: dict[str, Any]) -> int:
    return int(config["service"].get("api_port", 8765))


def api_health(config: dict[str, Any], timeout: float = 3.0) -> dict[str, Any]:
    url = f"http://127.0.0.1:{_api_port(config)}/healthz"
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise OperationsError(f"API health returned HTTP {response.status}")
        value = json.loads(response.read(MAX_REPLY_BYTES + 1))
    if not isinstance(value, dict):
        raise OperationsError("API health payload is not an object")
    return value


def public_api_summary(health: dict[str, Any]) -> dict[str, Any]:
    keys = ("service_id", "port", "state", "ready", "draining", "active_jobs",
            "queued_jobs", "ready_workers", "requested_workers")
    return {key: health[key] for key in keys if key in health}


def api_is_owned(config: dict[str, Any], record: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any] | None]:
    script, state_path = _api_paths(config)
    try:
        state = record or read_json(state_path)
        pid = int(state["pid"])
        if (Path(state.get("root", "")).resolve() != config["root"]
                or int(state.get("port", -1)) != _api_port(config)
                or not process_matches(pid, str(script))):
            return False, None
        return True, state
    except (OSError, KeyError, TypeError, ValueError):
        return False, None


def port_is_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", int(port))) == 0


def api_status(config: dict[str, Any]) -> dict[str, Any]:
    script, pid_file = _api_paths(config)
    try:
        health = api_health(config)
    except Exception as exc:
        return {"state": "unavailable", "reason": str(exc),
                "port_open": port_is_open(_api_port(config))}
    owned, state = api_is_owned(config)
    identity_ok = (health.get("service_id") == API_SERVICE_ID
                   and health.get("root") == str(config["root"])
                   and int(health.get("port", -1)) == _api_port(config))
    return {"state": ("ready" if identity_ok and owned and health.get("ready", True)
                       and not health.get("draining", False) else
                       "draining" if identity_ok and owned and health.get("draining", False)
                       else "identity-mismatch"), "owned_process": owned,
            "pid": state.get("pid") if state else None,
            "identity_matches": identity_ok,
            "script_present": script.is_file(), "health": public_api_summary(health)}


def gpu2_status(config: dict[str, Any]) -> dict[str, Any]:
    root = config["legacy_root"]
    state_path = root / "var" / "gpu2-service.json"
    executor_path = root / "var" / "gpu2-executor.json"
    try:
        state = read_json(state_path)
        pid = int(state.get("pid", -1))
        if state.get("state") != "ready" or not process_matches(pid, str(root / "control" / "gpu2_supervisor.py")):
            raise OperationsError("existing GPU2 guardian is not live and owned by the configured old root")
        if not (root / "var" / "gpu2-ready").is_file():
            raise OperationsError("existing GPU2 ready marker is missing")
        executor = read_json(executor_path)
        executor_pid = int(executor.get("pid", -1))
        if not process_matches(executor_pid, str(root / "control" / "gpu2_executor.py")):
            raise OperationsError("existing GPU2 sequential executor is not live")
        executor_state = executor.get("state")
        if executor_state not in ("ready", "busy"):
            raise OperationsError(f"existing GPU2 executor state is {executor_state!r}")
        guardian_pid = pid
        children = {int(value) for value in state.get("children", [])
                    if str(value).isdigit()}
        commands = read_json(root / "commands.json")
        service_rows = commands.get("gpu2_services", [])
        if not isinstance(service_rows, list):
            raise OperationsError("GPU2 service registry is not an array")

        def owned_service_pid(entry: dict[str, Any]) -> int | None:
            command = entry.get("command")
            if not isinstance(command, list) or not command:
                return None
            needles = [str(command[0])]
            if Path(needles[0]).name.startswith("python") and len(command) > 1:
                needles.append(str(command[1]))
            return next((candidate for candidate in children
                         if process_matches(candidate, *needles)), None)

        workers = config["workers"].get("shared", {})
        sockets = workers.get("sockets", {
            "lightvae": workers.get("lightvae_socket"),
            "audio": workers.get("audio_socket"),
        })
        socket_results = {}
        for key in ("lightvae", "audio"):
            path = Path(sockets.get(key, ""))
            if not path.is_socket():
                raise OperationsError(f"existing GPU2 {key} socket is absent")
            if executor_state == "busy":
                entry = next((row for row in service_rows
                              if isinstance(row, dict) and row.get("socket") == str(path)), None)
                pid = owned_service_pid(entry) if entry else None
                if pid is None:
                    raise OperationsError(f"busy GPU2 {key} is not an owned live child of its guardian")
                socket_results[key] = {"state": "busy-owned", "socket": str(path), "pid": pid}
            else:
                reply = rpc(path, {"v": 1, "op": "ping"}, timeout=3)
                if reply.get("ok") is not True or reply.get("stage") != "ready":
                    raise OperationsError(f"existing GPU2 {key} decoder did not report ready")
                socket_results[key] = {"state": "ready", "socket": str(path)}
        resident = gpu2_conditioning_services(config)
        if resident:
            resident_by_name = {entry["name"]: entry for entry in resident}
            if executor_state == "busy":
                # Both resident actors serve requests synchronously. During a
                # conditioning task they cannot answer ping until the request
                # finishes, so use the guardian's recorded child PIDs and their
                # exact command paths for the busy-state liveness check.
                for name, entry in resident_by_name.items():
                    pid = owned_service_pid(entry)
                    if pid is None:
                        raise OperationsError(f"GPU2 {name} is not a live child of its guardian")
                    result_key = ("conditioning_encoder" if name == "conditioning-encoder-resident-v1"
                                  else "conditioning_python")
                    socket_results[result_key] = {"state": "busy-owned", "pid": pid,
                                                  "socket": entry["socket"]}
            else:
                runtime = read_json(config["legacy_root"] / "conditioning" / "runtime_assets.json")
                expected_encoder = runtime.get("encoder", {})
                encoder_entry = resident_by_name["conditioning-encoder-resident-v1"]
                encoder_reply = rpc(Path(encoder_entry["socket"]),
                                    {"v": 1, "op": "stats"}, timeout=3)
                if (encoder_reply.get("ok") is not True
                        or encoder_reply.get("stage") != "ready"
                        or encoder_reply.get("residency") != "resident"
                        or encoder_reply.get("weights_loaded") is not True
                        or encoder_reply.get("tap_layer") != 24
                        or encoder_reply.get("model_paths", {}).get("llm") != expected_encoder.get("text_gguf")
                        or encoder_reply.get("model_paths", {}).get("vision") != expected_encoder.get("vision_gguf")):
                    raise OperationsError("resident encoder identity/readiness differs from runtime assets")
                python_entry = resident_by_name["conditioning-python-resident-v1"]
                python_reply = rpc(Path(python_entry["socket"]),
                                   {"v": 1, "op": "stats"}, timeout=3)
                if (python_reply.get("ok") is not True
                        or python_reply.get("stage") != "ready"
                        or python_reply.get("ready") is not True
                        or python_reply.get("mlp_ready") is not True
                        or python_reply.get("gpu_ready") is not True
                        or python_reply.get("device_mode") != "cuda"
                        or set(python_reply.get("loaded_families", [])) != {"ref2va", "fl2va"}):
                    raise OperationsError("resident Python worker has not loaded both conditioning families")
                socket_results["conditioning_encoder"] = {
                    "state": "ready", "socket": encoder_entry["socket"],
                    "weights_loaded": True, "tap_layer": 24}
                socket_results["conditioning_python"] = {
                    "state": "ready", "socket": python_entry["socket"],
                    "loaded_families": sorted(python_reply["loaded_families"])}
        return {"state": "ready" if executor_state == "ready" else "busy",
                "guardian_pid": guardian_pid,
                "executor_pid": executor_pid, "services": socket_results,
                "active_task_id": executor.get("task_id") if executor_state == "busy" else None,
                "ownership": "existing guardian reused; operations does not restart it"}
    except Exception as exc:
        return {"state": "unavailable", "reason": str(exc)}


def gpu2_registry_expected(config: dict[str, Any]) -> dict[str, list[str]]:
    shared = config["workers"].get("shared", {})
    python = str(shared.get("python") or config["workers"].get("python") or DEFAULT_PYTHON)
    root = config["root"]
    old_root = config["legacy_root"]
    prepare = root / "service" / "prepare_job.py"
    post = root / "service" / "post_job.py"
    if not prepare.is_file() or not post.is_file():
        missing = prepare if not prepare.is_file() else post
        raise FileNotFoundError(f"trusted GPU2 operation is missing: {missing}")
    return {
        "h3-prepare-v2": [python, str(prepare), "--job", "{job}",
                          "--result-file", "{result_file}", "--root", str(old_root)],
        "h3-post-v2": [python, str(post), "--job", "{job}",
                       "--result-file", "{result_file}", "--root", str(old_root)],
    }


def gpu2_conditioning_services(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve the two resident conditioning services only when policy enables them."""
    policy_path = config["root"] / "config" / "conditioning_backend.json"
    if not policy_path.is_file():
        return []
    policy = read_json(policy_path)
    if policy.get("schema") != "h3-conditioning-backend-v1" or type(policy.get("enabled")) is not bool:
        raise OperationsError("conditioning backend policy schema/enabled flag is invalid")
    if not policy["enabled"]:
        return []
    if policy.get("release") != "conditioning-resident-v1":
        raise OperationsError("GPU2 conditioning policy names an unsupported release")
    sockets = policy.get("sockets")
    if not isinstance(sockets, dict):
        raise OperationsError("GPU2 conditioning policy has no socket map")
    encoder_socket = sockets.get("encoder")
    python_socket = sockets.get("python")
    if not all(isinstance(value, str) and Path(value).is_absolute()
               for value in (encoder_socket, python_socket)) or encoder_socket == python_socket:
        raise OperationsError("GPU2 conditioning sockets must be distinct absolute paths")

    release = config["root"] / "optimizations" / "conditioning-resident-v1"
    encoder = release / "native_encoder" / "bin" / "h3_vision_dual_probe_server_dynamic"
    worker = release / "python_worker" / "conditioning_resident.py"
    worker_config = release / "python_worker" / "worker-config.json"
    if not all(path.is_file() for path in (encoder, worker, worker_config)):
        missing = next(path for path in (encoder, worker, worker_config) if not path.is_file())
        raise FileNotFoundError(f"resident GPU2 conditioning release is incomplete: {missing}")
    manifest_path = release / "MANIFEST.json"
    manifest_sha = str(policy.get("manifest_sha256", ""))
    if not manifest_path.is_file() or not re.fullmatch(r"[0-9a-f]{64}", manifest_sha):
        raise OperationsError("enabled GPU2 conditioning release has no pinned manifest")
    if sha256_file(manifest_path) != manifest_sha:
        raise OperationsError("enabled GPU2 conditioning manifest SHA differs from policy")

    runtime = read_json(config["legacy_root"] / "conditioning" / "runtime_assets.json")
    encoder_assets = runtime.get("encoder", {})
    python = str(config["workers"].get("shared", {}).get("python")
                 or config["workers"].get("python") or DEFAULT_PYTHON)
    return [
        {"name": "conditioning-encoder-resident-v1",
         "command": [str(encoder), "--backend", "cuda0", "--residency", "resident",
                     "--max-vram-gib", "12", "--threads", "4",
                     "--llm", str(encoder_assets["text_gguf"]),
                     "--vision", str(encoder_assets["vision_gguf"]),
                     "--tap-layer", "24", "--sock", encoder_socket],
         "socket": encoder_socket, "log": "gpu2-conditioning-encoder.log"},
        {"name": "conditioning-python-resident-v1",
         "command": [python, str(worker), "--config", str(worker_config),
                     "--sock", python_socket],
         "socket": python_socket, "log": "gpu2-conditioning-python.log"},
    ]


def gpu2_registry_status(config: dict[str, Any]) -> dict[str, Any]:
    command_path = config["legacy_root"] / "commands.json"
    try:
        current = read_json(command_path)
        expected = gpu2_registry_expected(config)
        mismatches = [name for name, command in expected.items()
                      if current.get(name) != command]
        resident = gpu2_conditioning_services(config)
        current_services = current.get("gpu2_services", [])
        if not isinstance(current_services, list):
            raise OperationsError("GPU2 service registry is not an array")
        resident_by_name = {row.get("name"): row for row in current_services
                            if isinstance(row, dict)}
        resident_mismatches = [row["name"] for row in resident
                               if resident_by_name.get(row["name"]) != row]
        stale_resident = [name for name in RESIDENT_CONDITIONING_NAMES
                          if name in resident_by_name and
                          name not in {row["name"] for row in resident}]
        mismatches.extend(resident_mismatches + stale_resident)
        return {"state": "ready" if not mismatches else "needs_update",
                "commands_file": str(command_path),
                "commands_sha256": sha256_file(command_path),
                "registered": sorted(name for name in expected if current.get(name) == expected[name]),
                "services_registered": sorted(row["name"] for row in resident
                                               if resident_by_name.get(row["name"]) == row),
                "missing_or_mismatched": mismatches}
    except Exception as exc:
        return {"state": "unavailable", "commands_file": str(command_path),
                "reason": str(exc)}


def install_gpu2_registry(config: dict[str, Any]) -> dict[str, Any]:
    """Atomically register trusted operations and the selected GPU2 actors."""
    command_path = config["legacy_root"] / "commands.json"
    expected = gpu2_registry_expected(config)
    before_bytes = command_path.read_bytes()
    current = json.loads(before_bytes.decode("utf-8"))
    if not isinstance(current, dict) or not isinstance(current.get("gpu2_services"), list):
        raise OperationsError("old-root commands.json is not the expected GPU2 executor registry")
    resident = gpu2_conditioning_services(config)
    services = [row for row in current["gpu2_services"]
                if not (isinstance(row, dict) and row.get("name") in RESIDENT_CONDITIONING_NAMES)]
    services.extend(resident)
    mismatches = [name for name, command in expected.items() if current.get(name) != command]
    if current["gpu2_services"] != services:
        mismatches.append("gpu2_services")
    if not mismatches:
        return {"state": "ready", "action": "unchanged",
                "commands_file": str(command_path), "commands_sha256": sha256_file(command_path),
                "registered": sorted(expected)}

    # Preserve the exact previous trusted registry before changing two keys.
    previous_sha = hashlib.sha256(before_bytes).hexdigest()
    backup_dir = config["root"] / "runtime" / "operations" / "registry-backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"commands-{previous_sha}.json"
    if not backup_path.exists():
        with backup_path.open("xb") as backup:
            backup.write(before_bytes)
            backup.flush()
            os.fsync(backup.fileno())
    for name, command in expected.items():
        current[name] = command
    current["gpu2_services"] = services
    write_json_atomic(command_path, current)
    after_sha = sha256_file(command_path)
    registration = {
        "schema": "h3-unified-gpu2-operations-registry-v1",
        "state": "ready", "updated_at_unix": time.time(),
        "commands_file": str(command_path), "before_sha256": previous_sha,
        "after_sha256": after_sha, "backup": str(backup_path),
        "entries": expected,
        "resident_services": resident,
        "script_sha256": {
            name: sha256_file(Path(command[1]))
            for name, command in expected.items()
        },
        "preserved_existing_keys": sorted(key for key in current if key not in expected),
    }
    state_path = config["root"] / "runtime" / "operations" / "gpu2-operations-registry.json"
    write_json_atomic(state_path, registration)
    return {"state": "ready", "action": "updated", "commands_file": str(command_path),
            "commands_sha256": after_sha, "backup": str(backup_path),
            "registered": sorted(expected)}


def _gpu2_guardian_live(config: dict[str, Any]) -> bool:
    root = config["legacy_root"]
    try:
        state = read_json(root / "var" / "gpu2-service.json")
        pid = int(state.get("pid", -1))
    except (OSError, ValueError, TypeError):
        return False
    return pid > 0 and process_matches(pid, str(root / "control" / "gpu2_supervisor.py"))


def ensure_gpu2(config: dict[str, Any], timeout_s: int,
                run=subprocess.run) -> dict[str, Any]:
    """Reuse a live guardian; otherwise call the established idempotent start once."""
    started = False
    current = gpu2_status(config)
    if current.get("state") == "ready":
        return {**current, "action": "reused"}
    if current.get("state") == "busy":
        pass
    elif _gpu2_guardian_live(config):
        # A live guardian may still be bringing up its children. Never start a
        # second controller over it; wait for its own sockets/executor.
        pass
    else:
        shared = config["workers"].get("shared", {})
        socket_paths = [Path(value) for value in
                        (shared.get("lightvae_socket"), shared.get("audio_socket")) if value]
        occupied = [str(path) for path in socket_paths if path.exists()]
        if occupied:
            raise OperationsError("GPU2 sockets exist without a verified guardian; refusing duplicate startup or socket cleanup")
        script = config["legacy_root"] / "control" / "start_gpu2.sh"
        if not script.is_file():
            raise FileNotFoundError(f"existing GPU2 start entrypoint is missing: {script}")
        log_path = config["root"] / "logs" / "gpu2-start.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("ab", buffering=0) as log:
                result = run(["bash", str(script)], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT,
                             timeout=min(timeout_s, 1800), cwd=str(config["legacy_root"]))
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"existing guarded GPU2 start exceeded its deadline; inspect {log_path}") from exc
        if result.returncode != 0:
            raise OperationsError(f"existing GPU2 guarded start exited {result.returncode}; inspect {log_path}")
        started = True

    deadline = time.monotonic() + timeout_s
    last = current
    while time.monotonic() < deadline:
        last = gpu2_status(config)
        if last.get("state") == "ready":
            return {**last, "action": "started" if started else "reused"}
        if not _gpu2_guardian_live(config):
            raise OperationsError(f"GPU2 guardian exited while starting; last status: {last.get('reason')}")
        time.sleep(2)
    raise TimeoutError(f"existing GPU2 guardian did not become ready; last status: {last.get('reason')}")


def profile_ready_count(health: dict[str, Any]) -> tuple[int | None, int | None]:
    ready = health.get("ready_workers")
    requested = health.get("requested_workers")
    return (ready if type(ready) is int else None,
            requested if type(requested) is int else None)


def build_plan(config: dict[str, Any]) -> dict[str, Any]:
    ordered = sorted(config["workers"]["generators"], key=lambda row: (row["deployment"] not in ADOPT_DEPLOYMENTS, row["gpu"]))
    planned: list[dict[str, Any]] = []
    for row in ordered:
        try:
            recipe = worker_recipe(row, config)
            receipts = [str(path) for path in receipt_paths(row, config, recipe["base_family"])]
            bootstrap_path, bootstrap_profile = bootstrap_spec(config, recipe)
            item = {
                "id": row["id"], "gpu": row["gpu"], "uuid": row["uuid"],
                "deployment": row["deployment"], "profiles": normalized_profiles(row),
                "default_profile": row["default_profile"], "base_family": recipe["base_family"],
                "base_sha256": recipe["base_sha256"], "adapter_sha256": recipe["lora_sha256"],
                "socket": row["socket"], "spool": row["spool"],
                "asset_receipts": receipts,
                "bootstrap_bundle": str(bootstrap_path),
                "bootstrap_profile": bootstrap_profile,
                "bootstrap_policy": "load-only; operations never enqueues or samples this bundle",
                "action": ("adopt live Ref544; max 124 frames (about 5 seconds); never reload"
                           if row["deployment"] in ADOPT_DEPLOYMENTS else
                           "drain old GPU1 T2V544 actor, then load generic FL2VA T2V actor once"
                           if row["deployment"] in UPGRADE_DEPLOYMENTS else
                           "serial guarded load; Ref768 plus same-base Larry Ref544 fallback"),
            }
            if row["deployment"] in ADOPT_DEPLOYMENTS:
                item["live_socket_must_equal"] = LEGACY_REF544_SOCKET.format(gpu=row["gpu"])
                item["legacy_capability"] = {"profiles": ["larry-ref544"], "max_frames": 124,
                                              "max_seconds": 5}
            elif row["deployment"] in UPGRADE_DEPLOYMENTS:
                item["legacy_socket_to_upgrade"] = LEGACY_T2V544_SOCKET
            else:
                item["capability_rule"] = "profiles share base family, base SHA, Larry SHA, strength and schedule"
            item["worker_config_sha256"] = worker_config_digest(row, recipe, config)
        except Exception as exc:
            item = {"id": row.get("id"), "gpu": row.get("gpu"),
                    "deployment": row.get("deployment"), "profiles": row.get("profiles"),
                    "configuration_error": str(exc)}
        planned.append(item)
    return {
        "state": "plan", "gpu_started": False, "files_written": False,
        "service_root": str(config["root"]), "legacy_runtime_root": str(config["legacy_root"]),
        "api": {"script": str(config["root"] / "service" / "api.py"),
                "port": _api_port(config), "launch_last": True,
                "health": f"http://127.0.0.1:{_api_port(config)}/healthz"},
        "shared_gpu2": {"gpu": 2,
                        "action": "reuse existing guardian when ready; if absent, invoke only oldroot/control/start_gpu2.sh once under operations lock; never launch a duplicate",
                        "trusted_registry": ["h3-prepare-v2", "h3-post-v2"]},
        "load_order": [row["gpu"] for row in ordered if row["deployment"] not in ADOPT_DEPLOYMENTS],
        "adopt_order": [row["gpu"] for row in ordered if row["deployment"] in ADOPT_DEPLOYMENTS],
        "safety_gates": {"gpu_uuid": "must match workers.json",
                         "pci_bus_id": "captured from live nvidia-smi; compared with config when pinned",
                         "temperature_c_max": 65, "free_gpu_mib_min": 256,
                         "uncorrected_volatile_ecc_max": 0, "power_limit_w_max": 300,
                         "physical_ddr_nodes": [0, 8], "free_physical_ddr_mib_min": 8192,
                         "guard": str(config["legacy_root"] / "control" / "fleet_guard.py"),
                         "numa": "resolved from live GPU BDF sysfs mapping"},
        "source_version": "worker_runtime Python source tree SHA256 is passed to and checked by each new actor",
        "api_credentials": "existing token remains inside API process and API drain CLI; ops never reads or prints it",
        "workers": planned,
        "normal_host_shutdown": "outside this command; run only after acceptance and a successful drain",
    }


def ordered_workers(config: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(config["workers"]["generators"], key=lambda row: (row["deployment"] not in ADOPT_DEPLOYMENTS, row["gpu"]))


def row_state_path(config: dict[str, Any], row: dict[str, Any]) -> Path:
    return config["root"] / "runtime" / "operations" / "workers" / f"{row['id']}.json"


def load_row_state(config: dict[str, Any], row: dict[str, Any]) -> dict[str, Any] | None:
    try:
        return read_json(row_state_path(config, row))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _state_owns_live_actor(config: dict[str, Any], row: dict[str, Any],
                           state: dict[str, Any] | None, health: dict[str, Any]) -> bool:
    if not state or state.get("owned") is not True or health.get("state") != "ready":
        return False
    if state.get("worker_config_sha256") != health.get("worker_config_sha256"):
        return False
    daemon_pid = health.get("pid")
    state_pid = state.get("daemon_pid")
    if daemon_pid is not None and state_pid is not None and int(daemon_pid) != int(state_pid):
        return False
    return True


def get_worker_status(row: dict[str, Any], config: dict[str, Any],
                      device: dict[str, Any] | None = None) -> dict[str, Any]:
    health = worker_health(row, config, device)
    try:
        recipe = worker_recipe(row, config)
        digest = worker_config_digest(row, recipe, config)
    except Exception:
        digest = None
    health["worker_config_sha256"] = digest
    state = load_row_state(config, row)
    health["owned_by_operations"] = _state_owns_live_actor(config, row, state, health)
    if state:
        health["operation_state"] = state.get("state")
        health["last_launch_unix"] = state.get("started_at_unix")
    return health


def _busy(stats: dict[str, Any]) -> bool:
    return bool(stats.get("busy_task_id") or stats.get("current_job")
                or stats.get("stage") in ("sampling", "busy", "draining_job"))


def _socket_stats(row: dict[str, Any]) -> dict[str, Any]:
    reply = rpc(Path(row["socket"]), {"v": 1, "op": "stats"}, timeout=5)
    return stats_from_reply(reply)


def _wait_socket_closed(path: Path, timeout_s: int) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not path.exists():
            return True
        try:
            rpc(path, {"v": 1, "op": "ping"}, timeout=0.5)
        except OSError:
            # A stale socket inode is not proof that its listener is gone.
            pass
        time.sleep(1)
    return not path.exists()


def _validate_legacy_gpu1(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    _legacy_guard_pid(row, config)
    legacy_socket = Path(row.get("legacy_socket", LEGACY_T2V544_SOCKET))
    if not legacy_socket.exists():
        raise OperationsError("GPU1 legacy T2V socket is absent")
    if not legacy_socket.is_socket():
        raise OperationsError(f"GPU1 legacy socket path is occupied by a non-socket: {legacy_socket}")
    reply = rpc(legacy_socket, {"v": 1, "op": "stats"}, timeout=5)
    stats = stats_from_reply(reply)
    identity = _source_identity(stats)
    receipt = identity.get("asset_receipt_verified") or identity.get("asset_receipt")
    base, adapter = _asset_hashes(stats)
    t2v = config["profiles"].get("larry-t2v544")
    if not t2v:
        raise OperationsError("GPU1 upgrade requires the configured larry-t2v544 profile")
    expected = profile_assets("larry-t2v544", config)
    if (stats.get("gpu") != 1 or _reported_uuid(stats) != row["uuid"]
            or stats.get("profile") != "larry-t2v544" or stats.get("loaded") is not True
            or base != expected["base"]["sha256"] or adapter != expected["lora"]["sha256"]
            or not isinstance(receipt, dict)):
        raise OperationsError("GPU1 occupied socket is not the verified legacy FL2VA/Larry T2V544 actor")
    if _busy(stats):
        raise OperationsError("GPU1 legacy T2V actor is busy; no upgrade was requested")
    return stats


def _upgrade_legacy_gpu1(config: dict[str, Any], row: dict[str, Any],
                         timeout_s: int) -> dict[str, Any] | None:
    legacy_socket = Path(row.get("legacy_socket", LEGACY_T2V544_SOCKET))
    if not legacy_socket.exists():
        old_guard_pid, old_guard_out = _legacy_guard_identity(row, config)
        # A prior controller may have already shut down the socket while its
        # lifetime guard still owns the card flock. Wait even on a retry where
        # the socket is gone; do not let the new guard race that teardown.
        return wait_for_card_guard_release(config, 1, old_guard_pid,
                                           old_guard_out, timeout_s)
    old_guard_pid, old_guard_out = _legacy_guard_identity(row, config)
    _validate_legacy_gpu1(row, config)
    ack = rpc(legacy_socket, {"v": 1, "op": "shutdown"}, timeout=5)
    if ack.get("ok") is not True:
        raise OperationsError("GPU1 legacy T2V actor refused clean shutdown")
    if not _wait_socket_closed(legacy_socket, timeout_s):
        raise OperationsError("GPU1 legacy actor did not close its socket after drain; no replacement launched")
    return wait_for_card_guard_release(config, 1, old_guard_pid,
                                       old_guard_out, timeout_s)


def _current_actor_matches(row: dict[str, Any], config: dict[str, Any],
                           recipe: dict[str, Any], status: dict[str, Any]) -> bool:
    if status.get("state") != "ready":
        return False
    state = load_row_state(config, row)
    if state and state.get("owned") is True:
        return (state.get("worker_config_sha256") == worker_config_digest(row, recipe, config)
                and status.get("source_version") == recipe["source_version"]
                and set(status.get("profiles", [])) == set(recipe["profiles"]))
    # A live generic actor launched outside this operations state is safe to
    # adopt for startup only when it proves this exact source/profile identity.
    return (status.get("source_version") == recipe["source_version"]
            and set(status.get("profiles", [])) == set(recipe["profiles"]))


def _launch_command(config: dict[str, Any], row: dict[str, Any],
                    recipe: dict[str, Any], receipt_files: list[Path],
                    bootstrap: dict[str, Any], device: dict[str, Any],
                    run_dir: Path) -> list[str]:
    old_root = config["legacy_root"]
    python = Path(row.get("python") or config["workers"].get("python") or DEFAULT_PYTHON)
    if not python.is_file():
        raise FileNotFoundError(f"existing server Python runtime is missing: {python}")
    numa = numa_node_for(device)
    daemon = [str(python), "-m", "service.worker_runtime.daemon",
              "--gpu", str(row["gpu"]), "--base-family", recipe["base_family"],
              "--profiles", ",".join(recipe["profiles"]), "--socket", row["socket"],
              "--spool", row["spool"], "--runtime-root", str(run_dir / "runtime"),
              "--old-root", str(old_root), "--python", str(python),
              "--guard-dir", str(run_dir / "guard"),
              "--job-marker-file", str(run_dir / "job-markers.jsonl"),
              "--chunk-tokens", str(row.get("chunk_tokens", 1024)),
              "--h3-query-tile", str(row.get("query_tile", 128)),
              "--source-version", recipe["source_version"],
              "--bootstrap-bundle", bootstrap["path"],
              "--bootstrap-profile", bootstrap["profile"]]
    for receipt in receipt_files:
        daemon.extend(("--asset-receipt", str(receipt)))
    child = ["numactl", "--cpunodebind", str(numa), "--membind", str(numa), *daemon]
    guard = [str(python), str(old_root / "control" / "fleet_guard.py"),
             "--gpu", str(row["gpu"]), "--out", str(run_dir / "guard"),
             "--timeout", "0", "--daemon", "--no-kill-on-job-fault",
             "--ddr-launch-window-s", "0", "--defer-bound-raise-on-load-window",
             "--orphan-tolerance-mib", "1024", "--job-marker-file",
             str(run_dir / "job-markers.jsonl"), "--watch-source",
             str(config["root"] / "service" / "worker_runtime"), "--", *child]
    return guard


def _guard_log_tail(path: Path | None, max_lines: int = 20) -> str:
    if path is None or not Path(path).is_file():
        return "<guard log not available>"
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:])
    except OSError as exc:
        return f"<could not read guard log: {type(exc).__name__}>"


def _wait_worker_ready(row: dict[str, Any], config: dict[str, Any],
                       recipe: dict[str, Any], timeout_s: int,
                       devices_fn=gpu_inventory, ddr_fn=ddr_available_mib,
                       guard_process: Any | None = None,
                       guard_log: Path | None = None) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {"state": "starting"}
    while time.monotonic() < deadline:
        if guard_process is not None and guard_process.poll() is not None:
            return_code = guard_process.returncode
            tail = _guard_log_tail(guard_log)
            if guard_log is not None:
                worker_state = Path(guard_log).parent / "runtime/worker-state.json"
                if worker_state.is_file():
                    fatal = read_json(worker_state).get("fatal")
                    if fatal:
                        tail += "\nworker failure: " + json.dumps(fatal)
            raise OperationsError(
                f"GPU{row['gpu']} guard exited {return_code} before worker health became ready; "
                f"last status={last.get('state')}\n{tail}")
        last = get_worker_status(row, config)
        if last.get("state") == "ready":
            if last.get("source_version") != recipe["source_version"]:
                raise OperationsError(f"GPU{row['gpu']} became ready with a different source version")
            devices = devices_fn()
            ddr = ddr_fn()
            device = device_preflight(row, devices, ddr, config)
            return {**last, "pci_bus_id": device["pci_bus_id"],
                    "available_physical_ddr_mib": device["available_physical_ddr_mib"],
                    "temperature_c": device["temperature_c"], "free_mib": device["free_mib"]}
        time.sleep(1)
    tail = _guard_log_tail(guard_log)
    raise TimeoutError(
        f"GPU{row['gpu']} did not become ready within {timeout_s}s; "
        f"last state={last.get('state')}\n{tail}")


def start_one(row: dict[str, Any], config: dict[str, Any], timeout_s: int,
              devices_fn=gpu_inventory, ddr_fn=ddr_available_mib,
              popen=subprocess.Popen) -> dict[str, Any]:
    recipe = worker_recipe(row, config)
    config_digest = worker_config_digest(row, recipe, config)
    # Resolve current receipts and the load-only bundle before any legacy actor
    # can be drained. This is fresh provenance checking for every boot attempt.
    receipt_files = validate_asset_receipts(row, config, recipe, check_live_files=True)
    bootstrap = validate_bootstrap_bundle(config, recipe)
    if row["deployment"] in ADOPT_DEPLOYMENTS:
        expected_socket = LEGACY_REF544_SOCKET.format(gpu=row["gpu"])
        if str(Path(row["socket"])) != expected_socket:
            raise OperationsError(f"GPU{row['gpu']} must adopt the established socket {expected_socket}")
        socket_path = Path(row["socket"])
        if socket_path.exists() and not socket_path.is_socket():
            raise OperationsError(f"GPU{row['gpu']} established socket path is occupied by a non-socket")
        if socket_path.is_socket():
            devices = devices_fn()
            device = device_preflight(row, devices, ddr_fn(), config)
            status = get_worker_status(row, config, device)
            state = load_row_state(config, row)
            if state and state.get("owned") is True:
                if _current_actor_matches(row, config, recipe, status):
                    state.update({"state": "ready", "worker_config_sha256": config_digest,
                                  "daemon_pid": status.get("pid"),
                                  "receipt_files": [{"path": str(path), "sha256": sha256_file(path)}
                                                    for path in receipt_files],
                                  "pci_bus_id": device["pci_bus_id"],
                                  "updated_at_unix": time.time()})
                    write_json_atomic(row_state_path(config, row), state)
                    return {**status, "action": "already-ready", "owned_by_operations": True}
                stopped = _shutdown_owned_worker(row, config, min(timeout_s, 180))
                if stopped.get("state") not in ("stopped", "already-offline"):
                    raise OperationsError(f"GPU{row['gpu']} owned actor needs update but could not be cleanly stopped: {stopped.get('reason')}")
            elif status.get("state") == "ready":
                legacy = not ("source_version" in stats_from_reply(
                    rpc(socket_path, {"v": 1, "op": "stats"})))
                if legacy:
                    state = {"schema": "h3-operations-worker-v1", "id": row["id"],
                             "gpu": row["gpu"], "uuid": row["uuid"], "socket": row["socket"],
                             "profiles": ["larry-ref544"], "state": "adopted", "owned": False,
                             "worker_config_sha256": config_digest,
                             "base_sha256": recipe["base_sha256"], "adapter_sha256": recipe["lora_sha256"],
                             "receipt_files": [{"path": str(path), "sha256": sha256_file(path)}
                                               for path in receipt_files],
                             "daemon_pid": status.get("pid"), "source_version": status.get("source_version"),
                             "pci_bus_id": device["pci_bus_id"],
                             "available_physical_ddr_mib": device["available_physical_ddr_mib"],
                             "max_frames": 124, "max_seconds": 5,
                             "updated_at_unix": time.time()}
                    write_json_atomic(row_state_path(config, row), state)
                    return {**status, "action": "adopted", "owned_by_operations": False}
                if status.get("state") != "ready":
                    raise OperationsError(f"GPU{row['gpu']} live generic Ref544 actor is not current: {status.get('problems')}")
            else:
                raise OperationsError(f"GPU{row['gpu']} existing Ref544 actor is not compatible: {status.get('problems') or status.get('reason')}")
        # After a normal host reboot the old socket is absent. Load a guarded
        # Ref544 actor from the trusted load-only bundle; never reload a live
        # compatible legacy actor merely because another row changed.

    devices = devices_fn()
    initial_device = devices.get(int(row["gpu"]))
    if initial_device is None:
        raise OperationsError(f"GPU{row['gpu']} is absent from the live inventory")

    status = get_worker_status(row, config, initial_device)
    if _current_actor_matches(row, config, recipe, status):
        device = device_preflight(row, devices, ddr_fn(), config)
        state = load_row_state(config, row) or {}
        state.update({"schema": "h3-operations-worker-v1", "id": row["id"],
                      "gpu": row["gpu"], "uuid": row["uuid"], "socket": row["socket"],
                      "profiles": recipe["profiles"], "state": "ready",
                      "worker_config_sha256": config_digest,
                      "source_version": recipe["source_version"],
                      "daemon_pid": status.get("pid"), "pci_bus_id": device["pci_bus_id"],
                      "owned": bool(state.get("owned")), "updated_at_unix": time.time()})
        write_json_atomic(row_state_path(config, row), state)
        return {**status, "action": "already-ready", "owned_by_operations": state["owned"]}

    socket_path = Path(row["socket"])
    legacy_guard_release = None
    if row["deployment"] in UPGRADE_DEPLOYMENTS:
        legacy_guard_release = _upgrade_legacy_gpu1(config, row, min(timeout_s, 180))
        if socket_path.exists():
            raise OperationsError("GPU1 upgrade socket remains occupied after legacy drain")
    elif socket_path.exists():
        raise OperationsError(f"GPU{row['gpu']} socket is occupied by an unverified actor; no signal or unlink sent")

    # Every model load gets a fresh hardware and physical-DDR snapshot. The
    # guarded loader rechecks throughout load and sampling; this is admission.
    devices = devices_fn()
    device = device_preflight(row, devices, ddr_fn(), config)
    run_id = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + f"-gpu{row['gpu']}-{os.getpid()}"
    run_dir = config["root"] / "runtime" / "operations" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    command = _launch_command(config, row, recipe, receipt_files, bootstrap,
                              device, run_dir)
    log_path = run_dir / "guard.console.log"
    state = {"schema": "h3-operations-worker-v1", "id": row["id"],
             "gpu": row["gpu"], "uuid": row["uuid"], "socket": row["socket"],
             "spool": row["spool"], "profiles": recipe["profiles"],
             "base_family": recipe["base_family"], "base_sha256": recipe["base_sha256"],
             "adapter_sha256": recipe["lora_sha256"], "source_version": recipe["source_version"],
             "worker_config_sha256": config_digest,
             "receipt_files": [{"path": str(p), "sha256": sha256_file(p)} for p in receipt_files],
             "bootstrap": bootstrap,
             "previous_guard_release": legacy_guard_release,
             "run_dir": str(run_dir), "log": str(log_path),
             "command": command, "pci_bus_id": device["pci_bus_id"],
             "available_physical_ddr_mib_before_load": device["available_physical_ddr_mib"],
             "owned": True, "state": "launching", "started_at_unix": time.time()}
    write_json_atomic(row_state_path(config, row), state)
    try:
        with log_path.open("xb", buffering=0) as log:
            process = popen(command, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            cwd=str(config["root"]),
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                                 "PYTHONPATH": os.pathsep.join([
                                     str(config["root"]),
                                     "/home/debian/ac922-vllm/venv/lib/python3.11/site-packages",
                                     os.environ.get("PYTHONPATH", "")])})
    except Exception:
        state.update({"state": "launch_failed", "updated_at_unix": time.time()})
        write_json_atomic(row_state_path(config, row), state)
        raise
    state.update({"guard_pid": process.pid, "state": "starting"})
    write_json_atomic(row_state_path(config, row), state)
    try:
        ready = _wait_worker_ready(row, config, recipe, timeout_s,
                                   devices_fn=devices_fn, ddr_fn=ddr_fn,
                                   guard_process=process, guard_log=log_path)
    except Exception as exc:
        state.update({"state": "startup_failed",
                      "startup_error": f"{type(exc).__name__}: {str(exc)[:2000]}",
                      "updated_at_unix": time.time()})
        write_json_atomic(row_state_path(config, row), state)
        raise
    state.update({"state": "ready", "daemon_pid": ready.get("pid"),
                  "loaded_source_sha256": ready.get("source_version"),
                  "pci_bus_id": ready.get("pci_bus_id"),
                  "available_physical_ddr_mib_after_load": ready.get("available_physical_ddr_mib"),
                  "ready_at_unix": time.time()})
    write_json_atomic(row_state_path(config, row), state)
    return {**ready, "action": "started", "owned_by_operations": True,
            "run_dir": str(run_dir), "guard_pid": process.pid}


def _api_command(config: dict[str, Any], *args: str) -> list[str]:
    script, _ = _api_paths(config)
    python = str(config["workers"].get("api_python") or sys.executable)
    return [python, str(script), *args, "--root", str(config["root"]),
            "--legacy-root", str(config["legacy_root"]),
            "--config", str(config["root"] / "config" / "service.json")]


def _start_api(config: dict[str, Any], timeout_s: int,
               popen=subprocess.Popen) -> dict[str, Any]:
    script, pid_file = _api_paths(config)
    if not script.is_file():
        raise FileNotFoundError(f"unified API implementation is missing: {script}")
    try:
        health = api_health(config)
        if (health.get("service_id") != API_SERVICE_ID
                or health.get("root") != str(config["root"])
                or int(health.get("port", -1)) != _api_port(config)):
            raise OperationsError("API port is occupied by a different service")
        owned, state = api_is_owned(config)
        ready, requested = profile_ready_count(health)
        if (not owned or health.get("ready", True) is not True
                or (ready is not None and requested is not None and ready != requested)):
            raise OperationsError("an API is already listening but its owned identity/readiness is not proven")
        return {"state": "ready", "action": "already-ready", "pid": state.get("pid"),
                "health": public_api_summary(health)}
    except URLError:
        pass
    except ConnectionError:
        pass
    except OSError:
        pass
    if port_is_open(_api_port(config)):
        raise OperationsError("API port is occupied without a verified unified API process")
    log_path = config["root"] / "logs" / "api.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab", buffering=0) as log:
        process = popen(_api_command(config), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, cwd=str(config["root"]))
    deadline = time.monotonic() + timeout_s
    last_error = "API health has not returned"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise OperationsError(f"unified API exited with {process.returncode}; inspect {log_path}")
        try:
            state = read_json(pid_file)
            pid = int(state["pid"])
            owned = (Path(state.get("root", "")).resolve() == config["root"]
                     and int(state.get("port", -1)) == _api_port(config)
                     and process_matches(pid, str(script)))
            if owned:
                health = api_health(config)
                ready, requested = profile_ready_count(health)
                if (health.get("service_id") == API_SERVICE_ID
                        and health.get("root") == str(config["root"])
                        and int(health.get("port", -1)) == _api_port(config)
                        and health.get("ready", True) is True
                        and (ready is None or requested is None or ready == requested)):
                    return {"state": "ready", "action": "started", "pid": pid,
                            "launcher_pid": process.pid,
                            "health": public_api_summary(health)}
                last_error = "API is live but reports incomplete worker readiness"
        except Exception as exc:
            last_error = f"API not ready: {type(exc).__name__}"
        time.sleep(1)
    raise TimeoutError(f"unified API did not become ready within {timeout_s}s: {last_error}")


def status(config: dict[str, Any], devices_fn=gpu_inventory) -> dict[str, Any]:
    try:
        devices = devices_fn()
        inventory_error = None
    except Exception as exc:
        devices = {}
        inventory_error = str(exc)
    try:
        live_ddr = ddr_available_mib()
        ddr_error = None
    except Exception as exc:
        live_ddr = None
        ddr_error = str(exc)
    rows = []
    for row in ordered_workers(config):
        item = get_worker_status(row, config, devices.get(int(row["gpu"])))
        device = devices.get(int(row["gpu"]))
        safety_problems: list[str] = []
        if device is not None:
            limits = config["workers"].get("limits", {})
            if device.get("uuid") != row["uuid"]:
                safety_problems.append("live UUID differs from config")
            if device.get("temperature_c") is None or float(device["temperature_c"]) >= float(limits.get("temperature_c", 65)):
                safety_problems.append("temperature is unknown or above configured limit")
            if device.get("free_mib") is None or float(device["free_mib"]) < float(limits.get("min_free_gpu_mib", 256)):
                safety_problems.append("free GPU memory is unknown or below configured floor")
            if device.get("ecc_uncorrected_volatile") is None or int(device["ecc_uncorrected_volatile"]) != 0:
                safety_problems.append("uncorrected volatile ECC is unknown or nonzero")
            if device.get("power_limit_w") is None or float(device["power_limit_w"]) > float(limits.get("power_limit_w", 300)):
                safety_problems.append("power limit is unknown or above configured maximum")
            try:
                item["pci_bus_id"] = normalized_bdf(str(device["pci_bus_id"]))
            except (KeyError, ValueError):
                safety_problems.append("PCI BDF is missing or invalid")
        else:
            safety_problems.append("live GPU identity is unavailable")
        if live_ddr is None:
            safety_problems.append("physical DDR availability is unavailable")
        else:
            item["available_physical_ddr_mib"] = live_ddr
            if live_ddr < int(config["workers"].get("limits", {}).get("min_free_physical_ddr_mib", 8192)):
                safety_problems.append("physical DDR is below configured floor")
        if ddr_error:
            item["ddr_error"] = ddr_error
        if safety_problems:
            item["safety_problems"] = safety_problems
            if item.get("state") == "ready":
                item["state"] = "safety-blocked"
        rows.append(item)
    shared = gpu2_status(config)
    registry = gpu2_registry_status(config)
    api = api_status(config)
    ready_count = sum(row["state"] == "ready" for row in rows)
    shared_ready = shared["state"] in ("ready", "busy")
    state = ("ready" if ready_count == len(rows) and shared_ready
             and registry["state"] == "ready" and api["state"] == "ready" else "partial")
    report: dict[str, Any] = {"state": state, "ready_workers": ready_count,
                              "requested_workers": len(rows), "workers": rows,
                              "shared_gpu2": shared, "gpu2_operations": registry, "api": api}
    if inventory_error:
        report["gpu_inventory_error"] = inventory_error
    return report


def _drain_api(config: dict[str, Any], timeout_s: int,
               run=subprocess.run) -> dict[str, Any]:
    script, state_path = _api_paths(config)
    owned, state = api_is_owned(config)
    if not owned or state is None:
        raise OperationsError("cannot prove the unified API process from var/api.json; leaving all actors running")
    # The API CLI owns token handling. Ops never opens, copies, or logs the token.
    command = _api_command(config, "drain")
    result = run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                 stderr=subprocess.PIPE, text=True, timeout=min(timeout_s, 120),
                 cwd=str(config["root"]))
    if result.returncode != 0:
        raise OperationsError("API-local drain command failed; actors remain running")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        health = api_health(config)
        active = health.get("active_jobs")
        queued = health.get("queued_jobs")
        if type(active) is not int or type(queued) is not int:
            raise OperationsError("API health omitted active_jobs/queued_jobs; actors remain running")
        if active < 0 or queued < 0:
            raise OperationsError("API health returned invalid queue counts")
        if health.get("draining") is True and active == 0 and queued == 0:
            return {"state": "drained", "active_jobs": 0, "queued_jobs": 0}
        time.sleep(2)
    raise TimeoutError("API did not drain to zero active and queued jobs; actors remain running")


def _worker_needs_reconcile(row: dict[str, Any], config: dict[str, Any]) -> bool:
    """Classify a live actor before deciding whether API drain is required."""
    path = Path(row["socket"])
    if not path.exists():
        return True
    if not path.is_socket():
        raise OperationsError(f"GPU{row['gpu']} socket path is occupied by a non-socket")
    state = load_row_state(config, row)
    health = get_worker_status(row, config)
    recipe = worker_recipe(row, config)
    if _current_actor_matches(row, config, recipe, health):
        return False
    if state and state.get("owned") is True:
        return True
    if row["deployment"] in ADOPT_DEPLOYMENTS and health.get("state") == "ready":
        stats = _socket_stats(row)
        if "source_version" not in stats and "loaded_source_sha256" not in stats:
            return False  # compatible live legacy Ref544 actor; adopt it
        raise OperationsError(f"GPU{row['gpu']} has an unowned generic Ref544 actor that does not match current config")
    if row["deployment"] in UPGRADE_DEPLOYMENTS:
        _validate_legacy_gpu1(row, config)
        return True
    raise OperationsError(f"GPU{row['gpu']} has an unowned actor that does not match current config")


def _stop_api_process(config: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    owned, state = api_is_owned(config)
    if not owned or state is None:
        raise OperationsError("cannot stop API without its verified root/PID/script identity")
    pid = int(state["pid"])
    script, _ = _api_paths(config)
    if not process_matches(pid, str(script)):
        raise OperationsError("API process identity changed after drain; no signal sent")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + min(timeout_s, 120)
    while time.monotonic() < deadline and process_matches(pid, str(script)):
        time.sleep(1)
    if process_matches(pid, str(script)):
        raise TimeoutError("drained API did not exit after SIGTERM")
    if port_is_open(_api_port(config)):
        raise OperationsError("API port remains occupied after owned API exit")
    return {"state": "stopped", "pid": pid}


def _shutdown_owned_worker(row: dict[str, Any], config: dict[str, Any],
                           timeout_s: int) -> dict[str, Any]:
    state = load_row_state(config, row)
    if not state or state.get("owned") is not True:
        return {"id": row["id"], "gpu": row["gpu"], "state": "adopted-left-running"}
    path = Path(row["socket"])
    if not path.is_socket():
        state.update({"state": "offline", "stopped_at_unix": time.time()})
        write_json_atomic(row_state_path(config, row), state)
        return {"id": row["id"], "gpu": row["gpu"], "state": "already-offline"}
    stats = _socket_stats(row)
    expected_pid = state.get("daemon_pid")
    actual_pid = stats.get("pid")
    if type(stats.get("gpu")) is not int or stats.get("gpu") != int(row["gpu"]):
        return {"id": row["id"], "gpu": row["gpu"], "state": "left-running",
                "reason": "worker GPU identity differs from operations state"}
    if _reported_uuid(stats) != row["uuid"]:
        return {"id": row["id"], "gpu": row["gpu"], "state": "left-running",
                "reason": "worker UUID differs from operations state"}
    if expected_pid is not None and actual_pid is not None and int(expected_pid) != int(actual_pid):
        return {"id": row["id"], "gpu": row["gpu"], "state": "left-running",
                "reason": "worker PID differs from operations state"}
    expected_base, expected_adapter = state.get("base_sha256"), state.get("adapter_sha256")
    actual_base, actual_adapter = _asset_hashes(stats)
    if ((expected_base and actual_base != expected_base)
            or (expected_adapter and actual_adapter != expected_adapter)):
        return {"id": row["id"], "gpu": row["gpu"], "state": "left-running",
                "reason": "loaded asset hashes differ from operations state"}
    if _busy(stats):
        return {"id": row["id"], "gpu": row["gpu"], "state": "left-running",
                "reason": "worker still reports an active job after API drain"}
    reply = rpc(path, {"v": 1, "op": "shutdown"}, timeout=5)
    if reply.get("ok") is not True:
        return {"id": row["id"], "gpu": row["gpu"], "state": "left-running",
                "reason": "worker refused clean shutdown"}
    if not _wait_socket_closed(path, timeout_s):
        return {"id": row["id"], "gpu": row["gpu"], "state": "draining",
                "reason": "worker did not close its socket before timeout"}
    state.update({"state": "stopped", "stopped_at_unix": time.time()})
    write_json_atomic(row_state_path(config, row), state)
    return {"id": row["id"], "gpu": row["gpu"], "state": "stopped"}


def stop(config: dict[str, Any], timeout_s: int,
         run=subprocess.run) -> dict[str, Any]:
    drain = _drain_api(config, timeout_s, run=run)
    outcomes: list[dict[str, Any]] = []
    # Never stop adopted GPU0/GPU3 or the existing GPU2 guardian. Stop only
    # managed actors whose persistent receipt says operations launched them.
    managed = [row for row in ordered_workers(config) if row["deployment"] not in ADOPT_DEPLOYMENTS]
    for row in reversed(managed):
        outcomes.append(_shutdown_owned_worker(row, config, min(timeout_s, 180)))
    failures = [row for row in outcomes if row["state"] not in ("stopped", "already-offline", "adopted-left-running")]
    api_stopped: dict[str, Any] = {"state": "left-running"}
    if not failures:
        owned, api_state = api_is_owned(config)
        if owned and api_state:
            pid = int(api_state["pid"])
            script, _ = _api_paths(config)
            if not process_matches(pid, str(script)):
                api_stopped = {"state": "left-running", "reason": "API PID no longer matches the verified script"}
            else:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + min(timeout_s, 120)
                while time.monotonic() < deadline and process_matches(pid, str(script)):
                    time.sleep(1)
                if process_matches(pid, str(script)):
                    api_stopped = {"state": "draining", "pid": pid}
                else:
                    api_stopped = {"state": "stopped", "pid": pid}
        else:
            api_stopped = {"state": "already-offline"}
    final = "stopped" if not failures and api_stopped["state"] in ("stopped", "already-offline") else "partial"
    return {"state": final, "drain": drain, "workers": outcomes,
            "api": api_stopped,
            "shared_gpu2": "left running under its existing guardian",
            "adopted_gpu0_gpu3": "left running; operations does not own these actors",
            "normal_host_shutdown": "not performed; parent runs it after accepted work and drained services"}


def drain(config: dict[str, Any], timeout_s: int,
          run=subprocess.run) -> dict[str, Any]:
    result = _drain_api(config, timeout_s, run=run)
    return {"state": "drained", "api": result,
            "workers": "left running", "shared_gpu2": "left running"}


@contextlib.contextmanager
def operations_lock(root: Path, action: str) -> Iterator[None]:
    path = Path(root) / "var" / "operations.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+")
    try:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise OperationsError(f"another operations command holds {path}") from exc
        stream.seek(0)
        stream.truncate()
        stream.write(f"{action} pid={os.getpid()} started_unix={time.time():.3f}\n")
        stream.flush()
        yield
    finally:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


def start(config: dict[str, Any], timeout_s: int,
          devices_fn=gpu_inventory, ddr_fn=ddr_available_mib,
          popen=subprocess.Popen, run=subprocess.run) -> dict[str, Any]:
    registry = install_gpu2_registry(config)
    api_port_open = port_is_open(_api_port(config))
    api_restarted = False
    if api_port_open:
        health = api_health(config)
        owned, _ = api_is_owned(config)
        if (not owned or health.get("service_id") != API_SERVICE_ID
                or health.get("root") != str(config["root"])
                or int(health.get("port", -1)) != _api_port(config)):
            raise OperationsError("API port is occupied by an unverified service; no service was stopped")
        needs_reconcile = (health.get("ready") is not True or
                           any(_worker_needs_reconcile(row, config)
                               for row in ordered_workers(config)))
        if needs_reconcile or health.get("draining") is True:
            drained = _drain_api(config, timeout_s, run=run)
            stopped = _stop_api_process(config, timeout_s)
            api_restarted = True
        else:
            drained = None
            stopped = None
    else:
        drained = None
        stopped = None

    shared = ensure_gpu2(config, timeout_s, run=run)
    outcomes: list[dict[str, Any]] = []
    ordered = ordered_workers(config)
    for row in ordered:
        outcome = start_one(row, config, timeout_s, devices_fn=devices_fn,
                            ddr_fn=ddr_fn, popen=popen)
        outcomes.append(outcome)

    api = _start_api(config, min(timeout_s, 120), popen=popen)
    health = api_health(config)
    ready, requested = profile_ready_count(health)
    if ready is not None and requested is not None and ready != requested:
        raise OperationsError("unified API became unhealthy after launch; worker actors remain available for recovery")
    return {"state": "ready", "workers": outcomes, "shared_gpu2": shared,
            "api": api, "health": public_api_summary(health),
            "gpu2_registry": registry,
            "api_restarted_after_drain": api_restarted,
            "drain": drained, "api_stop": stopped,
            "startup_order": "trusted GPU2 operation registration, existing GPU2 guardian reuse/start, live actor adoption, serial guarded model loads, API last",
            "gpu_loads_serialized": True}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "start", "status", "drain", "stop"))
    parser.add_argument("--root", type=Path, default=SERVICE_ROOT)
    parser.add_argument("--legacy-root", type=Path)
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--plan", action="store_true", help="show a CPU-only plan and make no changes")
    parser.add_argument("--no-gpu", action="store_true", help="alias for --plan; performs no GPU or service operation")
    args = parser.parse_args(argv)
    if not 1 <= args.timeout_s <= 7200:
        parser.error("--timeout-s must be from 1 to 7200")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_configuration(args.root, args.legacy_root)
        if args.command == "plan" or args.plan or args.no_gpu:
            print(json.dumps(build_plan(config), ensure_ascii=False, indent=2))
            return 0
        if args.command == "status":
            report = status(config)
        else:
            with operations_lock(config["root"], args.command):
                if args.command == "start":
                    report = start(config, args.timeout_s)
                elif args.command == "drain":
                    report = drain(config, args.timeout_s)
                else:
                    report = stop(config, args.timeout_s)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        expected = {"start": "ready", "status": "ready", "drain": "drained", "stop": "stopped"}.get(args.command)
        return 0 if report.get("state") == expected else 2
    except Exception as exc:
        print(json.dumps({"state": "error", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

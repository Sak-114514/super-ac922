"""Policy and RPC helpers for the staged resident conditioning backend."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import threading
from typing import Any


POLICY_SCHEMA = "h3-conditioning-backend-v1"
MANIFEST_SCHEMA = "h3-conditioning-resident-release-v1"
RELEASE_ID = "conditioning-resident-v1"
QUALIFIED_STATUS = "QUALIFIED_PRODUCTION_READY"
RELEASE_RELATIVE = Path("optimizations/conditioning-resident-v1")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH_CACHE: dict[Path, tuple[tuple[int, int, int, int], str]] = {}
_HASH_CACHE_LOCK = threading.RLock()


class ConditioningBackendError(RuntimeError):
    """A policy, release, or resident RPC contract failed closed."""


@dataclass(frozen=True)
class ConditioningBackendPolicy:
    enabled: bool
    release: str
    config_path: Path | None
    config_sha256: str | None
    manifest_path: Path | None
    manifest_sha256: str | None
    sockets: dict[str, str]
    timeout_s: float
    manifest: dict[str, Any] | None
    expected_assets: dict[str, Any]


def sha256_file(path: Path) -> str:
    path = Path(path).expanduser().resolve(strict=True)
    before = path.stat()
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(path)
        if cached is not None and cached[0] == identity:
            return cached[1]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    after = path.stat()
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != identity:
        raise ConditioningBackendError(f"release file changed while hashing: {path}")
    value = digest.hexdigest()
    with _HASH_CACHE_LOCK:
        _HASH_CACHE[path] = (identity, value)
    return value


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConditioningBackendError(f"expected a JSON object: {path}")
    return value


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value.lower()):
        raise ConditioningBackendError(f"{label} must be a lowercase SHA-256 digest")
    return value.lower()


def _asset_record(value: dict[str, Any], label: str) -> dict[str, str]:
    path = value.get("path")
    if not isinstance(path, (str, Path)) or not str(path):
        raise ConditioningBackendError(f"missing asset path for {label}")
    return {"path": str(Path(path).expanduser().resolve(strict=False)),
            "sha256": _sha(value.get("sha256"), f"{label}.sha256")}


def expected_assets_for_profile(service_root: Path, runtime: dict[str, Any],
                                profile: dict[str, Any],
                                assets: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the configured model bindings without rehashing large model files."""
    service_root = Path(service_root)
    configured = _read_object(service_root / "config/assets.json")
    selected_assets = assets or {}
    aliases = profile.get("assets", {})
    selected_base = selected_assets.get("base") or configured.get(aliases.get("base"))
    adapter = configured.get(aliases.get("lora"))
    if not isinstance(selected_base, dict) or not isinstance(adapter, dict):
        raise ConditioningBackendError("profile base or adapter asset is missing")

    base_families: dict[str, dict[str, str]] = {}
    for row in configured.values():
        if isinstance(row, dict) and row.get("family") in ("Ref2VA", "FL2VA"):
            family = str(row["family"])
            if family in base_families:
                raise ConditioningBackendError(f"duplicate configured base family: {family}")
            base_families[family] = _asset_record(row, f"base_families.{family}")
    if set(base_families) != {"Ref2VA", "FL2VA"}:
        raise ConditioningBackendError("both Ref2VA and FL2VA base assets must be configured")

    encoder = runtime.get("encoder", {})
    dit_runtime = runtime.get("dit_runtime", {})
    head_path = encoder.get("mlp_head")
    head_sha = encoder.get("mlp_head_sha256")
    if not head_path or not head_sha:
        raise ConditioningBackendError("runtime asset receipt has no pinned ClipProj head")
    expected = {
        "text_gguf": {"path": encoder.get("text_gguf")},
        "vision_gguf": {"path": encoder.get("vision_gguf")},
        "clipproj": {"path": head_path, "sha256": head_sha},
        "adapter": _asset_record(adapter, "adapter"),
        "base_families": base_families,
        "q4_map": {"path": dit_runtime.get("q4_map"),
                   "sha256": dit_runtime.get("q4_map_sha256")},
    }
    for key in ("text_gguf", "vision_gguf"):
        if not expected[key]["path"]:
            raise ConditioningBackendError(f"runtime asset receipt has no {key} path")
        expected[key]["path"] = str(Path(expected[key]["path"]).expanduser().resolve(strict=False))
    expected["clipproj"] = _asset_record(expected["clipproj"], "clipproj")
    expected["q4_map"] = _asset_record(expected["q4_map"], "q4_map")

    family = str(selected_base.get("family", ""))
    if family not in base_families:
        raise ConditioningBackendError("selected profile uses an unsupported base family")
    selected = _asset_record(selected_base, "selected_base")
    if selected != base_families[family]:
        raise ConditioningBackendError("selected profile base differs from configured family binding")
    expected["selected_base_family"] = family
    expected["selected_base"] = selected
    return expected


def _manifest_files(service_root: Path, manifest: dict[str, Any]) -> dict[str, str]:
    rows = manifest.get("files")
    if not isinstance(rows, dict) or not rows:
        raise ConditioningBackendError("resident release manifest has no files hash map")
    release_root = (Path(service_root) / RELEASE_RELATIVE).resolve(strict=True)
    verified: dict[str, str] = {}
    for relative, digest in rows.items():
        if not isinstance(relative, str) or not relative:
            raise ConditioningBackendError("resident manifest file path is invalid")
        rel_path = Path(relative)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ConditioningBackendError(f"resident manifest path escapes release: {relative}")
        normalized = rel_path.as_posix()
        if normalized.startswith(RELEASE_RELATIVE.as_posix() + "/"):
            normalized = Path(normalized).relative_to(RELEASE_RELATIVE).as_posix()
        expected = _sha(digest, f"files[{relative}]")
        path = (release_root / normalized).resolve(strict=True)
        try:
            path.relative_to(release_root)
        except ValueError as exc:
            raise ConditioningBackendError(f"resident manifest symlink escapes release: {relative}") from exc
        if not path.is_file() or sha256_file(path) != expected:
            raise ConditioningBackendError(f"resident release file hash mismatch: {relative}")
        verified[normalized] = expected

    required = {
        "raw_condition.py", "refiner_client.py", "client.py",
        "python_worker/conditioning_resident.py",
    }
    missing = sorted(name for name in required if name not in verified)
    if missing:
        raise ConditioningBackendError("resident manifest omits integration sources: " + ", ".join(missing))
    if not any(Path(name).name in ("worker-config.json", "worker_config.json")
               for name in verified):
        raise ConditioningBackendError("resident manifest omits worker-config.json")
    native_sources = ("native_encoder/h3_vision_dual_probe_server_dynamic.cpp",
                      "h3_vision_dual_probe_server_dynamic.cpp")
    if not any(name.endswith(native_sources) for name in verified):
        raise ConditioningBackendError("resident manifest omits native encoder source")
    binaries = [name for name in verified
                if (Path(name).suffix.lower() in (".so", ".dylib", ".bin")
                    or (not Path(name).suffix
                        and any(token in Path(name).name.lower()
                                for token in ("encoder", "server"))))]
    if not binaries:
        raise ConditioningBackendError("resident manifest omits a native encoder binary")
    return verified


def _validate_manifest_assets(manifest: dict[str, Any], expected: dict[str, Any]) -> None:
    actual = manifest.get("assets")
    if not isinstance(actual, dict):
        raise ConditioningBackendError("resident manifest has no model asset bindings")
    for key in ("text_gguf", "vision_gguf"):
        row = actual.get(key)
        if not isinstance(row, dict):
            raise ConditioningBackendError(f"resident manifest is missing {key}")
        path = str(Path(str(row.get("path", ""))).expanduser().resolve(strict=False))
        if path != expected[key]["path"]:
            raise ConditioningBackendError(f"resident {key} path differs from runtime assets")
        _sha(row.get("sha256"), f"assets.{key}.sha256")
    for key in ("clipproj", "adapter", "q4_map"):
        try:
            actual_record = _asset_record(actual.get(key, {}), f"assets.{key}")
        except (AttributeError, TypeError) as exc:
            raise ConditioningBackendError(f"resident manifest is missing {key}") from exc
        if actual_record != expected[key]:
            raise ConditioningBackendError(f"resident {key} differs from configured runtime asset")
    actual_bases = actual.get("base_families")
    if not isinstance(actual_bases, dict):
        raise ConditioningBackendError("resident manifest has no base_families")
    for family in ("Ref2VA", "FL2VA"):
        if _asset_record(actual_bases.get(family, {}), f"assets.base_families.{family}") != expected["base_families"][family]:
            raise ConditioningBackendError(f"resident {family} base differs from configured asset")


def _validate_worker_config(service_root: Path, files: dict[str, str],
                            expected: dict[str, Any]) -> dict[str, Any]:
    release_root = Path(service_root) / RELEASE_RELATIVE
    relative = next(name for name in files
                    if Path(name).name in ("worker-config.json", "worker_config.json"))
    worker = _read_object(release_root / relative)
    if worker.get("schema") != "h3-conditioning-worker-v1":
        raise ConditioningBackendError("resident worker config schema is unsupported")
    profiles = worker.get("profiles")
    if not isinstance(profiles, dict):
        raise ConditioningBackendError("resident worker config has no profile bindings")
    profile_ids = {"larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768"}
    if set(profiles) != profile_ids:
        raise ConditioningBackendError("resident worker config must bind exactly the four canonical profiles")
    service_config_path = Path(service_root) / "config/service.json"
    service_config = _read_object(service_config_path)
    if (str(Path(str(worker.get("service_root", ""))).resolve(strict=False))
            != str(Path(str(service_config.get("target_server_root", ""))).resolve(strict=False))
            or str(Path(str(worker.get("legacy_root", ""))).resolve(strict=False))
            != str(Path(str(service_config.get("legacy_runtime_root", ""))).resolve(strict=False))):
        raise ConditioningBackendError("resident worker roots differ from current service params")
    q4_maps = worker.get("q4_maps", {})
    for family, map_key in (("Ref2VA", "ref2va"), ("FL2VA", "fl2va")):
        if (str(Path(str(q4_maps.get(map_key, ""))).resolve(strict=False))
                != expected["q4_map"]["path"]):
            raise ConditioningBackendError(f"resident worker {family} Q4 map differs from release asset")
    assets_json = _read_object(Path(service_root) / "config/assets.json")
    for profile_id in sorted(profile_ids):
        profile = _read_object(Path(service_root) / "config/profiles" / f"{profile_id}.json")
        aliases = profile.get("assets", {})
        base_asset = assets_json.get(aliases.get("base"), {})
        family = str(base_asset.get("family", ""))
        family_asset = expected["base_families"].get(family)
        record = profiles[profile_id]
        if (family_asset is None
                or record.get("base_family") != family
                or record.get("base_sha256") != family_asset["sha256"]
                or str(Path(str(record.get("gguf", ""))).resolve(strict=False))
                != family_asset["path"]
                or str(Path(str(record.get("q4_map", ""))).resolve(strict=False))
                != expected["q4_map"]["path"]):
            raise ConditioningBackendError(f"resident worker profile binding differs: {profile_id}")
    return worker


def load_backend_policy(service_root: Path, runtime: dict[str, Any],
                        profile: dict[str, Any], assets: dict[str, Any] | None = None,
                        *, config_path: Path | None = None,
                        manifest_path: Path | None = None,
                        legacy_root: Path | None = None) -> ConditioningBackendPolicy:
    """Load a fail-closed route policy. Missing or disabled policy stays legacy."""
    service_root = Path(service_root).resolve()
    config_path = Path(config_path) if config_path else service_root / "config/conditioning_backend.json"
    if not config_path.is_file():
        return ConditioningBackendPolicy(False, RELEASE_ID, None, None, None, None,
                                          {}, 900.0, None, {})
    policy = _read_object(config_path)
    if policy.get("schema") != POLICY_SCHEMA or type(policy.get("enabled")) is not bool:
        raise ConditioningBackendError("conditioning backend policy schema/enabled flag is invalid")
    config_sha = sha256_file(config_path)
    release = policy.get("release")
    if policy["enabled"] is False:
        return ConditioningBackendPolicy(False, release or RELEASE_ID,
                                          config_path.resolve(), config_sha,
                                          None, None, {}, 900.0, None, {})
    if release != RELEASE_ID:
        raise ConditioningBackendError("conditioning backend release is not supported")

    sockets = policy.get("sockets")
    if (not isinstance(sockets, dict)
            or set(sockets) != {"encoder", "python"}
            or any(not isinstance(sockets[key], str) or not Path(sockets[key]).is_absolute()
                   for key in sockets)):
        raise ConditioningBackendError("enabled conditioning policy requires encoder/python socket paths")
    timeout_s = policy.get("timeout_s")
    if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0):
        raise ConditioningBackendError("conditioning timeout_s must be a positive finite number")
    manifest_sha = _sha(policy.get("manifest_sha256"), "manifest_sha256")
    manifest_path = Path(manifest_path) if manifest_path else service_root / RELEASE_RELATIVE / "MANIFEST.json"
    manifest_path = manifest_path.resolve(strict=True)
    if sha256_file(manifest_path) != manifest_sha:
        raise ConditioningBackendError("resident release manifest SHA differs from policy")
    manifest = _read_object(manifest_path)
    if (manifest.get("schema") != MANIFEST_SCHEMA
            or manifest.get("release") != release
            or manifest.get("status") != QUALIFIED_STATUS):
        raise ConditioningBackendError("resident release manifest is not qualified for production")
    expected_assets = expected_assets_for_profile(service_root, runtime, profile, assets)
    _validate_manifest_assets(manifest, expected_assets)
    verified_files = _manifest_files(service_root, manifest)
    worker_config = _validate_worker_config(service_root, verified_files, expected_assets)
    if (legacy_root is not None
            and Path(legacy_root).resolve(strict=False)
            != Path(str(worker_config["legacy_root"])).resolve(strict=False)):
        raise ConditioningBackendError("resident worker legacy root differs from current prepare params")
    # Keep verified content in memory so request identity records the exact release inputs.
    manifest = dict(manifest)
    manifest["_verified_files"] = verified_files
    manifest["_worker_config"] = worker_config
    return ConditioningBackendPolicy(True, release, config_path.resolve(), config_sha,
                                      manifest_path, manifest_sha,
                                      {key: str(Path(value).resolve(strict=False))
                                       for key, value in sockets.items()},
                                      float(timeout_s), manifest, expected_assets)


def rpc_once(socket_path: str | Path, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Send one newline-delimited JSON request. There is deliberately no retry."""
    payload = json.dumps(request, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).encode("utf-8") + b"\n"
    if len(payload) > (1 << 20):
        raise ConditioningBackendError("conditioning RPC request exceeds 1 MiB")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_s)
        client.connect(str(socket_path))
        client.sendall(payload)
        received = bytearray()
        while b"\n" not in received:
            chunk = client.recv(65536)
            if not chunk:
                raise ConditioningBackendError("conditioning RPC closed before its response")
            received.extend(chunk)
            if len(received) > (1 << 20):
                raise ConditioningBackendError("conditioning RPC response exceeds 1 MiB")
    try:
        response = json.loads(bytes(received).split(b"\n", 1)[0])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConditioningBackendError("conditioning RPC returned invalid JSON") from exc
    if not isinstance(response, dict) or response.get("v") != 1:
        raise ConditioningBackendError("conditioning RPC response has the wrong protocol version")
    if response.get("ok") is not True:
        raise ConditioningBackendError(str(response.get("error", "conditioning RPC failed")))
    return response


def _require_ready(response: dict[str, Any], endpoint: str, operation: str) -> None:
    expected_op = "ping_result" if operation == "ping" else "stats_result"
    if response.get("op") != expected_op or response.get("stage") != "ready":
        raise ConditioningBackendError(f"resident {endpoint} {operation} is not ready")


def check_backend_ready(policy: ConditioningBackendPolicy, profile: dict[str, Any],
                        runtime: dict[str, Any]) -> None:
    """Require both resident actors to identify the selected assets before use."""
    if not policy.enabled or policy.manifest is None:
        raise ConditioningBackendError("resident conditioning route is not enabled")
    profile_id = str(profile["id"])
    expected = policy.expected_assets
    encoder_expected = expected
    encoder_responses = []
    for operation in ("ping", "stats"):
        response = rpc_once(policy.sockets["encoder"], {"v": 1, "op": operation}, policy.timeout_s)
        _require_ready(response, "encoder", operation)
        if (response.get("tap_layer") != 24 or response.get("weights_loaded") is not True
                or response.get("residency") != "resident"):
            raise ConditioningBackendError("resident encoder identity/readiness is incomplete")
        model_paths = response.get("model_paths", {})
        if (Path(str(model_paths.get("llm", ""))).resolve(strict=False)
                != Path(encoder_expected["text_gguf"]["path"])
                or Path(str(model_paths.get("vision", ""))).resolve(strict=False)
                != Path(encoder_expected["vision_gguf"]["path"])):
            raise ConditioningBackendError("resident encoder GGUF paths differ from release assets")
        encoder_responses.append(response)

    python_responses = []
    base_family = expected["selected_base_family"]
    expected_base = expected["selected_base"]
    expected_head = expected["clipproj"]["sha256"]
    expected_adapter = expected["adapter"]["sha256"]
    for operation in ("ping", "stats"):
        request = {"v": 1, "op": operation}
        if operation == "ping":
            request["profile_id"] = profile_id
        response = rpc_once(policy.sockets["python"], request, policy.timeout_s)
        _require_ready(response, "python", operation)
        profile_state = response.get("profiles", {}).get(profile_id, {})
        if (response.get("ready") is not True or response.get("mlp_ready") is not True
                or response.get("gpu_ready") is not True
                or response.get("device_mode") != "cuda"
                or response.get("head_sha256", response.get("head_sha")) != expected_head
                or response.get("adapter_sha256", response.get("adapter_sha")) != expected_adapter
                or profile_state.get("ready") is not True
                or profile_state.get("base_family") != base_family
                or profile_state.get("base_sha256") != expected_base["sha256"]):
            raise ConditioningBackendError("resident Python worker identity/readiness differs from profile assets")
        python_responses.append(response)
    del encoder_responses, python_responses


def build_encode_request(prompt_file: Path, out_prefix: Path,
                         images: list[str | Path]) -> dict[str, Any]:
    ordered = [Path(image).expanduser().resolve(strict=False) for image in images]
    if len(ordered) > 4 or any(not path.is_absolute() for path in ordered):
        raise ConditioningBackendError("encoder requires zero to four absolute ordered image paths")
    return {"v": 1, "op": "encode",
            "prompt_file": str(Path(prompt_file).expanduser().resolve(strict=False)),
            "out_prefix": str(Path(out_prefix).expanduser().resolve(strict=False)),
            "images": [str(path) for path in ordered]}


def build_mlp_request(tap: Path, out_dir: Path,
                      inputs_manifest: Path | None = None) -> dict[str, Any]:
    request: dict[str, Any] = {
        "v": 1, "op": "mlp",
        "tap": str(Path(tap).expanduser().resolve(strict=False)),
        "out_dir": str(Path(out_dir).expanduser().resolve(strict=False)),
        "chunk_rows": 64,
    }
    if inputs_manifest is not None:
        request["inputs_manifest"] = str(Path(inputs_manifest).expanduser().resolve(strict=False))
    return request


def build_refiner_request(profile_id: str, bundle: Path, output_dir: Path) -> dict[str, Any]:
    return {"v": 1, "op": "refiner", "profile_id": profile_id,
            "bundle": str(Path(bundle).expanduser().resolve(strict=False)),
            "output_dir": str(Path(output_dir).expanduser().resolve(strict=False))}


def load_cli_backend(service_root: Path, legacy_root: Path,
                     profile_id: str) -> tuple[ConditioningBackendPolicy, dict[str, Any], dict[str, Any]]:
    """Resolve only JSON bindings for a client process; model files are not rehashed."""
    service_root = Path(service_root).resolve()
    legacy_root = Path(legacy_root)
    runtime = _read_object(legacy_root / "conditioning/runtime_assets.json")
    profile = _read_object(service_root / "config/profiles" / f"{profile_id}.json")
    if profile.get("id") != profile_id:
        raise ConditioningBackendError("selected profile id differs from its profile file")
    config_assets = _read_object(service_root / "config/assets.json")
    policy = load_backend_policy(service_root, runtime, profile, config_assets,
                                 legacy_root=legacy_root)
    return policy, runtime, profile


def run_ready_rpc(policy: ConditioningBackendPolicy, profile: dict[str, Any],
                  runtime: dict[str, Any], endpoint: str,
                  request: dict[str, Any]) -> dict[str, Any]:
    check_backend_ready(policy, profile, runtime)
    socket_key = "encoder" if endpoint == "encoder" else "python"
    return rpc_once(policy.sockets[socket_key], request, policy.timeout_s)


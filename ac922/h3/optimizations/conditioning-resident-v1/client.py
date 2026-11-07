"""Small one-request clients for the resident encoder and Python worker."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


SERVICE_ROOT = Path(__file__).resolve().parents[2]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from service.conditioning_backend import (  # noqa: E402
    ConditioningBackendError,
    build_encode_request,
    build_mlp_request,
    build_refiner_request,
    check_backend_ready,
    load_cli_backend,
    rpc_once,
)


def load_enabled_backend(service_root: Path, legacy_root: Path, profile_id: str):
    policy, runtime, profile = load_cli_backend(service_root, legacy_root, profile_id)
    if not policy.enabled:
        raise ConditioningBackendError("resident backend policy is disabled")
    return policy, runtime, profile


def preflight(policy, runtime: dict[str, Any], profile: dict[str, Any]) -> None:
    check_backend_ready(policy, profile, runtime)


def encode(policy, prompt_file: Path, out_prefix: Path,
           images: list[str | Path]) -> dict[str, Any]:
    request = build_encode_request(prompt_file, out_prefix, images)
    return rpc_once(policy.sockets["encoder"], request, policy.timeout_s)


def mlp(policy, tap: Path, out_dir: Path,
        inputs_manifest: Path | None = None) -> dict[str, Any]:
    request = build_mlp_request(tap, out_dir, inputs_manifest)
    return rpc_once(policy.sockets["python"], request, policy.timeout_s)


def refine(policy, profile_id: str, bundle: Path,
           output_dir: Path) -> dict[str, Any]:
    request = build_refiner_request(profile_id, bundle, output_dir)
    response = rpc_once(policy.sockets["python"], request, policy.timeout_s)
    if (response.get("op") != "refiner_result"
            or response.get("profile_id") != profile_id
            or Path(str(response.get("output_dir", ""))).resolve(strict=False)
            != Path(output_dir).resolve(strict=False)):
        raise ConditioningBackendError("resident refiner result does not match the selected request")
    return response


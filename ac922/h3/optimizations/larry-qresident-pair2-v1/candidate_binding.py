"""Private, profile-gated binding of Q-resident FA and Q4 pair2.

Production daemon patch calls :func:`bind_candidates_for_job` inside the
existing ``profile_fastpath.bind_for_job`` scope. The bundle policy is read on
every request. A disabled, profile-incompatible or invalid candidate goes
through the existing callbacks. Pair2 changes only eligible cache-miss views;
the vendored provider keeps the accepted decoder as its pre-launch fallback.
"""
from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Iterator

PACKAGE = Path(__file__).resolve().parent
POLICY_PATH = PACKAGE / "policy.json"
MANIFEST_PATH = PACKAGE / "MANIFEST.json"
SUPPORTED_PROFILES = frozenset({"larry-ref544", "larry-ref768", "larry-t2v544", "larry-t2v768"})
BASE_SHAS = frozenset({
    "9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e",  # Ref2VA Q4
    "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10",  # FL2VA Q4
})
LARRY_V4_600_SHA = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bundle(policy: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema") != "h3-larry-qresident-pair2-bundle-v1":
        return None
    files = manifest.get("files")
    if not isinstance(files, dict):
        return None
    for relative, expected in files.items():
        path = (PACKAGE / relative).resolve(strict=True)
        if not path.is_relative_to(PACKAGE.resolve()):
            return None
        if _sha(path) != expected:
            return None
    if policy.get("manifest_sha256") != _sha(MANIFEST_PATH):
        return None

    def load(relative: str, name: str):
        path = (PACKAGE / relative).resolve(strict=True)
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load candidate module: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    return (
        load("combined_candidate.py", "_h3_prod_pair2_combined_candidate"),
        load("q4_pair2/wiring/pair2_fold_adapter.py", "_h3_prod_pair2_adapter"),
        load("qresident/qresident_binding.py", "_h3_prod_qresident_binding"),
    )


def _fixed_query_group_loader(qresident: Any, receipt: dict[str, Any]):
    """Use the validated SM70 reader for eligible generation tensor shapes."""
    module_name = '_h3_sm70_core_8e2a5117de46ff27'
    expected = '7e51eee5124577539e04c0066260d2b292138e4f3ab039086d3014964ea7df46'
    candidate_path = PACKAGE / 'qresident/artifacts/_h3_sm70_core_8e2a5117de46ff27.cpython-311-powerpc64le-linux-gnu.so'
    route = receipt["fixed_query_group"] = {"status": "original_fallback"}
    try:
        if _sha(candidate_path) != expected:
            raise ValueError("fixed query group binary digest mismatch")
        spec = importlib.util.spec_from_file_location(module_name, candidate_path)
        if spec is None or spec.loader is None:
            raise ImportError(candidate_path)
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)
        if not callable(getattr(candidate, "forward", None)):
            raise TypeError("fixed query group extension lacks forward")
    except (OSError, ValueError, ImportError, RuntimeError, TypeError) as exc:
        route["reason"] = type(exc).__name__
        return None

    route.update(status="loaded", sha256=expected, selected_calls=0, original_calls=0)

    def load_original_and_candidate(path: Path):
        original = qresident._default_candidate_loader(path)

        def forward(q, k, v, scale, key_tile, query_tile):
            if key_tile == 128 and query_tile == 128:
                route["selected_calls"] += 1
                return candidate.forward(q, k, v, scale, key_tile, query_tile)
            route["original_calls"] += 1
            return original.forward(q, k, v, scale, key_tile, query_tile)

        return SimpleNamespace(forward=forward)

    return load_original_and_candidate


def _request_scope(request: Any, profile: str, fastpath_receipt: Any,
                   policy: dict[str, Any]) -> tuple[bool, str]:
    if policy.get("enabled") is not True:
        return False, "candidate_disabled"
    allowed_profiles = policy.get("profiles")
    if (not isinstance(allowed_profiles, list) or not set(allowed_profiles) <= SUPPORTED_PROFILES
            or profile not in allowed_profiles or getattr(request, "profile_id", None) != profile):
        return False, "unsupported_profile"
    if getattr(request, "base_family", None) not in ("ref2va", "fl2va"):
        return False, "unsupported_base_family"
    bases = policy.get("base_sha256_allowlist")
    if not isinstance(bases, list) or not set(bases) <= BASE_SHAS:
        return False, "invalid_base_allowlist"
    if getattr(request, "base_sha256", None) not in bases:
        return False, "unsupported_base_sha"
    expected_family = "ref2va" if profile.startswith("larry-ref") else "fl2va"
    expected_base_sha = ("9ca1aef9f4609a56c2c751484013e1b20fe352f892122e5ab0a428fb95a7956e"
                         if expected_family == "ref2va"
                         else "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10")
    if request.base_family != expected_family or request.base_sha256 != expected_base_sha:
        return False, "profile_base_contract_mismatch"
    if getattr(request, "lora_sha256", None) != policy.get("lora_sha256") or policy.get("lora_sha256") != LARRY_V4_600_SHA:
        return False, "unsupported_lora_sha"
    if getattr(request, "task", None) not in ("Ref2V", "T2V"):
        return False, "unsupported_task_family"
    if ((request.task == "Ref2V" and (request.base_family != "ref2va"
                                      or request.conditioning_mode != "reference_images"))
            or (request.task == "T2V" and (request.base_family != "fl2va"
                                             or request.conditioning_mode != "text_only"))):
        return False, "task_conditioning_base_contract_mismatch"
    if (not isinstance(fastpath_receipt, dict)
            or fastpath_receipt.get("release") != policy.get("accepted_fastpath_release")
            or fastpath_receipt.get("variant") != policy.get("accepted_fastpath_variant")):
        return False, "accepted_fastpath_receipt_mismatch"
    return True, "eligible_operator_gates"


@contextmanager
def bind_candidates_for_job(*, service_root: Path, profile: str, request: Any,
                            request_file: Path, service: dict[str, Any], support: Any,
                            fastpath_receipt: Any, sampler_path: Path,
                            sampler_sha256: str) -> Iterator[dict[str, Any]]:
    """Bind the pair only after the existing route-B fast path is active.

    Geometry, steps, Q/K/V shapes, dtypes, strides, stream, scale and device
    safety are left to the accepted request validator and the measured
    per-operator gates. This keeps other legal recipe geometry out of a hard
    code branch while preserving an exact profile/base/LoRA allowlist.
    """
    try:
        policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        yield {"mode": "baseline", "reason": "candidate_policy_missing_or_invalid"}
        return
    if policy.get("schema") != "h3-larry-qresident-pair2-policy-v1":
        yield {"mode": "baseline", "reason": "candidate_policy_schema_mismatch"}
        return
    eligible, reason = _request_scope(request, profile, fastpath_receipt, policy)
    if not eligible:
        yield {"mode": "baseline", "reason": reason}
        return
    if (getattr(support, "ROUTE", None) != "B"
            or not getattr(support, "FOLD_LORA", False)
            or getattr(support, "FA1_MODULE", None) is None
            or support.FA1_SHA256 != support.FA1_SHA256_EXPECTED):
        yield {"mode": "baseline", "reason": "route_b_or_fa1_identity_mismatch"}
        return
    source_path = Path(sampler_path).resolve(strict=True)
    if _sha(source_path) != sampler_sha256 or sampler_sha256 != policy.get("sampler_sha256"):
        yield {"mode": "baseline", "reason": "accepted_sampler_source_sha_mismatch"}
        return
    if profile not in policy.get("profiles", []):
        yield {"mode": "baseline", "reason": "profile_not_enabled_by_candidate_policy"}
        return
    try:
        bundle = _bundle(policy)
    except Exception:
        yield {"mode": "baseline", "reason": "candidate_bundle_invalid"}
        return
    if bundle is None:
        yield {"mode": "baseline", "reason": "candidate_bundle_hash_mismatch"}
        return
    combined, pair2, qresident = bundle

    installation = None
    receipt = {"mode": "qresident_pair2", "profile": profile,
               "base_family": request.base_family, "geometry": [request.width, request.height],
               "frames": request.frames, "fps": request.fps, "steps": request.steps,
               "references": request.reference_count,
               "sampler_sha256": sampler_sha256,
               "candidate_manifest_sha256": _sha(MANIFEST_PATH)}
    provider_factory = functools.partial(
        combined.make_resident_pair2_q4_provider, pair2_adapter=pair2, enabled=True)
    try:
        installation = combined.install_q4_provider_on_resident_service(
            service, provider_factory, sampler_fingerprint=sampler_sha256)
    except Exception:
        yield {"mode": "baseline", "reason": "q4_closure_install_rejected"}
        return
    module_loader = None
    if policy.get("fixed_query_group_enabled") is True:
        module_loader = _fixed_query_group_loader(qresident, receipt)
    qresident_context = qresident.bind_qresident_for_job(
            support, enabled=True, expected_device_index=0,
            candidate_path=PACKAGE / "qresident/artifacts/_h3_flashattn_qresident_fullv2.cpython-311-powerpc64le-linux-gnu.so",
            receipt=fastpath_receipt,
            module_loader=module_loader,
        )
    try:
        qresident_context.__enter__()
    except Exception:
        installation.rollback()
        yield {"mode": "baseline", "reason": "qresident_binding_rejected"}
        return
    try:
        yield receipt
    except BaseException as exc:
        qresident_context.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        qresident_context.__exit__(None, None, None)
    finally:
        try:
            receipt["qresident"] = dict(fastpath_receipt.get("qresident", {}))
            summary = getattr(installation.installed, "summary", None)
            try:
                receipt["q4_pair2"] = summary() if callable(summary) else {"status": "no_summary"}
            except Exception as exc:
                receipt["q4_pair2"] = {"status": "summary_error", "error_type": type(exc).__name__}
        finally:
            installation.rollback()

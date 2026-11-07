"""Default-off, per-call Q-resident FA adapter for the existing FA1 ABI.

This is a private integration candidate. It never imports Torch or loads a
module at import time. Bind it inside profile_fastpath.bind_for_job; the
existing fold_fa1_support.dispatch_flash then sees a module with the same
forward(q, k, v, scale, key_tile, query_tile) method.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import importlib.util
import math
from pathlib import Path
import threading
from typing import Any, Callable, Iterator
import uuid


DEFAULT_ENABLED = False
MODULE_NAME = "_h3_flashattn_qresident_fullv2"
CANDIDATE_FILENAME = MODULE_NAME + ".cpython-311-powerpc64le-linux-gnu.so"
CANDIDATE_SHA256 = "cc9a214b9f509a3d6f39a54c4498fcd290d521685b45a9f5116fe489dd45cff3"
BASELINE_FA1_SHA256 = "9d4263f5496fb2f7ab1f84a19709ba2d9039456b5035f812231046e32cf830bd"
DEFAULT_CANDIDATE_PATH = Path(__file__).resolve().parent / "artifacts" / CANDIDATE_FILENAME
REQUIRED_ROUTE = "B"
REQUIRED_BATCH = 1
# Only H56 has been compared on the guarded device path. H1 remains on FA1
# until it has its own real-device numerical validation.
SUPPORTED_HEADS = frozenset((56,))
HEAD_DIM = 128
REQUIRED_KEY_TILE = 128
REQUIRED_QUERY_TILE = 128
PRODUCTION_KV_SCALE = 1.0 / 128.0
PRODUCTION_SCALE = (HEAD_DIM ** -0.5) / PRODUCTION_KV_SCALE

_BIND_LOCK = threading.RLock()
_CURRENT: ContextVar["_Activation | None"] = ContextVar("qresident_activation", default=None)
_LEASES: dict[int, "_Lease"] = {}


@dataclass
class _Activation:
    lease: "_Lease"
    receipt: dict[str, Any]
    expected_device_index: int | None
    route_getter: Callable[[], str]
    scope_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    lock: threading.Lock = field(default_factory=threading.Lock)
    candidate_calls: int = 0
    fallback_calls: int = 0
    candidate_errors: int = 0


@dataclass
class _Lease:
    support: Any
    original_module: Any
    original_metadata: dict[str, Any]
    candidate_module: Any | None
    candidate_sha256: str | None
    candidate_path: str
    bind_fallback_reason: str | None
    proxy: "QResidentModuleProxy | None" = None
    refcount: int = 0
    orphan_calls: int = 0
    orphan_records: list[dict[str, Any]] = field(default_factory=list)


class QResidentModuleProxy:
    """The existing route-B module ABI with a conservative per-call gate."""

    def __init__(self, lease: _Lease):
        self._lease = lease
        self._lock = threading.Lock()

    def forward(self, q: Any, k: Any, v: Any, scale: float,
                key_tile: int = 0, query_tile: int = 64) -> Any:
        activation = _CURRENT.get()
        if activation is None or activation.lease is not self._lease:
            orphan={
                "decision":"baseline_fallback",
                "fallback_reason":"no_active_qresident_scope",
                "candidate_sha256":self._lease.candidate_sha256,
                "baseline_fa1_sha256":self._lease.original_metadata["FA1_SHA256"],
                "q_shape":_shape_of(q),"k_shape":_shape_of(k),"v_shape":_shape_of(v),
                "scale":_safe_float(scale),"key_tile":_safe_int(key_tile),"query_tile":_safe_int(query_tile),
            }
            with self._lock:
                self._lease.orphan_calls+=1
                self._lease.orphan_records.append(orphan)
            return self._lease.original_module.forward(
                q, k, v, scale, key_tile, query_tile)

        route = _safe_route(activation.route_getter)
        reason = self._lease.bind_fallback_reason or contract_fallback_reason(
            q, k, v, scale, key_tile, query_tile,
            expected_device_index=activation.expected_device_index,
            route=route,
        )
        if reason is None and self._lease.candidate_module is None:
            reason = "candidate_unavailable"
        decision = {
            "scope_id": activation.scope_id,
            "route": route,
            "decision": "baseline_fallback" if reason else "qresident_candidate",
            "fallback_reason": reason,
            "candidate_sha256": self._lease.candidate_sha256,
            "baseline_fa1_sha256": self._lease.original_metadata["FA1_SHA256"],
            "q_shape": _shape_of(q), "k_shape": _shape_of(k), "v_shape": _shape_of(v),
            "q_dtype": _dtype_of(q), "k_dtype": _dtype_of(k), "v_dtype": _dtype_of(v),
            "q_device": _device_of(q), "k_device": _device_of(k), "v_device": _device_of(v),
            "scale": _safe_float(scale),
            "key_tile": _safe_int(key_tile), "query_tile": _safe_int(query_tile),
        }
        if reason is not None:
            with activation.lock:
                activation.fallback_calls += 1
                _append_call(activation.receipt, decision)
            try:
                return self._lease.original_module.forward(
                    q, k, v, scale, key_tile, query_tile)
            except Exception as exc:
                _record_error(activation, decision, exc, "baseline_fallback_error")
                raise

        # Once candidate forward is entered, any exception propagates. A CUDA
        # context may already be dirty; automatic retry on FA1 is forbidden.
        with activation.lock:
            activation.candidate_calls += 1
            _append_call(activation.receipt, decision)
        try:
            return self._lease.candidate_module.forward(
                q, k, v, scale, key_tile, query_tile)
        except Exception as exc:
            _record_error(activation, decision, exc, "candidate_error_propagated")
            with activation.lock:
                activation.candidate_errors += 1
            raise


def _safe_route(route_getter: Callable[[], str]) -> str | None:
    try:
        return str(route_getter())
    except Exception:
        return None


def _shape_of(tensor: Any) -> list[int] | None:
    try:
        return [int(dim) for dim in tensor.shape]
    except Exception:
        return None


def _dtype_of(tensor: Any) -> str | None:
    try:
        return str(tensor.dtype)
    except Exception:
        return None


def _device_of(tensor: Any) -> dict[str, Any] | None:
    try:
        device = tensor.device
        return {"type": str(device.type), "index": device.index}
    except Exception:
        return None


def _safe_float(value: Any) -> float | str | None:
    try:
        return float(value)
    except Exception:
        return repr(value)


def _safe_int(value: Any) -> int | str | None:
    try:
        return int(value)
    except Exception:
        return repr(value)


def _append_call(receipt: dict[str, Any], record: dict[str, Any]) -> None:
    state = receipt.setdefault("qresident", {})
    state.setdefault("calls", []).append(record)
    if record["decision"] == "qresident_candidate":
        state["candidate_calls"] = state.get("candidate_calls", 0) + 1
    else:
        state["fallback_calls"] = state.get("fallback_calls", 0) + 1
        reason = record.get("fallback_reason") or "unspecified"
        reasons = state.setdefault("fallback_reasons", {})
        reasons[reason] = reasons.get(reason, 0) + 1


def _record_error(activation: _Activation, record: dict[str, Any],
                  error: Exception, status: str) -> None:
    # Update the existing per-dispatch record; a failed candidate attempt is
    # still one call and is never counted as a baseline fallback.
    with activation.lock:
        record["decision"] = status
        record["error_type"] = type(error).__name__
        record["error"] = str(error)
        qstate = activation.receipt.setdefault("qresident", {})
        if status == "candidate_error_propagated":
            qstate["candidate_error_calls"] = qstate.get("candidate_error_calls", 0) + 1
        else:
            qstate["baseline_error_calls"] = qstate.get("baseline_error_calls", 0) + 1


def contract_fallback_reason(q: Any, k: Any, v: Any, scale: Any,
                             key_tile: Any, query_tile: Any, *,
                             expected_device_index: int | None,
                             route: str | None) -> str | None:
    """Return a pre-call fallback reason; never changes inputs or scale."""
    if route != REQUIRED_ROUTE:
        return "route_not_B"
    if key_tile != REQUIRED_KEY_TILE:
        return "key_tile_mismatch"
    if query_tile != REQUIRED_QUERY_TILE:
        return "query_tile_mismatch"
    if expected_device_index is None:
        return "single_device_not_bound"

    q_shape, k_shape, v_shape = _shape_of(q), _shape_of(k), _shape_of(v)
    if q_shape is None or k_shape is None or v_shape is None:
        return "shape_unavailable"
    if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
        return "rank_mismatch"
    if q_shape[0] != REQUIRED_BATCH or k_shape[0] != REQUIRED_BATCH or v_shape[0] != REQUIRED_BATCH:
        return "batch_mismatch"
    if (q_shape[1] <= 0 or k_shape[1] <= 0 or v_shape[1] <= 0
            or q_shape[2] not in SUPPORTED_HEADS or k_shape[2] != q_shape[2]
            or v_shape[2] != q_shape[2] or q_shape[3] != HEAD_DIM
            or k_shape[3] != HEAD_DIM or v_shape[3] != HEAD_DIM):
        return "attention_shape_mismatch"
    if v_shape != k_shape:
        return "kv_shape_mismatch"
    if _dtype_of(q) != "torch.float16" or _dtype_of(k) != "torch.float16" or _dtype_of(v) != "torch.float16":
        return "dtype_mismatch"
    q_device, k_device, v_device = _device_of(q), _device_of(k), _device_of(v)
    if q_device is None or k_device is None or v_device is None:
        return "device_unavailable"
    if not (q_device == k_device == v_device):
        return "multiple_devices"
    if q_device["type"] != "cuda":
        return "not_cuda"
    if q_device["index"] != expected_device_index:
        return "device_index_mismatch"
    if any(bool(getattr(tensor, "requires_grad", False)) for tensor in (q, k, v)):
        return "requires_grad"
    for tensor in (q, k, v):
        contiguous = getattr(tensor, "is_contiguous", None)
        try:
            is_contiguous = callable(contiguous) and bool(contiguous())
        except Exception:
            return "contiguity_unavailable"
        if not is_contiguous:
            return "noncontiguous"
        data_ptr = getattr(tensor, "data_ptr", None)
        try:
            pointer = int(data_ptr()) if callable(data_ptr) else None
        except Exception:
            return "alignment_unavailable"
        if pointer is None:
            return "alignment_unavailable"
        if pointer % 16 != 0:
            return "unaligned"
    try:
        scale_value = float(scale)
    except Exception:
        return "invalid_scale"
    if not math.isfinite(scale_value) or scale_value <= 0:
        return "invalid_scale"
    if scale_value != PRODUCTION_SCALE:
        return "scale_mismatch"
    return None


def _default_candidate_loader(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import qresident extension from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "forward", None)):
        raise TypeError("qresident extension does not export forward()")
    return module


def _support_snapshot(support: Any) -> dict[str, Any]:
    names = ("FA1_MODULE", "FA1_PATH", "FA1_SHA256", "FA1_LOAD_ERROR",
             "CANON_FA_MODULE", "ROUTE", "FOLD_LORA", "USE_FA1")
    support_lock=getattr(support,"_LOCK",None)
    if support_lock is None:
        return {name:getattr(support,name,None) for name in names}
    with support_lock:
        return {name:getattr(support,name,None) for name in names}


def _restore_support(support: Any, snapshot: dict[str, Any]) -> None:
    support_lock=getattr(support,"_LOCK",None)
    if support_lock is None:
        for name,value in snapshot.items():
            if hasattr(support,name): setattr(support,name,value)
        return
    with support_lock:
        for name,value in snapshot.items():
            if hasattr(support,name): setattr(support,name,value)


def _fallback_receipt(receipt: dict[str, Any], reason: str,
                      candidate_sha256: str | None = None) -> dict[str, Any]:
    state = receipt.setdefault("qresident", {})
    state.update({
        "status": "baseline_only",
        "enabled": True,
        "candidate_module": MODULE_NAME,
        "candidate_sha256_expected": CANDIDATE_SHA256,
        "candidate_sha256_actual": candidate_sha256,
        "bind_fallback_reason": reason,
        "calls": state.get("calls", []),
        "candidate_calls": state.get("candidate_calls", 0),
        "fallback_calls": state.get("fallback_calls", 0),
        "fallback_reasons": state.get("fallback_reasons", {}),
    })
    return state


@contextmanager
def bind_qresident_for_job(
    support: Any,
    *,
    enabled: bool = DEFAULT_ENABLED,
    expected_device_index: int | None = None,
    route_getter: Callable[[], str] | None = None,
    candidate_path: Path | None = None,
    receipt: dict[str, Any] | None = None,
    module_loader: Callable[[Path], Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Opt into the private Q-resident module inside a route-B job.

    Nest inside profile_fastpath.bind_for_job so the original FA1 identity
    check has passed. For an eligible route-B job, support.FA1_MODULE is
    temporarily replaced by a proxy. If the candidate cannot be loaded, the
    proxy remains audit-only and calls original FA1 for every dispatch.
    """
    receipt = {} if receipt is None else receipt
    state = receipt.setdefault("qresident", {})
    state.setdefault("calls", [])
    state.setdefault("candidate_calls", 0)
    state.setdefault("fallback_calls", 0)
    state.setdefault("fallback_reasons", {})
    route_getter = route_getter or (lambda: getattr(support, "ROUTE", None))
    actual_route = _safe_route(route_getter)

    if not enabled:
        state.update({"status":"disabled","enabled":False,"candidate_sha256_expected":CANDIDATE_SHA256})
        yield receipt
        return
    if actual_route != REQUIRED_ROUTE:
        _fallback_receipt(receipt,"route_not_B")
        yield receipt
        return

    path = Path(candidate_path or DEFAULT_CANDIDATE_PATH).expanduser()
    path_key = str(path.resolve())
    bind_error_reason: str | None = None
    actual_candidate_hash: str | None = None
    try:
        actual_candidate_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception as exc:
        bind_error_reason = "candidate_unavailable"
        state["bind_error"] = f"{type(exc).__name__}: {exc}"
    if actual_candidate_hash is not None and actual_candidate_hash != CANDIDATE_SHA256:
        bind_error_reason = "candidate_hash_mismatch"

    lease: _Lease | None = None
    immediate_fallback: str | None = None
    with _BIND_LOCK:
        support_id = id(support)
        active = _LEASES.get(support_id)
        snapshot = _support_snapshot(support)
        live_hash = snapshot["FA1_SHA256"]
        expected_hash = getattr(support,"FA1_SHA256_EXPECTED",None)
        if snapshot["FA1_MODULE"] is None:
            immediate_fallback = "baseline_fa1_unavailable"
        elif live_hash != expected_hash or live_hash != BASELINE_FA1_SHA256:
            immediate_fallback = "baseline_fa1_hash_mismatch"
        elif active is not None:
            if (snapshot["FA1_MODULE"] is not active.proxy
                    or active.candidate_path != path_key
                    or active.original_metadata["FA1_SHA256"] != live_hash):
                immediate_fallback = "binding_conflict"
            else:
                lease = active
                lease.refcount += 1
                actual_candidate_hash = lease.candidate_sha256
                bind_error_reason = lease.bind_fallback_reason
        elif isinstance(snapshot["FA1_MODULE"],QResidentModuleProxy):
            immediate_fallback = "unowned_proxy_already_bound"
        else:
            original = snapshot["FA1_MODULE"]
            candidate = None
            if bind_error_reason is None and expected_device_index is None:
                bind_error_reason = "single_device_not_bound"
            if bind_error_reason is None:
                try:
                    candidate = (module_loader or _default_candidate_loader)(path)
                except Exception as exc:
                    bind_error_reason = "candidate_load_error"
                    state["bind_error"] = f"{type(exc).__name__}: {exc}"
            if candidate is not None and not callable(getattr(candidate,"forward",None)):
                candidate = None
                bind_error_reason = "candidate_forward_missing"
            lease = _Lease(
                support=support,
                original_module=original,
                original_metadata=snapshot,
                candidate_module=candidate,
                candidate_sha256=actual_candidate_hash,
                candidate_path=path_key,
                bind_fallback_reason=bind_error_reason,
            )
            lease.proxy = QResidentModuleProxy(lease)
            support_lock=getattr(support,"_LOCK",None)
            if support_lock is None:
                support.FA1_MODULE=lease.proxy
            else:
                with support_lock:
                    support.FA1_MODULE=lease.proxy
            lease.refcount=1
            _LEASES[support_id]=lease

    if immediate_fallback is not None or lease is None:
        _fallback_receipt(receipt,immediate_fallback or "binding_unavailable",actual_candidate_hash)
        yield receipt
        return

    qstate=receipt.setdefault("qresident",{})
    qstate.update({
        "status":"active" if lease.candidate_module is not None else "baseline_audit_only",
        "enabled":True,
        "candidate_module":MODULE_NAME,
        "candidate_sha256_expected":CANDIDATE_SHA256,
        "candidate_sha256_actual":lease.candidate_sha256,
        "candidate_path":lease.candidate_path,
        "bind_fallback_reason":lease.bind_fallback_reason,
        "baseline_fa1_sha256":lease.original_metadata["FA1_SHA256"],
        "expected_device_index":expected_device_index,
        "calls":qstate.get("calls",[]),
        "candidate_calls":qstate.get("candidate_calls",0),
        "fallback_calls":qstate.get("fallback_calls",0),
        "fallback_reasons":qstate.get("fallback_reasons",{}),
    })
    activation=_Activation(lease,receipt,expected_device_index,route_getter)
    token=_CURRENT.set(activation)
    try:
        yield receipt
    except BaseException:
        qstate["context_exit"]="exception"
        raise
    finally:
        _CURRENT.reset(token)
        with _BIND_LOCK:
            lease.refcount-=1
            if lease.refcount==0:
                # Restore the original module and the support metadata snapshot.
                _restore_support(support,lease.original_metadata)
                _LEASES.pop(id(support),None)
        qstate["candidate_calls"] = activation.candidate_calls
        qstate["fallback_calls"] = activation.fallback_calls
        qstate["candidate_error_calls"] = activation.candidate_errors
        qstate["orphan_calls"] = lease.orphan_calls
        qstate["orphan_records"] = list(lease.orphan_records)
        qstate["module_restored"] = lease.refcount==0

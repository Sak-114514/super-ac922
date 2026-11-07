"""Pinned production fastpath, selected once at the beginning of each job."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import importlib.util
import inspect
import json
from pathlib import Path
import sys

from .contracts import SUPPORTED_PROFILES, sha256_file


RELEASE = "larry-combined-v2-fa-window-v1"
VARIANT = "combined-v2-fa-window"
TRIAL_RELEASE = "larry-combined-v2-fa-window-v2"
TRIAL_VARIANT = "combined-v2-fa-window-8192"
POLICY = "config/larry_fastpath.json"
SOURCE_FILES = ("h3_attention_query_cache.py", "h3_fp32_writeback.py", "h3_mlp_chunk.py", "trial_bundle.py")
LIBRARY = "libh3_fp32_writeback_sm70.so"
PROJECTION_RELEASE = "larry-fp16-projection-v1"
PROJECTION_CUBIN = "scale_fp16_inplace.sm70.cubin"
PROJECTION_FILES = {"h3_attention_query_cache.py", "h3_mlp_chunk.py", "trial_bundle.py",
                    "projection_scale.py", PROJECTION_CUBIN}
SILU_SCALED_MLP_RELEASE = "larry-silu-scaled-mlp-v1"
SILU_SCALED_MLP_BINARY = "_h3_silu_scale_fp16_sm70_candidate.cpython-311-powerpc64le-linux-gnu.so"
SILU_SCALED_MLP_PROFILES = SUPPORTED_PROFILES
SILU_SCALED_MLP_FILES = {
    "README.md", "h3_mlp_chunk.py", "silu_scale.py", "src/h3_silu_scale_fp16.cu",
    "tests/test_silu_scaled_mlp.py", SILU_SCALED_MLP_BINARY,
}
EXACT_NORM_RELEASES = {
    "larry-norm-adaln-exact-v1": "h3-exact-norm-release-v1",
    "larry-norm-adaln-exact-v2": "h3-exact-norm-release-v2",
}
EXACT_NORM_FILES = {
    "h3_norm_adaln_exact.py",
    "artifacts/BUILD.json",
    "artifacts/norm_exact_ext.cpython-311-powerpc64le-linux-gnu.so",
}


def silu_scaled_mlp_policy_for(policy: dict, profile: str) -> dict | None:
    """Return an explicitly enabled, already-qualified MLP policy or no policy."""
    feature = policy.get("silu_scaled_mlp")
    if feature is None or not isinstance(feature, dict) or feature.get("enabled") is not True:
        return None
    profiles = feature.get("profiles")
    if (feature.get("release") != SILU_SCALED_MLP_RELEASE or not isinstance(profiles, list)
            or len(profiles) != len(set(profiles))
            or not set(profiles) <= SILU_SCALED_MLP_PROFILES):
        raise RuntimeError("invalid or unqualified SwiGLU scale policy")
    return feature if profile in profiles else None


def verify_silu_scaled_mlp_release(root: Path, feature: dict) -> tuple[Path, dict]:
    """Verify the isolated MLP overlay; the staged manifest is intentionally not loadable."""
    release = root / "optimizations" / SILU_SCALED_MLP_RELEASE
    manifest = release / "MANIFEST.json"
    if sha256_file(manifest) != feature.get("manifest_sha256"):
        raise RuntimeError("SwiGLU scale manifest hash differs")
    recorded = json.loads(manifest.read_text())
    if (recorded.get("schema") != "h3-silu-scaled-mlp-release-v1"
            or recorded.get("release") != SILU_SCALED_MLP_RELEASE
            or recorded.get("release_status") != "ready"):
        raise RuntimeError("SwiGLU scale release is not ready")
    files = recorded.get("files")
    if not isinstance(files, dict) or set(files) != SILU_SCALED_MLP_FILES:
        raise RuntimeError("SwiGLU scale release file set differs")
    for name, expected in files.items():
        if (not isinstance(expected, str) or len(expected) != 64
                or sha256_file(release / name) != expected):
            raise RuntimeError(f"SwiGLU scale release hash differs or is pending: {name}")
    return release, files


def _silu_scaled_mlp_call_reason(candidate_fn, args, kwargs, torch) -> str | None:
    try:
        values = inspect.signature(candidate_fn).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        return "call_abi"
    hidden = values.get("hidden")
    if (hidden is None or hidden.ndim != 2 or hidden.shape[0] <= 0
            or hidden.shape[1] != 5376):
        return "hidden_shape"
    if getattr(hidden.device, "type", None) != "cuda":
        return "device"
    if hidden.dtype != torch.float32 or not hidden.is_contiguous():
        return "hidden_layout_or_dtype"
    if type(values.get("chunk_tokens")) is not int or values["chunk_tokens"] != 1024:
        return "chunk_tokens"
    if values.get("lora"):
        return "runtime_lora"
    if values.get("pdmd2_adapter") is not None:
        return "pdmd2_adapter"
    precision = values.get("precision")
    if (precision is None or precision.activation_dtype != torch.float16
            or precision.output_dtype != torch.float32):
        return "precision"
    if hidden.requires_grad or torch.is_grad_enabled():
        return "grad_enabled"
    if torch.cuda.get_device_capability(hidden.device) != (7, 0):
        return "compute_capability"
    return None


@contextmanager
def _install_silu_scaled_mlp_overlay(mlp, support, profile, variant, candidate_module,
                                     scale_operator, receipt):
    """Temporarily bind a hash-pinned MLP function and keep bundle counters bridged."""
    if (profile not in SILU_SCALED_MLP_PROFILES or support.ROUTE != "B"
            or not getattr(support, "FOLD_LORA", False)):
        receipt["silu_scaled_mlp"] = {"status": "skipped_route", "profile": profile}
        yield
        return
    if variant != VARIANT:
        receipt["silu_scaled_mlp"] = {
            "status": "skipped_variant", "profile": profile, "variant": variant,
        }
        yield
        return

    live_entry = mlp.h3_swiglu_mlp_chunked
    closure = inspect.getclosurevars(live_entry).nonlocals
    trial_mlp = closure.get("trial_mlp")
    if trial_mlp is None or not callable(getattr(trial_mlp, "h3_swiglu_mlp_chunked", None)):
        raise RuntimeError("active MLP bundle does not expose its trial_mlp module")
    if not (closure.get("writeback") is True and closure.get("mlp_input") is True
            and callable(closure.get("writeback_op")) and callable(closure.get("kv_store_op"))):
        receipt["silu_scaled_mlp"] = {
            "status": "skipped_missing_writeback_or_scale_store", "profile": profile,
            "variant": variant,
        }
        yield
        return

    original_live_entry = live_entry
    original_trial_entry = trial_mlp.h3_swiglu_mlp_chunked
    candidate_impl = candidate_module.h3_swiglu_mlp_chunked
    stats = {
        "status": "bound",
        "profile": profile,
        "variant": variant,
        "candidate_mlp_calls": 0,
        "eligible_mlp_calls": 0,
        "silu_scale_calls": 0,
        "skipped_calls": {},
    }
    receipt["silu_scaled_mlp"] = stats

    def tracked_silu_scale(fc1_output):
        stats["silu_scale_calls"] += 1
        return scale_operator.forward(fc1_output)

    def candidate_entry(*args, **kwargs):
        # The accepted bundle copies this counter around its private helper call.
        candidate_module._SM70_SILU_CALLS = trial_mlp._SM70_SILU_CALLS
        stats["candidate_mlp_calls"] += 1
        try:
            return candidate_impl(*args, **kwargs)
        finally:
            trial_mlp._SM70_SILU_CALLS = candidate_module._SM70_SILU_CALLS

    def gated_entry(*args, **kwargs):
        reason = _silu_scaled_mlp_call_reason(candidate_impl, args, kwargs, scale_operator.torch)
        if reason is not None:
            skipped = stats["skipped_calls"]
            skipped[reason] = skipped.get(reason, 0) + 1
            trial_mlp.h3_swiglu_mlp_chunked = original_trial_entry
            try:
                return original_live_entry(*args, **kwargs)
            finally:
                trial_mlp.h3_swiglu_mlp_chunked = candidate_entry
        injected = dict(kwargs)
        injected["silu_scale_op"] = tracked_silu_scale
        stats["eligible_mlp_calls"] += 1
        return original_live_entry(*args, **injected)

    trial_mlp.h3_swiglu_mlp_chunked = candidate_entry
    mlp.h3_swiglu_mlp_chunked = gated_entry
    try:
        yield
    finally:
        mlp.h3_swiglu_mlp_chunked = original_live_entry
        trial_mlp.h3_swiglu_mlp_chunked = original_trial_entry


@contextmanager
def _bind_silu_scaled_mlp(root: Path, profile: str, policy: dict, support, mlp, receipt):
    feature = silu_scaled_mlp_policy_for(policy, profile)
    if feature is None:
        yield
        return
    if (getattr(support, "ROUTE", None) != "B"
            or not getattr(support, "FOLD_LORA", False)):
        receipt["silu_scaled_mlp"] = {"status": "skipped_route", "profile": profile}
        yield
        return
    release, files = verify_silu_scaled_mlp_release(root, feature)
    candidate_module = _load(release / "h3_mlp_chunk.py", "_h3_silu_scaled_mlp")
    scale_operator = _silu_scaled_mlp_operator(release, files[SILU_SCALED_MLP_BINARY])
    receipt["silu_scaled_mlp_release"] = {"release": SILU_SCALED_MLP_RELEASE, "file_sha256": files}
    with _install_silu_scaled_mlp_overlay(
        mlp, support, profile, receipt.get("variant", VARIANT), candidate_module,
        scale_operator, receipt,
    ):
        yield


def verify_exact_norm_release(root: Path, feature: dict) -> tuple[Path, dict]:
    """Validate a qualified exact-norm release before importing its helper."""
    release_name = feature.get("release")
    schema = EXACT_NORM_RELEASES.get(release_name) if isinstance(release_name, str) else None
    if schema is None:
        raise RuntimeError("invalid or unqualified exact norm release")
    release = root / "optimizations" / release_name
    manifest = release / "MANIFEST.json"
    if sha256_file(manifest) != feature.get("manifest_sha256"):
        raise RuntimeError("exact norm manifest hash differs")
    recorded = json.loads(manifest.read_text())
    if (recorded.get("schema") != schema
            or recorded.get("release") != release_name
            or recorded.get("status") != "ACTUAL_PRODUCTION_HOOK_QUALIFIED"):
        raise RuntimeError("exact norm release is not production-qualified")
    files = recorded.get("files")
    if not isinstance(files, dict) or set(files) != EXACT_NORM_FILES:
        raise RuntimeError("exact norm release file set differs")
    for name, expected in files.items():
        if (not isinstance(expected, str) or len(expected) != 64
                or any(char not in "0123456789abcdef" for char in expected)
                or sha256_file(release / name) != expected):
            raise RuntimeError("exact norm release differs: " + name)
    return release, files


@contextmanager
def _bind_exact_norm(root: Path, profile: str, policy: dict, counted_norm, receipt):
    """Keep the accepted logical counters and swap only their norm implementation."""
    feature = policy.get("norm_adaln_exact")
    if not isinstance(feature, dict) or feature.get("enabled") is not True:
        yield
        return
    release_name = feature.get("release")
    profiles = feature.get("profiles", [])
    if (not isinstance(release_name, str) or release_name not in EXACT_NORM_RELEASES
            or not isinstance(profiles, list)
            or len(profiles) != len(set(profiles))
            or not set(profiles) <= SUPPORTED_PROFILES):
        raise RuntimeError("invalid or unqualified exact norm policy")
    if profile not in profiles:
        yield
        return
    release, files = verify_exact_norm_release(root, feature)
    # Register this module before executing it: its status type is a dataclass.
    name = "_h3_production_exact_norm"
    spec = importlib.util.spec_from_file_location(name, release / "h3_norm_adaln_exact.py")
    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous_module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous_module
        raise
    binary = release / "artifacts/norm_exact_ext.cpython-311-powerpc64le-linux-gnu.so"
    native, original_forward, _, binary_sha = module.load_candidate(
        binary, files["artifacts/" + binary.name])
    stats = {"release": release_name, "applied": False, "kernel_calls": 0,
             "fused_rows": 0, "binary_sha256": binary_sha}
    receipt["norm_adaln_exact"] = stats

    def counted_forward(*args):
        stats["kernel_calls"] += 1
        stats["fused_rows"] += int(args[0].shape[0])
        return original_forward(*args)

    native.rmsnorm_adaln_one_span = counted_forward
    state = None
    try:
        with module.temporarily_use_exact_norm(
                counted_norm, binary_path=binary, expected_binary_sha256=binary_sha) as state:
            stats["applied"] = state.enabled
            stats["reason"] = state.reason
            if not state.enabled:
                native.rmsnorm_adaln_one_span = original_forward
            yield
    finally:
        native.rmsnorm_adaln_one_span = original_forward
        if state is not None:
            stats["restored"] = state.restored if stats["applied"] else True
            stats["restore_needed"] = stats["applied"]


def trial_request_signature(request_file: Path) -> dict:
    """Read only the immutable fields used for one fastpath-test admission."""
    request_file = Path(request_file).resolve(strict=True)
    job = request_file.parent
    document = json.loads(request_file.read_text())
    refs = document.get("reference_assets", [])
    if not isinstance(refs, list):
        raise ValueError("director trial reference assets must be an ordered list")
    ordered = []
    for index, row in enumerate(refs):
        if not isinstance(row, dict) or int(row.get("order", -1)) != index:
            raise ValueError("director trial reference order is invalid")
        source = Path(row["path"]).resolve(strict=True)
        digest = sha256_file(source)
        if digest != row.get("sha256"):
            raise ValueError("director trial reference SHA differs from its uploaded receipt")
        ordered.append({"order": index, "role": str(row.get("role", "")), "sha256": digest})
    prompt = job / "prompt.txt"
    digest = sha256_file(prompt)
    if document.get("prompt") != prompt.read_text(encoding="utf-8"):
        raise ValueError("director trial prompt file differs from its request record")
    return {
        "profile": str(document.get("profile_id", document.get("profile", ""))),
        "width": int(document["width"]), "height": int(document["height"]),
        "frames": int(document["frames"]), "fps": int(document["fps"]),
        "steps": int(document["steps"]), "seed": int(document["seed"]),
        "idempotency_key": str(document.get("idempotency_key", "")),
        "prompt_sha256": digest, "references": ordered,
    }


def policy_for(root: Path, profile: str, request_file: Path | None = None) -> dict | None:
    path = root / POLICY
    if not path.is_file():
        return None
    policy = json.loads(path.read_text())
    if policy.get("enabled") is False:
        return None
    profiles = policy.get("profiles", [])
    if (policy.get("schema") != "h3-larry-fastpath-policy-v1" or policy.get("enabled") is not True
            or policy.get("release") != RELEASE or not isinstance(profiles, list)
            or not set(profiles) <= set(SUPPORTED_PROFILES)):
        raise RuntimeError("invalid production Larry fastpath policy")
    base = dict(policy)
    trial = policy.get("one_shot_trial")
    if isinstance(trial, dict) and request_file is not None:
        expected = trial.get("request")
        request_doc = json.loads(Path(request_file).read_text())
        keyed_match = (isinstance(expected, dict)
                       and request_doc.get("idempotency_key") == expected.get("idempotency_key")
                       and request_doc.get("profile_id", request_doc.get("profile")) == profile)
        identity = trial_request_signature(request_file) if keyed_match else None
        if keyed_match and identity != expected:
            raise RuntimeError("named FA window trial differs from its previewed request")
        if identity is not None and identity == expected:
            selected = dict(policy)
            selected["release"] = trial.get("release")
            selected["manifest_sha256"] = trial.get("manifest_sha256")
            selected["variant"] = trial.get("variant")
            selected["one_shot_trial"] = {
                key: value for key, value in trial.items()
                if key in ("request", "measure_empty_cache")
            }
            if (selected["release"] != TRIAL_RELEASE
                    or selected["variant"] != TRIAL_VARIANT):
                raise RuntimeError("unknown one-shot fastpath release or variant")
            return selected
    return base if profile in profiles else None


def verify_release(root: Path, policy: dict) -> tuple[Path, dict]:
    release = root / "optimizations" / policy["release"]
    manifest = release / "MANIFEST.json"
    if sha256_file(manifest) != policy["manifest_sha256"]:
        raise RuntimeError("production fastpath manifest hash differs")
    recorded = json.loads(manifest.read_text())
    files = recorded["files"]
    if set(files) != {*SOURCE_FILES, LIBRARY}:
        raise RuntimeError("production fastpath file set differs")
    for name, expected in files.items():
        if sha256_file(release / name) != expected:
            raise RuntimeError(f"production fastpath hash differs: {name}")
    return release, files


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_projection_release(root: Path, projection: dict) -> tuple[Path, dict]:
    release = root / "optimizations" / PROJECTION_RELEASE
    manifest = release / "MANIFEST.json"
    if (projection.get("release") != PROJECTION_RELEASE
            or sha256_file(manifest) != projection.get("manifest_sha256")):
        raise RuntimeError("FP16 projection manifest hash differs")
    recorded = json.loads(manifest.read_text())
    files = recorded["files"]
    if recorded.get("schema") != "h3-projection-fp16-release-v1" or set(files) != PROJECTION_FILES:
        raise RuntimeError("FP16 projection file set differs")
    for name, expected in files.items():
        if sha256_file(release / name) != expected:
            raise RuntimeError(f"FP16 projection hash differs: {name}")
    return release, files


@lru_cache(maxsize=1)
def _projection_operator(release: Path, cubin_sha256: str):
    loader = _load(release / "projection_scale.py", "_h3_projection_scale")
    return loader.ProjectionScale(release / PROJECTION_CUBIN, cubin_sha256)


@lru_cache(maxsize=2)
def _silu_scaled_mlp_operator(release: Path, binary_sha256: str):
    loader = _load(release / "silu_scale.py", "_h3_silu_scale_loader")
    return loader.SiluScaleFP16(release / SILU_SCALED_MLP_BINARY, binary_sha256)


def _norm_callback(mlp):
    wrapper = mlp.h3_swiglu_mlp_chunked
    for name, cell in zip(wrapper.__code__.co_freevars, wrapper.__closure__ or ()):
        if name == "counted_norm_adaln" and callable(cell.cell_contents):
            return cell.cell_contents
    raise RuntimeError("accepted MLP wrapper is missing its SM70 normalization callback")


@contextmanager
def _probe_first_wide_window(qcache, support, receipt):
    """Measure one same-input 8K vs 2x4K window outside the route counters."""
    import torch

    original_qcache = qcache.h3_attention_query_chunked_qcache

    def observed_qcache(*args, **kwargs):
        original_flash = kwargs.get("flash_attention")
        if original_flash is None or "fa_window_probe" in receipt:
            return original_qcache(*args, **kwargs)

        def observed_flash(q, k, v, **options):
            output = original_flash(q, k, v, **options)
            if q.shape[1] != 8192 or "fa_window_probe" in receipt:
                return output
            free, _ = torch.cuda.mem_get_info(q.device)
            if free < 512 << 20:
                receipt["fa_window_probe"] = {"status": "skipped_low_probe_headroom", "free_bytes": free}
                return output
            _, wide_start, wide_end = support.FA_EVENT_PAIRS[-1]
            narrow_ms = 0.0
            for offset in (0, 4096):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                part = support.FA1_MODULE.forward(q[:, offset:offset + 4096], k, v,
                                                   float(options["softmax_scale"]), 128, 128)
                end.record()
                equal = torch.equal(part.view(torch.int16), output[:, offset:offset + 4096].view(torch.int16))
                narrow_ms += start.elapsed_time(end)
                del part
                if not equal:
                    raise RuntimeError("8192 FA probe output differs from the two 4096 windows")
            receipt["fa_window_probe"] = {"status": "bitwise_equal", "q_tokens": 8192,
                                           "kv_tokens": int(k.shape[1]), "fa8192_ms": wide_start.elapsed_time(wide_end),
                                           "two_fa4096_ms": narrow_ms, "scope": "one paired window"}
            return output

        kwargs["flash_attention"] = observed_flash
        return original_qcache(*args, **kwargs)

    qcache.h3_attention_query_chunked_qcache = observed_qcache
    try:
        yield
    finally:
        qcache.h3_attention_query_chunked_qcache = original_qcache


@contextmanager
def bind_for_job(root: Path, profile: str, request_file: Path | None = None):
    policy = policy_for(root, profile, request_file=request_file)
    if policy is None:
        yield None
        return
    release, files = verify_release(root, policy)
    support = sys.modules["fold_fa1_support"]
    if support.FA1_MODULE is None or support.FA1_SHA256 != support.FA1_SHA256_EXPECTED:
        raise RuntimeError("production fastpath requires the accepted FA1 binary")
    mlp, qcache = (sys.modules[name] for name in ("h3_mlp_chunk", "h3_attention_query_cache"))
    native = _load(release / "h3_fp32_writeback.py", "_h3_production_native")
    receipt = {"release": policy["release"], "variant": policy.get("variant", VARIANT), "profile": profile,
               "file_sha256": files, "fa1_sha256": support.FA1_SHA256}
    bundle_dir = release
    projection_args = {}
    projection = policy.get("projection_fp16", {})
    if (policy["release"] == RELEASE and isinstance(projection, dict)
            and projection.get("enabled") is True and profile in projection.get("profiles", ())
            and getattr(support, "ROUTE", None) == "B" and getattr(support, "FOLD_LORA", False)):
        bundle_dir, projection_files = verify_projection_release(root, projection)
        scale = _projection_operator(bundle_dir, projection_files[PROJECTION_CUBIN])
        stats = {"release": PROJECTION_RELEASE, "file_sha256": projection_files,
                 "windows": 0, "elements": 0}
        receipt["projection_fp16"] = stats

        def scale_for_job(output):
            if not scale(output):
                return False
            stats["windows"] += 1
            stats["elements"] += output.numel()
            return True

        projection_args["projection_scale"] = scale_for_job
    bundle = _load(bundle_dir / "trial_bundle.py", "_h3_production_fastpath")
    trial = policy.get("one_shot_trial")
    measure_empty_cache = bool(isinstance(trial, dict) and trial.get("measure_empty_cache") is True
                               and receipt["release"] == TRIAL_RELEASE)
    counted_norm = _norm_callback(mlp)
    with (_bind_exact_norm(root, profile, policy, counted_norm, receipt),
          bundle.bind_variant(mlp, qcache, counted_norm, receipt["variant"],
                             writeback_op=native.CudaWriteback(release / LIBRARY),
                             kv_store_op=native.CudaKVStore(release / LIBRARY),
                             window_receipt=receipt, **projection_args)):
        if not measure_empty_cache:
            with _bind_silu_scaled_mlp(root, profile, policy, support, mlp, receipt):
                yield receipt
            return
        import time
        import torch

        original = torch.cuda.empty_cache
        timing = {}

        def timed_empty_cache(*args, **kwargs):
            frame = sys._getframe(1)
            site = f"{Path(frame.f_code.co_filename).name}:{frame.f_code.co_name}:{frame.f_lineno}"
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                entry = timing.setdefault(site, {"calls": 0, "wall_seconds": 0.0})
                entry["calls"] += 1
                entry["wall_seconds"] += time.perf_counter() - start

        torch.cuda.empty_cache = timed_empty_cache
        try:
            with (_bind_silu_scaled_mlp(root, profile, policy, support, mlp, receipt),
                  _probe_first_wide_window(qcache, support, receipt)):
                yield receipt
        finally:
            torch.cuda.empty_cache = original
            receipt["empty_cache_timing"] = timing


def expected_fa_calls(receipt: dict, tokens: int, steps: int, chunk: int) -> int:
    counts = receipt.get("window_layers", {})
    if (receipt.get("sequence_tokens") != tokens or not counts
            or any(key not in ("1", "4", "8") or type(n) is not int or n <= 0 for key, n in counts.items())
            or sum(counts.values()) != steps * 50):
        raise RuntimeError("production fastpath layer receipt differs from the sampler")
    return sum(n * ((tokens + chunk * int(group) - 1) // (chunk * int(group)))
               for group, n in counts.items())

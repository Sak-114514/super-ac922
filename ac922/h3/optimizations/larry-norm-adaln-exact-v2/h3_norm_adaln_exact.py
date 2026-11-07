"""Private exact SM70 RMSNorm+AdaLN adapter; not enabled by the service."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping


PACKAGE = Path(__file__).resolve().parent
ARTIFACTS = PACKAGE / "artifacts"
EXPECTED_HIDDEN = 5376
EXPECTED_BASELINE_SOURCE_SHA256 = "341f366aab688e35b5a35feafdfabcee37036d25d4033c3db7051d9282b4d097"


@dataclass
class PatchStatus:
    enabled: bool = False
    restored: bool = False
    reason: str = "not attempted"
    baseline_source: str | None = None
    baseline_source_sha256: str | None = None
    candidate_binary: str | None = None
    candidate_binary_sha256: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_spans(spans: Any, row_indexes: Mapping[int, int], tokens: int):
    """Apply the production span coverage and row-ID validity checks first."""
    normalized = []
    cursor = 0
    for span in spans:
        try:
            start, stop, row_id = span
        except (TypeError, ValueError) as exc:
            raise ValueError("modulation spans must be (start, stop, row_id) triples") from exc
        start, stop, row_id = int(start), int(stop), int(row_id)
        if start != cursor or stop <= start or stop > tokens:
            raise ValueError(f"modulation spans have a gap/overlap at [{start},{stop})")
        if row_id not in row_indexes:
            raise ValueError(f"missing modulation row for ID {row_id}")
        normalized.append((start, stop, row_id))
        cursor = stop
    if cursor != tokens:
        raise ValueError(f"modulation spans end at {cursor}, expected {tokens}")
    return normalized


def _discover_binary(binary_path: str | Path | None,
                     expected_sha256: str | None) -> tuple[Path, str]:
    if binary_path is None:
        matches = sorted(ARTIFACTS.glob("norm_exact_ext*.so"))
        if len(matches) != 1:
            raise FileNotFoundError("expected exactly one staged norm_exact_ext*.so")
        binary = matches[0]
    else:
        binary = Path(binary_path).resolve(strict=True)
    if expected_sha256 is None:
        receipt_path = ARTIFACTS / "BUILD.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        expected_sha256 = receipt.get("sha256") or receipt.get("binary_sha256")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("expected candidate binary SHA-256 is required")
    observed = _sha256(binary)
    if observed != expected_sha256:
        raise ValueError("candidate extension SHA-256 differs from its receipt")
    return binary, observed


def load_candidate(binary_path: str | Path | None = None,
                   expected_sha256: str | None = None):
    binary, observed_sha256 = _discover_binary(binary_path, expected_sha256)
    module_name = "norm_exact_ext"
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        loaded_path = Path(getattr(loaded, "__file__", "")).resolve()
        if loaded_path == binary:
            loaded_sha256 = getattr(loaded, "_h3_loaded_sha256", None)
            if loaded_sha256 != observed_sha256:
                raise RuntimeError(
                    "cached norm_exact_ext SHA-256 differs or is untrusted; restart the worker"
                )
            return loaded, loaded.rmsnorm_adaln_one_span, binary, observed_sha256
        raise RuntimeError("a different norm_exact_ext is already loaded in this process")
    spec = importlib.util.spec_from_file_location(module_name, binary)
    if spec is None or spec.loader is None:
        raise ImportError(binary)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    forward = getattr(module, "rmsnorm_adaln_one_span", None)
    if not callable(forward):
        sys.modules.pop(module_name, None)
        raise TypeError("norm_exact_ext lacks rmsnorm_adaln_one_span")
    module._h3_loaded_sha256 = observed_sha256
    return module, forward, binary, observed_sha256


def make_fused_wrapper(original, candidate_forward):
    """Make a drop-in norm wrapper; invalid span metadata is never hidden."""
    def rmsnorm_adaln_f32(x: Any, norm_weight: Any, modulation_rows: Any,
                          *, row_indexes: Mapping[int, int], spans,
                          shift_index: int, scale_index: int,
                          eps: float = 1e-5):
        tokens = int(x.shape[0])
        normalized_spans = _validate_spans(spans, row_indexes, tokens)

        import torch
        candidate_supported = (
            isinstance(x, torch.Tensor)
            and x.ndim == 2
            and tokens > 0
            and x.shape[1] == EXPECTED_HIDDEN
            and x.dtype == torch.float32
            and x.is_cuda
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and tuple(norm_weight.shape) == (EXPECTED_HIDDEN,)
            and modulation_rows.ndim == 3
            and tuple(modulation_rows.shape[1:]) == (6, EXPECTED_HIDDEN)
            and modulation_rows.device == x.device
            and modulation_rows.is_contiguous()
            and modulation_rows.data_ptr() % 16 == 0
            and 0 <= int(shift_index) < 6
            and 0 <= int(scale_index) < 6
        )
        if not candidate_supported:
            return original(
                x, norm_weight, modulation_rows,
                row_indexes=row_indexes,
                spans=normalized_spans,
                shift_index=shift_index,
                scale_index=scale_index,
                eps=eps,
            )

        weight32 = norm_weight.to(device=x.device, dtype=torch.float32).contiguous()
        if weight32.data_ptr() % 16:
            return original(
                x, norm_weight, modulation_rows,
                row_indexes=row_indexes,
                spans=normalized_spans,
                shift_index=shift_index,
                scale_index=scale_index,
                eps=eps,
            )
        outputs = []
        for start, stop, row_id in normalized_spans:
            modulation = modulation_rows[int(row_indexes[row_id])]
            span_output = candidate_forward(
                x[start:stop],
                weight32,
                modulation[int(scale_index)].float(),
                modulation[int(shift_index)].float(),
                tokens,  # preserve the full input dispatch width for short spans/tails
                float(eps),
            )
            if (not isinstance(span_output, torch.Tensor)
                    or span_output.dtype != torch.float32
                    or span_output.device != x.device
                    or tuple(span_output.shape) != (stop - start, EXPECTED_HIDDEN)):
                raise RuntimeError("fused norm candidate returned an invalid span output")
            outputs.append(span_output)
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return output, None

    rmsnorm_adaln_f32.__name__ = "rmsnorm_adaln_f32"
    rmsnorm_adaln_f32.__qualname__ = "rmsnorm_adaln_f32"
    return rmsnorm_adaln_f32


def _find_baseline_cell(counted_norm_adaln):
    code = getattr(counted_norm_adaln, "__code__", None)
    closure = getattr(counted_norm_adaln, "__closure__", None)
    freevars = () if code is None else code.co_freevars
    if closure is None or "sm70_norm_adaln" not in freevars:
        return None, None, "counted_norm_adaln has no sm70_norm_adaln closure cell"
    cell = closure[freevars.index("sm70_norm_adaln")]
    try:
        original = cell.cell_contents
    except ValueError:
        return None, None, "sm70_norm_adaln closure cell is empty"
    if not callable(original):
        return None, None, "sm70_norm_adaln closure value is not callable"
    source_name = inspect.getsourcefile(original)
    if source_name is None:
        code = getattr(original, "__code__", None)
        source_name = None if code is None else code.co_filename
    if source_name is None:
        return cell, original, "cannot identify sm70_norm_adaln source file"
    try:
        source_path = Path(source_name).resolve(strict=True)
        source_sha = _sha256(source_path)
    except OSError as exc:
        return cell, original, f"cannot verify sm70_norm_adaln source: {exc}"
    if source_sha != EXPECTED_BASELINE_SOURCE_SHA256:
        return cell, original, f"frozen baseline source SHA mismatch at {source_path}: {source_sha}"
    return cell, original, None


@contextmanager
def temporarily_use_exact_norm(counted_norm_adaln,
                              *, binary_path: str | Path | None = None,
                              expected_binary_sha256: str | None = None) -> Iterator[PatchStatus]:
    """Temporarily replace only the proven baseline function inside its counter.

    This closure swap is safe only inside the service's serialized single-worker
    job window. It does not alter the service module, profile fastpath, or the
    outer counted wrapper. If provenance or closure layout differs, the
    existing route remains untouched and the yielded status explains why.
    """
    status = PatchStatus()
    cell, original, reason = _find_baseline_cell(counted_norm_adaln)
    if reason is not None:
        status.reason = reason
        yield status
        return

    source_path = Path(inspect.getsourcefile(original)).resolve(strict=True)
    status.baseline_source = str(source_path)
    status.baseline_source_sha256 = _sha256(source_path)
    try:
        module, candidate_forward, binary, binary_sha = load_candidate(
            binary_path, expected_binary_sha256
        )
    except Exception as exc:
        status.reason = f"candidate unavailable: {type(exc).__name__}: {exc}"
        yield status
        return

    replacement = make_fused_wrapper(original, candidate_forward)
    status.candidate_binary = str(binary)
    status.candidate_binary_sha256 = binary_sha
    try:
        cell.cell_contents = replacement
    except (AttributeError, TypeError, ValueError) as exc:
        status.reason = f"closure cell cannot be replaced: {type(exc).__name__}: {exc}"
        yield status
        return
    if cell.cell_contents is not replacement:
        cell.cell_contents = original
        status.reason = "closure cell replacement did not stick"
        yield status
        return

    status.enabled = True
    status.reason = "temporary exact norm wrapper installed"
    try:
        yield status
    finally:
        cell.cell_contents = original
        status.enabled = False
        status.restored = cell.cell_contents is original
        if not status.restored:
            status.reason = "failed to restore exact baseline callable"
        else:
            status.reason = "baseline callable restored"

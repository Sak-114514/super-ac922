"""Select a hash-pinned batch VAE probe with the original single-image fallback."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

if __package__:
    from .batch_contract import build_manifest, command, validate_outputs, write_manifest
else:
    from batch_contract import build_manifest, command, validate_outputs, write_manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _batch_probe(runtime: dict[str, Any]) -> Path | None:
    asset = runtime.get("vae_probe_batch")
    if asset is None:
        return None
    if not isinstance(asset, dict):
        raise ValueError("vae_probe_batch must contain path and sha256")
    path = Path(str(asset.get("path", ""))).resolve(strict=True)
    expected = asset.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("vae_probe_batch is missing its SHA-256 receipt")
    if _sha256(path) != expected:
        raise ValueError("batch VAE probe SHA-256 differs from its runtime receipt")
    return path


def encode_prepared_references(
    references: list[dict[str, Any]],
    *,
    runtime: dict[str, Any],
    job: Path,
    state: dict[str, Any],
    request_executor: Any,
    width: int,
    height: int,
    seed: int,
    single_encode: Callable[[dict[str, Any], Path, int], None],
) -> list[dict[str, Any]] | None:
    """Run one hash-pinned batch subprocess, or retain existing per-image calls."""
    if not 1 <= len(references) <= 4:
        raise ValueError("reference VAE batch must contain one to four images")

    output_dir = Path(job) / "vae"
    rows = []
    for index, reference in enumerate(references):
        prefix = Path(reference.get("vae_prefix") or output_dir / f"latent-{index:02d}")
        reference["vae_prefix"] = str(prefix)
        rows.append((reference, prefix, index))

    batch_probe = _batch_probe(runtime)
    if batch_probe is None:
        for reference, prefix, index in rows:
            if Path(str(prefix) + ".f32").exists() or Path(str(prefix) + ".json").exists():
                raise FileExistsError(f"VAE output already exists; refusing overwrite: {prefix}")
            single_encode(reference, prefix, index)
        return None

    manifest = build_manifest([
        {
            "order": reference.get("order", index),
            "role": reference.get("role", f"reference_{index + 1}"),
            "image_prefix": reference["image_prefix"],
            "output_prefix": str(prefix),
        }
        for reference, prefix, index in rows
    ], output_dir)
    manifest_path = output_dir / "batch-manifest.json"
    write_manifest(manifest_path, manifest)
    argv = command(batch_probe, Path(runtime["video_vae"]), manifest_path,
                   width=width, height=height, seed=seed, threads=4,
                   flash_attention=True)
    request_executor._run(argv, "visual_vae_reference_batch", job, state, runtime)
    return validate_outputs(manifest, seed)

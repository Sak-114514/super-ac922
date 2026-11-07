"""CPU-side manifest and output contract for one-load reference VAE encoding."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "h3-ref-vae-batch-v1"
MAX_REFERENCES = 4
NOISE_FORMULA = "latent * 0.999 + PhiloxRNG(seed).randn_like * 0.001"


def latent_f32_nbytes(shape: Any) -> int:
    """Validate the H3 VAE five-axis tensor and return its FP32 byte count."""
    if (not isinstance(shape, list) or len(shape) != 5
            or any(type(size) is not int or size <= 0 for size in shape)
            or shape[2:] != [1, 24, 1]):
        raise ValueError("H3 latent shape must be [W,H,1,24,1] with positive dimensions")
    values = 1
    for dimension in shape:
        values *= dimension
    return values * 4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    references: Iterable[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Build an ordered manifest from prepared RGB-F32 image prefixes."""
    rows = list(references)
    if not 1 <= len(rows) <= MAX_REFERENCES:
        raise ValueError("reference VAE batch must contain one to four images")

    output_dir = Path(output_dir).resolve()
    manifest_rows = []
    seen_outputs: set[Path] = set()
    for index, reference in enumerate(rows):
        order = reference.get("order", index)
        role = reference.get("role", f"reference_{index + 1}")
        image_prefix = Path(reference["image_prefix"]).resolve()
        if type(order) is not int or order != index:
            raise ValueError("reference order must be contiguous and match the input list")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"reference {index + 1} must have a nonempty role")
        for suffix in (".f32", ".json"):
            if not Path(str(image_prefix) + suffix).is_file():
                raise FileNotFoundError(f"reference {index + 1} is missing {suffix}")

        output_prefix = Path(reference.get("output_prefix",
                                           output_dir / f"latent-{index:02d}")).resolve()
        if output_prefix in seen_outputs:
            raise ValueError("reference output prefixes must be unique")
        seen_outputs.add(output_prefix)
        if any(Path(str(output_prefix) + suffix).exists() for suffix in (".f32", ".json")):
            raise FileExistsError(f"refusing to overwrite VAE output {output_prefix}")
        manifest_rows.append({
            "order": index,
            "role": role.strip(),
            "image_prefix": str(image_prefix),
            "output_prefix": str(output_prefix),
        })
    return {"schema": SCHEMA, "references": manifest_rows}


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def command(
    probe: Path,
    vae: Path,
    manifest_path: Path,
    *,
    width: int,
    height: int,
    seed: int,
    threads: int = 4,
    flash_attention: bool = True,
) -> list[str]:
    if type(width) is not int or width < 32 or type(height) is not int or height < 32:
        raise ValueError("target dimensions must be integers >= 32")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be positive")
    args = [str(probe), "--vae", str(vae), "--jobs-json", str(manifest_path),
            "--target-w", str(width), "--target-h", str(height),
            "--seed", str(seed), "--threads", str(threads)]
    if flash_attention:
        args.append("--fa")
    return args


def validate_outputs(manifest: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Validate the CPU-readable metadata emitted by the batch probe."""
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unexpected VAE batch manifest schema")
    references = manifest.get("references")
    if not isinstance(references, list) or not 1 <= len(references) <= MAX_REFERENCES:
        raise ValueError("VAE batch manifest has an invalid reference list")

    validated = []
    shared_load_seconds: float | None = None
    for index, row in enumerate(references):
        prefix = Path(row["output_prefix"])
        data_path, metadata_path = Path(str(prefix) + ".f32"), Path(str(prefix) + ".json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        output = metadata.get("output", {})
        noise = metadata.get("visual_noise", {})
        shape = output.get("shape")
        load_seconds = metadata.get("model_load_seconds")
        shared_seconds = metadata.get("shared_model_load_seconds")
        expected_bytes = latent_f32_nbytes(shape)
        expected_values = expected_bytes // 4
        if (metadata.get("status") != "encode_complete"
                or metadata.get("batch_order") != index
                or metadata.get("batch_size") != len(references)
                or metadata.get("role") != row["role"]
                or metadata.get("model_load_shared_across_batch") != (len(references) > 1)
                or metadata.get("input", {}).get("prefix") != row["image_prefix"]
                or noise.get("seed") != seed
                or noise.get("fresh_rng_per_image") is not True
                or noise.get("formula") != NOISE_FORMULA
                or not isinstance(load_seconds, (int, float))
                or not math.isfinite(load_seconds) or load_seconds < 0
                or not isinstance(shared_seconds, (int, float))
                or not math.isfinite(shared_seconds) or shared_seconds < 0
                or load_seconds != (shared_seconds if index == 0 else 0.0)
                or (shared_load_seconds is not None and shared_seconds != shared_load_seconds)
                or output.get("dtype") != "float32"
                or output.get("finite_values") != expected_values
                or not data_path.is_file()
                or data_path.stat().st_size != expected_bytes):
            raise ValueError(f"VAE batch result contract failed at reference {index}")
        shared_load_seconds = float(shared_seconds)
        validated.append({
            "order": index,
            "role": row["role"],
            "output_prefix": str(prefix),
            "bytes": data_path.stat().st_size,
            "sha256": _sha256(data_path),
            "model_load_seconds": load_seconds,
            "shared_model_load_seconds": shared_seconds,
            "encode_seconds": metadata.get("encode_seconds"),
        })
    return validated

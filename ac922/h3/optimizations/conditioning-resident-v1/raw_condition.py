"""Prepare source-bound raw ClipProj inputs through resident conditioning actors."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any


SERVICE_ROOT = Path(__file__).resolve().parents[2]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from client import encode, load_enabled_backend, mlp, preflight  # noqa: E402


GPU2_UUID = "GPU-e6529eb8-aa1f-1d02-5d63-dfb7995bf1eb"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_json_exclusive(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def encoder_request_fingerprint(prompt_file: Path, images: list[str | Path]) -> str:
    """Reproduce the native encoder's deterministic prompt/ordered-image key."""
    prompt_digest = sha(Path(prompt_file).resolve(strict=True))
    fingerprint = f"prompt={prompt_digest}|count={len(images)}"
    for index, image_value in enumerate(images):
        image = Path(image_value).expanduser().resolve(strict=True)
        if image.suffix != ".f32":
            raise ValueError(f"encoder reference must end in .f32: {image}")
        metadata = image.with_suffix(".json").resolve(strict=True)
        fingerprint += (f"|image[{index}]={sha(image)}"
                        f"|sidecar[{index}]={sha(metadata)}")
    return fingerprint


def validate_encode_reply(reply: dict[str, Any], prompt_file: Path,
                          images: list[str | Path]) -> str:
    expected_fingerprint = encoder_request_fingerprint(prompt_file, images)
    if (reply.get("op") != "encode_result"
            or reply.get("prompt_sha") != sha(Path(prompt_file))
            or type(reply.get("image_count")) is not int
            or reply.get("image_count") != len(images)
            or type(reply.get("tokens")) is not int
            or reply.get("tokens", 0) <= 0
            or reply.get("request_fingerprint") != expected_fingerprint):
        raise ValueError("resident encoder reply does not match the raw request fingerprint")
    return expected_fingerprint


def make_manifest(prompt: Path, source_images: list[str], prepared: list[dict[str, Any]],
                  condition: Path, tags: Path,
                  encoder_request_fingerprint: str) -> dict[str, Any]:
    tokens = tags.stat().st_size // 4
    if (tokens <= 0 or tags.stat().st_size % 4
            or condition.stat().st_size != tokens * 5120 * 4):
        raise ValueError("raw ClipProj output must be F32[token,5120] with I32[token] tags")
    return {
        "schema": "h3-comfy-cached-clip-v1", "raw_5120_pre_refiner": True,
        "prompt_sha256": sha(prompt),
        "encoder_request_fingerprint": encoder_request_fingerprint,
        "source_reference_sha256s": [sha(Path(path)) for path in source_images],
        "reference_sha256s": [sha(Path(row["image"])) for row in prepared],
        "reference_pixel_sha256s": [row["output_sha256"] for row in prepared],
        "token_count": tokens,
        "condition_f32": {"path": str(condition), "sha256": sha(condition),
                           "shape": [tokens, 5120], "dtype": "float32",
                           "layout": "token-major"},
        "token_tags_i32": {"path": str(tags), "sha256": sha(tags),
                            "shape": [tokens], "dtype": "int32"},
    }


def _prepare_references(root: Path, request: dict[str, Any], out: Path):
    sys.path.insert(0, str(root / "conditioning"))
    sys.path.insert(0, str(root / "conditioning/vendor"))
    from prepare_reference import prepare as resize
    from write_reference_f32 import prepare as pixels

    prepared = []
    images = []
    for index, path in enumerate(request["refs"]):
        source = Path(path).expanduser().resolve(strict=True)
        target = out / "references" / f"ref-{index:02d}.png"
        resize(source, target, canvas_w=request["width"],
               canvas_h=request["height"], multiple=32)
        pixels_record = pixels(target, target.with_suffix(""))
        prepared.append(pixels_record)
        images.append(str(target.resolve()))
    return prepared, images


def _cache_key(root: Path, job: Path, request: dict[str, Any], runtime: dict[str, Any],
               policy, encoder: dict[str, Any]) -> str:
    encoder_stats = []
    for key in ("text_gguf", "vision_gguf", "vision_probe", "mlp_head"):
        path = Path(encoder[key]).resolve(strict=True)
        stat = path.stat()
        encoder_stats.append([str(path), stat.st_size, stat.st_ino, stat.st_mtime_ns])
    identity = {
        "prompt": sha(job / "prompt.txt"),
        "refs": [sha(Path(path)) for path in request["refs"]],
        "canvas": [request["width"], request["height"]],
        "runtime": sha(root / "conditioning/runtime_assets.json"),
        "producer": sha(Path(__file__)),
        "backend_policy": policy.config_sha256,
        "backend_manifest": policy.manifest_sha256,
        "encoder_stats": encoder_stats,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare(root: Path, job: Path, result_file: Path, service_root: Path) -> dict[str, Any]:
    root, job, service_root = Path(root), Path(job), Path(service_root).resolve()
    request = read_json(job / "request.json")
    profile_id = str(request.get("profile", request.get("profile_id", "")))
    policy, runtime, profile = load_enabled_backend(service_root, root, profile_id)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != GPU2_UUID:
        raise RuntimeError("raw encoding must execute inside the existing physical GPU2 guard")

    encoder = runtime["encoder"]
    key = _cache_key(root, job, request, runtime, policy, encoder)
    cache = root / "var/larry-raw-condition-cache" / f"{key}.json"
    if cache.exists():
        cached = read_json(cache)
        manifest = read_json(Path(cached["raw_clip_manifest"]))
        if all(Path(manifest[key]["path"]).is_file()
               and sha(Path(manifest[key]["path"])) == manifest[key]["sha256"]
               for key in ("condition_f32", "token_tags_i32")):
            result = dict(cached, cache_hit=True)
            write_json_exclusive(result_file, result)
            return result

    out = job / "raw-condition"
    out.mkdir()
    (out / "references").mkdir()
    (out / "logs").mkdir()
    (out / "tap").mkdir()
    prepared, images = _prepare_references(root, request, out)

    from request_executor import _lock_gpu2
    lock_fd, _bound = _lock_gpu2(runtime)
    try:
        preflight(policy, runtime, profile)
        for label in ("encoder", "python"):
            if shutil.disk_usage("/home/debian").free < int(runtime["minimum_disk_free_bytes"]):
                raise OSError("existing server disk floor reached")
            if label == "encoder":
                encoder_images = [Path(image).with_suffix(".f32").resolve(strict=True)
                                  for image in images]
                encode_reply = encode(
                    policy, job / "prompt.txt", out / "tap/fa-0",
                    encoder_images)
                encode_request_fingerprint = validate_encode_reply(
                    encode_reply, job / "prompt.txt", encoder_images)
                tap = out / "tap/fa-0-tap.f32"
                for path in (tap, out / "tap/fa-0-tags.i32",
                             out / "tap/fa-0-token-ids.i32",
                             out / "tap/fa-0-qwen-positions.i32"):
                    if not path.is_file():
                        raise FileNotFoundError(f"resident encoder omitted output: {path}")
                input_manifest = out / "tap/encode-input-manifest.json"
                write_json_exclusive(input_manifest, {
                    "schema": "h3-conditioning-encode-input-v1",
                    "tap_layer": 24, "tap_width": 2560,
                    "tokens": int(encode_reply["tokens"]),
                    "prompt_sha256": sha(job / "prompt.txt"),
                    "ordered_reference_sha256s": [sha(Path(path)) for path in request["refs"]],
                    "encoder_request_fingerprint": encode_request_fingerprint,
                })
            else:
                mlp_reply = mlp(policy, tap, out / "clip", input_manifest)
                if (mlp_reply.get("op") != "mlp_result"
                        or int(mlp_reply.get("tokens", 0)) != int(encode_reply["tokens"])):
                    raise ValueError("resident MLP reply token count differs from encoder output")
    finally:
        import fcntl
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    condition = out / "clip/fa-0-condition.f32"
    tags = out / "clip/fa-0-tags.i32"
    manifest = make_manifest(job / "prompt.txt", request["refs"], prepared, condition, tags,
                             encode_request_fingerprint)
    manifest_path = out / "raw-clip.json"
    write_json_exclusive(manifest_path, manifest)
    result = {
        "raw_clip_manifest": str(manifest_path), "images": images,
        "reference_sha256s": manifest["reference_sha256s"], "cache_hit": False,
        "encoder_request_fingerprint": encode_request_fingerprint,
        "stages_executed": ["resident 4B vision/text", "resident ClipProj"],
        "refiner_executed": False, "vae_executed": False,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_json_exclusive(cache, result)
    write_json_exclusive(result_file, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="existing h3-fleet-20261102 runtime root")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    parser.add_argument("--service-root", type=Path, required=True,
                        help="canonical h3-service root containing conditioning policy")
    args = parser.parse_args()
    result = prepare(args.root, args.job, args.result_file, args.service_root)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

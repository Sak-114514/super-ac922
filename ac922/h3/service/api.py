#!/usr/bin/env python3
"""Local async H3 API for the validated Larry profiles and resident workers."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import hmac
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from service.catalog import (  # noqa: E402
    LEGACY_MODE_TIERS,
    LEGACY_PROFILE_ALIASES,
    choose_worker,
    load_catalog,
    resolve_request,
)
from service.director import PLAN_SCHEMA, DirectorPlanError, compile_plan  # noqa: E402
from service.payload_io import file_identity  # noqa: E402


TERMINAL_STAGES = {"done", "failed", "cancelled", "interrupted"}
ACTIVE_STAGES = {"preparing", "sampling", "posting"}
ASSET_ID_RE = re.compile(r"^asset_[0-9a-f]{32}$")
JOB_ID_RE = re.compile(r"^h3-[0-9TZ-]+-[0-9a-f]{8}$")
IMAGE_SIGNATURES = {
    "image/png": ("png", lambda data: data.startswith(b"\x89PNG\r\n\x1a\n")),
    "image/jpeg": ("jpg", lambda data: data.startswith(b"\xff\xd8\xff")),
    "image/webp": ("webp", lambda data: len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"),
}


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_kind(header: bytes) -> tuple[str, str] | None:
    for content_type, (extension, matches) in IMAGE_SIGNATURES.items():
        if matches(header):
            return content_type, extension
    return None


def _image_kind_from_file(path: Path) -> tuple[str, str] | None:
    with path.open("rb") as stream:
        return _image_kind(stream.read(16))


def _asset_row(root: Path, asset_id: str, asset_root: Path | None = None) -> dict[str, Any]:
    if not ASSET_ID_RE.fullmatch(asset_id):
        raise ApiError(400, "asset id is invalid")
    upload_root = Path(asset_root or (root / "data/assets"))
    rows = list(upload_root.glob(asset_id + ".*"))
    rows = [path for path in rows if path.suffix != ".json" and path.is_file()]
    if len(rows) != 1:
        raise ApiError(404, "uploaded asset was not found")
    path = rows[0].resolve(strict=True)
    if not path.is_relative_to(upload_root.resolve()):
        raise ApiError(400, "asset path is outside the upload store")
    sidecar = path.with_suffix(".json")
    metadata = read_json(sidecar) if sidecar.is_file() else {}
    content_type = metadata.get("content_type") or mimetypes.guess_type(path.name)[0]
    kind = _image_kind_from_file(path)
    if kind is None or kind[0] != content_type:
        raise ApiError(400, "uploaded asset signature or metadata is invalid")
    return {
        "asset_id": asset_id,
        "source_path": str(path),
        "sha256": metadata.get("sha256") or sha256_file(path),
        "bytes": path.stat().st_size,
        "content_type": content_type,
        "extension": kind[1],
    }


def asset_binding_matches(stats: dict[str, Any], profile: dict[str, Any],
                          assets: dict[str, Any]) -> bool:
    """Check socket-reported loaded asset receipts against the selected profile."""
    try:
        identity = stats.get("profile_identity") or {}
        receipt = identity.get("asset_receipt_verified") or identity.get("asset_receipt")
        base, lora = assets[profile["assets"]["base"]], assets[profile["assets"]["lora"]]
        if isinstance(receipt, dict):
            rows = receipt.get("assets") if isinstance(receipt.get("assets"), list) else None
            if rows is not None:
                by_path = {str(row.get("path") or row.get("resolved")): row for row in rows}
                base_row = by_path.get(base.get("path"))
                lora_row = by_path.get(lora.get("path"))
                if base_row is None:
                    base_row = next((row for row in rows if row.get("sha256") == base["sha256"]), None)
                if lora_row is None:
                    lora_row = next((row for row in rows if row.get("sha256") == lora["sha256"]), None)
                return (base_row is not None and lora_row is not None
                        and base_row.get("sha256") == base["sha256"]
                        and lora_row.get("sha256") == lora["sha256"])
            base_row = receipt.get("base")
            lora_row = receipt.get("adapter") or receipt.get("lora")
            return (isinstance(base_row, dict) and isinstance(lora_row, dict)
                    and base_row.get("sha256") == base["sha256"]
                    and lora_row.get("sha256") == lora["sha256"])
        if isinstance(receipt, list):
            by_sha = {row.get("sha256") for row in receipt if isinstance(row, dict)}
            return base.get("sha256") in by_sha and lora.get("sha256") in by_sha
    except (KeyError, TypeError, AttributeError):
        return False
    return False


class H3API:
    """Persistent JSON-backed queue and resident worker scheduler."""

    def __init__(self, root: str | Path | None = None,
                 legacy_root: str | Path | None = None,
                 config: dict[str, Any] | None = None,
                 token: str | None = None,
                 catalog_root: str | Path | None = None,
                 worker_probe=None):
        self.catalog_root = Path(catalog_root or SERVICE_ROOT).resolve()
        if config is None:
            config = read_json(self.catalog_root / "config/service.json")
        self.config = copy.deepcopy(config)
        self.root = Path(root or self.config["target_server_root"]).resolve()
        self.legacy_root = Path(legacy_root or self.config["legacy_runtime_root"]).resolve()
        self.assets, self.profiles, self.workers = load_catalog(self.catalog_root)
        self.generator_rows = self.workers["generators"]
        self.shared = self.workers.get("shared", {})
        self.jobs_root = self.root / self.config.get("job_root", "data/jobs")
        self.asset_root = self.root / self.config.get("asset_root", "data/assets")
        self.idempotency_path = self.root / "data/idempotency.json"
        self.gpu2_queue = Path(self.shared.get("queue", self.legacy_root / "spool/gpu2"))
        self.guard_builder = Path(self.shared.get("guard_record_builder", "")) if self.shared.get("guard_record_builder") else None
        self.python = str(self.shared.get("python", "python3"))
        self.token = token if token is not None else self._read_token()
        self.worker_probe = worker_probe or self._probe_worker
        self.lock = threading.RLock()
        self.submit_lock = threading.Lock()
        self.draining = False
        self.stop_event = threading.Event()
        self.scheduler_wake = threading.Event()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.idempotency: dict[str, dict[str, str]] = {}
        self.worker_busy: dict[str, str] = {}
        self.live_workers: dict[str, dict[str, Any]] = {}
        self.routing_cache: dict[str, tuple[tuple[int, ...], bool, int]] = {}
        self._scheduler_thread: threading.Thread | None = None
        self.pool = ThreadPoolExecutor(max_workers=max(1, len(self.generator_rows)),
                                       thread_name_prefix="h3-job")
        self.post_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-post")
        self.probe_pool = ThreadPoolExecutor(max_workers=max(1, len(self.generator_rows)),
                                              thread_name_prefix="h3-worker-probe")
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.asset_root.mkdir(parents=True, exist_ok=True)
        self._load_persisted_state()

    def _read_token(self) -> str:
        path = Path(self.config["api_token_file"])
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError("configured API token file is unavailable") from exc
        if not token:
            raise RuntimeError("configured API token file is empty")
        return token

    def _load_persisted_state(self) -> None:
        if self.idempotency_path.is_file():
            value = read_json(self.idempotency_path)
            self.idempotency = value.get("entries", {})
        for status_path in sorted(self.jobs_root.glob("*/status.json")):
            try:
                row = read_json(status_path)
            except (OSError, ValueError):
                continue
            job_id = status_path.parent.name
            if not JOB_ID_RE.fullmatch(job_id):
                continue
            stage = row.get("stage", row.get("status"))
            if stage in ACTIVE_STAGES or stage in ("reserved", "encoding", "waiting_for_decode", "decoding", "muxing"):
                row.update(stage="interrupted", status="failed", error_class="interrupted",
                           error="API restarted during an active operation; uncertain sampling is not replayed",
                           executed_gpu=None, updated_at=time.time())
                write_json(status_path, row)
            self.jobs[job_id] = row

    def start(self) -> None:
        if self._scheduler_thread is not None:
            return
        self._scheduler_thread = threading.Thread(target=self._scheduler,
                                                  name="h3-api-scheduler", daemon=True)
        self._scheduler_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.scheduler_wake.set()
        if self._scheduler_thread is not None and self._scheduler_thread is not threading.current_thread():
            self._scheduler_thread.join(timeout=5)
        self.pool.shutdown(wait=True, cancel_futures=False)
        self.post_pool.shutdown(wait=True, cancel_futures=False)
        self.probe_pool.shutdown(wait=True, cancel_futures=False)

    @staticmethod
    def _status_alias(stage: str) -> str:
        return {"preparing": "encoding", "interrupted": "failed"}.get(stage, stage)

    @staticmethod
    def _progress(stage: str) -> float:
        return {"queued": 0.0, "preparing": 0.05, "sampling": 0.15,
                "posting": 0.8, "done": 1.0, "failed": 1.0,
                "cancelled": 1.0, "interrupted": 1.0}.get(stage, 0.0)

    def _update(self, job_id: str, stage: str, **values: Any) -> dict[str, Any]:
        with self.lock:
            row = self.jobs[job_id]
            now = time.time()
            row.update(values)
            row["stage"] = stage
            row["status"] = self._status_alias(stage)
            row["progress"] = self._progress(stage)
            row["updated_at"] = now
            row.setdefault("stage_times", {}).setdefault(stage, now)
            write_json(self.jobs_root / job_id / "status.json", row)
            if stage == "queued":
                self.scheduler_wake.set()
            else:
                self.routing_cache.pop(job_id, None)
            return copy.deepcopy(row)

    def _resolve_profile(self, body: dict[str, Any]) -> tuple[str, str, bool]:
        raw_profile = body.get("profile")
        explicit = isinstance(raw_profile, str) or ("mode" in body and "tier" in body)
        if raw_profile is None:
            mode, tier = body.get("mode"), body.get("tier")
            if mode is None and tier is None:
                profile_id = self.config["default_profile"]
                raw_profile = profile_id
            else:
                profile_id = LEGACY_MODE_TIERS.get((mode, tier))
                if profile_id is None:
                    raise ApiError(400, "mode/tier does not select a supported Larry profile")
                raw_profile = profile_id
        else:
            profile_id = self.config.get("profile_aliases", {}).get(
                raw_profile, LEGACY_PROFILE_ALIASES.get(raw_profile, raw_profile))
        if profile_id not in self.profiles:
            if raw_profile == "fasth3-t2v":
                raise ApiError(400, "legacy FastH3 profile is not dispatched; select a Larry T2V profile")
            raise ApiError(400, "unsupported profile: " + str(raw_profile))
        profile = self.profiles[profile_id]
        if body.get("mode") is not None:
            mode_alias = {"ref2v": "reference-video", "t2v": "text-video"}.get(body["mode"], body["mode"])
            if mode_alias != profile.get("mode"):
                raise ApiError(400, "mode does not match the selected profile")
        if body.get("tier") is not None:
            expected = "544p-5s" if profile_id.endswith("544") else "720p"
            if body["tier"] != expected:
                raise ApiError(400, "tier does not match the selected profile")
        return profile_id, str(raw_profile), explicit

    def _source_for_reference(self, value: Any, index: int,
                              *, asset_only: bool = False) -> dict[str, Any]:
        role = f"reference_{index + 1}"
        asset_id = None
        if isinstance(value, dict):
            role_value = value.get("role")
            if role_value is not None:
                if not isinstance(role_value, str) or not role_value.strip() or len(role_value) > 120:
                    raise ApiError(400, "reference role must be a nonempty string up to 120 characters")
                role = role_value.strip()
            asset_id = value.get("asset_id")
            path_value = value.get("path") or value.get("source_path")
            if asset_id is None and path_value is None:
                raise ApiError(400, "reference object needs asset_id or path")
        elif isinstance(value, str):
            if ASSET_ID_RE.fullmatch(value):
                asset_id = value
                path_value = None
            else:
                path_value = value
        else:
            raise ApiError(400, "each reference must be an asset id, path, or reference object")

        if asset_id is not None:
            if not isinstance(asset_id, str):
                raise ApiError(400, "asset_id must be a string")
            row = _asset_row(self.root, asset_id, self.asset_root)
            row["role"] = role
            return row
        if asset_only:
            raise ApiError(400, "asset_ids entries must be uploaded asset ids")
        if not isinstance(path_value, str) or not path_value:
            raise ApiError(400, "reference path must be a nonempty string")
        source = Path(path_value).expanduser()
        if not source.is_absolute():
            raise ApiError(400, "reference paths must be absolute; upload an image to receive an asset id")
        try:
            source = source.resolve(strict=True)
        except OSError as exc:
            raise ApiError(400, "reference image path is not available") from exc
        if not source.is_file():
            raise ApiError(400, "reference image path is not a regular file")
        size = source.stat().st_size
        if not 0 < size <= int(self.config.get("asset_upload_max_bytes", 20 << 20)):
            raise ApiError(400, "reference image size is outside the configured limit")
        kind = _image_kind_from_file(source)
        if kind is None:
            raise ApiError(415, "reference must be a PNG, JPEG, or WebP image")
        return {"asset_id": None, "source_path": str(source), "sha256": sha256_file(source),
                "bytes": size, "content_type": kind[0], "extension": kind[1], "role": role}

    def _resolve_references(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        if "refs" in body and "asset_ids" in body:
            raise ApiError(400, "use refs or asset_ids, not both")
        values = body.get("refs", body.get("asset_ids", []))
        if not isinstance(values, list):
            raise ApiError(400, "refs/asset_ids must be an ordered list")
        return [self._source_for_reference(value, index, asset_only=("asset_ids" in body))
                for index, value in enumerate(values)]

    def _normalize(self, body: dict[str, Any], references: list[dict[str, Any]]) -> tuple[dict[str, Any], bool, str]:
        allowed = {
            "profile", "mode", "tier", "orientation", "prompt", "refs", "asset_ids",
            "steps", "seed", "width", "height", "frames", "fps", "duration_seconds",
            "duration", "priority", "dryrun", "dispatch_mode", "director_plan",
            "client_metadata", "reference_count", "cfg", "lora_strength", "video_shift",
            "audio_shift", "idempotency_key",
        }
        unknown = sorted(set(body) - allowed)
        if unknown:
            raise ApiError(400, "unsupported settings: " + ", ".join(unknown))
        prompt = body.get("prompt")
        plan = body.get("director_plan")
        schema = plan.get("schema") if isinstance(plan, dict) else None
        typed_plan = isinstance(schema, str) and schema.startswith("h3-director-plan-")
        if not typed_plan and (not isinstance(prompt, str) or not prompt.strip()):
            raise ApiError(400, "prompt must be a nonempty string")
        profile_id, requested_profile, explicit_profile = self._resolve_profile(body)
        profile = self.profiles[profile_id]
        if not profile.get("enabled") or profile.get("lifecycle") == "planned":
            raise ApiError(400, profile.get("unavailable_reason", "profile is not enabled"))
        resolved_paths = [item["source_path"] for item in references]
        catalog_request = {key: body[key] for key in (
            "orientation", "width", "height", "frames", "fps", "steps", "seed",
            "duration_seconds", "duration", "cfg", "lora_strength", "video_shift", "audio_shift")
            if key in body}
        catalog_request["profile"] = profile_id
        catalog_request["refs"] = resolved_paths
        if "reference_count" in body:
            catalog_request["reference_count"] = body["reference_count"]
        try:
            effective = resolve_request(profile, catalog_request, self.assets)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ApiError(400, str(exc)) from exc
        if effective["reference_count"] != len(references):
            raise ApiError(400, "reference count does not match uploaded/reference paths")
        if profile.get("mode") == "text-video" and references:
            raise ApiError(400, "text-to-video profiles do not accept reference images")

        dryrun = body.get("dryrun", False)
        if type(dryrun) is not bool:
            raise ApiError(400, "dryrun must be a boolean")
        dispatch_mode = body.get("dispatch_mode", "auto")
        if dispatch_mode not in ("auto", "resident"):
            raise ApiError(400, "use auto or resident; the service chooses a compatible resident actor")
        priority = body.get("priority", 5)
        if type(priority) is not int or not 0 <= priority <= 9:
            raise ApiError(400, "priority must be an integer in [0,9]")
        for field in ("director_plan", "client_metadata"):
            if field in body and not isinstance(body[field], dict):
                raise ApiError(400, field + " must be a JSON object")
            if field in body and len(json.dumps(body[field], ensure_ascii=False).encode()) > 256 << 10:
                raise ApiError(400, field + " exceeds 256 KiB")

        if typed_plan:
            try:
                compiled = compile_plan(plan, mode=profile["mode"], frames=effective["frames"],
                                        fps=effective["fps"], references=references)
            except DirectorPlanError as exc:
                raise ApiError(422, f"director plan: {exc}") from exc
            if prompt is not None and prompt != compiled:
                raise ApiError(422, "prompt differs from the compiled director plan")
            prompt = compiled

        requested_params = copy.deepcopy(effective["requested_params"])
        requested_params["profile"] = requested_profile
        request_document = {
            "schema": "h3-request-v1",
            "profile": profile_id,
            "profile_id": profile_id,
            "requested_profile": requested_profile,
            "profile_lifecycle": profile.get("lifecycle"),
            "mode": profile["mode"],
            "prompt": prompt,
            "refs": [],
            "reference_assets": [],
            "reference_count": effective["reference_count"],
            "width": effective["width"],
            "height": effective["height"],
            "frames": effective["frames"],
            "fps": effective["fps"],
            "steps": effective["steps"],
            "seed": effective["seed"],
            "cfg": effective["cfg"],
            "lora_strength": effective["lora_strength"],
            "video_shift": effective["video_shift"],
            "audio_shift": effective["audio_shift"],
            "scheduler": profile["sampling"]["scheduler"],
            "requested_duration_seconds": effective["requested_duration_seconds"],
            "effective_duration_seconds": round(effective["effective_duration_seconds"], 6),
            "requested_params": requested_params,
            "effective_params": effective["effective_params"],
            "priority": priority,
            "dryrun": dryrun,
            "dispatch_mode": dispatch_mode,
            "director_plan": copy.deepcopy(body.get("director_plan")),
            "client_metadata": copy.deepcopy(body.get("client_metadata")),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return request_document, explicit_profile, profile_id

    def preview_director(self, body: dict[str, Any]) -> dict[str, Any]:
        plan = body.get("director_plan")
        if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
            raise ApiError(422, f"director_plan with schema {PLAN_SCHEMA} is required")
        refs = self._resolve_references(body)
        request, _, _ = self._normalize(body, refs)
        prompt = request["prompt"]
        return {"schema": "h3-director-preview-v1", "profile": request["profile"],
                "mode": request["mode"], "width": request["width"], "height": request["height"],
                "frames": request["frames"], "fps": request["fps"], "steps": request["steps"],
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "references": [{"picture": index + 1, "asset_id": ref["asset_id"],
                                "role": ref["role"], "sha256": ref["sha256"]}
                               for index, ref in enumerate(refs)],
                "text_elements": copy.deepcopy(plan.get("text_elements", [])), "executed_gpu": False}

    def upload_asset(self, data: bytes, content_type: str) -> dict[str, Any]:
        max_bytes = int(self.config.get("asset_upload_max_bytes", 20 << 20))
        if not data or len(data) > max_bytes:
            raise ApiError(413, f"image upload must be between 1 and {max_bytes} bytes")
        kind = _image_kind(data[:16])
        if kind is None:
            raise ApiError(415, "reference upload must be a PNG, JPEG, or WebP image")
        if content_type.split(";", 1)[0].strip().lower() != kind[0]:
            raise ApiError(415, "Content-Type does not match the uploaded image")
        asset_id = "asset_" + uuid.uuid4().hex
        path = self.asset_root / f"{asset_id}.{kind[1]}"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        digest = hashlib.sha256(data).hexdigest()
        row = {"asset_id": asset_id, "path": str(path), "sha256": digest,
               "bytes": len(data), "content_type": kind[0], "created_at": time.time()}
        write_json(path.with_suffix(".json"), row)
        return {key: row[key] for key in ("asset_id", "sha256", "bytes", "content_type")}

    def submit(self, body: dict[str, Any], idempotency_key: str | None = None) -> tuple[dict[str, Any], bool]:
        references = self._resolve_references(body)
        request_document, explicit_profile, profile_id = self._normalize(body, references)
        supplied_key = idempotency_key or body.get("idempotency_key")
        if supplied_key is not None:
            if not isinstance(supplied_key, str) or not supplied_key.strip() or len(supplied_key) > 256:
                raise ApiError(400, "Idempotency-Key must be a nonempty string up to 256 characters")
            supplied_key = supplied_key.strip()
        request_hash = hashlib.sha256(json.dumps(
            {"body": {key: value for key, value in body.items() if key != "idempotency_key"},
             "reference_sha256": [row["sha256"] for row in references]},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

        with self.submit_lock:
            with self.lock:
                if self.draining:
                    raise ApiError(503, "service is draining; new jobs are paused")
                if supplied_key and supplied_key in self.idempotency:
                    prior = self.idempotency[supplied_key]
                    if prior.get("request_sha256") != request_hash:
                        raise ApiError(409, "Idempotency-Key was already used for a different request")
                    row = copy.deepcopy(self.jobs.get(prior["job_id"], {}))
                    if not row:
                        raise ApiError(409, "idempotent job record is unavailable")
                    row["queue_pos"] = self.queue_position(prior["job_id"])
                    row["reused"] = True
                    return row, False

            profile = self.profiles[profile_id]
            if not any(profile_id in worker.get("profiles", [])
                       and request_document["frames"] <= int(worker.get("max_frames", 10**9))
                       for worker in self.generator_rows if worker.get("enabled", True)):
                raise ApiError(400, "no configured generator supports this profile and frame count")

            job_id = "h3-" + datetime.now().strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
            job_dir = self.jobs_root / job_id
            job_dir.mkdir(parents=True, exist_ok=False)
            try:
                refs_dir = job_dir / "references"
                reference_rows = []
                for index, source in enumerate(references):
                    destination = refs_dir / f"ref-{index + 1:02d}.{source['extension']}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source["source_path"], destination)
                    digest = sha256_file(destination)
                    if digest != source["sha256"]:
                        raise ApiError(409, "reference image changed while it was being copied")
                    reference_rows.append({
                        "order": index,
                        "role": source["role"],
                        "asset_id": source["asset_id"],
                        "path": str(destination.resolve()),
                        "sha256": digest,
                        "bytes": destination.stat().st_size,
                        "content_type": source["content_type"],
                    })
                request_document["refs"] = [row["path"] for row in reference_rows]
                request_document["reference_assets"] = reference_rows
                request_document["explicit_profile"] = explicit_profile
                request_document["idempotency_key"] = supplied_key
                write_json(job_dir / "request.json", request_document)
                (job_dir / "prompt.txt").write_text(request_document["prompt"], encoding="utf-8")
                write_json(job_dir / "refs.json", reference_rows)
                now = time.time()
                row = {
                    "job_id": job_id,
                    "profile": profile_id,
                    "requested_profile": request_document["requested_profile"],
                    "mode": profile["mode"],
                    "stage": "queued",
                    "status": "queued",
                    "progress": 0.0,
                    "priority": request_document["priority"],
                    "created_at": now,
                    "updated_at": now,
                    "requested_params": request_document["requested_params"],
                    "effective_params": request_document["effective_params"],
                    "requested_duration_seconds": request_document["requested_duration_seconds"],
                    "effective_duration_seconds": request_document["effective_duration_seconds"],
                    "executed_gpu": None,
                    "dryrun": request_document["dryrun"],
                }
                with self.lock:
                    if self.draining:
                        raise ApiError(503, "service is draining; new jobs are paused")
                    self.jobs[job_id] = row
                    try:
                        if request_document["dryrun"]:
                            self._update(job_id, "done", executed_gpu=False, result_kind="request_only",
                                         gpu_validation="not_run", artifact=None)
                        else:
                            self._update(job_id, "queued", executed_gpu=None)
                        result = copy.deepcopy(self.jobs[job_id])
                        result["queue_pos"] = self.queue_position(job_id)
                        if supplied_key:
                            self.idempotency[supplied_key] = {"request_sha256": request_hash, "job_id": job_id}
                            write_json(self.idempotency_path, {"schema": "h3-idempotency-v1",
                                                               "entries": self.idempotency})
                    except Exception:
                        self.jobs.pop(job_id)
                        if supplied_key:
                            self.idempotency.pop(supplied_key, None)
                        raise
                    return result, True
            except Exception:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise

    def queue_position(self, job_id: str) -> int:
        with self.lock:
            target = self.jobs.get(job_id)
            if target is None or target.get("stage") != "queued":
                return 0
            key = target.get("priority", 5), target.get("created_at", 0)
            rank = 1
            before_target = True
            for other_id, row in self.jobs.items():
                if other_id == job_id:
                    before_target = False
                elif row.get("stage") == "queued":
                    other_key = row.get("priority", 5), row.get("created_at", 0)
                    rank += other_key < key or (before_target and other_key == key)
            return rank

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = copy.deepcopy(self.jobs.get(job_id))
            if row is not None and row.get("stage") == "queued":
                row["queue_pos"] = self.queue_position(job_id)
        return row

    def abort(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            row = self.jobs.get(job_id)
            if row is None:
                raise ApiError(404, "unknown job")
            if row.get("stage") in TERMINAL_STAGES:
                raise ApiError(409, "job is already terminal")
            if row.get("stage") == "posting":
                raise ApiError(409, "postprocessing has started and cannot be stopped safely; wait for its terminal result")
            row["abort_requested"] = True
            if row.get("stage") == "queued":
                self._update(job_id, "cancelled", error="aborted while queued", error_class="aborted",
                             executed_gpu=False, artifact=None)
            else:
                self._update(job_id, row.get("stage", "preparing"), abort_requested=True)
            return {"job_id": job_id, "abort_requested": True,
                    "note": "in-flight work stops at a safe phase boundary"}

    def drain(self) -> dict[str, Any]:
        with self.lock:
            self.draining = True
            self.scheduler_wake.set()
        result = self.health(probe=True)
        result["accepted"] = True
        return result

    def _probe_worker(self, worker: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._rpc(worker["socket"], {"op": "stats", "v": 1}, timeout=2)
            stats = response.get("stats", {})
            profile = self.profiles[worker["default_profile"]]
            matches = asset_binding_matches(stats, profile, self.assets)
            identity = stats.get("profile_identity") or {}
            receipt = identity.get("asset_receipt_verified") or {}
            expected_base = self.assets[profile["assets"]["base"]]
            expected_lora = self.assets[profile["assets"]["lora"]]
            receipt_rows = (receipt.get("assets") if isinstance(receipt, dict)
                            and isinstance(receipt.get("assets"), list) else receipt)
            if isinstance(receipt_rows, list):
                base_sha = next((row.get("sha256") for row in receipt_rows
                                 if isinstance(row, dict) and row.get("sha256") == expected_base["sha256"]), None)
                lora_sha = next((row.get("sha256") for row in receipt_rows
                                 if isinstance(row, dict) and row.get("sha256") == expected_lora["sha256"]), None)
            elif isinstance(receipt, dict):
                base_sha = (receipt.get("base") or {}).get("sha256")
                lora_sha = (receipt.get("adapter") or receipt.get("lora") or {}).get("sha256")
            else:
                base_sha = lora_sha = None
            stage = stats.get("stage")
            busy = bool(stats.get("busy_task_id")) or stage not in ("ready", "idle")
            loaded_profile = stats.get("profile")
            gpu_matches = stats.get("gpu") == worker["gpu"]
            actual_uuid = stats.get("gpu_uuid") or (stats.get("profile_identity") or {}).get("gpu_uuid")
            uuid_matches = actual_uuid == worker.get("uuid") if worker.get("uuid") else True
            ready = bool(response.get("ok") and stats.get("loaded") is True and not busy
                         and loaded_profile == worker["default_profile"] and matches
                         and gpu_matches and uuid_matches and not stats.get("fatal")
                         and not stats.get("shutdown_requested"))
            return {
                "id": worker["id"], "gpu": worker["gpu"], "ready": ready,
                "busy": busy or bool(self.worker_busy.get(worker["id"])),
                "stage": stage or "unknown", "profile": loaded_profile,
                "configured_profiles": list(worker.get("profiles", [])),
                "pid": stats.get("pid"), "jobs_completed": stats.get("jobs_completed"),
                "asset_binding_matches": matches,
                "asset_family": self.assets[profile["assets"]["base"]].get("family"),
                "asset_sha256": {"base": base_sha, "lora": lora_sha},
                "expected_asset_sha256": {"base": expected_base["sha256"],
                                           "lora": expected_lora["sha256"]},
                "profile_identity": copy.deepcopy(identity),
                "guard_dir": stats.get("guard_dir") or identity.get("guard_dir"),
                "error": None if response.get("ok") else response.get("error"),
            }
        except Exception as exc:  # a missing resident actor is a health result, not an API failure
            return {"id": worker.get("id"), "gpu": worker.get("gpu"), "ready": False,
                    "busy": bool(self.worker_busy.get(worker.get("id", ""))),
                    "stage": "not_running", "profile": None,
                    "configured_profiles": list(worker.get("profiles", [])),
                    "asset_binding_matches": False, "error": f"{type(exc).__name__}: {exc}"}

    @staticmethod
    def _rpc(path: str | Path, request: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout)
            connection.connect(str(path))
            connection.sendall((json.dumps(request, separators=(",", ":")) + "\n").encode())
            data = bytearray()
            while len(data) < 1 << 20:
                chunk = connection.recv(65536)
                if not chunk:
                    break
                data.extend(chunk)
                if b"\n" in chunk:
                    break
        if not data:
            raise RuntimeError("resident actor returned no response")
        value = json.loads(bytes(data).split(b"\n", 1)[0])
        if not isinstance(value, dict):
            raise ValueError("resident actor returned a non-object response")
        return value

    def _worker_snapshot(self) -> dict[str, dict[str, Any]]:
        futures = {worker["id"]: self.probe_pool.submit(self.worker_probe, worker)
                   for worker in self.generator_rows}
        snapshots = {}
        for worker_id, future in futures.items():
            try:
                snapshots[worker_id] = future.result()
            except Exception as exc:
                snapshots[worker_id] = {"id": worker_id, "ready": False,
                                        "busy": False, "stage": "probe_error",
                                        "asset_binding_matches": False,
                                        "error": f"{type(exc).__name__}: {exc}"}
        with self.lock:
            for worker_id, job_id in self.worker_busy.items():
                if worker_id in snapshots:
                    snapshots[worker_id]["busy"] = True
                    snapshots[worker_id]["busy_job_id"] = job_id
            self.live_workers = copy.deepcopy(snapshots)
        return snapshots

    def health(self, *, probe: bool = True) -> dict[str, Any]:
        snapshots = self._worker_snapshot() if probe else copy.deepcopy(self.live_workers)
        with self.lock:
            active = sum(row.get("stage") in ACTIVE_STAGES for row in self.jobs.values())
            queued = sum(row.get("stage") == "queued" for row in self.jobs.values())
            enabled_count = sum(worker.get("enabled", True) for worker in self.generator_rows)
            ready_count = sum(bool(snapshots.get(worker["id"], {}).get("ready"))
                              for worker in self.generator_rows if worker.get("enabled", True))
            return {
                "ok": True,
                "service_id": "h3-unified-api",
                "root": str(self.root),
                "pid": os.getpid(),
                "port": int(self.config.get("api_port", 8765)),
                "state": "draining" if self.draining else ("ready" if ready_count == enabled_count else "degraded"),
                "ready": ready_count == enabled_count,
                "draining": self.draining,
                "active_jobs": active,
                "queued_jobs": queued,
                "ready_workers": ready_count,
                "requested_workers": enabled_count,
                "workers": [{key: value for key, value in row.items()
                             if key in ("id", "gpu", "ready", "busy", "busy_job_id", "stage",
                                        "profile", "configured_profiles", "pid", "jobs_completed",
                                        "asset_binding_matches", "asset_family", "asset_sha256",
                                        "expected_asset_sha256", "error")}
                            for row in snapshots.values()],
            }

    def _routing_options(self, job_id: str) -> tuple[bool, int]:
        path = self.jobs_root / job_id / "request.json"
        fingerprint = file_identity(path.stat())
        cached = self.routing_cache.get(job_id)
        if cached and cached[0] == fingerprint:
            return cached[1], cached[2]
        with path.open("r", encoding="utf-8") as stream:
            observed = file_identity(os.fstat(stream.fileno()))
            request = json.load(stream)
            if file_identity(os.fstat(stream.fileno())) != observed:
                raise ValueError(f"request changed while reading route options: {path}")
        if file_identity(path.stat()) != observed:
            raise ValueError(f"request was replaced while reading route options: {path}")
        if not isinstance(request, dict):
            raise ValueError(f"expected a JSON object: {path}")
        explicit = bool(request.get("explicit_profile"))
        frames = int(request["frames"])
        self.routing_cache[job_id] = observed, explicit, frames
        return explicit, frames

    def _scheduler(self) -> None:
        interval = max(0.1, float(self.config.get("gpu2_poll_s", 0.5)))
        while not self.stop_event.is_set():
            with self.lock:
                pending = not self.draining and any(
                    row.get("stage") == "queued" for row in self.jobs.values())
            if not pending:
                self.scheduler_wake.wait()
                self.scheduler_wake.clear()
                continue
            snapshots = self._worker_snapshot()
            with self.lock:
                if self.draining or self.stop_event.is_set():
                    continue
                queued = sorted((row for row in self.jobs.values()
                                 if row.get("stage") == "queued"),
                                key=lambda row: (row.get("priority", 5), row.get("created_at", 0)))
                for row in queued:
                    job_id = row["job_id"]
                    try:
                        explicit, frames = self._routing_options(job_id)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        self._update(job_id, "failed", error=str(exc), error_class="request_error")
                        continue
                    worker = choose_worker(
                        row["profile"], self.workers, snapshots,
                        explicit_profile=explicit, frames=frames)
                    if worker is None:
                        continue
                    if worker["id"] in self.worker_busy:
                        continue
                    self.worker_busy[worker["id"]] = row["job_id"]
                    snapshot = copy.deepcopy(snapshots.get(worker["id"], {}))
                    # The next job in this pass must see the slot just reserved.
                    snapshots[worker["id"]].update(busy=True, busy_job_id=job_id)
                    self._update(row["job_id"], "preparing", worker_id=worker["id"],
                                 gpu=worker["gpu"], worker_profile=snapshot.get("profile"),
                                 executed_gpu=None)
                    self.pool.submit(self._run_job, row["job_id"], copy.deepcopy(worker), snapshot)
            self.scheduler_wake.wait(interval)
            self.scheduler_wake.clear()

    def _ensure_not_aborted(self, job_id: str) -> None:
        row = self.get_job(job_id)
        if row and row.get("abort_requested"):
            raise ApiError(409, "job aborted at a safe phase boundary")

    def _gpu2(self, operation: str, job_id: str, result_path: Path, *, post_attempt: int = 0) -> dict[str, Any]:
        if operation not in ("h3-prepare-v2", "h3-post-v2"):
            raise ValueError("untrusted GPU2 operation")
        timeout = int(self.config.get("job_timeout_s", 7200))
        task_id = f"{job_id}-{operation}"
        if post_attempt:
            if operation != "h3-post-v2" or post_attempt != 1:
                raise ValueError("only one explicit post-only retry is supported")
            task_id += f"-retry{post_attempt}"
        for state in ("NEW", "RUNNING", "DONE", "FAILED"):
            if (self.gpu2_queue / state / f"{task_id}.json").exists():
                raise RuntimeError("GPU2 task id already exists; refusing duplicate execution")
        task = {
            "task_id": task_id,
            "operation": operation,
            "values": {"root": str(self.legacy_root), "job": str(self.jobs_root / job_id),
                       "result_file": str(result_path)},
            "result_file": str(result_path),
            "log": str(self.jobs_root / job_id / f"{operation}.log"),
            "timeout_s": timeout,
        }
        queue_new = self.gpu2_queue / "NEW"
        queue_new.mkdir(parents=True, exist_ok=True)
        write_json(queue_new / f"{task_id}.json", task)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            failed = self.gpu2_queue / "FAILED" / f"{task_id}.json"
            done = self.gpu2_queue / "DONE" / f"{task_id}.json"
            if failed.is_file():
                payload = read_json(failed)
                raise RuntimeError(payload.get("error") or payload.get("error_class") or f"{operation} failed")
            if done.is_file():
                payload = read_json(done)
                if payload.get("status") != "DONE" or not isinstance(payload.get("result"), dict):
                    raise RuntimeError(f"{operation} returned an invalid DONE envelope")
                return payload
            self._ensure_not_aborted(job_id)
            time.sleep(max(0.1, float(self.config.get("gpu2_poll_s", 0.5))))
        raise TimeoutError(f"GPU2 operation exceeded its configured deadline: {task_id}")

    def _validate_preparation(self, job_dir: Path, spec: dict[str, Any],
                              result_path: Path, task_result: dict[str, Any]) -> dict[str, Any]:
        if not result_path.is_file():
            raise RuntimeError("prepare command completed without writing its result file")
        result = read_json(result_path)
        prepared = task_result.get("result") or {}
        if prepared and prepared != result:
            raise RuntimeError("GPU2 prepare result envelope differs from the job result file")
        if result.get("profile_id", result.get("profile")) != spec["profile"]:
            raise RuntimeError("prepared profile does not match the requested profile")
        for key in ("bundle", "refined_context", "refiner_manifest"):
            raw = result.get(key)
            if not isinstance(raw, str) or not raw:
                raise RuntimeError(f"prepare result is missing {key}")
            path = Path(raw)
            if not path.is_absolute():
                path = job_dir / path
            path = path.resolve(strict=True)
            if not path.is_relative_to(job_dir.resolve()):
                raise RuntimeError(f"prepared {key} path escapes the job directory")
            result[key] = str(path)
        result_request = result.get("request")
        if isinstance(result_request, dict):
            for key in ("profile", "width", "height", "frames", "fps", "steps", "seed"):
                if result_request.get(key, spec.get(key)) != spec.get(key):
                    raise RuntimeError(f"prepared request {key} differs from normalized request")
        return result

    def _worker_record(self, worker: dict[str, Any], snapshot: dict[str, Any],
                       sample_result: dict[str, Any] | None = None) -> dict[str, Any]:
        result_job = (sample_result or {}).get("job")
        if not isinstance(result_job, dict):
            result_job = sample_result or {}
        identity = (result_job.get("profile_identity") or snapshot.get("profile_identity") or {})
        receipt_path = identity.get("asset_receipt") or result_job.get("asset_receipt")
        return {
            "schema": "h3-worker-record-v1",
            "worker_id": worker["id"],
            "gpu": worker["gpu"],
            "gpu_uuid": worker.get("uuid"),
            "socket": worker["socket"],
            "spool": worker["spool"],
            "requested_profiles": list(worker.get("profiles", [])),
            "loaded_profile": snapshot.get("profile"),
            "profile_identity": copy.deepcopy(identity),
            "asset_receipt": receipt_path,
            "asset_receipt_verified": copy.deepcopy(identity.get("asset_receipt_verified")),
            "profile_file": identity.get("profile_file"),
            "profile_sha256": identity.get("profile_sha256"),
            "guard_dir": ((sample_result or {}).get("guard_dir") or result_job.get("guard_dir")
                          or snapshot.get("guard_dir") or identity.get("guard_dir")),
            "daemon_pid": snapshot.get("pid"),
            "sample_task_id": (sample_result or {}).get("task_id"),
            "sample_done_status": (sample_result or {}).get("status"),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }

    def _write_guard_record(self, job_id: str, worker: dict[str, Any],
                            snapshot: dict[str, Any], sample_result: dict[str, Any]) -> dict[str, Any]:
        job_dir = self.jobs_root / job_id
        guard_dir = (sample_result.get("guard_dir") or snapshot.get("guard_dir")
                     or ((snapshot.get("profile_identity") or {}).get("guard_dir")))
        if self.guard_builder is None or not self.guard_builder.is_file():
            raise RuntimeError("trusted per-job guard-record builder is unavailable")
        output = job_dir / "sampling/guardrec"
        output.mkdir(parents=True, exist_ok=True)
        command = [self.python, str(self.guard_builder), "--spool", str(worker["spool"]),
                   "--task-id", job_id, "--sock", str(worker["socket"]), "--out", str(output)]
        if guard_dir:
            command.extend(["--guard-dir", str(guard_dir)])
        with (job_dir / "guard-record.log").open("a", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           timeout=60, check=True)
        record_path = output / "guard-result.json"
        if not record_path.is_file():
            raise RuntimeError("guard builder completed without a per-job guard record")
        record = read_json(record_path)
        if (record.get("status") != "PASS" or record.get("returncode") != 0
                or record.get("guard_fault") is not None):
            raise RuntimeError("actual card guard did not pass for this sample job")
        evidence = record.get("evidence", {})
        if not evidence or job_id not in str(evidence):
            raise RuntimeError("guard record does not identify this sampling job")
        return record

    def _validate_sampling(self, job_dir: Path, spec: dict[str, Any],
                           worker: dict[str, Any], sample_result: dict[str, Any]) -> dict[str, Any]:
        if sample_result.get("status") not in ("DONE", "ok"):
            raise RuntimeError("resident sampler did not return a DONE payload")
        sample_profile = sample_result.get("requested_profile") or sample_result.get("profile")
        worker_profile = sample_result.get("worker_profile") or sample_result.get("profile")
        if sample_profile not in (None, spec["profile"]) and worker_profile != worker.get("default_profile"):
            raise RuntimeError("resident sampler result identifies a different profile")
        output_dir = job_dir / "sampling"
        manifest_path = output_dir / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError("resident sampler completed without sampling/manifest.json")
        manifest = read_json(manifest_path)
        source = manifest.get("source", {})
        verification = manifest.get("verification", {})
        schedule = manifest.get("schedule", {})
        if verification.get("gpu_execution") is not True:
            raise RuntimeError("sampling manifest does not prove actual GPU execution")
        if verification.get("model_calls_match_request") is False:
            raise RuntimeError("sampling model-call count does not match the request")
        if int(schedule.get("model_calls", -1)) != int(spec["steps"]):
            raise RuntimeError("sampling model-call count differs from the requested steps")
        resolution = source.get("resolution")
        actual_geometry = (int(resolution[0]), int(resolution[1])) if isinstance(resolution, list) and len(resolution) == 2 else (
            source.get("width"), source.get("height"))
        if actual_geometry != (spec["width"], spec["height"]):
            raise RuntimeError("sampling manifest geometry differs from the normalized request")
        for key in ("frames", "fps", "seed"):
            if source.get(key) != spec[key]:
                raise RuntimeError(f"sampling manifest {key} differs from the normalized request")
        result_profile = manifest.get("profile") or source.get("profile")
        if result_profile and result_profile not in (spec["profile"], worker.get("default_profile")):
            raise RuntimeError("sampling manifest profile differs from the selected compatible actor")
        return manifest

    def retry_post(self, job_id: str) -> dict[str, Any]:
        """Explicitly finish a verified sample; never enqueue another sampler call."""
        with self.lock:
            row = self.jobs.get(job_id)
            if self.draining:
                raise ApiError(503, "service is draining")
            if not row or row.get("stage") != "failed" or row.get("post_retry_attempt", 0):
                raise ApiError(409, "post retry requires an unretried failed job")
            job = self.jobs_root / job_id
            required = (job / "sample-result.json", job / "sampling/manifest.json",
                        job / "worker.json", job / "post/lightvae.json")
            if not all(path.is_file() for path in required):
                raise ApiError(409, "a verified completed sample and video decode are required")
            spec, worker, sampled = read_json(job / "request.json"), read_json(job / "worker.json"), read_json(job / "sample-result.json")
            self._validate_sampling(job, spec, worker, sampled)
            guard_path = job / "guardrec/guard-result.json"
            if not guard_path.is_file():
                guard_path = job / "sampling/guardrec/guard-result.json"
            guard = read_json(guard_path)
            if guard.get("status") != "PASS" or guard.get("guard_fault") is not None:
                raise ApiError(409, "completed sampler guard did not pass")
            self._update(job_id, "posting", post_retry_attempt=1,
                         previous_post_error=row.get("error"), error=None, error_class=None)
            self.post_pool.submit(self._run_post_only, job_id)
            return self.get_job(job_id)

    def _run_post_only(self, job_id: str) -> None:
        manifest = read_json(self.jobs_root / job_id / "sampling/manifest.json")
        self._finish_post(job_id, manifest, post_attempt=1)

    def _finish_post(self, job_id: str, manifest: dict[str, Any], *, post_attempt: int = 0) -> None:
        job_dir = self.jobs_root / job_id
        try:
            post_path = job_dir / "post-result.json"
            task = self._gpu2("h3-post-v2", job_id, post_path, post_attempt=post_attempt)
            result = read_json(post_path)
            artifact = Path(result["artifact"]).resolve(strict=True)
            if (task.get("result") != result or not artifact.is_relative_to(job_dir.resolve())
                    or sha256_file(artifact) != result.get("sha256")):
                raise RuntimeError("post artifact did not match this request and its verified result")
            self._update(job_id, "done", executed_gpu=True, gpu_validation="manifest_verified",
                         artifact=str(artifact), artifact_sha256=result["sha256"],
                         sample_result_file=str(job_dir / "sample-result.json"), post_result=result,
                         sampler_execution_seconds=manifest["execution"]["seconds"],
                         executed_steps=manifest["schedule"]["model_calls"], sampler_rerun=False)
        except Exception as exc:
            self._update(job_id, "failed", error=f"{type(exc).__name__}: {exc}", error_class=type(exc).__name__)

    def _run_job(self, job_id: str, worker: dict[str, Any], snapshot: dict[str, Any]) -> None:
        job_dir = self.jobs_root / job_id
        try:
            spec = read_json(job_dir / "request.json")
            initial_worker = self._worker_record(worker, snapshot)
            initial_worker["requested_profile"] = spec["profile"]
            initial_worker["explicit_profile"] = bool(spec.get("explicit_profile"))
            write_json(job_dir / "worker.json", initial_worker)

            self._ensure_not_aborted(job_id)
            prepare_path = job_dir / "prepare-result.json"
            task = self._gpu2("h3-prepare-v2", job_id, prepare_path)
            prepared = self._validate_preparation(job_dir, spec, prepare_path, task)
            self._ensure_not_aborted(job_id)

            envelope = {
                "v": 0,
                "type": "t2_sample",
                "task_id": job_id,
                "profile": spec["profile"],
                "bundle": prepared["bundle"],
                "refined_context": prepared["refined_context"],
                "refiner_manifest": prepared["refiner_manifest"],
                "output_dir": str((job_dir / "sampling").resolve()),
                "width": spec["width"],
                "height": spec["height"],
                "frames": spec["frames"],
                "fps": spec["fps"],
                "seed": spec["seed"],
                "params": {"steps": spec["steps"],
                           "chunk_tokens": int(worker.get("chunk_tokens", 512))},
            }
            spool_new = Path(worker["spool"]) / "jobs/NEW"
            spool_new.mkdir(parents=True, exist_ok=True)
            envelope_path = spool_new / f"{job_id}.json"
            with self.lock:
                if self.jobs[job_id].get("abort_requested"):
                    raise ApiError(409, "job aborted before sampler submission")
                self._update(job_id, "sampling", sampler_task_id=job_id,
                             prepared_profile=prepared.get("profile_id", spec["profile"]))
                if envelope_path.exists():
                    raise RuntimeError("sampler task id already exists; refusing duplicate execution")
                write_json(envelope_path, envelope)
            deadline = time.monotonic() + int(self.config.get("job_timeout_s", 7200))
            spool_root = Path(worker["spool"]) / "jobs"
            sample_result = None
            while time.monotonic() < deadline:
                failed_path = spool_root / "FAILED" / f"{job_id}.json"
                done_path = spool_root / "DONE" / f"{job_id}.json"
                if failed_path.is_file():
                    result = read_json(failed_path)
                    raise RuntimeError(result.get("error") or result.get("error_class") or "sampling failed")
                if done_path.is_file():
                    sample_result = read_json(done_path)
                    break
                time.sleep(max(0.1, float(self.config.get("gpu2_poll_s", 0.5))))
            if sample_result is None:
                raise TimeoutError("resident sampler exceeded its configured deadline")
            write_json(job_dir / "sample-result.json", sample_result)
            manifest = self._validate_sampling(job_dir, spec, worker, sample_result)

            # Refresh live identity after the run; the post actor consumes this job-bound receipt.
            refreshed = self.worker_probe(worker)
            record = self._worker_record(worker, refreshed, sample_result)
            record["requested_profile"] = spec["profile"]
            record["actual_sample_profile"] = sample_result.get("profile")
            record["sampled_profile_identity"] = copy.deepcopy(
                ((sample_result.get("job") or {}).get("profile_identity")
                 if isinstance(sample_result.get("job"), dict) else None)
                or sample_result.get("profile_identity")
                or record.get("profile_identity"))
            write_json(job_dir / "worker.json", record)
            self._write_guard_record(job_id, worker, refreshed, sample_result)
            self._ensure_not_aborted(job_id)

            self._update(job_id, "posting", sampler_execution_seconds=manifest.get("execution", {}).get("seconds"),
                         executed_steps=manifest.get("schedule", {}).get("model_calls"),
                         worker_profile=record.get("loaded_profile"))
            # Posting owns no sampler slot. Its independent callback remains
            # visible as an active API job while GPU2 serializes decoder work.
            self.post_pool.submit(self._finish_post, job_id, manifest)
        except ApiError as exc:
            if exc.status == 409 and self.get_job(job_id).get("abort_requested"):
                self._update(job_id, "cancelled", error=str(exc), error_class="aborted",
                             executed_gpu=None, artifact=None)
            else:
                self._update(job_id, "failed", error=str(exc), error_class="request_error")
        except Exception as exc:
            current = self.get_job(job_id) or {}
            if current.get("abort_requested"):
                self._update(job_id, "cancelled", error="aborted at a safe phase boundary",
                             error_class="aborted", executed_gpu=None, artifact=None)
            else:
                self._update(job_id, "failed", error=f"{type(exc).__name__}: {exc}",
                             error_class=type(exc).__name__, executed_gpu=None)
        finally:
            with self.lock:
                if self.worker_busy.get(worker["id"]) == job_id:
                    self.worker_busy.pop(worker["id"], None)
                    self.scheduler_wake.set()


def _handler(api: H3API):
    class Handler(BaseHTTPRequestHandler):
        server_version = "H3API/1"

        def log_message(self, *_args):
            return

        def answer(self, status: int, value: dict[str, Any]) -> None:
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def authorized(self) -> bool:
            supplied = self.headers.get("X-API-Token", "")
            return bool(api.token) and hmac.compare_digest(supplied, api.token)

        def body_bytes(self, max_bytes: int) -> bytes:
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ApiError(400, "Content-Length must be an integer") from exc
            if size <= 0:
                raise ApiError(400, "request body is empty")
            if size > max_bytes:
                raise ApiError(413, "request body exceeds the configured size limit")
            value = self.rfile.read(size)
            if len(value) != size:
                raise ApiError(400, "request body ended before Content-Length")
            return value

        def json_body(self) -> dict[str, Any]:
            raw = self.body_bytes(1 << 20)
            try:
                value = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ApiError(400, "request body must be valid JSON") from exc
            if not isinstance(value, dict):
                raise ApiError(400, "JSON body must be an object")
            return value

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/healthz":
                return self.answer(200, api.health())
            if not self.authorized():
                return self.answer(401, {"error": "authentication required"})
            if path == "/v1/profiles":
                public = {}
                for profile_id, profile in api.profiles.items():
                    defaults = profile.get("defaults") or {}
                    geometry = profile.get("geometry", {})
                    inputs = profile.get("inputs", {})
                    public[profile_id] = {
                        "id": profile_id,
                        "name": profile.get("name"),
                        "lifecycle": profile.get("lifecycle"),
                        "enabled": profile.get("enabled", False),
                        "mode": profile.get("mode"),
                        "width": defaults.get("width"),
                        "height": defaults.get("height"),
                        "frames": defaults.get("frames"),
                        "fps": defaults.get("fps"),
                        "default_steps": defaults.get("steps"),
                        "variable_steps": bool(profile.get("sampling", {}).get("allowed_steps")),
                        "cfg": defaults.get("cfg"),
                        "video_shift": defaults.get("video_shift"),
                        "audio_shift": defaults.get("audio_shift"),
                        "min_pixels": geometry.get("min_pixels"),
                        "max_pixels": geometry.get("max_pixels"),
                        "max_references": (inputs.get("reference_count") or [0, 0])[1],
                        "supported_canvases": list(geometry.get("presets", {}).values()),
                        "defaults": profile.get("defaults"),
                        "sampling": profile.get("sampling"),
                        "duration_seconds": profile.get("duration_seconds"),
                        "duration_frames": profile.get("duration_frames"),
                        "geometry": profile.get("geometry"),
                        "inputs": profile.get("inputs"),
                        "acceptance": profile.get("acceptance"),
                    }
                return self.answer(200, public)
            prefix = "/v1/jobs/"
            if path.startswith(prefix):
                suffix = unquote(path[len(prefix):])
                artifact_request = suffix.endswith("/artifact")
                job_id = suffix[:-len("/artifact")] if artifact_request else suffix
                if not JOB_ID_RE.fullmatch(job_id):
                    return self.answer(404, {"error": "unknown job"})
                row = api.get_job(job_id)
                if artifact_request:
                    if not row or row.get("stage") != "done" or not row.get("artifact"):
                        return self.answer(404, {"error": "completed video not available"})
                    artifact = Path(row["artifact"]).resolve()
                    job_dir = (api.jobs_root / job_id).resolve()
                    if not artifact.is_relative_to(job_dir) or not artifact.is_file():
                        return self.answer(404, {"error": "video is not available"})
                    with artifact.open("rb") as stream:
                        size = os.fstat(stream.fileno()).st_size
                        self.send_response(200)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Content-Length", str(size))
                        self.end_headers()
                        self.wfile.flush()
                        if size:
                            self.connection.sendfile(stream, count=size)
                    return
                return self.answer(200 if row else 404, row or {"error": "unknown job"})
            return self.answer(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if not self.authorized():
                return self.answer(401, {"error": "authentication required"})
            path = urlsplit(self.path).path
            try:
                if path == "/v1/director/preview":
                    return self.answer(200, api.preview_director(self.json_body()))
                if path == "/v1/assets":
                    max_bytes = int(api.config.get("asset_upload_max_bytes", 20 << 20))
                    data = self.body_bytes(max_bytes)
                    result = api.upload_asset(data, self.headers.get("Content-Type", ""))
                    return self.answer(201, result)
                if path == "/v1/jobs":
                    body = self.json_body()
                    row, created = api.submit(body, self.headers.get("Idempotency-Key"))
                    return self.answer(201 if created else 200,
                                       {"job_id": row["job_id"], "status": row["status"],
                                        "stage": row["stage"], "dryrun": row.get("dryrun", False),
                                        "executed_gpu": row.get("executed_gpu"),
                                        "queue_pos": row.get("queue_pos", 0),
                                        "reused": not created})
                if path == "/v1/control/drain":
                    return self.answer(200, api.drain())
                prefix, ending = "/v1/jobs/", "/abort"
                if path.startswith(prefix) and path.endswith("/retry-post"):
                    job_id = unquote(path[len(prefix):-len("/retry-post")])
                    if not JOB_ID_RE.fullmatch(job_id):
                        return self.answer(404, {"error": "unknown job"})
                    return self.answer(202, api.retry_post(job_id))
                if path.startswith(prefix) and path.endswith(ending):
                    job_id = unquote(path[len(prefix):-len(ending)])
                    if not JOB_ID_RE.fullmatch(job_id):
                        return self.answer(404, {"error": "unknown job"})
                    return self.answer(200, api.abort(job_id))
                return self.answer(404, {"error": "unknown endpoint"})
            except ApiError as exc:
                return self.answer(exc.status, {"error": str(exc)})
            except (OSError, ValueError, TypeError, KeyError) as exc:
                return self.answer(400, {"error": str(exc)})

    return Handler


def _public_health(root: Path, config: dict[str, Any], *, drain: bool) -> dict[str, Any]:
    token_path = Path(config["api_token_file"])
    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("configured API token file is empty")
    host = str(config.get("api_host", "127.0.0.1"))
    port = int(config.get("api_port", 8765))
    endpoint = f"http://{host}:{port}" + ("/v1/control/drain" if drain else "/healthz")
    payload = b"{}" if drain else None
    request = Request(endpoint, data=payload, method="POST" if drain else "GET",
                      headers={"X-API-Token": token, "Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=10) as response:
            result = json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"API returned HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError("API is not reachable on its configured loopback endpoint") from exc
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("serve", "status", "drain"), default="serve")
    parser.add_argument("--root", type=Path, default=None,
                        help="new service runtime root (defaults to service.json target_server_root)")
    parser.add_argument("--legacy-root", type=Path, default=None,
                        help="old runtime root used only for trusted GPU2 queue commands")
    parser.add_argument("--config", type=Path, default=SERVICE_ROOT / "config/service.json")
    args = parser.parse_args()
    config = read_json(args.config)
    root = Path(args.root or config["target_server_root"]).resolve()
    host = str(config.get("api_host", "127.0.0.1"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("H3 API must bind to loopback")
    if args.command in ("status", "drain"):
        result = _public_health(root, config, drain=(args.command == "drain"))
        print(json.dumps({key: result.get(key) for key in (
            "service_id", "port", "state", "ready", "draining", "active_jobs",
            "queued_jobs", "ready_workers", "requested_workers", "accepted")},
            ensure_ascii=False, indent=2))
        return 0

    lock_path = root / "var/api.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("a+")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_handle.close()
        raise SystemExit("another H3 API process owns the runtime lock")
    api = H3API(root=root, legacy_root=args.legacy_root, config=config)
    server = ThreadingHTTPServer((host, int(config.get("api_port", 8765))), _handler(api))
    server.daemon_threads = True
    api.start()
    write_json(root / "var/api.json", {
        "pid": os.getpid(), "root": str(root), "port": int(config.get("api_port", 8765)),
        "service_id": "h3-unified-api", "state": "ready", "started_at": time.time(),
    })

    def stop_server(*_args):
        api.draining = True
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
        api.stop()
        write_json(root / "var/api.json", {
            "pid": os.getpid(), "root": str(root), "port": int(config.get("api_port", 8765)),
            "service_id": "h3-unified-api", "state": "stopped", "stopped_at": time.time(),
        })
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Finish one already completed Larry-544 resident job exactly once.

The client only observes the existing spool. It never submits a job or
retries a failed guard, handoff, decode, or mux stage.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SERVICE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = SERVICE_ROOT.parent
OLD_PYTHON = Path("/home/user1/ac922-video-a14b-research-20261024/venv/bin/python")
GUARD_BUILDER = RESEARCH_ROOT / "m3-orderform-20261102/tools_res/build_guard_record.py"
POST_HELPER = RESEARCH_ROOT / "h3-fleet-20261102/larry-native/post/post_existing_native_samples.py"
LIGHTVAE_SOCK = "/dev/shm/h3-fleet-lightvae.sock"
AUDIO_SOCK = "/dev/shm/h3-fleet-audio.sock"
WAIT_SECONDS = 7200
POLL_SECONDS = 1.0
ALLOWED_JOBS = {"ref544-cats-001", "ref544-einstein-001", "t2v544-kobe-001"}
TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def validate_job_dir(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("--job must be an absolute per-video job directory")
    job = path.resolve(strict=True)
    if not job.is_dir():
        raise NotADirectoryError(job)
    if job.name not in ALLOWED_JOBS:
        raise ValueError(f"--job must name one of {sorted(ALLOWED_JOBS)}")
    return job


def validate_worker_record(path: Path) -> tuple[dict[str, Any], Path, Path, Path, Path]:
    record = read_object(path.resolve(strict=True))
    if (record.get("profile"), record.get("gpu")) not in (("larry-ref544", 0), ("larry-ref544", 3), ("larry-t2v544", 1)):
        raise ValueError("worker record is not for a Larry-544 GPU0/GPU3 worker")
    for key in ("run", "spool", "socket"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"worker record is missing {key!r}")
    run = Path(record["run"])
    spool = Path(record["spool"])
    sock = Path(record["socket"])
    guard_dir = Path(record.get("guard_dir", str(run / "guard")))
    if any(not p.is_absolute() for p in (run, spool, sock, guard_dir)):
        raise ValueError("worker record run/spool/socket/guard paths must be absolute")
    recipes = run / "config" / "recipes.json"
    if not recipes.is_file():
        raise FileNotFoundError(f"worker run has no pinned recipe file: {recipes}")
    return record, run, spool, sock, guard_dir


def wait_for_terminal(spool: Path, task_id: str,
                      timeout_s: float = WAIT_SECONDS) -> tuple[str, Path, dict[str, Any]]:
    done = spool / "jobs" / "DONE" / f"{task_id}.json"
    failed = spool / "jobs" / "FAILED" / f"{task_id}.json"
    deadline = time.monotonic() + timeout_s
    while True:
        has_done, has_failed = done.is_file(), failed.is_file()
        if has_done and has_failed:
            raise RuntimeError(f"task has both DONE and FAILED payloads: {task_id}")
        if has_failed:
            return "FAILED", failed, read_object(failed)
        if has_done:
            return "DONE", done, read_object(done)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"no DONE/FAILED payload for {task_id} within {timeout_s:.0f}s")
        time.sleep(min(POLL_SECONDS, remaining))


def sample_dir_from_done(task_id: str, payload: dict[str, Any]) -> Path:
    if payload.get("status") != "DONE" or payload.get("task_id") != task_id:
        raise ValueError("DONE payload status/task_id does not match the requested task")
    job_record = payload.get("job")
    if not isinstance(job_record, dict) or job_record.get("status") != "DONE":
        raise ValueError("DONE payload has no successful job record")
    raw_output = job_record.get("output_dir")
    raw_manifest = payload.get("manifest_path")
    if not isinstance(raw_output, str) or not isinstance(raw_manifest, str):
        raise ValueError("DONE payload is missing output_dir or manifest_path")
    output_dir, manifest = Path(raw_output), Path(raw_manifest)
    if not output_dir.is_absolute() or not manifest.is_absolute():
        raise ValueError("DONE output_dir and manifest_path must be absolute")
    output_dir = output_dir.resolve(strict=True)
    manifest = manifest.resolve(strict=True)
    if manifest != output_dir / "manifest.json":
        raise ValueError("DONE manifest_path does not identify job.output_dir/manifest.json")
    if not output_dir.is_dir() or not manifest.is_file():
        raise FileNotFoundError("DONE sample output directory/manifest is incomplete")
    return output_dir


def import_post_helper(path: Path):
    spec = importlib.util.spec_from_file_location("larry_native_post_helper", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def repair_new_prepared_json(path: Path, prepared: dict[str, Any]) -> None:
    """Fix the frozen helper's literal backslash-n in this fresh output only."""
    if not path.is_file():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    if text.endswith("\\n"):
        path.write_text(text[:-2] + "\n", encoding="utf-8")
    read_back = read_object(path)
    if read_back != prepared:
        raise ValueError("prepared.json differs from the helper's returned record")


def _run(args: argparse.Namespace) -> dict[str, Any]:
    job_dir = validate_job_dir(args.job)
    if not TASK_ID_RE.fullmatch(args.task_id):
        raise ValueError("--task-id must be a plain spool task identifier")
    record, run, spool, sock, guard_dir = validate_worker_record(args.worker_record)
    if not OLD_PYTHON.is_file():
        raise FileNotFoundError(f"required resident runtime Python is missing: {OLD_PYTHON}")
    if not GUARD_BUILDER.is_file():
        raise FileNotFoundError(f"guard record builder is missing: {GUARD_BUILDER}")
    if not POST_HELPER.is_file():
        raise FileNotFoundError(f"native post helper is missing: {POST_HELPER}")

    guardrec = job_dir / "guardrec"
    post_dir = job_dir / "post"
    guard_log = job_dir / "guard-build.log"
    post_log = job_dir / "post.log"
    started_path = job_dir / "FINISH_STARTED.json"
    result_path = job_dir / "FINAL_NATIVE_RESULT.json"
    failure_path = job_dir / "FINISH_FAILURE.json"
    for path in (guardrec, post_dir, guard_log, post_log, started_path,
                 result_path, failure_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")

    started_at = datetime.now(timezone.utc).isoformat()
    started_mono = time.monotonic()
    timings: dict[str, float] = {}
    stage = "wait_for_existing_spool_result"
    terminal_path: Path | None = None
    terminal_payload: dict[str, Any] | None = None
    write_exclusive(started_path, {
        "schema": "larry-ref544-finish-start-v1",
        "started_at": started_at,
        "task_id": args.task_id,
        "job": str(job_dir),
        "worker_record": str(args.worker_record.resolve()),
        "worker_gpu": record["gpu"],
    })
    try:
        stage_start = time.monotonic()
        status, terminal_path, terminal_payload = wait_for_terminal(spool, args.task_id)
        timings["wait_seconds"] = round(time.monotonic() - stage_start, 3)
        if status == "FAILED":
            raise RuntimeError(f"resident task already FAILED: {terminal_payload}")
        sample_dir = sample_dir_from_done(args.task_id, terminal_payload)

        stage = "build_per_job_guard_record"
        stage_start = time.monotonic()
        with guard_log.open("x", encoding="utf-8") as log:
            guard_proc = subprocess.run(
                [str(OLD_PYTHON), str(GUARD_BUILDER),
                 "--spool", str(spool), "--task-id", args.task_id,
                 "--sock", str(sock), "--guard-dir", str(guard_dir),
                 "--out", str(guardrec)],
                stdout=log, stderr=subprocess.STDOUT, check=False)
        timings["guard_record_seconds"] = round(time.monotonic() - stage_start, 3)
        if guard_proc.returncode:
            raise RuntimeError(f"guard record builder exited {guard_proc.returncode}; see {guard_log}")
        guard_result = read_object(guardrec / "guard-result.json")
        if (guard_result.get("status") != "PASS"
                or guard_result.get("returncode") != 0
                or guard_result.get("guard_fault") is not None):
            raise ValueError("per-job guard record did not attest PASS")

        stage = "prepare_decode_and_mux"
        post = import_post_helper(POST_HELPER)
        recipes = run / "config" / "recipes.json"
        post.FLEET_RECIPES = recipes
        if record["profile"] == "larry-t2v544":
            source_receipt = run / "config" / "asset-receipt.json"
            receipt = read_object(source_receipt)
            if receipt.get("profile_id") != "larry-t2v544" or not isinstance(receipt.get("assets"), list):
                raise ValueError("T2V runtime asset receipt is missing")
            normalized = job_dir / "post-asset-receipt.json"
            write_exclusive(normalized, receipt["assets"])
            os.environ["H3_POST_ASSET_RECEIPT"] = str(normalized)
            post.PROFILE_HANDOFF = SERVICE_ROOT / "service/native_handoff.py"
        with post_log.open("x", encoding="utf-8") as log:
            original_stdout, original_stderr = sys.stdout, sys.stderr
            try:
                sys.stdout = log
                sys.stderr = log
                stage_start = time.monotonic()
                prepared = post.prepare(sample_dir, guardrec, post_dir,
                                        LIGHTVAE_SOCK, AUDIO_SOCK)
                timings["prepare_seconds"] = round(time.monotonic() - stage_start, 3)
                repair_new_prepared_json(post_dir / "prepared.json", prepared)
                stage_start = time.monotonic()
                decoded = post.decode_gpu2(prepared)
                timings["decode_gpu2_seconds"] = round(time.monotonic() - stage_start, 3)
                stage_start = time.monotonic()
                final = post.mux_only(decoded)
                timings["mux_seconds"] = round(time.monotonic() - stage_start, 3)
            finally:
                sys.stdout, sys.stderr = original_stdout, original_stderr
        if final.get("status") != "MUXED_NATIVE_MP4":
            raise ValueError("native mux helper did not report MUXED_NATIVE_MP4")

        total = round(time.monotonic() - started_mono, 3)
        result = {
            "schema": "larry-ref544-finish-result-v1",
            "status": final.get("status"),
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "task_id": args.task_id,
            "job": str(job_dir),
            "worker_record": str(args.worker_record.resolve()),
            "worker_gpu": record["gpu"],
            "worker_run": str(run),
            "spool_result": str(terminal_path),
            "sample_output_dir": str(sample_dir),
            "guard_record": str(guardrec / "guard-result.json"),
            "post_dir": str(post_dir),
            "lightvae_sock": LIGHTVAE_SOCK,
            "audio_sock": AUDIO_SOCK,
            "timings_seconds": {**timings, "total_seconds": total},
            "result": final,
        }
        write_exclusive(result_path, result)
        return result
    except Exception as exc:
        total = round(time.monotonic() - started_mono, 3)
        failure = {
            "schema": "larry-ref544-finish-failure-v1",
            "status": "FAILED",
            "started_at": started_at,
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "task_id": args.task_id,
            "job": str(job_dir),
            "worker_record": str(args.worker_record.resolve()),
            "worker_gpu": record["gpu"],
            "worker_run": str(run),
            "spool_result": str(terminal_path) if terminal_path else None,
            "spool_payload": terminal_payload,
            "stage": stage,
            "timings_seconds": {**timings, "total_seconds": total},
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "guard_log": str(guard_log) if guard_log.exists() else None,
            "post_log": str(post_log) if post_log.exists() else None,
        }
        write_exclusive(failure_path, failure)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path,
                        help="absolute job directory for ref544-cats-001 or ref544-einstein-001")
    parser.add_argument("--worker-record", required=True, type=Path,
                        help="launch record emitted by service.native_workers")
    parser.add_argument("--task-id", required=True,
                        help="existing resident spool task id; this client never submits it")
    args = parser.parse_args()
    try:
        result = _run(args)
    except Exception as exc:
        print(f"finish failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({
        "status": result["status"],
        "artifact": result["result"].get("output_mp4"),
        "bytes": result["result"].get("output_bytes"),
        "timings_seconds": result["timings_seconds"],
        "result_file": str(args.job / "FINAL_NATIVE_RESULT.json"),
    }, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if result.get("status") == "MUXED_NATIVE_MP4" else 1


if __name__ == "__main__":
    raise SystemExit(main())

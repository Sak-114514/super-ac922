#!/usr/bin/env python3
"""Read-only release evidence gate; never edits fleet configuration."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "MANIFEST.json"


class GateError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read JSON {path}: {exc}") from exc


def command_diff(before, after, path=""):
    changes = []
    if type(before) is not type(after):
        return [path or "/"]
    if isinstance(before, dict):
        for key in sorted(set(before) | set(after)):
            child = path + "/" + str(key).replace("~", "~0").replace("/", "~1")
            if key not in before or key not in after:
                changes.append(child)
            else:
                changes.extend(command_diff(before[key], after[key], child))
    elif isinstance(before, list):
        if len(before) != len(after):
            return [path or "/"]
        for index, (left, right) in enumerate(zip(before, after)):
            changes.extend(command_diff(left, right, f"{path}/{index}"))
    elif before != after:
        changes.append(path or "/")
    return changes


def verify_static(manifest):
    errors = []
    gate_path = ROOT / "manifest_gate.py"
    if sha256(gate_path) != manifest.get("gate_sha256"):
        errors.append("manifest gate script hash mismatch")
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"missing packaged file: {relative}")
        elif sha256(path) != expected:
            errors.append(f"hash mismatch: {relative}")

    build_path = ROOT / "evidence/build-receipt.json"
    build = load_json(build_path)
    build_file_sha = sha256(build_path)
    build_body = dict(build)
    declared_receipt_sha = build_body.pop("receipt_sha256", None)
    calculated_receipt_sha = hashlib.sha256(
        json.dumps(build_body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if declared_receipt_sha != calculated_receipt_sha:
        errors.append("CPU build receipt self-hash mismatch")
    if build.get("status") != "PRIVATE_CPU_BUILD_AND_LINK_PASS":
        errors.append("CPU private build receipt is not PASS")
    candidate_sha = manifest["binary"]["sha256"]
    if build.get("binary", {}).get("candidate_sha256") != candidate_sha:
        errors.append("manifest candidate binary hash differs from build receipt")
    if build.get("source", {}).get("original_sha256") != manifest["source"]["baseline_sha256"]:
        errors.append("build receipt baseline source hash mismatch")
    if build.get("source", {}).get("candidate_sha256") != manifest["source"]["candidate_sha256"]:
        errors.append("build receipt candidate source hash mismatch")
    if build.get("original_archive_changed") is not False:
        errors.append("build receipt does not prove original archive unchanged")
    guard_result_path = ROOT / manifest["acceptance"]["guard_result_local_path"]
    if not guard_result_path.is_file():
        errors.append("GPU2 guard-result receipt is missing")
    else:
        guard_result = load_json(guard_result_path)
        if sha256(guard_result_path) != manifest["acceptance"]["guard_result_sha256"]:
            errors.append("GPU2 guard-result SHA-256 mismatch")
        if (guard_result.get("status") != "PASS"
                or guard_result.get("returncode") != 0
                or guard_result.get("guard_fault", "not-null") is not None):
            errors.append("GPU2 guard result is not PASS with a null guard_fault")
        if guard_result.get("orphan_tolerance_mib") != manifest["acceptance"]["orphan_tolerance_mib"]:
            errors.append("GPU2 guard tolerance differs from recorded acceptance")

    baseline_source = ROOT / "source/conv-transpose-1d.baseline.cu"
    candidate_source = ROOT / "source/conv-transpose-1d.valid-taps.cu"
    patch_path = ROOT / "patches/tap-skip.patch"
    expected_patch = "".join(difflib.unified_diff(
        baseline_source.read_text().splitlines(keepends=True),
        candidate_source.read_text().splitlines(keepends=True),
        fromfile="a/source/conv-transpose-1d.cu",
        tofile="b/source/conv-transpose-1d.cu",
    ))
    if patch_path.read_text() != expected_patch:
        errors.append("source patch does not exactly reproduce the packaged candidate")

    before_path = ROOT / "evidence/commands.before.json"
    after_path = ROOT / "deploy/commands.after.example.json"
    before = load_json(before_path)
    after = load_json(after_path)
    audio_before = [e for e in before.get("gpu2_services", [])
                    if isinstance(e, dict) and e.get("name") == "audio"]
    audio_after = [e for e in after.get("gpu2_services", [])
                   if isinstance(e, dict) and e.get("name") == "audio"]
    if len(audio_before) != 1 or len(audio_after) != 1:
        errors.append("commands example must contain exactly one audio service")
    else:
        old_command = audio_before[0].get("command")
        new_command = audio_after[0].get("command")
        if not isinstance(old_command, list) or not isinstance(new_command, list):
            errors.append("audio command must be an argv list")
        elif not old_command or not new_command:
            errors.append("audio command argv cannot be empty")
        else:
            expected_old = manifest["deployment"]["old_audio_command0"]
            expected_new = manifest["deployment"]["new_audio_command0"]
            if old_command[0] != expected_old:
                errors.append("baseline audio command differs from manifest")
            if new_command[0] != expected_new:
                errors.append("example audio command differs from versioned release path")
            changes = command_diff(before, after)
            index = next(i for i, e in enumerate(before["gpu2_services"])
                         if isinstance(e, dict) and e.get("name") == "audio")
            if changes != [f"/gpu2_services/{index}/command/0"]:
                errors.append(f"command example changed more than audio command[0]: {changes}")

    command_patch_path = ROOT / "deploy/commands-field-patch.json"
    patch = load_json(command_patch_path)
    if patch.get("production_modified") is not False:
        errors.append("prepared patch must explicitly remain unapplied")
    if patch.get("production_target") != manifest["deployment"]["commands_path"]:
        errors.append("prepared patch targets an unexpected commands.json")
    if patch.get("baseline_sha256") != sha256(before_path):
        errors.append("prepared patch baseline SHA mismatch")
    if patch.get("after_example_sha256") != sha256(after_path):
        errors.append("prepared commands example SHA mismatch")
    operations = patch.get("operations", [])
    if (len(operations) != 1 or operations[0].get("path") != manifest["deployment"]["json_pointer"]
            or operations[0].get("value") != manifest["deployment"]["new_audio_command0"]):
        errors.append("prepared patch is not the single expected audio command replacement")
    return errors, build, build_file_sha


def verify_acceptance(receipt_path: Path, binary_path: Path,
                      guard_result_path: Path, manifest, build_file_sha):
    receipt = load_json(receipt_path)
    guard_result = load_json(guard_result_path)
    errors = []
    expected = manifest["acceptance"]
    if receipt.get("status") != "PASS":
        errors.append("full-pair receipt status is not PASS")
    if receipt.get("model_sha256") != expected["model_sha256"]:
        errors.append("model hash does not match the accepted fixture")
    if receipt.get("build_receipt_sha256") != build_file_sha:
        errors.append("full-pair receipt references a different build receipt")
    if sha256(receipt_path) != expected["receipt_sha256"]:
        errors.append("full-pair receipt SHA-256 does not match the pinned receipt")
    if sha256(guard_result_path) != expected["guard_result_sha256"]:
        errors.append("GPU2 guard-result SHA-256 does not match the pinned result")
    if (guard_result.get("status") != "PASS"
            or guard_result.get("returncode") != 0
            or guard_result.get("guard_fault", "not-null") is not None):
        errors.append("GPU2 guard result is not PASS with a null guard_fault")
    if guard_result.get("orphan_tolerance_mib") != expected["orphan_tolerance_mib"]:
        errors.append("GPU2 guard tolerance differs from recorded acceptance")
    guard = receipt.get("guard")
    if not isinstance(guard, dict):
        errors.append("full-pair receipt has no guard ownership object")
    elif (not isinstance(guard.get("pid"), int) or guard["pid"] <= 0
          or guard.get("gpu_uuid") != expected["gpu2_uuid"]):
        errors.append("guard ownership does not identify the expected GPU2 lease")

    if not binary_path.is_file():
        errors.append(f"candidate runner is missing: {binary_path}")
    elif sha256(binary_path) != manifest["binary"]["sha256"]:
        errors.append("copied versioned runner SHA-256 does not match the CPU build receipt")

    cases = receipt.get("cases")
    if not isinstance(cases, list):
        errors.append("full-pair receipt cases must be a list")
        cases = []
    by_length = {row.get("latent_frames"): row for row in cases if isinstance(row, dict)}
    for frame_text, fixture in expected["cases"].items():
        frames = int(frame_text)
        row = by_length.get(frames)
        if row is None:
            errors.append(f"missing full-pair case T={frames}")
            continue
        if row.get("input_sha256") != fixture["latent_sha256"]:
            errors.append(f"T={frames} latent hash mismatch")
        if row.get("archived_reference_sha256") != fixture["archived_wave_sha256"]:
            errors.append(f"T={frames} archived waveform reference mismatch")
        if row.get("baseline_matches_archived") is not True:
            errors.append(f"T={frames} baseline does not match archived waveform")
        if row.get("baseline_candidate_bitwise") is not True:
            errors.append(f"T={frames} baseline/candidate waveforms are not bit-identical")
        decode = row.get("decode")
        if not isinstance(decode, dict) or "A" not in decode or "B" not in decode:
            errors.append(f"T={frames} A/B decode records are incomplete")
            continue
        baseline = decode["A"]
        candidate = decode["B"]
        if baseline.get("binary_sha256") != manifest["binary"]["baseline_sha256"]:
            errors.append(f"T={frames} baseline runner hash mismatch")
        if candidate.get("binary_sha256") != manifest["binary"]["sha256"]:
            errors.append(f"T={frames} candidate runner hash mismatch")
        if baseline.get("wave_sha256") != fixture["archived_wave_sha256"]:
            errors.append(f"T={frames} baseline waveform SHA does not match archive")
        if candidate.get("wave_sha256") != fixture["archived_wave_sha256"]:
            errors.append(f"T={frames} candidate waveform SHA does not match archive")
        if row.get("relative_time_reduction", 0) <= 0:
            errors.append(f"T={frames} candidate has no measured decode-time reduction")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path,
                        help="versioned server-copy runner to hash; read-only")
    parser.add_argument("--acceptance-receipt", type=Path,
                        help="GPU2 full-pair receipt to verify; read-only")
    parser.add_argument("--guard-result", type=Path,
                        help="GPU2 guard-result receipt to verify; read-only")
    parser.add_argument("--enable-check", action="store_true",
                        help="require both final acceptance artifacts")
    args = parser.parse_args()
    manifest = load_json(MANIFEST_PATH)
    errors, build, build_file_sha = verify_static(manifest)
    if errors:
        print(json.dumps({"state": "REJECTED", "errors": errors}, indent=2))
        return 1
    if not args.enable_check:
        missing = []
        receipt_local = ROOT / manifest["acceptance"]["receipt_local_path"]
        guard_local = ROOT / manifest["acceptance"]["guard_result_local_path"]
        binary_local = ROOT / manifest["binary"]["local_path"]
        if not receipt_local.is_file():
            missing.append("full waveform receipt")
        if not guard_local.is_file():
            missing.append("GPU2 guard-result receipt")
        if not binary_local.is_file():
            missing.append("versioned runner server copy")
        print(json.dumps({
            "state": "PREPARED_NOT_ENABLEABLE",
            "static_source_build_and_command_checks": "PASS",
            "required_final_evidence": missing,
            "production_modified": False,
        }, indent=2))
        return 0
    if args.binary is None or args.acceptance_receipt is None:
        parser.error("--enable-check requires both --binary and --acceptance-receipt")
    guard_result = args.guard_result or (ROOT / manifest["acceptance"]["guard_result_local_path"])
    errors = verify_acceptance(args.acceptance_receipt, args.binary,
                               guard_result, manifest, build_file_sha)
    if errors:
        print(json.dumps({"state": "REJECTED", "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "state": "ENABLE_REVIEW_READY",
        "static_source_build_command_checks": "PASS",
        "full_waveform_and_guard_checks": "PASS",
        "production_modified": False,
        "next_action": "main agent may prepare the guarded single-field command change",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

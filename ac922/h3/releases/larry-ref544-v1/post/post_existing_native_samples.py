#!/usr/bin/env python3
"""Prepare existing H3 latent runs for GPU2, then optionally decode and mux.

`--prepare-only` uses CPU bridge/request creation; it never submits CUDA work.
`--execute` sends requests to the already resident LightVAE/audio workers while
holding the shared GPU2 work lock. It writes native resolution, 124-frame MP4
with AAC stereo and does no resize or upscaling.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

PY = Path("/home/user1/ac922-video-a14b-research-20261024/venv/bin/python")
SVC = Path("/home/debian/research/resident-services-20261102")
SAMPLER = Path("/home/debian/research/resident-sampler-20261101")
LANE = Path("/home/debian/research/prod-launch-phase2-20261101/lane-544p124f-v01")
H3ROOT = Path("/home/debian/research/h3-fleet-20261102")
FLEET_RECIPES = H3ROOT / "larry-native/recipes.json"
PROFILE_HANDOFF = H3ROOT / "larry-native/post/dynamic_handoff.py"
WORK_LOCK = Path(os.environ.get("H3_FLEET_GPU2_LOCK", "/dev/shm/h3-fleet-gpu2.lock"))
LIGHT_SOCK = os.environ.get("H3_FLEET_LIGHTVAE_SOCK", "/dev/shm/lightvae-worker-gpu2.sock")
AUDIO_SOCK = os.environ.get("H3_FLEET_AUDIO_SOCK", "/dev/shm/audio-vae-gpu2.sock")

RECIPES = {
    (1344, 768): {
        "name": "ref2v-768-landscape",
        "handoff": SVC / "landscape-post/handoff_i2v_landscape.py",
        "stream": SVC / "landscape-post/stream_native1344x768_lightvae_fused.py",
        "audio": SVC / "landscape-post/prepare_audio_probe_prefix_landscape.py",
        "audio_stage": SVC / "landscape-post/shared_stage_landscape.py",
        "env": {"PYTHONPATH": "/home/debian/ac922-vllm/1Cat-vLLM/flash-attention-v100:/home/debian/h3-clipproj-interop-20261028/lightvae-sm70"},
    },
    (768, 1344): {
        "name": "ref2v-768-portrait",
        "handoff": SVC / "portrait-post/handoff_i2v_portrait.py",
        "stream": SVC / "portrait-post/stream_native768x1344_lightvae_fused.py",
        "audio": SVC / "portrait-post/prepare_audio_probe_prefix_portrait.py",
        "audio_stage": SVC / "portrait-post/shared_stage_portrait.py",
        "env": {"PYTHONPATH": "/home/debian/ac922-vllm/1Cat-vLLM/flash-attention-v100:/home/debian/h3-clipproj-interop-20261028/lightvae-sm70"},
    },
    (960, 544): {
        "name": "ref2v-544-landscape",
        "handoff": LANE / "handoff_i2v_4step124f.py",
        "stream": LANE / "postopt-10s544p/stream_native1344_lightvae_fused.py",
        "audio": LANE / "postopt-10s544p/prepare_audio_probe_prefix_native1344.py",
        "audio_stage": LANE / "shared_stage_i2v_4step124f.py",
        "env": {"PYTHONPATH": "/home/debian/ac922-vllm/1Cat-vLLM/flash-attention-v100:/home/debian/h3-clipproj-interop-20261028/lightvae-sm70"},
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def command(argv: list[str], log_path: Path, env: dict[str, str]) -> str:
    proc = subprocess.run(argv, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=env)
    log_path.write_text(proc.stdout)
    if proc.returncode:
        raise RuntimeError(f"rc={proc.returncode}: {' '.join(argv)}; see {log_path}")
    return proc.stdout


def json_object_with_status(text: str, expected: str) -> dict:
    lines = text.splitlines()
    decoder = json.JSONDecoder()
    for index, line in enumerate(lines):
        if not line.lstrip().startswith("{"):
            continue
        try:
            value, _ = decoder.raw_decode("\n".join(lines[index:]).lstrip())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("status") == expected:
            return value
    raise ValueError(f"helper did not report {expected}")


def prepare(run: Path, guard: Path, output: Path, lightvae_sock: str, audio_sock: str) -> dict:
    run, guard, output = (p.resolve() for p in (run, guard, output))
    manifest_path, guard_path = run / "manifest.json", guard / "guard-result.json"
    if not manifest_path.is_file() or not guard_path.is_file():
        raise FileNotFoundError("sample manifest and PASS guard record are both required")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    manifest = json.loads(manifest_path.read_text())
    record = json.loads(guard_path.read_text())
    source = manifest.get("source", {})
    profile_id = ((manifest.get("generation_parameters") or {}).get("effective") or {}).get("profile")
    if profile_id is not None:
        output.mkdir(parents=True)
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        prepared_text = command(
            [str(PY), str(PROFILE_HANDOFF), "--sampler-manifest", str(manifest_path),
             "--guard-result", str(guard_path), "--output-dir", str(output / "profile-handoff"),
             "--recipe-file", str(FLEET_RECIPES)],
            output / "profile-handoff.log", env)
        profile_result = json_object_with_status(prepared_text, "PREPARED_PROFILE_VERIFIED_CPU_ONLY")
        identity = profile_result["actual"]
        request_path = Path(profile_result["lightvae_request"])
        request = json.loads(request_path.read_text().splitlines()[0])
        prepared = {
            "status": "PREPARED_CPU_ONLY", "recipe": profile_id,
            "source_run": str(run), "source_manifest_sha256": profile_result["source_manifest_sha256"],
            "source_guard_sha256": profile_result["source_guard_sha256"],
            "source_profile_sha256": profile_result["recipe_sha256"],
            "native": {"width": identity["width"], "height": identity["height"],
                       "frames": identity["frames"], "fps": identity["fps"]},
            "steps": identity["steps"], "reference_count": identity["references"],
            "lightvae_request": str(request_path), "lightvae_output": request["output_mp4"],
            "audio_prefix": profile_result["audio_prefix"],
            "audio_prefix_sha256": profile_result["audio_prefix_sha256"],
            "lightvae_sock": lightvae_sock, "audio_sock": audio_sock,
            "profile_handoff": str(output / "profile-handoff"),
            "output_mp4": str(output / "h3-native-audio.mp4"),
            "approximate": False, "decoded": False,
        }
        (output / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\\n")
        return prepared

    width, height = source.get("resolution", [None, None])
    recipe = RECIPES.get((width, height))
    if not recipe:
        raise ValueError(f"no verified native LightVAE request path for shape {width}x{height}")
    if (record.get("status") != "PASS" or record.get("guard_fault") is not None
            or record.get("returncode") != 0):
        raise ValueError("source sampler does not have a successful guard record")
    frames, fps = source.get("frames"), source.get("fps")
    if frames != 124 or fps != 24:
        raise ValueError(f"unqualified frame contract: {frames} frames at {fps} fps")
    nfe = manifest.get("schedule", {}).get("model_calls")
    if type(nfe) is not int or nfe != len(manifest.get("execution", {}).get("steps", [])):
        raise ValueError("sampler manifest step count does not match its execution trace")
    if manifest.get("verification", {}).get("step_states_finite") is not True:
        raise ValueError("sampler manifest does not attest finite step states")
    refined_sha = source.get("refined_context_sha256")
    if not isinstance(refined_sha, str) or len(refined_sha) != 64:
        raise ValueError("sampler manifest has no refined-context SHA-256")
    output.mkdir(parents=True)
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)  # force this stage to remain CPU-only
    env.update(recipe["env"])
    env.update({"H3_STEPS": str(nfe), "H3_I2V_REFINED_CONTEXT_SHA256": refined_sha})
    handoff_dir = output / "handoff"
    command([str(PY), str(recipe["handoff"]), "--source-manifest", str(manifest_path),
             "--guard-result", str(guard_path), "--output-dir", str(handoff_dir)],
            output / "handoff.log", env)
    handoff_path = handoff_dir / "manifest.json"
    if not handoff_path.is_file():
        raise FileNotFoundError("handoff command did not produce its manifest")
    stream_dir = output / "lightvae"
    command([str(PY), str(recipe["stream"]), "--handoff-manifest", str(handoff_path),
             "--output-dir", str(stream_dir), "--fps", str(fps), "--crf", "0",
             "--preset", "ultrafast", "--threads", "2"],
            output / "lightvae-prepare.log", env)
    request_path = stream_dir / "worker-request.jsonl"
    req = json.loads(request_path.read_text().splitlines()[0])
    if req.get("expected_output_wh_t") != [width, height, frames]:
        raise ValueError("LightVAE request shape differs from the source native video")
    meta_path = Path(req["input_meta"])
    meta = json.loads(meta_path.read_text())
    if (sha256(Path(req["input_bin"])) != meta.get("sha256")
            or meta.get("bytes") != Path(req["input_bin"]).stat().st_size
            or req.get("expected_output_wh_t") != [width, height, frames]):
        raise ValueError("LightVAE request input hash/size/native shape does not match handoff")
    audio_prefix = output / "audio-probe" / "audio"
    audio_prefix.parent.mkdir(parents=True)
    audio_prepare = command(
        [str(PY), str(recipe["audio_stage"]), str(recipe["audio"]),
         "--handoff-manifest", str(handoff_path), "--output-prefix", str(audio_prefix)],
        output / "audio-prepare.log", env)
    audio_meta = json_object_with_status(
        audio_prepare, "CPU_NATIVE1344_AUDIO_PROBE_INPUT_READY_QUALITY_UNVERIFIED")
    if audio_meta.get("byte_identical") is not True:
        raise ValueError("audio latent prepare did not verify a byte-identical source")
    prepared = {
        "status": "PREPARED_CPU_ONLY",
        "recipe": recipe["name"],
        "source_run": str(run),
        "source_manifest_sha256": sha256(manifest_path),
        "source_guard_sha256": sha256(guard_path),
        "source_refined_context_sha256": refined_sha,
        "native": {"width": width, "height": height, "frames": frames, "fps": fps},
        "steps": nfe,
        "reference_count": manifest.get("i2v", {}).get("reference_count"),
        "lightvae_request": str(request_path),
        "lightvae_output": req["output_mp4"],
        "audio_prefix": str(audio_prefix),
        "audio_prefix_sha256": sha256(audio_prefix.with_suffix(".bin")),
        "audio_source_latent_sha256": audio_meta["source_sha256"],
        "audio_prepare_bytes": audio_meta["bytes"],
        "lightvae_sock": lightvae_sock,
        "audio_sock": audio_sock,
        "output_mp4": str(output / "h3-native-audio.mp4"),
        "approximate": False,
        "decoded": False,
    }
    (output / "prepared.json").write_text(json.dumps(prepared, indent=2) + "\n")
    return prepared


def rpc_script(client: Path, args: list[str], sock: str) -> list[str]:
    return [str(PY), str(client), "--sock", sock] + args


def rpc_once(sock_path: str, message: dict, timeout: int) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(sock_path)
        sock.sendall((json.dumps(message) + "\n").encode())
        data = bytearray()
        while b"\n" not in data and len(data) < (1 << 20):
            block = sock.recv(65536)
            if not block:
                break
            data.extend(block)
    if not data:
        raise ConnectionError(f"GPU2 returned no response on {sock_path}")
    reply = json.loads(bytes(data).split(b"\n", 1)[0])
    if not reply.get("ok"):
        raise RuntimeError(f"GPU2 request failed on {sock_path}: {reply}")
    return reply


def gpu2_services_ready(light_sock: str, audio_sock: str) -> None:
    for sock_path in (light_sock, audio_sock):
        stat = rpc_once(sock_path, {"v": 1, "op": "stats"}, 60)
        if stat.get("busy") not in (None, "") or stat.get("stage") not in (None, "ready"):
            raise RuntimeError(f"GPU2 service busy; leave this job queued: {stat}")


def decode_gpu2(prepared: dict) -> dict:
    """Decode video and audio on the already-loaded GPU2 workers; release the
    common lock before any CPU work. A failed decode is recorded, never retried
    here; the resident worker policy handles its own process failure.
    """
    post = Path(prepared["output_mp4"]).parent
    result_path = post / "decoded.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")
    audio_client = SVC / "scripts/audio_submit.py"
    WORK_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with WORK_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gpu2_services_ready(prepared["lightvae_sock"], prepared["audio_sock"])
        request = json.loads(Path(prepared["lightvae_request"]).read_text().splitlines()[0])
        light_reply = rpc_once(prepared["lightvae_sock"],
                               {"v": 1, "op": "decode", "request": request}, 1800)
        light_result = light_reply.get("worker_result") or {}
        video, video_meta = Path(request["output_mp4"]), Path(request["output_meta"])
        vmeta = json.loads(video_meta.read_text())
        native = prepared["native"]
        expected_dims = [native["width"], native["height"], native["frames"], 3, 1]
        expected_shape = [1, 3, native["frames"], native["height"], native["width"]]
        encoded = vmeta.get("output_video") or {}
        if (light_result.get("status") != "PASS"
                or vmeta.get("status") != "PASS"
                or vmeta.get("output_finite") is not True
                or vmeta.get("output_sha256") != sha256(video)
                or vmeta.get("output_ggml_dims_x_fastest") != expected_dims
                or vmeta.get("output_shape_bcthw") != expected_shape
                or encoded.get("frames") != native["frames"]
                or encoded.get("all_intra") is not True
                or encoded.get("crf") != request["h264_crf"]):
            raise ValueError("GPU2 LightVAE output does not match its native source shape")
        (post / "lightvae-decode.json").write_text(json.dumps(
            {"worker_result": light_result, "elapsed_ms": light_reply.get("elapsed_ms"),
             "video": str(video), "video_sha256": sha256(video)}, indent=2) + "\n")
        audio_output_prefix = post / "audio" / "audio"
        audio_output_prefix.parent.mkdir(parents=True, exist_ok=True)
        command([str(PY), str(audio_client), "--sock", prepared["audio_sock"],
                 "decode", "--latent-prefix", prepared["audio_prefix"],
                 "--output-prefix", str(audio_output_prefix), "--timeout-s", "600"],
                post / "audio-decode.log", dict(os.environ))

    light_request = json.loads(Path(prepared["lightvae_request"]).read_text().splitlines()[0])
    video = Path(light_request["output_mp4"])
    video_meta = Path(light_request["output_meta"])
    audio_f32, audio_meta = post / "audio/audio.f32", post / "audio/audio.json"
    if any(not p.is_file() for p in (video, video_meta, audio_f32, audio_meta)):
        raise FileNotFoundError("GPU2 workers did not produce all decode files")
    vmeta, ameta = json.loads(video_meta.read_text()), json.loads(audio_meta.read_text())
    audio_output = ameta.get("output", {})
    if (vmeta.get("status") != "PASS" or vmeta.get("output_finite") is not True
            or vmeta.get("output_sha256") != sha256(video)
            or audio_output.get("file") != str(audio_f32)
            or audio_output.get("bytes") != audio_f32.stat().st_size
            or audio_meta.stat().st_size <= 0 or ameta.get("sample_rate_hz") != 32000):
        raise ValueError("GPU2 video/audio decode outputs failed SHA, size, or sample-rate validation")
    decoded = dict(prepared, status="DECODED_NATIVE_PARTS", decoded=True,
                   decoded_video_mp4=str(video), decoded_video_meta=str(video_meta),
                   video_sha256=vmeta["output_sha256"], decoded_audio_f32=str(audio_f32),
                   decoded_audio_meta=str(audio_meta), audio_sha256=sha256(audio_f32))
    result_path.write_text(json.dumps(decoded, indent=2) + "\n")
    return decoded


def mux_only(decoded: dict, output_mp4: Path | None = None) -> dict:
    """CPU-only native video/audio mux; never claims or touches GPU2."""
    video = Path(decoded["decoded_video_mp4"])
    video_meta = Path(decoded["decoded_video_meta"])
    audio_f32 = Path(decoded["decoded_audio_f32"])
    audio_meta = Path(decoded["decoded_audio_meta"])
    if any(not p.is_file() for p in (video, video_meta, audio_f32, audio_meta)):
        raise FileNotFoundError("decoded video/audio input is incomplete")
    vmeta, ameta = json.loads(video_meta.read_text()), json.loads(audio_meta.read_text())
    if (vmeta.get("output_sha256") != sha256(video)
            or ameta.get("output", {}).get("file") != str(audio_f32)
            or ameta.get("output", {}).get("bytes") != audio_f32.stat().st_size
            or sha256(audio_f32) != decoded.get("audio_sha256")):
        raise ValueError("decoded inputs no longer match their recorded SHA/size")
    post = Path(decoded["output_mp4"]).parent
    interleaved = post / "audio/audio-interleaved.f32"
    interleave = LANE / "postopt-10s544p/interleave_audio_f32.py"
    command([str(PY), str(interleave), "--audio-f32", str(audio_f32),
             "--output", str(interleaved)], post / "audio-interleave.log", dict(os.environ))
    final = output_mp4 or Path(decoded["output_mp4"])
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    command([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
             "-f", "f32le", "-ar", "32000", "-ac", "2", "-i", str(interleaved),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "192k", "-threads:a", "2", "-movflags", "+faststart", str(final)],
            post / "mux.log", dict(os.environ))
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
                            "-of", "json", str(final)], capture_output=True, text=True, check=True)
    streams = json.loads(probe.stdout).get("streams", [])
    v = next(s for s in streams if s.get("codec_type") == "video")
    a = next(s for s in streams if s.get("codec_type") == "audio")
    expected = decoded["native"]
    if ([int(v["width"]), int(v["height"]), int(v["nb_read_frames"])] !=
            [expected["width"], expected["height"], expected["frames"]]):
        raise RuntimeError("native output dimensions/frame count changed")
    if a.get("sample_rate") != "32000" or int(a.get("channels", 0)) != 2:
        raise RuntimeError("native output audio is not 32kHz stereo")
    result = dict(decoded, status="MUXED_NATIVE_MP4", muxed=True,
                  output_mp4=str(final), output_bytes=final.stat().st_size,
                  output_sha256=sha256(final), video_codec=v.get("codec_name"),
                  audio_codec=a.get("codec_name"), ffprobe=streams)
    done_path = post / "muxed.json"
    if done_path.exists():
        raise FileExistsError(f"refusing to overwrite {done_path}")
    done_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepared-json", type=Path)
    parser.add_argument("--decoded-json", type=Path)
    parser.add_argument("--lightvae-sock", default=LIGHT_SOCK)
    parser.add_argument("--audio-sock", default=AUDIO_SOCK)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true",
                      help="build and verify CPU handoff/decoder requests; never contact GPU2")
    mode.add_argument("--decode-only", action="store_true",
                      help="decode video and sound on GPU2, then release the GPU2 lock")
    mode.add_argument("--mux-only", action="store_true",
                      help="mux a decoded video and waveform using CPU only")
    mode.add_argument("--execute", action="store_true",
                      help="prepare, GPU2 decode, then CPU mux")
    args = parser.parse_args()
    if args.mux_only:
        if not args.decoded_json:
            parser.error("--mux-only needs --decoded-json")
        result = mux_only(json.loads(args.decoded_json.read_text()))
    elif args.decode_only:
        if not args.prepared_json:
            parser.error("--decode-only needs --prepared-json")
        result = decode_gpu2(json.loads(args.prepared_json.read_text()))
    else:
        if args.run is None or args.guard is None or args.output is None:
            parser.error("--run, --guard and --output are required to prepare a sample")
        result = prepare(args.run, args.guard, args.output,
                         args.lightvae_sock, args.audio_sock)
        if args.execute:
            result = decode_gpu2(result)
            result = mux_only(result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

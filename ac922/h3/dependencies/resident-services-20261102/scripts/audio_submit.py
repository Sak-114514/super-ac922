#!/usr/bin/env python3
"""Client for the resident audio-VAE decode server (serve mode probe)."""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path


def once(sock_path, obj, timeout_s):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    s.connect(str(sock_path))
    s.sendall((json.dumps(obj) + "\n").encode())
    buf = b""
    while b"\n" not in buf and len(buf) < (1 << 20):
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    line = buf.split(b"\n", 1)[0].decode(errors="replace").strip()
    return json.loads(line) if line else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--sock", type=Path, default="/dev/shm/audio-vae-gpu2.sock")
    p.add_argument("op", choices=["ping", "stats", "decode", "shutdown"])
    p.add_argument("--latent-prefix")
    p.add_argument("--output-prefix")
    p.add_argument("--timeout-s", type=int, default=600)
    a = p.parse_args()
    obj = {"v": 1, "op": a.op}
    if a.op == "decode":
        if not a.latent_prefix or not a.output_prefix:
            print("decode needs --latent-prefix and --output-prefix", file=sys.stderr)
            return 2
        obj["latent_prefix"] = str(Path(a.latent_prefix).resolve())
        obj["output_prefix"] = str(Path(a.output_prefix).resolve())
    t0 = time.time()
    rep = once(a.sock, obj, a.timeout_s)
    print(json.dumps({"reply": rep, "client_elapsed_s": round(time.time() - t0, 2)}, indent=1))
    if not rep or not rep.get("ok"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

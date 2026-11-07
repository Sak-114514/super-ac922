"""Canonical request identity shared by conditioning and bundle assembly."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def make_identity(*, profile: str, base_sha256: str, lora_sha256: str,
                  prompt_sha256: str, ordered: list[str], width: int,
                  height: int, seed: int) -> dict[str, Any]:
    return {"profile": profile, "base_sha256": base_sha256,
            "lora_sha256": lora_sha256, "prompt_sha256": prompt_sha256,
            "ordered": list(ordered), "width": int(width), "height": int(height),
            "seed": int(seed)}


def fingerprint(identity: dict[str, Any]) -> str:
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()

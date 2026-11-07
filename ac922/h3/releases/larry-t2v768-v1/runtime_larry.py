"""Private helpers for the Larry v4-600 native six-step candidate.

No CUDA, model, or Comfy graph is initialized by import. This module only
validates the frozen author schedule/grid and packs the 51 dynamic AdaLN BF16
pairs when the guarded native probe explicitly calls it.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any

LARRY_NFE = 6
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
GRID_BYTES = 5_510_600
GRID_TENSOR_BYTES = 5_510_400
GRID_SHA256 = "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
SIGMA_TABLE_SHA256 = "7dec893ef685259efa61a366f4afac40f56a8b50d01e3e38bea10ee185ea1e7c"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_larry_v4600(profile: dict[str, Any]) -> bool:
    lora = profile.get("lora") or {}
    artifact = Path(str(lora.get("path", ""))).name
    kind = profile.get("profile_lora_kind")
    if kind not in (None, "larry_v4_600"):
        return False
    return artifact == "minimax_h3_turbo_v4_step600_ema.safetensors" or kind == "larry_v4_600"


def load_silu_grid_cpu(profile: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Header-check and load only the small author BF16 SiLU grid on CPU."""
    from safetensors import safe_open
    import torch

    entry = profile.get("adaln_grid")
    if not isinstance(entry, dict):
        raise ValueError("Larry profile lacks the pinned adaln_grid path/SHA")
    path = Path(str(entry.get("path", ""))).resolve(strict=True)
    expected_sha = str(entry.get("sha256", ""))
    if expected_sha != GRID_SHA256 or path.stat().st_size != GRID_BYTES:
        raise ValueError("Larry AdaLN grid identity differs from pinned author artifact")
    actual_sha = sha256_file(path)
    if actual_sha != GRID_SHA256:
        raise ValueError("Larry AdaLN grid SHA-256 mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        keys = list(reader.keys())
        if keys != ["silu_t_emb_grid"]:
            raise ValueError(f"unexpected Larry grid tensor inventory: {keys}")
        grid = reader.get_tensor("silu_t_emb_grid")
    if tuple(grid.shape) != (1025, 2688) or grid.dtype != torch.bfloat16:
        raise ValueError("Larry SiLU time grid must be BF16 [1025,2688]")
    if grid.numel() * grid.element_size() != GRID_TENSOR_BYTES:
        raise ValueError("Larry SiLU grid tensor byte count mismatch")
    if not bool(torch.isfinite(grid).all()):
        raise FloatingPointError("Larry SiLU grid contains non-finite values")
    return grid, {"path": str(path), "sha256": actual_sha,
                  "file_bytes": path.stat().st_size,
                  "tensor_bytes": GRID_TENSOR_BYTES,
                  "shape": list(grid.shape), "dtype": str(grid.dtype)}


def dynamic_adaln_bytes(folding_module: Any) -> int:
    specs = folding_module.expected_tensor_shapes()
    return sum(2 * math.prod(shape) for key, shape in specs.items()
               if ".adaln_proj.linear." in key)


def pack_dynamic_adaln(loader: Any, folding_module: Any, *, torch: Any,
                       device: Any) -> tuple[list[Any], Any, Any, dict[str, Any]]:
    """Load 50 block + final pairs once into one resident BF16 arena."""
    total_bytes = dynamic_adaln_bytes(folding_module)
    if total_bytes <= 0 or total_bytes % 2:
        raise AssertionError("invalid Larry AdaLN arena size")
    storage = torch.empty((total_bytes // 2,), dtype=torch.bfloat16, device=device)
    offset = 0
    copied_bytes = 0

    def pack(source):
        nonlocal offset, copied_bytes
        result = {}
        for side in ("down", "up"):
            cpu_tensor = getattr(source, side)
            if cpu_tensor.device.type != "cpu" or cpu_tensor.dtype != torch.bfloat16:
                raise TypeError(f"expected source AdaLN BF16 factor on CPU: {source.module}.{side}")
            count = int(cpu_tensor.numel())
            view = storage[offset:offset + count].view(torch.bfloat16).reshape(cpu_tensor.shape)
            view.copy_(cpu_tensor)
            result[side] = view
            offset += count
            copied_bytes += count * cpu_tensor.element_size()
        return folding_module.AdaLNProjection(
            module=source.module, down=result["down"], up=result["up"],
            rank=int(source.rank), effective_scale=float(source.effective_scale),
            family=str(source.family), index=source.index)

    main = []
    for index in range(folding_module.TRANSFORMER_BLOCKS):
        source = loader.load_adaln_block(index, device="cpu")
        main.append(pack(source))
        del source
    source_final = loader.load_final_adaln(device="cpu")
    final = pack(source_final)
    del source_final
    if offset * storage.element_size() != total_bytes or copied_bytes != total_bytes:
        raise AssertionError(f"Larry AdaLN arena bytes {copied_bytes} != expected {total_bytes}")
    return main, final, storage, {
        "pair_count": 51, "main_block_pairs": 50, "final_layer_pairs": 1,
        "factor_bytes": copied_bytes, "arena_bytes": int(storage.numel() * storage.element_size()),
        "dtype": str(storage.dtype), "device": str(storage.device),
    }


def frozen_author_contract(path: Path, context_type: Any, nfe: int) -> tuple[dict[str, Any], tuple[Any, ...]]:
    """Build author SimpleScheduler contexts from the pinned ModelSamplingAV ladder."""
    if type(nfe) is not int or not 4 <= nfe <= 8:
        raise ValueError("Larry v4-600 supports the author 4-8 step range")
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("status") != "AUTHOR_SCHEDULE_CPU_FROZEN_NOT_GPU_VALIDATION":
        raise ValueError("Larry author schedule status changed")
    settings = doc.get("model_sampling_settings", {})
    if float(settings.get("shift", 0.0)) != VIDEO_SHIFT or float(settings.get("audio_shift", 0.0)) != AUDIO_SHIFT:
        raise ValueError("Larry author schedule must use shifts 12/3")
    sigma_values = [float(value) for value in doc.get("actual_model_sigmas", [])]
    packed = struct.pack("<" + str(len(sigma_values)) + "f", *sigma_values) if sigma_values else b""
    sigma_digest = hashlib.sha256(packed).hexdigest()
    if len(sigma_values) != 1000 or sigma_digest != SIGMA_TABLE_SHA256:
        raise ValueError("Larry frozen 1000-entry ModelSamplingAV sigma table changed")
    if doc.get("actual_model_sigmas_sha256") != SIGMA_TABLE_SHA256:
        raise ValueError("Larry frozen sigma digest metadata mismatch")

    # Reuse the separately CPU-validated author implementation for arbitrary
    # supported NFE; for the production six-step setting, compare it against
    # the frozen JSON contract to ensure the active source pin did not drift.
    from author_contract import author_simple_av_schedule
    generated = author_simple_av_schedule(
        sigma_values, nfe, shift_video=VIDEO_SHIFT, shift_audio=AUDIO_SHIFT)
    q_values = tuple((1000 - int(i * (1000.0 / nfe))) / 1000.0 for i in range(nfe))
    source_rows = generated["contexts"]
    contexts = tuple(context_type(
        step_index=index + 1,
        q=q_values[index],
        sigma_video=float(row["sigma_video"]),
        sigma_audio=float(row["sigma_audio"]),
        audio_preprojection_scale=float(row["audio_preprojection_scale"]),
        audio_carrier_scale=float(row["audio_carrier_scale"]),
        video_model_timestep=float(row["video_model_timestep"]),
        audio_model_timestep=float(row["audio_model_timestep"]),
        h3_video_time=float(row["h3_video_time"]),
        h3_audio_time=float(row["h3_audio_time"]),
    ) for index, row in enumerate(source_rows))
    contract = {
        "status": f"AUTHOR_LARRY_{nfe}_STEP_CONTRACT",
        "nfe": nfe,
        "q_values": list(q_values),
        "video_sigma_boundaries": list(generated["video_sigmas"]),
        "audio_sigma_boundaries": list(generated["audio_sigmas"]),
        "contexts": list(source_rows),
        "model_calls": nfe,
        "terminal_zero_is_boundary_only": True,
        "source_file": str(Path(path)),
        "sigma_table_sha256": sigma_digest,
    }
    if nfe == LARRY_NFE:
        frozen = doc.get("six_step_contract", {})
        if (int(frozen.get("nfe", 0)) != LARRY_NFE
                or tuple(frozen.get("video_sigmas", ())) != tuple(contract["video_sigma_boundaries"])
                or tuple(frozen.get("audio_sigmas", ())) != tuple(contract["audio_sigma_boundaries"])):
            raise ValueError("computed Larry six-step schedule differs from frozen author schedule")
        for computed, frozen_row in zip(contexts, frozen.get("contexts", ())):
            for field in ("step_index", "sigma_video", "sigma_audio",
                          "audio_preprojection_scale", "audio_carrier_scale",
                          "video_model_timestep", "audio_model_timestep",
                          "h3_video_time", "h3_audio_time"):
                if getattr(computed, field) != frozen_row[field]:
                    raise ValueError(f"computed Larry six-step {field} differs from frozen author schedule")
    return contract, contexts

def install_frozen_six_step_contract(bridge_module: Any, path: Path) -> dict[str, Any]:
    """Bind author 4-8 step scheduling, with profile default/contract at six."""
    default_contract, default_contexts = frozen_author_contract(
        path, context_type=bridge_module.H3StepContext, nfe=LARRY_NFE)

    def build_contract(nfe: int | None = None):
        count = LARRY_NFE if nfe is None else nfe
        return frozen_author_contract(path, context_type=bridge_module.H3StepContext,
                                      nfe=count)[0]

    def build_contexts(nfe: int | None = None):
        count = LARRY_NFE if nfe is None else nfe
        return frozen_author_contract(path, context_type=bridge_module.H3StepContext,
                                      nfe=count)[1]

    bridge_module.build_four_step_contract = build_contract
    bridge_module.build_four_step_contexts = build_contexts
    return {"contract": default_contract, "contexts": default_contexts,
            "build_contract": build_contract, "build_contexts": build_contexts}

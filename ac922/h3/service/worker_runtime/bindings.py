"""Request-local bindings for the accepted resident sampler fork.

The sampler's inference code stays pinned and unchanged.  A serialized worker
updates only the shape globals and request profile immediately around one call,
then restores its resident defaults in a ``finally`` block.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


def _closure_cell(function: Any, name: str) -> Any:
    cells = getattr(function, "__closure__", None) or ()
    names = getattr(getattr(function, "__code__", None), "co_freevars", ())
    for variable, cell in zip(names, cells):
        if variable == name:
            return cell
    raise RuntimeError(f"resident sampler closure does not expose {name!r}")


def set_closure_value(function: Any, name: str, value: Any) -> Any:
    """Set one known closure cell and return its previous value."""
    cell = _closure_cell(function, name)
    previous = cell.cell_contents
    cell.cell_contents = value
    return previous


def install_input_sequence_adapter(probe_namespace: dict[str, Any], *,
                                   t2v_builder: Any, reference_builder: Any) -> None:
    """Route only by the prepared reference list into the two accepted builders.

    T2V uses the trial-local unconditional builder, including its explicit
    author F32 audio scale. Ref2V continues through the old-root author builder.
    """
    original = probe_namespace.get("prepare_h3_reference_input")
    if not callable(original):
        raise RuntimeError("accepted sampler does not expose its input-builder callsite")

    def prepare_h3_reference_input(*args: Any, condition_latents: Any,
                                   **kwargs: Any) -> Any:
        if condition_latents:
            return reference_builder(*args, condition_latents=condition_latents, **kwargs)
        return t2v_builder(*args, condition_latents=condition_latents, **kwargs)

    prepare_h3_reference_input._h3_source_builders = {
        "t2v": getattr(t2v_builder, "__module__", type(t2v_builder).__name__),
        "reference": getattr(reference_builder, "__module__", type(reference_builder).__name__),
        "replaced": getattr(original, "__module__", type(original).__name__),
    }
    probe_namespace["prepare_h3_reference_input"] = prepare_h3_reference_input
    loader = probe_namespace.get("load_resident")
    if not callable(loader):
        raise RuntimeError("accepted sampler does not expose load_resident")
    # runpy returns a namespace mapping copy; functions keep the actual module
    # globals in ``__globals__``. Bind the adapter there because model_call
    # resolves its builder from that live dictionary.
    loader.__globals__["prepare_h3_reference_input"] = prepare_h3_reference_input


@contextmanager
def contract_shape(probe_namespace: dict[str, Any], *,
                   geometry: dict[str, int]) -> Iterator[None]:
    """Temporarily bind raw-capture dimensions before resident load or validation."""
    loader = probe_namespace.get("load_resident")
    if not callable(loader):
        raise RuntimeError("accepted sampler does not expose load_resident")
    sample_globals = loader.__globals__
    contract = probe_namespace.get("i2v_contract_prod124f")
    if contract is None:
        raise RuntimeError("accepted sampler does not expose its validated input contract")
    dynamic_values = {
        "AUDIO_LENGTH": geometry["audio_length"],
        "VIDEO_CHANNELS": int(geometry.get("video_channels", 24)),
        "AUDIO_CHANNELS": int(geometry.get("audio_channels", 32)),
    }
    old_globals = {name: sample_globals.get(name) for name in dynamic_values}
    old_contract = {name: getattr(contract, name)
                    for name in ("FRAMES", "FPS", "LATENT_T", "AUDIO_LENGTH")}
    for name, value in dynamic_values.items():
        sample_globals[name] = value
    contract.FRAMES = geometry["frames"]
    contract.FPS = geometry["fps"]
    contract.LATENT_T = geometry["latent_t"]
    contract.AUDIO_LENGTH = geometry["audio_length"]
    try:
        yield
    finally:
        for name, value in old_globals.items():
            if value is None:
                sample_globals.pop(name, None)
            else:
                sample_globals[name] = value
        for name, value in old_contract.items():
            setattr(contract, name, value)


@contextmanager
def request_shape(probe_namespace: dict[str, Any], service: dict[str, Any], *,
                  geometry: dict[str, int]) -> Iterator[None]:
    """Bind frame/audio sizes for one request and restore defaults afterward."""
    contract = probe_namespace.get("i2v_contract_prod124f")
    if contract is None:
        raise RuntimeError("accepted sampler does not expose its validated input contract")
    sample_once = service.get("sample_once")
    if not callable(sample_once):
        raise RuntimeError("resident sampler has no per-job sample_once callback")
    # load_resident closes over a load-shape preflight estimate.  The actual
    # denoiser call uses request-shaped tensors, so keep its audio reserve in
    # lockstep with the current CPU capture as well.
    model_call = None
    try:
        cell = _closure_cell(sample_once, "model_call")
        model_call = cell.cell_contents
    except RuntimeError:
        # The source SHA pin is still the primary contract. Fail before sample
        # if this private callback shape changes, rather than silently using an
        # old audio reserve.
        raise
    old_audio_values = set_closure_value(
        model_call, "audio_values",
        2 * int(geometry.get("audio_channels", 32)) * geometry["audio_length"])
    try:
        with contract_shape(probe_namespace, geometry=geometry):
            yield
    finally:
        set_closure_value(model_call, "audio_values", old_audio_values)


def bind_loaded_profile(load_args: Any, profile: dict[str, Any]) -> tuple[Any, Any]:
    """Temporarily switch the immutable-family request profile around sampling."""
    old_profile = getattr(load_args, "profile", None)
    old_config = getattr(load_args, "profile_config", None)
    load_args.profile = profile["profile"]
    load_args.profile_config = profile
    return old_profile, old_config


def restore_loaded_profile(load_args: Any, previous: tuple[Any, Any]) -> None:
    load_args.profile, load_args.profile_config = previous

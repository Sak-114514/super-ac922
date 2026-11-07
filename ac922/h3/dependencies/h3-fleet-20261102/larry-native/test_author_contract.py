"""CPU contract tests against source-extracted pinned author helpers."""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import math
from pathlib import Path
import types
import unittest
from typing import Any, Callable, Sequence

from author_contract import author_larry_adaln_delta_rows, author_simple_av_schedule

ROOT = Path(__file__).resolve().parent
AUTHOR = ROOT.parent / "comfy-larry/vendor/ComfyUI-MiniMax-H3-Turbo/__init__.py"
COMFY_ROOT = Path("/home/debian/research/h3-fleet-20261102/larry-runtime/ComfyUI")
_REMOTE_NATIVE_ROOT = Path("/home/debian/h3-clipproj-interop-20261028")
_LOCAL_NATIVE_ROOT = ROOT.parents[3] / "research/20261028/h3-three-gpu-replica"
NATIVE_ROOT = _REMOTE_NATIVE_ROOT if _REMOTE_NATIVE_ROOT.is_dir() else _LOCAL_NATIVE_ROOT


def _extract_function(source: str, name: str, *, owner: str | None = None):
    parsed = ast.parse(source)
    if owner is None:
        node = next(item for item in parsed.body
                    if isinstance(item, ast.FunctionDef) and item.name == name)
    else:
        cls = next(item for item in parsed.body
                   if isinstance(item, ast.ClassDef) and item.name == owner)
        node = next(item for item in cls.body
                    if isinstance(item, ast.FunctionDef) and item.name == name)
    node.decorator_list = []
    return node


def source_author_helpers(torch):
    if not AUTHOR.is_file():
        raise unittest.SkipTest("pinned Larry author source is not installed on this host")
    source = ast.parse(AUTHOR.read_text(encoding="utf-8"))
    names = {"_time_shift_sigma", "_unique_t", "_interp_egrid", "_make_adaln_forward",
             "_model_sampling", "_native_av_schedule", "_turbo_sampler"}
    functions = [node for node in source.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name in names]
    if {node.name for node in functions} != names:
        raise AssertionError("pinned author helper source set changed")
    namespace = {"math": math, "torch": torch, "F": torch.nn.functional,
                 "trange": lambda count, disable=None: range(count)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(AUTHOR), "exec"), namespace)
    return types.SimpleNamespace(**{name: namespace[name] for name in names})


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch CPU is required for numerical contract tests")
class AuthorContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.author = source_author_helpers(torch)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized(), "contract tests must stay CPU-only")

    def test_six_step_simple_indices_and_native_audio_clock_match_author(self):
        q = torch.arange(1, 1001, dtype=torch.float32) / 1000.0
        model_sigmas = 12.0 * q / (1.0 + 11.0 * q)
        # Exact pinned comfy.samplers.simple_scheduler source expression.
        spacing = len(model_sigmas) / 6
        expected = [float(model_sigmas[-(1 + int(i * spacing))]) for i in range(6)] + [0.0]
        contract = author_simple_av_schedule(
            model_sigmas, 6, shift_video=12.0, shift_audio=3.0,
            payload={"refs": [{"kind": "image"} for _ in range(4)]},
        )
        self.assertEqual(contract["video_sigmas"], tuple(expected))
        self.assertEqual(len(contract["contexts"]), 6)
        self.assertEqual(contract["video_sigmas"][-1], 0.0)
        self.assertEqual(contract["audio_sigmas"][-1], 0.0)
        self.assertEqual(contract["contexts"][0]["sigma_video"], 1.0)
        for i, context in enumerate(contract["contexts"]):
            timestep = torch.tensor([expected[i]], dtype=torch.float32) * 1000.0
            actual = self.author._unique_t(
                timestep, 12.0, 3.0,
                {"refs": [{"kind": "image"} for _ in range(4)]},
            )
            self.assertEqual(context["author_unique_t"], tuple(actual))
            self.assertIn(context["h3_video_time"], actual)
            self.assertIn(context["h3_audio_time"], actual)
            model_sigma_v = float(timestep / 1000.0)
            self.assertAlmostEqual(context["audio_preprojection_scale"],
                                   context["sigma_audio"] / model_sigma_v,
                                   places=7)
        self.assertEqual(len(contract["contexts"][0]["author_unique_t"]), 2)

    def _compare_native_delta(self, *, modalities, expand, hidden, apply_silu):
        torch.manual_seed(720600 + modalities)
        times = (0.0, 0.999)
        table = torch.randn((1025, 8), dtype=torch.float32)
        egrid = torch.randn((1025, 2688), dtype=torch.float32)
        pos = torch.tensor(times, dtype=torch.float32).clamp(0, 1) * 1024
        lo = pos.floor().long().clamp(max=1023)
        curve_temb = torch.lerp(table[lo], table[lo + 1], (pos - lo).unsqueeze(1))
        out_features = modalities * expand * hidden
        base = types.SimpleNamespace(
            apply_silu=apply_silu, linear=torch.nn.Linear(8, out_features, bias=True),
            modalities=modalities, expand=expand, hidden=hidden,
        )
        rank = 4
        a = torch.randn((rank, 2688), dtype=torch.bfloat16)
        b = torch.randn((out_features, rank), dtype=torch.bfloat16)
        shared = {"silu_temb": self.author._interp_egrid(
            list(times), egrid, torch.device("cpu"), torch.float32)}
        pinned_forward = self.author._make_adaln_forward(
            base, a, b, shared, table=table, egrid=egrid)
        author_result = torch.stack(pinned_forward(curve_temb), dim=1)

        base_result = base.linear(
            torch.nn.functional.silu(curve_temb) if apply_silu else curve_temb)
        base_rows = base_result.view(len(times) * modalities, expand, hidden)
        delta = author_larry_adaln_delta_rows(
            list(times), table, egrid, a, b, strength=1.0,
            apply_silu=apply_silu, context_dtype=torch.float32,
            output_dtype=torch.float32,
        ).view(len(times) * modalities, expand, hidden)
        self.assertEqual(author_result.shape, base_rows.shape)
        self.assertTrue(torch.equal(author_result, base_rows + delta))

    def test_curve_checkpoint_nearest_table_path_matches_author_for_main_and_final(self):
        self._compare_native_delta(modalities=3, expand=6, hidden=4, apply_silu=False)
        self._compare_native_delta(modalities=1, expand=2, hidden=4, apply_silu=False)

    def test_non_curve_interpolation_fallback_matches_author(self):
        self._compare_native_delta(modalities=1, expand=2, hidden=4, apply_silu=True)

    def test_native_audio_carrier_matches_pinned_av_wrapper_and_sampler(self):
        """Compare one deterministic F32 model contract across six Simple steps."""
        import contextlib
        import io
        from typing import Any, Callable, Sequence

        native_bridge_path = (NATIVE_ROOT / "h3-8step-port-cpu"
                              / "h3_8step_sampler_bridge.py")
        native_sampler_path = NATIVE_ROOT / "lightx2v-q4-runtime/h3_sampler.py"
        model_path = COMFY_ROOT / "comfy/ldm/minimax/model.py"
        sampling_path = COMFY_ROOT / "comfy/model_sampling.py"
        missing = [path for path in (native_bridge_path, native_sampler_path, model_path,
                                     sampling_path, AUTHOR) if not path.is_file()]
        if missing:
            self.skipTest("source-backed AV parity needs pinned sources: "
                          + ", ".join(str(path) for path in missing))
        bridge_source = native_bridge_path.read_text(encoding="utf-8")
        sampler_source = native_sampler_path.read_text(encoding="utf-8")
        model_source = model_path.read_text(encoding="utf-8")
        sampling_source = sampling_path.read_text(encoding="utf-8")

        def compile_function(source, name, *, owner=None, namespace):
            node = _extract_function(source, name, owner=owner)
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, f"{name}.source.py", "exec"), namespace)
            return namespace[name]

        # Extract only the actual pinned wrapper methods and small native
        # functions; no Comfy model, model weights, or GPU objects are created.
        source_ns = {
            "torch": torch,
            "math": math,
            "Any": Any,
            "Callable": Callable,
            "Sequence": Sequence,
            "H3StepContext": types.SimpleNamespace,
        }
        time_shift = compile_function(
            model_source, "time_shift_sigma", namespace=source_ns)
        reshape_sigma = compile_function(
            sampling_source, "reshape_sigma", namespace=source_ns)
        const_denoised = compile_function(
            sampling_source, "calculate_denoised", owner="CONST", namespace=source_ns)
        scale_audio_input = compile_function(
            bridge_source, "_scale_audio_model_input", namespace=source_ns)
        convert_audio_velocity = compile_function(
            bridge_source, "_convert_audio_velocity", namespace=source_ns)
        euler_native = compile_function(
            sampler_source, "sample_euler_velocity", namespace=source_ns)
        h3_out_native = compile_function(
            sampler_source, "h3_process_latent_out", namespace=source_ns)
        scale_audio_channels = compile_function(
            sampler_source, "_scale_audio_channels", namespace=source_ns)
        source_ns["_scale_audio_channels"] = scale_audio_channels

        # Build the exact MiniMaxH3.forward wrapper around a deterministic core.
        class Executor:
            def __init__(self, function):
                self.function = function

            def execute(self, *args, **kwargs):
                return self.function(*args, **kwargs)

        class WrapperExecutor:
            @staticmethod
            def new_class_executor(function, _owner, _wrappers):
                return Executor(function)

        comfy = types.SimpleNamespace(
            model_prefetch=types.SimpleNamespace(malloc_graph_enabled=lambda _device: False),
            patcher_extension=types.SimpleNamespace(
                WrappersMP=types.SimpleNamespace(DIFFUSION_MODEL=object()),
                WrapperExecutor=WrapperExecutor,
                get_all_wrappers=lambda *_args: [],
            ),
        )
        model_ns = {"torch": torch, "comfy": comfy, "time_shift_sigma": time_shift}
        model_forward = compile_function(
            model_source, "forward", owner="MiniMaxH3Model", namespace=model_ns)

        video_count, audio_count, audio_pad = 24, 7, 25
        torch.manual_seed(60312)
        initial = torch.randn((1, video_count + audio_count + audio_pad), dtype=torch.float32)
        initial[:, video_count:video_count + audio_count].mul_(4.0)  # H3 audio carrier scale 12/3.
        q = torch.arange(1, 1001, dtype=torch.float32) / 1000.0
        shifted_video = 12.0 * q / (1.0 + 11.0 * q)
        contract = author_simple_av_schedule(
            shifted_video, 6, shift_video=12.0, shift_audio=3.0,
            payload={"refs": [{"kind": "image"} for _ in range(4)]},
        )
        sigmas = torch.tensor(contract["video_sigmas"], dtype=torch.float32)

        class TinyNativeH3:
            model_sampling = types.SimpleNamespace(audio_shift=3.0)
            sigma_shift_video = 12.0
            sigma_shift_audio = 3.0

            def __init__(self):
                self.author_core_inputs = []
                self.author_velocity_outputs = []

            def _forward(self, x, timestep, _context, _transformer_options,
                         minimax_payload=None, **_kwargs):
                video, audio = x
                t = timestep.reshape(-1)[0]
                self.author_core_inputs.append((video.clone(), audio.clone()))
                return [video * 0.125 + t * 1.0e-5,
                        audio * -0.0625 + t * 2.0e-5]

            def __call__(self, packed, sigma, **_kwargs):
                video = packed[0, :video_count]
                audio = packed[0, video_count:video_count + audio_count]
                timestep = sigma * 1000.0  # ModelSamplingAV.timestep().
                outputs = model_forward(
                    self, [video, audio], timestep, None, {},
                    minimax_payload={"audio_scale": 4.0},
                )
                model_output = torch.cat((outputs[0], outputs[1],
                                          torch.zeros(audio_pad, dtype=packed.dtype))).reshape_as(packed)
                self.author_velocity_outputs.append(model_output.clone())
                return const_denoised(self, sigma, model_output, packed)

        model = TinyNativeH3()
        native_sampler_ns = dict(self.author.__dict__)
        native_sampler_ns.update({"torch": torch, "math": math,
                                  "trange": lambda count, disable=None: range(count)})
        author_turbo = compile_function(
            AUTHOR.read_text(encoding="utf-8"), "_turbo_sampler",
            namespace=native_sampler_ns)
        author_steps = []

        def after_author_step(row):
            author_steps.append(row["x"].clone())

        with contextlib.redirect_stdout(io.StringIO()):
            author_final = author_turbo(model, initial.clone(), sigmas,
                                        callback=after_author_step, disable=True)
        author_core_inputs = tuple(model.author_core_inputs)
        author_velocities = tuple(model.author_velocity_outputs)

        native_core_inputs = []
        native_velocities = []
        native_steps = []

        def native_velocity(state, sigma, step_index):
            ctx = contract["contexts"][step_index - 1]
            model_input = scale_audio_input(
                state, audio_start=video_count, audio_values=audio_count,
                scale=ctx["audio_preprojection_scale"],
            )
            video = model_input[0, :video_count]
            audio = model_input[0, video_count:video_count + audio_count]
            timestep = torch.tensor([ctx["video_model_timestep"]], dtype=torch.float32)
            raw = model._forward([video, audio], timestep, None, {})
            native_core_inputs.append((video.clone(), audio.clone()))
            raw_velocity = torch.cat((raw[0], raw[1],
                                      torch.zeros(audio_pad, dtype=state.dtype))).reshape_as(state)
            native_context = types.SimpleNamespace(
                audio_carrier_scale=ctx["audio_carrier_scale"],
                sigma_audio=ctx["sigma_audio"],
            )
            converted = convert_audio_velocity(
                model_input, raw_velocity, audio_start=video_count,
                audio_values=audio_count, context=native_context,
            )
            native_velocities.append(converted.clone())
            return converted

        native_final = euler_native(native_velocity, initial.clone(), sigmas,
                                    step_callback=lambda _i, state: native_steps.append(state.clone()))
        self.assertEqual(len(author_steps), 6)
        self.assertEqual(len(native_steps), 6)
        self.assertEqual(len(author_core_inputs), 6)
        for i in range(6):
            torch.testing.assert_close(author_core_inputs[i][0], native_core_inputs[i][0], rtol=0, atol=0)
            torch.testing.assert_close(author_core_inputs[i][1], native_core_inputs[i][1], rtol=0, atol=0)
            torch.testing.assert_close(author_velocities[i], native_velocities[i], rtol=2e-6, atol=2e-7)
            torch.testing.assert_close(author_steps[i], native_steps[i], rtol=3e-6, atol=3e-7)
        torch.testing.assert_close(author_final, native_final, rtol=3e-6, atol=3e-7)
        torch.testing.assert_close(author_final[:, video_count + audio_count:],
                                   initial[:, video_count + audio_count:], rtol=0, atol=0)
        torch.testing.assert_close(native_final[:, video_count + audio_count:],
                                   initial[:, video_count + audio_count:], rtol=0, atol=0)
        author_output = h3_out_native(author_final, video_shift=12.0, audio_shift=3.0,
                                      video_channels=video_count, channel_axis=1)
        native_output = h3_out_native(native_final, video_shift=12.0, audio_shift=3.0,
                                      video_channels=video_count, channel_axis=1)
        torch.testing.assert_close(author_output, native_output, rtol=3e-6, atol=3e-7)
        torch.testing.assert_close(author_output[:, video_count + audio_count:],
                                   initial[:, video_count + audio_count:] * 0.25,
                                   rtol=0, atol=0)
        author_post = h3_out_native(author_final, video_shift=12.0, audio_shift=3.0,
                                    video_channels=video_count, channel_axis=1)
        native_post = h3_out_native(native_final, video_shift=12.0, audio_shift=3.0,
                                    video_channels=video_count, channel_axis=1)
        torch.testing.assert_close(author_post, native_post, rtol=3e-6, atol=3e-7)

        # Negative control: shifting the already audio-shifted sigma again must
        # change the projected audio input and final state.
        bad_contexts = []
        for ctx in contract["contexts"]:
            bad_audio = float(time_shift(
                torch.tensor([ctx["sigma_audio"]], dtype=torch.float32), 12.0, 3.0)[0])
            bad_contexts.append(dict(ctx, sigma_audio=bad_audio,
                                     audio_preprojection_scale=bad_audio / ctx["sigma_video_model"]))

        def bad_native_velocity(state, _sigma, step_index):
            ctx = bad_contexts[step_index - 1]
            model_input = scale_audio_input(
                state, audio_start=video_count, audio_values=audio_count,
                scale=ctx["audio_preprojection_scale"],
            )
            video = model_input[0, :video_count]
            audio = model_input[0, video_count:video_count + audio_count]
            timestep = torch.tensor([ctx["video_model_timestep"]], dtype=torch.float32)
            raw = model._forward([video, audio], timestep, None, {})
            raw_velocity = torch.cat((raw[0], raw[1],
                                      torch.zeros(audio_pad, dtype=state.dtype))).reshape_as(state)
            return convert_audio_velocity(
                model_input, raw_velocity, audio_start=video_count,
                audio_values=audio_count,
                context=types.SimpleNamespace(audio_carrier_scale=4.0, sigma_audio=ctx["sigma_audio"]),
            )

        double_shifted = euler_native(bad_native_velocity, initial.clone(), sigmas)
        self.assertGreater(float((double_shifted - author_final).abs().max()), 1.0e-4)


if __name__ == "__main__":
    unittest.main()

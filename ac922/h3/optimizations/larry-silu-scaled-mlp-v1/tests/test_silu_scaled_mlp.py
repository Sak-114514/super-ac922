import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest

from service.worker_runtime import profile_fastpath as fastpath


ROOT = Path(__file__).resolve().parents[1]
SCALE_MODULE_PATH = ROOT / "silu_scale.py"
SCALE_SPEC = importlib.util.spec_from_file_location("test_silu_scale_loader", SCALE_MODULE_PATH)
SCALE_MODULE = importlib.util.module_from_spec(SCALE_SPEC)
SCALE_SPEC.loader.exec_module(SCALE_MODULE)


class FakeDevice:
    def __init__(self, kind="cuda", index=0):
        self.type = kind
        self.index = index


class FakeTensor:
    def __init__(self, shape, device=None, dtype="fp32", contiguous=True, requires_grad=False, ptr=16):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.device = device or FakeDevice()
        self.dtype = dtype
        self._contiguous = contiguous
        self.requires_grad = requires_grad
        self.ptr = ptr

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self.ptr


class FakeTorch:
    float16 = "fp16"
    float32 = "fp32"

    class cuda:
        @staticmethod
        def get_device_capability(_device):
            FakeTorch.cuda.calls += 1
            return (7, 0)

        calls = 0

    @staticmethod
    def is_grad_enabled():
        return False


class FakeScaleOperator:
    torch = FakeTorch

    def __init__(self):
        self.calls = 0

    def forward(self, fc1_output):
        self.calls += 1
        return ("scaled", fc1_output)


def make_candidate(*, fail=False):
    candidate = types.SimpleNamespace(_SM70_SILU_CALLS=0)
    calls = []

    def h3_swiglu_mlp_chunked(hidden, precision, *, chunk_tokens=1024, lora=None,
                              pdmd2_adapter=None, inplace_residual=False, silu_scale_op=None):
        candidate._SM70_SILU_CALLS += 1
        calls.append(silu_scale_op is not None)
        if fail:
            raise RuntimeError("candidate failure")
        return silu_scale_op(object()) if silu_scale_op is not None else "baseline-silu-path"

    candidate.h3_swiglu_mlp_chunked = h3_swiglu_mlp_chunked
    candidate.calls = calls
    return candidate


def make_active_mlp(*, writeback=True, mlp_input=True, callbacks=True):
    trial_mlp = types.SimpleNamespace(_SM70_SILU_CALLS=7)
    trial_mlp.original_calls = 0

    def original_trial(*args, **kwargs):
        trial_mlp.original_calls += 1
        return "original-trial"

    trial_mlp.h3_swiglu_mlp_chunked = original_trial
    writeback_op = (lambda *args: None) if callbacks else None
    kv_store_op = (lambda *args: None) if callbacks else None

    def live_entry(*args, **kwargs):
        if writeback and mlp_input and writeback_op and kv_store_op:
            return trial_mlp.h3_swiglu_mlp_chunked(*args, **kwargs)
        return "incompatible-bundle-variant"

    return types.SimpleNamespace(h3_swiglu_mlp_chunked=live_entry), trial_mlp, live_entry, original_trial


def eligible_args(**overrides):
    values = {
        "hidden": FakeTensor((44860, 5376)),
        "precision": types.SimpleNamespace(activation_dtype=FakeTorch.float16,
                                            output_dtype=FakeTorch.float32),
        "chunk_tokens": 1024,
        "lora": None,
        "pdmd2_adapter": None,
        "inplace_residual": False,
    }
    values.update(overrides)
    return values


class SiluScaledMlpPolicyTests(unittest.TestCase):
    def test_missing_or_disabled_nested_policy_is_a_noop(self):
        self.assertIsNone(fastpath.silu_scaled_mlp_policy_for({}, "larry-ref768"))
        self.assertIsNone(fastpath.silu_scaled_mlp_policy_for(
            {"silu_scaled_mlp": {"enabled": False}}, "larry-ref768"))
        self.assertIsNone(fastpath.silu_scaled_mlp_policy_for(
            {"silu_scaled_mlp": {"enabled": True, "release": fastpath.SILU_SCALED_MLP_RELEASE,
                                 "profiles": ["larry-ref768"]}}, "larry-t2v768"))

    def test_policy_refuses_unqualified_profiles(self):
        with self.assertRaisesRegex(RuntimeError, "unqualified"):
            fastpath.silu_scaled_mlp_policy_for(
                {"silu_scaled_mlp": {"enabled": True,
                                     "release": fastpath.SILU_SCALED_MLP_RELEASE,
                                     "profiles": ["larry-unsupported"]}},
                "larry-unsupported")

    def test_manifest_pending_binary_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "optimizations" / fastpath.SILU_SCALED_MLP_RELEASE
            release.mkdir(parents=True)
            manifest = release / "MANIFEST.json"
            manifest.write_text(json.dumps({
                "schema": "h3-silu-scaled-mlp-release-v1",
                "release": fastpath.SILU_SCALED_MLP_RELEASE,
                "release_status": "pending_native_binary",
                "files": {},
            }))
            policy = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                fastpath.verify_silu_scaled_mlp_release(root, policy)


class SiluScaledMlpBindingTests(unittest.TestCase):
    def test_eligible_ref768_call_injects_op_and_bridges_counter(self):
        mlp, trial, original_live, original_trial = make_active_mlp()
        candidate = make_candidate()
        scale = FakeScaleOperator()
        support = types.SimpleNamespace(ROUTE="B", FOLD_LORA=True)
        receipt = {}

        with fastpath._install_silu_scaled_mlp_overlay(
                mlp, support, "larry-ref768", fastpath.VARIANT, candidate, scale, receipt):
            result = mlp.h3_swiglu_mlp_chunked(**eligible_args())
            self.assertEqual(result[0], "scaled")
            self.assertEqual(candidate.calls, [True])
            self.assertEqual(scale.calls, 1)
            self.assertEqual(candidate._SM70_SILU_CALLS, 8)
            self.assertEqual(trial._SM70_SILU_CALLS, 8)
            self.assertEqual(receipt["silu_scaled_mlp"]["eligible_mlp_calls"], 1)
            self.assertEqual(receipt["silu_scaled_mlp"]["silu_scale_calls"], 1)

        self.assertIs(mlp.h3_swiglu_mlp_chunked, original_live)
        self.assertIs(trial.h3_swiglu_mlp_chunked, original_trial)

    def test_runtime_lora_and_pdmd2_use_the_original_trial_function(self):
        for override, reason in (({"lora": {"mlp.fc2": object()}}, "runtime_lora"),
                                 ({"pdmd2_adapter": object()}, "pdmd2_adapter")):
            with self.subTest(reason=reason):
                mlp, trial, original_live, original_trial = make_active_mlp()
                candidate = make_candidate()
                scale = FakeScaleOperator()
                receipt = {}
                with fastpath._install_silu_scaled_mlp_overlay(
                        mlp, types.SimpleNamespace(ROUTE="B", FOLD_LORA=True),
                        "larry-ref768", fastpath.VARIANT, candidate, scale, receipt):
                    result = mlp.h3_swiglu_mlp_chunked(**eligible_args(**override))
                    self.assertEqual(result, "original-trial")
                self.assertEqual(candidate.calls, [])
                self.assertEqual(scale.calls, 0)
                self.assertEqual(trial.original_calls, 1)
                self.assertEqual(receipt["silu_scaled_mlp"]["skipped_calls"], {reason: 1})
                self.assertIs(mlp.h3_swiglu_mlp_chunked, original_live)
                self.assertIs(trial.h3_swiglu_mlp_chunked, original_trial)

    def test_positive_dynamic_token_counts_and_inplace_path_are_allowed(self):
        for token_count in (124, 44860, 60001):
            with self.subTest(token_count=token_count):
                mlp, trial, original_live, original_trial = make_active_mlp()
                candidate = make_candidate()
                scale = FakeScaleOperator()
                receipt = {}
                args = eligible_args(hidden=FakeTensor((token_count, 5376)), inplace_residual=True)
                with fastpath._install_silu_scaled_mlp_overlay(
                        mlp, types.SimpleNamespace(ROUTE="B", FOLD_LORA=True),
                        "larry-ref768", fastpath.VARIANT, candidate, scale, receipt):
                    self.assertEqual(mlp.h3_swiglu_mlp_chunked(**args)[0], "scaled")
                self.assertEqual(scale.calls, 1)
                self.assertEqual(receipt["silu_scaled_mlp"]["eligible_mlp_calls"], 1)
                self.assertIs(mlp.h3_swiglu_mlp_chunked, original_live)
                self.assertIs(trial.h3_swiglu_mlp_chunked, original_trial)

    def test_wrong_profile_route_variant_and_callbacks_leave_bindings_untouched(self):
        cases = (
            ("larry-unsupported", "B", True, fastpath.VARIANT, True),
            ("larry-ref768", "A", True, fastpath.VARIANT, True),
            ("larry-ref768", "B", False, fastpath.VARIANT, True),
            ("larry-ref768", "B", True, "fa-window", True),
            ("larry-ref768", "B", True, fastpath.VARIANT, False),
        )
        for profile, route, fold, variant, callbacks in cases:
            with self.subTest(profile=profile, route=route, fold=fold, variant=variant,
                              callbacks=callbacks):
                mlp, trial, original_live, original_trial = make_active_mlp(callbacks=callbacks)
                receipt = {}
                with fastpath._install_silu_scaled_mlp_overlay(
                        mlp, types.SimpleNamespace(ROUTE=route, FOLD_LORA=fold),
                        profile, variant, make_candidate(), FakeScaleOperator(), receipt):
                    pass
                self.assertIs(mlp.h3_swiglu_mlp_chunked, original_live)
                self.assertIs(trial.h3_swiglu_mlp_chunked, original_trial)
                self.assertTrue(receipt["silu_scaled_mlp"]["status"].startswith("skipped"))

    def test_four_recipes_share_the_same_guarded_operator_contract(self):
        for profile in sorted(fastpath.SUPPORTED_PROFILES):
            mlp, trial, original_live, original_trial = make_active_mlp()
            candidate = make_candidate()
            scale = FakeScaleOperator()
            receipt = {}
            with fastpath._install_silu_scaled_mlp_overlay(
                    mlp, types.SimpleNamespace(ROUTE="B", FOLD_LORA=True),
                    profile, fastpath.VARIANT, candidate, scale, receipt):
                self.assertEqual(mlp.h3_swiglu_mlp_chunked(**eligible_args(inplace_residual=True))[0], "scaled")
            self.assertEqual(scale.calls, 1)
            self.assertIs(mlp.h3_swiglu_mlp_chunked, original_live)
            self.assertIs(trial.h3_swiglu_mlp_chunked, original_trial)

    def test_exception_restores_both_module_functions(self):
        mlp, trial, original_live, original_trial = make_active_mlp()
        with self.assertRaisesRegex(RuntimeError, "candidate failure"):
            with fastpath._install_silu_scaled_mlp_overlay(
                    mlp, types.SimpleNamespace(ROUTE="B", FOLD_LORA=True),
                    "larry-ref768", fastpath.VARIANT,
                    make_candidate(fail=True), FakeScaleOperator(), {}):
                mlp.h3_swiglu_mlp_chunked(**eligible_args())
        self.assertIs(mlp.h3_swiglu_mlp_chunked, original_live)
        self.assertIs(trial.h3_swiglu_mlp_chunked, original_trial)


class SiluScaleLoaderContractTests(unittest.TestCase):
    def test_input_contract_accepts_only_fp32_contiguous_aligned_sm70_fc1(self):
        valid = FakeTensor((1024, 28672))
        SCALE_MODULE.SiluScaleFP16.validate_input(valid, FakeTorch)
        invalid = (
            FakeTensor((1024, 28672), device=FakeDevice("cpu", None)),
            FakeTensor((1024, 28672), dtype="fp16"),
            FakeTensor((1025, 28672)),
            FakeTensor((1024, 28672), contiguous=False),
            FakeTensor((1024, 28672), ptr=8),
            FakeTensor((1024, 28672), requires_grad=True),
        )
        for tensor in invalid:
            with self.subTest(tensor=tensor):
                with self.assertRaises(RuntimeError):
                    SCALE_MODULE.SiluScaleFP16.validate_input(tensor, FakeTorch)

    def test_forward_checks_output_shape_and_counts_calls(self):
        FakeTorch.cuda.calls = 0
        operator = SCALE_MODULE.SiluScaleFP16.__new__(SCALE_MODULE.SiluScaleFP16)
        operator.torch = FakeTorch
        operator.calls = 0
        operator._sm70_checked_devices = set()
        operator._forward = lambda value: FakeTensor((value.shape[0], 14336),
                                                     device=value.device, dtype="fp16")
        result = operator.forward(FakeTensor((860, 28672)))
        operator.forward(FakeTensor((1024, 28672)))
        self.assertEqual(result.shape, (860, 14336))
        self.assertEqual(operator.calls, 2)
        self.assertEqual(FakeTorch.cuda.calls, 1)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from service.worker_runtime import profile_fastpath as fastpath


ROOT = Path(__file__).resolve().parents[1]


class ProductionFastpathTests(unittest.TestCase):
    def test_all_four_profiles_and_next_job_rollback(self):
        policy = json.loads((ROOT / fastpath.POLICY).read_text())
        self.assertEqual(set(policy["profiles"]), set(fastpath.SUPPORTED_PROFILES))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root / fastpath.POLICY
            p.parent.mkdir()
            p.write_text(json.dumps(policy))
            for profile in fastpath.SUPPORTED_PROFILES:
                self.assertEqual(fastpath.policy_for(root, profile)["release"], fastpath.RELEASE)
            self.assertIsNone(fastpath.policy_for(root, "firstlast768"))
            policy["enabled"] = False
            p.write_text(json.dumps(policy))
            with fastpath.bind_for_job(root, "larry-ref768") as receipt:
                self.assertIsNone(receipt)

    def test_mixed_window_count_is_exact(self):
        receipt = {"sequence_tokens": 44860, "window_layers": {"4": 290, "1": 10}}
        self.assertEqual(fastpath.expected_fa_calls(receipt, 44860, 6, 1024), 3630)
        with self.assertRaises(RuntimeError):
            fastpath.expected_fa_calls(receipt, 44860, 8, 1024)

    def test_one_shot_policy_requires_full_director_request_match(self):
        policy = json.loads((ROOT / fastpath.POLICY).read_text())
        with tempfile.TemporaryDirectory() as directory:
            trial_root = Path(directory)
            request = trial_root / "job/request.json"
            request.parent.mkdir()
            references = []
            for i, role in enumerate(("logo", "stage", "cat", "dog")):
                image = request.parent / f"ref-{i}.png"
                image.write_bytes(bytes((i, i + 1, i + 2, i + 3)))
                references.append({"order": i, "role": role, "path": str(image),
                                   "sha256": fastpath.sha256_file(image)})
            prompt = request.parent / "prompt.txt"
            prompt.write_text("a short director generated shot plan", encoding="utf-8")
            document = {"profile": "larry-ref768", "idempotency_key": "director-test-once",
                        "width": 768, "height": 1344, "frames": 124, "fps": 24,
                        "steps": 6, "seed": 482, "prompt": prompt.read_text(),
                        "reference_assets": references}
            request.write_text(json.dumps(document))
            identity = fastpath.trial_request_signature(request)
            trial_release = fastpath.TRIAL_RELEASE
            policy["one_shot_trial"] = {"request": identity, "release": trial_release,
                                        "variant": fastpath.TRIAL_VARIANT,
                                        "manifest_sha256": "unused-until-release-built"}
            (trial_root / fastpath.POLICY).parent.mkdir(parents=True)
            (trial_root / fastpath.POLICY).write_text(json.dumps(policy))
            self.assertEqual(fastpath.policy_for(trial_root, "larry-ref768", request)["release"], trial_release)
            request_doc = json.loads(request.read_text())
            request_doc["seed"] += 1
            request.write_text(json.dumps(request_doc))
            with self.assertRaisesRegex(RuntimeError, "differs from its previewed request"):
                fastpath.policy_for(trial_root, "larry-ref768", request)
            request_doc["idempotency_key"] = "ordinary-request"
            request.write_text(json.dumps(request_doc))
            self.assertEqual(fastpath.policy_for(trial_root, "larry-ref768", request)["release"], fastpath.RELEASE)

    def test_only_preallocation_memory_refusal_retries_at_original_window(self):
        path = ROOT / "optimizations" / fastpath.RELEASE / "trial_bundle.py"
        spec = importlib.util.spec_from_file_location("test_production_bundle", path)
        bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bundle)
        mlp = types.SimpleNamespace(h3_swiglu_mlp_chunked=lambda **kw: None)
        counters = dict(QUERY_CACHE_CALLS=0, NORM_ADALN_CALLS=0, QKV_FUSED_BASE_CALLS=0)
        original = lambda **kw: None
        live = types.SimpleNamespace(h3_attention_query_chunked_qcache=original, SM70_RMSROPE=None, **counters)
        candidate = types.SimpleNamespace(**counters)
        visits = []

        def trial_call(*, fa_window_chunks, q_cache_preflight, **kwargs):
            q_cache_preflight(1, additional_workspace_bytes=56 if fa_window_chunks == 4 else 0)
            candidate.QUERY_CACHE_CALLS += 1
            visits.append(fa_window_chunks)
            if kwargs.get("late_error"):
                raise MemoryError("late allocation")
            return "output"

        candidate.h3_attention_query_chunked_qcache = trial_call

        def guard(q_bytes, *, additional_workspace_bytes=0):
            if additional_workspace_bytes:
                raise MemoryError("wide preflight")

        receipt = {}
        hidden = types.SimpleNamespace(shape=(44860, 5376))
        with patch.object(bundle, "_load_trial", return_value=candidate):
            with bundle.bind_variant(mlp, live, None, "fa-window", window_receipt=receipt):
                self.assertEqual(live.h3_attention_query_chunked_qcache(hidden=hidden, q_cache_preflight=guard), "output")
            self.assertEqual(receipt["window_layers"], {"1": 1})
            self.assertEqual(visits, [1])
            self.assertIs(live.h3_attention_query_chunked_qcache, original)
            with bundle.bind_variant(mlp, live, None, "fa-window", window_receipt={}):
                with self.assertRaisesRegex(MemoryError, "late allocation"):
                    live.h3_attention_query_chunked_qcache(hidden=hidden, q_cache_preflight=lambda *a, **k: None,
                                                          late_error=True)
            self.assertEqual(visits, [1, 4])

import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from service.api import H3API, ApiError, _handler, write_json


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "unit-test-token"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jR8sAAAAASUVORK5CYII="
)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        config = json.loads((ROOT / "config/service.json").read_text())
        config["target_server_root"] = str(self.root)
        config["legacy_runtime_root"] = str(self.root / "legacy")
        config["job_timeout_s"] = 1
        config["gpu2_poll_s"] = 0.1
        self.api = H3API(root=self.root, legacy_root=self.root / "legacy", config=config,
                         token=TOKEN, catalog_root=ROOT,
                         worker_probe=lambda worker: {
                             "id": worker["id"], "gpu": worker["gpu"], "ready": False,
                             "busy": False, "stage": "not_running", "profile": None,
                             "asset_binding_matches": False,
                         })
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self.api))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.opener = build_opener(ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.api.stop()
        self.tmp.cleanup()

    def request(self, path, *, method="GET", body=None, headers=None):
        request_headers = {"X-API-Token": TOKEN}
        request_headers.update(headers or {})
        data = body
        if isinstance(body, dict):
            data = json.dumps(body).encode()
            request_headers.setdefault("Content-Type", "application/json")
        req = Request(self.base + path, data=data, method=method, headers=request_headers)
        try:
            with self.opener.open(req, timeout=3) as response:
                return response.status, response.headers, response.read()
        except HTTPError as exc:
            raw = exc.read()
            response_headers = exc.headers
            code = exc.code
            exc.close()
            return code, response_headers, raw

    def json_request(self, path, *, method="GET", body=None, headers=None):
        status, response_headers, raw = self.request(path, method=method, body=body, headers=headers)
        return status, response_headers, json.loads(raw) if raw else None

    def test_explicit_post_retry_never_resubmits_sampling(self):
        row, _ = self.api.submit({'profile':'larry-t2v544','prompt':'new custom content','seed':9})
        jid=row['job_id'];job=self.api.jobs_root/jid
        self.api._update(jid,'failed',error='post failed')
        with self.assertRaises(ApiError):self.api.retry_post(jid)
        for relative,value in [('sample-result.json',{'status':'DONE'}),('sampling/manifest.json',{}),
                               ('worker.json',{}),('post/lightvae.json',{'status':'PASS'}),
                               ('guardrec/guard-result.json',{'status':'PASS','guard_fault':None})]:
            path=job/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
        with patch.object(self.api,'_validate_sampling',return_value={}),patch.object(self.api.post_pool,'submit') as submit:
            result=self.api.retry_post(jid)
        self.assertEqual(result['stage'],'posting');self.assertEqual(result['post_retry_attempt'],1)
        self.assertEqual(submit.call_args.args,(self.api._run_post_only,jid))
        with self.assertRaises(ApiError):self.api.retry_post(jid)

    def test_director_preview_and_submit_use_one_compiled_prompt(self):
        status, _, asset = self.json_request("/v1/assets", method="POST", body=PNG,
                                             headers={"Content-Type": "image/png"})
        self.assertEqual(status, 201)
        for profile, refs in (("larry-t2v544", []),
                              ("larry-ref768", [{"asset_id": asset["asset_id"], "role": "brand"}])):
            with self.subTest(profile=profile):
                plan = {"schema": "h3-director-plan-v1", "summary": "A quiet brand display.",
                        "references": [], "subjects": [], "text_elements": [],
                        "shots": [{"start_frame": 0, "end_frame": 124,
                                   "description": "A silver display holds steady.", "subject_ids": []}],
                        "soundscape": "A soft room tone.", "music": "N/A"}
                if refs:
                    plan["references"] = [{**refs[0], "asset_order": 0, "use": "brand identity",
                                            "description": "A red emblem", "retention": "fully_preserved"}]
                    plan["subjects"] = [{"id": "brand", "asset_orders": [0], "description": "a red emblem",
                                         "preserve": ["emblem geometry"], "retention": "fully_preserved"}]
                    plan["shots"][0]["subject_ids"] = ["brand"]
                body = {"profile": profile, "refs": refs, "frames": 124, "seed": 42,
                        "director_plan": plan, "dryrun": True}
                before = len(list(self.api.jobs_root.glob("*/request.json")))
                status, _, draft = self.json_request("/v1/director/preview", method="POST", body=body)
                self.assertEqual(status, 200)
                self.assertFalse(draft["executed_gpu"])
                self.assertEqual(len(list(self.api.jobs_root.glob("*/request.json"))), before)
                self.assertTrue(draft["prompt"].startswith("subject_definitions:" if refs else
                                                           "integrated_multimodal_description:"))
                status, _, _ = self.json_request("/v1/jobs", method="POST",
                                                  body={**body, "prompt": "a conflicting prompt"})
                self.assertEqual(status, 422)
                status, _, created = self.json_request("/v1/jobs", method="POST", body=body)
                self.assertEqual(status, 201)
                self.assertIs(created["executed_gpu"], False)
                prompt = self.api.jobs_root / created["job_id"] / "prompt.txt"
                self.assertEqual(prompt.read_text(), draft["prompt"])

    def test_upload_idempotent_queue_abort_and_normalized_reference_request(self):
        status, _, uploaded = self.json_request(
            "/v1/assets", method="POST", body=PNG,
            headers={"Content-Type": "image/png"})
        self.assertEqual(status, 201)
        asset_id = uploaded["asset_id"]
        self.assertRegex(asset_id, r"^asset_[0-9a-f]{32}$")
        self.assertEqual(uploaded["bytes"], len(PNG))

        body = {
            "profile": "larry-ref544",
            "prompt": "A museum visitor carefully lifts the tiny bronze cat into warm window light.",
            "refs": [{"asset_id": asset_id, "role": "bronze cat reference"}],
            "duration_seconds": 10,
            "steps": 4,
            "seed": 918273,
            "director_plan": {"camera": "slow push in", "beats": ["lift", "turn", "smile"]},
            "client_metadata": {"request_tag": "museum-evening-1"},
        }
        headers = {"Idempotency-Key": "museum-evening-1"}
        status, _, created = self.json_request("/v1/jobs", method="POST", body=body, headers=headers)
        self.assertEqual(status, 201)
        self.assertEqual((created["stage"], created["executed_gpu"]), ("queued", None))
        job_id = created["job_id"]
        request_doc = json.loads((self.api.jobs_root / job_id / "request.json").read_text())
        self.assertEqual(request_doc["prompt"], body["prompt"])
        self.assertEqual((request_doc["steps"], request_doc["seed"], request_doc["frames"]), (4, 918273, 243))
        self.assertEqual(request_doc["requested_duration_seconds"], 10)
        self.assertEqual(request_doc["effective_duration_seconds"], 10.125)
        self.assertEqual(request_doc["reference_assets"][0]["role"], "bronze cat reference")
        self.assertEqual(request_doc["director_plan"], body["director_plan"])
        self.assertTrue(Path(request_doc["refs"][0]).is_file())

        status, _, repeated = self.json_request("/v1/jobs", method="POST", body=body, headers=headers)
        self.assertEqual(status, 200)
        self.assertTrue(repeated["reused"])
        self.assertEqual(repeated["job_id"], job_id)
        self.assertEqual(sum(1 for _ in self.api.jobs_root.glob("*/request.json")), 1)

        status, _, conflict = self.json_request(
            "/v1/jobs", method="POST", body={**body, "prompt": "different prompt"}, headers=headers)
        self.assertEqual(status, 409)
        self.assertIn("different request", conflict["error"])

        status, _, cancelled = self.json_request(f"/v1/jobs/{job_id}/abort", method="POST", body={})
        self.assertEqual(status, 200)
        self.assertTrue(cancelled["abort_requested"])
        self.assertEqual(self.api.get_job(job_id)["stage"], "cancelled")

        restarted = H3API(root=self.root, legacy_root=self.root / "legacy", config=self.api.config,
                          token=TOKEN, catalog_root=ROOT, worker_probe=lambda worker: {})
        try:
            replayed, created_after_restart = restarted.submit(body, "museum-evening-1")
            self.assertFalse(created_after_restart)
            self.assertEqual(replayed["job_id"], job_id)
        finally:
            restarted.stop()

    def test_request_only_smoke_is_explicitly_not_gpu_execution(self):
        prompt = "A miniature astronaut waves from a paper moon above a quiet desk."
        status, _, submitted = self.json_request("/v1/jobs", method="POST", body={
            "profile": "larry-t2v768", "prompt": prompt, "orientation": "portrait",
            "duration_seconds": 5, "steps": 8, "dryrun": True,
        })
        self.assertEqual(status, 201)
        self.assertEqual((submitted["stage"], submitted["executed_gpu"]), ("done", False))
        doc = json.loads((self.api.jobs_root / submitted["job_id"] / "request.json").read_text())
        self.assertEqual((doc["width"], doc["height"], doc["frames"]), (768, 1344, 124))
        self.assertEqual(doc["prompt"], prompt)
        self.assertNotEqual(doc["seed"], 42)
        status, _, result = self.json_request(f"/v1/jobs/{submitted['job_id']}")
        self.assertEqual(status, 200)
        self.assertFalse(result["executed_gpu"])
        self.assertEqual(result["gpu_validation"], "not_run")
        status, _, error = self.json_request(f"/v1/jobs/{submitted['job_id']}/artifact")
        self.assertEqual(status, 404)
        self.assertIn("not available", error["error"])

    def test_request_rejects_wrong_profile_settings_and_legacy_fasth3_dispatch(self):
        cases = [
            ({"profile": "larry-ref544", "prompt": "No references."}, "reference count"),
            ({"profile": "larry-ref544", "mode": "t2v", "prompt": "Mismatch.", "refs": []}, "mode"),
            ({"profile": "larry-t2v768", "prompt": "Too many steps.", "steps": 9}, "steps"),
            ({"profile": "larry-t2v768", "prompt": "Wrong base settings.", "video_shift": 6.0}, "video_shift"),
            ({"profile": "fasth3-t2v", "prompt": "Do not dispatch old FastH3."}, "FastH3"),
        ]
        for body, expected in cases:
            with self.subTest(expected=expected):
                status, _, result = self.json_request("/v1/jobs", method="POST", body=body)
                self.assertEqual(status, 400)
                self.assertIn(expected, result["error"])

    def test_upload_requires_auth_and_image_signature(self):
        req = Request(self.base + "/v1/assets", data=PNG, method="POST",
                      headers={"Content-Type": "image/png"})
        with self.assertRaises(HTTPError) as unauthorized:
            self.opener.open(req, timeout=3)
        self.assertEqual(unauthorized.exception.code, 401)
        unauthorized.exception.read()
        unauthorized.exception.close()
        status, _, invalid = self.json_request(
            "/v1/assets", method="POST", body=b"<svg><script/></svg>",
            headers={"Content-Type": "image/png"})
        self.assertEqual(status, 415)
        self.assertIn("PNG, JPEG, or WebP", invalid["error"])

    def test_restart_marks_uncertain_active_jobs_failed_without_replay(self):
        active_id = "h3-20261104T100000-1234abcd"
        queued_id = "h3-20261104T100001-5678abcd"
        for job_id, stage in ((active_id, "sampling"), (queued_id, "queued")):
            directory = self.api.jobs_root / job_id
            directory.mkdir(parents=True)
            (directory / "request.json").write_text(json.dumps({"profile": "larry-ref544"}))
            (directory / "status.json").write_text(json.dumps({
                "job_id": job_id, "profile": "larry-ref544", "stage": stage,
                "status": stage, "created_at": time.time(),
            }))
        restarted = H3API(root=self.root, legacy_root=self.root / "legacy", config=self.api.config,
                          token=TOKEN, catalog_root=ROOT, worker_probe=lambda worker: {})
        try:
            active = restarted.get_job(active_id)
            self.assertEqual(active["stage"], "interrupted")
            self.assertEqual(active["status"], "failed")
            self.assertIn("not replayed", active["error"])
            self.assertEqual(restarted.get_job(queued_id)["stage"], "queued")
        finally:
            restarted.stop()

    def test_cancel_during_native_post_is_rejected_without_marking_orphan_work(self):
        job_id = "h3-20261104T100003-abcd1234"
        (self.api.jobs_root / job_id).mkdir(parents=True)
        row = {"job_id": job_id, "stage": "posting", "status": "posting",
               "created_at": time.time(), "abort_requested": False}
        self.api.jobs[job_id] = row
        (self.api.jobs_root / job_id / "status.json").write_text(json.dumps(row))
        with self.assertRaisesRegex(ApiError, "postprocessing has started"):
            self.api.abort(job_id)
        self.assertFalse(self.api.get_job(job_id)["abort_requested"])

    def test_health_reports_requested_and_ready_worker_counts(self):
        def ready(worker):
            return {"id": worker["id"], "gpu": worker["gpu"], "ready": True,
                    "busy": False, "stage": "ready", "profile": worker["default_profile"],
                    "asset_binding_matches": True}
        self.api.worker_probe = ready
        status, _, health = self.json_request("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual((health["service_id"], health["port"]), ("h3-unified-api", 8765))
        self.assertEqual(health["state"], "ready")
        self.assertEqual((health["ready_workers"], health["requested_workers"]), (5, 5))
        self.assertIn("active_jobs", health)
        self.assertIn("queued_jobs", health)

    def test_scheduler_reserves_one_job_per_card_until_sampling_finishes(self):
        def probe(worker):
            ready = worker["id"] == "gpu0"
            return {"id": worker["id"], "gpu": worker["gpu"], "ready": ready,
                    "busy": False, "stage": "ready" if ready else "not_running",
                    "profile": worker["default_profile"] if ready else None,
                    "asset_binding_matches": ready}
        self.api.worker_probe = probe
        self.api.config["gpu2_poll_s"] = 0.05
        upload = self.api.upload_asset(PNG, "image/png")
        started = []
        started_lock = threading.Lock()
        first_started = threading.Event()
        release_first = threading.Event()

        def hold_sample(job_id, worker, _snapshot):
            with started_lock:
                started.append((job_id, worker["id"]))
                is_first = len(started) == 1
            if is_first:
                first_started.set()
                release_first.wait(3)
            self.api._update(job_id, "done", executed_gpu=False,
                             gpu_validation="not_run", result_kind="scheduler-test")
            with self.api.lock:
                self.api.worker_busy.pop(worker["id"], None)

        self.api._run_job = hold_sample
        self.api.start()
        body = {"profile": "larry-ref544", "prompt": "A paper fox turns beneath a desk lamp.",
                "asset_ids": [upload["asset_id"]]}
        first, created = self.api.submit(body)
        self.assertTrue(created)
        second, created = self.api.submit(body)
        self.assertTrue(created)
        try:
            self.assertTrue(first_started.wait(2))
            self.assertEqual(len(started), 1)
            self.assertEqual(self.api.get_job(second["job_id"])["stage"], "queued")
            release_first.set()
            deadline = time.monotonic() + 3
            while len(started) < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(started), 2)
            self.assertEqual([worker_id for _, worker_id in started], ["gpu0", "gpu0"])
        finally:
            release_first.set()

    def test_scheduler_reserves_compatible_slots_in_one_poll(self):
        asset = self.api.upload_asset(PNG, "image/png")["asset_id"]
        ref_jobs = []
        for priority in (3, 1, 2, 0):
            row, _ = self.api.submit({"profile": "larry-ref768", "prompt": "Reference fixture",
                                      "refs": [{"asset_id": asset}], "priority": priority})
            ref_jobs.append((priority, row["job_id"]))
        text, _ = self.api.submit({"profile": "larry-t2v544", "prompt": "Text fixture"})
        self.api.worker_probe = lambda worker: {
            "id": worker["id"], "ready": True, "busy": False,
            "profile": worker["default_profile"], "asset_binding_matches": True,
        }
        with (patch.object(self.api.pool, "submit") as launch,
              patch.object(self.api.scheduler_wake, "wait", side_effect=lambda _timeout: self.api.stop_event.set())):
            self.api._scheduler()
        self.assertEqual(launch.call_count, 5)
        assignments = [(call.args[1], call.args[2]["id"]) for call in launch.call_args_list]
        self.assertEqual([job for job, worker in assignments if worker != "gpu1"],
                         [job for _priority, job in sorted(ref_jobs)])
        self.assertEqual(dict(assignments)[text["job_id"]], "gpu1")
        self.assertEqual(set(self.api.worker_busy), {"gpu0", "gpu1", "gpu3", "gpu4", "gpu5"})
        self.assertTrue(all(not call.args[3]["busy"] for call in launch.call_args_list))

    def test_gpu2_failure_is_a_terminal_error_not_a_retry(self):
        queue = self.root / "gpu2"
        self.api.gpu2_queue = queue
        job_id = "h3-20261104T100002-9abcdeff"
        task_id = f"{job_id}-h3-prepare-v2"
        def fail_task():
            time.sleep(0.15)
            new_task = queue / "NEW" / f"{task_id}.json"
            running_task = queue / "RUNNING" / f"{task_id}.json"
            running_task.parent.mkdir(parents=True, exist_ok=True)
            new_task.replace(running_task)
            (queue / "FAILED").mkdir(parents=True, exist_ok=True)
            (queue / "FAILED" / f"{task_id}.json").write_text(json.dumps({
                "task_id": task_id, "status": "FAILED", "error": "synthetic preparation error"}))
        timer = threading.Thread(target=fail_task, daemon=True)
        timer.start()
        with self.assertRaisesRegex(RuntimeError, "synthetic preparation error"):
            self.api._gpu2("h3-prepare-v2", job_id, self.root / "result.json")
        timer.join(timeout=1)
        self.assertFalse((queue / "NEW" / f"{task_id}.json").exists())

    def test_idle_scheduler_waits_for_submit_then_wakes_without_poll_delay(self):
        calls = []
        self.api.config["gpu2_poll_s"] = 5
        started = threading.Event()

        def probe(worker):
            calls.append(worker["id"])
            return {"id": worker["id"], "ready": worker["id"] == "gpu1",
                    "busy": False, "profile": worker["default_profile"],
                    "asset_binding_matches": True}

        def finish(job_id, _worker, _snapshot):
            self.api._update(job_id, "done", executed_gpu=False)
            started.set()

        self.api.worker_probe = probe
        self.api._run_job = finish
        self.api.start()
        time.sleep(0.06)
        self.assertEqual(calls, [])
        row, _ = self.api.submit({"profile": "larry-t2v544", "prompt": "Night sky"})
        self.assertTrue(started.wait(1.5))
        self.assertEqual(self.api.get_job(row["job_id"])["stage"], "done")

    def test_reference_copy_releases_state_lock_and_commit_rechecks_drain(self):
        upload = self.api.upload_asset(PNG, "image/png")
        copying = threading.Event()
        finish_copy = threading.Event()
        from shutil import copyfile

        def slow_copy(source, destination):
            copying.set()
            if not finish_copy.wait(3):
                raise TimeoutError("test reference copy did not resume")
            return copyfile(source, destination)

        body = {"profile": "larry-ref544", "prompt": "A night walk",
                "asset_ids": [upload["asset_id"]]}
        with ThreadPoolExecutor(max_workers=2) as pool:
            with patch("service.api.shutil.copyfile", side_effect=slow_copy):
                submit = pool.submit(self.api.submit, body, "uncommitted")
                try:
                    self.assertTrue(copying.wait(1.5))
                    drained = pool.submit(self.api.drain).result(timeout=1.5)
                    self.assertTrue(drained["draining"])
                    self.assertEqual(drained["queued_jobs"], 0)
                finally:
                    finish_copy.set()
                with self.assertRaises(ApiError) as failure:
                    submit.result(timeout=2)
        self.assertEqual(failure.exception.status, 503)
        self.assertEqual(self.api.jobs, {})
        self.assertEqual(self.api.idempotency, {})
        self.assertEqual(list(self.api.jobs_root.iterdir()), [])

    def test_route_reads_follow_atomic_request_replacement(self):
        row, _ = self.api.submit({"profile": "larry-t2v544", "prompt": "Night sky"})
        job_id = row["job_id"]
        path = self.api.jobs_root / job_id / "request.json"
        from service.api import read_json
        with patch("service.api.json.load", wraps=json.load) as reads:
            self.assertEqual(self.api._routing_options(job_id), (True, 124))
            self.assertEqual(self.api._routing_options(job_id), (True, 124))
            self.assertEqual(reads.call_count, 1)
            request = read_json(path)
            write_json(path, {**request, "frames": 243})
            self.assertEqual(self.api._routing_options(job_id), (True, 243))
            self.assertEqual(reads.call_count, 2)
        self.api.abort(job_id)
        self.assertNotIn(job_id, self.api.routing_cache)

    def test_queue_rank_preserves_insertion_order_for_equal_keys(self):
        for job_id, priority, created in (("a", 5, 2), ("b", 3, 9), ("c", 5, 2), ("d", 5, 1)):
            self.api.jobs[job_id] = {"job_id": job_id, "stage": "queued",
                                     "priority": priority, "created_at": created}
        self.assertEqual([self.api.queue_position(key) for key in ("b", "d", "a", "c")],
                         [1, 2, 3, 4])
        self.api.jobs["d"]["stage"] = "done"
        self.assertEqual(self.api.queue_position("d"), 0)
        self.assertEqual(self.api.queue_position("a"), 2)

    def test_direct_video_transfer_matches_file_and_content_length(self):
        row, _ = self.api.submit({"profile": "larry-t2v544", "prompt": "Night sky", "dryrun": True})
        artifact = self.api.jobs_root / row["job_id"] / "clip.mp4"
        payload = bytes(range(251)) * 16384
        artifact.write_bytes(payload)
        self.api._update(row["job_id"], "done", artifact=str(artifact))
        status, headers, body = self.request(f"/v1/jobs/{row['job_id']}/artifact")
        self.assertEqual(status, 200)
        self.assertEqual(int(headers["Content-Length"]), len(payload))
        self.assertEqual(body, payload)

    def test_second_cli_cannot_recover_status_before_owning_lock(self):
        row, _ = self.api.submit({"profile": "larry-t2v544", "prompt": "Night sky"})
        self.api._update(row["job_id"], "sampling")
        status = self.api.jobs_root / row["job_id"] / "status.json"
        before = status.read_bytes()
        lock = self.root / "var/api.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        token = self.root / "local-fixture-token"
        token.write_text(TOKEN)
        config = self.root / "fixture-config.json"
        write_json(config, {**self.api.config, "api_token_file": str(token)})
        with lock.open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            rejected = subprocess.run(
                [sys.executable, "-B", str(ROOT / "service/api.py"), "serve",
                 "--root", str(self.root), "--config", str(config)],
                text=True, capture_output=True, timeout=5)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("owns the runtime lock", rejected.stderr)
        self.assertEqual(status.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()

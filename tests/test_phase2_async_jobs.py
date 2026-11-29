import os
import sys
import time
import unittest
from fastapi.testclient import TestClient

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.main import app
from app.jobs.queue import job_manager, JobStatus


class TestPhase2AsyncJobs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.auth.dependencies import get_current_user

        # Job status now requires sign-in; authenticate as a stand-in user for these tests.
        cls._had_override = get_current_user in app.dependency_overrides
        cls._prev_override = app.dependency_overrides.get(get_current_user)
        app.dependency_overrides[get_current_user] = lambda: type("U", (), {"id": 1, "is_guest": False})()
        cls._get_current_user = get_current_user
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        if cls._had_override:
            app.dependency_overrides[cls._get_current_user] = cls._prev_override
        else:
            app.dependency_overrides.pop(cls._get_current_user, None)

    def test_job_status_requires_sign_in(self):
        job = job_manager.create_job("needs_auth")
        app.dependency_overrides.pop(type(self)._get_current_user, None)
        try:
            self.assertIn(TestClient(app).get(f"/jobs/{job.job_id}").status_code, (401, 403))
        finally:
            app.dependency_overrides[type(self)._get_current_user] = lambda: type("U", (), {"id": 1, "is_guest": False})()

    def test_job_lifecycle_and_background_worker(self):
        job = job_manager.create_job("test_compute")
        self.assertEqual(job.status, "queued")
        self.assertEqual(job.progress, 0)

        # Check API endpoint
        res = self.client.get(f"/jobs/{job.job_id}")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["job_id"], job.job_id)
        self.assertEqual(data["status"], "queued")

        # Run dummy worker function in background thread
        def dummy_worker(job_id, count):
            time.sleep(0.1)
            return {"sum": count * 10}

        job_manager.run_in_background(job.job_id, dummy_worker, count=5)

        # Wait for completion
        completed = False
        for _ in range(50):
            res = self.client.get(f"/jobs/{job.job_id}")
            if res.json()["status"] == "done":
                completed = True
                break
            time.sleep(0.05)

        self.assertTrue(completed)
        self.assertEqual(res.json()["result"], {"sum": 50})
        self.assertEqual(res.json()["progress"], 100)

    def test_concurrent_background_jobs(self):
        jobs = [job_manager.create_job(f"job_{i}") for i in range(5)]

        def worker(job_id, val):
            time.sleep(0.05)
            return {"val": val}

        for i, j in enumerate(jobs):
            job_manager.run_in_background(j.job_id, worker, val=i)

        for j in jobs:
            completed = False
            for _ in range(50):
                res = self.client.get(f"/jobs/{j.job_id}")
                if res.json()["status"] == "done":
                    completed = True
                    break
                time.sleep(0.05)
            self.assertTrue(completed)


if __name__ == "__main__":
    unittest.main()

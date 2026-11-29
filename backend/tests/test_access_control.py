"""Cross-user access control, checked route by route, plus upload limits on every upload path."""
import os
import sys
import unittest
from unittest import mock

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from fastapi.testclient import TestClient  # noqa: E402

from app.auth import guest as guest_mod  # noqa: E402
from app.auth import ratelimit  # noqa: E402
from app.config import settings  # noqa: E402
from app.database.database import engine  # noqa: E402
from app.main import app  # noqa: E402

ISOLATED = "cc_tests_" in str(engine.url)
CSV = b"product,sales,order_date\nA,10,2024-01-01\nB,20,2024-01-02\nC,30,2024-01-03\nD,40,2024-01-04\nE,50,2024-01-05\nF,60,2024-01-06\n"


def auth(token):
    return {"Authorization": f"Bearer {token}"}


@unittest.skipUnless(ISOLATED, "run on the isolated test database (backend/tests/conftest.py)")
class AccessControlBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved = dict(app.dependency_overrides)
        app.dependency_overrides.clear()
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)
        app.dependency_overrides.update(cls._saved)

    def setUp(self):
        guest_mod._ip_hits.clear()
        for lim in (ratelimit.REGISTER_PER_IP, ratelimit.FAILED_LOGIN_PER_IP, ratelimit.FAILED_LOGIN_PER_ACCOUNT_AND_IP):
            lim.clear()

    def user(self, label):
        res = self.client.post(
            "/auth/register",
            json={"name": f"User {label}", "email": f"{label}{os.urandom(4).hex()}@example.com", "password": "correct-horse-1"},
        )
        self.assertEqual(res.status_code, 201, res.text)
        return res.json()["access_token"]

    def guest(self):
        res = self.client.post("/auth/guest")
        self.assertEqual(res.status_code, 201, res.text)
        return res.json()["access_token"]


class TestCrossUserDatasetAccess(AccessControlBase):
    def test_every_dataset_route_returns_404_for_someone_elses_dataset(self):
        owner, intruder = self.user("owner"), self.user("intruder")
        ds = self.client.post("/datasets/samples/sales", headers=auth(owner)).json()["dataset_id"]
        # sanity: the owner can reach these
        self.assertEqual(self.client.get(f"/datasets/{ds}/profile", headers=auth(owner)).status_code, 200)

        gets = [
            f"/datasets/{ds}/profile", f"/datasets/{ds}/statistics", f"/datasets/{ds}/quality", f"/datasets/{ds}/summary",
            f"/datasets/{ds}/visualizations", f"/datasets/{ds}/insights", f"/datasets/{ds}/analysis",
            f"/datasets/{ds}/ai-analysis", f"/datasets/{ds}/cleaning-profile", f"/datasets/{ds}/export?format=csv",
            f"/datasets/{ds}/ml/targets", f"/datasets/{ds}/ml/benchmark", f"/datasets/{ds}/forecast/candidates",
            f"/datasets/{ds}/sql/schema", f"/datasets/{ds}/sql/history", f"/datasets/next-step?dataset_id={ds}",
            f"/datasets/insights-feed?dataset_id={ds}",
        ]
        posts = [
            (f"/datasets/{ds}/clean", {"mode": "automated"}),
            (f"/datasets/{ds}/restore-original", None),
            (f"/datasets/{ds}/regenerate-ai-analysis", None),
            (f"/datasets/{ds}/ml/train", {"target_column": "revenue"}),
            (f"/datasets/{ds}/ml/predict", {"model_file": "x.joblib", "features": {}}),
            (f"/datasets/{ds}/forecast", {"target_column": "revenue", "date_column": "order_date"}),
            (f"/datasets/{ds}/scenario-forecast", {"query": "what if", "chat_history": []}),
            (f"/datasets/{ds}/sql/query", {"mode": "raw_sql", "sql": "SELECT * FROM dataset", "query": "x"}),
        ]
        leaks = []
        for path in gets:
            r = self.client.get(path, headers=auth(intruder))
            if r.status_code != 404:
                leaks.append((path, r.status_code))
        for path, body in posts:
            r = self.client.post(path, headers=auth(intruder), json=body) if body is not None else self.client.post(path, headers=auth(intruder))
            if r.status_code != 404:
                leaks.append((path, r.status_code))
        self.assertEqual(leaks, [], f"routes that did not answer 404 to a different user: {leaks}")

    def test_v1_api_routes_also_refuse_someone_elses_dataset(self):
        owner, intruder = self.user("v1owner"), self.user("v1intruder")
        ds = self.client.post("/datasets/samples/sales", headers=auth(owner)).json()["dataset_id"]
        bodies = {
            "/api/v1/data/clean": {"dataset_id": ds, "mode": "automated"},
            "/api/v1/forecast": {"dataset_id": ds, "target_column": "revenue", "date_column": "order_date"},
            "/api/v1/scenario-forecast": {"dataset_id": ds, "query": "x", "chat_history": []},
            "/api/v1/data/export": {"dataset_id": ds, "format": "csv"},
        }
        for path, body in bodies.items():
            with self.subTest(path):
                r = self.client.post(path, headers=auth(intruder), json=body)
                self.assertEqual(r.status_code, 404, f"{path}: {r.status_code} {r.text[:120]}")

    def test_dataset_list_only_shows_your_own(self):
        a, b = self.user("lista"), self.user("listb")
        self.client.post("/datasets/samples/hr", headers=auth(a))
        self.assertEqual(self.client.get("/datasets", headers=auth(b)).json(), [])

    def test_requests_without_a_token_are_refused(self):
        for path in ("/datasets", "/datasets/1/profile", "/auth/me", "/semantics/metrics/", "/datasets/samples", "/jobs/abc"):
            with self.subTest(path):
                self.assertIn(self.client.get(path).status_code, (401, 403))


class TestMetricsAreScopedToTheirOwner(AccessControlBase):
    def test_metrics_are_private_and_only_the_owner_can_delete(self):
        a, b = self.user("metrica"), self.user("metricb")
        created = self.client.post("/semantics/metrics/", headers=auth(a), json={"name": "Revenue", "expression": "SUM(total)"})
        self.assertEqual(created.status_code, 201, created.text)
        mid = created.json()["id"]

        self.assertEqual(self.client.get("/semantics/metrics/", headers=auth(b)).json(), [])  # B sees nothing of A's
        self.assertEqual(len(self.client.get("/semantics/metrics/", headers=auth(a)).json()), 1)

        self.assertEqual(self.client.delete(f"/semantics/metrics/{mid}", headers=auth(b)).status_code, 404)  # B cannot delete it
        self.assertEqual(len(self.client.get("/semantics/metrics/", headers=auth(a)).json()), 1)  # still there
        self.assertEqual(self.client.delete(f"/semantics/metrics/{mid}", headers=auth(a)).status_code, 204)  # the owner can
        self.assertEqual(self.client.get("/semantics/metrics/", headers=auth(a)).json(), [])


class TestUploadLimitsOnEveryPath(AccessControlBase):
    UPLOADS = ("/datasets/upload", "/api/v1/data/upload")

    def post_csv(self, path, token, name="data.csv", content=CSV):
        return self.client.post(path, headers=auth(token), files={"file": (name, content, "text/csv")})

    def test_guest_byte_limit_applies_to_both_upload_routes(self):
        with mock.patch.object(settings, "guest_max_file_bytes", 50):
            for path in self.UPLOADS:
                with self.subTest(path):
                    self.assertEqual(self.post_csv(path, self.guest()).status_code, 413)

    def test_guest_row_limit_applies_to_both_upload_routes(self):
        with mock.patch.object(settings, "guest_max_rows", 3):
            for path in self.UPLOADS:
                with self.subTest(path):
                    self.assertEqual(self.post_csv(path, self.guest()).status_code, 413)

    def test_guest_dataset_count_limit_applies_to_both_upload_routes(self):
        with mock.patch.object(settings, "guest_max_datasets", 1):
            for path in self.UPLOADS:
                with self.subTest(path):
                    token = self.guest()
                    self.assertEqual(self.post_csv(path, token, "one.csv").status_code, 201)
                    self.assertEqual(self.post_csv(path, token, "two.csv").status_code, 403)

    def test_registered_users_are_not_held_to_guest_limits(self):
        token = self.user("big")
        with mock.patch.object(settings, "guest_max_rows", 1), mock.patch.object(settings, "guest_max_datasets", 1):
            for i, path in enumerate(self.UPLOADS):
                self.assertEqual(self.post_csv(path, token, f"f{i}.csv").status_code, 201)
                self.assertEqual(self.post_csv(path, token, f"g{i}.csv").status_code, 201)

    def test_oversized_upload_is_rejected_without_a_server_error(self):
        token = self.user("huge")
        big = b"a,b\n" + b"1,2\n" * (4 * 1024 * 1024)  # ~16 MB, over both routes' limits
        for path in self.UPLOADS:
            with self.subTest(path):
                self.assertEqual(self.post_csv(path, token, "big.csv", big).status_code, 413)

    def test_unreadable_files_get_a_clean_400_not_a_500(self):
        token = self.user("junk")
        r = self.client.post("/api/v1/data/upload", headers=auth(token), files={"file": ("broken.xlsx", b"this is not a spreadsheet", "application/octet-stream")})
        self.assertEqual(r.status_code, 400, r.text)


if __name__ == "__main__":
    unittest.main()

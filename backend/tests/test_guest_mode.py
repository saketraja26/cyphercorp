import asyncio
import os
import sys
import unittest
from datetime import datetime, timedelta

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from fastapi.testclient import TestClient  # noqa: E402

from app.auth import guest as guest_mod  # noqa: E402
from app.config import settings  # noqa: E402
from app.database.database import AsyncSessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.user import User  # noqa: E402

CSV = b"product,sales\nA,10\nB,20\nC,30\n"


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


# If another test module imported the app first, the engine points at the real (.env) database.
# These tests create and delete users, so they only run against their own throwaway SQLite file.
_ISOLATED = "cc_tests_" in str(engine.url)  # set by backend/tests/conftest.py
_UPLOADS = os.environ.get("UPLOAD_DIR", "")


@unittest.skipUnless(
    _ISOLATED,
    "app was imported with a non-isolated DATABASE_URL; run this file on its own: "
    "pytest backend/tests/test_guest_mode.py",
)
class TestGuestMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Other test modules install a global get_current_user override; guests need the real one.
        cls._saved_overrides = dict(app.dependency_overrides)
        app.dependency_overrides.clear()
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)
        app.dependency_overrides.update(cls._saved_overrides)

    def setUp(self):
        guest_mod._ip_hits.clear()

    def _guest(self):
        res = self.client.post("/auth/guest")
        self.assertEqual(res.status_code, 201, res.text)
        return res.json()

    def test_guest_session_and_upload(self):
        body = self._guest()
        self.assertTrue(body["user"]["is_guest"])
        self.assertIsNotNone(body["user"]["guest_expires_at"])
        token = body["access_token"]

        me = self.client.get("/auth/me", headers=_auth(token))
        self.assertEqual(me.status_code, 200)

        up = self.client.post(
            "/datasets/upload", headers=_auth(token), files={"file": ("s.csv", CSV, "text/csv")}
        )
        self.assertEqual(up.status_code, 201, up.text)

    def test_guests_are_isolated(self):
        a, b = self._guest(), self._guest()
        self.client.post(
            "/datasets/upload", headers=_auth(a["access_token"]), files={"file": ("a.csv", CSV, "text/csv")}
        )
        res = self.client.get("/datasets", headers=_auth(b["access_token"]))
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), [])

    def test_guest_cannot_password_login(self):
        email = self._guest()["user"]["email"]
        res = self.client.post("/auth/login", json={"email": email, "password": "!guest-no-password"})
        self.assertEqual(res.status_code, 401)

    def test_guest_dataset_cap(self):
        token = self._guest()["access_token"]
        old = settings.guest_max_datasets
        settings.guest_max_datasets = 1
        try:
            ok = self.client.post("/datasets/upload", headers=_auth(token), files={"file": ("a.csv", CSV, "text/csv")})
            self.assertEqual(ok.status_code, 201)
            blocked = self.client.post("/datasets/upload", headers=_auth(token), files={"file": ("b.csv", CSV, "text/csv")})
            self.assertEqual(blocked.status_code, 403)
        finally:
            settings.guest_max_datasets = old

    def test_guest_row_cap(self):
        token = self._guest()["access_token"]
        old = settings.guest_max_rows
        settings.guest_max_rows = 2
        try:
            res = self.client.post("/datasets/upload", headers=_auth(token), files={"file": ("a.csv", CSV, "text/csv")})
            self.assertEqual(res.status_code, 413)
        finally:
            settings.guest_max_rows = old

    def test_ip_rate_limit(self):
        old = settings.guest_sessions_per_ip_per_hour
        settings.guest_sessions_per_ip_per_hour = 2
        try:
            self.assertEqual(self.client.post("/auth/guest").status_code, 201)
            self.assertEqual(self.client.post("/auth/guest").status_code, 201)
            self.assertEqual(self.client.post("/auth/guest").status_code, 429)
        finally:
            settings.guest_sessions_per_ip_per_hour = old

    def test_upgrade_keeps_data(self):
        body = self._guest()
        token = body["access_token"]
        self.client.post("/datasets/upload", headers=_auth(token), files={"file": ("a.csv", CSV, "text/csv")})

        email = f"owner{body['user']['id']}@example.com"
        res = self.client.post(
            "/auth/guest/upgrade",
            headers=_auth(token),
            json={"name": "Owner", "email": email, "password": "secret123"},
        )
        self.assertEqual(res.status_code, 200, res.text)
        self.assertFalse(res.json()["user"]["is_guest"])

        listed = self.client.get("/datasets", headers=_auth(res.json()["access_token"]))
        self.assertEqual(len(listed.json()), 1)

        login = self.client.post("/auth/login", json={"email": email, "password": "secret123"})
        self.assertEqual(login.status_code, 200)

        # a registered account cannot "upgrade" again
        again = self.client.post(
            "/auth/guest/upgrade", headers=_auth(token), json={"email": "x@example.com", "password": "secret123"}
        )
        self.assertEqual(again.status_code, 400)

    def test_expired_guest_rejected_and_cleaned(self):
        body = self._guest()
        token, uid = body["access_token"], body["user"]["id"]
        self.client.post("/datasets/upload", headers=_auth(token), files={"file": ("a.csv", CSV, "text/csv")})

        async def expire_and_clean():
            async with AsyncSessionLocal() as db:
                user = await db.get(User, uid)
                user.guest_expires_at = datetime.utcnow() - timedelta(minutes=1)
                await db.commit()
            res = self.client.get("/auth/me", headers=_auth(token))
            async with AsyncSessionLocal() as db:
                removed = await guest_mod.cleanup_expired_guests(db)
            async with AsyncSessionLocal() as db:
                gone = await db.get(User, uid)
            return res.status_code, removed, gone

        loop = asyncio.new_event_loop()
        try:
            status, removed, gone = loop.run_until_complete(expire_and_clean())
        finally:
            loop.close()
        self.assertEqual(status, 401)
        self.assertGreaterEqual(removed, 1)
        self.assertIsNone(gone)
        self.assertFalse(os.path.exists(os.path.join(_UPLOADS, str(uid))))

    def test_samples_list_load_and_idempotent(self):
        token = self._guest()["access_token"]
        listed = self.client.get("/datasets/samples", headers=_auth(token))
        self.assertEqual(listed.status_code, 200, listed.text)
        keys = [x["key"] for x in listed.json()]
        self.assertEqual(sorted(keys), ["churn", "hr", "sales"])
        self.assertTrue(all(x["dataset_id"] is None for x in listed.json()))

        first = self.client.post("/datasets/samples/churn", headers=_auth(token))
        self.assertEqual(first.status_code, 200, first.text)
        self.assertTrue(first.json()["created"])
        ds_id = first.json()["dataset_id"]

        again = self.client.post("/datasets/samples/churn", headers=_auth(token))
        self.assertFalse(again.json()["created"])
        self.assertEqual(again.json()["dataset_id"], ds_id)

        mine = self.client.get("/datasets", headers=_auth(token)).json()
        self.assertEqual(len(mine), 1)
        profile = self.client.get(f"/datasets/{ds_id}/profile", headers=_auth(token))
        self.assertEqual(profile.status_code, 200, profile.text)

        relisted = self.client.get("/datasets/samples", headers=_auth(token)).json()
        self.assertEqual({x["key"]: x["dataset_id"] for x in relisted}["churn"], ds_id)

        self.assertEqual(self.client.post("/datasets/samples/nope", headers=_auth(token)).status_code, 404)

    def test_samples_are_private_per_guest(self):
        a, b = self._guest(), self._guest()
        self.client.post("/datasets/samples/sales", headers=_auth(a["access_token"]))
        listed_b = self.client.get("/datasets/samples", headers=_auth(b["access_token"])).json()
        self.assertTrue(all(x["dataset_id"] is None for x in listed_b))

    def test_next_step_endpoint(self):
        token = self._guest()["access_token"]
        empty = self.client.get("/datasets/next-step", headers=_auth(token))
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["step"], "start")

        ds_id = self.client.post("/datasets/samples/churn", headers=_auth(token)).json()["dataset_id"]
        step = self.client.get("/datasets/next-step", headers=_auth(token))
        self.assertEqual(step.status_code, 200, step.text)
        body = step.json()
        self.assertEqual(body["dataset_id"], ds_id)
        self.assertEqual(body["step"], "clean")  # churn sample has 14% missing ages
        self.assertEqual(body["cta_path"], f"/studio/{ds_id}")

        # someone else's dataset id is a 404, not a leak
        other = self._guest()["access_token"]
        res = self.client.get(f"/datasets/next-step?dataset_id={ds_id}", headers=_auth(other))
        self.assertEqual(res.status_code, 404)

    def test_insights_feed_endpoint(self):
        token = self._guest()["access_token"]
        empty = self.client.get("/datasets/insights-feed", headers=_auth(token))
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["insights"], [])

        ds_id = self.client.post("/datasets/samples/churn", headers=_auth(token)).json()["dataset_id"]
        res = self.client.get("/datasets/insights-feed", headers=_auth(token))
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["dataset_id"], ds_id)
        self.assertGreaterEqual(len(body["insights"]), 3)
        self.assertIn("days since last login", body["insights"][0]["title"])

        other = self._guest()["access_token"]
        denied = self.client.get(f"/datasets/insights-feed?dataset_id={ds_id}", headers=_auth(other))
        self.assertEqual(denied.status_code, 404)

    def test_guest_policy_is_public_and_matches_settings(self):
        res = self.client.get("/auth/guest/policy")  # no token
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["session_hours"], settings.guest_session_hours)
        self.assertEqual(body["max_file_mb"], settings.guest_max_file_bytes // (1024 * 1024))
        self.assertEqual(body["max_rows"], settings.guest_max_rows)
        self.assertEqual(body["max_datasets"], settings.guest_max_datasets)
        self.assertTrue(body["enabled"])

    def test_guest_cannot_read_other_peoples_files_through_sql(self):
        a, b = self._guest(), self._guest()
        ds_a = self.client.post("/datasets/samples/churn", headers=_auth(a["access_token"])).json()["dataset_id"]
        ds_b = self.client.post("/datasets/samples/sales", headers=_auth(b["access_token"])).json()["dataset_id"]
        # b learns where a's file lives on disk and tries to read it through the SQL box
        path_a = os.path.join(_UPLOADS, str(a["user"]["id"]), "sample_customer_churn.csv").replace("\\", "/")
        for sql in (f"SELECT * FROM read_csv_auto('{path_a}')", f"SELECT content FROM read_text('{path_a}')", f"SELECT * FROM glob('{_UPLOADS.replace(chr(92), '/')}/*/*')"):
            res = self.client.post(
                f"/datasets/{ds_b}/sql/query",
                headers=_auth(b["access_token"]),
                json={"mode": "raw_sql", "sql": sql, "query": "x"},
            )
            self.assertGreaterEqual(res.status_code, 400, sql)
            self.assertNotIn("customer_id", res.text, sql)
        # and the owner's own query still works
        ok = self.client.post(
            f"/datasets/{ds_a}/sql/query",
            headers=_auth(a["access_token"]),
            json={"mode": "raw_sql", "sql": "SELECT COUNT(*) AS n FROM dataset", "query": "count"},
        )
        self.assertEqual(ok.status_code, 200, ok.text)

    def test_connectors_need_account(self):
        token = self._guest()["access_token"]
        res = self.client.post("/connectors/sync", headers=_auth(token), json={})
        self.assertEqual(res.status_code, 403, res.text)


if __name__ == "__main__":
    unittest.main()

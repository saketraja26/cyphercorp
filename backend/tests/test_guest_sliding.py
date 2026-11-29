"""A guest session lasts only while it is being used: it ends after a period of inactivity (each request
pushes it back), and never lives past a hard ceiling."""
import asyncio
import os
import sys
import unittest
from datetime import datetime, timedelta
from unittest import mock

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from fastapi.testclient import TestClient  # noqa: E402

from app.auth import guest as guest_mod  # noqa: E402
from app.config import settings  # noqa: E402
from app.database.database import AsyncSessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.user import User  # noqa: E402

ISOLATED = "cc_tests_" in str(engine.url)


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def now():
    return datetime.utcnow()


def db_get(uid):
    async def run():
        async with AsyncSessionLocal() as db:
            u = await db.get(User, uid)
            return u.created_at, u.guest_expires_at

    return asyncio.run(run())


def db_set(uid, created_at=None, expires_at=None):
    async def run():
        async with AsyncSessionLocal() as db:
            u = await db.get(User, uid)
            if created_at is not None:
                u.created_at = created_at
            if expires_at is not None:
                u.guest_expires_at = expires_at
            await db.commit()

    asyncio.run(run())


@unittest.skipUnless(ISOLATED, "run on the isolated test database (backend/tests/conftest.py)")
class TestSlidingGuestSession(unittest.TestCase):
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

    def guest(self):
        res = self.client.post("/auth/guest")
        self.assertEqual(res.status_code, 201, res.text)
        body = res.json()
        return body["access_token"], body["user"]["id"]

    def test_a_new_guest_gets_the_idle_window_not_a_full_day(self):
        _, uid = self.guest()
        _, exp = db_get(uid)
        remaining = exp - now()
        self.assertLessEqual(remaining, timedelta(minutes=settings.guest_idle_minutes, seconds=5))
        self.assertGreater(remaining, timedelta(minutes=settings.guest_idle_minutes - 1))
        self.assertLess(remaining, timedelta(hours=settings.guest_session_hours))

    def test_activity_pushes_the_end_of_the_session_back(self):
        token, uid = self.guest()
        db_set(uid, expires_at=now() + timedelta(minutes=2))  # nearly idle out
        self.assertEqual(self.client.get("/auth/me", headers=auth(token)).status_code, 200)
        _, exp = db_get(uid)
        self.assertGreater(exp - now(), timedelta(minutes=settings.guest_idle_minutes - 1))

    def test_going_idle_ends_the_session(self):
        token, uid = self.guest()
        db_set(uid, expires_at=now() - timedelta(minutes=1))
        res = self.client.get("/auth/me", headers=auth(token))
        self.assertEqual(res.status_code, 401)
        self.assertIn("expired", res.text.lower())

    def test_it_never_outlives_the_hard_ceiling(self):
        token, uid = self.guest()
        created = now() - timedelta(hours=settings.guest_session_hours) + timedelta(minutes=10)  # 10 min of life left
        db_set(uid, created_at=created, expires_at=now() + timedelta(minutes=1))
        self.assertEqual(self.client.get("/auth/me", headers=auth(token)).status_code, 200)
        _, exp = db_get(uid)
        ceiling = created + timedelta(hours=settings.guest_session_hours)
        self.assertLessEqual(exp, ceiling + timedelta(seconds=1))
        self.assertLess(exp - now(), timedelta(minutes=11))

    def test_a_session_at_its_ceiling_cannot_be_kept_alive(self):
        token, uid = self.guest()
        created = now() - timedelta(hours=settings.guest_session_hours, minutes=1)
        db_set(uid, created_at=created, expires_at=now() - timedelta(seconds=30))
        self.assertEqual(self.client.get("/auth/me", headers=auth(token)).status_code, 401)

    def test_requests_do_not_rewrite_the_expiry_every_time(self):
        token, uid = self.guest()
        self.client.get("/auth/me", headers=auth(token))
        _, first = db_get(uid)
        self.client.get("/auth/me", headers=auth(token))
        self.client.get("/datasets", headers=auth(token))
        _, second = db_get(uid)
        self.assertEqual(first, second)

    def test_registered_users_are_unaffected(self):
        res = self.client.post(
            "/auth/register",
            json={"name": "Keeper", "email": f"keeper{os.urandom(4).hex()}@example.com", "password": "correct-horse-1"},
            headers={"X-Forwarded-For": "198.51.100.200"},
        )
        self.assertEqual(res.status_code, 201, res.text)
        token = res.json()["access_token"]
        uid = res.json()["user"]["id"]
        self.assertEqual(self.client.get("/auth/me", headers=auth(token)).status_code, 200)
        _, exp = db_get(uid)
        self.assertIsNone(exp)

    def test_a_guest_cannot_change_a_password_it_does_not_have(self):
        token, _ = self.guest()
        res = self.client.put(
            "/auth/change-password",
            headers=auth(token),
            json={"current_password": "whatever", "new_password": "another-password"},
        )
        self.assertEqual(res.status_code, 403, res.text)
        self.assertIn("without an account", res.text)

    def test_policy_reports_the_idle_window(self):
        body = self.client.get("/auth/guest/policy").json()
        self.assertEqual(body["idle_minutes"], settings.guest_idle_minutes)
        self.assertEqual(body["session_hours"], settings.guest_session_hours)

    def test_the_idle_window_is_configurable(self):
        with mock.patch.object(settings, "guest_idle_minutes", 5):
            _, uid = self.guest()
        _, exp = db_get(uid)
        self.assertLessEqual(exp - now(), timedelta(minutes=5, seconds=5))


if __name__ == "__main__":
    unittest.main()

import asyncio
import os
import sys
import time
import unittest
from unittest import mock

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from fastapi.testclient import TestClient  # noqa: E402

from app.auth import ratelimit  # noqa: E402
from app.auth import security  # noqa: E402
from app.config import Settings, settings  # noqa: E402
from app.database.database import engine  # noqa: E402
from app.main import app  # noqa: E402

ISOLATED = "cc_tests_" in str(engine.url)  # set by backend/tests/conftest.py
DEFAULT_SECRET = "default_secret_key_change_in_production"
CLIENT_ID = "my-client-id.apps.googleusercontent.com"


class FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def fake_client(response):
    client = mock.MagicMock()
    client.get = mock.AsyncMock(return_value=response)
    cm = mock.MagicMock()
    cm.__aenter__ = mock.AsyncMock(return_value=client)
    cm.__aexit__ = mock.AsyncMock(return_value=False)
    return mock.MagicMock(return_value=cm), client


GOOD = {
    "aud": CLIENT_ID,
    "iss": "https://accounts.google.com",
    "email": "person@example.com",
    "email_verified": "true",
    "name": "Person",
    "sub": "123",
}


class TestGoogleTokenChecks(unittest.TestCase):
    def verify(self, payload, client_id=CLIENT_ID, status=200):
        factory, client = fake_client(FakeResponse(status, payload))
        with mock.patch.object(security.httpx, "AsyncClient", factory), mock.patch.object(settings, "google_client_id", client_id):
            return asyncio.run(security.verify_google_token("tok&id_token=evil")), client

    def test_valid_token_is_accepted(self):
        result, _ = self.verify(GOOD)
        self.assertEqual(result["email"], "person@example.com")

    def test_token_issued_for_another_app_is_rejected(self):
        with self.assertRaises(ValueError):
            self.verify({**GOOD, "aud": "some-other-app.apps.googleusercontent.com"})

    def test_wrong_issuer_is_rejected(self):
        with self.assertRaises(ValueError):
            self.verify({**GOOD, "iss": "https://evil.example.com"})

    def test_unverified_email_is_rejected(self):
        for value in ("false", False, None, "no"):
            with self.subTest(value), self.assertRaises(ValueError):
                self.verify({**GOOD, "email_verified": value})

    def test_server_without_a_client_id_refuses_google_sign_in(self):
        with self.assertRaises(ValueError) as ctx:
            self.verify(GOOD, client_id="")
        self.assertIn("not configured", str(ctx.exception))

    def test_google_rejection_propagates(self):
        with self.assertRaises(ValueError):
            self.verify({}, status=400)

    def test_credential_is_sent_as_a_parameter_not_spliced_into_the_url(self):
        _, client = self.verify(GOOD)
        args, kwargs = client.get.call_args
        self.assertEqual(args[0], "https://oauth2.googleapis.com/tokeninfo")
        self.assertEqual(kwargs["params"], {"id_token": "tok&id_token=evil"})


class TestLimiterAndClientIp(unittest.TestCase):
    def test_sliding_window_blocks_then_recovers(self):
        lim = ratelimit.SlidingWindowLimiter(limit=3, window_seconds=0.2)
        for _ in range(3):
            self.assertFalse(lim.blocked("k"))
            lim.record("k")
        self.assertTrue(lim.blocked("k"))
        self.assertFalse(lim.blocked("other"))
        time.sleep(0.25)
        self.assertFalse(lim.blocked("k"))

    def _req(self, forwarded=None, host="10.0.0.9"):
        req = mock.MagicMock()
        req.headers = {"x-forwarded-for": forwarded} if forwarded is not None else {}
        req.client.host = host
        return req

    def test_spoofed_left_most_forwarded_entry_is_ignored(self):
        with mock.patch.object(settings, "trusted_proxy_hops", 1):
            ip = ratelimit.client_ip(self._req("1.2.3.4, 203.0.113.7"))  # the caller sent 1.2.3.4
        self.assertEqual(ip, "203.0.113.7")

    def test_two_trusted_proxies(self):
        with mock.patch.object(settings, "trusted_proxy_hops", 2):
            ip = ratelimit.client_ip(self._req("1.2.3.4, 203.0.113.7, 10.1.1.1"))
        self.assertEqual(ip, "203.0.113.7")

    def test_no_proxy_uses_the_socket_address(self):
        with mock.patch.object(settings, "trusted_proxy_hops", 0):
            self.assertEqual(ratelimit.client_ip(self._req("1.2.3.4")), "10.0.0.9")
        with mock.patch.object(settings, "trusted_proxy_hops", 1):
            self.assertEqual(ratelimit.client_ip(self._req(None)), "10.0.0.9")


class TestJwtSecret(unittest.TestCase):
    def test_default_secret_is_never_used(self):
        s = Settings(jwt_secret_key=DEFAULT_SECRET)
        s.ensure_secure_jwt_secret()
        self.assertNotEqual(s.jwt_secret_key, DEFAULT_SECRET)
        self.assertGreaterEqual(len(s.jwt_secret_key), 40)
        self.assertTrue(s.jwt_secret_is_ephemeral)

    def test_empty_secret_is_replaced(self):
        s = Settings(jwt_secret_key="")
        s.ensure_secure_jwt_secret()
        self.assertTrue(s.jwt_secret_is_ephemeral)

    def test_a_configured_secret_is_kept(self):
        s = Settings(jwt_secret_key="a-real-long-random-secret-value-1234567890")
        s.ensure_secure_jwt_secret()
        self.assertEqual(s.jwt_secret_key, "a-real-long-random-secret-value-1234567890")
        self.assertFalse(s.jwt_secret_is_ephemeral)

    def test_the_running_app_does_not_use_the_default(self):
        self.assertNotEqual(settings.jwt_secret_key, DEFAULT_SECRET)

    def test_tokens_forged_with_the_old_public_default_are_rejected(self):
        from jose import jwt

        forged = jwt.encode({"sub": "1"}, DEFAULT_SECRET, algorithm="HS256")
        with self.assertRaises(ValueError):
            security.decode_access_token(forged)


@unittest.skipUnless(ISOLATED, "run on the isolated test database (backend/tests/conftest.py)")
class TestLoginRateLimits(unittest.TestCase):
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
        for lim in (
            ratelimit.FAILED_LOGIN_PER_IP,
            ratelimit.FAILED_LOGIN_PER_ACCOUNT_AND_IP,
            ratelimit.REGISTER_PER_IP,
            ratelimit.GOOGLE_PER_IP,
        ):
            lim.clear()
        hops = mock.patch.object(settings, "trusted_proxy_hops", 1)
        hops.start()
        self.addCleanup(hops.stop)

    def _login(self, email, password, ip):
        return self.client.post("/auth/login", json={"email": email, "password": password}, headers={"X-Forwarded-For": ip})

    def _register(self, email, ip):
        return self.client.post(
            "/auth/register",
            json={"name": "Test User", "email": email, "password": "correct-horse-1"},
            headers={"X-Forwarded-For": ip},
        )

    def test_repeated_wrong_passwords_get_blocked_even_for_the_right_password(self):
        self.assertEqual(self._register("victim1@example.com", "198.51.100.1").status_code, 201)
        codes = [self._login("victim1@example.com", "wrong", "198.51.100.2").status_code for _ in range(6)]
        self.assertEqual(set(codes), {401})
        self.assertEqual(self._login("victim1@example.com", "wrong", "198.51.100.2").status_code, 429)
        # the correct password from the same address is blocked too, on purpose
        self.assertEqual(self._login("victim1@example.com", "correct-horse-1", "198.51.100.2").status_code, 429)

    def test_an_attacker_cannot_lock_the_real_owner_out(self):
        self.assertEqual(self._register("victim2@example.com", "198.51.100.3").status_code, 201)
        for _ in range(7):
            self._login("victim2@example.com", "guess", "203.0.113.50")  # the attacker's address
        ok = self._login("victim2@example.com", "correct-horse-1", "198.51.100.4")  # the owner, elsewhere
        self.assertEqual(ok.status_code, 200, ok.text)

    def test_success_clears_the_failure_count(self):
        self.assertEqual(self._register("victim3@example.com", "198.51.100.5").status_code, 201)
        for _ in range(4):
            self._login("victim3@example.com", "oops", "198.51.100.6")
        self.assertEqual(self._login("victim3@example.com", "correct-horse-1", "198.51.100.6").status_code, 200)
        for _ in range(5):
            self.assertEqual(self._login("victim3@example.com", "oops", "198.51.100.6").status_code, 401)

    def test_spoofing_the_left_of_x_forwarded_for_does_not_dodge_the_limit(self):
        self.assertEqual(self._register("victim4@example.com", "198.51.100.7").status_code, 201)
        # the same real client (rightmost 192.0.2.99) sends a different fake left entry each time
        for i in range(6):
            r = self._login("victim4@example.com", "wrong", f"10.9.8.{i}, 192.0.2.99")
            self.assertEqual(r.status_code, 401)
        r = self._login("victim4@example.com", "wrong", "10.9.8.200, 192.0.2.99")
        self.assertEqual(r.status_code, 429)

    def test_registration_is_limited_per_address(self):
        statuses = [self._register(f"bulk{i}@example.com", "192.0.2.10").status_code for i in range(17)]
        self.assertEqual(statuses[:15], [201] * 15)
        self.assertEqual(statuses[15:], [429, 429])

    def test_admin_login_cannot_be_brute_forced(self):
        with mock.patch.object(settings, "admin_username", "boss"), mock.patch.object(settings, "admin_password", "Sup3r-secret"):
            h = {"X-Forwarded-For": "192.0.2.77"}
            codes = [
                self.client.post("/admin/login", json={"username": "boss", "password": f"guess{i}"}, headers=h).status_code
                for i in range(7)
            ]
            self.assertEqual(codes[:6], [401] * 6)
            self.assertEqual(codes[6], 429)
            # even the right password is refused while blocked
            good = self.client.post("/admin/login", json={"username": "boss", "password": "Sup3r-secret"}, headers=h)
            self.assertEqual(good.status_code, 429)
            # from another address the real admin can still sign in
            ok = self.client.post(
                "/admin/login",
                json={"username": "boss", "password": "Sup3r-secret"},
                headers={"X-Forwarded-For": "192.0.2.78"},
            )
            self.assertEqual(ok.status_code, 200)

    def test_google_sign_in_is_rejected_when_not_configured(self):
        with mock.patch.object(settings, "google_client_id", ""):
            r = self.client.post("/auth/google", json={"credential": "anything"}, headers={"X-Forwarded-For": "192.0.2.90"})
        self.assertEqual(r.status_code, 401)
        self.assertIn("not configured", r.text)


if __name__ == "__main__":
    unittest.main()

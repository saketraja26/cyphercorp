"""User-supplied database connections must not let a user read the app's own database, probe the
internal network, or inject SQL through table / column names."""
import os
import sqlite3
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from fastapi.testclient import TestClient  # noqa: E402

from app.auth import ratelimit  # noqa: E402
from app.config import settings  # noqa: E402
from app.connectors import safety  # noqa: E402
from app.connectors.relational import RelationalConnector  # noqa: E402
from app.database.database import engine  # noqa: E402
from app.main import app  # noqa: E402

ISOLATED = "cc_tests_" in str(engine.url)


def addr(ip):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return [(family, socket.SOCK_STREAM, 6, "", (ip, 5432))]


class TestValidateUrl(unittest.TestCase):
    def check(self, url, ip="93.184.216.34", allow_private=False):
        with mock.patch.object(safety.socket, "getaddrinfo", return_value=addr(ip)):
            safety.validate_external_db_url(url, allow_private=allow_private)

    def test_public_postgres_and_mysql_are_accepted(self):
        self.check("postgresql://u:p@db.example.com:5432/shop")
        self.check("postgresql+psycopg2://u:p@db.example.com/shop")
        self.check("mysql://u:p@db.example.com/shop")
        self.check("mysql+pymysql://u:p@db.example.com/shop")

    def test_sqlite_and_other_drivers_are_rejected(self):
        for url in ("sqlite:///cyphercorp.db", "sqlite:////etc/anything.db", "sqlite://", "mssql+pyodbc://u:p@h/db", "oracle://u:p@h/x"):
            with self.subTest(url), self.assertRaises(ValueError):
                self.check(url)

    def test_internal_addresses_are_rejected(self):
        for ip in ("127.0.0.1", "10.0.0.5", "172.16.4.4", "192.168.1.20", "169.254.169.254", "100.64.0.1", "0.0.0.0", "::1", "fe80::1%eth0", "fd00::1"):
            with self.subTest(ip), self.assertRaises(ValueError) as ctx:
                self.check("postgresql://u:p@internal.example.com/db", ip=ip)
            self.assertIn("private or internal", str(ctx.exception))

    def test_a_host_with_any_internal_address_is_rejected(self):
        infos = addr("93.184.216.34") + addr("10.0.0.5")  # DNS answers with one public and one private record
        with mock.patch.object(safety.socket, "getaddrinfo", return_value=infos), self.assertRaises(ValueError):
            safety.validate_external_db_url("postgresql://u:p@mixed.example.com/db")

    def test_private_hosts_can_be_allowed_explicitly_for_self_hosted_installs(self):
        self.check("postgresql://u:p@localhost/db", ip="127.0.0.1", allow_private=True)

    def test_unresolvable_host_and_garbage_are_rejected_with_friendly_messages(self):
        with mock.patch.object(safety.socket, "getaddrinfo", side_effect=socket.gaierror):
            with self.assertRaises(ValueError) as ctx:
                safety.validate_external_db_url("postgresql://u:p@nope.invalid/db")
        self.assertIn("could not find", str(ctx.exception).lower())
        for junk in ("", "not a url", "postgresql://", "://"):
            with self.subTest(junk), self.assertRaises(ValueError):
                safety.validate_external_db_url(junk)

    def test_dataset_file_names_cannot_escape_the_folder(self):
        for evil in ("../../etc/passwd", r"..\..\windows\win.ini", "/abs/path", "a/b\\c", "....//x", ""):
            with self.subTest(evil):
                name = safety.safe_dataset_filename(evil)
                for bad in ("/", "\\"):
                    self.assertNotIn(bad, name)
                self.assertFalse(name.startswith("."))
                self.assertTrue(name)
        self.assertEqual(safety.safe_dataset_filename("My Sales 2025"), "My_Sales_2025")


class TestRelationalConnectorInjection(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp(prefix="cc_conn_"))
        self.db = d / "ext.db"
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE users (id INTEGER, name TEXT)")
        con.execute("CREATE TABLE \"order items\" (id INTEGER, qty INTEGER)")
        con.executemany("INSERT INTO users VALUES (?, ?)", [(i, f"user{i}") for i in range(1, 6)])
        con.executemany('INSERT INTO "order items" VALUES (?, ?)', [(1, 10), (2, 20)])
        con.commit()
        con.close()
        self.conn = RelationalConnector({"db_url": f"sqlite:///{self.db.as_posix()}"})

    def tearDown(self):
        self.conn.close()

    def test_normal_and_awkwardly_named_tables_still_work(self):
        df, _ = self.conn.fetch_data("users")
        self.assertEqual(len(df), 5)
        df, _ = self.conn.fetch_data("order items")
        self.assertEqual(len(df), 2)

    def test_limit_is_applied(self):
        df, _ = self.conn.fetch_data("users", limit=2)
        self.assertEqual(len(df), 2)

    def test_table_name_injection_is_rejected(self):
        for evil in ("users; DROP TABLE users", "users UNION SELECT sql, 1 FROM sqlite_master", "users WHERE 1=1 --", "sqlite_master", "nope"):
            with self.subTest(evil), self.assertRaises(ValueError):
                self.conn.fetch_data(evil)
        df, _ = self.conn.fetch_data("users")  # still intact
        self.assertEqual(len(df), 5)

    def test_cursor_value_is_a_bound_parameter(self):
        conn = RelationalConnector({"db_url": f"sqlite:///{self.db.as_posix()}", "cursor_column": "id"})
        try:
            df, _ = conn.fetch_data("users", incremental_cursor="1' OR '1'='1")
            self.assertLess(len(df), 5)  # the injected OR 1=1 must not return everything
            df, _ = conn.fetch_data("users", incremental_cursor=3)
            self.assertEqual(sorted(df["id"].tolist()), [4, 5])
        finally:
            conn.close()

    def test_cursor_column_must_exist(self):
        conn = RelationalConnector({"db_url": f"sqlite:///{self.db.as_posix()}", "cursor_column": "id; DROP TABLE users"})
        try:
            with self.assertRaises(ValueError):
                conn.fetch_data("users", incremental_cursor=1)
        finally:
            conn.close()


@unittest.skipUnless(ISOLATED, "run on the isolated test database (backend/tests/conftest.py)")
class TestConnectorEndpoints(unittest.TestCase):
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
        for lim in (ratelimit.REGISTER_PER_IP, ratelimit.FAILED_LOGIN_PER_IP, ratelimit.FAILED_LOGIN_PER_ACCOUNT_AND_IP):
            lim.clear()
        n = len(os.listdir(os.environ["UPLOAD_DIR"])) if os.path.isdir(os.environ["UPLOAD_DIR"]) else 0
        res = self.client.post(
            "/auth/register",
            json={"name": "Conn Tester", "email": f"conn{os.urandom(4).hex()}{n}@example.com", "password": "correct-horse-1"},
        )
        self.assertEqual(res.status_code, 201, res.text)
        self.h = {"Authorization": f"Bearer {res.json()['access_token']}"}

    def test_pointing_the_connector_at_the_apps_own_database_is_refused(self):
        own_db = str(engine.url.database).replace("\\", "/")  # the real app database file
        url = f"sqlite:///{own_db}"
        res = self.client.post("/connectors/test", headers=self.h, json={"connector_type": "sqlite", "db_url": url})
        self.assertEqual(res.status_code, 400, res.text)
        self.assertNotIn("users", res.text)
        res = self.client.post(
            "/connectors/sync",
            headers=self.h,
            json={"connector_type": "sqlite", "db_url": url, "table_name": "users", "dataset_name": "stolen"},
        )
        self.assertEqual(res.status_code, 400, res.text)
        listed = self.client.get("/datasets", headers=self.h).json()
        self.assertEqual(listed, [])  # nothing was synced

    def test_internal_hosts_are_refused_over_http(self):
        for url in ("postgresql://u:p@localhost:5432/x", "postgresql://u:p@127.0.0.1/x", "mysql://u:p@169.254.169.254/x"):
            with self.subTest(url):
                res = self.client.post("/connectors/test", headers=self.h, json={"connector_type": "postgres", "db_url": url})
                self.assertEqual(res.status_code, 400, res.text)

    def test_guests_still_cannot_use_connectors(self):
        g = self.client.post("/auth/guest").json()["access_token"]
        res = self.client.post("/connectors/test", headers={"Authorization": f"Bearer {g}"}, json={"connector_type": "postgres", "db_url": "postgresql://u:p@db.example.com/x"})
        self.assertEqual(res.status_code, 403)


if __name__ == "__main__":
    unittest.main()

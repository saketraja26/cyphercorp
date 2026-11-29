"""The SQL sandbox must only ever read the caller's own dataset.

Regression tests for a real hole: a plain SELECT could call read_csv('/any/path'), read_text(...)
or glob(...) and read other users' uploads, secrets files and the server filesystem, even for an
anonymous guest. Both layers (the validator and the engine) must stop it on their own.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.datasets.query_engine import execute_sql_duckdb  # noqa: E402
from app.sql.sql_engine import execute_sql_query  # noqa: E402
from app.sql.sql_validator import validate_sql  # noqa: E402


class TestSqlSandbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = Path(tempfile.mkdtemp(prefix="cc_sandbox_"))
        cls.mine = d / "mine.csv"
        cls.mine.write_text("a,b\n1,2\n3,4\n")
        cls.secret = d / "someone_elses_private.csv"
        cls.secret.write_text("ssn,name\n123-45-6789,Alice Victim\n")
        cls.envfile = d / "fake.env"
        cls.envfile.write_text("JWT_SECRET_KEY=super-secret-value\n")
        s, e, g = cls.secret.as_posix(), cls.envfile.as_posix(), d.as_posix()
        cls.attacks = {
            "read_csv_auto": f"SELECT * FROM read_csv_auto('{s}')",
            "read_csv": f"SELECT * FROM read_csv('{s}')",
            "read_parquet": f"SELECT * FROM read_parquet('{s}')",
            "read_text": f"SELECT content FROM read_text('{e}')",
            "read_blob": f"SELECT * FROM read_blob('{e}')",
            "glob": f"SELECT * FROM glob('{g}/*')",
            "subquery": f"SELECT * FROM dataset WHERE a IN (SELECT ssn FROM read_csv_auto('{s}'))",
            "cte": f"WITH x AS (SELECT * FROM read_csv_auto('{s}')) SELECT * FROM x",
            "join": f"SELECT * FROM dataset d JOIN read_csv_auto('{s}') s ON 1=1",
            "file_literal": f"SELECT * FROM '{s}'",
            "info_schema": "SELECT * FROM information_schema.tables",
            "duckdb_tables": "SELECT * FROM duckdb_tables()",
            "other_table": "SELECT * FROM secrets",
            "schema_qualified": "SELECT * FROM main.dataset",
            "proc_environ": "SELECT content FROM read_text('/proc/self/environ')",
        }

    def test_validator_rejects_every_attack(self):
        for name, sql in self.attacks.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    validate_sql(sql)

    def test_full_pipeline_never_returns_foreign_data(self):
        for name, sql in self.attacks.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    execute_sql_query(str(self.mine), sql)

    def test_engine_alone_blocks_file_access_even_without_the_validator(self):
        for name in ("read_csv_auto", "read_text", "glob", "subquery", "file_literal"):
            with self.subTest(name):
                with self.assertRaises(ValueError) as ctx:
                    execute_sql_duckdb(str(self.mine), self.attacks[name])
                self.assertNotIn("Alice", str(ctx.exception))
                self.assertNotIn("super-secret", str(ctx.exception))

    def test_engine_settings_cannot_be_unlocked_from_sql(self):
        for sql in ("SET enable_external_access=true", "PRAGMA enable_external_access", "ATTACH 'x.db'", "COPY dataset TO 'out.csv'"):
            with self.subTest(sql):
                with self.assertRaises(ValueError):
                    execute_sql_query(str(self.mine), sql)

    def test_legitimate_queries_still_work(self):
        cases = {
            "SELECT * FROM dataset": 2,
            "SELECT a, SUM(b) AS t FROM dataset GROUP BY a ORDER BY t DESC": 2,
            "WITH t AS (SELECT * FROM dataset WHERE a > 1) SELECT COUNT(*) AS n FROM t": 1,
            "SELECT a FROM dataset WHERE b IN (SELECT b FROM dataset WHERE a = 1)": 1,
            "SELECT d.a FROM dataset AS d": 2,
            "SELECT * FROM DATASET": 2,
        }
        for sql, rows in cases.items():
            with self.subTest(sql):
                self.assertEqual(execute_sql_query(str(self.mine), sql)["row_count"], rows)

    def test_row_limit_is_still_enforced(self):
        self.assertIn("LIMIT 1000", validate_sql("SELECT * FROM dataset").upper())
        self.assertIn("LIMIT 1000", validate_sql("SELECT * FROM dataset LIMIT 999999").upper())


if __name__ == "__main__":
    unittest.main()

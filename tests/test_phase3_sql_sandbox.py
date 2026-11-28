import os
import sys
import unittest

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.sql.sql_validator import validate_sql


class TestPhase3SqlSandbox(unittest.TestCase):
    def test_sql_injection_payloads_blocked(self):
        malicious_payloads = [
            "SELECT * FROM dataset; DROP TABLE dataset;",
            "DROP TABLE dataset",
            "DELETE FROM dataset WHERE 1=1",
            "UPDATE dataset SET revenue = 0",
            "INSERT INTO dataset VALUES (1, 'hack')",
            "ALTER TABLE dataset DROP COLUMN revenue",
            "TRUNCATE TABLE dataset",
            "SELECT * FROM dataset; -- comment \n SELECT * FROM users;",
            "EXEC xp_cmdshell('dir')",
            "GRANT ALL ON dataset TO public",
            "VACUUM",
        ]

        for payload in malicious_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_sql(payload)

    def test_valid_queries_allowed_and_limit_injected(self):
        valid_queries = [
            ("SELECT category, SUM(revenue) FROM dataset GROUP BY category", "LIMIT 1000"),
            ("SELECT * FROM dataset WHERE revenue > 100", "LIMIT 1000"),
            ("SELECT * FROM dataset LIMIT 5", "LIMIT 5"),
        ]

        for query, expected_limit in valid_queries:
            with self.subTest(query=query):
                validated = validate_sql(query, default_limit=1000)
                self.assertIn(expected_limit, validated.upper())
                self.assertTrue(validated.upper().startswith("SELECT"))


if __name__ == "__main__":
    unittest.main()

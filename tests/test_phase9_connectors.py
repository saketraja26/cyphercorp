import os
import sys
import unittest
import tempfile
import sqlite3
import pandas as pd

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.connectors.relational import RelationalConnector
from app.connectors.stripe_connector import StripeConnector
from app.connectors.scheduler import ConnectorSyncScheduler


class TestPhase9Connectors(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_external.db")
        self.db_url = f"sqlite:///{self.db_path}"

        # Create dummy table in SQLite
        conn = sqlite3.connect(self.db_path)
        df = pd.DataFrame({"id": [1, 2, 3], "product": ["X", "Y", "Z"], "price": [10.0, 20.0, 30.0]})
        df.to_sql("orders", conn, index=False)
        conn.close()

        self.connector = None

    def tearDown(self):
        if hasattr(self, "connector") and self.connector:
            self.connector.close()
        self.temp_dir.cleanup()

    def test_relational_connector_fetch_schema_and_data(self):
        self.connector = RelationalConnector({"db_url": self.db_url})
        self.assertTrue(self.connector.test_connection())

        schema = self.connector.fetch_schema()
        self.assertTrue(len(schema) > 0)
        self.assertEqual(schema[0]["table_name"], "orders")

        df, next_cursor = self.connector.fetch_data("orders")
        self.assertEqual(len(df), 3)

    def test_stripe_saas_connector(self):
        stripe_conn = StripeConnector({"api_key": "sk_test_123456789"})
        self.assertTrue(stripe_conn.test_connection())

        schema = stripe_conn.fetch_schema()
        self.assertEqual(len(schema), 2)

        df, cursor = stripe_conn.fetch_data("charges")
        self.assertEqual(len(df), 3)
        self.assertEqual(cursor, "ch_3")

    def test_sync_scheduler(self):
        sched = ConnectorSyncScheduler()

        def dummy_sync():
            pass

        job_id = sched.schedule_connector_sync("test_conn_1", dummy_sync, interval_minutes=30)
        self.assertIn(job_id, sched.list_jobs())
        sched.cancel_sync(job_id)
        self.assertNotIn(job_id, sched.list_jobs())
        sched.shutdown()


if __name__ == "__main__":
    unittest.main()


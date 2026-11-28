import os
import sys
import unittest

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.semantics.service import resolve_metrics_for_query
from app.models.metric import Metric


class TestPhase7Semantics(unittest.TestCase):
    def test_static_metric_resolution(self):
        query = "Show me monthly revenue for North region"
        res = resolve_metrics_for_query(query)
        self.assertIn("SUM(order_total)", res)

    def test_custom_db_metric_resolution(self):
        custom_metric = Metric(
            id=1,
            name="net_profit",
            expression="SUM(revenue - cost)",
            synonyms="profit, net income, margin",
        )
        query = "What was our net income last quarter?"
        res = resolve_metrics_for_query(query, db_metrics=[custom_metric])
        self.assertIn("SUM(revenue - cost)", res)


if __name__ == "__main__":
    unittest.main()

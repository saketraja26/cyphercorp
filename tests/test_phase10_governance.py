import os
import sys
import unittest
import pandas as pd

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.datasets.data_ingestion import scan_pii_columns
from app.alerts.engine import evaluate_threshold_breach, fire_threshold_alert


class TestPhase10Governance(unittest.TestCase):
    def test_pii_detection_on_df(self):
        df = pd.DataFrame({
            "user_id": [1, 2, 3],
            "email_address": ["alice@example.com", "bob@domain.org", "charlie@company.co"],
            "ssn_col": ["123-45-6789", "987-65-4321", "000-11-2222"],
            "phone": ["555-123-4567", "555-987-6543", "555-000-1111"],
            "revenue": [100.0, 200.0, 300.0],
        })

        pii_result = scan_pii_columns(df)
        self.assertIn("email_address", pii_result)
        self.assertIn("EMAIL", pii_result["email_address"])
        self.assertIn("ssn_col", pii_result)
        self.assertIn("SSN", pii_result["ssn_col"])
        self.assertNotIn("revenue", pii_result)

    def test_alert_engine_breach_detection(self):
        # Test condition evaluation
        self.assertTrue(evaluate_threshold_breach(150.0, 100.0, ">"))
        self.assertFalse(evaluate_threshold_breach(50.0, 100.0, ">"))

        # Test alert firing
        res = fire_threshold_alert(
            rule_name="High Revenue Variance",
            metric_name="revenue",
            current_value=150.0,
            threshold=100.0,
            condition=">",
        )
        self.assertTrue(res["alert_fired"])
        self.assertIn("ALERT BREACH", res["message"])

    def test_alert_engine_slack_and_email_channels(self):
        from unittest.mock import patch

        with patch("app.alerts.engine.send_slack_webhook", return_value=True) as mock_slack:
            res = fire_threshold_alert(
                rule_name="High Latency Alert",
                metric_name="latency_ms",
                current_value=550.0,
                threshold=500.0,
                condition=">",
                channel="slack",
                webhook_url="https://hooks.slack.com/services/test/mock/123",
            )
            self.assertTrue(res["alert_fired"])
            self.assertTrue(res["delivery_status"]["slack"])
            mock_slack.assert_called_once()

        with patch("app.alerts.engine.send_email_alert", return_value=True) as mock_email:
            res_email = fire_threshold_alert(
                rule_name="CPU Spike",
                metric_name="cpu_percent",
                current_value=95.0,
                threshold=90.0,
                condition=">",
                channel="email",
                email_config={
                    "smtp_server": "smtp.mock.org",
                    "smtp_port": 587,
                    "sender_email": "alert@cyphercorp.com",
                    "sender_password": "pass",
                    "recipient_email": "admin@cyphercorp.com",
                },
            )
            self.assertTrue(res_email["alert_fired"])
            self.assertTrue(res_email["delivery_status"]["email"])
            mock_email.assert_called_once()


if __name__ == "__main__":
    unittest.main()


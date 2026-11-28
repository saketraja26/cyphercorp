import os
import sys
import unittest
import numpy as np
from sklearn.ensemble import RandomForestClassifier

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.ml.evaluator import compute_shap_explainability, compute_single_prediction_shap


class TestPhase5ShapExplainability(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.X = np.random.randn(100, 4)
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).astype(int)
        self.feature_names = ["feature_a", "feature_b", "feature_c", "feature_d"]

        self.model = RandomForestClassifier(n_estimators=20, random_state=42)
        self.model.fit(self.X, self.y)

    def test_global_shap_explainability(self):
        shap_res = compute_shap_explainability(self.model, self.X, self.feature_names)
        self.assertTrue(len(shap_res) > 0)
        self.assertIn("feature", shap_res[0])
        self.assertIn("importance", shap_res[0])
        self.assertIn("direction", shap_res[0])

    def test_single_prediction_shap(self):
        single_inst = self.X[0:1]
        shap_single = compute_single_prediction_shap(self.model, single_inst, self.feature_names, self.X)
        self.assertTrue(len(shap_single) > 0)
        self.assertIn("contribution", shap_single[0])
        self.assertIn("direction", shap_single[0])


if __name__ == "__main__":
    unittest.main()

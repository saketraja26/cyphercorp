import os
import sys
import unittest
import pandas as pd
import numpy as np

backend_path = os.path.abspath(os.path.join(os.path.join(os.path.dirname(__file__), "..", "backend")))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.ml.trainer import _get_candidate_models


class TestPhase4AutoMlUpgrade(unittest.TestCase):
    def test_candidate_models_roster(self):
        clf_models = _get_candidate_models("classification")
        reg_models = _get_candidate_models("regression")

        self.assertIn("XGBoost Classifier", clf_models)
        self.assertIn("LightGBM Classifier", clf_models)
        self.assertIn("HistGradient Boosting", clf_models)

        self.assertIn("XGBoost Regressor", reg_models)
        self.assertIn("LightGBM Regressor", reg_models)
        self.assertIn("HistGradient Boosting Regressor", reg_models)

    def test_xgboost_lightgbm_fit_predict(self):
        X = np.random.randn(100, 4)
        y = np.random.randint(0, 2, 100)

        clf_models = _get_candidate_models("classification")
        xgb_clf = clf_models["XGBoost Classifier"]
        lgb_clf = clf_models["LightGBM Classifier"]

        xgb_clf.fit(X, y)
        preds_xgb = xgb_clf.predict(X)
        self.assertEqual(len(preds_xgb), 100)

        lgb_clf.fit(X, y)
        preds_lgb = lgb_clf.predict(X)
        self.assertEqual(len(preds_lgb), 100)

    def test_smote_class_imbalance(self):
        from imblearn.over_sampling import SMOTE
        X = np.random.randn(50, 4)
        y = np.array([0] * 45 + [1] * 5)  # Imbalanced 90:10 ratio

        smote = SMOTE(k_neighbors=2, random_state=42)
        X_res, y_res = smote.fit_resample(X, y)

        self.assertEqual(sum(y_res == 0), sum(y_res == 1))
        self.assertEqual(len(y_res), 90)


if __name__ == "__main__":
    unittest.main()


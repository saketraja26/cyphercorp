"""The predict endpoint loads a model with joblib (pickle). It must only ever load a model this
server trained for the caller's OWN dataset, never a path chosen by the client."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.ml import router as ml_router  # noqa: E402


class TestResolveModelPath(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cc_models_"))
        self.outside = Path(tempfile.mkdtemp(prefix="cc_outside_"))
        self.patch = mock.patch.object(ml_router, "MODELS_DIR", self.tmp)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        for name in (
            "model_ds_1_churned_1000.joblib",
            "model_ds_1_churned_2000.joblib",
            "model_ds_2_revenue_1500.joblib",
            "model_ds_12_x_1.joblib",
            "ds_1_model.joblib",
        ):
            (self.tmp / name).write_bytes(b"not really a model")
        self.evil = self.outside / "evil.joblib"
        self.evil.write_bytes(b"pickle bomb would go here")

    def test_own_model_file_is_accepted(self):
        p = ml_router.resolve_model_path(1, "model_ds_1_churned_1000.joblib")
        self.assertEqual(p.name, "model_ds_1_churned_1000.joblib")

    def test_another_datasets_model_is_refused(self):
        # dataset 1 asks for dataset 2's model: ignored, falls back to dataset 1's own
        p = ml_router.resolve_model_path(1, "model_ds_2_revenue_1500.joblib")
        self.assertNotEqual(p.name, "model_ds_2_revenue_1500.joblib")
        self.assertTrue(p.name.startswith(("ds_1_", "model_ds_1_")))

    def test_prefix_collision_between_ids_is_refused(self):
        # dataset 1 must not be able to use dataset 12's file just because "1" prefixes "12"
        p = ml_router.resolve_model_path(1, "model_ds_12_x_1.joblib")
        self.assertNotEqual(p.name, "model_ds_12_x_1.joblib")

    def test_absolute_path_outside_models_dir_is_refused(self):
        for requested in (str(self.evil), self.evil.as_posix(), "/etc/passwd", r"C:\Windows\win.ini"):
            with self.subTest(requested):
                p = ml_router.resolve_model_path(1, requested)
                self.assertIsNotNone(p)
                self.assertEqual(p.parent.resolve(), self.tmp.resolve())
                self.assertNotEqual(p.name, "evil.joblib")

    def test_path_traversal_is_refused(self):
        for requested in ("../" + self.evil.name, r"..\..\evil.joblib", "model_ds_1_x/../../evil.joblib"):
            with self.subTest(requested):
                p = ml_router.resolve_model_path(1, requested)
                self.assertEqual(p.parent.resolve(), self.tmp.resolve())

    def test_picks_latest_own_model_when_nothing_requested(self):
        os.utime(self.tmp / "model_ds_1_churned_1000.joblib", (1, 1))
        os.utime(self.tmp / "ds_1_model.joblib", (1, 1))
        p = ml_router.resolve_model_path(1, None)
        self.assertEqual(p.name, "ds_1_model.joblib")  # the fixed-name model has priority

    def test_no_model_for_a_dataset_returns_none(self):
        self.assertIsNone(ml_router.resolve_model_path(999, "model_ds_1_churned_1000.joblib"))
        self.assertIsNone(ml_router.resolve_model_path(999, str(self.evil)))


if __name__ == "__main__":
    unittest.main()

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "zhu_distributions", Path(__file__).resolve().parents[1] / "18_zhu_pca_distributions.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class DistributionTests(unittest.TestCase):
    def test_gaussian_and_kde_predictions_and_outlier_flag(self):
        rng = np.random.default_rng(42)
        first = rng.normal([-3, 0], 0.3, size=(40, 2))
        second = rng.normal([3, 0], 0.3, size=(40, 2))
        points = np.vstack([first, second])
        labels = np.repeat(probe.LABELS, 40)
        distributions = probe.fit_distributions(points, labels)
        for model in probe.MODELS:
            scores, raw, uncertain = probe.predict_distributions(
                np.array([[-3, 0], [3, 0], [0, 100]]), distributions, model)
            self.assertEqual(raw[:2].tolist(), list(probe.LABELS))
            self.assertEqual(uncertain.tolist(), [False, False, True])
            self.assertTrue(np.isfinite(scores).all())

    def test_leave_one_out_and_density_normalization(self):
        ref = np.array([[0.0, 0.0], [1.0, 0.0]])
        actual = probe.kde_log_density(ref, ref, 1.0, leave_one_out=True)
        np.testing.assert_allclose(actual, -0.5 - np.log(2 * np.pi))
        with self.assertRaisesRegex(ValueError, "matching"):
            probe.kde_log_density(ref, ref[::-1], 1.0, leave_one_out=True)
        with self.assertRaisesRegex(ValueError, "positive"):
            probe.kde_log_density(ref, ref, 0)

    def test_report_counts_abstentions_separately(self):
        predictions = pd.DataFrame({
            "model": ["kde"] * 4, "donor": ["D4"] * 4,
            "condition": ["Stim8hr"] * 4,
            "raw_prediction": ["Stim8hr", "Stim48hr", "Stim8hr", "Stim48hr"],
            "uncertain": [False, False, True, True],
        })
        result = probe.evaluate(predictions).iloc[0]
        self.assertEqual(result["raw_correct"], 2)
        self.assertEqual(result["assigned"], 2)
        self.assertEqual(result["assigned_correct"], 1)
        self.assertEqual(result["other_time_predictions"], 1)
        self.assertEqual(result["uncertain"], 2)
        self.assertEqual(result["assigned_accuracy"], 0.5)

    def test_rejects_missing_class_and_invalid_covariance(self):
        with self.assertRaisesRegex(ValueError, "exactly the requested"):
            probe.fit_distributions(np.ones((5, 2)), np.repeat("Stim8hr", 5))
        with self.assertRaisesRegex(ValueError, "positive definite"):
            probe.gaussian_fit(np.ones((5, 2)))

    def test_multiclass_distribution_predictions(self):
        rng = np.random.default_rng(42)
        classes = ("6h", "24h", "48h")
        centers = [(-5, 0), (0, 0), (5, 0)]
        points = np.vstack([rng.normal(center, 0.3, size=(20, 2)) for center in centers])
        labels = np.repeat(classes, 20)
        fitted = probe.fit_distributions(points, labels, classes=classes)
        for model in probe.MODELS:
            scores, raw, flags = probe.predict_distributions(np.array(centers), fitted, model, classes=classes)
            self.assertEqual(scores.shape, (3, 3))
            self.assertEqual(raw.tolist(), list(classes))
            self.assertFalse(flags.any())


if __name__ == "__main__":
    unittest.main()

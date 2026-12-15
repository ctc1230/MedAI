import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "ptds_emt_pca", Path(__file__).resolve().parents[1] / "20_ptds_emt_pca.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ComparisonTests(unittest.TestCase):
    def test_pca_is_fit_only_on_training_features(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(30, 8))
        train = np.array([True] * 20 + [False] * 10)
        first, first_points = probe.fit_representation(values, train)
        changed = values.copy()
        changed[~train] += 1000
        second, second_points = probe.fit_representation(changed, train)
        np.testing.assert_allclose(first.mean_, second.mean_)
        np.testing.assert_allclose(first.components_, second.components_)
        np.testing.assert_allclose(first_points[train], second_points[train])
        self.assertFalse(np.allclose(first_points[~train], second_points[~train]))

    def test_group_outputs_and_multiclass_scores(self):
        rng = np.random.default_rng(4)
        labels = np.repeat(probe.PTDS_LABELS, 12)
        train = np.tile([True] * 8 + [False] * 4, 3)
        values = np.vstack([rng.normal([i * 5, 0, 0], 0.3, (12, 3)) for i in range(3)])
        meta = pd.DataFrame({"time_label": labels, "sample": np.arange(len(labels))})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "group"
            records, params = probe.run_group("PTDS", "test", meta, {"protein": values}, train,
                                              probe.PTDS_LABELS, path)
            probe.save_group(path, records, params, probe.PTDS_LABELS)
            predictions = pd.read_csv(path / "predictions.csv")
            self.assertEqual(len(predictions), 24)
            self.assertEqual(len(records), 6)
            for record in records:
                self.assertEqual(record["test_n"], 4)
                self.assertEqual(record["forced_correct"], 4)
                self.assertEqual(record["accepted_correct"] + record["accepted_wrong"]
                                 + record["uncertain"], 4)
            with np.load(path / "models.npz", allow_pickle=False) as data:
                self.assertEqual(data["protein_pca_components"].shape, (2, 3))
                self.assertTrue(np.isfinite(data["protein_class0_reference"]).all())
            self.assertTrue((path / "pca_distributions.png").is_file())
            coordinates_before = (path / "coordinates.csv").read_bytes()
            scores_before = (path / "scores.csv").read_bytes()
            probe.replot_group(path)
            self.assertEqual((path / "coordinates.csv").read_bytes(), coordinates_before)
            self.assertEqual((path / "scores.csv").read_bytes(), scores_before)

    def test_plot_bounds_include_points_and_kde_contours(self):
        rng = np.random.default_rng(42)
        classes = probe.PTDS_LABELS
        reference = np.vstack([rng.normal([i * 3, 0], 0.3, (20, 2)) for i in range(3)])
        scale, model = probe.make_reference(reference, np.repeat(classes, 20), classes)
        points = np.vstack([reference, [15, -10]])
        low, high = probe.plot_bounds(points, model, scale)
        self.assertTrue(np.all(points > low))
        self.assertTrue(np.all(points < high))
        x = np.linspace(low[0], high[0], 100)
        y = np.linspace(low[1], high[1], 100)
        boundary = np.concatenate([
            np.column_stack([x, np.full_like(x, low[1])]),
            np.column_stack([x, np.full_like(x, high[1])]),
            np.column_stack([np.full_like(y, low[0]), y]),
            np.column_stack([np.full_like(y, high[0]), y]),
        ])
        scores, _, _ = probe.distribution.predict_distributions(boundary / scale, model, "kde", classes=classes)
        for i, label in enumerate(classes):
            self.assertTrue(np.all(scores[:, i] < model[label]["kde_threshold"]))


if __name__ == "__main__":
    unittest.main()

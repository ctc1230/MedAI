import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location("other_pcs", Path(__file__).resolve().parents[1] / "21_other_pcs.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class OtherPcsTests(unittest.TestCase):
    def test_pca_and_associations_use_reference_only(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 8))
        train = np.arange(30) < 20
        meta = pd.DataFrame({"time_label": np.tile(["a", "b"], 15), "machine": np.tile(["x", "y"], 15)})
        first, points, rank = probe.pc_scores(x, train)
        x[~train] += 1000
        changed_meta = meta.copy()
        changed_meta.loc[~train, "time_label"] = "held-out-only"
        changed_meta.loc[~train, "machine"] = "held-out-only"
        second, changed, changed_rank = probe.pc_scores(x, train)
        self.assertEqual(rank, changed_rank)
        np.testing.assert_allclose(first.components_, second.components_)
        np.testing.assert_allclose(points[train], changed[train])
        self.assertEqual(probe.categorical_associations(points, meta, train),
                         probe.categorical_associations(changed, changed_meta, train))
        self.assertFalse(np.allclose(points[~train], changed[~train]))

    def test_fold_scores_and_rank_cap(self):
        rng = np.random.default_rng(4)
        train = np.tile([True] * 8 + [False] * 4, 2)
        labels = np.repeat(["a", "b"], 12)
        x = rng.normal(size=(24, 4))
        x[:, 0] += (labels == "b") * 7
        meta = pd.DataFrame({"time_label": labels})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fold"
            scores, _ = probe.run_fold("test", "fold", meta, {"x": x}, train, ("a", "b"), out)
            frame = pd.DataFrame(scores)
            self.assertEqual(set(frame.probe), {"pc_1", "pc_2", "pc_3", "pc_4", "first_2", "full"})
            self.assertEqual(len(frame), 12)
            self.assertEqual(frame.test_n.sum(), 48)
            self.assertTrue((out / "x_pairs.png").exists())
            self.assertTrue((out / "x_coordinates.csv").exists())

    def test_singular_training_rank_restricts_pcs(self):
        x = np.arange(20, dtype=float).reshape(-1, 1)
        values = np.column_stack([x, x * 2, np.ones_like(x)])
        _, points, rank = probe.pc_scores(values, np.arange(20) < 12)
        self.assertEqual(rank, 1)
        self.assertEqual(points.shape, (20, 1))

    def test_lower_variance_pc_can_predict_held_out_labels(self):
        labels = np.tile(np.repeat(["a", "b"], 20), 2)
        nuisance = np.tile(np.linspace(-10, 10, 20), 4)
        values = np.column_stack([nuisance, np.where(labels == "a", -1.0, 1.0)])
        train = np.arange(len(labels)) < 40
        meta = pd.DataFrame({"time_label": labels})
        with tempfile.TemporaryDirectory() as tmp:
            scores, _ = probe.run_fold("test", "fold", meta, {"x": values}, train,
                                       ("a", "b"), Path(tmp) / "fold")
        frame = pd.DataFrame(scores)
        self.assertAlmostEqual(frame.loc[frame.probe == "pc_1", "recall"].mean(), .5)
        self.assertAlmostEqual(frame.loc[frame.probe == "pc_2", "recall"].mean(), 1.)

    def test_report_summarizes_folds_without_missing_pc_scores(self):
        balanced = pd.DataFrame([
            {"dataset": "PTDS", "fold": fold, "representation": "cellnet", "probe": pc,
             "balanced_accuracy": accuracy}
            for fold, pc, accuracy in [
                ("A", "first_2", .4), ("B", "first_2", .6), ("A", "first_50", .8)]
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probe.write_report(root, balanced)
            report = (root / "report.md").read_text()
            self.assertIn("| PTDS | cellnet | 2 | 50.0% | — | — | — | 80.0% | — |", report)
            self.assertIn("| PTDS | cellnet | 1 | 80.0% | 80.0%–80.0% |", report)
            self.assertTrue((root / "pca_accuracy.png").exists())


if __name__ == "__main__":
    unittest.main()

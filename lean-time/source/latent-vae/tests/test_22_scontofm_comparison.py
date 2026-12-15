import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "comparison", Path(__file__).resolve().parents[1] / "22_scontofm_comparison.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ComparisonTest(unittest.TestCase):
    def test_strict_ids(self):
        meta = pd.DataFrame({"cell_id": ["a", "b"]})
        with self.assertRaisesRegex(ValueError, "do not match"):
            probe.check_alignment(meta, np.ones((2, 256)), ["b", "a"])

    def test_zhu_split_and_recall(self):
        meta = pd.DataFrame([{"cell_id": f"{d}-{c}-{i}", "donor": d, "condition": c,
                              "run": "R", "library_size": 100, "n_genes": 10}
                             for d in ("D1", "D2", "D3", "D4")
                             for c in probe.ZHU_CLASSES for i in range(4)])
        x = np.asarray([[0 if c == "Stim8hr" else 10] for c in meta.condition])
        tests, excluded = probe.splits("zhu", meta)
        scores, recalls, predictions = probe.evaluate_arrays(meta, {"scontofm": x}, tests)
        self.assertEqual(len(tests), 3)
        self.assertEqual(excluded, [])
        self.assertTrue((scores.balanced_accuracy == 1).all())
        self.assertEqual(len(recalls), 6)
        self.assertTrue((recalls.recall == 1).all())
        self.assertEqual(len(predictions), 24)
        probe.check_prediction_ids(meta, tests, predictions, ["scontofm"])
        predictions.loc[predictions.index[0], "cell_id"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "test cell IDs do not match"):
            probe.check_prediction_ids(meta, tests, predictions, ["scontofm"])

    def test_emt_excludes_only_missing_five_class_directions(self):
        meta = pd.DataFrame([{"group": "A", "inducer": "I", "condition": c, "experiment": e}
                             for e in ("experiment1", "experiment2") for c in probe.EMT_CLASSES
                             for _ in range(4)])
        tests, excluded = probe.splits("emt", meta)
        self.assertEqual((len(tests), len(excluded)), (2, 0))
        meta = meta[~(meta.experiment.eq("experiment1") & meta.condition.eq("7d"))]
        tests, excluded = probe.splits("emt", meta)
        self.assertEqual((len(tests), len(excluded)), (0, 2))

    def test_comparison_plot_handles_direction_labels(self):
        scores = pd.DataFrame([
            {"evaluation": "A_EGF_experiment1_to_experiment2", "features": "rna",
             "balanced_accuracy": .5},
            {"evaluation": "A_EGF_experiment1_to_experiment2", "features": "cellnet",
             "balanced_accuracy": .4},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "comparison.png"
            probe.plot_balanced_scores(scores, "emt", output)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "omicsfm_ptds", Path(__file__).resolve().parents[1] / "22_omicsfm_ptds_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeTest(unittest.TestCase):
    def metadata(self):
        return pd.DataFrame([
            {"cell_line": "A", "condition": split, "split": split, "time_h": time,
             "profile_row": i}
            for i, (split, time) in enumerate(
                (s, t) for s in ("train", "val", "test") for t in (6, 24, 48))
        ])

    def test_exact_folds_and_scores(self):
        meta = self.metadata()
        emb = np.zeros((len(meta), 256))
        emb[:, 0] = meta.time_h
        scores, predictions = probe.evaluate(meta, emb)
        self.assertEqual(len(scores), 2)
        self.assertTrue((scores.balanced_accuracy == 1).all())
        self.assertEqual(set(predictions.profile_row), set(meta.profile_row[meta.split != "train"]))

    def test_condition_leak_and_invalid_embeddings_rejected(self):
        meta = self.metadata()
        meta.loc[meta.split.eq("test"), "condition"] = "train"
        with self.assertRaisesRegex(ValueError, "overlap"):
            probe.check_splits(meta)
        with self.assertRaisesRegex(ValueError, "unaligned"):
            probe.evaluate(self.metadata(), np.zeros((9, 255)))

    def test_per_time_recall_from_confusion_matrix(self):
        scores = pd.DataFrame([{"cell_line": "A", "split": "test", "features": "omicsfm",
                                "balanced_accuracy": 2 / 3,
                                "confusion_rows_true": "[[2, 0, 0], [1, 1, 0], [0, 1, 1]]"}])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            probe.save_reports(scores, output)
            recall = pd.read_csv(output / "per_time_recall.csv")
            self.assertEqual(recall.time_h.tolist(), [6, 24, 48])
            self.assertEqual(recall.recall.tolist(), [1., .5, .5])
            self.assertTrue((output / "test_balanced_accuracy.png").exists())


if __name__ == "__main__":
    unittest.main()

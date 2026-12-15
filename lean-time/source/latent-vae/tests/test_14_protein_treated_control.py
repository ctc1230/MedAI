import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "comparison", Path(__file__).resolve().parents[1] / "14_protein_treated_control.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


class CompareTests(unittest.TestCase):
    def test_matched_medians_missing_and_unmatched_instrument(self):
        labels = pd.DataFrame({
            "cell_line": ["A"] * 7,
            "machine": ["D", "D", "D", "D", "D", "D", "W"],
            "time_h": [6, 6, 6, 6, 24, 24, 6],
            "treatment": ["untreated", "untreated", "drug", "drug", "untreated", "drug", "drug"],
            "group": ["untreated", "untreated", "treated", "treated", "untreated", "treated", "treated"],
        })
        matrix = np.array([[0, np.nan], [2, np.nan], [2, 1], [4, 2],
                           [5, 1], [1, np.nan], [50, 50]], dtype=float)
        result, matches = exp.compare(labels, matrix, np.array(["P", "Q"]))
        result = result.set_index("protein")
        self.assertEqual(len(matches), 2)
        self.assertEqual(result.loc["P", "n_comparisons"], 2)
        self.assertEqual(result.loc["P", "median_abs_log2_difference"], 3)
        self.assertEqual(result.loc["P", "median_signed_log2_difference"], -1)
        self.assertEqual(result.loc["Q", "n_comparisons"], 0)
        self.assertTrue(np.isnan(result.loc["Q", "median_abs_log2_difference"]))

    def test_first_duplicate_protein_is_used(self):
        self.assertEqual(exp.first_indices(["A", "B", "A"], ["A", "B"]).tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()

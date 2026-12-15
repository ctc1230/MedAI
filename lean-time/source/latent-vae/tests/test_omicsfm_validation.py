import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


path = Path(__file__).resolve().parents[1] / "06_omicsfm_validation.py"
spec = importlib.util.spec_from_file_location("omicsfm_validation", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PrepareProfilesTest(unittest.TestCase):
    def test_selects_treated_ptds_train_and_validation_and_restores_abundances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            X = np.array([[0, 1], [1, 0], [2, 2], [3, 3], [4, 4]], dtype=np.float32)
            mask = np.ones_like(X, dtype=bool)
            mask[1, 1] = False
            np.savez(root / "data.npz", X=X, mask=mask,
                     split=np.array(["train", "val", "test", "train", "mtptds"]))
            pd.DataFrame({
                "dataset": ["PTDS", "PTDS", "PTDS", "PTDS", "mtPTDS"],
                "time_h": [6, 24, 48, 6, 6],
                "treatment": ["drug", "drug", "drug", "untreated", "drug"],
            }).to_csv(root / "meta.csv", index=False)
            pd.DataFrame({"protein": ["P1_A", "P2_B"], "mean_log2": [2, 3],
                          "sd_log2": [2, 1]}).to_csv(root / "proteins.csv", index=False)
            profiles, labels, splits, rows = module.prepare_profiles(root)
            np.testing.assert_array_equal(rows, [0, 1])
            np.testing.assert_array_equal(labels, [0, 1])
            np.testing.assert_array_equal(splits, ["train", "val"])
            np.testing.assert_allclose(profiles.X, [[4, 16], [16, 0]])
            self.assertEqual(list(profiles.var_names), ["P1", "P2"])

    def test_duplicate_accessions_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "data.npz", X=np.ones((1, 2)), mask=np.ones((1, 2)),
                     split=np.array(["train"]))
            pd.DataFrame({"dataset": ["PTDS"], "time_h": [6],
                          "treatment": ["drug"]}).to_csv(root / "meta.csv", index=False)
            pd.DataFrame({"protein": ["P1_A", "P1_B"], "mean_log2": [1, 1],
                          "sd_log2": [1, 1]}).to_csv(root / "proteins.csv", index=False)
            with self.assertRaisesRegex(ValueError, "same UniProt accession"):
                module.prepare_profiles(root)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


path = Path(__file__).resolve().parents[1] / "13_raw_intensity_trajectories.py"
spec = importlib.util.spec_from_file_location("raw_intensity", path)
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


class RawIntensityTests(unittest.TestCase):
    def test_raw_log2_controls_and_matched_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pm = pd.DataFrame({
                "Sample_ID": ["p1", "p2", "p3", "p4"],
                "Cell_Line": ["A"] * 4, "Machine": ["D"] * 4,
                "Pert_ID1": ["no", "drug", "no", "drug"],
                "Pert_Does1": ["", "1", "", "1"], "Pert_ID2": [""] * 4,
                "Pert_Does2": [""] * 4, "Pert_Time": ["6", "6", "24", "24"],
                "Drug_Type": ["single", "single", "combo", "single"], "BioRep": ["1"] * 4,
            })
            mm = pd.DataFrame({
                "Sample_ID": ["m", "m", "b"], "Cell_line": ["A"] * 3,
                "MS Machine": ["D"] * 3, "Drug_ID": ["DMSO", "DMSO", "blk"],
                "Anchor_ID": [""] * 3, "Anchor_dose": [""] * 3,
                "Library_ID": [""] * 3, "Library_dose": [""] * 3,
                "Pert_time(hrs)": ["0", "0", "2"],
                "Sample_type(Pool/Techrep/Biorep)": ["", "techrep", ""],
            })
            pm.to_csv(root / "ptds_meta.csv", index=False)
            mm.to_csv(root / "mtptds_meta.csv", index=False)
            keys = np.array(["P_GENE", "Q_OTHER"])
            np.savez(root / "ptds_matrix.npz", sample_ids=pm.Sample_ID.to_numpy(dtype=str), protein_keys=keys,
                     X=np.array([[4, 1], [8, 1], [16, 1], [np.nan, 1]]))
            np.savez(root / "mtptds_matrix.npz", sample_ids=mm.Sample_ID.to_numpy(dtype=str), protein_keys=keys,
                     X=np.array([[2, 1], [8, 1], [4, 1]]))
            samples, proteins = exp.load_data(root, ["GENE"], "single", 1)
            self.assertEqual(list(proteins), ["P_GENE"])
            self.assertEqual(samples.loc[samples.dataset == "PTDS", "sample_id"].tolist(),
                             ["p1", "p2", "p4"])
            self.assertEqual(samples.loc[samples.sample_id == "p2", "P_GENE"].item(), 3)
            self.assertTrue(np.isnan(samples.loc[samples.sample_id == "p4", "P_GENE"].item()))
            long, summary = exp.summarize(samples, proteins)
            dmso = summary[(summary.dataset == "mtPTDS") & (summary.group == "dmso")].iloc[0]
            self.assertEqual(dmso["n"], 2)
            self.assertEqual(dmso["median"], 2)
            self.assertEqual(len(long), 5)

    def test_missing_protein_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            exp.protein_indices(np.array(["P_GENE"]), ["NOT_FOUND"])


if __name__ == "__main__":
    unittest.main()

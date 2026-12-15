import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "cross_group_pca", Path(__file__).resolve().parents[1] / "20_cross_group_pca.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class CrossGroupTests(unittest.TestCase):
    def test_fold_plan_pools_other_complete_groups_only(self):
        labels = probe.base.PTDS_LABELS
        rows = [{"treatment": treatment, "cell_line": line, "time_label": label}
                for treatment in ("drugA", "drugB")
                for line in ("L1", "L2", "L3")
                for label in labels for _ in range(4)]
        meta = pd.DataFrame(rows)
        meta = meta.loc[~(meta.treatment.eq("drugA") & meta.cell_line.eq("L3")
                          & meta.time_label.eq("48"))]
        plans, exclusions = probe.fold_plan(meta, "treatment", "cell_line", "time_label", labels)
        self.assertEqual(len(plans), 5)
        self.assertEqual(len(exclusions), 1)
        self.assertEqual(exclusions[0]["holdout"], "L3")
        for plan in plans:
            train = meta.loc[plan["train_indices"]]
            test = meta.loc[plan["test_indices"]]
            self.assertTrue(train.treatment.eq(plan["fixed"]).all())
            self.assertTrue(test.treatment.eq(plan["fixed"]).all())
            self.assertFalse(train.cell_line.eq(plan["holdout"]).any())
            self.assertTrue(test.cell_line.eq(plan["holdout"]).all())
            self.assertEqual(set(train.cell_line), set(plan["reference_groups"]))
            self.assertTrue(set(plan["train_indices"]).isdisjoint(plan["test_indices"]))
            if plan["fixed"] == "drugA":
                self.assertNotIn("L3", plan["reference_groups"])

    def test_small_reference_is_recorded(self):
        rows = [{"inducer": "EGF", "group": line, "time_label": label}
                for line in ("L1", "L2") for label in probe.base.EMT_LABELS for _ in range(3)]
        plans, exclusions = probe.fold_plan(pd.DataFrame(rows), "inducer", "group",
                                             "time_label", probe.base.EMT_LABELS)
        self.assertEqual(plans, [])
        self.assertEqual(len(exclusions), 2)
        self.assertTrue(all(entry["reason"].startswith("fewer than four") for entry in exclusions))

    def test_run_fold_writes_pooled_reference_and_heldout_data(self):
        rng = np.random.default_rng(42)
        labels = probe.base.PTDS_LABELS
        rows = [{"treatment": "drug", "cell_line": line, "time_label": label}
                for line in ("L1", "L2", "L3") for label in labels for _ in range(6)]
        meta = pd.DataFrame(rows)
        x = rng.normal(size=(len(meta), 6))
        emb = rng.normal(size=(len(meta), 8))
        mask = np.ones_like(x, dtype=bool)
        plans, _ = probe.fold_plan(meta, "treatment", "cell_line", "time_label", labels)
        plan = next(item for item in plans if item["holdout"] == "L3")
        with tempfile.TemporaryDirectory() as tmp:
            records, fold = probe.run_fold(Path(tmp), "ptds_same_treatment", plan, meta, emb, x, labels, mask)
            self.assertEqual(len(records), 12)
            path = Path(tmp) / fold["directory"]
            out = pd.read_csv(path / "coordinates.csv", dtype={"time_label": str})
            self.assertEqual(set(out.loc[out.role.eq("reference"), "cell_line"]), {"L1", "L2"})
            self.assertEqual(set(out.loc[out.role.eq("test"), "cell_line"]), {"L3"})
            self.assertTrue((path / "pca_distributions.png").exists())


if __name__ == "__main__":
    unittest.main()

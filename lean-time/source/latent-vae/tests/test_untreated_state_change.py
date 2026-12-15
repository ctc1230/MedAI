import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


path = Path(__file__).resolve().parents[1] / "09_untreated_state_change.py"
spec = importlib.util.spec_from_file_location("untreated_state_change", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class UntreatedStateChangeTests(unittest.TestCase):
    def test_matched_instrument_effect_removed_and_shared_drift_recovered(self):
        rows, values = [], []
        for line in ("A", "B", "C", "D"):
            for machine, offset in (("D", 10), ("WAE", -5)):
                for time in (6, 24, 48):
                    for _ in range(2):
                        rows.append({"cell_line": line, "machine": machine,
                                     "control_batch": "single", "time_h": time})
                        values.append([offset, offset + (time - 6) / 18])
        lines, changes, noise_var, blocks = module.matched_changes(pd.DataFrame(rows), np.array(values, float))
        self.assertEqual(len(lines), 4)
        self.assertEqual(noise_var.shape, changes.shape)
        np.testing.assert_allclose(noise_var, 0)  # identical replicates: no replicate scatter
        np.testing.assert_allclose(changes[:, :, 0], 0)
        np.testing.assert_allclose(changes[:, :, 1], np.tile([1, 24 / 18, 42 / 18], (4, 1)).T)
        self.assertTrue((blocks["matched_blocks"] == 2).all())
        summary = module.summarize_changes(changes, np.array(["no_change", "drift"]), 100, 0)
        drift = summary[(summary.protein == "drift") & (summary.early_h == 6) & (summary.late_h == 24)].iloc[0]
        self.assertEqual(drift["n_cell_lines"], 4)
        np.testing.assert_allclose([drift["mean_change_z"], drift["line_bootstrap_low"],
                                    drift["line_bootstrap_high"]], [1, 1, 1])

    def test_unmatched_machine_and_sparse_proteins_are_not_compared(self):
        meta = pd.DataFrame([
            {"cell_line": "A", "machine": "D", "control_batch": "single", "time_h": 6},
            {"cell_line": "A", "machine": "D", "control_batch": "single", "time_h": 6},
            {"cell_line": "A", "machine": "WAE", "control_batch": "single", "time_h": 24},
            {"cell_line": "A", "machine": "WAE", "control_batch": "single", "time_h": 24},
            {"cell_line": "B", "machine": "D", "control_batch": "single", "time_h": 6},
            {"cell_line": "B", "machine": "D", "control_batch": "single", "time_h": 6},
            {"cell_line": "B", "machine": "D", "control_batch": "single", "time_h": 24},
            {"cell_line": "B", "machine": "D", "control_batch": "single", "time_h": 24},
        ])
        X = np.array([[0, 0], [0, np.nan], [100, 5], [100, 5],
                      [0, 0], [0, np.nan], [2, 5], [2, 5]], float)
        lines, changes, _, blocks = module.matched_changes(meta, X)
        self.assertEqual(lines, ["A", "B"])
        self.assertTrue(np.isnan(changes[0, 0]).all())
        self.assertEqual(changes[0, 1, 0], 2)
        self.assertTrue(np.isnan(changes[0, 1, 1]))
        self.assertEqual(blocks[(blocks.cell_line == "A") & (blocks.early_h == 6)].iloc[0]["matched_blocks"], 0)

    def test_noisy_time_changes_with_uneven_instrument_composition(self):
        rng = np.random.default_rng(42)
        rows, values = [], []
        for line in range(12):
            for machine, offset, counts in (("D", 5, (8, 3, 5)), ("WAE", -5, (3, 8, 5))):
                for time, n in zip((6, 24, 48), counts):
                    for _ in range(n):
                        rows.append({"cell_line": str(line), "machine": machine,
                                     "control_batch": "single", "time_h": time})
                        values.append([offset + rng.normal(0, 0.04),
                                       offset + (time - 6) / 42 + rng.normal(0, 0.04)])
        _, changes, _, _ = module.matched_changes(pd.DataFrame(rows), np.array(values))
        mean = np.nanmean(changes, axis=1)
        np.testing.assert_allclose(mean[:, 0], [0, 0, 0], atol=0.02)
        np.testing.assert_allclose(mean[:, 1], [18 / 42, 24 / 42, 1], atol=0.02)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "zhu_pca", Path(__file__).resolve().parents[1] / "17_zhu_cellnet_pca.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ZhuPCATests(unittest.TestCase):
    def test_pca_is_fit_on_d3_without_using_d4_or_labels(self):
        rng = np.random.default_rng(42)
        embeddings = rng.normal(size=(40, 6))
        meta = pd.DataFrame({"donor": sum(([donor] * 10 for donor in probe.ALL_DONORS), []),
                             "condition": ["Stim8hr", "Stim48hr"] * 20})
        first, points = probe.fit_pca(embeddings, meta)
        changed = embeddings.copy()
        changed[10:] += 1000
        meta["condition"] = meta.condition.iloc[::-1].to_numpy()
        second, changed_points = probe.fit_pca(changed, meta)
        np.testing.assert_allclose(first.mean_, embeddings[:10].mean(axis=0))
        np.testing.assert_allclose(first.components_, second.components_)
        np.testing.assert_allclose(points[:10], changed_points[:10])
        self.assertFalse(np.allclose(points[10:], changed_points[10:]))

    def test_load_checks_frozen_source_and_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [{"cell_id": f"{donor}_{condition}_{i}", "donor": donor,
                     "condition": condition,
                     "run": "CD4i_R1" if donor in ("D1", "D2") and condition == "Stim8hr" else probe.RUN,
                     "lane": f"{donor}_{condition}"}
                    for donor in probe.ALL_DONORS for condition in probe.CONDITIONS
                    for i in range(probe.CELLS_PER_GROUP)]
            meta = pd.DataFrame(rows)
            meta.to_csv(path / "sample_metadata.csv", index=False)
            values = np.ones((len(meta), 768), dtype=np.float32)
            np.savez_compressed(path / "embeddings.npz", embeddings=values,
                                cell_ids=meta.cell_id.to_numpy(dtype=str))
            summary = {"dataset": "zhu", "model": "CellNet",
                       "encoder_frozen": True, "checkpoint_loaded_strictly": True}
            (path / "summary.json").write_text(json.dumps(summary))
            embeddings, selected, _ = probe.load_embeddings(path)
            self.assertEqual(embeddings.shape, (400, 768))
            self.assertEqual(len(selected), 400)
            all_embeddings, all_selected, _ = probe.load_embeddings(path, include_d1_d2=True)
            self.assertEqual(all_embeddings.shape, (800, 768))
            self.assertEqual(all_selected.groupby(["donor", "condition"]).size().tolist(), [100] * 8)
            np.savez_compressed(path / "embeddings.npz", embeddings=values,
                                cell_ids=meta.cell_id.iloc[::-1].to_numpy(dtype=str))
            with self.assertRaisesRegex(ValueError, "do not match"):
                probe.load_embeddings(path)
            np.savez_compressed(path / "embeddings.npz", embeddings=values,
                                cell_ids=meta.cell_id.to_numpy(dtype=str))
            meta.loc[0, "run"] = "CD4i_R1"
            meta.to_csv(path / "sample_metadata.csv", index=False)
            with self.assertRaisesRegex(ValueError, "sequencing run CD4i_R2"):
                probe.load_embeddings(path)
            meta.loc[0, "run"] = probe.RUN
            d1_8h = meta.donor.eq("D1") & meta.condition.eq("Stim8hr")
            meta.loc[d1_8h, "run"] = probe.RUN
            meta.to_csv(path / "sample_metadata.csv", index=False)
            with self.assertRaisesRegex(ValueError, "sequencing run CD4i_R1"):
                probe.load_embeddings(path, include_d1_d2=True)
            summary["encoder_frozen"] = False
            (path / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "frozen"):
                probe.load_embeddings(path)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


spec = importlib.util.spec_from_file_location(
    "rna_cellnet_pca", Path(__file__).resolve().parents[1] / "19_zhu_rna_cellnet_pca.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class RNAComparisonTests(unittest.TestCase):
    def test_pca_and_distribution_reference_ignore_held_out_cells(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(28, 8))
        train = np.array([True] * 20 + [False] * 8)
        labels = np.repeat(probe.LABELS, 10)
        pca, points = probe.fit_rna_pca(values, train)
        scale, model = probe.fit_reference(points[train], labels)
        changed = values.copy()
        changed[~train] += 1000
        other_pca, other_points = probe.fit_rna_pca(changed, train)
        other_scale, other_model = probe.fit_reference(other_points[train], labels)
        np.testing.assert_allclose(pca.components_, other_pca.components_)
        np.testing.assert_allclose(points[train], other_points[train])
        self.assertEqual(scale, other_scale)
        for label in probe.LABELS:
            np.testing.assert_allclose(model[label]["mean"], other_model[label]["mean"])
            self.assertEqual(model[label]["bandwidth"], other_model[label]["bandwidth"])
        self.assertFalse(np.allclose(points[~train], other_points[~train]))

    def test_selected_counts_match_cell_order_and_gene_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obs = pd.DataFrame({
                "guide_type": ["non-targeting"] * 3, "low_quality": [False] * 3,
                "lane_id": ["lane"] * 3,
            }, index=["a", "b", "c"])
            ad.AnnData(sparse.csr_matrix([[1, 2], [3, 0], [4, 5]], dtype=np.float32),
                       obs=obs, var=pd.DataFrame(index=["g1", "g2"])).write_h5ad(
                           root / "D3_Stim8hr.assigned_guide.h5ad")
            ad.AnnData(sparse.csr_matrix([[7, 6], [0, 8]], dtype=np.float32),
                       obs=obs.iloc[:2].set_axis(["d", "e"]), var=pd.DataFrame(index=["g2", "g1"])).write_h5ad(
                           root / "D4_Stim48hr.assigned_guide.h5ad")
            meta = pd.DataFrame({
                "donor": ["D4", "D3", "D3"], "condition": ["Stim48hr", "Stim8hr", "Stim8hr"],
                "cell_id": ["d", "c", "a"], "lane": ["lane"] * 3,
                "library_size": [13, 9, 3], "n_genes": [2, 2, 2],
            })
            counts, genes, hashes = probe.load_selected_counts(root, meta)
            self.assertEqual(genes.tolist(), ["g1", "g2"])
            np.testing.assert_array_equal(counts.toarray(), [[6, 7], [4, 5], [1, 2]])
            self.assertEqual(len(hashes), 2)
            meta.loc[0, "library_size"] = 99
            with self.assertRaisesRegex(ValueError, "library sizes differ"):
                probe.load_selected_counts(root, meta)


if __name__ == "__main__":
    unittest.main()

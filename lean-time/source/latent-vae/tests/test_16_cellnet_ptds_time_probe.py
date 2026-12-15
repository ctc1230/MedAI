import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location(
    "ptds_probe", Path(__file__).resolve().parents[1] / "16_cellnet_ptds_time_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class PTDSProbeTests(unittest.TestCase):
    def test_mapping_excludes_ambiguous_duplicate_and_unknown_genes(self):
        class Converter:
            id_to_pixel = {1: 10, 2: 20}

            def resolve_gene_ids(self, genes):
                return np.array([{"E1": 1, "E2": 2, "E3": 3}.get(g, 0) for g in genes])

        with tempfile.TemporaryDirectory() as tmp:
            gtf = Path(tmp) / "genes.gtf"
            gtf.write_text(
                '1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E1"; gene_name "A";\n'
                '1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E2"; gene_name "B";\n'
                '1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E3"; gene_name "C";\n'
                '1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E4"; gene_name "D";\n'
                '1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E5"; gene_name "D";\n')
            proteins = pd.DataFrame({"protein": ["P1_A", "P2_B", "P3_B", "P4_C", "P5_D", "P6_X"]})
            result = probe.map_proteins(proteins, gtf, Converter())
        self.assertEqual(result.status.tolist(), [
            "mapped", "duplicate_gene", "duplicate_gene", "not_in_cellnet_layout",
            "unmapped_or_ambiguous_symbol", "unmapped_or_ambiguous_symbol"])
        self.assertEqual(result.loc[0, "ensembl"], "E1")

    def test_protein_normalization_uses_all_observed_features_and_masks(self):
        proteins = pd.DataFrame({"mean_log2": [0.0, 0.0, 0.0], "sd_log2": [1.0, 1.0, 1.0]})
        x = np.array([[0, 1, 99], [10, 11, 99]], dtype=float)
        mask = np.array([[True, True, False], [True, True, False]])
        values = probe.relative_log_intensities(x, mask, proteins)
        np.testing.assert_allclose(np.expm1(values[0]), [10000 / 3, 20000 / 3, 0], rtol=1e-6)
        np.testing.assert_allclose(values[0], values[1], rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "no measured"):
            probe.relative_log_intensities(x, np.zeros_like(mask), proteins)

    def test_embedding_passes_per_profile_masks_and_freezes_encoder(self):
        class Converter:
            def __init__(self):
                self.masks = []

            def transform(self, values, genes, **kwargs):
                self.masks.append(kwargs["measured"])
                self.assert_scale = kwargs["input_scale"]
                return {"x": probe.torch.tensor(values)}

        class Encoder:
            def eval(self):
                return self

            def requires_grad_(self, enabled):
                self.enabled = enabled
                return self

            def __call__(self, x):
                return x

        converter, encoder = Converter(), Encoder()
        mask = np.array([[True, False], [False, True]])
        result = probe.extract_embeddings(encoder, converter, np.ones((2, 2)), mask, ["E1", "E2"], 2, "cpu")
        np.testing.assert_array_equal(converter.masks[0], mask)
        self.assertEqual(converter.assert_scale, "log1p")
        self.assertFalse(encoder.enabled)
        self.assertEqual(result.shape, (2, 2))

    def test_splits_are_within_line_and_reject_leakage_or_missing_classes(self):
        rows = []
        for line in ("A", "B"):
            for split in probe.SPLITS:
                for time in probe.TIMES:
                    rows.append({"cell_line": line, "condition": f"{line}|{split}",
                                 "split": split, "time_h": time})
        meta = pd.DataFrame(rows)
        splits = list(probe.split_by_line(meta))
        self.assertEqual(len(splits), 2)
        for line, masks in splits:
            for mask in masks.values():
                self.assertEqual(set(meta.loc[mask, "cell_line"]), {line})
                self.assertEqual(set(meta.loc[mask, "time_h"]), set(probe.TIMES))
        leaking = meta.copy()
        leaking.loc[(leaking.cell_line == "A") & (leaking.split == "test"), "condition"] = "A|train"
        with self.assertRaisesRegex(ValueError, "overlap"):
            list(probe.split_by_line(leaking))
        with self.assertRaisesRegex(ValueError, "missing"):
            list(probe.split_by_line(meta.drop(index=0)))

    def test_imputation_uses_training_profiles_only(self):
        values = np.array([[1., 4.], [3., 7.], [100., 0.]])
        mask = np.array([[True, True], [True, False], [True, False]])
        features = probe.protein_features(values, mask, np.array([True, True, False]))
        np.testing.assert_allclose(features[2], [100, 4, 1, 0])

    def test_evaluation_keeps_multiple_lines_and_predictions_aligned(self):
        rows = []
        for line in ("A", "B"):
            for split in probe.SPLITS:
                for time in probe.TIMES:
                    rows.append({"profile_row": len(rows), "cell_line": line, "condition": f"{line}|{split}",
                                 "split": split, "time_h": time, "machine": "M"})
        meta = pd.DataFrame(rows)
        values = np.column_stack([meta.time_h.to_numpy(), meta.time_h.to_numpy() ** 2])
        mask = np.ones_like(values, dtype=bool)
        scores, predictions = probe.evaluate(meta, values, values, mask, values, mask)
        self.assertEqual(len(scores), 20)
        self.assertEqual(len(predictions), 60)
        original = meta.set_index("profile_row")
        for _, row in predictions.iterrows():
            self.assertEqual(row.cell_line, original.loc[row.profile_row, "cell_line"])
            self.assertEqual(row.time_h, original.loc[row.profile_row, "time_h"])
            self.assertNotEqual(row.split, "train")


if __name__ == "__main__":
    unittest.main()

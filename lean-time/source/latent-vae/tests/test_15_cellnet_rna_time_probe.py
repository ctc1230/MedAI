import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

spec = importlib.util.spec_from_file_location(
    "rna_probe", Path(__file__).resolve().parents[1] / "15_cellnet_rna_time_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class RNAProbeTests(unittest.TestCase):
    def test_alignment_filtering_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for donor in probe.DONORS:
                for condition in probe.CONDITIONS:
                    reverse = condition == "Stim48hr"
                    genes = ["A", "B"] if not reverse else ["B", "A"]
                    matrix = [[1, 3], [2, 6], [99, 99], [99, 99]]
                    if reverse:
                        matrix = [row[::-1] for row in matrix]
                    obs = pd.DataFrame({
                        "guide_type": ["non-targeting", "non-targeting", "targeting", "non-targeting"],
                        "low_quality": [False, False, False, True],
                        "lane_id": ["CD4i_R2L01"] * 4,
                    }, index=[f"{donor}_{condition}_{i}" for i in range(4)])
                    ad.AnnData(sparse.csr_matrix(matrix), obs=obs,
                               var=pd.DataFrame(index=genes)).write_h5ad(
                                   root / f"{donor}_{condition}.assigned_guide.h5ad")
            counts, genes, meta = probe.load_subset(root, 2, 0)
            self.assertEqual(list(genes), ["A", "B"])
            self.assertEqual(counts.shape, (24, 2))
            self.assertEqual(set(meta.run), {"CD4i_R2"})
            np.testing.assert_array_equal(counts[4:6].toarray(), [[1, 3], [2, 6]])
            np.testing.assert_allclose(np.expm1(probe.normalized_counts(counts)[0].toarray()),
                                       [[2500, 7500]], rtol=1e-6)

    def test_missing_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                probe.verify_checkpoint(Path(tmp))

    def test_same_donor_splits_are_stratified_disjoint_and_reproducible(self):
        meta = pd.DataFrame([
            {"donor": donor, "condition": condition, "cell_id": f"{donor}_{condition}_{i}"}
            for donor in probe.DONORS for condition in probe.CONDITIONS for i in range(100)
        ])
        tests, assignment = probe.zhu_same_donor_splits(meta, 0)
        self.assertEqual(len(tests), 8)
        _, again = probe.zhu_same_donor_splits(meta, 0)
        _, different = probe.zhu_same_donor_splits(meta, 1)
        np.testing.assert_array_equal(assignment, again)
        self.assertFalse(np.array_equal(assignment, different))
        meta["same_donor_split"] = assignment
        sizes = meta.groupby(["donor", "condition", "same_donor_split"]).size()
        for donor in probe.DONORS:
            for condition in probe.CONDITIONS:
                self.assertEqual([sizes[donor, condition, s] for s in ("train", "validation", "test")],
                                 [70, 20, 10])
        for name, train, test, classes in tests:
            donor = name.split("_")[2]
            self.assertFalse(np.any(train & test))
            self.assertEqual(set(meta.loc[train, "donor"]), {donor})
            self.assertEqual(set(meta.loc[test, "donor"]), {donor})
            self.assertEqual(set(meta.loc[train, "condition"]), set(classes))
            self.assertEqual(set(meta.loc[test, "condition"]), set(classes))
            self.assertEqual(int(train.sum()), 210)
            self.assertEqual(int(test.sum()), 60 if name.endswith("validation") else 30)

    def test_same_donor_split_rejects_nonrepresentable_sizes(self):
        meta = pd.DataFrame([
            {"donor": donor, "condition": condition}
            for donor in probe.DONORS for condition in probe.CONDITIONS for _ in range(9)
        ])
        with self.assertRaisesRegex(ValueError, "multiple of 10"):
            probe.zhu_same_donor_splits(meta, 0)

    def test_emt_maps_symbols_and_keeps_withdrawal_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gtf = root / "genes.gtf"
            gtf.write_text('1\ttest\tgene\t1\t2\t.\t+\t.\tgene_id "ENSG1"; gene_name "A";\n'
                           '1\ttest\tgene\t3\t4\t.\t+\t.\tgene_id "ENSG2"; gene_name "B";\n')
            for line in ("A549", "MCF7"):
                ids = [f"{line}_{i}" for i in range(4)]
                meta = pd.DataFrame({"CellLine": line, "Treatment": "EGF",
                                     "Time": ["0d", "0d", "8h_rm", "8h_rm"],
                                     "Doublet": "Singlet", "Mix": "Mix1"}, index=ids)
                prefix = root / f"GSE147405_{line}_EGF_TimeCourse"
                meta.to_csv(str(prefix) + "_metadata.csv.gz")
                values = [[1, 2, 3, 4], [4, 3, 2, 1]] if line == "A549" else [[4, 3, 2, 1]]
                names = ["A", "B"] if line == "A549" else ["B"]
                pd.DataFrame(values, index=names, columns=ids[::-1]).to_csv(
                    str(prefix) + "_UMI_matrix.csv.gz")
            with patch.object(probe, "EMT_LINES", ("A549", "MCF7")), \
                 patch.object(probe, "EMT_INDUCERS", ("EGF",)), \
                 patch.object(probe, "EMT_TIMES", ("0d", "8h_rm")):
                counts, genes, meta, panels, symbols = probe.load_emt(root, 2, 0, gtf)
            self.assertEqual(list(genes), ["ENSG1", "ENSG2"])
            self.assertEqual(list(symbols), ["A", "B"])
            np.testing.assert_array_equal(counts[0].toarray(), [[4, 1]])
            np.testing.assert_array_equal(counts[4].toarray(), [[0, 1]])
            np.testing.assert_array_equal(panels["GSE147405_MCF7_EGF_TimeCourse"], [False, True])
            splits = probe.grouped_splits(meta, stratify_inducer=True)
            self.assertEqual(len(splits), 2)
            self.assertEqual(set(splits[0][3]), {"0d", "8h_rm"})
            self.assertEqual(set(meta.loc[splits[0][2], "group"]), {"A549"})
            scores, preds = probe.evaluate({"cellnet": counts}, meta, splits)
            self.assertEqual(len(scores), 2)
            self.assertEqual(len(preds), 8)

    def test_encoder_receives_panel_masks(self):
        class Converter:
            last_report = {"mapped_genes": 2}

            def __init__(self):
                self.masks = []

            def transform(self, counts, genes, **kwargs):
                self.masks.append(kwargs["measured"])
                return {"x": probe.torch.tensor(counts.toarray())}

        class Encoder:
            def eval(self):
                return self

            def requires_grad_(self, enabled):
                self.enabled = enabled
                return self

            def __call__(self, x):
                return x

        converter, encoder = Converter(), Encoder()
        meta = pd.DataFrame({"panel": ["a", "b"]})
        counts = sparse.csr_matrix([[1, 0], [0, 1]])
        probe.extract_embeddings(encoder, converter, counts, ["E1", "E2"], 2, "cpu", meta,
                                 {"a": np.array([True, False]), "b": np.array([False, True])})
        np.testing.assert_array_equal(converter.masks[0], [[True, False], [False, True]])
        self.assertFalse(encoder.enabled)

    def test_within_line_replicate_splits_report_missing_classes(self):
        rows = []
        for line in ("A549", "MCF7"):
            for experiment, mix in (("experiment1", "Mix1"), ("experiment2", "Mix3a")):
                for label in ("0d", "8h", "1d"):
                    if line == "MCF7" and experiment == "experiment1" and label == "1d":
                        continue
                    rows.append({"group": line, "inducer": "EGF", "experiment": experiment,
                                 "condition": label, "run": mix, "cell_id": f"{line}_{experiment}_{label}"})
        meta = pd.DataFrame(rows)
        with patch.object(probe, "EMT_TIMES", ("0d", "8h", "1d")):
            splits, coverage, excluded = probe.emt_within_line_splits(meta)
        self.assertEqual(len(splits), 2)
        self.assertEqual(len(excluded), 2)
        self.assertEqual(coverage[1]["classes"], ["0d", "8h"])
        self.assertEqual(coverage[1]["missing_by_experiment"]["experiment1"], ["1d"])
        self.assertEqual(excluded[0]["missing_train_classes"], ["1d"])
        self.assertEqual(excluded[1]["missing_test_classes"], ["1d"])
        for name, train, test, classes in splits:
            train_meta, test_meta = meta.loc[train], meta.loc[test]
            self.assertEqual(train_meta.group.nunique(), 1)
            self.assertEqual(set(train_meta.group), set(test_meta.group))
            self.assertTrue(set(train_meta.experiment).isdisjoint(test_meta.experiment))
            self.assertEqual(set(train_meta.condition), set(classes))
            self.assertEqual(set(test_meta.condition), set(classes))
            self.assertIn("A549", name)

        with patch.object(probe, "EMT_TIMES", ("0d", "8h", "1d")):
            with self.assertRaisesRegex(ValueError, "No line"):
                probe.emt_within_line_splits(meta.loc[meta.group.eq("MCF7")])

    def test_within_line_sampling_preserves_independent_experiments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gtf = root / "genes.gtf"
            gtf.write_text('1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E1"; gene_name "A";\n')
            ids = [f"cell{i}" for i in range(12)]
            meta = pd.DataFrame({"CellLine": "A549", "Treatment": "EGF",
                                 "Time": ["0d"] * 6 + ["8h"] * 6,
                                 "Doublet": "Singlet",
                                 "Mix": ["Mix1", "Mix1", "Mix1", "Mix3a", "Mix3b", "Mix4a"] * 2}, index=ids)
            prefix = root / "GSE147405_A549_EGF_TimeCourse"
            meta.to_csv(str(prefix) + "_metadata.csv.gz")
            pd.DataFrame([[1] * 12], index=["A"], columns=ids).to_csv(str(prefix) + "_UMI_matrix.csv.gz")
            with patch.object(probe, "EMT_LINES", ("A549",)), \
                 patch.object(probe, "EMT_INDUCERS", ("EGF",)), \
                 patch.object(probe, "EMT_TIMES", ("0d", "8h")):
                _, _, selected, _, _ = probe.load_emt(root, 4, 0, gtf, within_line=True)
            sizes = selected.groupby(["condition", "experiment"]).size()
            self.assertEqual(sizes.to_list(), [2, 2, 2, 2])
            self.assertEqual(set(selected.loc[selected.run.isin(["Mix3a", "Mix3b"]), "experiment"]), {"experiment2"})

    def test_generic_h5ad_grouped_split_and_counts_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.h5ad"
            obs = pd.DataFrame({"donor": ["a", "a", "b", "b"], "time": ["0", "1", "0", "1"]},
                               index=["c1", "c2", "c3", "c4"])
            ad.AnnData(sparse.csr_matrix([[1, 0], [0, 1], [1, 1], [1, 2]]),
                       obs=obs, var=pd.DataFrame(index=["ENSG1", "ENSG2"])).write_h5ad(path)
            counts, genes, meta = probe.load_h5ad(path, "time", "donor", None, "X", 2, 0, None)
            self.assertEqual(counts.shape, (4, 2))
            self.assertEqual(list(genes), ["ENSG1", "ENSG2"])
            splits = probe.grouped_splits(meta)
            self.assertEqual(len(splits), 2)
            scores, preds = probe.evaluate({"technical": None}, meta, splits)
            self.assertEqual(len(scores), 2)
            self.assertEqual(len(preds), 4)
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                probe.validate_counts([[-1, 2]], ["a", "b"], pd.DataFrame({"cell_id": ["c"]}))

    def test_ambiguous_gtf_symbols_are_not_guessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            gtf = Path(tmp) / "genes.gtf"
            gtf.write_text('1\tt\tgene\t1\t2\t.\t+\t.\tgene_id "E1"; gene_name "A";\n'
                           '1\tt\tgene\t3\t4\t.\t+\t.\tgene_id "E2"; gene_name "A";\n')
            self.assertEqual(list(probe.gene_ids_from_gtf(["A", "missing"], gtf)),
                             ["UNMAPPED_SYMBOL__A", "UNMAPPED_SYMBOL__missing"])


if __name__ == "__main__":
    unittest.main()

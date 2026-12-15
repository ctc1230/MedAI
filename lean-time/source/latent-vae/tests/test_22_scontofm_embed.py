import importlib.util
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse

from scOntoFM.preprocessing import libsize_normalize_csr
from scOntoFM.tokenization import tokenize_adata


spec = importlib.util.spec_from_file_location(
    "embedding", Path(__file__).resolve().parents[1] / "22_scontofm_embed.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class EmbeddingTest(unittest.TestCase):
    def test_tokens_match_official_functions(self):
        genes = np.array(["g1", "g2", "unmapped"])
        counts = sparse.csr_matrix([[2., 4., 3.], [1., 0., 8.]])
        medians = {"g1": 1., "g2": 2.}
        vocab = {"<cls>": 2, "<eos>": 3, "g1": 4, "g2": 5}
        actual, median_n, vocab_n = probe.tokens_for_counts(counts, genes, medians, vocab)
        data = ad.AnnData(libsize_normalize_csr(counts.astype(np.float32), 10000))
        data.var_names = genes
        expected = tokenize_adata(data, ["g1", "g2"], medians, vocab, 2000)
        self.assertEqual(actual, expected)
        self.assertEqual((median_n, vocab_n), (2, 2))

    def test_zero_and_no_known_genes_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            probe.tokens_for_counts(sparse.csr_matrix((1, 1)), ["x"], {}, {})
        with self.assertRaisesRegex(ValueError, "No genes"):
            probe.tokens_for_counts(sparse.csr_matrix([[1.]]), ["x"], {}, {})


if __name__ == "__main__":
    unittest.main()

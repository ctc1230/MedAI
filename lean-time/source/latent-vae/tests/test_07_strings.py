import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


path = Path(__file__).resolve().parents[1] / "07_variance_partition.py"
spec = importlib.util.spec_from_file_location("variance_partition", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class VariancePartitionStringsTest(unittest.TestCase):
    def test_build_blocks_handles_pandas_object_string_columns(self):
        meta = pd.DataFrame({"machine": ["D", "D", "WAE"], "cell_line": ["A", "A", "B"],
                             "treatment": ["drug", "drug", "control"]})
        blocks = module.build_blocks(meta, np.array([0, 1, 2]))
        self.assertEqual(blocks["time_x_cell_line"].shape, (3, 2))
        self.assertEqual(blocks["time_x_drug"].shape, (3, 2))


if __name__ == "__main__":
    unittest.main()

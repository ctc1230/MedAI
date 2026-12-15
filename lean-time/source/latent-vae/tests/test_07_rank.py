"""Rank-deficient design check for 07. Usage: python tests/test_07_rank.py 07_variance_partition.py
3 observations, intercept + two identical indicator columns (3 columns, rank 2): the true residual SS is 0.5."""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("vp", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
Y = np.array([[0.], [0.], [1.]]); B = np.array([[1.], [0.], [0.]])
blocks = {"a": B, "b": B.copy()}
sh = m.seq_shares_multi(Y, blocks, ["a", "b"]); tss = ((Y - Y.mean()) ** 2).sum()
rss = float(sh["residual"][0] * tss); ch = m.chance_shares(blocks, ["a", "b"], np.ones(3, bool))
print("residual SS", rss, "(expected 0.5); chance shares", ch, "(expected b = 0)")
print("PASS" if abs(rss - 0.5) < 1e-9 and ch["b"] == 0 else "FAIL")

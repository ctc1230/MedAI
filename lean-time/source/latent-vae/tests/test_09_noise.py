"""Simulated-data checks for the descriptive noise estimate in 09_untreated_state_change.py.

Run:  python tests/test_09_noise.py      (or: pytest tests/test_09_noise.py)

Data are simulated in the step-1 layout (z units): untreated controls per cell line x instrument x
control batch x time (6/24/48 h), protein-specific noise SDs, uneven group sizes and random missing
values, so observed counts differ by protein. Three scenarios:
  null         no true change, independent samples      -> noise estimate should match observed change
  known change true per-line change of known RMS         -> excess should recover that RMS
  dependent    shared group-level offset (plate/run-like) -> estimate is too small; shows the caveat
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s09", HERE.parent / "09_untreated_state_change.py")
s09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s09)

TIMES = (6, 24, 48)


def simulate(seed, n_lines=18, n_prot=1500, true_rms=0.0, group_offset_sd=0.0, missing=0.3):
    """Return meta, X, per-protein noise SD and the true change per (pair, line, protein)."""
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.3, 1.2, n_prot)                 # protein-specific replicate SD
    rows, data = [], []
    truth = np.zeros((len(s09.PAIRS), n_lines, n_prot))
    for li in range(n_lines):
        line = f"L{li:02d}"
        # true trajectory: level at each time; RMS of the 6->48 change equals true_rms
        step = rng.normal(0, true_rms / np.sqrt(2), (2, n_prot)) if true_rms else np.zeros((2, n_prot))
        level = {6: np.zeros(n_prot), 24: step[0], 48: step[0] + step[1]}
        for j, (e, l) in enumerate(s09.PAIRS):
            truth[j, li] = level[l] - level[e]
        machines = ["WAE", "D"] if li % 3 == 0 else ["WAE"]  # some lines have two matched blocks
        for m in machines:
            base = rng.normal(0, 1, n_prot)                   # block baseline (cancels in differences)
            for t in TIMES:
                n = int(rng.integers(2, 7))
                offset = rng.normal(0, group_offset_sd, n_prot) if group_offset_sd else 0.0
                for _ in range(n):
                    x = base + level[t] + offset + rng.normal(0, 1, n_prot) * sigma
                    x[rng.random(n_prot) < missing] = np.nan
                    data.append(x)
                    rows.append({"cell_line": line, "machine": m, "control_batch": "single", "time_h": t})
    return pd.DataFrame(rows), np.array(data), sigma, truth


def run(meta, X, n_boot=200):
    lines, changes, noise_var, blocks = s09.matched_changes(meta, X)
    proteins = np.array([f"P{i}" for i in range(X.shape[1])])
    per_protein = s09.summarize_changes(changes, proteins, n_boot, 0, noise_var=noise_var)
    line_results = s09.line_summary(lines, changes, noise_var, blocks)
    overview = s09.comparison_overview(per_protein, line_results)
    return changes, noise_var, line_results, overview


def test_group_stats_exact():
    v = np.array([[1.0, 2.0, np.nan],
                  [3.0, np.nan, 5.0],
                  [5.0, 4.0, np.nan]])
    means, sem2 = s09.group_stats(v, min_observed=2)
    # column 0: mean 3, var 4 (ddof 1), n 3 -> sem2 4/3; column 1: mean 3, var 2, n 2 -> 1; column 2: n 1 -> NaN
    assert np.allclose(means[:2], [3.0, 3.0]) and np.isnan(means[2])
    assert np.allclose(sem2[:2], [4 / 3, 1.0]) and np.isnan(sem2[2])


def test_noise_matches_truth_per_protein():
    """Estimated noise variance is unbiased for the true sampling variance of each change."""
    meta, X, sigma, _ = simulate(seed=1)
    _, noise_var, _, _ = run(meta, X)
    # exact sampling variance given the realised observed counts
    lines = sorted(meta["cell_line"].unique())
    obs = np.isfinite(X)
    exact = np.full_like(noise_var, np.nan)
    for i, line in enumerate(lines):
        for j, (e, l) in enumerate(s09.PAIRS):
            per_block = []
            for m in meta.loc[meta.cell_line == line, "machine"].unique():
                ne = obs[(meta.cell_line == line) & (meta.machine == m) & (meta.time_h == e)].sum(0)
                nl = obs[(meta.cell_line == line) & (meta.machine == m) & (meta.time_h == l)].sum(0)
                v = np.where((ne >= 2) & (nl >= 2), sigma ** 2 * (1 / np.maximum(ne, 1) + 1 / np.maximum(nl, 1)),
                             np.nan)
                per_block.append(v)
            pb = np.stack(per_block)
            k = np.isfinite(pb).sum(0)
            exact[j, i] = np.where(k > 0, np.nansum(pb, 0) / np.maximum(k, 1) ** 2, np.nan)
    ok = np.isfinite(noise_var) & np.isfinite(exact)
    ratio = noise_var[ok].mean() / exact[ok].mean()
    print(f"  per-protein: mean estimated / exact noise variance = {ratio:.3f} over {ok.sum()} values")
    assert abs(ratio - 1) < 0.03


def test_null_scenario():
    meta, X, _, _ = simulate(seed=2)
    _, _, lr, ov = run(meta, X)
    ratio = (lr.rms_change_z / lr.noise_rms_z).median()
    print(f"  null: median line RMS {lr.rms_change_z.median():.3f}, noise {lr.noise_rms_z.median():.3f}, "
          f"ratio {ratio:.3f}, median excess {lr.excess_rms_z.median():.3f}")
    print(f"  null: across-line mean RMS {ov[2]['rms_of_mean_change_z']:.3f}, "
          f"noise {ov[2]['noise_rms_of_mean_change_z']:.3f}")
    assert 0.95 < ratio < 1.05
    for o in ov:
        assert abs(o["rms_of_mean_change_z"] / o["noise_rms_of_mean_change_z"] - 1) < 0.05


def test_known_change_recovered():
    true_rms = 0.4
    meta, X, _, truth = simulate(seed=3, true_rms=true_rms)
    _, _, lr, _ = run(meta, X)
    for j, (e, l) in enumerate(s09.PAIRS):
        sub = lr[(lr.early_h == e) & (lr.late_h == l)]
        # realised true RMS of the changes, per line, over all proteins
        target = np.sqrt((truth[j] ** 2).mean(axis=1)).mean()
        got = sub.excess_rms_z.mean()
        print(f"  known change {e}->{l} h: realised true RMS {target:.3f}, mean excess {got:.3f}, "
              f"observed {sub.rms_change_z.mean():.3f}, noise {sub.noise_rms_z.mean():.3f}")
        assert abs(got - target) < 0.04


def test_dependence_breaks_estimate():
    """A shared offset per group (plate/run-like) is invisible to within-group variance."""
    meta, X, _, _ = simulate(seed=4, group_offset_sd=0.3)
    _, _, lr, _ = run(meta, X)
    ratio = (lr.rms_change_z / lr.noise_rms_z).median()
    print(f"  dependent: median observed/noise ratio {ratio:.3f} although there is no true change; "
          f"median excess {lr.excess_rms_z.median():.3f}")
    # no true change, yet a clearly nonzero "excess" appears: the estimate misses shared offsets
    assert ratio > 1.1 and lr.excess_rms_z.median() > 0.25


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("All checks passed.")

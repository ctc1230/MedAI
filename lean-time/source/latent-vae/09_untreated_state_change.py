"""Describe untreated PTDS changes using individual, instrument-matched samples.

Descriptive noise estimate (added): for every protein, the replicate variance within each
line x instrument x control batch x time group, divided by that protein's observed count in the group,
gives the squared standard error of the group mean. These are propagated through the matched late - early
differences and the averages over blocks and over lines, assuming samples are independent. The result is
the change expected from replicate scatter alone, reported next to each observed change. Unknown sample
dependence (shared plates, runs, technical replicates) can make this estimate too small or too large.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


TIMES = (6, 24, 48)
PAIRS = ((6, 24), (24, 48), (6, 48))
BLOCK = ["cell_line", "machine", "control_batch"]


def load_controls(converted, work):
    """Reconstruct step-1 normalized individual controls and verify their averaged profiles."""
    spec = importlib.util.spec_from_file_location("prepare", Path(__file__).with_name("01_prepare.py"))
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)

    raw_meta = pd.read_csv(converted / "ptds_meta.csv", dtype=str).fillna("")
    if raw_meta["Sample_ID"].duplicated().any():
        raise ValueError("PTDS metadata contains duplicate Sample_IDs")
    raw_meta = raw_meta.set_index("Sample_ID")
    with np.load(converted / "ptds_matrix.npz", allow_pickle=False) as pz:
        ids = pz["sample_ids"].astype(str)
        keys = pz["protein_keys"].astype(str)
        if len(set(ids)) != len(ids):
            raise ValueError("PTDS matrix contains duplicate Sample_IDs")
        keep = np.isin(ids, raw_meta.index)
        meta = raw_meta.loc[ids[keep]].reset_index()
        matrix = pz["X"][keep]
    with np.load(converted / "mtptds_matrix.npz", allow_pickle=False) as mz:
        shared = np.intersect1d(keys, mz["protein_keys"].astype(str))
    first = {}
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    matrix = matrix[:, [first[key] for key in shared]]
    good = np.isfinite(matrix).sum(axis=1) >= 200
    matrix, meta = matrix[good], meta.loc[good].reset_index(drop=True)

    prepared = pd.read_csv(work / "meta.csv", keep_default_na=False)
    prepared = prepared[prepared["dataset"] == "PTDS"].copy()
    prepared["time_h"] = pd.to_numeric(prepared["time_h"], errors="raise")
    split = prepared.groupby("condition")["split"].nunique()
    if (split != 1).any():
        raise ValueError("Prepared conditions have inconsistent splits")
    split_of = prepared.drop_duplicates("condition").set_index("condition")["split"]
    is_control = meta["Pert_ID1"].str.lower().eq("no")
    batch = np.where(meta["Drug_Type"].str.lower().eq("combo"), "combo", "single")
    control_batches = set(prepared.loc[prepared["treatment"] == "untreated", "control_batch"])
    if not control_batches or not control_batches <= {"single", "combo"}:
        raise ValueError("Prepared control batches are missing or invalid")
    keep = ~is_control | np.isin(batch, list(control_batches))
    matrix, meta = matrix[keep], meta.loc[keep].reset_index(drop=True)
    is_control, batch = is_control[keep].to_numpy(), batch[keep]
    treatment = (meta["Pert_ID1"] + "@" + meta["Pert_Does1"]
                 + np.where(meta["Pert_ID2"] != "", "+" + meta["Pert_ID2"] + "@" + meta["Pert_Does2"], ""))
    condition = meta["Cell_Line"] + "|" + np.where(is_control, "untreated", treatment)
    splits = condition.map(split_of)
    if splits.isna().any():
        raise ValueError("Some retained raw conditions are absent from prepared metadata")

    log = np.log2(np.where(matrix > 0, matrix, np.nan))
    train = splits.to_numpy() == "train"
    if not train.any():
        raise ValueError("No PTDS training samples found")
    observed = np.isfinite(log[train]).mean(axis=0)
    anchors = np.flatnonzero(observed >= 0.9)
    if len(anchors) < 20:
        anchors = np.argsort(-observed)[:100]
    ref = np.nanmedian(log[train][:, anchors], axis=0)
    if not np.isfinite(ref).all() or not np.isfinite(log[is_control][:, anchors]).any(axis=1).all():
        raise ValueError("Control centering anchors are missing")

    proteins = pd.read_csv(work / "proteins.csv")
    if proteins["protein"].duplicated().any():
        raise ValueError("Prepared protein keys are not unique")
    idx = pd.Index(shared).get_indexer(proteins["protein"])
    if (idx < 0).any() or (proteins["sd_log2"] <= 0).any():
        raise ValueError("Prepared proteins or scaling are invalid")
    centered = prepare.center(log[is_control], anchors, ref)
    X = (centered[:, idx] - proteins["mean_log2"].to_numpy()) / proteins["sd_log2"].to_numpy()
    controls = meta.loc[is_control].copy().reset_index(drop=True)
    controls["cell_line"] = controls["Cell_Line"]
    controls["machine"] = controls["Machine"]
    controls["control_batch"] = batch[is_control]
    controls["time_h"] = pd.to_numeric(controls["Pert_Time"], errors="raise")

    expected = prepared[prepared["treatment"] == "untreated"].copy()
    columns = BLOCK + ["time_h"]
    if expected.duplicated(columns).any():
        raise ValueError("Prepared control groups are not unique")
    expected["data_row"] = expected.index
    expected = expected.set_index(columns, drop=False)
    with np.load(work / "data.npz", allow_pickle=False) as data:
        prepared_X = data["X"]
        groups_seen = set()
        for key, group in controls.groupby(columns, sort=True):
            if key not in expected.index:
                raise ValueError(f"Raw control group not found in prepared data: {key}")
            row = expected.loc[key]
            if len(group) != int(row["n_samples"]):
                raise ValueError(f"Sample count mismatch for control group: {key}")
            values = X[group.index.to_numpy()]
            count = np.isfinite(values).sum(axis=0)
            avg = np.divide(np.nansum(values, axis=0), count, out=np.full(X.shape[1], np.nan), where=count > 0)
            if not np.allclose(avg, prepared_X[int(row["data_row"])],
                               rtol=1e-5, atol=1e-5, equal_nan=True):
                raise ValueError(f"Normalized control profile does not match prepared data: {key}")
            groups_seen.add(key)
    if groups_seen != set(expected.index):
        raise ValueError("Some prepared control groups have no matching raw controls")
    return controls, X, proteins["protein"].to_numpy()


def group_stats(values, min_observed=2):
    """Per-protein mean and squared standard error of the mean (replicate variance / observed count).

    Both are NaN where a protein has fewer than min_observed observations in the group. The squared
    standard error is also NaN where fewer than 2 observations exist (no replicate variance)."""
    p = values.shape[1]
    counts = np.isfinite(values).sum(axis=0)
    means = np.divide(np.nansum(values, axis=0), counts, out=np.full(p, np.nan), where=counts > 0)
    ss = np.nansum((values - means) ** 2, axis=0)
    var = np.divide(ss, counts - 1, out=np.full(p, np.nan), where=counts >= 2)
    sem2 = np.divide(var, counts, out=np.full(p, np.nan), where=counts >= 2)
    low = counts < min_observed
    means[low] = np.nan
    sem2[low] = np.nan
    return means, sem2


def _average_with_noise(diffs, noise):
    """Average differences over the first axis, ignoring NaN; propagate independent noise variances.

    Noise of the average is sum(noise_k) / n^2 over the finite differences. If any finite difference
    lacks a noise estimate, the noise for that protein is NaN rather than silently understated."""
    ok = np.isfinite(diffs)
    n = ok.sum(axis=0)
    p = diffs.shape[1]
    mean = np.divide(np.where(ok, diffs, 0).sum(axis=0), n, out=np.full(p, np.nan), where=n > 0)
    missing = (ok & ~np.isfinite(noise)).any(axis=0)
    var = np.divide(np.where(ok, noise, 0).sum(axis=0), n.astype(float) ** 2, out=np.full(p, np.nan), where=n > 0)
    var[missing] = np.nan
    return mean, var, n


def matched_changes(meta, X, min_observed=2):
    """Compare time means within each line/instrument/batch, then average blocks per line.

    Returns lines, changes and noise_var (both shaped pairs x lines x proteins), and block counts.
    noise_var is the variance each change would have from replicate scatter alone, assuming
    independent samples."""
    groups = {}
    for key, g in meta.groupby(BLOCK + ["time_h"], sort=True):
        groups[key] = group_stats(X[g.index.to_numpy()], min_observed)
    lines = sorted(meta["cell_line"].unique())
    changes = np.full((len(PAIRS), len(lines), X.shape[1]), np.nan)
    noise_var = np.full_like(changes, np.nan)
    block_counts = []
    for i, line in enumerate(lines):
        blocks = sorted({key[:3] for key in groups if key[0] == line and key[1] and key[2]})
        for j, (early, late) in enumerate(PAIRS):
            matched = []
            for block in blocks:
                if block + (early,) in groups and block + (late,) in groups:
                    (m_late, s_late), (m_early, s_early) = groups[block + (late,)], groups[block + (early,)]
                    diff = m_late - m_early
                    if np.isfinite(diff).any():
                        matched.append((diff, s_late + s_early))
            block_counts.append({"cell_line": line, "early_h": early, "late_h": late,
                                 "matched_blocks": len(matched)})
            if matched:
                diffs = np.stack([d for d, _ in matched])
                noise = np.stack([s for _, s in matched])
                changes[j, i], noise_var[j, i], _ = _average_with_noise(diffs, noise)
    return lines, changes, noise_var, pd.DataFrame(block_counts)


def summarize_changes(changes, proteins, n_boot, seed, min_lines=3, noise_var=None):
    """Bootstrap cell lines; intervals describe line sampling, not replicate measurement error.

    With noise_var, adds noise_sd_z: the standard deviation the across-line mean change would have
    from replicate scatter alone (independent samples assumed)."""
    rng = np.random.default_rng(seed)
    output = []
    for j, (early, late) in enumerate(PAIRS):
        values = changes[j]
        valid = np.isfinite(values)
        counts = valid.sum(axis=0)
        sums = np.where(valid, values, 0)
        mean = np.divide(sums.sum(axis=0), counts, out=np.full(len(proteins), np.nan), where=counts >= min_lines)
        if noise_var is not None:
            _, mean_noise, _ = _average_with_noise(values, noise_var[j])
            mean_noise[counts < min_lines] = np.nan
            noise_sd = np.sqrt(mean_noise)
        else:
            noise_sd = np.full(len(proteins), np.nan)
        draws = rng.integers(0, len(values), size=(n_boot, len(values)))
        weights = np.zeros((n_boot, len(values)), dtype=int)
        np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1)
        bn = weights @ valid
        boot = np.divide(weights @ sums, bn, out=np.full((n_boot, len(proteins)), np.nan), where=bn > 0)
        low = np.full(len(proteins), np.nan)
        high = np.full(len(proteins), np.nan)
        eligible = counts >= min_lines
        if eligible.any():
            low[eligible], high[eligible] = np.nanpercentile(boot[:, eligible], [2.5, 97.5], axis=0)
        output.append(pd.DataFrame({"early_h": early, "late_h": late, "protein": proteins,
                                    "n_cell_lines": counts, "mean_change_z": mean,
                                    "line_bootstrap_low": low, "line_bootstrap_high": high,
                                    "noise_sd_z": noise_sd}))
    return pd.concat(output, ignore_index=True)


def _rms(values):
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values ** 2))) if len(values) else np.nan


def _excess(rms, noise_rms):
    """sqrt(max(rms^2 - noise^2, 0)): descriptive change beyond the replicate-noise expectation."""
    if not (np.isfinite(rms) and np.isfinite(noise_rms)):
        return np.nan
    return float(np.sqrt(max(rms ** 2 - noise_rms ** 2, 0.0)))


def line_summary(lines, changes, noise_var, blocks):
    """Per line and comparison: observed RMS change, RMS expected from replicate noise, and the excess.

    The noise RMS is sqrt(mean over proteins of noise_var), over the proteins whose change and noise
    are both finite; noise_n_proteins says how many that is."""
    rows = []
    for j, (early, late) in enumerate(PAIRS):
        for i, line in enumerate(lines):
            vals, nv = changes[j, i], noise_var[j, i]
            ok = np.isfinite(vals)
            both = ok & np.isfinite(nv)
            rms = _rms(vals[ok]) if ok.any() else np.nan
            noise_rms = float(np.sqrt(np.mean(nv[both]))) if both.any() else np.nan
            rows.append({"cell_line": line, "early_h": early, "late_h": late,
                         "n_proteins": int(ok.sum()), "rms_change_z": rms,
                         "noise_n_proteins": int(both.sum()), "noise_rms_z": noise_rms,
                         "excess_rms_z": _excess(_rms(vals[both]) if both.any() else np.nan, noise_rms)})
    return pd.DataFrame(rows).merge(blocks, on=["cell_line", "early_h", "late_h"])


def comparison_overview(per_protein, line_results):
    overview = []
    for early, late in PAIRS:
        p = per_protein[(per_protein.early_h == early) & (per_protein.late_h == late)]
        l = line_results[(line_results.early_h == early) & (line_results.late_h == late)]
        v = p["mean_change_z"].to_numpy()
        ns = p["noise_sd_z"].to_numpy()
        both = np.isfinite(v) & np.isfinite(ns)
        noise_rms = float(np.sqrt(np.mean(ns[both] ** 2))) if both.any() else np.nan
        mean_rms = _rms(v)

        def med(col):
            x = l[col].dropna()
            return float(x.median()) if len(x) else None

        overview.append({"early_h": early, "late_h": late,
                         "lines_with_matched_blocks": int((l.matched_blocks > 0).sum()),
                         "proteins_with_at_least_3_lines": int(np.isfinite(v).sum()),
                         "rms_of_mean_change_z": mean_rms if np.isfinite(mean_rms) else None,
                         "noise_rms_of_mean_change_z": noise_rms if np.isfinite(noise_rms) else None,
                         "excess_rms_of_mean_change_z": (None if not both.any()
                                                         else _excess(_rms(v[both]), noise_rms)),
                         "median_line_rms_change_z": med("rms_change_z"),
                         "median_line_noise_rms_z": med("noise_rms_z"),
                         "median_line_excess_rms_z": med("excess_rms_z")})
    return overview


def describe_groups(meta, X):
    rows = []
    for key, group in meta.groupby(BLOCK + ["time_h"], dropna=False, sort=True):
        values = X[group.index.to_numpy()]
        counts = np.isfinite(values).sum(axis=0)
        means = np.divide(np.nansum(values, axis=0), counts, out=np.full(X.shape[1], np.nan), where=counts > 0)
        eligible = counts >= 2
        residuals = values[:, eligible] - means[eligible]
        n = int(np.isfinite(residuals).sum())
        rows.append(dict(zip(BLOCK + ["time_h"], key), n_samples=len(group),
                         proteins_with_two_observations=int(eligible.sum()),
                         within_group_rms_z=float(np.sqrt(np.nansum(residuals ** 2) / n)) if n else np.nan))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converted", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    if args.out_dir.resolve() in {args.converted.resolve(), args.work_dir.resolve()}:
        parser.error("--out-dir must be separate from input directories")

    meta, X, proteins = load_controls(args.converted, args.work_dir)
    meta = meta[meta["time_h"].isin(TIMES)].copy().reset_index(drop=True)
    if len(meta) != len(X):
        raise ValueError("Unexpected untreated time points: cannot align control profiles")
    lines, changes, noise_var, blocks = matched_changes(meta, X)
    per_protein = summarize_changes(changes, proteins, args.bootstrap, args.seed, noise_var=noise_var)
    layout = describe_groups(meta, X)
    line_results = line_summary(lines, changes, noise_var, blocks)
    overview = comparison_overview(per_protein, line_results)
    summary = {"control_samples": len(meta), "cell_lines": len(lines), "proteins": len(proteins),
               "control_batches": sorted(meta["control_batch"].unique().tolist()),
               "samples_with_biorep_label": int(meta["BioRep"].ne("").sum()),
               "min_observations_per_time_and_block": 2, "bootstrap_cell_lines": args.bootstrap,
               "seed": args.seed, "converted": str(args.converted), "work_dir": str(args.work_dir),
               "comparison_summary": overview,
               "limitations": [
                   "Observational snapshots: changes are not individual-cell trajectories or proof of intrinsic dynamics.",
                   "Matching controls for line, instrument and control batch only; plate and run order are unavailable.",
                   "Independence of samples and groups is unknown; inspect the number of recorded BioRep labels.",
                   "Bootstrap resamples cell lines, not measurements; intervals omit within-line measurement uncertainty.",
                   "Intervals are descriptive, not hypothesis tests or multiple-testing-adjusted discoveries.",
                   "RMS changes are nonnegative and include measurement noise.",
                   "Noise columns (noise_rms_z, noise_sd_z, excess_rms_z) use each protein's replicate variance and "
                   "observed count per line/instrument/batch/time group, propagated assuming independent samples. "
                   "Unknown sample dependence (shared plates, runs, technical replicates) can make the estimate "
                   "too small or too large, so it may be unreliable.",
                   "Replicate variances from 2-3 samples are imprecise; excess RMS = sqrt(max(RMS^2 - noise^2, 0)) "
                   "is a descriptive difference, not a significance test or a validated noise floor.",
                   "Within-group sample spread is descriptive, not a significance threshold or the uncertainty of a mean.",
                   "Matched instrument/batch contrasts are equally weighted within each cell line.",
                   "Values are step-1 per-sample centered and protein-scaled; global abundance shifts are removed.",
                   "Protein coverage differs between comparisons and cell lines.",
               ]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    layout.to_csv(args.out_dir / "control_design.csv", index=False)
    line_results.to_csv(args.out_dir / "per_line_changes.csv", index=False)
    per_protein.to_csv(args.out_dir / "per_protein_changes.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

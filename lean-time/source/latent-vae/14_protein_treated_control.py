"""Descriptive treated-versus-control differences for every available protein.

Reproduces experiment 13's input handling and sample QC. Within each dataset,
compare median uncentered log2 intensities for each drug condition to its
time-matched control on the same cell line and instrument. The reported value
is the median absolute difference over matched condition/time comparisons.
Controls are reused across drugs; these comparisons are not independent.
mtPTDS uses inferred blk controls where available; DMSO is at 0 h only.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def first_indices(keys, selected):
    first = {}
    for i, key in enumerate(keys):
        first.setdefault(key, i)
    return np.array([first[key] for key in selected], dtype=int)


def load_dataset(directory, dataset, shared, min_proteins):
    prefix = "ptds" if dataset == "PTDS" else "mtptds"
    with np.load(directory / f"{prefix}_matrix.npz", allow_pickle=False) as data:
        keys = data["protein_keys"].astype(str)
        ids = data["sample_ids"].astype(str)
        matrix = data["X"]
    meta = pd.read_csv(directory / f"{prefix}_meta.csv", dtype=str, keep_default_na=False)
    if dataset == "PTDS":
        if meta.Sample_ID.duplicated().any() or len(set(ids)) != len(ids):
            raise ValueError("PTDS sample IDs must be unique")
        meta = meta.set_index("Sample_ID")
        has_meta = np.isin(ids, meta.index)
        meta = meta.loc[ids[has_meta]].reset_index()
        matrix = matrix[has_meta]
    elif len(meta) != len(ids) or not np.array_equal(meta.Sample_ID.to_numpy(), ids):
        raise ValueError("mtPTDS metadata and matrix row order do not match")
    qc = np.isfinite(matrix[:, first_indices(keys, shared)]).sum(axis=1) >= min_proteins
    if dataset == "PTDS":
        control = meta.Pert_ID1.str.lower().eq("no")
        qc &= (~control | ~meta.Drug_Type.str.lower().eq("combo")).to_numpy()
        treatment = (meta.Pert_ID1 + "@" + meta.Pert_Does1
                     + np.where(meta.Pert_ID2 != "", "+" + meta.Pert_ID2 + "@" + meta.Pert_Does2, ""))
        treatment = np.where(control, "untreated", treatment)
        line, machine, time = "Cell_Line", "Machine", "Pert_Time"
    else:
        treatment = (meta.Drug_ID + np.where(meta.Anchor_ID != "",
                     "(" + meta.Anchor_ID + "@" + meta.Anchor_dose + "+"
                     + meta.Library_ID + "@" + meta.Library_dose + ")", ""))
        line, machine, time = "Cell_line", "MS Machine", "Pert_time(hrs)"
    labels = pd.DataFrame({
        "cell_line": meta[line], "machine": meta[machine],
        "time_h": pd.to_numeric(meta[time], errors="raise"),
        "treatment": treatment,
    })
    labels["group"] = np.where(labels.treatment.str.lower().isin(["untreated", "dmso", "blk"]),
                               labels.treatment.str.lower(), "treated")
    unique = np.unique(keys)
    matrix = matrix[qc][:, first_indices(keys, unique)].astype(np.float64)
    matrix[matrix <= 0] = np.nan
    np.log2(matrix, out=matrix)
    return labels.loc[qc].reset_index(drop=True), matrix, unique


def compare(labels, matrix, proteins):
    group_columns = ["cell_line", "machine", "time_h", "treatment", "group"]
    grouped = labels.groupby(group_columns, sort=True, dropna=False).indices
    groups = list(grouped)
    group_medians = np.empty((len(groups), len(proteins)), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        for i, key in enumerate(groups):
            group_medians[i] = np.nanmedian(matrix[grouped[key]], axis=0)
    meta = pd.DataFrame(groups, columns=group_columns)
    meta["row"] = np.arange(len(meta))
    control = meta[meta.group.isin(["untreated", "dmso", "blk"])]
    treated = meta[meta.group == "treated"]
    joined = treated.merge(control, on=["cell_line", "machine", "time_h"], suffixes=("_treated", "_control"))
    if joined.empty:
        raise ValueError("No matching treated and control groups")
    delta = (group_medians[joined.row_treated.to_numpy()]
             - group_medians[joined.row_control.to_numpy()])
    absolute = np.abs(delta)
    count = np.isfinite(delta).sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        median = np.nanmedian(absolute, axis=0)
        signed = np.nanmedian(delta, axis=0)
        p90 = np.nanpercentile(absolute, 90, axis=0)
    fraction = np.divide(((absolute < 0.25) & np.isfinite(absolute)).sum(axis=0), count,
                         out=np.full(len(proteins), np.nan), where=count > 0)
    result = pd.DataFrame({"protein": proteins, "median_abs_log2_difference": median,
                           "n_comparisons": count, "median_signed_log2_difference": signed,
                           "p90_abs_log2_difference": p90, "fraction_abs_below_0_25": fraction})
    return result, joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converted", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--min_proteins", default=200, type=int)
    args = parser.parse_args()
    if args.min_proteins < 0:
        parser.error("--min_proteins must be nonnegative")
    if args.out_dir.resolve() == args.converted.resolve():
        parser.error("--out_dir must differ from --converted")
    with np.load(args.converted / "ptds_matrix.npz", allow_pickle=False) as p:
        pkeys = p["protein_keys"].astype(str)
    with np.load(args.converted / "mtptds_matrix.npz", allow_pickle=False) as m:
        mkeys = m["protein_keys"].astype(str)
    shared = np.intersect1d(pkeys, mkeys)
    if not len(shared):
        raise ValueError("No shared proteins for sample QC")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    info = {"min_proteins_shared_for_qc": args.min_proteins, "datasets": {}}
    for ds in ["PTDS", "mtPTDS"]:
        print(f"{ds}: loading and matching samples", flush=True)
        labels, matrix, proteins = load_dataset(args.converted, ds, shared, args.min_proteins)
        values, matched = compare(labels, matrix, proteins)
        values.to_csv(args.out_dir / f"{ds}_protein_differences.csv", index=False)
        info["datasets"][ds] = {
            "samples_after_qc_and_control_selection": len(labels),
            "available_proteins": len(proteins),
            "proteins_with_matched_values": int((values.n_comparisons > 0).sum()),
            "matched_condition_time_pairs": len(matched),
            "matched_control_groups": matched.group_control.value_counts().to_dict(),
            "matched_times": sorted(matched.time_h.unique().tolist()),
        }
        results.append(values.add_prefix(f"{ds}_").rename(columns={f"{ds}_protein": "protein"}))
        del labels, matrix, proteins, values, matched
    combined = results[0].merge(results[1], on="protein", how="outer").sort_values("protein")
    combined.to_csv(args.out_dir / "all_proteins_comparison.csv", index=False)
    info["interpretation"] = (
        "Medians summarize absolute log2 differences between matched treated and control group medians. "
        "Comparisons reuse controls and are not independent; missing values are excluded. "
        "Raw intensity is uncentered; technical effects remain. mtPTDS blk is an inferred control."
    )
    (args.out_dir / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

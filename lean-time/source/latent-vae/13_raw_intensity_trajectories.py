"""Plot uncentered input protein intensities separately by line, instrument and treatment.

Reads the converted step-0 files, not the centered step-1 matrix. Input intensities
must be positive to be shown on a log2 scale. Applies step-1's shared-protein
sample QC and keeps PTDS single-batch controls by default. Points are individual
input rows; lines connect the median log2 intensity at each time. mtPTDS rows can
include technical replicates. No baseline is subtracted and no missing time is
interpolated.

Each PDF page shows up to four line x instrument x drug conditions, with one
column per requested protein. DMSO at 0 h and the inferred mtPTDS blk control
are shown separately. Unmatched controls remain absent, rather than being
borrowed from another instrument. CSV files contain the plotted sample values
and their per-time summaries.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


TIMES = {"PTDS": [6, 24, 48], "mtPTDS": [0, 2, 4, 6, 8, 10, 12, 24, 36, 48, 60]}


def protein_indices(keys, requested):
    upper = np.char.upper(keys.astype(str))
    result = []
    for name in requested:
        name = name.strip().upper()
        hits = np.flatnonzero((upper == name) | np.char.startswith(upper, name + "_")
                              | np.char.endswith(upper, "_" + name))
        if not len(hits):
            raise ValueError(f"Protein {name!r} is absent from the shared protein set")
        for i in hits:
            if int(i) not in result:
                result.append(int(i))
    return result


def load_data(converted, requested, controls, min_proteins):
    with np.load(converted / "ptds_matrix.npz", allow_pickle=False) as pz:
        pk = pz["protein_keys"].astype(str)
        pids = pz["sample_ids"].astype(str)
        px = pz["X"]
    with np.load(converted / "mtptds_matrix.npz", allow_pickle=False) as mz:
        mk = mz["protein_keys"].astype(str)
        mids = mz["sample_ids"].astype(str)
        mx = mz["X"]
    shared = np.intersect1d(pk, mk)
    if not len(shared):
        raise ValueError("No protein keys shared by PTDS and mtPTDS")
    selected = shared[protein_indices(shared, requested)]
    pfirst = {key: i for i, key in reversed(list(enumerate(pk)))}
    mfirst = {key: i for i, key in reversed(list(enumerate(mk)))}
    pi = np.array([pfirst[key] for key in shared])
    mi = np.array([mfirst[key] for key in shared])
    si = pd.Index(shared).get_indexer(selected)

    pm = pd.read_csv(converted / "ptds_meta.csv", dtype=str, keep_default_na=False)
    mm = pd.read_csv(converted / "mtptds_meta.csv", dtype=str, keep_default_na=False)
    if pm.Sample_ID.duplicated().any() or len(set(pids)) != len(pids):
        raise ValueError("PTDS sample IDs must be unique")
    pm = pm.set_index("Sample_ID")
    has_meta = np.isin(pids, pm.index)
    pm = pm.loc[pids[has_meta]].reset_index()
    px = px[has_meta]
    if len(mm) != len(mids) or not np.array_equal(mm.Sample_ID.to_numpy(), mids):
        raise ValueError("mtPTDS metadata and matrix row order do not match")
    pgood = np.isfinite(px[:, pi]).sum(axis=1) >= min_proteins
    mgood = np.isfinite(mx[:, mi]).sum(axis=1) >= min_proteins

    is_control = pm.Pert_ID1.str.lower().eq("no")
    batches = np.where(pm.Drug_Type.str.lower().eq("combo"), "combo", "single")
    pgood &= (~is_control | (batches == controls)).to_numpy()
    pdrug = (pm.Pert_ID1 + "@" + pm.Pert_Does1
             + np.where(pm.Pert_ID2 != "", "+" + pm.Pert_ID2 + "@" + pm.Pert_Does2, ""))
    mtreatment = (mm.Drug_ID + np.where(mm.Anchor_ID != "",
                  "(" + mm.Anchor_ID + "@" + mm.Anchor_dose + "+"
                  + mm.Library_ID + "@" + mm.Library_dose + ")", ""))
    frames = []
    for ds, meta, matrix, keep, indices, treatment in [
        ("PTDS", pm, px, pgood, pi[si], np.where(is_control, "untreated", pdrug)),
        ("mtPTDS", mm, mx, mgood, mi[si], mtreatment.to_numpy()),
    ]:
        meta = meta.loc[keep].reset_index(drop=True)
        vals = matrix[keep][:, indices].astype(float)
        vals = np.log2(np.where(vals > 0, vals, np.nan))
        treatment = np.asarray(treatment)[keep]
        frame = pd.DataFrame({
            "dataset": ds,
            "sample_id": meta.Sample_ID,
            "cell_line": meta["Cell_Line" if ds == "PTDS" else "Cell_line"],
            "machine": meta["Machine" if ds == "PTDS" else "MS Machine"],
            "time_h": pd.to_numeric(meta["Pert_Time" if ds == "PTDS" else "Pert_time(hrs)"],
                                    errors="raise"),
            "treatment": treatment,
            "sample_type": (meta["Sample_type(Pool/Techrep/Biorep)"] if ds == "mtPTDS"
                            else meta["BioRep"]),
        })
        frame["group"] = np.where(frame.treatment.str.lower().isin(["untreated", "dmso", "blk"]),
                                  frame.treatment.str.lower(), "treated")
        for j, protein in enumerate(selected):
            frame[protein] = vals[:, j]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), selected


def summarize(samples, proteins):
    long = samples.melt(
        id_vars=["dataset", "sample_id", "cell_line", "machine", "time_h", "treatment", "group",
                 "sample_type"], value_vars=list(proteins), var_name="protein", value_name="log2_intensity")
    long = long.dropna(subset=["log2_intensity"])
    keys = ["dataset", "cell_line", "machine", "treatment", "group", "protein", "time_h"]
    summary = long.groupby(keys, as_index=False).log2_intensity.agg(
        n="count", median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75))
    return long, summary


def draw_pdf(ds, samples, summary, proteins, path):
    conditions = samples[samples.group == "treated"][["cell_line", "machine", "treatment"]]
    conditions = conditions.drop_duplicates().sort_values(["cell_line", "machine", "treatment"])
    conditions = list(conditions.itertuples(index=False, name=None))
    if not conditions:
        print(f"{ds}: no treated conditions after filtering; no PDF generated")
        return 0
    times = TIMES[ds]
    styles = {"treated": ("#c2410c", "o"), "untreated": ("#1240e0", "o"),
              "dmso": ("#1240e0", "s"), "blk": ("#1240e0", "^")}
    rng = np.random.default_rng(0)
    with PdfPages(path) as pdf:
        for offset in range(0, len(conditions), 4):
            batch = conditions[offset:offset + 4]
            fig, axes = plt.subplots(len(batch), len(proteins), squeeze=False,
                                     figsize=(4.5 * len(proteins), 3.2 * len(batch)))
            for row, (line, machine, treatment) in enumerate(batch):
                matched = ((samples.cell_line == line) & (samples.machine == machine))
                block = samples[matched & ((samples.treatment == treatment)
                                           | (samples.group != "treated"))]
                matched_summary = ((summary.cell_line == line) & (summary.machine == machine))
                sb = summary[matched_summary & ((summary.treatment == treatment)
                                                | (summary.group != "treated"))]
                for col, protein in enumerate(proteins):
                    ax = axes[row, col]
                    for group in ("treated", "untreated", "dmso", "blk"):
                        rows = block[(block.group == group) & block[protein].notna()]
                        stats = sb[(sb.group == group) & (sb.protein == protein)].set_index("time_h")
                        if rows.empty:
                            continue
                        color, marker = styles[group]
                        jitter = rng.uniform(-0.4, 0.4, len(rows))
                        ax.scatter(rows.time_h + jitter, rows[protein], color=color, alpha=0.25,
                                   s=9, marker=marker, linewidths=0)
                        y = stats.reindex(times)["median"].to_numpy()
                        ax.plot(times, y, color=color, marker=marker, markersize=3,
                                linewidth=1.2, label=group)
                    ax.set_title(f"{line} | {machine} | {treatment}\n{protein}", fontsize=8)
                    ax.set_xticks(times)
                    ax.tick_params(labelsize=7, axis="x", labelrotation=45 if ds == "mtPTDS" else 0)
                    ax.tick_params(labelsize=7, axis="y")
                    ax.grid(alpha=0.2)
                    if row == len(batch) - 1:
                        ax.set_xlabel("time (h)")
                    if col == 0:
                        ax.set_ylabel("uncentered log2 intensity")
                    if ax.get_legend_handles_labels()[0]:
                        ax.legend(fontsize=6, loc="best")
                    else:
                        ax.text(0.5, 0.5, "no measured values", transform=ax.transAxes,
                                ha="center", va="center", fontsize=8)
            fig.suptitle(f"{ds}: individual measurements and per-time medians; "
                         "mtPTDS blk is an inferred control", fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
            if (offset // 4 + 1) % 25 == 0:
                print(f"{ds}: {min(offset + 4, len(conditions))}/{len(conditions)} conditions plotted",
                      flush=True)
    return len(conditions)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--converted", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--proteins", required=True, help="comma-separated gene names or protein keys")
    ap.add_argument("--cell_lines", default="", help="optional comma-separated exact cell lines")
    ap.add_argument("--treatments", default="", help="optional comma-separated exact treatment labels")
    ap.add_argument("--controls", choices=["single", "combo"], default="single")
    ap.add_argument("--min_proteins", type=int, default=200)
    args = ap.parse_args()
    proteins = [x.strip() for x in args.proteins.split(",") if x.strip()]
    if not proteins:
        ap.error("at least one protein is required")
    if args.min_proteins < 0:
        ap.error("--min_proteins must be nonnegative")
    if args.out_dir.resolve() == args.converted.resolve():
        ap.error("--out_dir must differ from --converted")
    samples, selected = load_data(args.converted, proteins, args.controls, args.min_proteins)
    if args.cell_lines:
        wanted = [x.strip() for x in args.cell_lines.split(",") if x.strip()]
        samples = samples[samples.cell_line.isin(wanted)]
    if args.treatments:
        wanted = [x.strip() for x in args.treatments.split(",") if x.strip()]
        samples = samples[(samples.group != "treated") | samples.treatment.isin(wanted)]
    if samples.empty or not (samples.group == "treated").any():
        raise ValueError("No treated samples after filtering")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    long, summary = summarize(samples, selected)
    long.to_csv(args.out_dir / "sample_values.csv", index=False)
    summary.to_csv(args.out_dir / "time_summary.csv", index=False)
    index = (samples[samples.group == "treated"][["dataset", "cell_line", "machine", "treatment"]]
             .drop_duplicates().sort_values(["dataset", "cell_line", "machine", "treatment"]))
    index["page"] = index.groupby("dataset").cumcount() // 4 + 1
    index.to_csv(args.out_dir / "plot_index.csv", index=False)
    counts = {}
    for ds in TIMES:
        counts[ds] = draw_pdf(ds, samples[samples.dataset == ds], summary[summary.dataset == ds],
                              selected, args.out_dir / f"{ds}_trajectories.pdf")
    info = {"proteins": selected.tolist(), "conditions": counts, "controls": args.controls,
            "min_proteins": args.min_proteins,
            "note": "Uncentered log2 input intensities; individual rows may not be independent. "
                    "mtPTDS blk is an inferred untreated control, not a confirmed label."}
    (args.out_dir / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

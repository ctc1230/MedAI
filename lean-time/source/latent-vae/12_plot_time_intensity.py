"""Step 11: plot protein intensity against time, treated vs untreated, for PTDS and mtPTDS.

Input: the step-1 output (<work_dir>/data.npz, meta.csv, proteins.csv). Values are turned back from
z-scores into step-1 log2 intensities (per-sample centred, replicates averaged per condition x time x
instrument): log2 = z * sd_log2 + mean_log2. Missing values stay missing (never filled).

Groups
  PTDS    untreated = treatment "untreated" (6/24/48 h); treated = every drug condition
  mtPTDS  untreated = "blk" (inferred no-drug control at each time) and "DMSO"; treated = the rest
  "blk" is undocumented; treating it as untreated is an inference.

Two views of the y axis (--mode)
  rel  (default) change from a starting profile: log2(t) - log2(start).
       mtPTDS: start = the same cell line's 0 h DMSO on the same instrument (all conditions start there).
       PTDS (no 0 h): start = the condition's own 6 h profile; condition = cell line x treatment x
       instrument (x control batch). Removes the large baseline differences between lines and proteins.
  abs  the step-1 log2 intensity itself (centred, so not raw instrument units).

Outputs in --out_dir, one set per dataset (PTDS, mtPTDS):
  <ds>_overview.png      per-profile RMS change from the condition's earliest time (all proteins),
                         and number of measured proteins per profile, treated vs untreated by time
  <ds>_proteins_untreated.png  one panel per protein, untreated only: profiles (dots) + median, IQR band
  <ds>_proteins_treated.png    the same for treated
  <ds>_proteins_overlay.png    both groups overlapping on the same axes (same y scale as the two above)
  <ds>_time_trend.csv    per protein and group: Spearman(time, relative change), n profiles, and the
                         median relative change at each time point; used for --top
  <ds>_plotted_values.csv  the medians and IQRs behind the protein plots

Usage
  python 12_plot_time_intensity.py --work_dir work_single --out_dir plots_time
  python 12_plot_time_intensity.py --work_dir work_single --out_dir plots_cdk4 \
      --proteins CDK4,MCM7,P11802 --cell_lines BT20,HCC1143 --mode abs

Descriptive only: no tests. Treated curves pool many drugs, so they show what is common across drugs;
use --treatments to look at specific drugs. Pooled curves weight every averaged profile equally.
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COLORS = {"untreated": "#2b6cb0", "treated": "#c2410c"}


def load(work_dir):
    d = np.load(os.path.join(work_dir, "data.npz"))
    X = d["X"].astype(np.float64)
    if "mask" in d.files:
        X = np.where(d["mask"].astype(bool), X, np.nan)
    meta = pd.read_csv(os.path.join(work_dir, "meta.csv"), keep_default_na=False)
    meta["time_h"] = pd.to_numeric(meta["time_h"], errors="coerce")
    prot = pd.read_csv(os.path.join(work_dir, "proteins.csv"))
    if len(prot) != X.shape[1] or len(meta) != X.shape[0]:
        raise ValueError("data.npz, meta.csv and proteins.csv do not match in size")
    L = X * prot["sd_log2"].to_numpy() + prot["mean_log2"].to_numpy()
    return meta, L, prot["protein"].astype(str).to_numpy()


def group_labels(meta):
    trt = meta["treatment"].astype(str)
    untreated = trt.str.startswith("untreated") | trt.str.lower().isin(["blk", "dmso"])
    return np.where(untreated, "untreated", "treated")


def condition_keys(meta):
    cols = [c for c in ["dataset", "cell_line", "treatment", "machine", "control_batch"] if c in meta]
    return meta[cols].astype(str).agg("|".join, axis=1).to_numpy()


def relative_to_first(meta, L, group):
    """Change from a starting profile, per condition.

    If the same cell line and instrument has an untreated 0 h profile (mtPTDS: 0 h DMSO), that is the
    start for every condition of that line: all of them start from the same untreated cells at 0 h.
    Otherwise (PTDS has no 0 h) the start is the condition's own earliest time point (6 h).
    Conditions with no usable start give NaN rows."""
    R = np.full_like(L, np.nan)
    keys = condition_keys(meta)
    t = meta["time_h"].to_numpy()
    line = meta["cell_line"].astype(str).to_numpy()
    mach = meta["machine"].astype(str).to_numpy()
    zero = {}
    for ln, mc in set(zip(line, mach)):
        z = (line == ln) & (mach == mc) & (t == 0) & (group == "untreated")
        if z.any():
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                zero[(ln, mc)] = np.nanmean(L[z], axis=0)
    for k in np.unique(keys):
        idx = np.flatnonzero((keys == k) & np.isfinite(t))
        if not len(idx):
            continue
        start = zero.get((line[idx[0]], mach[idx[0]]))
        if start is None:
            if len(np.unique(t[idx])) < 2:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                start = np.nanmean(L[idx[t[idx] == t[idx].min()]], axis=0)
        R[idx] = L[idx] - start
    return R


def match_proteins(names, requested):
    """Accept full keys (P11802_CDK4), accessions (P11802) or gene names (CDK4), case-insensitive."""
    out, missing = [], []
    up = np.char.upper(names.astype(str))
    for r in requested:
        r = r.strip().upper()
        if not r:
            continue
        hits = np.flatnonzero((up == r) | np.char.startswith(up, r + "_") | np.char.endswith(up, "_" + r))
        if len(hits):
            out.extend(int(h) for h in hits if int(h) not in out)
        else:
            missing.append(r)
    return out, missing


def time_trends(meta, R, names, group):
    t = meta["time_h"].to_numpy()
    times = np.sort(np.unique(t[np.isfinite(t)]))
    rows = []
    for g in ["untreated", "treated"]:
        m = (group == g) & np.isfinite(t)
        if not m.any():
            continue
        Rg, tg = R[m], t[m]
        for j, name in enumerate(names):
            ok = np.isfinite(Rg[:, j])
            row = {"protein": name, "group": g, "n_profiles": int(ok.sum())}
            if ok.sum() >= 5 and len(np.unique(tg[ok])) >= 2:
                row["spearman_time"] = float(spearmanr(tg[ok], Rg[ok, j]).correlation)
            else:
                row["spearman_time"] = np.nan
            for tt in times:
                sel = ok & (tg == tt)
                row[f"median_change_{tt:g}h"] = float(np.median(Rg[sel, j])) if sel.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def overview(meta, L, R, group, title, path):
    t = meta["time_h"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rms = np.sqrt(np.nanmean(R ** 2, axis=1))
    n_obs = np.isfinite(L).sum(axis=1)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, val, ylab in [(axs[0], rms, "RMS change from condition's first time (log2)"),
                          (axs[1], n_obs, "proteins measured per profile")]:
        for k, g in enumerate(["untreated", "treated"]):
            m = (group == g) & np.isfinite(val) & np.isfinite(t)
            if not m.any():
                continue
            times = np.sort(np.unique(t[m]))
            med = [np.median(val[m & (t == tt)]) for tt in times]
            q1 = [np.percentile(val[m & (t == tt)], 25) for tt in times]
            q3 = [np.percentile(val[m & (t == tt)], 75) for tt in times]
            ax.fill_between(times, q1, q3, color=COLORS[g], alpha=0.15, lw=0)
            ax.plot(times, med, "-o", color=COLORS[g], ms=4, label=f"{g} (n={int(m.sum())} profiles)")
        ax.set_xlabel("time (h)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axs[0].set_title("How far profiles move from their start (median, IQR)", fontsize=10)
    axs[1].set_title("Coverage by time (median, IQR)", fontsize=10)
    axs[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def protein_panels(meta, Y, names, idx, group, mode, title, path, csv_path, rng, max_points,
                   groups=("untreated", "treated"), ylims=None):
    """Returns the y limits used per panel, so separate group plots can reuse the overlay's scale."""
    t = meta["time_h"].to_numpy()
    n = len(idx)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.6 * nrow), squeeze=False)
    rows, used = [], []
    span = np.nanmax(t) - np.nanmin(t) if np.isfinite(t).any() else 1.0
    for p, j in enumerate(idx):
        ax = axs[p // ncol][p % ncol]
        for k, g in enumerate(groups):
            m = (group == g) & np.isfinite(Y[:, j]) & np.isfinite(t)
            if not m.any():
                continue
            pts = np.flatnonzero(m)
            if len(pts) > max_points:
                pts = rng.choice(pts, max_points, replace=False)
            off = (k - 0.5) * 0.02 * span if len(groups) > 1 else 0.0
            ax.scatter(t[pts] + off + rng.normal(0, 0.006 * span, len(pts)), Y[pts, j],
                       s=6, alpha=0.25, color=COLORS[g], lw=0)
            times = np.sort(np.unique(t[m]))
            med, q1, q3 = [], [], []
            for tt in times:
                v = Y[m & (t == tt), j]
                med.append(np.median(v)); q1.append(np.percentile(v, 25)); q3.append(np.percentile(v, 75))
                rows.append({"protein": names[j], "group": g, "time_h": tt, "n_profiles": len(v),
                             "median": med[-1], "q25": q1[-1], "q75": q3[-1]})
            ax.fill_between(times, q1, q3, color=COLORS[g], alpha=0.18, lw=0)
            ax.plot(times, med, "-o", color=COLORS[g], ms=4, lw=2, label=f"{g} (n={int(m.sum())})")
        if mode == "rel":
            ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(names[j], fontsize=10)
        ax.set_xlabel("time (h)")
        ax.set_ylabel("log2 change from first time" if mode == "rel" else "log2 intensity (step-1 centred)")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        else:
            ax.text(0.5, 0.5, "not measured", ha="center", va="center", transform=ax.transAxes, color="grey")
        if ylims is not None:
            ax.set_ylim(ylims[p])
        used.append(ax.get_ylim())
    for p in range(n, nrow * ncol):
        axs[p // ncol][p % ncol].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if csv_path:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    return used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", default="work")
    ap.add_argument("--out_dir", default="plots_time")
    ap.add_argument("--datasets", default="PTDS,mtPTDS")
    ap.add_argument("--proteins", default="", help="comma list: P11802_CDK4, P11802 or CDK4")
    ap.add_argument("--top", type=int, default=6,
                    help="if no --proteins: plot the N proteins with the strongest time trend in each "
                         "dataset (N/2 from untreated, N/2 from treated; |Spearman| x sqrt(n-1), among "
                         "proteins measured in at least half of the group's profiles)")
    ap.add_argument("--cell_lines", default="", help="comma list to restrict to (default: all)")
    ap.add_argument("--treatments", default="", help="comma list of treated conditions to keep "
                                                     "(untreated always kept)")
    ap.add_argument("--mode", choices=["rel", "abs"], default="rel")
    ap.add_argument("--max_points", type=int, default=3000, help="dots drawn per group and panel")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if os.path.abspath(a.out_dir) == os.path.abspath(a.work_dir):
        ap.error("--out_dir must differ from --work_dir")
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    meta, L, names = load(a.work_dir)
    keep = np.ones(len(meta), bool)
    if a.cell_lines:
        keep &= meta["cell_line"].astype(str).isin([c.strip() for c in a.cell_lines.split(",")]).to_numpy()
    group_all = group_labels(meta)
    if a.treatments:
        wanted = [c.strip() for c in a.treatments.split(",")]
        keep &= (group_all == "untreated") | meta["treatment"].astype(str).isin(wanted).to_numpy()

    for ds in [s.strip() for s in a.datasets.split(",") if s.strip()]:
        m = keep & (meta["dataset"] == ds).to_numpy()
        if not m.any():
            print(f"{ds}: no profiles after filtering, skipped")
            continue
        md, Ld = meta[m].reset_index(drop=True), L[m]
        group = group_all[m]
        Rd = relative_to_first(md, Ld, group)
        counts = pd.Series(group).value_counts().to_dict()
        times = sorted(md["time_h"].dropna().unique().tolist())
        print(f"{ds}: {int(m.sum())} profiles {counts}; times {times}")
        if not (group == "untreated").any():
            print(f"  note: no untreated profiles in {ds} after filtering")

        trends = time_trends(md, Rd, names, group)
        trends.to_csv(os.path.join(a.out_dir, f"{ds}_time_trend.csv"), index=False)
        overview(md, Ld, Rd, group, f"{ds}: treated vs untreated across time",
                 os.path.join(a.out_dir, f"{ds}_overview.png"))

        if a.proteins:
            idx, missing = match_proteins(names, a.proteins.split(","))
            if missing:
                print(f"  not in the step-1 protein set (filtered out or absent): {', '.join(missing)}")
        else:
            idx = []
            per = max(1, a.top // 2)
            for g in ["untreated", "treated"]:
                tg = trends[(trends.group == g)].dropna(subset=["spearman_time"])
                # well-covered proteins only; rank by |rho| * sqrt(n - 1) so small-n flukes don't win
                tg = tg[tg["n_profiles"] >= 0.5 * tg["n_profiles"].max()]
                score = tg["spearman_time"].abs() * np.sqrt(tg["n_profiles"] - 1)
                tg = tg.reindex(score.sort_values(ascending=False).index)
                for pname in tg["protein"].head(per):
                    j = int(np.flatnonzero(names == pname)[0])
                    if j not in idx:
                        idx.append(j)
            print(f"  top time-trend proteins: {', '.join(names[idx])}")
        if not idx:
            print("  no proteins to plot")
            continue
        Y = Rd if a.mode == "rel" else Ld
        label = (("change from 0 h DMSO of the same line" if ds == "mtPTDS" else "change from each condition's 6 h")
                 if a.mode == "rel" else "step-1 log2 intensity")
        filt = []
        if a.cell_lines:
            filt.append(f"lines: {a.cell_lines}")
        if a.treatments:
            filt.append(f"drugs: {a.treatments}")
        base_title = (f"{ds}: {label}" + (f" ({'; '.join(filt)})" if filt else "") +
                      ("\nmtPTDS untreated = blk/DMSO (blk inferred as no-drug control)" if ds == "mtPTDS" else ""))
        # overlay first (both groups on the same axes), then each group alone on the same y scale
        ylims = protein_panels(md, Y, names, idx, group, a.mode, base_title + "  [overlay]",
                               os.path.join(a.out_dir, f"{ds}_proteins_overlay.png"),
                               os.path.join(a.out_dir, f"{ds}_plotted_values.csv"), rng, a.max_points)
        for g in ["untreated", "treated"]:
            if (group == g).any():
                protein_panels(md, Y, names, idx, group, a.mode, base_title + f"  [{g} only]",
                               os.path.join(a.out_dir, f"{ds}_proteins_{g}.png"), None, rng,
                               a.max_points, groups=(g,), ylims=ylims)
    print(f"done: plots in {a.out_dir}")


if __name__ == "__main__":
    main()

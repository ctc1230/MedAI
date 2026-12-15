"""Step 11: plot protein intensity against time, treated vs untreated, for PTDS and mtPTDS.

Reads the step-1 output (work_dir/data.npz, meta.csv, proteins.csv). Values are turned back into
step-1 log2 intensities (z * sd_log2 + mean_log2; per-sample centring kept).

Why "change from baseline" by default
  Cell lines differ far more than time points do, and the lines present are not the same at every
  time (mtPTDS untreated "blk" exists for only a few lines). Averaging raw levels would mix line
  composition into the time curve. So each profile is compared with ITS OWN line's untreated
  baseline on the same instrument:
    PTDS    baseline = that line's untreated profile(s) at 6 h (same machine)
    mtPTDS  baseline = that line's 0 h DMSO profile(s) (same machine)
  y = log2(profile) - log2(baseline) = log2 fold change vs the line's untreated start.
  Untreated curves therefore start at 0 by construction; treated curves show the drug effect
  growing (or not) over time. --y level plots the step-1 log2 level instead.

What counts as untreated
  PTDS: treatment "untreated" (step-1 label). mtPTDS: "DMSO" (0 h) and "blk". blk is undocumented;
  step 4 infers it is a no-drug control harvested at each time point. Treat that as an inference.

Figures (work_dir/time_trajectories/)
  fig1_distance_from_baseline.png  top: per profile, RMS over proteins of the log2 change (median, IQR);
                                   bottom: the change shared across lines (averaged over series, then RMS).
                                   Treated vs untreated, one column per dataset
  fig2_proteins_<dataset>_treated.png / _untreated.png / _overlay.png
                                   selected proteins: mean log2 change (95% CI across line series)
                                   per time; treated only, untreated only, and both on the same axes
                                   (all three share one y scale)
  fig3_heatmap.png                 top proteins (largest treated change in PTDS) x time, mean log2
                                   change, treated | untreated, PTDS and mtPTDS side by side
  curves.csv, summary.txt

Usage
  python 11_time_trajectories.py --work_dir work_single
  python 11_time_trajectories.py --work_dir work_single --proteins CDK4 MKI67 --drug "#10"
Options: --proteins (substring match on protein key, e.g. a gene name), --top_k proteins chosen
automatically if none given, --drug / --cell_line (substring filters on treated rows), --y change|level.
"""
import argparse
import os

import numpy as np
import pandas as pd


def is_untreated(trt):
    t = trt.astype(str)
    return (t.str.lower().str.startswith("untreated") | t.str.lower().isin(["dmso", "blk"])).to_numpy()


def nanmean_rows(A):
    c = np.isfinite(A).sum(0)
    return np.divide(np.nansum(A, 0), c, out=np.full(A.shape[1], np.nan), where=c > 0)


def build(meta, L, dataset, y_mode):
    """Per profile: values relative to the line x machine untreated baseline (or levels)."""
    m = meta[meta.dataset == dataset].copy()
    idx = m.index.to_numpy()
    untr = is_untreated(m.treatment)
    m["group"] = np.where(untr, "untreated", "treated")
    if dataset == "PTDS":
        base_sel = untr & (m.time_h.to_numpy() == m.time_h[untr].min() if untr.any() else False)
    else:
        base_sel = untr & m.treatment.str.lower().eq("dmso").to_numpy()
    out, keep, missing = np.full((len(m), L.shape[1]), np.nan), np.zeros(len(m), bool), set()
    for key, g in m.groupby(["cell_line", "machine"]):
        rows = np.flatnonzero((m.cell_line.to_numpy() == key[0]) & (m.machine.to_numpy() == key[1]))
        b = rows[base_sel[rows]]
        if y_mode == "level":
            out[rows], keep[rows] = L[idx[rows]], True
        elif len(b):
            out[rows] = L[idx[rows]] - nanmean_rows(L[idx[b]])
            keep[rows] = True
        else:
            missing.add(f"{key[0]} @ {key[1]}")
    m["series"] = m.cell_line + "|" + m.machine.astype(str) + "|" + m.treatment.astype(str)
    return m[keep].reset_index(drop=True), out[keep], sorted(missing)


def curves(m, D, cols):
    """Mean over series per group x time, CI across series (a series = line x machine x treatment)."""
    rows = []
    for (grp, t), g in m.groupby(["group", "time_h"]):
        S = pd.DataFrame(D[g.index.to_numpy()][:, cols]).groupby(g.series.to_numpy()).mean()
        n = S.notna().sum(axis=0).to_numpy()
        mu = S.mean(axis=0).to_numpy()
        se = S.std(axis=0, ddof=1).to_numpy() / np.sqrt(np.maximum(n, 1))
        for j, c in enumerate(cols):
            rows.append({"group": grp, "time_h": t, "col": c, "mean": mu[j],
                         "ci95": 1.96 * se[j] if n[j] > 1 else np.nan, "n_series": int(n[j])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work_dir", default="work")
    ap.add_argument("--proteins", nargs="*", default=[])
    ap.add_argument("--top_k", type=int, default=12)
    ap.add_argument("--heatmap_k", type=int, default=40)
    ap.add_argument("--drug", default="", help="keep treated rows whose treatment contains this text")
    ap.add_argument("--cell_line", default="", help="keep rows whose cell line contains this text")
    ap.add_argument("--y", choices=["change", "level"], default="change")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(os.path.join(a.work_dir, "data.npz"), allow_pickle=False)
    meta = pd.read_csv(os.path.join(a.work_dir, "meta.csv"), keep_default_na=False)
    prot = pd.read_csv(os.path.join(a.work_dir, "proteins.csv"))
    X = np.where(d["mask"], d["X"], np.nan)
    L = X * prot.sd_log2.to_numpy() + prot.mean_log2.to_numpy()   # step-1 log2 intensity
    meta["time_h"] = pd.to_numeric(meta.time_h, errors="coerce")
    if a.cell_line:
        meta = meta[meta.cell_line.str.contains(a.cell_line, regex=False)]
    if a.drug:
        meta = meta[is_untreated(meta.treatment) | meta.treatment.str.contains(a.drug, regex=False)]
    out = os.path.join(a.work_dir, "time_trajectories")
    os.makedirs(out, exist_ok=True)

    data, notes = {}, []
    for ds in ("PTDS", "mtPTDS"):
        m, D, missing = build(meta, L, ds, a.y)
        if len(m):
            data[ds] = (m, D)
            notes.append(f"{ds}: {len(m)} profiles ({(m.group == 'treated').sum()} treated, "
                         f"{(m.group == 'untreated').sum()} untreated), {m.cell_line.nunique()} lines; "
                         f"times {sorted(m.time_h.unique().tolist())}")
            if missing:
                notes.append(f"  {ds}: no untreated baseline, so left out: {', '.join(missing[:20])}"
                             + (" ..." if len(missing) > 20 else ""))
            for grp in ("treated", "untreated"):
                ct = m[m.group == grp].groupby("time_h").series.nunique()
                notes.append(f"  {grp} series per time: " + ", ".join(f"{t:g}h={n}" for t, n in ct.items()))
    if not data:
        raise SystemExit("No profiles left after filtering.")

    names = prot.protein.astype(str).to_numpy()
    ylab = "log2 change vs line's untreated start" if a.y == "change" else "log2 intensity (step 1)"

    # ---- protein selection
    if a.proteins:
        sel = [j for p in a.proteins for j in np.flatnonzero(pd.Series(names).str.contains(p, case=False, regex=False))]
        sel = list(dict.fromkeys(sel))
        if not sel:
            raise SystemExit(f"None of {a.proteins} matched a protein key (e.g. {names[0]}).")
    ref_ds = "PTDS" if "PTDS" in data else next(iter(data))
    m, D = data[ref_ds]
    tr_last = (m.group == "treated") & (m.time_h == m.time_h[m.group == "treated"].max())
    un_last = (m.group == "untreated") & (m.time_h == m.time_h[m.group == "untreated"].max())
    score_t = np.abs(nanmean_rows(D[tr_last.to_numpy()])) if tr_last.any() else np.zeros(len(names))
    score_u = np.abs(nanmean_rows(D[un_last.to_numpy()])) if un_last.any() else np.zeros(len(names))
    if a.y == "level":  # rank by change between first and last time instead
        tr_first = (m.group == "treated") & (m.time_h == m.time_h[m.group == "treated"].min())
        score_t = np.abs(nanmean_rows(D[tr_last.to_numpy()]) - nanmean_rows(D[tr_first.to_numpy()]))
        score_u = np.zeros(len(names))
    score_t, score_u = np.nan_to_num(score_t), np.nan_to_num(score_u)
    if not a.proteins:
        half = a.top_k // 2
        sel = list(np.argsort(-score_t)[:a.top_k - half])
        sel += [j for j in np.argsort(-score_u) if j not in sel][:half]
    heat = list(np.argsort(-score_t)[:a.heatmap_k])

    # ---- fig 1: how far profiles move from the untreated start
    #   top row:    per profile, RMS over proteins of its change (includes replicate noise, so it never
    #               reaches 0; the untreated baseline point itself is left out because it is 0 by construction)
    #   bottom row: the change shared across line series: average the change over series first, then RMS
    #               over proteins. Noise mostly averages out, so this shows the common time trend.
    colors = {"treated": "#c2410c", "untreated": "#1240e0"}
    if a.y == "level":
        print("note: fig 1 is drawn only with --y change (distance from the line's own start)")
    fig, axes = plt.subplots(2, len(data), figsize=(6 * len(data), 7.6), squeeze=False)
    for col, (ds, (m, D)) in enumerate(data.items()):
        base_t = None
        if a.y == "change":
            ut = m[m.group == "untreated"]
            base_t = ut.time_h.min() if len(ut) else None
        rms = np.sqrt(np.nanmean(D ** 2, axis=1)) if a.y == "change" else np.nanstd(D, axis=1)
        for grp in ("treated", "untreated"):
            g = (m.group == grp).to_numpy().copy()
            if grp == "untreated" and base_t is not None:
                g &= m.time_h.to_numpy() != base_t
            if not g.any():
                continue
            t = m.time_h.to_numpy()[g]
            q = pd.Series(rms[g]).groupby(t).quantile([0.25, 0.5, 0.75]).unstack()
            ax = axes[0][col]
            ax.plot(q.index, q[0.5], "o-", color=colors[grp], label=f"{grp} (median)")
            ax.fill_between(q.index, q[0.25], q[0.75], color=colors[grp], alpha=0.15)
            shared = []
            for tt in sorted(set(t)):
                gg = m[(m.group == grp) & (m.time_h == tt)]
                S = pd.DataFrame(D[gg.index.to_numpy()]).groupby(gg.series.to_numpy()).mean().mean(axis=0)
                shared.append((tt, float(np.sqrt(np.nanmean(S.to_numpy() ** 2))), gg.series.nunique()))
            sh = np.array(shared)
            axes[1][col].plot(sh[:, 0], sh[:, 1], "o-", color=colors[grp], label=grp)
            for tt, v, n in shared:   # n series behind each point: fewer series = more leftover noise
                axes[1][col].annotate(f"n={n}", (tt, v), textcoords="offset points", xytext=(0, 6),
                                      ha="center", fontsize=7, color=colors[grp])
        axes[0][col].set_title(f"{ds}: each profile")
        axes[0][col].set_ylabel("RMS log2 change vs untreated start" if a.y == "change" else "SD across proteins")
        axes[1][col].set_title(f"{ds}: change shared across lines")
        axes[1][col].set_ylabel("RMS of mean log2 change" if a.y == "change" else "RMS of mean level")
        for ax in (axes[0][col], axes[1][col]):
            ax.set_xlabel("time (h)"); ax.grid(alpha=0.3); ax.legend(frameon=False)
    if a.y == "change":
        fig.text(0.01, 0.01, "Top: includes replicate noise; untreated baseline point omitted (0 by construction). "
                 "Bottom: change averaged over n line series before RMS;\n"
                 "fewer series leave more noise in, so compare points with similar n. Band = interquartile range.", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if a.y == "change":
        fig.savefig(os.path.join(out, "fig1_distance_from_baseline.png"), dpi=150)
    plt.close(fig)

    # ---- fig 2: selected protein curves, per dataset: treated only, untreated only, and both overlaid
    allc = []
    for ds, (m, D) in data.items():
        c = curves(m, D, sel); c["dataset"] = ds; allc.append(c)
        lo = np.nanmin((c["mean"] - c.ci95.fillna(0)).to_numpy()) if len(c) else -1
        hi = np.nanmax((c["mean"] + c.ci95.fillna(0)).to_numpy()) if len(c) else 1
        pad = 0.05 * (hi - lo if hi > lo else 1)
        for tag, groups in (("treated", ["treated"]), ("untreated", ["untreated"]), ("overlay", ["treated", "untreated"])):
            n = len(sel); ncol = min(4, n); nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.9 * nrow), squeeze=False)
            for k, j in enumerate(sel):
                ax = axes[k // ncol][k % ncol]
                for grp in groups:
                    cc = c[(c.col == j) & (c.group == grp)].sort_values("time_h")
                    if len(cc):
                        ax.errorbar(cc.time_h, cc["mean"], yerr=cc.ci95, fmt="o-", ms=3, capsize=2,
                                    color=colors[grp], label=grp)
                if a.y == "change":
                    ax.axhline(0, color="grey", lw=0.6)
                ax.set_ylim(lo - pad, hi + pad)   # same scale in all three figures, so they compare
                ax.set_title(names[j], fontsize=9); ax.grid(alpha=0.3); ax.tick_params(labelsize=8)
            for k in range(n, nrow * ncol):
                axes[k // ncol][k % ncol].axis("off")
            axes[0][0].legend(fontsize=7, frameon=False)
            fig.supxlabel("time (h)"); fig.supylabel(ylab)
            what = "treated and untreated overlaid" if tag == "overlay" else f"{tag} only"
            fig.suptitle(f"{ds}: selected proteins, {what} (mean over line series, 95% CI)", fontsize=11)
            fig.tight_layout(); fig.savefig(os.path.join(out, f"fig2_proteins_{ds}_{tag}.png"), dpi=150)
            plt.close(fig)

    # ---- fig 3: heatmap
    blocks, labels = [], []
    for ds, (m, D) in data.items():
        c = curves(m, D, heat)
        for grp in ("treated", "untreated"):
            cg = c[c.group == grp]
            for t in sorted(cg.time_h.unique()):
                v = cg[cg.time_h == t].set_index("col")["mean"].reindex(heat).to_numpy()
                blocks.append(v); labels.append(f"{ds} {grp[:2]} {t:g}h")
    H = np.array(blocks).T
    lim = np.nanpercentile(np.abs(H), 98) if np.isfinite(H).any() else 1
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * H.shape[1] + 3), max(4, 0.22 * len(heat) + 1.5)))
    im = ax.imshow(H, aspect="auto", cmap="RdBu_r", vmin=-lim if a.y == "change" else None,
                   vmax=lim if a.y == "change" else None)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(heat))); ax.set_yticklabels(names[heat], fontsize=7)
    fig.colorbar(im, ax=ax, label=ylab, shrink=0.6)
    ax.set_title(f"Top {len(heat)} proteins by treated change in {ref_ds} (tr = treated, un = untreated)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_heatmap.png"), dpi=150); plt.close(fig)

    cur = pd.concat(allc, ignore_index=True)
    cur.insert(0, "protein", names[cur.col.to_numpy()])
    cur.drop(columns="col").to_csv(os.path.join(out, "curves.csv"), index=False)
    txt = [f"y = {ylab}", *notes, "", "Proteins plotted (fig 2): " + ", ".join(names[sel]),
           "Untreated = PTDS 'untreated', mtPTDS 'DMSO' (0 h) and 'blk' (inferred no-drug control).",
           "Descriptive only: no tests; CI is across line series and assumes they are independent."]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt)); print(f"figures in {out}")


if __name__ == "__main__":
    main()

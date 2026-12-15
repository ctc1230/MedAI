"""Step 7: variance partition. How much of each protein's variation comes from time, drug, cell line,
instrument, and what is left over (residual)? This quantifies "how small is the time signal".

Input: the step-1 output (<work_dir>/data.npz, <work_dir>/meta.csv). PTDS profiles at 6/24/48 h only.
Nothing is trained, so all PTDS splits (train/val/test) are used.

METHOD (per protein, using only the profiles where that protein was measured)
Fit a linear model with one-hot factors, adding them in this fixed order:
    instrument -> cell line -> drug -> time -> time x cell line -> time x drug -> residual
Each factor's share = the extra fraction of variance it explains when it is added (sequential, "type I").
Shares sum to 1 per protein. Nuisance factors go first, so time only gets credit for what instrument,
cell line and drug cannot already explain: a deliberately conservative estimate for time.
    time            = the time effect shared by all drugs and cell lines (e.g. culture time / cell density)
    time x cell line= timing that differs by cell line
    time x drug     = timing that differs by drug (the drug-specific response over time)
"drug" means the treatment label from step 1 (untreated controls count as one treatment).

CHANCE LEVEL
A factor with many levels explains some variance even on pure noise. Two references are reported:
  - chance if pure noise = (factor's degrees of freedom) / (n - 1); an upper bound, because most
    variance is not noise. Use it only as a rough guide.
  - a permutation null: time labels shuffled WITHIN each condition (cell line + treatment), which keeps
    the design but breaks any real link between profile and time. Repeated --n_perm times.
"time-related" = time + time x cell line + time x drug; its excess over the permutation null is the
real time signal.

EXTRA CHECKS
  - controls only: the same partition on untreated profiles (instrument -> cell line -> time). A clear
    time share here means time is partly culture time, not drug response.
  - PCA view: for the top --n_pcs principal components, how much of each component is time-related.
    Tests the idea that time lives in low-variance directions (PCA-10 classified time at chance).

Outputs in <work_dir>/variance_partition/:
  variance_partition.txt       summary (read this first)
  per_protein_shares.csv       every protein's shares, sorted by time-related share beyond chance
  per_pc_shares.csv            shares for the top principal components
  variance_partition.png       stacked bar of mean shares + distribution of the time share

Usage:
  python 07_variance_partition.py --work_dir work [--treated_only] [--n_perm 3] [--fast] [--max_proteins 0]
Run time grows with the number of distinct missing patterns and with --n_perm; try --max_proteins 300
or --fast first to gauge it.
"""
import argparse
import os

import numpy as np
import pandas as pd

TIMES = np.array([6.0, 24.0, 48.0])
FACTORS = ["instrument", "cell_line", "drug", "time", "time_x_cell_line", "time_x_drug"]
TIME_PARTS = ["time", "time_x_cell_line", "time_x_drug"]


def dummies(values, drop_first=True):
    """One-hot columns for a categorical vector (first level dropped, the intercept covers it)."""
    v = pd.Series(np.asarray(values).astype(str))
    D = pd.get_dummies(v, drop_first=drop_first).to_numpy(dtype=np.float64)
    return D


def build_blocks(meta, time_labels):
    """Design-matrix blocks in the fixed order of FACTORS."""
    t = np.asarray(time_labels, dtype=str)
    return {
        "instrument": dummies(meta["machine"]),
        "cell_line": dummies(meta["cell_line"]),
        "drug": dummies(meta["treatment"]),
        "time": dummies(t),
        "time_x_cell_line": dummies(np.char.add(np.char.add(t, "|"), meta["cell_line"].to_numpy(dtype=str))),
        "time_x_drug": dummies(np.char.add(np.char.add(t, "|"), meta["treatment"].to_numpy(dtype=str))),
    }


def seq_shares_multi(Y, blocks, order):
    """Sequential variance shares for several responses at once (columns of Y, no missing values)."""
    n = Y.shape[0]
    Yc = Y - Y.mean(0)
    tss = (Yc ** 2).sum(0)
    X = np.ones((n, 1))
    prev = tss.copy()
    out = {}
    for name in order:
        B = blocks[name]
        if B.shape[1]:
            X = np.concatenate([X, B], 1)
        # Always fit: a design with as many columns as rows can still be rank-deficient
        # and leave a nonzero residual, so never assume a perfect fit from the shape alone.
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        r = ((Y - X @ beta) ** 2).sum(0)
        out[name] = np.maximum(prev - r, 0.0)
        prev = np.minimum(prev, r)
    out["residual"] = prev
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: np.where(tss > 0, v / tss, np.nan) for k, v in out.items()}


def chance_shares(blocks, order, rows):
    """Share a factor would get if the data were pure noise: rank it adds / (n - 1).
    Only a rough guide: real data are not pure noise, so trust the permutation null instead."""
    n = int(rows.sum())
    X = np.ones((n, 1))
    rank_prev = 1
    out = {}
    for name in order:
        B = blocks[name][rows]
        if B.shape[1]:
            X = np.concatenate([X, B], 1)
        r = np.linalg.matrix_rank(X)   # actual rank, not assumed full from the shape
        out[name] = (r - rank_prev) / max(n - 1, 1)
        rank_prev = r
    return out


def partition(Y, M, blocks, order, min_obs, desc=""):
    """Sequential shares for every column of Y, using only its measured rows (M).
    Proteins with the same missing pattern share one fit, so this is fast when many proteins are
    measured in the same profiles (in --fast mode everything is one fit)."""
    cols = order + ["residual"]
    res = {c: np.full(Y.shape[1], np.nan) for c in cols}
    keys = np.packbits(M, axis=0).T
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    groups = np.unique(inv)
    for gi, g in enumerate(groups):
        js = np.where(inv == g)[0]
        rows = M[:, js[0]]
        if rows.sum() < min_obs:
            continue
        bl = {k: v[rows] for k, v in blocks.items()}
        bl = {k: v[:, v.any(0)] for k, v in bl.items()}   # levels absent among these rows
        sh = seq_shares_multi(Y[np.ix_(rows, js)], bl, order)
        for c in cols:
            res[c][js] = sh[c]
        if desc and (gi + 1) % 200 == 0:
            print(f"  {desc}: {gi + 1}/{len(groups)} missing patterns", flush=True)
    return res


def to_frame(res, names, order):
    df = pd.DataFrame({c: res[c] for c in order + ["residual"]})
    df.insert(0, "feature", names)
    return df


def shuffle_time_within(groups, labels, rng):
    """Shuffle time labels within each group (condition), keeping the design."""
    out = labels.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        out[idx] = labels[rng.permutation(idx)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="work")
    ap.add_argument("--treated_only", action="store_true", help="drop untreated controls from the main partition")
    ap.add_argument("--min_obs", type=int, default=30, help="minimum measured profiles to analyse a protein")
    ap.add_argument("--n_perm", type=int, default=3, help="permutations for the time null (0 = skip)")
    ap.add_argument("--n_pcs", type=int, default=50, help="principal components for the PCA view (0 = skip)")
    ap.add_argument("--max_proteins", type=int, default=0, help="analyse only the first N proteins (0 = all; for a quick run)")
    ap.add_argument("--fast", action="store_true",
                    help="treat missing values as 0 (the training mean, as step 5 does) so all proteins share one "
                         "fit; much faster, but shrinks variance and lets missingness count as signal")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    out = os.path.join(a.work_dir, "variance_partition")
    os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(a.work_dir, "data.npz"))
    meta = pd.read_csv(os.path.join(a.work_dir, "meta.csv"), keep_default_na=False)
    meta["time_h"] = pd.to_numeric(meta["time_h"], errors="coerce")
    X, M = d["X"].astype(np.float64), d["mask"].astype(bool)
    prot_path = os.path.join(a.work_dir, "proteins.csv")
    names = (pd.read_csv(prot_path)["protein"].astype(str).values if os.path.exists(prot_path)
             else np.array([f"protein_{i}" for i in range(X.shape[1])]))

    trt = meta["treatment"].astype(str)
    is_ctrl = (trt.str.startswith("untreated") | trt.eq("DMSO")).values
    tlab = np.full(len(meta), -1)
    for k, t in enumerate(TIMES):
        tlab[np.isclose(meta["time_h"].values, t)] = k
    base = (meta["dataset"] == "PTDS").values & (tlab >= 0)
    use = base & (~is_ctrl if a.treated_only else True)

    if a.max_proteins:
        X, M, names = X[:, :a.max_proteins], M[:, :a.max_proteins], names[:a.max_proteins]
    if a.fast:
        X, M = np.where(M, X, 0.0), np.ones_like(M, bool)
    Xu, Mu, mu = X[use], M[use], meta[use].reset_index(drop=True)
    tu = tlab[use]
    cond = (mu["cell_line"].astype(str) + "|" + mu["treatment"].astype(str)).values
    lines = ["Variance partition of PTDS protein profiles (6/24/48 h)",
             f"profiles: {use.sum()} ({'drug-treated only' if a.treated_only else 'treated + untreated'}), "
             f"proteins: {X.shape[1]}, cell lines: {mu['cell_line'].nunique()}, "
             f"treatments: {mu['treatment'].nunique()}, instruments: {mu['machine'].nunique()}",
             f"profiles per time [6, 24, 48 h]: {np.bincount(tu, minlength=3).tolist()}",
             "order: " + " -> ".join(FACTORS) + " -> residual",
             "missing values: " + ("set to 0 (--fast)" if a.fast else "each protein uses only its measured profiles"), ""]

    # ---------- main partition ----------
    print("main partition ...", flush=True)
    blocks = build_blocks(mu, tu)
    df = to_frame(partition(Xu, Mu, blocks, FACTORS, a.min_obs, "proteins"), names, FACTORS)
    df["time_related"] = df[TIME_PARTS].sum(axis=1)
    ch = chance_shares(blocks, FACTORS, np.ones(len(mu), bool))
    ch["time_related"] = sum(ch[k] for k in TIME_PARTS)

    # ---------- permutation null for time ----------
    null = []
    for p in range(a.n_perm):
        print(f"permutation {p + 1}/{a.n_perm} ...", flush=True)
        tp = shuffle_time_within(cond, tu, rng)
        dn = to_frame(partition(Xu, Mu, build_blocks(mu, tp), FACTORS, a.min_obs), names, FACTORS)
        null.append(dn[TIME_PARTS].sum(axis=1).values)
    if null:
        null = np.vstack(null)
        df["time_related_null"] = np.nanmean(null, 0)
        df["time_related_beyond_null"] = df["time_related"] - df["time_related_null"]
    else:
        df["time_related_beyond_null"] = df["time_related"] - ch["time_related"]

    ok = df["residual"].notna()
    show = FACTORS + ["residual", "time_related"]
    summ = pd.DataFrame({"mean share": df.loc[ok, show].mean(), "median share": df.loc[ok, show].median(),
                         "chance if pure noise": pd.Series(ch).reindex(show)})
    if len(null):
        summ.loc["time_related", "permutation null (mean)"] = float(np.nanmean(null))
    lines += [f"proteins analysed: {ok.sum()} (>= {a.min_obs} measured profiles)", "",
              "Average share of each protein's variance (rows sum to ~1 over the factors + residual):",
              summ.round(4).to_string(), ""]
    tb = df.loc[ok, "time_related_beyond_null"]
    lines += ["Time-related share beyond " + ("the permutation null" if len(null) else "chance") + " per protein:",
              f"  mean {tb.mean():.4f}, median {tb.median():.4f}, 90th percentile {tb.quantile(.9):.4f}",
              f"  proteins with > 5% beyond null: {(tb > .05).sum()}, > 10%: {(tb > .10).sum()}, "
              f"> 20%: {(tb > .20).sum()}", ""]
    top = df.loc[ok].sort_values("time_related_beyond_null", ascending=False)
    lines += ["Top 25 proteins by time-related share beyond null:",
              top.head(25)[["feature", "time", "time_x_cell_line", "time_x_drug", "time_related_beyond_null",
                            "drug", "cell_line", "residual"]].round(3).to_string(index=False), ""]
    df.sort_values("time_related_beyond_null", ascending=False).to_csv(
        os.path.join(out, "per_protein_shares.csv"), index=False)

    # ---------- controls only: is time just culture time? ----------
    cu = base & is_ctrl
    if cu.sum() >= a.min_obs:
        print("controls-only partition ...", flush=True)
        mc = meta[cu].reset_index(drop=True)
        bc = build_blocks(mc, tlab[cu])
        order_c = ["instrument", "cell_line", "time"]
        dc = to_frame(partition(X[cu], M[cu], bc, order_c, max(10, a.min_obs // 3)), names, order_c)
        chc = chance_shares(bc, order_c, np.ones(int(cu.sum()), bool))
        lines += [f"Untreated controls only ({cu.sum()} profiles): instrument -> cell line -> time -> residual",
                  pd.DataFrame({"mean share": dc[order_c + ["residual"]].mean(),
                                "chance if pure noise": pd.Series(chc).reindex(order_c + ["residual"])}).round(4).to_string(),
                  "  A time share well above chance here means part of the 'time' signal is culture time",
                  "  (cells growing, medium ageing), not the drug acting.", ""]
    else:
        lines += [f"Untreated controls only: too few profiles ({cu.sum()}), skipped.", ""]

    # ---------- PCA view ----------
    if a.n_pcs:
        print("PCA view ...", flush=True)
        Z = np.where(Mu, Xu, 0.0)  # missing = 0 = the training mean, as in step 5
        Z = Z - Z.mean(0)
        k = min(a.n_pcs, min(Z.shape) - 1)
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        pcs = U[:, :k] * S[:k]
        var_frac = S[:k] ** 2 / (S ** 2).sum()
        dp = to_frame(partition(pcs, np.ones_like(pcs, bool), blocks, FACTORS, 3),
                      [f"PC{i + 1}" for i in range(k)], FACTORS)
        dp["time_related"] = dp[TIME_PARTS].sum(axis=1)
        dp.insert(1, "fraction_of_total_variance", var_frac)
        dp.to_csv(os.path.join(out, "per_pc_shares.csv"), index=False)
        lines += [f"PCA view (top {k} components of the zero-filled profiles):",
                  "  how much of each component is time-related vs drug / cell line / instrument",
                  dp[["feature", "fraction_of_total_variance", "instrument", "cell_line", "drug",
                      "time_related", "residual"]].head(min(k, 20)).round(3).to_string(index=False),
                  f"  time-related share, PCs 1-10 (variance-weighted): "
                  f"{np.average(dp['time_related'][:10], weights=var_frac[:10]):.4f}",
                  f"  time-related share, PCs 11-{k} (variance-weighted): "
                  f"{np.average(dp['time_related'][10:k], weights=var_frac[10:k]) if k > 10 else float('nan'):.4f}",
                  ""]

    lines += ["How to read:",
              "  - 'time' + 'time x cell line' + 'time x drug' = everything that changes with time.",
              "  - Compare it with its permutation null: only the excess is real time signal. The 'chance if",
              "    pure noise' column overstates chance (most variance is not noise); trust the null.",
              "  - If the time-related share is small on average but large for a minority of proteins,",
              "    the signal is real but concentrated: a reconstruction objective will under-weight it.",
              "  - If time is small in the top PCs but larger in later ones, time lives in low-variance",
              "    directions, which is why PCA-10 and 10-d latents miss it."]
    open(os.path.join(out, "variance_partition.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------- figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
        means = df.loc[ok, FACTORS + ["residual"]].mean()
        left = 0
        for name, v in means.items():
            axs[0].barh([0], [v], left=left, label=f"{name} {v:.1%}")
            left += v
        axs[0].set_yticks([]); axs[0].set_xlim(0, 1)
        axs[0].set_xlabel("mean share of a protein's variance")
        axs[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.25), ncol=3)
        axs[0].set_title("Where protein variation comes from (PTDS)")
        axs[1].hist(df.loc[ok, "time_related"], bins=50, alpha=.7, label="time-related share")
        if "time_related_null" in df:
            axs[1].hist(df.loc[ok, "time_related_null"], bins=50, alpha=.5, label="permutation null")
        axs[1].set_xlabel("share of protein variance"); axs[1].set_ylabel("proteins")
        axs[1].legend(frameon=False); axs[1].set_title("Time-related share per protein")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "variance_partition.png"), dpi=150)
    except Exception as e:  # plotting must never hide the results
        print(f"note: figure skipped ({e})")


if __name__ == "__main__":
    main()

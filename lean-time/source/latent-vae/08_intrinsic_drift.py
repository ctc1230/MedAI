"""Step 8: is there an intrinsic flow? Untreated PTDS profiles at 6, 24 and 48 h.

Four questions, all from the step-1 output (<work_dir>/data.npz, meta.csv); nothing is trained.

  Q2  Do untreated proteomes change over time?   (does f_intrinsic exist at all)
      (a) beyond noise: the time share of untreated variation within each cell line, against a
          null where time labels are shuffled among that line's untreated profiles (shuffled only
          within the same instrument, so instrument cannot fake a time effect)
      (b) directional: is 6 -> 24 -> 48 h a path, or jitter? Cosine between the two steps
          (6->24, 24->48) and straightness |6->48| / (|6->24| + |24->48|)
      (c) not technical: how time lines up with instrument and control batch among untreated profiles
      plus a per-protein test (cell line + time, BH-corrected) and a list of the proteins that drift most
  A1  How big is the drift compared with drug effects?
      drift(t)        = untreated(t) - untreated(6 h), per cell line
      drug effect(t)  = treated(t) - untreated(t), time-matched, per cell line x drug
      ratio = size of drift / median size of drug effects, at 24 h and 48 h
  A2  Is the drift shared across cell lines?
      cosine similarity of drift vectors between every pair of lines, against the same with shuffled time,
      and the fraction of drift explained by the average drift over lines (1 = all lines drift alike)
  A4  Does ignoring the drift distort drug effects?
      time-matched effect  e_tm   = treated(t) - untreated(t)
      early-baseline effect e_base = treated(t) - untreated(6 h)   (6 h stands in for the missing 0 h)
      The two differ exactly by the drift. Reported: correlation of e_tm and e_base over proteins, the
      share of e_base that is drift, and how many of the top-changed proteins change rank or sign.

Units: profiles are z-scored per protein in step 1, so "size" is the root-mean-square change per protein,
in units of that protein's spread across PTDS training profiles. Each comparison uses only the proteins
measured in both profiles.

Note: step 1 averages replicates (per cell line x treatment x time x instrument), so each line has only a
few untreated profiles per time point. Within-time spread therefore mostly reflects instrument and batch
differences, and the per-line permutation test has limited power; the pooled tests across 18 lines carry
most of the evidence.

Outputs in <work_dir>/intrinsic_drift/:
  intrinsic_drift.txt        summary (read this first)
  per_line.csv               per cell line: profiles, time share + permutation p, step sizes, directionality
  per_protein_drift.csv      per protein: drift test (F, q) and mean change 6->24, 6->48, 24->48
  drift_vs_drug.csv          per line x drug x time: drug-effect size, drift size, e_tm vs e_base comparison
  line_similarity.csv        pairwise cosine of drift vectors between lines

Usage:
  python 08_intrinsic_drift.py --work_dir work [--n_perm 1000] [--top_k 100]
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

TIMES = [6.0, 24.0, 48.0]


def centroid(A):
    """Mean profile over rows, ignoring missing values (NaN where a protein is never measured)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(A, axis=0)


def rms(v):
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else np.nan


def cosine(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    a, b = a[ok], b[ok]
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else np.nan


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def time_share(X, t):
    """Fraction of total variation (over proteins, ignoring NaN) explained by time-point centroids."""
    tot, betw = 0.0, 0.0
    grand = centroid(X)
    for tt in np.unique(t):
        c = centroid(X[t == tt])
        d = (c - grand) ** 2
        n_obs = np.isfinite(X[t == tt]).sum(0)
        betw += np.nansum(n_obs * d)
    tot = np.nansum((X - grand) ** 2)
    return betw / tot if tot > 0 else np.nan


def shuffle_within(t, strata, rng):
    out = t.copy()
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        out[idx] = t[rng.permutation(idx)]
    return out


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = np.empty_like(o); r[o] = np.arange(1, len(pv) + 1)
    qq = pv * len(pv) / r
    qs = np.minimum.accumulate(qq[o][::-1])[::-1]
    tmp = np.empty_like(qq); tmp[o] = np.minimum(qs, 1)
    q[ok] = tmp
    return q


def protein_drift_test(X, line, t):
    """Per protein: F test of time after cell line (two nested linear models), observed rows only."""
    L = pd.get_dummies(pd.Series(line), drop_first=True).to_numpy(float)
    T = pd.get_dummies(pd.Series(t.astype(str)), drop_first=True).to_numpy(float)
    one = np.ones((len(t), 1))
    F, P = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j])
        if ok.sum() < 12:
            continue
        y = X[ok, j]
        A0 = np.concatenate([one[ok], L[ok]], 1); A0 = A0[:, A0.any(0)]
        A1 = np.concatenate([A0, T[ok]], 1); A1 = A1[:, A1.any(0)]
        r0 = y - A0 @ np.linalg.lstsq(A0, y, rcond=None)[0]
        r1 = y - A1 @ np.linalg.lstsq(A1, y, rcond=None)[0]
        rk0, rk1 = np.linalg.matrix_rank(A0), np.linalg.matrix_rank(A1)
        df1, df2 = rk1 - rk0, ok.sum() - rk1
        if df1 < 1 or df2 < 1:
            continue
        rss0, rss1 = r0 @ r0, r1 @ r1
        if rss1 <= 0:
            continue
        F[j] = ((rss0 - rss1) / df1) / (rss1 / df2)
        P[j] = f_dist.sf(F[j], df1, df2)
    return F, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="work")
    ap.add_argument("--n_perm", type=int, default=1000, help="permutations for the time-share null")
    ap.add_argument("--top_k", type=int, default=100, help="top-changed proteins compared in A4")
    ap.add_argument("--min_profiles", type=int, default=2, help="untreated profiles needed per line x time")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    out = os.path.join(a.work_dir, "intrinsic_drift")
    os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(a.work_dir, "data.npz"))
    meta = pd.read_csv(os.path.join(a.work_dir, "meta.csv"), keep_default_na=False)
    meta["time_h"] = pd.to_numeric(meta["time_h"], errors="coerce")
    X = np.where(d["mask"], d["X"], np.nan).astype(np.float64)
    prot_path = os.path.join(a.work_dir, "proteins.csv")
    names = (pd.read_csv(prot_path)["protein"].astype(str).values if os.path.exists(prot_path)
             else np.array([f"protein_{i}" for i in range(X.shape[1])]))

    trt = meta["treatment"].astype(str)
    ptds = (meta["dataset"] == "PTDS").values & meta["time_h"].isin(TIMES).values
    is_ctrl = (trt.str.startswith("untreated") | trt.eq("DMSO")).values
    U = ptds & is_ctrl
    T = ptds & ~is_ctrl
    mu = meta[U].reset_index(drop=True)
    XU = X[U]
    tU = mu["time_h"].values
    lines_all = sorted(mu["cell_line"].astype(str).unique())
    batch_col = "control_batch" if "control_batch" in mu else None
    strata = (mu["machine"].astype(str) + ("|" + mu[batch_col].astype(str) if batch_col else "")).values

    L = ["Intrinsic drift in untreated PTDS profiles (6, 24, 48 h)",
         f"untreated profiles: {U.sum()} in {len(lines_all)} cell lines "
         f"(raw samples behind them: {int(mu['n_samples'].sum()) if 'n_samples' in mu else 'n/a'}); "
         f"treated profiles: {T.sum()}",
         "sizes are RMS change per protein, in units of each protein's spread across PTDS training profiles", ""]

    # ---------- Q2(c): is time tangled with instrument / batch among untreated profiles? ----------
    L.append("Q2(c) Untreated profiles by time and instrument (a time effect should not be an instrument effect):")
    L.append(pd.crosstab(mu["machine"], mu["time_h"]).to_string())
    if batch_col:
        L.append(pd.crosstab(mu[batch_col].replace("", "(none)"), mu["time_h"]).to_string())
    L.append("")

    # ---------- per line: Q2(a) time share + permutation, Q2(b) directionality, drift vectors ----------
    rows, cents, drifts = [], {}, {}
    for ln in lines_all:
        m = (mu["cell_line"].astype(str) == ln).values
        Xl, tl, sl = XU[m], tU[m], strata[m]
        counts = {t: int((tl == t).sum()) for t in TIMES}
        row = {"cell_line": ln, **{f"n_{int(t)}h": counts[t] for t in TIMES}}
        if min(counts.values()) < 1:
            row["note"] = "missing a time point"
            rows.append(row)
            continue
        c = {t: centroid(Xl[tl == t]) for t in TIMES}
        cents[ln] = c
        v1, v2, v3 = c[24.0] - c[6.0], c[48.0] - c[24.0], c[48.0] - c[6.0]
        drifts[ln] = {"6->24": v1, "24->48": v2, "6->48": v3}
        row.update({"step_6_24": rms(v1), "step_24_48": rms(v2), "step_6_48": rms(v3),
                    "cos_steps": cosine(v1, v2)})
        n1, n2, n3 = (np.linalg.norm(v[np.isfinite(v1) & np.isfinite(v2) & np.isfinite(v3)]) for v in (v1, v2, v3))
        row["straightness"] = float(n3 / (n1 + n2)) if (n1 + n2) > 0 else np.nan
        # within-time spread (noise yardstick): RMS distance of profiles to their own time centroid
        spread = [rms(Xl[i] - c[tl[i]]) for i in range(len(tl))]
        row["within_time_spread"] = float(np.nanmean(spread)) if min(counts.values()) >= 2 else np.nan
        row["step_6_48_over_spread"] = row["step_6_48"] / row["within_time_spread"] if row["within_time_spread"] else np.nan
        share = time_share(Xl, tl)
        row["time_share"] = share
        if min(counts.values()) >= a.min_profiles and a.n_perm:
            null = np.array([time_share(Xl, shuffle_within(tl, sl, rng)) for _ in range(a.n_perm)])
            row["time_share_null_mean"] = float(np.nanmean(null))
            row["perm_p"] = float((1 + np.sum(null >= share)) / (1 + a.n_perm))
            row["distinct_shuffles"] = len({tuple(shuffle_within(tl, sl, rng)) for _ in range(200)})
        rows.append(row)
    per_line = pd.DataFrame(rows)
    per_line.to_csv(os.path.join(out, "per_line.csv"), index=False)

    # pooled permutation: sum of per-line time shares, time shuffled within line x instrument
    if a.n_perm:
        pooled_obs, pooled_null = 0.0, np.zeros(a.n_perm)
        for ln in cents:
            m = (mu["cell_line"].astype(str) == ln).values
            Xl, tl, sl = XU[m], tU[m], strata[m]
            pooled_obs += time_share(Xl, tl)
            for k in range(a.n_perm):
                pooled_null[k] += time_share(Xl, shuffle_within(tl, sl, rng))
        pooled_p = (1 + np.sum(pooled_null >= pooled_obs)) / (1 + a.n_perm)
    show = [c for c in ["cell_line", "n_6h", "n_24h", "n_48h", "time_share", "time_share_null_mean", "perm_p",
                        "step_6_24", "step_24_48", "step_6_48", "within_time_spread", "step_6_48_over_spread",
                        "cos_steps", "straightness", "distinct_shuffles"] if c in per_line]
    L += ["Q2(a,b) Per cell line (time_share = share of untreated variation explained by time;",
          "  null = same with time shuffled within instrument/batch; cos_steps > 0 and straightness near 1 = a",
          "  consistent direction; cos_steps < 0 = it goes out and comes back):",
          per_line[show].round(3).to_string(index=False), ""]
    if a.n_perm:
        L += [f"Q2(a) pooled over {len(cents)} lines: summed time share {pooled_obs:.3f} vs null "
              f"{pooled_null.mean():.3f} (95th pct {np.quantile(pooled_null, .95):.3f}), permutation p = {pooled_p:.4f}",
              f"  lines with p < 0.05: {(per_line.get('perm_p', pd.Series(dtype=float)) < .05).sum()} of {len(cents)}"
              " (few profiles per line, so per-line power is low; the pooled test is the main one)", ""]

    # ---------- Q2 per protein: time effect after cell line, BH ----------
    F, P = protein_drift_test(XU, mu["cell_line"].astype(str).values, tU)
    q = bh(P)
    mean_step = {}
    for k in ["6->24", "24->48", "6->48"]:
        stack = np.vstack([drifts[ln][k] for ln in drifts]) if drifts else np.full((1, X.shape[1]), np.nan)
        mean_step[k] = centroid(stack)
    pp = pd.DataFrame({"protein": names, "F_time": F, "p": P, "q": q,
                       "mean_change_6_24": mean_step["6->24"], "mean_change_24_48": mean_step["24->48"],
                       "mean_change_6_48": mean_step["6->48"]})
    sig = pp["q"] < 0.05
    mono = np.sign(pp["mean_change_6_24"]) == np.sign(pp["mean_change_24_48"])
    pp["pattern"] = np.where(~sig, "", np.where(mono, "monotonic", "turns at 24 h"))
    pp.sort_values("p").to_csv(os.path.join(out, "per_protein_drift.csv"), index=False)
    tested = pp["p"].notna().sum()
    L += [f"Q2 per protein (time after cell line, BH q < 0.05): {int(sig.sum())} of {tested} proteins drift "
          f"({sig.sum() / max(tested, 1):.1%}); of these {int((sig & mono).sum())} monotonic, "
          f"{int((sig & ~mono).sum())} turn at 24 h",
          "  top 20 drifting proteins:",
          pp.sort_values("p").head(20)[["protein", "F_time", "q", "mean_change_6_24", "mean_change_24_48",
                                        "pattern"]].round(4).to_string(index=False), ""]

    # ---------- A2: is the drift shared across lines? ----------
    sim_rows = []
    for k in ["6->24", "24->48", "6->48"]:
        for l1, l2 in itertools.combinations(sorted(drifts), 2):
            sim_rows.append({"step": k, "line_a": l1, "line_b": l2, "cosine": cosine(drifts[l1][k], drifts[l2][k])})
    sim = pd.DataFrame(sim_rows)
    sim.to_csv(os.path.join(out, "line_similarity.csv"), index=False)
    # null: drift vectors from time-shuffled untreated profiles
    null_cos = []
    for _ in range(min(50, a.n_perm) if a.n_perm else 0):
        dn = {}
        for ln in drifts:
            m = (mu["cell_line"].astype(str) == ln).values
            Xl, sl = XU[m], strata[m]
            tl = shuffle_within(tU[m], sl, rng)
            if min((tl == t).sum() for t in TIMES) < 1:
                continue
            dn[ln] = centroid(Xl[tl == 48.0]) - centroid(Xl[tl == 6.0])
        null_cos += [cosine(dn[x], dn[y]) for x, y in itertools.combinations(sorted(dn), 2)]
    L.append("A2 Is the drift shared across cell lines? (pairwise cosine of drift vectors; 0 = unrelated, 1 = same)")
    for k in ["6->24", "24->48", "6->48"]:
        s = sim.loc[sim["step"] == k, "cosine"]
        L.append(f"  {k}: median cosine {s.median():.3f} (IQR {s.quantile(.25):.3f} to {s.quantile(.75):.3f})")
    if null_cos:
        L.append(f"  null (time shuffled), 6->48: median cosine {np.nanmedian(null_cos):.3f}")
    if drifts:
        D = np.vstack([drifts[ln]["6->48"] for ln in drifts])
        ok = np.isfinite(D).all(0)
        if ok.sum() > 10:
            Dm = D[:, ok]
            shared = 1 - ((Dm - Dm.mean(0)) ** 2).sum() / (Dm ** 2).sum()
            L.append(f"  share of 6->48 drift explained by the average drift over lines: {shared:.3f} "
                     f"({ok.sum()} proteins measured in every line's centroids)")
    L.append("")

    # ---------- A1 + A4: drift vs drug effect, and distortion when the drift is ignored ----------
    mt = meta[T].reset_index(drop=True)
    XT = X[T]
    groups = [(ln, drug, g) for (ln, drug), g in
              mt.groupby([mt["cell_line"].astype(str), mt["treatment"].astype(str)]) if ln in cents]

    def effect_rows(cset):
        rows = []
        for ln, drug, g in groups:
            if ln not in cset:
                continue
            c = cset[ln]
            for t in [6.0, 24.0, 48.0]:
                idx = g.index[g["time_h"].values == t]
                if len(idx) == 0:
                    continue
                tr = centroid(XT[idx])
                e_tm, e_base, drift = tr - c[t], tr - c[6.0], c[t] - c[6.0]
                r = {"cell_line": ln, "drug": drug, "time_h": t, "effect_size": rms(e_tm), "drift_size": rms(drift)}
                if t != 6.0:
                    ok = np.isfinite(e_tm) & np.isfinite(e_base)
                    r["corr_tm_base"] = corr(e_tm, e_base)
                    denom = np.nansum(e_base[ok] ** 2)
                    r["drift_share_of_base"] = float(np.nansum(drift[ok] ** 2) / denom) if denom > 0 else np.nan
                    k = min(a.top_k, int(ok.sum()))
                    if k >= 10:
                        top_tm = set(np.argsort(-np.abs(np.where(ok, e_tm, 0)))[:k])
                        top_b = set(np.argsort(-np.abs(np.where(ok, e_base, 0)))[:k])
                        r["top_overlap"] = len(top_tm & top_b) / k
                        both = np.array(sorted(top_tm | top_b))
                        r["sign_flips_in_top"] = int((np.sign(e_tm[both]) != np.sign(e_base[both])).sum())
                rows.append(r)
        return pd.DataFrame(rows)

    def summarise(dd):
        out_ = {}
        for t in [24.0, 48.0]:
            s = dd[dd["time_h"] == t]
            if not len(s):
                continue
            per_ln = s.groupby("cell_line").agg(drift=("drift_size", "first"), eff=("effect_size", "median"))
            out_[t] = {"ratio": float((per_ln["drift"] / per_ln["eff"]).median()),
                       "drift": float(per_ln["drift"].median()),
                       "corr": float(s["corr_tm_base"].median()),
                       "share": float(s["drift_share_of_base"].median()),
                       "overlap": float(s["top_overlap"].median()) if "top_overlap" in s else np.nan,
                       "flips": float(s["sign_flips_in_top"].median()) if "sign_flips_in_top" in s else np.nan,
                       "n": len(s), "n_lines": len(per_ln),
                       "n_exceed": int((per_ln["drift"] / per_ln["eff"] > 1).sum())}
        return out_

    dd = effect_rows(cents)
    dd.to_csv(os.path.join(out, "drift_vs_drug.csv"), index=False)
    real = summarise(dd)
    # null: the same numbers when untreated time labels are shuffled (no true drift, same noise)
    n_null = min(20, a.n_perm) if a.n_perm else 0
    nulls = []
    for _ in range(n_null):
        cn = {}
        for ln in cents:
            m = (mu["cell_line"].astype(str) == ln).values
            Xl, sl = XU[m], strata[m]
            tl = shuffle_within(tU[m], sl, rng)
            if min((tl == t).sum() for t in TIMES) < 1:
                continue
            cn[ln] = {t: centroid(Xl[tl == t]) for t in TIMES}
        nulls.append(summarise(effect_rows(cn)))

    def nullmed(t, key):
        v = [n_[t][key] for n_ in nulls if t in n_]
        return float(np.nanmedian(v)) if v else np.nan

    if real:
        L += ["A1 Drift vs drug effect (RMS change per protein). The null column is what pure noise gives when",
              "   untreated time labels are shuffled: only drift above it is real.",
              "  time | drift (median over lines) | null drift | drift / median drug effect | null ratio | lines where drift > effect"]
        for t, r in real.items():
            L.append(f"  {int(t)} h | {r['drift']:.3f} | {nullmed(t, 'drift'):.3f} | {r['ratio']:.3f} | "
                     f"{nullmed(t, 'ratio'):.3f} | {r['n_exceed']} of {r['n_lines']}")
        L.append("  median drug effect (time-matched): " + ", ".join(
            f"{int(t)} h {dd[dd['time_h'] == t]['effect_size'].median():.3f}" for t in [6.0, 24.0, 48.0]
            if (dd["time_h"] == t).any()))
        L += ["", "A4 Does ignoring the drift distort drug effects? (time-matched effect vs 6 h-baseline effect;",
              "   null = same comparison with shuffled untreated time labels)",
              f"  time | pairs | corr (null) | drift share of baseline effect (null) | top-{a.top_k} overlap (null) | sign flips in top (null)"]
        for t, r in real.items():
            L.append(f"  {int(t)} h | {r['n']} | {r['corr']:.3f} ({nullmed(t, 'corr'):.3f}) | {r['share']:.3f} "
                     f"({nullmed(t, 'share'):.3f}) | {r['overlap']:.3f} ({nullmed(t, 'overlap'):.3f}) | "
                     f"{r['flips']:.1f} ({nullmed(t, 'flips'):.1f})")
        L.append("")

    L += ["How to read:",
          "  Q2  f_intrinsic exists if the pooled time share beats its null (p small) AND the steps are",
          "      directional (cos_steps > 0, straightness near 1) or consistently turn at 24 h across lines,",
          "      AND time is not lined up with one instrument or batch.",
          "  A1  a drift/effect ratio well below 1 means the intrinsic flow exists but matters little next to drugs.",
          "  A2  a high median cosine (vs the null) and a high shared fraction support ONE shared f_intrinsic;",
          "      low values mean each line drifts its own way, so f_intrinsic needs a cell-line input.",
          "  A4  a low correlation, large drift share or many sign flips mean a model without an intrinsic term",
          "      would report drift as drug effect."]
    open(os.path.join(out, "intrinsic_drift.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

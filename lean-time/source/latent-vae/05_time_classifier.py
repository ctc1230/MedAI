"""Step 5: a time classifier. Input: one profile. Output: 3 probabilities, for 6 h, 24 h and 48 h.

Trained on PTDS (the only dataset with 6/24/48 h for many drugs), using the same train / val / test
split as steps 1-4 (split by condition, so all time points of one condition stay together).

Feature sets compared (each gets its own classifier):
  proteins    the prepared protein profile from step 1 (z-scored; missing = 0, i.e. the training mean)
              plus the 0/1 "was measured" mask
  pca10       PCA of the protein profiles (fitted on PTDS training only)
  confounds   instrument + cell line only, no proteins. If this already predicts time well, the
              other scores are partly explained by how the experiment was laid out, not by biology.

Classifier: multinomial logistic regression (3 outputs -> softmax). Its strength (C) is chosen on
validation profiles; test profiles only report. --mlp adds a small neural network for each set.

Checks written to time_classifier.txt:
  1. Test scores: accuracy, balanced accuracy, log loss, confusion matrix, vs always guessing the
     most common time, and calibration error (ECE: 0 = when it says 80% it is right 80% of the time).
  2. Unseen cell lines: leave-one-cell-line-out on train+val, so the classifier is scored on a cell
     line it never saw. A big drop from (1) means it learned cell-line-specific timing.
  3. mtPTDS: probabilities for every mtPTDS profile (time_classifier_probs.csv). At 6/24/48 h this is
     a test on a new dataset; at 0, 2-12, 36, 60 h it shows where unseen times land. The "expected
     time" sum_k p_k * log2(t_k + 1) should rise with real time (Spearman).

Outputs in <work_dir>/time_classifier/: time_classifier.txt, time_classifier_probs.csv,
time_classifier.png
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TIMES = np.array([6.0, 24.0, 48.0])
C_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]


def make_clf(kind, C, seed):
    if kind == "logreg":
        return LogisticRegression(C=C, max_iter=3000)
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0 / C, max_iter=600, early_stopping=True,
                         random_state=seed)


def fit_select(kind, Xtr, ytr, Xva, yva, seed):
    """Pick C on validation log loss; return fitted scaler+model and chosen C."""
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in C_GRID:
        m = make_clf(kind, C, seed).fit(sc.transform(Xtr), ytr)
        ll = log_loss(yva, m.predict_proba(sc.transform(Xva)), labels=[0, 1, 2])
        if best is None or ll < best[0]:
            best = (ll, C, m)
    return sc, best[2], best[1]


def ece(y, P, n_bins=10):
    """Expected calibration error: gap between confidence and accuracy, averaged over bins."""
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def scores(y, P):
    pred = P.argmax(1)
    return {"acc": accuracy_score(y, pred), "bal_acc": balanced_accuracy_score(y, pred),
            "log_loss": log_loss(y, P, labels=[0, 1, 2]), "ece": ece(y, P),
            "cm": confusion_matrix(y, pred, labels=[0, 1, 2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", default="work")
    ap.add_argument("--include_controls", action="store_true",
                    help="also train on untreated PTDS controls (default: drug-treated only)")
    ap.add_argument("--no_mask", action="store_true", help="proteins set without the measured mask")
    ap.add_argument("--mlp", action="store_true", help="also fit a small neural network per set")
    ap.add_argument("--skip_lolo", action="store_true", help="skip the leave-one-cell-line-out check")
    ap.add_argument("--pca_dim", type=int, default=10, help="size of the PCA baseline")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = os.path.join(a.work_dir, "time_classifier")
    os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(a.work_dir, "data.npz"))
    meta = pd.read_csv(os.path.join(a.work_dir, "meta.csv"), keep_default_na=False)
    meta["time_h"] = pd.to_numeric(meta["time_h"], errors="coerce")
    X, mask = d["X"], d["mask"]
    split = d["split"].astype(str)
    trt = meta["treatment"].astype(str)
    is_ctrl = (trt.str.startswith("untreated") | trt.eq("DMSO")).values
    is_blk = trt.str.lower().eq("blk").values
    ptds = (meta["dataset"] == "PTDS").values
    mt = (meta["dataset"] == "mtPTDS").values

    # ---------- feature sets ----------
    Xp = np.where(mask, X, 0.0)
    feats = {"proteins": Xp if a.no_mask else np.concatenate([Xp, mask.astype(np.float32)], 1)}
    # PCA of the protein profiles, fitted on PTDS training profiles only
    from sklearn.decomposition import PCA
    trm = (split == "train") & ptds
    k = min(a.pca_dim, int(trm.sum()) - 1, Xp.shape[1])
    feats[f"pca{k}"] = PCA(n_components=k, random_state=a.seed).fit(Xp[trm]).transform(Xp)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    feats["confounds"] = enc.fit_transform(meta[["machine", "cell_line"]].astype(str))

    # ---------- labels ----------
    lab = np.full(len(meta), -1)
    for k, t in enumerate(TIMES):
        lab[np.isclose(meta["time_h"].values, t)] = k
    use = ptds & (lab >= 0) & (a.include_controls | ~is_ctrl)
    tr, va, te = use & (split == "train"), use & (split == "val"), use & (split == "test")
    if min(tr.sum(), va.sum(), te.sum()) == 0:
        raise SystemExit(f"empty split: train {tr.sum()}, val {va.sum()}, test {te.sum()}")
    counts = {s: np.bincount(lab[m], minlength=3).tolist() for s, m in [("train", tr), ("val", va), ("test", te)]}
    major = np.bincount(lab[tr], minlength=3).argmax()
    base_acc = (lab[te] == major).mean()

    kinds = ["logreg"] + (["mlp"] if a.mlp else [])
    lines = ["Time classifier: profile -> P(6 h), P(24 h), P(48 h)",
             f"training rows: PTDS {'treated + controls' if a.include_controls else 'drug-treated only'}",
             f"profiles per time [6, 24, 48 h]: {counts}",
             f"always guess {TIMES[major]:g} h: test accuracy {base_acc:.3f}, balanced 0.333", ""]
    rows, probs_out, best_key, best_bal = [], {}, None, -1
    mt_eval = mt & ~is_blk
    for name, F in feats.items():
        for kind in kinds:
            sc, m, C = fit_select(kind, F[tr], lab[tr], F[va], lab[va], a.seed)
            P_te = m.predict_proba(sc.transform(F[te]))
            s = scores(lab[te], P_te)
            row = {"features": name, "model": kind, "C": C, "dim": F.shape[1],
                   "test_acc": s["acc"], "test_bal_acc": s["bal_acc"], "test_log_loss": s["log_loss"],
                   "test_ece": s["ece"]}
            # unseen cell lines
            if not a.skip_lolo and name != "confounds":
                tv = tr | va
                Ptv = np.zeros((tv.sum(), 3))
                groups = meta.loc[tv, "cell_line"].values
                Ftv, ytv = F[tv], lab[tv]
                for itr, ite in LeaveOneGroupOut().split(Ftv, ytv, groups):
                    sc2 = StandardScaler().fit(Ftv[itr])
                    m2 = make_clf(kind, C, a.seed).fit(sc2.transform(Ftv[itr]), ytv[itr])
                    Ptv[ite] = m2.predict_proba(sc2.transform(Ftv[ite]))
                row["lolo_bal_acc"] = balanced_accuracy_score(ytv, Ptv.argmax(1))
            # mtPTDS
            P_mt = m.predict_proba(sc.transform(F[mt]))
            probs_out[(name, kind)] = P_mt
            seen = lab[mt_eval] >= 0
            Pe = m.predict_proba(sc.transform(F[mt_eval]))
            if seen.any():
                row["mt_bal_acc_6_24_48"] = balanced_accuracy_score(lab[mt_eval][seen], Pe[seen].argmax(1))
            et = Pe @ np.log2(TIMES + 1)
            tt = meta.loc[mt_eval, "time_h"].values
            ok = np.isfinite(tt)
            if ok.sum() > 2:
                row["mt_spearman_all_times"] = spearmanr(tt[ok], et[ok])[0]
            rows.append(row)
            lines += [f"[{name} | {kind}] dim {F.shape[1]}, C {C:g}",
                      f"  test: accuracy {s['acc']:.3f}, balanced {s['bal_acc']:.3f}, log loss {s['log_loss']:.3f}, "
                      f"calibration error (ECE) {s['ece']:.3f}",
                      "  confusion (rows = true 6/24/48 h, columns = predicted):",
                      *["    " + " ".join(f"{v:5d}" for v in r) for r in s["cm"]]]
            if "lolo_bal_acc" in row:
                lines.append(f"  unseen cell line (leave-one-out on train+val): balanced {row['lolo_bal_acc']:.3f}")
            if "mt_bal_acc_6_24_48" in row:
                lines.append(f"  mtPTDS at 6/24/48 h (new dataset): balanced {row['mt_bal_acc_6_24_48']:.3f}")
            if "mt_spearman_all_times" in row:
                lines.append(f"  mtPTDS all times: Spearman(real time, expected time) {row['mt_spearman_all_times']:.3f}")
            lines.append("")
            if name != "confounds" and s["bal_acc"] > best_bal:
                best_bal, best_key = s["bal_acc"], (name, kind)
    summ = pd.DataFrame(rows)
    lines += ["Summary (balanced accuracy: 0.333 = chance)", summ.round(3).to_string(index=False), "",
              "How to read: compare each set with 'confounds'. If instrument + cell line alone score close",
              "to the protein-based sets, time is tangled with the experiment layout and the scores above",
              "overstate what the proteins say about time."]
    open(os.path.join(out, "time_classifier.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------- probabilities for every mtPTDS profile ----------
    base_cols = meta.loc[mt, ["cell_line", "treatment", "time_h", "machine"]].reset_index(drop=True)
    parts = [base_cols]
    for (name, kind), P in probs_out.items():
        parts.append(pd.DataFrame(P, columns=[f"{name}_{kind}_p{int(t)}h" for t in TIMES]))
    pd.concat(parts, axis=1).to_csv(os.path.join(out, "time_classifier_probs.csv"), index=False)

    # ---------- figure: best set ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        name, kind = best_key
        F = feats[name]
        sc, m, _ = fit_select(kind, F[tr], lab[tr], F[va], lab[va], a.seed)
        cm = confusion_matrix(lab[te], m.predict_proba(sc.transform(F[te])).argmax(1), labels=[0, 1, 2])
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        axs[0].imshow(cmn, vmin=0, vmax=1, cmap="Greys")
        for i in range(3):
            for j in range(3):
                axs[0].text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center",
                            color="white" if cmn[i, j] > .5 else "black")
        axs[0].set_xticks(range(3), [f"{t:g} h" for t in TIMES]); axs[0].set_yticks(range(3), [f"{t:g} h" for t in TIMES])
        axs[0].set_xlabel("predicted"); axs[0].set_ylabel("true")
        axs[0].set_title(f"PTDS test, {name} | {kind}")
        Pe = m.predict_proba(sc.transform(F[mt_eval]))
        df = pd.DataFrame(Pe, columns=TIMES).assign(t=meta.loc[mt_eval, "time_h"].values).groupby("t").mean()
        for k, t in enumerate(TIMES):
            axs[1].plot(df.index, df[t], marker="o", label=f"P({t:g} h)")
        for t in TIMES:
            axs[1].axvline(t, color="0.85", lw=1, zorder=0)
        axs[1].set_xlabel("mtPTDS real time (h)"); axs[1].set_ylabel("mean probability")
        axs[1].set_ylim(0, 1); axs[1].legend(frameon=False)
        axs[1].set_title("mtPTDS treated profiles (grey lines = trained times)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "time_classifier.png"), dpi=150)
    except Exception as e:  # plotting must never hide the results
        print(f"note: figure skipped ({e})")


if __name__ == "__main__":
    main()

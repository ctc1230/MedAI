"""Can untreated PTDS samples be assigned to 6/24/48 h in a cell line the model has never seen?

--samples untreated (default) answers that. --samples treated runs the identical procedure on
individual drug-treated samples, i.e. 05's question with every preprocessing step refitted inside
each leave-one-line-out fold. Comparing the two shows whether the time signal needs the drug.

Question (Q2, f_intrinsic): if culture time alone changes the proteome in a way shared across lines,
a classifier trained on the untreated samples of 17 lines should recover the time point of the 18th.

Design
- Individual untreated samples at 6/24/48 h, loaded and verified by 09_untreated_state_change.py
  (same QC, protein set and step-1 checks).
- Leave-one-cell-line-out (LOLO). ALL preprocessing is refitted inside each outer fold on the
  training lines only: anchor proteins and reference for per-sample centring, protein filter
  (observed fraction), per-protein mean/sd for z-scoring, and mean imputation (0 after z-scoring).
- Multinomial logistic regression; C chosen inside each outer fold by grouped CV over training lines.
- Null: time labels shuffled within each cell_line x machine x control_batch block, then the whole
  LOLO procedure is rerun (C fixed to the most often chosen value, for speed). This keeps the block
  structure; it asks whether time is predictable beyond which block a sample comes from.
- Technical baseline: the same LOLO with only technical features (number of proteins observed,
  machine, control batch). If this baseline also
  predicts time, the protein classifier may be reading sample handling rather than biology.

Reading the result
- Balanced accuracy near 1/3 (and inside the null): no shared untreated time signal is detectable.
- Clearly above the null: time is visible across lines. This is informative but NOT proof of
  intrinsic biology: plate or run-order effects shared by all samples of a time point (unrecorded
  here) would produce the same result. Check per-machine accuracy and the technical baseline.

Usage
  python 10_untreated_time_classifier.py --converted converted --work-dir work_single \
      --out-dir results/untreated_time_classifier [--n-perm 50] [--min-frac 0.5]
  python 10_untreated_time_classifier.py --samples treated --converted converted --work-dir work_single \
      --out-dir results/treated_time_classifier [--n-perm 20] [--max-per-group 0]

Treated mode: samples are individual treated PTDS samples; the shuffle null permutes time within
cell_line x treatment x machine; --max-per-group caps samples per cell_line x time (random, seeded)
if the run is too slow. Treated samples have no control batch (shown as "-").
"""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold

TIMES = (6, 24, 48)
BLOCK = ["cell_line", "machine", "control_batch"]
C_GRID = (0.001, 0.01, 0.1, 1.0)


def load(converted, work):
    """Reuse 09's loader (with its consistency checks); keep untreated samples at 6/24/48 h.

    09 returns step-1 values (per-sample centred, then z-scored with global protein mean/sd).
    The z-scoring is undone here (X * sd + mean). The old per-sample centring shift does not need
    undoing: centring subtracts a per-sample constant, and re-centring inside each fold measures the
    sample's offset again from scratch, so any earlier constant cancels. Hence every fold below
    refits its own centring reference, protein filter and scaling on training lines only."""
    spec = importlib.util.spec_from_file_location("usc", Path(__file__).with_name("09_untreated_state_change.py"))
    usc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(usc)
    meta, X, proteins = usc.load_controls(converted, work)[:3]
    table = pd.read_csv(work / "proteins.csv").set_index("protein").loc[proteins]
    L = X * table["sd_log2"].to_numpy() + table["mean_log2"].to_numpy()
    keep = meta["time_h"].isin(TIMES).to_numpy()
    return meta.loc[keep].reset_index(drop=True), L[keep], proteins


def load_treated(converted, work):
    """Individual drug-treated PTDS samples at 6/24/48 h as uncentred log2, on step 1's protein set.

    Mirrors 09's reading of the converted files (same QC: >=200 proteins on the PTDS/mtPTDS shared
    set). As a consistency check, the samples are normalised the way step 1 does and averaged per
    cell_line x treatment x time x machine; these averages must equal the treated rows of data.npz."""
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
    log = np.log2(np.where(matrix > 0, matrix, np.nan))

    prepared = pd.read_csv(work / "meta.csv", keep_default_na=False)
    prepared = prepared[prepared["dataset"] == "PTDS"].copy()
    prepared["time_h"] = pd.to_numeric(prepared["time_h"], errors="raise")
    split_of = prepared.drop_duplicates("condition").set_index("condition")["split"]
    is_control = meta["Pert_ID1"].str.lower().eq("no").to_numpy()
    treatment = (meta["Pert_ID1"] + "@" + meta["Pert_Does1"]
                 + np.where(meta["Pert_ID2"] != "", "+" + meta["Pert_ID2"] + "@" + meta["Pert_Does2"], ""))
    condition = meta["Cell_Line"] + "|" + treatment
    splits = condition.map(split_of)
    # step-1 centring reference, from the same training samples step 1 uses (controls of an
    # unused control batch are not in prepared meta and are excluded, as in 09)
    in_prep = splits.notna().to_numpy() | is_control
    batch = np.where(meta["Drug_Type"].str.lower().eq("combo"), "combo", "single")
    control_batches = set(prepared.loc[prepared["treatment"] == "untreated", "control_batch"])
    in_prep &= ~is_control | np.isin(batch, list(control_batches))
    train = np.where(is_control, (meta["Cell_Line"] + "|untreated").map(split_of).to_numpy() == "train",
                     splits.to_numpy() == "train") & in_prep
    observed = np.isfinite(log[train]).mean(axis=0)
    anchors = np.flatnonzero(observed >= 0.9)
    if len(anchors) < 20:
        anchors = np.argsort(-observed)[:100]
    ref = np.nanmedian(log[train][:, anchors], axis=0)

    proteins = pd.read_csv(work / "proteins.csv")
    idx = pd.Index(shared).get_indexer(proteins["protein"])
    if (idx < 0).any():
        raise ValueError("Prepared proteins are missing from the converted matrix")
    tr = ~is_control & splits.notna().to_numpy()
    tmeta = meta.loc[tr].reset_index(drop=True)
    tlog = log[tr][:, idx]
    out = pd.DataFrame({"cell_line": tmeta["Cell_Line"], "treatment": treatment[tr].to_numpy(),
                        "machine": tmeta["Machine"], "control_batch": "-",
                        "time_h": pd.to_numeric(tmeta["Pert_Time"], errors="raise")})

    # consistency check against step 1's averaged treated profiles
    Z = (prepare.center(log[tr], anchors, ref)[:, idx] - proteins["mean_log2"].to_numpy()) / proteins["sd_log2"].to_numpy()
    expected = prepared[prepared["treatment"] != "untreated"].copy()
    expected["data_row"] = expected.index
    cols = ["cell_line", "treatment", "time_h", "machine"]
    checked = mismatched = 0
    if expected.duplicated(cols).any():
        print("WARNING: treated groups in meta.csv are not unique by cell_line/treatment/time/machine; "
              "skipping the averaged-profile check", flush=True)
    else:
        expected = expected.set_index(cols)
        with np.load(work / "data.npz", allow_pickle=False) as data:
            PX = data["X"]
            for key, g in out.groupby(cols, sort=False):
                if key not in expected.index:
                    mismatched += 1
                    continue
                v = Z[g.index.to_numpy()]
                c = np.isfinite(v).sum(axis=0)
                avg = np.divide(np.nansum(v, axis=0), c, out=np.full(v.shape[1], np.nan), where=c > 0)
                row = expected.loc[key]
                ok = len(g) == int(row["n_samples"]) and np.allclose(avg, PX[int(row["data_row"])],
                                                                    rtol=1e-5, atol=1e-5, equal_nan=True)
                checked += 1
                mismatched += not ok
        print(f"step-1 check: {checked} treated groups compared, {mismatched} mismatched", flush=True)
        if checked and mismatched > 0.01 * checked:
            raise ValueError(f"{mismatched} treated groups do not reproduce step 1's averaged profiles")
    keep = out["time_h"].isin(TIMES).to_numpy()
    return out.loc[keep].reset_index(drop=True), tlog[keep], proteins["protein"].to_numpy()


class FoldPreprocessor:
    """Everything here is estimated from the training samples of one fold only."""

    def __init__(self, min_frac=0.5, anchor_frac=0.9):
        self.min_frac, self.anchor_frac = min_frac, anchor_frac

    def shift(self, L):
        s = np.nanmedian(L[:, self.anchors] - self.ref, axis=1)
        return np.where(np.isfinite(s), s, 0.0)

    def fit(self, L):
        obs = np.isfinite(L).mean(axis=0)
        anchors = np.flatnonzero(obs >= self.anchor_frac)
        self.anchors = anchors if len(anchors) >= 20 else np.argsort(-obs)[:100]
        self.ref = np.nanmedian(L[:, self.anchors], axis=0)
        C = L - self.shift(L)[:, None]
        self.keep = np.flatnonzero(obs >= self.min_frac)
        Ck = C[:, self.keep]
        self.mu = np.nanmean(Ck, axis=0)
        sd = np.nanstd(Ck, axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, L):
        C = L - self.shift(L)[:, None]
        Z = (C[:, self.keep] - self.mu) / self.sd
        return np.where(np.isfinite(Z), Z, 0.0)


def technical_features(meta, L, train_mask):
    """Coverage (number of proteins observed) and machine/batch one-hot, scaled on training lines.
    (The raw intensity offset is not available here: step 1 already removed it.)"""
    cat = pd.get_dummies(meta[["machine", "control_batch"]].astype(str)).to_numpy(float)
    F = np.column_stack([np.isfinite(L).sum(axis=1), cat])
    mu, sd = F[train_mask].mean(axis=0), F[train_mask].std(axis=0)
    return (F - mu) / np.where(sd > 0, sd, 1.0)


def fit_predict(Xtr, ytr, Xte, C):
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(Xtr, ytr)
    P = np.zeros((len(Xte), len(TIMES)))
    P[:, np.searchsorted(TIMES, clf.classes_)] = clf.predict_proba(Xte)
    return P


def choose_C(L, y, groups, args):
    """Grouped inner CV over training lines; preprocessing refitted inside each inner fold too."""
    k = min(args.inner_folds, len(np.unique(groups)))
    scores = {C: [] for C in C_GRID}
    for itr, ite in GroupKFold(n_splits=k).split(L, y, groups):
        pre = FoldPreprocessor(args.min_frac).fit(L[itr])
        Xtr, Xte = pre.transform(L[itr]), pre.transform(L[ite])
        for C in C_GRID:
            P = fit_predict(Xtr, y[itr], Xte, C)
            scores[C].append(balanced_accuracy_score(y[ite], np.asarray(TIMES)[P.argmax(1)]))
    return max(C_GRID, key=lambda C: np.mean(scores[C]))


def lolo(meta, L, y, args, fixed_C=None, technical=False):
    lines = meta["cell_line"].to_numpy()
    P = np.full((len(y), len(TIMES)), np.nan)
    chosen = []
    for line in np.unique(lines):
        te, tr = lines == line, lines != line
        if len(np.unique(y[tr])) < len(TIMES):
            continue
        if technical:
            F = technical_features(meta, L, tr)
            P[te] = fit_predict(F[tr], y[tr], F[te], 1.0)
            continue
        C = fixed_C if fixed_C is not None else choose_C(L[tr], y[tr], lines[tr], args)
        chosen.append(C)
        pre = FoldPreprocessor(args.min_frac).fit(L[tr])
        P[te] = fit_predict(pre.transform(L[tr]), y[tr], pre.transform(L[te]), C)
    return P, chosen


def shuffle_within_blocks(meta, y, rng):
    out = y.copy()
    for _, idx in meta.groupby("perm_block").indices.items():
        out[idx] = rng.permutation(y[idx])
    return out


def bal(y, P):
    ok = np.isfinite(P).all(axis=1)
    return balanced_accuracy_score(y[ok], np.asarray(TIMES)[P[ok].argmax(1)]) if ok.any() else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--converted", required=True, type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--min-frac", type=float, default=0.5, help="keep proteins observed in this fraction of training samples")
    ap.add_argument("--inner-folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", choices=["untreated", "treated"], default="untreated")
    ap.add_argument("--max-per-group", type=int, default=0,
                    help="treated mode: cap samples per cell_line x time (0 = no cap)")
    args = ap.parse_args()
    if args.out_dir.resolve() in {args.converted.resolve(), args.work_dir.resolve()}:
        ap.error("--out-dir must be separate from input directories")

    if args.samples == "treated":
        meta, L, proteins = load_treated(args.converted, args.work_dir)
        if args.max_per_group:
            rs = np.random.default_rng(args.seed)
            pick = np.concatenate([rs.permutation(idx)[:args.max_per_group]
                                   for idx in meta.groupby(["cell_line", "time_h"]).indices.values()])
            pick.sort()
            meta, L = meta.loc[pick].reset_index(drop=True), L[pick]
        meta["perm_block"] = meta["cell_line"] + "|" + meta["treatment"] + "|" + meta["machine"].astype(str)
    else:
        meta, L, proteins = load(args.converted, args.work_dir)
        meta["perm_block"] = meta[BLOCK].astype(str).agg("|".join, axis=1)
    y = meta["time_h"].to_numpy().astype(int)
    print(f"{len(y)} {args.samples} samples, {meta.cell_line.nunique()} lines, {L.shape[1]} proteins", flush=True)
    design = pd.crosstab([meta.machine, meta.control_batch], meta.time_h)
    print("time x machine/batch:\n" + design.to_string(), flush=True)

    P, chosen = lolo(meta, L, y, args)
    real = bal(y, P)
    print(f"proteins LOLO balanced accuracy {real:.3f} (chance 0.333); C chosen {dict(Counter(chosen))}", flush=True)
    Pt, _ = lolo(meta, L, y, args, technical=True)
    tech = bal(y, Pt)
    print(f"technical-only LOLO balanced accuracy {tech:.3f}", flush=True)

    rng = np.random.default_rng(args.seed)
    C_fix = Counter(chosen).most_common(1)[0][0]
    null = []
    for k in range(args.n_perm):
        ys = shuffle_within_blocks(meta, y, rng)
        Ps, _ = lolo(meta, L, ys, args, fixed_C=C_fix)
        null.append(bal(ys, Ps))
        if (k + 1) % 10 == 0:
            print(f"  null {k + 1}/{args.n_perm}", flush=True)
    null = np.array(null)
    p = (1 + np.sum(null >= real)) / (1 + len(null)) if len(null) else np.nan

    pred = np.asarray(TIMES)[np.nan_to_num(P, nan=-1).argmax(1)]
    per_line = [{"cell_line": ln, "n": int(m.sum()), "balanced_accuracy": bal(y[m], P[m]),
                 "times_present": ",".join(map(str, sorted(set(y[m]))))}
                for ln, m in ((ln, meta.cell_line.to_numpy() == ln) for ln in sorted(meta.cell_line.unique()))]
    per_machine = {mc: bal(y[m], P[m]) for mc, m in ((mc, meta.machine.to_numpy() == mc) for mc in sorted(meta.machine.unique()))}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = meta[[c for c in ["cell_line", "treatment", "machine", "control_batch", "time_h"] if c in meta]].copy()
    out[["P6", "P24", "P48"]] = P
    out["predicted_h"] = pred
    out.to_csv(args.out_dir / "predictions.csv", index=False)
    pd.DataFrame(per_line).to_csv(args.out_dir / "per_line.csv", index=False)
    design.to_csv(args.out_dir / "design_time_by_machine_batch.csv")
    cm = confusion_matrix(y, pred, labels=list(TIMES))
    summary = {
        "sample_type": args.samples, "max_per_group": args.max_per_group,
        "samples": int(len(y)), "cell_lines": int(meta.cell_line.nunique()), "proteins_loaded": int(L.shape[1]),
        "balanced_accuracy_lolo": real, "chance": 1 / 3,
        "null_block": "cell_line x treatment x machine" if args.samples == "treated" else "cell_line x machine x control_batch",
        "null_shuffle_within_block": {"n": int(len(null)), "mean": float(null.mean()) if len(null) else None,
                                      "q95": float(np.quantile(null, 0.95)) if len(null) else None, "p": float(p)},
        "technical_only_balanced_accuracy": tech,
        "per_machine_balanced_accuracy": per_machine,
        "C_chosen_per_fold": dict(Counter(map(str, chosen))), "C_used_for_null": C_fix,
        "confusion_rows_true_6_24_48": cm.tolist(),
        "caveats": [
            "Above-null accuracy shows a time signal shared across lines, not that it is biological: plate or run-order "
            "effects common to all samples of a time point are unrecorded and would give the same result.",
            "The within-block shuffle keeps block membership but assumes samples within a block are exchangeable; "
            "unknown dependence between replicates makes the p-value approximate.",
            "If the technical-only baseline is also above chance, time is confounded with sample handling.",
            "Per-line accuracies rest on few samples per line and are descriptive.",
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()

"""Step 1: build per-time-point average profiles and pick the protein set.

    python 01_prepare.py --in_dir converted --out_dir work

What it does (all statistics come from PTDS *training* samples only, so held-out PTDS and
mtPTDS never influence preprocessing)
1. Labels each PTDS sample with its condition (cell line x drug(s) x dose(s)) and splits PTDS by
   condition into train / val / test (all time points of a condition stay together).
   Untreated controls come in two batches (Drug_Type "single" and "combo"). --controls single
   (default) keeps only single-batch controls, as in the earlier BT20 analysis; "combo" keeps only
   combo-batch controls; "all" keeps both under one label, "untreated", so the model is never told
   the batch. Their profiles are still averaged per batch, and the batch is kept in meta.csv
   (control_batch) so step 3 can test whether the model separates them on its own.
2. log2 of raw intensities (missing stays missing).
3. Per-sample centring: subtracts each sample's median offset from a reference, measured on
   "anchor" proteins seen in >=90% of PTDS training samples.
4. Averages replicates into one profile per condition x time point x instrument, so no profile
   mixes instruments.
5. Keeps proteins present in >= --min_frac of PTDS training profiles (mtPTDS coverage is only an
   optional extra filter, --mt_min_frac, off by default).
6. Scales each protein with the mean/sd of the PTDS training profiles.
mtPTDS is never used for training or for choosing anything.

Outputs (in --out_dir): data.npz (X with NaN = missing, mask, batch index, split), meta.csv,
proteins.csv, prep_summary.txt
"""
import argparse
import os

import numpy as np
import pandas as pd

MACHINES = ["D", "WAE", "WAF"]  # mass-spec instruments; used as the batch label


def center(L, anchor_cols, ref):
    """Subtract each sample's median offset from the reference, measured on anchor proteins."""
    shift = np.nanmedian(L[:, anchor_cols] - ref, axis=1)
    shift = np.where(np.isfinite(shift), shift, 0.0)
    return L - shift[:, None]


def average_groups(L, keys_df, extra_cols):
    """nanmean of rows sharing the same key; machine = most common value in the group."""
    key = keys_df.astype(str).agg("|".join, axis=1).values
    uniq, inv = np.unique(key, return_inverse=True)
    n, g = len(uniq), L.shape[1]
    s = np.zeros((n, g)); c = np.zeros((n, g))
    obs = np.isfinite(L)
    np.add.at(s, inv, np.where(obs, L, 0.0))
    np.add.at(c, inv, obs.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        A = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    rows = []
    for k in range(n):
        idx = np.where(inv == k)[0]
        first = keys_df.iloc[idx[0]].to_dict()
        for col in extra_cols:
            vals = extra_cols[col][idx]
            first[col] = pd.Series(vals).mode().iloc[0] if len(vals) else ""
        first["n_samples"] = len(idx)
        rows.append(first)
    return A.astype(np.float32), pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="converted")
    ap.add_argument("--out_dir", default="work")
    ap.add_argument("--min_frac", type=float, default=0.5,
                    help="keep proteins present in >= this fraction of PTDS training profiles")
    ap.add_argument("--mt_min_frac", type=float, default=0.0,
                    help="optional extra filter on mtPTDS coverage (default off: mtPTDS stays independent)")
    ap.add_argument("--controls", choices=["single", "combo", "all"], default="single",
                    help="PTDS untreated controls: single = single-batch controls only (as in the BT20 "
                         "analysis); combo = combo-batch controls only; all = both, under one label")
    ap.add_argument("--min_proteins", type=int, default=200,
                    help="drop samples with fewer measured proteins than this (failed runs)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # ---------- load ----------
    pm = pd.read_csv(os.path.join(a.in_dir, "ptds_meta.csv"), dtype=str).fillna("")
    pz = np.load(os.path.join(a.in_dir, "ptds_matrix.npz"), allow_pickle=False)
    mm = pd.read_csv(os.path.join(a.in_dir, "mtptds_meta.csv"), dtype=str).fillna("")
    mz = np.load(os.path.join(a.in_dir, "mtptds_matrix.npz"), allow_pickle=False)

    # PTDS: align metadata to matrix columns by Sample_ID
    sid = pz["sample_ids"].astype(str)
    pm = pm.drop_duplicates("Sample_ID").set_index("Sample_ID")
    keep = np.isin(sid, pm.index.values)
    print(f"PTDS: {keep.sum()} of {len(sid)} matrix samples have metadata")
    PX, sid = pz["X"][keep], sid[keep]
    pm = pm.loc[sid].reset_index()
    # mtPTDS: same row order as its metadata (IDs repeat for technical replicates)
    MX = mz["X"]
    if MX.shape[0] != len(mm) or not np.array_equal(mz["sample_ids"].astype(str), mm["Sample_ID"].values):
        raise SystemExit("mtPTDS matrix rows and A_Metadata rows are not in the same order; stopping.")

    # ---------- shared proteins ----------
    pk, mk = pz["protein_keys"].astype(str), mz["protein_keys"].astype(str)
    if len(set(pk)) < len(pk) or len(set(mk)) < len(mk):
        print(f"note: duplicated protein keys (PTDS {len(pk) - len(set(pk))}, mtPTDS {len(mk) - len(set(mk))}); "
              "the first occurrence is used")
    shared = np.intersect1d(pk, mk)
    pi, mi = {}, {}
    for i, k in enumerate(pk):
        pi.setdefault(k, i)
    for i, k in enumerate(mk):
        mi.setdefault(k, i)
    PX = PX[:, [pi[k] for k in shared]]; MX = MX[:, [mi[k] for k in shared]]
    print(f"shared proteins: {len(shared)}")

    # ---------- QC: drop nearly empty samples (failed measurements) ----------
    pn, mn = np.isfinite(PX).sum(1), np.isfinite(MX).sum(1)
    pbad, mbad = pn < a.min_proteins, mn < a.min_proteins
    if pbad.any() or mbad.any():
        print(f"QC: dropping samples with < {a.min_proteins} proteins: PTDS {pbad.sum()} "
              f"{pm.loc[pbad, 'Sample_ID'].tolist()[:20]}, mtPTDS {mbad.sum()} "
              f"{(mm.loc[mbad, 'Sample_ID'] + ':' + mm.loc[mbad].iloc[:, -1]).tolist()[:20]}")
    PX, pm = PX[~pbad], pm[~pbad].reset_index(drop=True)
    MX, mm = MX[~mbad], mm[~mbad].reset_index(drop=True)

    # ---------- PTDS sample-level labels, controls, split (BEFORE any statistics) ----------
    ctrl = pm["Pert_ID1"].str.lower().eq("no").values
    combo_ctrl = ctrl & pm["Drug_Type"].str.lower().eq("combo").values
    single_ctrl = ctrl & ~combo_ctrl
    drop = {"single": combo_ctrl, "combo": single_ctrl, "all": np.zeros(len(pm), bool)}[a.controls]
    print(f"controls: {a.controls} (single-batch {single_ctrl.sum()}, combo-batch {combo_ctrl.sum()}, "
          f"dropped {drop.sum()})")
    PX, pm, ctrl, combo_ctrl = PX[~drop], pm[~drop].reset_index(drop=True), ctrl[~drop], combo_ctrl[~drop]
    drug = (pm["Pert_ID1"] + "@" + pm["Pert_Does1"]
            + np.where(pm["Pert_ID2"] != "", "+" + pm["Pert_ID2"] + "@" + pm["Pert_Does2"], "")).values
    ctrl_name = np.full(len(pm), "untreated")
    pm["control_batch"] = np.where(ctrl, np.where(combo_ctrl, "combo", "single"), "")
    pm["treatment"] = np.where(ctrl, ctrl_name, drug)
    pm["condition"] = pm["Cell_Line"] + "|" + pm["treatment"]
    uc = rng.permutation(np.unique(pm["condition"].values))
    n_te, n_va = int(len(uc) * a.test_frac), int(len(uc) * a.val_frac)
    split_of = {c: "test" for c in uc[:n_te]}
    split_of.update({c: "val" for c in uc[n_te:n_te + n_va]})
    split_of.update({c: "train" for c in uc[n_te + n_va:]})
    pm["split"] = pm["condition"].map(split_of)
    trs = (pm["split"] == "train").values

    tcol = "Pert_time(hrs)"
    mm["treatment"] = mm["Drug_ID"] + np.where(mm["Anchor_ID"] != "",
                                               "(" + mm["Anchor_ID"] + "@" + mm["Anchor_dose"] + "+"
                                               + mm["Library_ID"] + "@" + mm["Library_dose"] + ")", "")
    mm["condition"] = mm["Cell_line"] + "|" + mm["treatment"]
    mm["split"] = "mtptds"

    # ---------- log2 + centring (reference from PTDS training samples only) ----------
    PL = np.log2(np.where(PX > 0, PX, np.nan)); ML = np.log2(np.where(MX > 0, MX, np.nan))
    obs_tr = np.isfinite(PL[trs]).mean(0)
    anchor = np.where(obs_tr >= 0.9)[0]
    if len(anchor) < 20:
        anchor = np.argsort(-obs_tr)[:100]
    ref = np.nanmedian(PL[trs][:, anchor], axis=0)
    PL, ML = center(PL, anchor, ref), center(ML, anchor, ref)

    # ---------- average replicates, never across instruments ----------
    PA, pmeta = average_groups(PL, pm[["Cell_Line", "treatment", "control_batch", "Pert_Time", "Machine"]],
                               {"condition": pm["condition"].values, "split": pm["split"].values,
                                "NY_Label": pm["NY_Label"].values, "Drug_Type": pm["Drug_Type"].values})
    pmeta = pmeta.rename(columns={"Cell_Line": "cell_line", "Pert_Time": "time_h", "Machine": "machine"})
    pmeta["dataset"] = "PTDS"
    MA, mmeta = average_groups(ML, mm[["Cell_line", "treatment", tcol, "MS Machine"]],
                               {"condition": mm["condition"].values, "split": mm["split"].values})
    mmeta = mmeta.rename(columns={"Cell_line": "cell_line", tcol: "time_h", "MS Machine": "machine"})
    mmeta["dataset"] = "mtPTDS"
    print(f"averaged profiles (condition x time x instrument): PTDS {PA.shape[0]}, mtPTDS {MA.shape[0]}")

    # ---------- protein filter: PTDS training profiles only ----------
    tr = (pmeta["split"] == "train").values
    pf = np.isfinite(PA[tr]).mean(0); mf = np.isfinite(MA).mean(0)
    keepg = pf >= a.min_frac
    if a.mt_min_frac > 0:
        keepg &= mf >= a.mt_min_frac
    PA, MA, prot = PA[:, keepg], MA[:, keepg], shared[keepg]
    print(f"proteins kept (>= {a.min_frac:.0%} present in PTDS training profiles): {len(prot)}")

    # ---------- scale with PTDS-train statistics ----------
    mu = np.nanmean(PA[tr], 0); sd = np.nanstd(PA[tr], 0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    X = np.concatenate([(PA - mu) / sd, (MA - mu) / sd]).astype(np.float32)
    meta = pd.concat([pmeta, mmeta], ignore_index=True)
    meta["time_h"] = pd.to_numeric(meta["time_h"], errors="coerce")
    batch = meta["machine"].map({m: i for i, m in enumerate(MACHINES)}).fillna(-1).astype(int).values

    np.savez_compressed(os.path.join(a.out_dir, "data.npz"), X=X, mask=np.isfinite(X),
                        batch=batch, split=meta["split"].to_numpy().astype("U16"))
    meta.to_csv(os.path.join(a.out_dir, "meta.csv"), index=False)
    pd.DataFrame({"protein": prot, "mean_log2": mu, "sd_log2": sd,
                  "frac_ptds_train": pf[keepg], "frac_mtptds": mf[keepg]}).to_csv(
        os.path.join(a.out_dir, "proteins.csv"), index=False)
    summary = [f"PTDS profiles: {len(pmeta)} ({pmeta['split'].value_counts().to_dict()})",
               f"mtPTDS profiles: {len(mmeta)}",
               f"proteins: {len(prot)} (from {len(shared)} shared, min_frac={a.min_frac} on PTDS train, mt_min_frac={a.mt_min_frac})", f"controls: {a.controls}",
               f"observed entries: PTDS {np.isfinite(PA).mean():.1%}, mtPTDS {np.isfinite(MA).mean():.1%}",
               f"PTDS times: {sorted(meta.loc[meta.dataset == 'PTDS', 'time_h'].dropna().unique().tolist())}",
               f"mtPTDS times: {sorted(meta.loc[meta.dataset == 'mtPTDS', 'time_h'].dropna().unique().tolist())}"]
    open(os.path.join(a.out_dir, "prep_summary.txt"), "w").write("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()

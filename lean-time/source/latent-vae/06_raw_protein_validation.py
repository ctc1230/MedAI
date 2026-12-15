"""Direct-feature baselines for the experiment 06 OmicsFM validation.

Uses exactly the profiles and split of 06_omicsfm_validation.py: treated PTDS train/validation
profiles at 6, 24 and 48 h. The test split is not loaded or scored. Each feature set gets a
logistic regression with fixed C=1 and standardization fitted on training profiles only:

  proteins_with_mask        prepared protein z-scores (missing = 0, the training mean) + 0/1 mask
  proteins_no_mask          the same z-scores without the mask
  instrument_and_cell_line  one-hot instrument and cell line, no proteins

    python 06_raw_protein_validation.py --work-dir work_single \
        --omicsfm-summary <exp06>/validation/validation_summary.json --out-dir <new folder>

Writes raw_protein_validation_comparison.json; an existing file is not overwritten.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TIMES = np.array([6, 24, 48])


def load_profiles(work_dir):
    with np.load(work_dir / "data.npz") as data:
        X, mask, split = data["X"], data["mask"].astype(bool), data["split"].astype(str)
    meta = pd.read_csv(work_dir / "meta.csv", keep_default_na=False)
    if len(meta) != len(split) or X.shape != mask.shape or X.shape[0] != len(meta):
        raise ValueError("Prepared data and metadata rows or mask do not match")
    times = pd.to_numeric(meta["time_h"], errors="coerce")
    treatment = meta["treatment"].astype(str)
    # Same selection as 06_omicsfm_validation.prepare_profiles
    selected = ((meta["dataset"] == "PTDS") & np.isin(split, ["train", "val"])
                & ~treatment.str.startswith("untreated") & ~treatment.eq("DMSO")
                & times.isin(TIMES)).to_numpy()
    positions = np.flatnonzero(selected)
    labels = np.searchsorted(TIMES, times.iloc[positions].to_numpy())
    values = np.where(mask[positions], X[positions], 0.0)
    return values, mask[positions], meta.iloc[positions].reset_index(drop=True), labels, split[positions]


def evaluate(name, features, labels, train, val):
    scaler = StandardScaler().fit(features[train])
    model = LogisticRegression(C=1.0, max_iter=3000).fit(scaler.transform(features[train]), labels[train])
    probabilities = model.predict_proba(scaler.transform(features[val]))
    predicted = model.classes_[probabilities.argmax(axis=1)]
    return {
        "features": name,
        "train_n": int(train.sum()),
        "validation_n": int(val.sum()),
        "classifier_C": 1.0,
        "accuracy": float(accuracy_score(labels[val], predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels[val], predicted)),
        "log_loss": float(log_loss(labels[val], probabilities, labels=[0, 1, 2])),
        "confusion": confusion_matrix(labels[val], predicted, labels=[0, 1, 2]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--omicsfm-summary", type=Path, help="validation_summary.json from step 06")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    out = args.out_dir / "raw_protein_validation_comparison.json"
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new --out-dir")
    values, mask, meta, labels, split = load_profiles(args.work_dir)
    train, val = split == "train", split == "val"
    for part, m in (("Training", train), ("Validation", val)):
        if not np.array_equal(np.unique(labels[m]), np.arange(3)):
            raise ValueError(f"{part} profiles must contain all three time classes")

    technical = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        meta.loc[train, ["machine", "cell_line"]].astype(str))
    feature_sets = {
        "proteins_with_mask": np.concatenate([values, mask.astype(np.float32)], axis=1),
        "proteins_no_mask": values,
        "instrument_and_cell_line": technical.transform(meta[["machine", "cell_line"]].astype(str)),
    }
    comparison = {"comparison": "Same treated PTDS condition split, fixed logistic-regression C=1, "
                                "train-only feature scaling; OmicsFM one sampled pass"}
    if args.omicsfm_summary:
        summary = json.loads(args.omicsfm_summary.read_text())
        comparison["omicsfm_validation_balanced_accuracy"] = summary["validation_balanced_accuracy"]
    comparison["models"] = [evaluate(name, F, labels, train, val) for name, F in feature_sets.items()]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(comparison, indent=2)
    out.write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()

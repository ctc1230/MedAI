"""Exploratory PTDS time classification using a frozen OmicsFM encoder.

Uses the existing PTDS condition split and only its treated train/validation
profiles. The test split is not loaded into the probe or scored.
"""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from omicsfm.api import compute_sst
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.preprocessing import StandardScaler


TIMES = np.array([6, 24, 48])
CHECKPOINT_SHA256 = "24d8ff13accde57846018f01c5db86c548004b64a36d553f9707651d02458e57"
CACHE_SHA256 = "4dd78c33dda5ff4fa5097416f96b7508ac537cbfadf1b45274aad6ad99520c7b"


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Incorrect or incomplete model file: {path}")


def max_proteins_per_pass(checkpoint):
    """Proteins OmicsFM samples per profile in one pass, as set in the checkpoint's own config."""
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    return int(config["model"]["input_features"])


def prepare_profiles(work_dir):
    with np.load(work_dir / "data.npz") as data:
        split = data["split"].astype(str)
        meta = pd.read_csv(work_dir / "meta.csv", keep_default_na=False)
        proteins = pd.read_csv(work_dir / "proteins.csv")
        if len(meta) != len(split) or data["X"].shape != data["mask"].shape:
            raise ValueError("Prepared data and metadata rows or mask do not match")
        if data["X"].shape != (len(meta), len(proteins)):
            raise ValueError("Protein dimensions do not match the prepared matrix")
        times = pd.to_numeric(meta["time_h"], errors="coerce")
        treatment = meta["treatment"].astype(str)
        selected = ((meta["dataset"] == "PTDS") & np.isin(split, ["train", "val"])
                    & ~treatment.str.startswith("untreated") & ~treatment.eq("DMSO")
                    & times.isin(TIMES)).to_numpy()
        positions = np.flatnonzero(selected)
        labels = np.searchsorted(TIMES, times.iloc[positions].to_numpy())
        accessions = proteins["protein"].str.split("_", n=1).str[0]
        if accessions.duplicated().any():
            raise ValueError("Multiple protein features map to the same UniProt accession")
        mask = data["mask"][positions].astype(bool)
        # Undo per-protein scaling before within-sample abundance ranking.
        log_values = (data["X"][positions] * proteins["sd_log2"].to_numpy()
                      + proteins["mean_log2"].to_numpy())
        values = np.zeros(log_values.shape, dtype=np.float32)
        values[mask] = np.exp2(log_values[mask]).astype(np.float32)
        if not np.isfinite(values).all() or (values[mask] <= 0).any():
            raise ValueError("Invalid reconstructed positive abundances")
        sample_ids = [str(i) for i in positions]
        profiles = ad.AnnData(values, obs=pd.DataFrame(index=sample_ids),
                              var=pd.DataFrame(index=accessions))
        return profiles, labels, split[positions], positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--esmc-cache", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    verify_sha256(args.checkpoint, CHECKPOINT_SHA256)
    verify_sha256(args.esmc_cache, CACHE_SHA256)
    profiles, labels, split, positions = prepare_profiles(args.work_dir)
    train, val = split == "train", split == "val"
    if not np.array_equal(np.unique(labels[train]), np.arange(3)):
        raise ValueError("Training profiles must contain all three time classes")
    if not np.array_equal(np.unique(labels[val]), np.arange(3)):
        raise ValueError("Validation profiles must contain all three time classes")
    torch.manual_seed(args.seed)
    print(f"Encoding {train.sum()} training and {val.sum()} validation profiles", flush=True)
    result = compute_sst(str(args.checkpoint), profiles, device=args.device,
                         batch_size=args.batch_size, num_workers=0,
                         esmc_cache=str(args.esmc_cache))
    if result["sample_ids"] != profiles.obs_names.tolist():
        raise ValueError("OmicsFM embeddings are not aligned with input profiles")
    emb = result["sst_emb"]
    if emb.shape != (len(profiles), 256) or not np.isfinite(emb).all():
        raise ValueError(f"Invalid OmicsFM embeddings: shape {emb.shape}")
    scaler = StandardScaler().fit(emb[train])
    model = LogisticRegression(C=1.0, max_iter=3000).fit(scaler.transform(emb[train]),
                                                     labels[train])
    probabilities = model.predict_proba(scaler.transform(emb[val]))
    predicted = model.classes_[probabilities.argmax(axis=1)]
    majority = np.bincount(labels[train], minlength=3).argmax()
    summary = {
        "checkpoint": "rednaSander/omicsfm/proteomics_esmc",
        "checkpoint_revision": "71d857da1db9de896514322aa8b8d7a85396a698",
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "esmc_cache_sha256": CACHE_SHA256,
        "work_dir": str(args.work_dir),
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
        "logistic_regression_c": 1.0,
        "embedding_passes": 1,  # compute_sst is called once
        "max_proteins_per_pass": max_proteins_per_pass(args.checkpoint),
        "train_counts_6_24_48h": np.bincount(labels[train], minlength=3).tolist(),
        "validation_counts_6_24_48h": np.bincount(labels[val], minlength=3).tolist(),
        "majority_class_h": int(TIMES[majority]),
        "majority_validation_accuracy": float(np.mean(labels[val] == majority)),
        "validation_accuracy": float(accuracy_score(labels[val], predicted)),
        "validation_balanced_accuracy": float(balanced_accuracy_score(labels[val], predicted)),
        "validation_log_loss": float(log_loss(labels[val], probabilities, labels=[0, 1, 2])),
        "validation_confusion_rows_true_columns_predicted": confusion_matrix(
            labels[val], predicted, labels=[0, 1, 2]).tolist(),
    }
    np.savez_compressed(args.out_dir / "embeddings.npz", embeddings=emb,
                        row_indices=positions, split=split, time_h=TIMES[labels])
    pred = pd.DataFrame({"meta_row": positions[val], "true_time_h": TIMES[labels[val]],
                         "predicted_time_h": TIMES[predicted],
                         "p_6h": probabilities[:, 0], "p_24h": probabilities[:, 1],
                         "p_48h": probabilities[:, 2]})
    pred.to_csv(args.out_dir / "validation_predictions.csv", index=False)
    text = json.dumps(summary, indent=2)
    (args.out_dir / "validation_summary.json").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()

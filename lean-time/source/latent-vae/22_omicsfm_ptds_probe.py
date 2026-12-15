"""Frozen OmicsFM on the exact experiment 16/20 within-line PTDS splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TIMES = (6, 24, 48)
CHECKPOINT = "24d8ff13accde57846018f01c5db86c548004b64a36d553f9707651d02458e57"
CACHE = "4dd78c33dda5ff4fa5097416f96b7508ac537cbfadf1b45274aad6ad99520c7b"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(work, source):
    proteins = pd.read_csv(work / "proteins.csv", keep_default_na=False)
    meta = pd.read_csv(work / "meta.csv", keep_default_na=False)
    with np.load(work / "data.npz", allow_pickle=False) as data:
        x, mask, split = data["X"], data["mask"].astype(bool), data["split"].astype(str)
    if x.shape != mask.shape or x.shape != (len(meta), len(proteins)):
        raise ValueError("PTDS dimensions differ")
    if not np.array_equal(split, meta.split.astype(str)):
        raise ValueError("PTDS split mismatch")
    times = pd.to_numeric(meta.time_h, errors="raise")
    selected = (meta.dataset.eq("PTDS") & times.isin(TIMES)
                & ~meta.treatment.str.startswith("untreated") & meta.treatment.ne("DMSO"))
    rows = np.flatnonzero(selected.to_numpy())
    meta = meta.iloc[rows].copy().reset_index(drop=True)
    meta.insert(0, "profile_row", rows)
    saved = pd.read_csv(source / "profile_metadata.csv", keep_default_na=False)
    for column in ("profile_row", "cell_line", "condition", "split", "time_h", "machine"):
        if not np.array_equal(meta[column].to_numpy(), saved[column].to_numpy()):
            raise ValueError(f"PTDS source metadata mismatch: {column}")
    if not np.isfinite(x[mask]).all():
        raise ValueError("Non-finite measured values")
    accessions = proteins.protein.str.split("_", n=1).str[0]
    if accessions.duplicated().any() or accessions.eq("").any():
        raise ValueError("UniProt accessions must be unique and nonempty")
    mean = pd.to_numeric(proteins.mean_log2, errors="raise").to_numpy()
    sd = pd.to_numeric(proteins.sd_log2, errors="raise").to_numpy()
    if not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Invalid protein scaling")
    return x[rows], mask[rows], proteins, meta, accessions


def check_splits(meta):
    for line, group in meta.groupby("cell_line", sort=True):
        condition_sets = []
        for split in ("train", "val", "test"):
            subset = group[group.split.eq(split)]
            if set(subset.time_h.astype(int)) != set(TIMES):
                raise ValueError(f"{line} {split} missing time classes")
            condition_sets.append(set(subset.condition))
        if any(condition_sets[i] & condition_sets[j] for i in range(3) for j in range(i)):
            raise ValueError(f"{line}: condition split overlap")


def evaluate(meta, embeddings):
    if embeddings.shape != (len(meta), 256) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid or unaligned OmicsFM embeddings")
    check_splits(meta)
    scores, predictions = [], []
    for line, group in meta.groupby("cell_line", sort=True):
        idx = group.index.to_numpy()
        train = group.split.eq("train").to_numpy()
        y = group.time_h.to_numpy(dtype=int)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000))
        model.fit(embeddings[idx[train]], y[train])
        for split in ("val", "test"):
            test = group.split.eq(split).to_numpy()
            pred = model.predict(embeddings[idx[test]])
            scores.append({"cell_line": line, "split": split, "features": "omicsfm",
                           "train_n": int(train.sum()), "test_n": int(test.sum()),
                           "accuracy": float(accuracy_score(y[test], pred)),
                           "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
                           "chance": 1 / 3,
                           "confusion_rows_true": json.dumps(confusion_matrix(y[test], pred, labels=TIMES).tolist())})
            selected = group.iloc[np.flatnonzero(test)].copy()
            selected["predicted_time_h"] = pred
            predictions.append(selected)
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def prior_embeddings(path, meta):
    with np.load(path, allow_pickle=False) as data:
        emb, rows, split, time = (data[key] for key in ("embeddings", "row_indices", "split", "time_h"))
    selected = meta.split.isin(["train", "val"]).to_numpy()
    if (not np.array_equal(rows, meta.profile_row.to_numpy()[selected])
            or not np.array_equal(split.astype(str), meta.split.to_numpy()[selected])
            or not np.array_equal(time.astype(int), meta.time_h.to_numpy(dtype=int)[selected])
            or emb.shape != (selected.sum(), 256) or not np.isfinite(emb).all()):
        raise ValueError("Prior OmicsFM embeddings do not align with PTDS")
    return emb


def save_reports(scores, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recalls = []
    for row in scores.itertuples(index=False):
        matrix = np.asarray(json.loads(row.confusion_rows_true))
        if matrix.shape != (len(TIMES), len(TIMES)) or (matrix < 0).any() or (matrix.sum(axis=1) == 0).any():
            raise ValueError(f"{row.cell_line} {row.split} {row.features}: invalid confusion matrix")
        for i, time in enumerate(TIMES):
            total = int(matrix[i].sum())
            correct = int(matrix[i, i])
            recalls.append({"cell_line": row.cell_line, "split": row.split, "features": row.features,
                            "time_h": time, "correct": correct, "n": total, "recall": correct / total})
    pd.DataFrame(recalls).to_csv(output / "per_time_recall.csv", index=False)
    test = scores[scores["split"].eq("test")]
    table = test.pivot(index="cell_line", columns="features", values="balanced_accuracy")
    ax = table.plot.bar(figsize=(15, 5), ylim=(0, 1), rot=75)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("PTDS: matched held-out-condition comparisons")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "test_balanced_accuracy.png", dpi=150)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "ptds-dir", "prior", "checkpoint", "esmc-cache", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", type=int, default=0, help="Encode only N test profiles; do not score")
    args = parser.parse_args()
    if args.batch_size < 1 or args.smoke < 0:
        parser.error("batch size must be positive and smoke nonnegative")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    if sha256(args.checkpoint) != CHECKPOINT or sha256(args.esmc_cache) != CACHE:
        raise ValueError("Unexpected checkpoint or cache hash")
    x, mask, proteins, meta, accessions = load_inputs(args.work_dir, args.ptds_dir)
    check_splits(meta)
    old = prior_embeddings(args.prior, meta)
    test = np.flatnonzero(meta.split.eq("test").to_numpy())
    if args.smoke:
        test = test[:args.smoke]
    import anndata as ad
    import torch
    from omicsfm.api import compute_sst

    log_values = x[test] * proteins.sd_log2.to_numpy() + proteins.mean_log2.to_numpy()
    values = np.zeros(log_values.shape, dtype=np.float32)
    values[mask[test]] = np.exp2(log_values[mask[test]]).astype(np.float32)
    if not np.isfinite(values).all() or (values[mask[test]] <= 0).any():
        raise ValueError("Invalid reconstructed positive abundances")
    profiles = ad.AnnData(values, obs=pd.DataFrame(index=meta.profile_row.iloc[test].astype(str)),
                          var=pd.DataFrame(index=accessions))
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    print(f"Encoding {len(test)} held-out test profiles on CPU", flush=True)
    result = compute_sst(str(args.checkpoint), profiles, device="cpu", batch_size=args.batch_size,
                         num_workers=0, esmc_cache=str(args.esmc_cache))
    encoded = result["sst_emb"]
    if (result["sample_ids"] != profiles.obs_names.tolist() or encoded.shape != (len(test), 256)
            or not np.isfinite(encoded).all()):
        raise ValueError("Invalid OmicsFM test embeddings")
    if args.smoke:
        (args.out_dir / "smoke.json").write_text(json.dumps({"test_profiles": len(test), "shape": list(encoded.shape)}) + "\n")
        return
    embeddings = np.empty((len(meta), 256), dtype=encoded.dtype)
    embeddings[meta.split.isin(["train", "val"]).to_numpy()] = old
    embeddings[test] = encoded
    scores, predictions = evaluate(meta, embeddings)
    baseline = pd.read_csv(args.ptds_dir / "scores.csv")
    baseline = baseline[baseline.features.isin(["cellnet", "mapped_proteins", "technical"])]
    expected = scores[["cell_line", "split", "train_n", "test_n"]]
    for name, group in baseline.groupby("features"):
        if not expected.sort_values(["cell_line", "split"]).reset_index(drop=True).equals(
                group[expected.columns].sort_values(["cell_line", "split"]).reset_index(drop=True)):
            raise ValueError(f"Baseline {name} has different folds")
    if set(baseline.features) != {"cellnet", "mapped_proteins", "technical"}:
        raise ValueError("Missing baseline")
    np.savez_compressed(args.out_dir / "embeddings.npz", embeddings=embeddings,
                        profile_rows=meta.profile_row.to_numpy())
    combined_scores = pd.concat([scores, baseline], ignore_index=True)
    combined_scores.to_csv(args.out_dir / "scores.csv", index=False)
    save_reports(combined_scores, args.out_dir)
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    meta.to_csv(args.out_dir / "profile_metadata.csv", index=False)
    summary = {"checkpoint_sha256": CHECKPOINT, "cache_sha256": CACHE,
               "prior_embeddings_sha256": sha256(args.prior), "seed_test": args.seed,
               "batch_size_test": args.batch_size, "work_dir": str(args.work_dir),
               "prior_embeddings": str(args.prior), "ptds_dir": str(args.ptds_dir),
               "note": "Train/validation use experiment 06 seed-0 embeddings; test encoded separately seed 0. Single sampled pass, max 1024 features; test binning row positions restart."}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "COMPLETED").write_text("success\n")
    print("Completed PTDS OmicsFM comparison", flush=True)


if __name__ == "__main__":
    main()

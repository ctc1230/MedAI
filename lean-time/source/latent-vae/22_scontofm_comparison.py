"""Prepare and evaluate matched Zhu and EMT frozen-encoder comparisons."""
import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from cellnet import CellNetImageConverter
from sklearn.metrics import balanced_accuracy_score


def module(filename):
    spec = importlib.util.spec_from_file_location(filename.replace(".", "_"), Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


rna = module("15_cellnet_rna_time_probe.py")
zhu = module("17_zhu_cellnet_pca.py")
zhu_counts = module("19_zhu_rna_cellnet_pca.py")
EMT_CLASSES = ("0d", "8h", "1d", "3d", "7d")
ZHU_CLASSES = ("Stim8hr", "Stim48hr")


def check_alignment(meta, embeddings, ids):
    if meta.cell_id.duplicated().any() or meta.cell_id.eq("").any():
        raise ValueError("Cell IDs must be unique and nonempty")
    if not np.array_equal(meta.cell_id.to_numpy(dtype=str), np.asarray(ids).astype(str)):
        raise ValueError("Embedding cell IDs do not match cohort metadata in order")
    if embeddings.ndim != 2 or len(embeddings) != len(meta) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid aligned embeddings")


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=False)
    rna.verify_checkpoint(args.release)
    provenance = {}
    if args.dataset == "zhu":
        embeddings, meta, _ = zhu.load_embeddings(args.source, include_d1_d2=True)
        counts, genes, hashes = zhu_counts.load_selected_counts(args.data, meta)
        provenance["source_files_sha256"] = hashes
    else:
        summary = json.loads((args.source / "summary.json").read_text())
        if summary.get("dataset") != "emt" or not summary.get("encoder_frozen"):
            raise ValueError("Expected frozen EMT CellNet source")
        if rna.file_sha256(args.gtf) != summary["gene_gtf_sha256"]:
            raise ValueError("GTF mismatch")
        counts, genes, meta, _, _ = rna.load_emt(args.data, summary["per_group_cap"], summary["seed"],
                                                  args.gtf, within_line=True)
        saved = pd.read_csv(args.source / "sample_metadata.csv")
        for col in ("cell_id", "group", "condition", "inducer", "run", "panel", "experiment", "library_size", "n_genes"):
            if not np.array_equal(meta[col].to_numpy(), saved[col].to_numpy()):
                raise ValueError(f"EMT source metadata mismatch: {col}")
        with np.load(args.source / "embeddings.npz", allow_pickle=False) as data:
            embeddings, ids = data["embeddings"], data["cell_ids"]
        check_alignment(meta, embeddings, ids)
        chosen = meta.condition.isin(EMT_CLASSES).to_numpy()
        meta, counts, embeddings = meta.loc[chosen].reset_index(drop=True), counts[chosen], embeddings[chosen]
        reference = json.loads(args.exp20_summary.read_text())["emt_file_sha256"]
        for path, digest in reference.items():
            if rna.file_sha256(Path(path)) != digest:
                raise ValueError(f"EMT source file hash differs from exp20: {path}")
        provenance["source_files_sha256"] = reference
    check_alignment(meta, embeddings, meta.cell_id)
    converter = CellNetImageConverter(args.release, species="Human")
    resolved = converter.resolve_gene_ids(genes)
    mapped = (resolved > 0) & np.array([int(i) in converter.id_to_pixel for i in resolved])
    direct = rna.normalized_counts(counts)[:, mapped]
    sparse.save_npz(args.out / "counts.npz", counts.tocsr())
    sparse.save_npz(args.out / "rna.npz", direct.tocsr())
    np.save(args.out / "genes.npy", np.asarray(genes, dtype=str))
    np.savez_compressed(args.out / "cellnet.npz", embeddings=embeddings,
                        cell_ids=meta.cell_id.to_numpy(dtype=str))
    meta.to_csv(args.out / "metadata.csv", index=False)
    provenance.update({"dataset": args.dataset, "mapped_cellnet_genes": int(mapped.sum()),
                       "source": str(args.source), "gtf": str(args.gtf),
                       "source_sha256": {name: rna.file_sha256(args.source / name)
                                         for name in ("embeddings.npz", "sample_metadata.csv", "summary.json")}})
    (args.out / "prepare.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Prepared {args.dataset}: {counts.shape}, mapped {mapped.sum()}", flush=True)


def splits(dataset, meta):
    if dataset == "zhu":
        tests = []
        for target in ("D4", "D1", "D2"):
            tests.append((f"D3_to_{target}", meta.donor.eq("D3").to_numpy(),
                          meta.donor.eq(target).to_numpy(), ZHU_CLASSES))
        return tests, []
    tests, excluded = [], []
    for (line, inducer), group in meta.groupby(["group", "inducer"], sort=True):
        eligible = meta.group.eq(line) & meta.inducer.eq(inducer) & meta.condition.isin(EMT_CLASSES)
        for source, target in (("experiment1", "experiment2"), ("experiment2", "experiment1")):
            name = f"{line}_{inducer}_{source}_to_{target}"
            missing = {part: [label for label in EMT_CLASSES
                              if (group.experiment.eq(part) & group.condition.eq(label)).sum() < (4 if part == source else 1)]
                       for part in (source, target)}
            if any(missing.values()):
                excluded.append({"evaluation": name, "missing_or_small": missing})
            else:
                tests.append((name, (eligible & meta.experiment.eq(source)).to_numpy(),
                              (eligible & meta.experiment.eq(target)).to_numpy(), EMT_CLASSES))
    return tests, excluded


def evaluate_arrays(meta, features, tests):
    scores, recalls, predictions = [], [], []
    for name, train, test, classes in tests:
        train, test = np.asarray(train, dtype=bool), np.asarray(test, dtype=bool)
        if np.any(train & test) or set(meta.loc[train, "condition"]) != set(classes) or set(meta.loc[test, "condition"]) != set(classes):
            raise ValueError(f"Invalid train/test split: {name}")
        for feature, values in features.items():
            pred = rna.prediction(feature, values, meta, train, test)
            truth = meta.loc[test, "condition"].to_numpy()
            scores.append({"evaluation": name, "features": feature, "train_n": int(train.sum()),
                           "test_n": int(test.sum()), "balanced_accuracy": float(balanced_accuracy_score(truth, pred))})
            for label in classes:
                sel = truth == label
                recalls.append({"evaluation": name, "features": feature, "condition": label,
                                "correct": int((pred[sel] == label).sum()), "n": int(sel.sum()),
                                "recall": float(np.mean(pred[sel] == label))})
            rows = meta.loc[test].copy()
            rows["evaluation"], rows["features"], rows["predicted"] = name, feature, pred
            predictions.append(rows)
        print(f"Evaluated {name}", flush=True)
    if not scores:
        raise ValueError("No eligible comparisons")
    return pd.DataFrame(scores), pd.DataFrame(recalls), pd.concat(predictions, ignore_index=True)


def check_prediction_ids(meta, tests, predictions, feature_names):
    for name, _, test, _ in tests:
        expected = set(meta.loc[test, "cell_id"])
        fold = predictions[predictions.evaluation.eq(name)]
        if set(fold.features) != set(feature_names):
            raise ValueError(f"{name}: missing feature predictions")
        for feature, group in fold.groupby("features"):
            if group.cell_id.duplicated().any() or set(group.cell_id) != expected:
                raise ValueError(f"{name}: {feature} test cell IDs do not match")


def plot_balanced_scores(scores, dataset, output):
    pivot = scores.pivot(index="evaluation", columns="features", values="balanced_accuracy")
    pivot.index = (pivot.index.str.replace("experiment1_to_experiment2", "E1→E2", regex=False)
                   .str.replace("experiment2_to_experiment1", "E2→E1", regex=False)
                   .str.replace("_", " ", regex=False))
    ax = pivot.plot.barh(figsize=(11, max(4, len(pivot) * .45)), xlim=(0, 1))
    ax.axvline(.5 if dataset == "zhu" else .2, color="grey", linestyle="--", label="chance")
    ax.set_xlabel("Balanced accuracy")
    ax.set_ylabel("Evaluation")
    ax.set_title(f"{dataset.upper()}: matched held-out comparisons")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.10), ncol=5)
    ax.figure.tight_layout()
    ax.figure.savefig(output, dpi=150)
    plt.close(ax.figure)


def evaluate(args):
    meta = pd.read_csv(args.out / "metadata.csv", keep_default_na=False)
    features = {}
    for name in ("scontofm", "cellnet"):
        with np.load(args.out / f"{name}.npz", allow_pickle=False) as data:
            values, ids = data["embeddings"], data["cell_ids"]
        check_alignment(meta, values, ids)
        features[name] = values
    features["rna"] = sparse.load_npz(args.out / "rna.npz")
    if features["rna"].shape[0] != len(meta):
        raise ValueError("RNA rows differ from metadata")
    features["technical"] = None
    tests, excluded = splits(args.dataset, meta)
    scores, recalls, predictions = evaluate_arrays(meta, features, tests)
    check_prediction_ids(meta, tests, predictions, features)
    scores.to_csv(args.out / "scores.csv", index=False)
    recalls.to_csv(args.out / "per_time_recall.csv", index=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "exclusions.json").write_text(json.dumps(excluded, indent=2) + "\n")
    rows = []
    for name, train, test, _ in tests:
        for role, mask in (("train", train), ("test", test)):
            part = meta.loc[mask, ["cell_id", "condition"]].copy()
            part["evaluation"], part["role"] = name, role
            rows.append(part)
    pd.concat(rows, ignore_index=True).to_csv(args.out / "split_membership.csv", index=False)
    plot_balanced_scores(scores, args.dataset, args.out / "balanced_accuracy.png")
    for name, group in recalls.groupby("evaluation", sort=True):
        table = group.pivot(index="condition", columns="features", values="recall").reindex(
            ZHU_CLASSES if args.dataset == "zhu" else EMT_CLASSES)
        ax = table.plot.bar(figsize=(8, 4), ylim=(0, 1), rot=0)
        ax.set_ylabel("Per-time recall")
        ax.set_title(name)
        ax.figure.tight_layout()
        plot_dir = args.out / "recall_plots"
        plot_dir.mkdir(exist_ok=True)
        ax.figure.savefig(plot_dir / f"{name}.png", dpi=140)
        plt.close(ax.figure)
    (args.out / "EVALUATED").write_text("success\n")
    print(f"Completed {args.dataset} evaluation", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "evaluate"))
    parser.add_argument("--dataset", choices=("zhu", "emt"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--gtf", type=Path)
    parser.add_argument("--exp20-summary", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        if not all((args.source, args.data, args.release)) or (args.dataset == "emt" and not all((args.gtf, args.exp20_summary))):
            parser.error("prepare requires source, data, release and EMT GTF/exp20 summary")
        prepare(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

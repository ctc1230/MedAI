"""Examine individual and cumulative PCs using the experiment 19/20 splits."""

import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cellnet import CellNetImageConverter
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module("pca20", "20_ptds_emt_pca.py")
zhu = load_module("pca19", "19_zhu_rna_cellnet_pca.py")
COUNTS = (2, 5, 10, 20, 50)


def pc_scores(features, train):
    features = np.asarray(features)
    train = np.asarray(train, dtype=bool)
    if features.ndim != 2 or len(train) != len(features) or train.sum() < 3 or train.all():
        raise ValueError("PCA requires matching, nonempty train and test rows")
    if not np.isfinite(features).all():
        raise ValueError("PCA inputs must be finite")
    count = min(50, int(train.sum()) - 1, features.shape[1])
    model = PCA(n_components=count, svd_solver="full").fit(features[train])
    if not np.isfinite(model.explained_variance_ratio_).all() or model.singular_values_[0] <= 0:
        raise ValueError("Training data have no finite PCA variation")
    rank = int(np.sum(model.singular_values_ >
                      model.singular_values_[0] * max(features[train].shape) * np.finfo(features.dtype).eps))
    if rank == 0:
        raise ValueError("Training data have zero numerical rank")
    return model, model.transform(features)[:, :rank], rank


def categorical_associations(points, meta, train):
    """Descriptive reference-only eta-squared, not adjusted or significance tested."""
    records = []
    for column in ("time_label", "donor", "group", "cell_line", "treatment", "condition",
                   "inducer", "experiment", "run", "lane", "machine", "panel"):
        if column not in meta:
            continue
        categories = meta.loc[train, column]
        valid = categories.notna().to_numpy() & categories.astype(str).ne("").to_numpy()
        categories = categories.astype(str).to_numpy()[valid]
        if len(set(categories)) < 2 or len(set(categories)) >= len(categories):
            continue
        values = points[train][valid]
        centered = values - values.mean(axis=0)
        total = (centered ** 2).sum(axis=0)
        between = np.zeros(points.shape[1])
        for category in np.unique(categories):
            group = centered[categories == category]
            between += len(group) * group.mean(axis=0) ** 2
        for i, (numerator, denominator) in enumerate(zip(between, total)):
            if denominator > 0:
                records.append({"metadata": column, "pc": i + 1, "n": len(values),
                                "groups": len(set(categories)), "eta_squared": float(numerator / denominator)})
    return records


def plot_pairs(points, meta, train, ratios, output, name):
    pairs = [(i, i + 1) for i in (0, 2, 4) if i + 1 < points.shape[1]]
    if not pairs:
        return
    labels = sorted(meta.time_label.unique())
    fig, axes = plt.subplots(2, len(pairs), figsize=(5 * len(pairs), 8), squeeze=False,
                             sharex="col", sharey="col")
    for row, (role, selected) in enumerate((("reference", train), ("held-out", ~train))):
        for ax, (x, y) in zip(axes[row], pairs):
            for label, color in zip(labels, base.COLORS):
                mask = selected & meta.time_label.eq(label).to_numpy()
                ax.scatter(points[mask, x], points[mask, y], s=10, alpha=.55, color=color, label=label)
            ax.set_xlabel(f"PC{x + 1} ({ratios[x]:.1%})")
            ax.set_ylabel(f"PC{y + 1} ({ratios[y]:.1%})")
            ax.set_title(role)
            ax.legend(title="label", fontsize=7)
    fig.suptitle(name + " — reference-only PCA")
    fig.tight_layout()
    fig.savefig(output, dpi=120)
    plt.close(fig)


def run_fold(dataset, name, meta, representations, train, classes, out):
    train = np.asarray(train, dtype=bool)
    labels = meta.time_label.astype(str).to_numpy()
    if set(labels[train]) != set(classes) or set(labels[~train]) != set(classes):
        raise ValueError(f"{name}: both splits must contain every class")
    out.mkdir(parents=True, exist_ok=False)
    scores, associations = [], []
    for representation, features in representations.items():
        features = np.asarray(features)
        pca, points, rank = pc_scores(features, train)
        coords = meta.copy().reset_index(drop=True)
        coords["role"] = np.where(train, "reference", "test")
        for i in range(rank):
            coords[f"PC{i + 1}"] = points[:, i]
        coords.to_csv(out / f"{representation}_coordinates.csv", index=False)
        np.savez_compressed(out / f"{representation}_pca.npz", mean=pca.mean_,
                            components=pca.components_[:rank], variance=pca.explained_variance_[:rank],
                            variance_ratio=pca.explained_variance_ratio_[:rank])
        plot_pairs(points, coords, train, pca.explained_variance_ratio_, out / f"{representation}_pairs.png",
                   f"{name}: {representation}")
        for item in categorical_associations(points, coords, train):
            associations.append({"dataset": dataset, "fold": name, "representation": representation, **item})
        probes = [(f"pc_{i + 1}", points[:, i:i + 1]) for i in range(rank)]
        probes += [(f"first_{n}", points[:, :n]) for n in COUNTS if n <= rank]
        probes.append(("full", features))
        for probe, values in probes:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(values[train], labels[train])
            predicted = model.predict(values[~train])
            truth = labels[~train]
            for label in classes:
                mask = truth == label
                scores.append({"dataset": dataset, "fold": name, "representation": representation,
                               "probe": probe, "time_label": label, "test_n": int(mask.sum()),
                               "correct": int((predicted[mask] == label).sum()),
                               "recall": float(np.mean(predicted[mask] == label)),
                               "train_n": int(train.sum()), "n_pcs_available": rank})
        print(f"Completed {name}: {representation} ({rank} PCs)", flush=True)
    return scores, associations


def run_zhu(args, root):
    embeddings, meta, _, _, _, source = zhu.distributions.load_inputs(args.zhu_dir, args.zhu_pca_dir)
    base.rna_probe.verify_checkpoint(args.release)
    if source["asset_sha256"] != base.rna_probe.HASHES:
        raise ValueError("Zhu CellNet checkpoint differs from source run")
    counts, genes, hashes = zhu.load_selected_counts(args.zhu_data, meta)
    converter = CellNetImageConverter(args.release, species="Human")
    ids = converter.resolve_gene_ids(genes)
    mapped = (ids > 0) & np.array([int(i) in converter.id_to_pixel for i in ids])
    if mapped.sum() != source["mapping"]["mapped_genes"]:
        raise ValueError("Zhu gene mapping differs from source run")
    rna = base.rna_probe.normalized_counts(counts)[:, mapped].toarray()
    scores, associations = [], []
    for donor in ("D4", "D1", "D2"):
        selected = meta.donor.isin(["D3", donor]).to_numpy()
        group = meta.loc[selected].reset_index(drop=True)
        group["time_label"] = group.condition
        train = group.donor.eq("D3").to_numpy()
        s, a = run_fold("Zhu", f"D3_to_{donor}", group,
                        {"rna": rna[selected], "cellnet": embeddings[selected]}, train,
                        zhu.LABELS, root / "zhu" / f"D3_to_{donor}")
        scores.extend(s)
        associations.extend(a)
    return scores, associations, hashes


def run_ptds(args, root):
    meta, embeddings, values, masks = base.load_ptds_inputs(args)
    scores, associations = [], []
    for line, splits in base.protein_probe.split_by_line(meta):
        selected = splits["train"] | splits["test"]
        group = meta.loc[selected].reset_index(drop=True)
        train = group.split.eq("train").to_numpy()
        group["time_label"] = group.time_h.astype(int).astype(str)
        raw = base.protein_probe.protein_features(values[selected], masks[selected], train)
        scaler = StandardScaler().fit(raw[train])
        s, a = run_fold("PTDS", line, group,
                        {"protein": scaler.transform(raw), "cellnet": embeddings[selected]},
                        train, base.PTDS_LABELS, root / "ptds" / line.replace("/", "_"))
        scores.extend(s)
        associations.extend(a)
    return scores, associations


def run_emt(args, root):
    meta, embeddings, rna = base.load_emt_inputs(args)
    scores, associations, exclusions = [], [], []
    for (line, inducer), subset in meta.groupby(["group", "inducer"], sort=True):
        indices = subset.index[subset.condition.isin(base.EMT_LABELS)].to_numpy()
        group = meta.loc[indices].reset_index(drop=True)
        group["time_label"] = group.condition
        for ref, test in (("experiment1", "experiment2"), ("experiment2", "experiment1")):
            missing = {part: [label for label in base.EMT_LABELS
                              if (group.experiment.eq(part) & group.condition.eq(label)).sum() <
                              (4 if part == ref else 1)] for part in (ref, test)}
            if any(missing.values()):
                exclusions.append({"cell_line": line, "inducer": inducer,
                                   "reference": ref, "test": test, "missing_or_small": missing})
                continue
            train = group.experiment.eq(ref).to_numpy()
            name = f"{line}_{inducer}_{ref}_to_{test}"
            s, a = run_fold("EMT", name, group,
                            {"rna": rna[indices].toarray(), "cellnet": embeddings[indices]},
                            train, base.EMT_LABELS, root / "emt" / line / inducer / f"{ref}_to_{test}")
            scores.extend(s)
            associations.extend(a)
    if not scores:
        raise ValueError("No eligible EMT evaluations")
    return scores, associations, exclusions


def write_report(root, balanced):
    probes = [f"first_{n}" for n in COUNTS] + ["full"]
    display = ["2", "5", "10", "20", "50", "Full"]
    overview = balanced[balanced.probe.isin(probes)]
    overview = overview[~((overview.dataset == "Zhu") & (overview.fold != "D3_to_D4"))]
    grouped = overview.groupby(["dataset", "representation", "probe"]).balanced_accuracy.agg(
        ["mean", "min", "max", "count"])
    datasets = [d for d in ("Zhu", "PTDS", "EMT") if d in overview.dataset.unique()]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        subset = overview[overview.dataset == dataset]
        for rep in sorted(subset.representation.unique()):
            means = subset[subset.representation == rep].groupby("probe").balanced_accuracy.mean()
            ax.plot(range(len(probes)), [means.get(probe, np.nan) for probe in probes],
                    marker="o", label=rep)
        ax.axhline({"Zhu": .5, "PTDS": 1 / 3, "EMT": .2}[dataset], color="grey",
                   linestyle="--", label="chance")
        ax.set_xticks(range(len(probes)), display)
        ax.set_ylim(0, 1)
        ax.set_title(dataset)
        ax.set_xlabel("First PCs or full features")
        ax.set_ylabel("Balanced accuracy")
        ax.legend()
    fig.tight_layout()
    fig.savefig(root / "pca_accuracy.png", dpi=150)
    plt.close(fig)

    lines = ["# Experiment 21: Time information across PCs", "",
             "Training-only PCA and fixed-C logistic regression. Values are held-out balanced accuracy;",
             "PTDS and EMT are unweighted fold means. Zhu D3→D4 is the main test.", "",
             "## Accuracy by number of PCs", "",
             "| Dataset | Representation | Folds | 2 | 5 | 10 | 20 | 50 | Full |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, rep in sorted(set(zip(overview.dataset, overview.representation))):
        group = overview[(overview.dataset == dataset) & (overview.representation == rep)]
        values = []
        for probe in probes:
            row = group[group.probe == probe]
            values.append(f"{row.balanced_accuracy.mean():.1%}" if not row.empty else "—")
        lines.append(f"| {dataset} | {rep} | {group.fold.nunique()} | " + " | ".join(values) + " |")
    lines.extend(["", "Folds are included only where the specified number of PCs is available;",
                  "see the [fold scores](balanced_scores.csv) for per-probe counts. Chance: Zhu 50%, "
                  "PTDS 33.3%, EMT 20%. Ranges below are not confidence intervals.", "",
                  "![Accuracy by number of PCs](pca_accuracy.png)", "",
                  "## First 50 PCs: range across folds", "",
                  "| Dataset | Representation | Folds | Mean | Min–max |",
                  "|---|---|---:|---:|---:|"])
    for (dataset, rep, probe), row in grouped.iterrows():
        if probe == "first_50":
            lines.append(f"| {dataset} | {rep} | {int(row['count'])} | {row['mean']:.1%} | "
                         f"{row['min']:.1%}–{row['max']:.1%} |")
    lines.extend(["", "## Zhu: additional exploratory donors, first 50 PCs", "",
                  "| Test donor | CellNet | RNA |", "|---|---:|---:|"])
    zhu = balanced[(balanced.dataset == "Zhu") & (balanced.probe == "first_50")]
    for donor in ("D4", "D1", "D2"):
        vals = zhu[zhu.fold == f"D3_to_{donor}"].set_index("representation").balanced_accuracy
        if {"cellnet", "rna"}.issubset(vals.index):
            lines.append(f"| {donor} | {vals['cellnet']:.1%} | {vals['rna']:.1%} |")
    lines.extend(["", "## PC pair examples", "",
                  "[Zhu D3→D4 CellNet](zhu/D3_to_D4/cellnet_pairs.png) · "
                  "[PTDS BT20 CellNet](ptds/BT20/cellnet_pairs.png) · "
                  "[EMT A549/EGF CellNet](emt/A549/EGF/experiment1_to_experiment2/cellnet_pairs.png)",
                  "", "[Per-time recalls and individual-PC scores](scores.csv) · "
                  "[Fold scores](balanced_scores.csv) · [Reference metadata associations](reference_pc_associations.csv)",
                  "", "## Limitations", "",
                  "- D1/D2 and selecting individual PCs from test scores are exploratory.",
                  "- Zhu time and sequencing lane are confounded. EMT directions reuse batches; panel and batch "
                  "effects may confound labels. PTDS earlier preprocessing used shared line statistics.",
                  "- CellNet protein inputs are out of distribution. Full and PC models use separately scaled "
                  "features; PTDS label ordering differs from experiment 16, causing small solver differences.",
                  "- Metadata associations are unadjusted; label prediction does not establish a biological trajectory."])
    (root / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "ptds-dir", "emt-data", "emt-dir", "gtf", "release",
                 "zhu-data", "zhu-dir", "zhu-pca-dir", "out-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if any(args.out_dir.resolve() == path.resolve() for key, path in vars(args).items() if key != "out_dir"):
        parser.error("output must differ from inputs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any((args.out_dir / name).exists() for name in ("zhu", "ptds", "emt", "summary.json", "scores.csv")):
        raise FileExistsError("Refusing to overwrite existing experiment output")
    scores, associations, zhu_hashes = run_zhu(args, args.out_dir)
    s, a = run_ptds(args, args.out_dir)
    scores.extend(s)
    associations.extend(a)
    s, a, exclusions = run_emt(args, args.out_dir)
    scores.extend(s)
    associations.extend(a)
    frame = pd.DataFrame(scores)
    frame.to_csv(args.out_dir / "scores.csv", index=False)
    balanced = frame.groupby(["dataset", "fold", "representation", "probe"], as_index=False).agg(
        balanced_accuracy=("recall", "mean"), test_n=("test_n", "sum"),
        train_n=("train_n", "first"), n_pcs_available=("n_pcs_available", "first"))
    balanced.to_csv(args.out_dir / "balanced_scores.csv", index=False)
    pd.DataFrame(associations).to_csv(args.out_dir / "reference_pc_associations.csv", index=False)
    (args.out_dir / "emt_exclusions.json").write_text(json.dumps(exclusions, indent=2) + "\n")
    write_report(args.out_dir, balanced)
    input_files = [args.zhu_dir / name for name in ("embeddings.npz", "sample_metadata.csv", "summary.json")]
    input_files += [args.ptds_dir / name for name in ("embeddings.npz", "profile_metadata.csv", "summary.json")]
    input_files += [args.emt_dir / name for name in ("embeddings.npz", "sample_metadata.csv", "summary.json")]
    input_files += [args.work_dir / name for name in ("data.npz", "meta.csv", "proteins.csv")]
    input_files += [args.gtf, args.ptds_dir / "protein_gene_mapping.csv"]
    input_files += sorted(args.emt_data.glob("GSE147405_*_TimeCourse_*.csv.gz"))
    provenance = {str(path): base.rna_probe.file_sha256(path) for path in input_files}
    summary = {"status": "complete", "inputs": {key: str(value) for key, value in vars(args).items()},
               "input_sha256": provenance, "zhu_source_sha256": zhu_hashes,
               "logistic": "training-only StandardScaler; fixed C=1, max_iter=3000",
               "pca": "full SVD, reference only; up to 50 nonzero numerical-rank PCs",
               "fold_counts": balanced.groupby("dataset").fold.nunique().to_dict(),
               "emt_exclusions": exclusions}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Completed experiment 21: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

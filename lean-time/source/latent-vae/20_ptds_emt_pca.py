"""Compare direct-input and CellNet PCA distributions for PTDS and EMT."""

import argparse
import importlib.util
import json
from pathlib import Path

from cellnet import CellNetImageConverter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protein_probe = load_module("protein_probe", "16_cellnet_ptds_time_probe.py")
rna_probe = protein_probe.rna_probe
distribution = load_module("distributions", "18_zhu_pca_distributions.py")
PTDS_LABELS = ("6", "24", "48")
EMT_LABELS = ("0d", "8h", "1d", "3d", "7d")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")


def fit_representation(features, train):
    features = np.asarray(features)
    train = np.asarray(train, dtype=bool)
    if features.ndim != 2 or len(train) != len(features) or train.sum() < 4 or (~train).sum() == 0:
        raise ValueError("PCA requires matching training and test rows")
    if not np.isfinite(features).all():
        raise ValueError("PCA features contain non-finite values")
    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(features[train])
    if not np.isfinite(pca.explained_variance_ratio_).all() or pca.explained_variance_.sum() <= 0:
        raise ValueError("Training profiles have no finite PCA variation")
    return pca, pca.transform(features)


def make_reference(points, labels, classes):
    center = points.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training PCA scores have no finite spread")
    return scale, distribution.fit_distributions(points / scale, labels, classes=classes)


def plot_bounds(points, model, scale):
    radius = max(
        fitted["bandwidth"] * np.sqrt(max(
            0.0, -2 * (fitted["kde_threshold"] + np.log(2 * np.pi * fitted["bandwidth"] ** 2))))
        for fitted in model.values()
    ) * scale
    low, high = points.min(axis=0), points.max(axis=0)
    padding = np.maximum(0.05 * (high - low), 1.05 * radius)
    return low - padding, high + padding


def plot_pair(meta, projections, fitted, classes, output, group_name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, representation in zip(axes, projections):
        points, ratios = projections[representation]
        scale, model = fitted[representation]
        low, high = plot_bounds(points, model, scale)
        x = np.linspace(low[0], high[0], 140)
        y = np.linspace(low[1], high[1], 140)
        xx, yy = np.meshgrid(x, y)
        grid = np.column_stack((xx.ravel(), yy.ravel())) / scale
        scores, _, _ = distribution.predict_distributions(grid, model, "kde", classes=classes)
        for i, label in enumerate(classes):
            mask = meta.time_label.eq(label).to_numpy()
            train = meta.role.eq("reference").to_numpy() & mask
            test = meta.role.eq("test").to_numpy() & mask
            ax.scatter(points[train, 0], points[train, 1], s=10, alpha=0.35,
                       c=COLORS[i], label=label)
            ax.scatter(points[test, 0], points[test, 1], s=19, alpha=0.65,
                       c=COLORS[i], marker="x")
            z = scores[:, i].reshape(xx.shape)
            threshold = model[label]["kde_threshold"]
            if z.min() < threshold < z.max():
                ax.contour(xx, yy, z, levels=[threshold], colors=[COLORS[i]], linewidths=1)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.set_title(representation)
        ax.set_xlabel(f"PC1 ({ratios[0]:.1%} of reference variance)")
        ax.set_ylabel(f"PC2 ({ratios[1]:.1%} of reference variance)")
        ax.legend(title="time", fontsize=8)
    fig.suptitle(f"{group_name}: reference dots, test crosses, KDE low-density contours")
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def replot_group(output):
    summary = json.loads((output / "summary.json").read_text())
    classes = tuple(summary["classes_in_model_order"])
    meta = pd.read_csv(output / "coordinates.csv", dtype={"time_label": str})
    if meta.time_label.isna().any() or set(meta.time_label) != set(classes):
        raise ValueError(f"{output}: coordinates do not contain the expected time labels")
    if not meta.role.isin(["reference", "test"]).all():
        raise ValueError(f"{output}: invalid reference/test role")
    scores = pd.read_csv(output / "scores.csv")
    if scores.analysis.nunique() != 1:
        raise ValueError(f"{output}: expected one analysis name")
    projections, fitted = {}, {}
    with np.load(output / "models.npz", allow_pickle=False) as data:
        for representation, info in summary["representations"].items():
            points = meta[[f"{representation}_PC1", f"{representation}_PC2"]].to_numpy(dtype=float)
            if not np.isfinite(points).all():
                raise ValueError(f"{output}: non-finite PCA coordinates")
            model = {}
            for i, label in enumerate(classes):
                prefix = f"{representation}_class{i}_"
                model[label] = {key: data[prefix + key] for key in
                                ("reference", "mean", "covariance", "bandwidth",
                                 "gaussian_threshold", "kde_threshold")}
            scale = float(data[f"{representation}_score_scale"])
            projections[representation] = (points, info["explained_variance_ratio"])
            fitted[representation] = (scale, model)
    plot_pair(meta, projections, fitted, classes, output / "pca_distributions.png", scores.analysis.iloc[0])


def run_group(dataset, group_name, meta, features, train, classes, output):
    train = np.asarray(train, dtype=bool)
    labels = meta.time_label.to_numpy()
    if set(labels[train]) != set(classes) or set(labels[~train]) != set(classes):
        raise ValueError(f"{group_name}: reference and test must contain all requested labels")
    rows = meta.copy().reset_index(drop=True)
    rows["role"] = np.where(train, "reference", "test")
    projections, fitted, predictions, parameters, models = {}, {}, [], {}, {}
    for representation, values in features.items():
        pca, points = fit_representation(values, train)
        scale, model = make_reference(points[train], labels[train], classes)
        projections[representation] = (points, pca.explained_variance_ratio_)
        fitted[representation] = (scale, model)
        rows[f"{representation}_PC1"] = points[:, 0]
        rows[f"{representation}_PC2"] = points[:, 1]
        parameters[representation] = {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "reference_score_rms_scale": scale,
            "classes": {label: {
                "center_pc1_pc2": (model[label]["mean"] * scale).tolist(),
                "covariance_pc": (model[label]["covariance"] * scale ** 2).tolist(),
                "kde_bandwidth_scaled": model[label]["bandwidth"],
                "gaussian_threshold_scaled": model[label]["gaussian_threshold"],
                "kde_threshold_scaled": model[label]["kde_threshold"],
            } for label in classes},
        }
        models[f"{representation}_pca_mean"] = pca.mean_
        models[f"{representation}_pca_components"] = pca.components_
        models[f"{representation}_score_scale"] = np.array(scale)
        for i, label in enumerate(classes):
            for key, value in model[label].items():
                models[f"{representation}_class{i}_{key}"] = value
        for method in distribution.MODELS:
            logdens, raw, uncertain = distribution.predict_distributions(
                points[~train] / scale, model, method, classes=classes)
            result = rows.loc[~train, list(meta.columns)].copy()
            result["dataset"], result["analysis"], result["representation"], result["model"] = (
                dataset, group_name, representation, method)
            result["raw_prediction"], result["uncertain"] = raw, uncertain
            result["prediction"] = np.where(uncertain, "uncertain", raw)
            for i, label in enumerate(classes):
                result[f"log_density_{label}"] = logdens[:, i]
            predictions.append(result)
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / "coordinates.csv", index=False)
    result = pd.concat(predictions, ignore_index=True)
    result.to_csv(output / "predictions.csv", index=False)
    np.savez_compressed(output / "models.npz", **models)
    plot_pair(rows, projections, fitted, classes, output / "pca_distributions.png", group_name)
    records = []
    for (representation, method, label), sub in result.groupby(["representation", "model", "time_label"]):
        correct = sub.raw_prediction.eq(sub.time_label)
        accepted = ~sub.uncertain
        records.append({
            "dataset": dataset, "analysis": group_name, "representation": representation,
            "model": method, "time_label": label, "test_n": len(sub),
            "forced_correct": int(correct.sum()), "forced_recall": float(correct.mean()),
            "uncertain": int((~accepted).sum()),
            "accepted_correct": int((correct & accepted).sum()),
            "accepted_wrong": int((~correct & accepted).sum()),
        })
    return records, parameters


def save_group(output, records, parameters, classes):
    pd.DataFrame(records).to_csv(output / "scores.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "classes_in_model_order": list(classes), "representations": parameters,
    }, indent=2) + "\n")


def load_ptds_inputs(args):
    source = json.loads((args.ptds_dir / "summary.json").read_text())
    if source.get("dataset") != "PTDS" or source.get("encoder_frozen") is not True:
        raise ValueError("Expected frozen PTDS CellNet source")
    x, mask, proteins, meta = protein_probe.load_profiles(args.work_dir)
    saved_meta = pd.read_csv(args.ptds_dir / "profile_metadata.csv", keep_default_na=False)
    for col in ("profile_row", "cell_line", "condition", "split", "time_h", "machine"):
        if not np.array_equal(meta[col].to_numpy(), saved_meta[col].to_numpy()):
            raise ValueError(f"PTDS source metadata mismatch: {col}")
    with np.load(args.ptds_dir / "embeddings.npz", allow_pickle=False) as data:
        embeddings, rows = data["embeddings"], data["profile_rows"]
    if not np.array_equal(rows, meta.profile_row) or embeddings.shape != (len(meta), 768) or not np.isfinite(embeddings).all():
        raise ValueError("PTDS embeddings do not align with selected profiles")
    mapping = pd.read_csv(args.ptds_dir / "protein_gene_mapping.csv", keep_default_na=False)
    if not np.array_equal(mapping.protein.to_numpy(), proteins.protein.to_numpy()):
        raise ValueError("PTDS mapping does not align with proteins")
    included = mapping.status.eq("mapped").to_numpy()
    values = np.minimum(protein_probe.relative_log_intensities(x, mask, proteins)[:, included], 6)
    mapped_mask = mask[:, included]
    return meta, embeddings, values, mapped_mask


def run_ptds(args, root):
    meta, embeddings, values, mapped_mask = load_ptds_inputs(args)
    all_scores = []
    for line, splits in protein_probe.split_by_line(meta):
        selected = splits["train"] | splits["test"]
        group = meta.loc[selected].reset_index(drop=True)
        train = group.split.eq("train").to_numpy()
        group["time_label"] = group.time_h.astype(int).astype(str)
        raw = protein_probe.protein_features(values[selected], mapped_mask[selected], train)
        scaler = protein_probe.StandardScaler().fit(raw[train])
        features = {"protein": scaler.transform(raw), "cellnet": embeddings[selected]}
        name = f"PTDS {line} train-to-test"
        out = root / "ptds" / line.replace("/", "_")
        records, params = run_group("PTDS", name, group, features, train, PTDS_LABELS, out)
        save_group(out, records, params, PTDS_LABELS)
        all_scores.extend(records)
        print(f"Completed {name}", flush=True)
    return all_scores


def load_emt_inputs(args):
    source = json.loads((args.emt_dir / "summary.json").read_text())
    if source.get("dataset") != "emt" or source.get("encoder_frozen") is not True:
        raise ValueError("Expected frozen EMT CellNet source")
    if rna_probe.file_sha256(args.gtf) != source["gene_gtf_sha256"]:
        raise ValueError("EMT GTF differs from the original run")
    rna_probe.verify_checkpoint(args.release)
    if source["asset_sha256"] != rna_probe.HASHES:
        raise ValueError("EMT pretrained assets do not match source run")
    counts, genes, meta, _, _ = rna_probe.load_emt(args.emt_data, source["per_group_cap"],
                                                  source["seed"], args.gtf, within_line=True)
    saved_meta = pd.read_csv(args.emt_dir / "sample_metadata.csv")
    for col in ("cell_id", "group", "condition", "inducer", "run", "panel", "experiment", "library_size", "n_genes"):
        if not np.array_equal(meta[col].to_numpy(), saved_meta[col].to_numpy()):
            raise ValueError(f"EMT source metadata mismatch: {col}")
    with np.load(args.emt_dir / "embeddings.npz", allow_pickle=False) as data:
        embeddings, cell_ids = data["embeddings"], data["cell_ids"].astype(str)
    if not np.array_equal(cell_ids, meta.cell_id) or embeddings.shape != (len(meta), 768) or not np.isfinite(embeddings).all():
        raise ValueError("EMT embeddings do not align with selected cells")
    converter = CellNetImageConverter(args.release, species="Human")
    ids = converter.resolve_gene_ids(genes)
    mapped = (ids > 0) & np.array([int(i) in converter.id_to_pixel for i in ids])
    if mapped.sum() != source["mapping"]["mapped_genes"]:
        raise ValueError("EMT mapped gene count differs from source run")
    rna = rna_probe.normalized_counts(counts)[:, mapped]
    return meta, embeddings, rna


def run_emt(args, root):
    meta, embeddings, rna = load_emt_inputs(args)
    all_scores, exclusions = [], []
    for (line, inducer), subset in meta.groupby(["group", "inducer"], sort=True):
        chosen = subset.condition.isin(EMT_LABELS).to_numpy()
        indices = subset.index.to_numpy()[chosen]
        group = meta.loc[indices].copy().reset_index(drop=True)
        group["time_label"] = group.condition
        for reference, test in (("experiment1", "experiment2"), ("experiment2", "experiment1")):
            missing = {part: [label for label in EMT_LABELS
                              if (group.experiment.eq(part) & group.condition.eq(label)).sum() < (4 if part == reference else 1)]
                       for part in (reference, test)}
            if any(missing.values()):
                exclusions.append({"cell_line": line, "inducer": inducer,
                                   "reference": reference, "test": test, "missing_or_small": missing})
                print(f"Excluded {line} {inducer} {reference} -> {test}: {missing}", flush=True)
                continue
            train = group.experiment.eq(reference).to_numpy()
            features = {"rna": rna[indices].toarray(), "cellnet": embeddings[indices]}
            name = f"EMT {line} {inducer} {reference}-to-{test}"
            out = root / "emt" / line / inducer / f"{reference}_to_{test}"
            records, params = run_group("EMT", name, group, features, train, EMT_LABELS, out)
            save_group(out, records, params, EMT_LABELS)
            all_scores.extend(records)
            print(f"Completed {name}", flush=True)
    (root / "emt_exclusions.json").write_text(json.dumps(exclusions, indent=2) + "\n")
    if not all_scores:
        raise ValueError("No EMT combinations contain all five eligible labels")
    return all_scores


def write_summary(root, scores, provenance):
    scores = pd.DataFrame(scores)
    scores.to_csv(root / "scores.csv", index=False)
    grouped = scores.groupby(["dataset", "analysis", "representation", "model"], sort=True)
    balanced = grouped.forced_recall.mean().rename("forced_balanced_accuracy")
    uncertain = grouped.uncertain.sum().rename("uncertain")
    n = grouped.test_n.sum().rename("test_n")
    overall = pd.concat([balanced, uncertain, n], axis=1).reset_index()
    overall.to_csv(root / "balanced_scores.csv", index=False)
    summaries = overall.groupby(["dataset", "representation", "model"]).forced_balanced_accuracy.agg(
        ["mean", "min", "max", "count"])
    lines = ["# Experiment 20: PTDS and EMT input versus CellNet PCA", "",
             "## Target", "", "Compare 2D PCA distributions of direct protein/RNA inputs and frozen CellNet embeddings.",
             "", "## Methodology", "",
             "PTDS: fit separately within each line on training treatment conditions, test held-out conditions; 6, 24 and 48 h.",
             "Direct PTDS uses the experiment 16 mapped relative-log protein features plus measurement masks, "
             "training-only imputation and standardization; CellNet PCA uses unscaled embeddings.",
             "PTDS profiles are replicate averages, not cells, and CellNet's protein input is out of distribution.",
             "", "EMT: fit separately for each line and inducer, both directions across experiment1/experiment2; "
             "0d, 8h, 1d, 3d and 7d only. RNA is normalized over all genes to 10,000, log1p, "
             "then mapped genes retained as in experiment 15, with absent panel genes represented as zero.",
             "", "All PCAs use reference-only full-SVD PCA; "
             "each representation has its own axes. Gaussian and KDE distributions use reference time labels, "
             "D3-style common RMS scaling of both PCs and equal class priors. KDE bandwidths are selected "
             "within each training class by leave-one-out likelihood on the experiment 18 grid. "
             "The fifth percentile of leave-one-out density per class is a heuristic threshold: "
             "a test point is uncertain only if below every class threshold. PCA is fit before the "
             "leave-one-out estimates; flags are not calibrated probabilities.",
             "", "## Materials", "", "See [summary.json](summary.json) for input paths, hashes and limitations.",
             "", "## Results", "", "The table reports unweighted means of group-level forced-choice balanced "
             "accuracy, including uncertain cells. Chance is 33.3% for PTDS's three classes and 20% for "
             "EMT's five classes. It does not imply independent replicates or causal effects.",
             "", "| Dataset | Representation | Model | Groups | Mean | Range |",
             "|---|---|---|---:|---:|---:|"]
    for (dataset, rep, model), row in summaries.iterrows():
        lines.append(f"| {dataset} | {rep} | {model} | {int(row['count'])} | "
                     f"{row['mean']:.1%} | {row['min']:.1%}–{row['max']:.1%} |")
    lines.extend(["", "[Per-group balanced scores](balanced_scores.csv) · [Per-time counts](scores.csv) · "
                  "[EMT exclusions](emt_exclusions.json).",
                  "", "Each analysis subfolder contains the matched reference and test coordinates, predictions, "
                  "per-time scores, PCA/distribution parameters and a side-by-side distribution figure. "
                  "The saved PTDS parameters do not include the imputer or scaler needed to preprocess new profiles. "
                  "Contours mark per-class low-density thresholds, not classifier decision boundaries.",
                  "", "## Limitations", "",
                  "- RNA and CellNet, or protein and CellNet, have different feature dimensions and preprocessing; "
                  "PCA variance percentages are not percentages of time information.",
                  "- PTDS condition holdouts can share drug ingredients; preprocessing before step 1 used training "
                  "data across cell lines. Missingness, machine and treatment may confound time.",
                  "- EMT RNA panels differ by line/inducer; technical batches can influence patterns. "
                  "Both directional tests reuse the same experimental batches and are not independent replications.",
                  "- Samples and cells were used in previous work. No biological causal interpretation or "
                  "individual trajectory is established."])
    (root / "report.md").write_text("\n".join(lines) + "\n")
    (root / "summary.json").write_text(json.dumps({
        **provenance, "status": "complete", "ptds_labels": PTDS_LABELS, "emt_labels": EMT_LABELS,
        "models": ["gaussian", "kde"], "kde_bandwidth_grid": distribution.BANDWIDTHS.tolist(),
        "uncertainty": "below the fifth-percentile reference leave-one-out density for every class",
        "pca": "full SVD, fit only on reference samples",
        "report": "report.md",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replot-dir", type=Path,
                        help="Regenerate figures from saved results, without rerunning the experiment")
    for name in ("work-dir", "ptds-dir", "emt-data", "emt-dir", "gtf", "release", "out-dir"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    inputs = (args.work_dir, args.ptds_dir, args.emt_data, args.emt_dir, args.gtf, args.release, args.out_dir)
    if args.replot_dir is not None:
        if any(value is not None for value in inputs):
            parser.error("--replot-dir cannot be combined with experiment input or output arguments")
        if not (args.replot_dir / "summary.json").is_file():
            parser.error("--replot-dir must be a completed experiment result directory")
        groups = sorted(args.replot_dir.glob("ptds/*/coordinates.csv"))
        groups += sorted(args.replot_dir.glob("emt/*/*/*/coordinates.csv"))
        if not groups:
            raise ValueError("No experiment 20 group coordinates found")
        for path in groups:
            replot_group(path.parent)
            print(f"Regenerated {path.parent / 'pca_distributions.png'}", flush=True)
        return
    if any(value is None for value in inputs):
        parser.error("all experiment input and output arguments are required unless --replot-dir is used")
    if args.out_dir.resolve() in {args.work_dir.resolve(), args.ptds_dir.resolve(), args.emt_data.resolve(),
                                 args.emt_dir.resolve(), args.gtf.resolve(), args.release.resolve()}:
        parser.error("output directory must differ from inputs")
    outputs = ("ptds", "emt", "scores.csv", "balanced_scores.csv", "summary.json", "report.md", "emt_exclusions.json")
    existing = [name for name in outputs if (args.out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "work_dir": str(args.work_dir), "ptds_dir": str(args.ptds_dir), "emt_data": str(args.emt_data),
        "emt_dir": str(args.emt_dir), "gtf": str(args.gtf), "release": str(args.release),
        "input_sha256": {str(path): rna_probe.file_sha256(path) for path in [
            args.work_dir / "data.npz", args.work_dir / "meta.csv", args.work_dir / "proteins.csv",
            args.ptds_dir / "embeddings.npz", args.ptds_dir / "profile_metadata.csv",
            args.ptds_dir / "protein_gene_mapping.csv", args.ptds_dir / "summary.json",
            args.emt_dir / "embeddings.npz", args.emt_dir / "sample_metadata.csv",
            args.emt_dir / "summary.json", args.gtf]},
        "emt_file_sha256": {str(path): rna_probe.file_sha256(path)
                            for path in sorted(args.emt_data.glob("GSE147405_*_TimeCourse_*.csv.gz"))},
    }
    if len(provenance["emt_file_sha256"]) != 24:
        raise ValueError("Expected 12 EMT matrices and 12 metadata files")
    scores = run_ptds(args, args.out_dir)
    scores.extend(run_emt(args, args.out_dir))
    write_summary(args.out_dir, scores, provenance)
    print(f"Completed experiment: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

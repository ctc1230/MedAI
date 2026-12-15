"""Classify Zhu time labels from D3-fitted PCA distributions."""

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


spec = importlib.util.spec_from_file_location("zhu_pca", Path(__file__).with_name("17_zhu_cellnet_pca.py"))
pca_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pca_probe)

LABELS = pca_probe.CONDITIONS
MODELS = ("gaussian", "kde")
BANDWIDTHS = np.array([0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6])
TAIL_QUANTILE = 0.05


class SingularDistributionError(ValueError):
    pass


def gaussian_fit(points):
    mean = points.mean(axis=0)
    covariance = np.cov(points, rowvar=False, ddof=1)
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0 or not np.isfinite(logdet):
        raise SingularDistributionError("Gaussian covariance must be finite and positive definite")
    return mean, covariance


def gaussian_log_density(points, mean, covariance):
    centered = points - mean
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0 or not np.isfinite(logdet):
        raise SingularDistributionError("Gaussian covariance must be finite and positive definite")
    quadratic = np.sum(centered * np.linalg.solve(covariance, centered.T).T, axis=1)
    return -np.log(2 * np.pi) - 0.5 * (logdet + quadratic)


def kde_log_density(points, reference, bandwidth, leave_one_out=False):
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("KDE bandwidth must be positive and finite")
    distances = ((points[:, None, :] - reference[None, :, :]) ** 2).sum(axis=2)
    if leave_one_out:
        if points.shape != reference.shape or not np.array_equal(points, reference) or len(points) < 2:
            raise ValueError("Leave-one-out KDE requires at least two matching reference points")
        np.fill_diagonal(distances, np.inf)
    count = len(reference) - int(leave_one_out)
    return logsumexp(-distances / (2 * bandwidth ** 2), axis=1) - np.log(count * 2 * np.pi * bandwidth ** 2)


def fit_distributions(points, labels, classes=LABELS):
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(labels):
        raise ValueError("Expected one two-dimensional point per label")
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("At least two unique time labels are required")
    if not np.isfinite(points).all() or set(labels) != set(classes):
        raise ValueError("Reference must contain finite points for exactly the requested time labels")
    result = {}
    for label in classes:
        ref = points[labels == label]
        if len(ref) < 4:
            raise ValueError("Each distribution needs at least four reference points")
        mean, covariance = gaussian_fit(ref)
        gaussian_loo = np.array([
            gaussian_log_density(ref[i:i + 1], *gaussian_fit(np.delete(ref, i, axis=0)))[0]
            for i in range(len(ref))
        ])
        scores = [kde_log_density(ref, ref, h, leave_one_out=True) for h in BANDWIDTHS]
        bandwidth = float(BANDWIDTHS[np.argmax([score.mean() for score in scores])])
        kde_loo = scores[list(BANDWIDTHS).index(bandwidth)]
        result[label] = {
            "reference": ref, "mean": mean, "covariance": covariance, "bandwidth": bandwidth,
            "gaussian_threshold": float(np.quantile(gaussian_loo, TAIL_QUANTILE)),
            "kde_threshold": float(np.quantile(kde_loo, TAIL_QUANTILE)),
        }
    return result


def predict_distributions(points, distributions, model, classes=LABELS):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite two-dimensional points")
    if model not in MODELS:
        raise ValueError(f"Unknown distribution model: {model}")
    scores = []
    thresholds = []
    for label in classes:
        fitted = distributions[label]
        if model == "gaussian":
            scores.append(gaussian_log_density(points, fitted["mean"], fitted["covariance"]))
        else:
            scores.append(kde_log_density(points, fitted["reference"], fitted["bandwidth"]))
        thresholds.append(fitted[f"{model}_threshold"])
    scores = np.column_stack(scores)
    raw = np.array(classes)[scores.argmax(axis=1)]
    uncertain = (scores < np.asarray(thresholds)).all(axis=1)
    return scores, raw, uncertain


def load_inputs(input_dir, pca_dir):
    embeddings, meta, source = pca_probe.load_embeddings(input_dir, include_d1_d2=True)
    summary = json.loads((pca_dir / "summary.json").read_text())
    if (summary.get("fit_donor") != "D3" or
            summary.get("projected_donors") is None or
            set(summary["projected_donors"]) != {"D1", "D2", "D4"}):
        raise ValueError("PCA summary must describe the D3 fit and all three projected donors")
    for name in ("embeddings.npz", "sample_metadata.csv", "summary.json"):
        if summary["input_sha256"][name] != pca_probe.sha256(input_dir / name):
            raise ValueError(f"PCA source hash mismatch: {name}")
    coordinates = pd.read_csv(pca_dir / "pca_coordinates.csv")
    required = ["cell_id", "donor", "condition", "run", "lane", "pca_role", "PC1", "PC2"]
    if not set(required).issubset(coordinates.columns) or coordinates[required].isna().any().any():
        raise ValueError("PCA coordinates lack required metadata or scores")
    if coordinates.cell_id.duplicated().any() or set(coordinates.cell_id) != set(meta.cell_id):
        raise ValueError("PCA coordinates do not match selected source cells")
    coordinates = coordinates.set_index("cell_id").loc[meta.cell_id].reset_index()
    for col in ("donor", "condition", "run", "lane"):
        if not np.array_equal(coordinates[col].to_numpy(), meta[col].to_numpy()):
            raise ValueError(f"PCA metadata mismatch: {col}")
    if not np.array_equal(coordinates.pca_role.to_numpy(), np.where(meta.donor.eq("D3"), "fit", "projected")):
        raise ValueError("PCA fit/projected roles do not match donors")
    with np.load(pca_dir / "pca_model.npz", allow_pickle=False) as data:
        mean, components = data["mean"], data["components"]
    if mean.shape != (768,) or components.shape != (2, 768):
        raise ValueError("Unexpected PCA model dimensions")
    if not np.isfinite(mean).all() or not np.isfinite(components).all():
        raise ValueError("Non-finite PCA model")
    d3 = meta.donor.eq("D3").to_numpy()
    points = coordinates[["PC1", "PC2"]].to_numpy(dtype=float)
    if not np.isfinite(points).all() or not np.allclose(mean, embeddings[d3].mean(axis=0), atol=2e-6):
        raise ValueError("PCA points or D3 mean are invalid")
    if not np.allclose((embeddings - mean) @ components.T, points, rtol=1e-5, atol=2e-6):
        raise ValueError("Saved coordinates do not match PCA projection")
    if not np.allclose(components @ components.T, np.eye(2), atol=1e-5):
        raise ValueError("PCA components are not orthonormal")
    return embeddings, meta, points, mean, components, source


def evaluate(predictions):
    records = []
    for (model, donor, label), group in predictions.groupby(["model", "donor", "condition"], sort=True):
        assigned = ~group.uncertain
        correct = group.raw_prediction.eq(group.condition)
        records.append({
            "model": model, "donor": donor, "condition": label, "n": len(group),
            "raw_correct": int(correct.sum()), "raw_accuracy": float(correct.mean()),
            "assigned": int(assigned.sum()), "uncertain": int((~assigned).sum()),
            "assigned_correct": int((correct & assigned).sum()),
            "assigned_accuracy": float(correct[assigned].mean()) if assigned.any() else None,
            "other_time_predictions": int((assigned & ~correct).sum()),
        })
    return pd.DataFrame(records)


def plot_reference(points, labels, distributions, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    padding = 0.3
    xs = np.linspace(points[:, 0].min() - padding, points[:, 0].max() + padding, 160)
    ys = np.linspace(points[:, 1].min() - padding, points[:, 1].max() + padding, 160)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    for ax, model in zip(axes, MODELS):
        scores, _, _ = predict_distributions(grid, distributions, model)
        for i, label in enumerate(LABELS):
            fitted = distributions[label]
            density = scores[:, i].reshape(xx.shape)
            threshold = fitted[f"{model}_threshold"]
            if density.min() < threshold < density.max():
                ax.contour(xx, yy, density, levels=[threshold], colors=[pca_probe.COLORS[label]])
            selected = labels == label
            ax.scatter(points[selected, 0], points[selected, 1], s=13, alpha=0.55,
                       c=pca_probe.COLORS[label], label="8 h" if label == "Stim8hr" else "48 h")
        ax.set_title(f"{model.upper()}: D3 reference")
        ax.set_xlabel("PC1")
        ax.legend()
    axes[0].set_ylabel("PC2")
    fig.suptitle("D3 distributions; contours show per-class low-density thresholds")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Experiment 15 Zhu output")
    parser.add_argument("--pca-dir", required=True, type=Path, help="Experiment 17 four-donor PCA output")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.out_dir.resolve() in (args.input_dir.resolve(), args.pca_dir.resolve()):
        parser.error("output directory must differ from input directories")
    outputs = ("predictions.csv", "scores.csv", "summary.json", "reference_model.npz", "distributions.png")
    existing = [name for name in outputs if (args.out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    embeddings, meta, points, mean, components, _ = load_inputs(args.input_dir, args.pca_dir)
    train = meta.donor.eq("D3").to_numpy()
    labels = meta.condition.to_numpy()
    distributions = fit_distributions(points[train], labels[train])
    test = ~train
    evaluated = []
    for model in MODELS:
        scores, raw, uncertain = predict_distributions(points[test], distributions, model)
        rows = meta.loc[test].copy()
        rows["PC1"], rows["PC2"] = points[test, 0], points[test, 1]
        rows["model"], rows["raw_prediction"], rows["uncertain"] = model, raw, uncertain
        rows["prediction"] = np.where(uncertain, "uncertain", raw)
        rows["log_density_8h"], rows["log_density_48h"] = scores[:, 0], scores[:, 1]
        evaluated.append(rows)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    classifier.fit(embeddings[train], labels[train])
    rows = meta.loc[test].copy()
    rows["PC1"], rows["PC2"] = points[test, 0], points[test, 1]
    rows["model"], rows["raw_prediction"], rows["uncertain"] = "logistic_768", classifier.predict(embeddings[test]), False
    rows["prediction"] = rows.raw_prediction
    evaluated.append(rows)
    predictions = pd.concat(evaluated, ignore_index=True)
    results = evaluate(predictions)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    results.to_csv(args.out_dir / "scores.csv", index=False)
    saved = {"pca_mean": mean, "pca_components": components}
    for label in LABELS:
        for key in ("reference", "mean", "covariance", "bandwidth", "gaussian_threshold", "kde_threshold"):
            saved[f"{label}_{key}"] = distributions[label][key]
    np.savez_compressed(args.out_dir / "reference_model.npz", **saved)
    plot_reference(points[train], labels[train], distributions, args.out_dir / "distributions.png")
    summary = {
        "input_dir": str(args.input_dir), "pca_dir": str(args.pca_dir),
        "input_sha256": {name: pca_probe.sha256(args.input_dir / name)
                         for name in ("embeddings.npz", "sample_metadata.csv", "summary.json")},
        "pca_sha256": {name: pca_probe.sha256(args.pca_dir / name)
                       for name in ("pca_model.npz", "pca_coordinates.csv", "summary.json")},
        "reference_donor": "D3", "evaluation_donors": ["D4", "D1", "D2"],
        "class_priors": "equal", "pca": "saved D3-only fit; unscaled embedding",
        "kde_bandwidth_candidates": BANDWIDTHS.tolist(),
        "distribution_parameters": {
            label: {"mean": distributions[label]["mean"].tolist(),
                    "covariance": distributions[label]["covariance"].tolist(),
                    "kde_bandwidth": distributions[label]["bandwidth"],
                    "gaussian_log_density_threshold": distributions[label]["gaussian_threshold"],
                    "kde_log_density_threshold": distributions[label]["kde_threshold"]}
            for label in LABELS
        },
        "threshold_method": "5th percentile of each class's D3 leave-one-out log density; "
                            "uncertain if below both class thresholds",
        "baseline": "D3-standardized 768-dimensional embedding logistic regression, C=1, max_iter=3000",
        "limitations": [
            "D3 PCA was fitted on all D3 cells before leave-one-out bandwidth/threshold estimation.",
            "Thresholds are heuristic reference-density flags, not calibrated error probabilities.",
            "D4 and other donors were used in earlier analyses; this is not a new independent dataset.",
            "Time and lane are confounded for all donors; D1/D2 time and run are also confounded.",
            "The classifier only compares 8 h and 48 h; other conditions may be assigned unless flagged.",
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(results.to_string(index=False))
    print(f"Results: {args.out_dir}")


if __name__ == "__main__":
    main()

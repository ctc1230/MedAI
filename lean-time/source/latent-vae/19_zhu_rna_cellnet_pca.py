"""Compare D3-fitted PCA on normalized Zhu RNA and frozen CellNet embeddings."""

import argparse
import importlib.util
import json
from pathlib import Path

import anndata as ad
from cellnet import CellNetImageConverter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rna_probe = load_module("rna_probe", "15_cellnet_rna_time_probe.py")
distributions = load_module("distributions", "18_zhu_pca_distributions.py")
DONORS = ("D1", "D2", "D3", "D4")
LABELS = distributions.LABELS


def load_selected_counts(data_dir, meta):
    groups = []
    genes = None
    hashes = {}
    for (donor, condition), group in meta.groupby(["donor", "condition"], sort=True):
        path = data_dir / f"{donor}_{condition}.assigned_guide.h5ad"
        data = ad.read_h5ad(path, backed="r")
        try:
            ids = data.var_names.astype(str).to_numpy()
            if len(set(ids)) != len(ids):
                raise ValueError(f"Duplicate gene IDs in {path}")
            if genes is None:
                genes = ids
            gene_order = pd.Index(ids).get_indexer(genes)
            if len(ids) != len(genes) or (gene_order < 0).any():
                raise ValueError(f"Gene sets differ in {path}")
            if not data.obs_names.is_unique:
                raise ValueError(f"Duplicate cell IDs in {path}")
            selected = data.obs_names.get_indexer(group.cell_id)
            if (selected < 0).any():
                raise ValueError(f"Selected cell IDs missing from {path}")
            obs = data.obs.iloc[selected]
            if not (obs.guide_type.eq("non-targeting") & ~obs.low_quality.astype(bool)).all():
                raise ValueError(f"Selected cells fail source quality/guide criteria in {path}")
            if not np.array_equal(obs.lane_id.astype(str).to_numpy(), group.lane.to_numpy()):
                raise ValueError(f"Selected lane metadata differs from {path}")
            order = np.argsort(selected)
            counts = sparse.csr_matrix(data.X[selected[order], :][:, gene_order], dtype=np.float32)
            counts = counts[np.argsort(order)]
            if not np.isfinite(counts.data).all() or (counts.data < 0).any():
                raise ValueError(f"Invalid counts in {path}")
            totals = np.asarray(counts.sum(axis=1)).ravel()
            if (totals <= 0).any() or not np.allclose(totals, group.library_size, rtol=0, atol=1e-3):
                raise ValueError(f"RNA library sizes differ from experiment 15 in {path}")
            if not np.array_equal(counts.getnnz(axis=1), group.n_genes.to_numpy()):
                raise ValueError(f"RNA detected-gene counts differ from experiment 15 in {path}")
            groups.append((group.index.to_numpy(), counts))
        finally:
            data.file.close()
        hashes[path.name] = rna_probe.file_sha256(path)
        print(f"Loaded {donor} {condition}: {len(group)} cells", flush=True)
    combined = sparse.vstack([counts for _, counts in groups], format="csr")
    positions = np.concatenate([indices for indices, _ in groups])
    if not np.array_equal(np.sort(positions), np.arange(len(meta))):
        raise ValueError("Selected RNA groups do not match metadata rows")
    return combined[np.argsort(positions)], genes, hashes


def fit_rna_pca(rna, train):
    train = np.asarray(train, dtype=bool)
    if rna.ndim != 2 or len(train) != len(rna) or train.sum() < 3 or (~train).sum() == 0:
        raise ValueError("PCA requires matching D3 reference and projected cells")
    if not np.isfinite(rna).all():
        raise ValueError("RNA PCA input must be finite")
    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(rna[train])
    if not np.isfinite(pca.explained_variance_ratio_).all() or pca.explained_variance_.sum() <= 0:
        raise ValueError("D3 RNA has no finite PCA variation")
    return pca, pca.transform(rna)


def fit_reference(points, labels):
    center = points.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((points - center) ** 2, axis=1))))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Reference PCA scores have no finite spread")
    return scale, distributions.fit_distributions(points / scale, labels)


def plot_comparison(meta, representations, ratios, output):
    fig, axes = plt.subplots(4, 2, figsize=(11, 15), sharex="col", sharey="col")
    for row, donor in enumerate(DONORS):
        for col, representation in enumerate(("rna", "cellnet")):
            ax = axes[row, col]
            for label in LABELS:
                mask = (meta.donor.eq(donor) & meta.condition.eq(label)).to_numpy()
                ax.scatter(representations[representation][mask, 0],
                           representations[representation][mask, 1],
                           s=15, alpha=0.6,
                           c=distributions.pca_probe.COLORS[label],
                           label="8 h" if label == "Stim8hr" else "48 h")
            ax.set_title(f"{donor}: {'D3 fit' if donor == 'D3' else 'projected'}")
            if row == 0:
                ax.legend()
            if row == 3:
                ax.set_xlabel(f"PC1 ({ratios[representation][0]:.1%} of D3 variance)")
            ax.set_ylabel(f"PC2 ({ratios[representation][1]:.1%} of D3 variance)")
    axes[0, 0].set_title("RNA PCA — D1 projected")
    axes[0, 1].set_title("CellNet PCA — D1 projected")
    fig.suptitle("RNA vs CellNet: separate D3-fitted PCA axes, same cells")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Zhu smoke_20k h5ad directory")
    parser.add_argument("--release", type=Path, required=True, help="CellNet release used for experiment 15")
    parser.add_argument("--input-dir", type=Path, required=True, help="Experiment 15 Zhu output")
    parser.add_argument("--pca-dir", type=Path, required=True, help="Experiment 17 four-donor PCA")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.resolve() in {p.resolve() for p in (args.data_dir, args.release, args.input_dir, args.pca_dir)}:
        parser.error("output must differ from input directories")
    outputs = ("pca_comparison.png", "pca_coordinates.csv", "predictions.csv", "scores.csv",
               "pca_models.npz", "distribution_models.npz", "summary.json")
    existing = [name for name in outputs if (args.out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    embeddings, meta, cellnet_points, cellnet_mean, cellnet_components, source = distributions.load_inputs(
        args.input_dir, args.pca_dir)
    rna_probe.verify_checkpoint(args.release)
    for name, digest in rna_probe.HASHES.items():
        if source["asset_sha256"].get(name) != digest:
            raise ValueError(f"CellNet asset does not match experiment 15 source summary: {name}")
    counts, genes, data_hashes = load_selected_counts(args.data_dir, meta)
    converter = CellNetImageConverter(args.release, species="Human")
    ids = converter.resolve_gene_ids(genes)
    mapped = (ids > 0) & np.array([int(i) in converter.id_to_pixel for i in ids])
    if int(mapped.sum()) != source["mapping"]["mapped_genes"]:
        raise ValueError("Mapped gene count differs from experiment 15")
    rna = rna_probe.normalized_counts(counts)[:, mapped].toarray()
    train = meta.donor.eq("D3").to_numpy()
    labels = meta.condition.to_numpy()
    pca, rna_points = fit_rna_pca(rna, train)
    pca_summary = json.loads((args.pca_dir / "summary.json").read_text())
    ratios = {"rna": pca.explained_variance_ratio_, "cellnet": pca_summary["explained_variance_ratio_d3"]}
    representations = {"rna": rna_points, "cellnet": cellnet_points}
    test = ~train
    prediction_rows, model_arrays, info = [], {}, {}
    for representation, points in representations.items():
        scale, model = fit_reference(points[train], labels[train])
        info[representation] = {"d3_pca_explained_variance_ratio": list(map(float, ratios[representation])),
                                "d3_score_rms_scale": scale, "classes": {}}
        model_arrays[f"{representation}_scale"] = scale
        for label in LABELS:
            params = model[label]
            info[representation]["classes"][label] = {
                "center_pc1_pc2": (params["mean"] * scale).tolist(),
                "covariance_pc": (params["covariance"] * scale ** 2).tolist(),
                "kde_bandwidth_scaled": params["bandwidth"],
                "gaussian_log_density_threshold_scaled": params["gaussian_threshold"],
                "kde_log_density_threshold_scaled": params["kde_threshold"],
            }
            for key, value in params.items():
                model_arrays[f"{representation}_{label}_{key}"] = value
        for method in distributions.MODELS:
            density, raw, uncertain = distributions.predict_distributions(points[test] / scale, model, method)
            rows = meta.loc[test].copy()
            rows["representation"] = representation
            rows["PC1"], rows["PC2"] = points[test, 0], points[test, 1]
            rows["model"], rows["raw_prediction"], rows["uncertain"] = method, raw, uncertain
            rows["prediction"] = np.where(uncertain, "uncertain", raw)
            rows["log_density_8h"], rows["log_density_48h"] = density[:, 0], density[:, 1]
            prediction_rows.append(rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    scores = pd.concat([
        distributions.evaluate(group).assign(representation=representation)
        for representation, group in predictions.groupby("representation")
    ], ignore_index=True)
    coords = meta.copy()
    coords["pca_role"] = np.where(train, "fit", "projected")
    for representation, points in representations.items():
        coords[f"{representation}_PC1"], coords[f"{representation}_PC2"] = points[:, 0], points[:, 1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    coords.to_csv(args.out_dir / "pca_coordinates.csv", index=False)
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    scores.to_csv(args.out_dir / "scores.csv", index=False)
    np.savez_compressed(args.out_dir / "pca_models.npz", rna_mean=pca.mean_, rna_components=pca.components_,
                        rna_genes=genes[mapped].astype(str), cellnet_mean=cellnet_mean, cellnet_components=cellnet_components)
    np.savez_compressed(args.out_dir / "distribution_models.npz", **model_arrays)
    plot_comparison(meta, representations, ratios, args.out_dir / "pca_comparison.png")
    summary = {
        "data_dir": str(args.data_dir), "input_dir": str(args.input_dir), "pca_dir": str(args.pca_dir),
        "release": str(args.release), "source_h5ad_sha256": data_hashes,
        "experiment15_sha256": {name: rna_probe.file_sha256(args.input_dir / name)
                                for name in ("embeddings.npz", "sample_metadata.csv", "summary.json")},
        "experiment17_sha256": {name: rna_probe.file_sha256(args.pca_dir / name)
                                for name in ("pca_model.npz", "pca_coordinates.csv", "summary.json")},
        "reference_donor": "D3", "test_donors": ["D4", "D1", "D2"],
        "rna_input": "All input UMI counts normalized per cell to 10000 and log1p; "
                     "then keep CellNet-mapped genes as in experiment 15",
        "mapped_genes": int(mapped.sum()), "pca": "Separate unscaled feature PCAs, fit only on D3",
        "distribution_scoring": "D3-only common RMS scaling of the two PCs, Gaussian and KDE with "
                                "equal priors and identical dimensionless bandwidth grids",
        "uncertainty": "5th percentile of each D3 class's leave-one-out log density; "
                       "uncertain when below both thresholds",
        "bandwidth_candidates": distributions.BANDWIDTHS.tolist(), "representations": info,
        "limitations": [
            "The 2D axes, units, scales and explained variances are representation-specific.",
            "D3 PCA was fitted before leave-one-out bandwidth and threshold selection.",
            "Thresholds are heuristic reference-density flags, not calibrated error probabilities.",
            "Time and lane are confounded for each donor; D1/D2 time and run are also confounded.",
            "All donors and cells were used in previous analyses; this is not a new independent dataset.",
            "RNA and CellNet use different transformations and dimensions; this cannot establish causal improvement.",
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(scores.to_string(index=False))
    print(f"Results: {args.out_dir}")


if __name__ == "__main__":
    main()

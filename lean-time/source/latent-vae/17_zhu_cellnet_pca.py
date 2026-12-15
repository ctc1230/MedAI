"""Visualize experiment 15 CellNet embeddings with PCA fitted only on D3.

Fit unscaled PCA on D3's 8 h and 48 h embeddings and project D4 onto the
same axes. Optionally add D1 and D2, whose time points use different runs.
This is descriptive: time and lane remain confounded within each donor.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


DONORS = ("D3", "D4")
ALL_DONORS = ("D3", "D4", "D1", "D2")
CONDITIONS = ("Stim8hr", "Stim48hr")
RUN = "CD4i_R2"
CELLS_PER_GROUP = 100
COLORS = {"Stim8hr": "#0072B2", "Stim48hr": "#D55E00"}
MARKERS = {"D3": "o", "D4": "^", "D1": "s", "D2": "D"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_embeddings(input_dir, include_d1_d2=False):
    summary = json.loads((input_dir / "summary.json").read_text())
    if (summary.get("dataset") != "zhu" or summary.get("model") != "CellNet"
            or summary.get("encoder_frozen") is not True
            or summary.get("checkpoint_loaded_strictly") is not True):
        raise ValueError("Source summary must record frozen, strictly loaded CellNet on Zhu")
    meta = pd.read_csv(input_dir / "sample_metadata.csv")
    required = ["cell_id", "donor", "condition", "run", "lane"]
    if not set(required).issubset(meta.columns) or meta[required].isna().any().any():
        raise ValueError("Source metadata is missing cell IDs, donor, condition, run or lane")
    if meta.cell_id.duplicated().any() or meta.cell_id.eq("").any():
        raise ValueError("Source cell IDs must be unique and nonempty")
    with np.load(input_dir / "embeddings.npz", allow_pickle=False) as data:
        embeddings, cell_ids = data["embeddings"], data["cell_ids"].astype(str)
    if embeddings.shape != (len(meta), 768) or not np.isfinite(embeddings).all():
        raise ValueError("Expected finite 768-dimensional embeddings for every metadata row")
    if not np.array_equal(cell_ids, meta.cell_id.to_numpy(dtype=str)):
        raise ValueError("Embedding cell IDs do not match metadata in order")
    donors = ALL_DONORS if include_d1_d2 else DONORS
    selected = meta.donor.isin(donors) & meta.condition.isin(CONDITIONS)
    chosen = meta.loc[selected].reset_index(drop=True)
    counts = chosen.groupby(["donor", "condition"]).size()
    for donor in donors:
        for condition in CONDITIONS:
            if counts.get((donor, condition), 0) != CELLS_PER_GROUP:
                raise ValueError(f"{donor} {condition}: expected exactly {CELLS_PER_GROUP} cells")
            expected_run = "CD4i_R1" if donor in ("D1", "D2") and condition == "Stim8hr" else RUN
            group = chosen.donor.eq(donor) & chosen.condition.eq(condition)
            if not chosen.loc[group, "run"].eq(expected_run).all():
                raise ValueError(f"{donor} {condition}: expected sequencing run {expected_run}")
    return embeddings[selected.to_numpy()], chosen, summary


def fit_pca(embeddings, meta):
    train = meta.donor.eq("D3").to_numpy()
    if not train.any() or not (~train).any():
        raise ValueError("PCA requires D3 and at least one projected donor")
    pca = PCA(n_components=2, svd_solver="full")
    pca.fit(embeddings[train])
    if not np.isfinite(pca.explained_variance_ratio_).all() or pca.explained_variance_.sum() <= 0:
        raise ValueError("D3 embeddings have no finite PCA variation")
    points = pca.transform(embeddings)
    if not np.isfinite(points).all():
        raise ValueError("PCA produced non-finite coordinates")
    return pca, points


def plot_pca(meta, points, ratios, output, donors):
    fig, ax = plt.subplots(figsize=(8, 6))
    for donor in donors:
        for condition in CONDITIONS:
            selected = (meta.donor.eq(donor) & meta.condition.eq(condition)).to_numpy()
            label = f"{donor} {'8 h' if condition == 'Stim8hr' else '48 h'}"
            ax.scatter(points[selected, 0], points[selected, 1], s=25, alpha=0.6,
                       c=COLORS[condition], marker=MARKERS[donor], label=label)
    ax.set_xlabel(f"PC1 ({ratios[0] * 100:.1f}% of D3 variance)")
    ax.set_ylabel(f"PC2 ({ratios[1] * 100:.1f}% of D3 variance)")
    ax.set_title("CellNet embeddings: D3-fitted PCA, other donors projected")
    ax.legend(title="Donor and time")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_by_donor(meta, points, ratios, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, donor in zip(axes.flat, ("D1", "D2", "D3", "D4")):
        for condition in CONDITIONS:
            selected = (meta.donor.eq(donor) & meta.condition.eq(condition)).to_numpy()
            ax.scatter(points[selected, 0], points[selected, 1], s=20, alpha=0.6,
                       c=COLORS[condition], marker=MARKERS[donor],
                       label="8 h" if condition == "Stim8hr" else "48 h")
        ax.set_title(f"{donor} ({'PCA fit' if donor == 'D3' else 'projected'})")
        ax.legend()
    fig.supxlabel(f"PC1 ({ratios[0] * 100:.1f}% of D3 variance)")
    fig.supylabel(f"PC2 ({ratios[1] * 100:.1f}% of D3 variance)")
    fig.suptitle("CellNet embeddings on the same D3-fitted PCA axes")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Experiment 15 Zhu output with embeddings, metadata and summary")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--include-d1-d2", action="store_true",
                        help="Also project D1 and D2 (8 h and 48 h use different sequencing runs)")
    args = parser.parse_args()
    if args.input_dir.resolve() == args.out_dir.resolve():
        parser.error("output must differ from the input directory")
    outputs = ("pca_coordinates.csv", "pca_model.npz", "pca.png", "summary.json")
    if args.include_d1_d2:
        outputs += ("pca_by_donor.png",)
    existing = [name for name in outputs if (args.out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    donors = ALL_DONORS if args.include_d1_d2 else DONORS
    embeddings, meta, source = load_embeddings(args.input_dir, args.include_d1_d2)
    pca, points = fit_pca(embeddings, meta)
    result = meta.copy()
    result["pca_role"] = np.where(meta.donor.eq("D3"), "fit", "projected")
    result["PC1"], result["PC2"] = points[:, 0], points[:, 1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_dir / "pca_coordinates.csv", index=False)
    np.savez_compressed(args.out_dir / "pca_model.npz", mean=pca.mean_, components=pca.components_,
                        explained_variance=pca.explained_variance_,
                        explained_variance_ratio=pca.explained_variance_ratio_)
    plot_pca(meta, points, pca.explained_variance_ratio_, args.out_dir / "pca.png", donors)
    if args.include_d1_d2:
        plot_by_donor(meta, points, pca.explained_variance_ratio_, args.out_dir / "pca_by_donor.png")
    summary = {
        "input_dir": str(args.input_dir),
        "input_sha256": {name: sha256(args.input_dir / name)
                         for name in ("embeddings.npz", "sample_metadata.csv", "summary.json")},
        "source_model": source["model"], "source_dataset": source["dataset"],
        "source_encoder_frozen": source["encoder_frozen"],
        "source_checkpoint_loaded_strictly": source["checkpoint_loaded_strictly"],
        "source_seed": source.get("seed"), "fit_donor": "D3",
        "projected_donors": [donor for donor in donors if donor != "D3"],
        "sequencing_runs": sorted(meta.run.unique().tolist()),
        "conditions": list(CONDITIONS), "cells_per_group": CELLS_PER_GROUP,
        "embedding_dimensions": embeddings.shape[1], "feature_scaling": "none; PCA centers on D3 only",
        "explained_variance_ratio_d3": pca.explained_variance_ratio_.tolist(),
        "lanes": [{"donor": donor, "condition": condition, "lanes": sorted(group.lane.unique().tolist())}
                  for (donor, condition), group in meta.groupby(["donor", "condition"])],
        "runs": [{"donor": donor, "condition": condition, "runs": sorted(group.run.unique().tolist())}
                 for (donor, condition), group in meta.groupby(["donor", "condition"])],
        "limitations": [
            "PCA was fit without time labels; its first two axes need not contain the predictive signal.",
            "Displayed variance fractions apply to the D3 fit, not specifically to time or D4.",
            "Condition and lane are confounded within donors; a visual difference is not proof of biology.",
            "For D1 and D2, condition and sequencing run are also confounded." if args.include_d1_d2
            else "D3 and D4 are both from sequencing run R2.",
            "Cells are snapshot measurements, not repeated measurements of individual-cell trajectories.",
        ],
    }
    if not args.include_d1_d2:
        summary["projected_donor"] = "D4"
        summary["sequencing_run"] = RUN
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"D3 fit: {int(meta.donor.eq('D3').sum())} cells; "
          f"projected: {len(meta) - int(meta.donor.eq('D3').sum())} cells")
    print(f"Explained variance on D3: PC1 {pca.explained_variance_ratio_[0]:.1%}, "
          f"PC2 {pca.explained_variance_ratio_[1]:.1%}")
    print(f"Results: {args.out_dir}")


if __name__ == "__main__":
    main()

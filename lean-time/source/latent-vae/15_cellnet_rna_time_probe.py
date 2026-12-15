"""Probe frozen pretrained CellNet embeddings for RNA condition labels.

Input is the existing Zhu smoke_20k subset: one h5ad per donor/condition.
Only QC-passing non-targeting controls are sampled, equally per donor/condition.
Rest is an unstimulated condition, not a confirmed 0 h sample. The original
subset is exploratory and may not be representative of the full dataset.

Main evaluation: train on D1/D2, validate on D3, test on D4. A separate
fixed-C, two-class test trains on D3 and tests on D4 and vice versa, restricted
to Stim8hr/Stim48hr (both donors' samples are from sequencing run R2).
Run-level matching does not remove all lane/condition confounding.
Optionally add a separate 70/20/10 random cell split for each donor and
condition. Those splits share sequencing lanes and are not batch holdouts.

EMT supports either leave-cell-line-out evaluation or within-line evaluation
across independent experiments; withdrawal labels remain separate. Other human
datasets can be supplied as a counts AnnData with explicit label and
independent-group metadata.
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from cellnet import CellNet, CellNetImageConverter
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DONORS = ("D1", "D2", "D3", "D4")
CONDITIONS = ("Rest", "Stim8hr", "Stim48hr")
EMT_LINES = ("A549", "DU145", "MCF7", "OVCA420")
EMT_INDUCERS = ("EGF", "TGFB1", "TNF")
EMT_TIMES = ("0d", "8h", "1d", "3d", "7d", "8h_rm", "1d_rm", "3d_rm")
EMT_EXPERIMENTS = {
    "Mix1": "experiment1", "Mix2": "experiment1",
    "Mix3a": "experiment2", "Mix3b": "experiment2",
    "Mix4a": "experiment2", "Mix4b": "experiment2",
}
HASHES = {
    "weights/cellnet.pt": "d30ee4ce69428bc9c7967ff3480d636329408e7b6924ce55cacbeede157a2e9c",
    "weights/config.json": "b43cc76daa89ad4c7313091f4e77bfbe39e200946f4305397e5a2ce01089715f",
    "assets/gene_vocab.json": "44a59603c671bf6ac8a7b8bc7e58d86c6b5785bc428993abcb467ac3650a8663",
    "assets/species_layouts.npz": "297c026fff6456249b136f1b206de439bbdb8d61f04c76c985682e5243b7dd28",
}


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_checkpoint(release):
    for relative, expected in HASHES.items():
        path = release / relative
        if file_sha256(path) != expected:
            raise ValueError(f"Wrong or incomplete pretrained asset: {path}")


def load_subset(data_dir, per_group, seed):
    rng = np.random.default_rng(seed)
    all_counts, meta, genes = [], [], None
    for donor in DONORS:
        for condition in CONDITIONS:
            path = data_dir / f"{donor}_{condition}.assigned_guide.h5ad"
            data = ad.read_h5ad(path, backed="r")
            try:
                ids = data.var_names.astype(str).to_numpy()
                if len(set(ids)) != len(ids):
                    raise ValueError(f"Duplicate gene IDs in {path}")
                if genes is None:
                    genes = ids
                index = pd.Index(ids).get_indexer(genes)
                if len(ids) != len(genes) or (index < 0).any():
                    raise ValueError(f"Gene sets differ in {path}; refusing implicit alignment")
                obs = data.obs
                valid = obs["guide_type"].eq("non-targeting") & ~obs["low_quality"].astype(bool)
                eligible = np.flatnonzero(valid.to_numpy())
                if len(eligible) < per_group:
                    raise ValueError(f"{path}: only {len(eligible)} eligible cells, need {per_group}")
                chosen = np.sort(rng.choice(eligible, per_group, replace=False))
                counts = data.X[chosen, :][:, index]
                counts = sparse.csr_matrix(counts, dtype=np.float32)
                if not np.isfinite(counts.data).all() or (counts.data < 0).any():
                    raise ValueError(f"Invalid counts in {path}")
                library = np.asarray(counts.sum(axis=1)).ravel()
                if (library <= 0).any():
                    raise ValueError(f"Zero-count cell in {path}")
                lane = obs.iloc[chosen]["lane_id"].astype(str).to_numpy()
                runs = pd.Series(lane).str.extract(r"^(CD4i_R[12])L\d+$", expand=False)
                if runs.isna().any():
                    raise ValueError(f"Unknown sequencing run in {path}")
                meta.append(pd.DataFrame({"donor": donor, "condition": condition,
                    "cell_id": obs.index[chosen].astype(str), "lane": lane,
                    "run": runs.to_numpy(), "library_size": library,
                    "n_genes": counts.getnnz(axis=1)}))
                all_counts.append(counts)
                print(f"{donor} {condition}: {per_group}/{len(eligible)} eligible", flush=True)
            finally:
                data.file.close()
    metadata = pd.concat(meta, ignore_index=True)
    if metadata.cell_id.duplicated().any():
        raise ValueError("Selected cell identifiers are not unique")
    return sparse.vstack(all_counts, format="csr"), genes, metadata


def validate_counts(counts, genes, meta):
    counts = sparse.csr_matrix(counts, dtype=np.float32)
    if counts.shape != (len(meta), len(genes)) or not counts.shape[0] or not counts.shape[1]:
        raise ValueError("Counts must have one row per selected cell and one column per gene")
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate gene identifiers")
    if meta.cell_id.duplicated().any():
        raise ValueError("Selected cell identifiers are not unique")
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Counts must be finite and nonnegative")
    library = np.asarray(counts.sum(axis=1)).ravel()
    if (library <= 0).any():
        raise ValueError("Selected cells must have positive library sizes")
    meta = meta.copy()
    meta["library_size"] = library
    meta["n_genes"] = counts.getnnz(axis=1)
    return counts, meta


def select_groups(meta, columns, per_group, rng):
    chosen = []
    for key, group in meta.groupby(columns, sort=True, observed=True):
        n = min(per_group, len(group))
        chosen.extend(rng.choice(group.index.to_numpy(), n, replace=False))
        print(f"{key}: selected {n}/{len(group)} cells", flush=True)
    return np.sort(np.asarray(chosen, dtype=int))


def gene_ids_from_gtf(symbols, gtf):
    """Map unique symbols to unique Ensembl IDs; retain others as unknown."""
    symbol_ids = {}
    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = dict(re.findall(r'(\S+)\s+"([^"]+)"', fields[8]))
            if "gene_name" in attrs and "gene_id" in attrs:
                symbol_ids.setdefault(attrs["gene_name"], set()).add(attrs["gene_id"].split(".")[0])
    if not symbol_ids:
        raise ValueError(f"No gene names and IDs found in {gtf}")
    genes = []
    for symbol in symbols:
        ids = symbol_ids.get(symbol, set())
        genes.append(next(iter(ids)) if len(ids) == 1 else f"UNMAPPED_SYMBOL__{symbol}")
    if len(set(genes)) != len(genes):
        raise ValueError("Gene mapping produces duplicate IDs; resolve the annotation before running")
    print(f"GTF mapping: {sum(not x.startswith('UNMAPPED_SYMBOL__') for x in genes)}/{len(genes)} unique symbols", flush=True)
    return np.asarray(genes)


def load_emt(data_dir, per_group, seed, gtf, within_line=False):
    if within_line and per_group < 2:
        raise ValueError("within-line evaluation requires --per-group of at least 2")
    rng = np.random.default_rng(seed)
    matrices, frames, panels = [], [], []
    for line in EMT_LINES:
        for inducer in EMT_INDUCERS:
            prefix = f"GSE147405_{line}_{inducer}_TimeCourse"
            meta = pd.read_csv(data_dir / f"{prefix}_metadata.csv.gz", index_col=0)
            for col in ("CellLine", "Treatment", "Time", "Doublet", "Mix"):
                if col not in meta or meta[col].isna().any():
                    raise ValueError(f"{prefix}: missing {col} metadata")
            if not meta.CellLine.eq(line).all() or not meta.Treatment.eq(inducer).all():
                raise ValueError(f"{prefix}: inconsistent cell line or treatment")
            meta = meta.loc[meta.Doublet.eq("Singlet")].copy()
            if set(meta.Time) != set(EMT_TIMES):
                raise ValueError(f"{prefix}: expected time labels {EMT_TIMES}, found {sorted(meta.Time.unique())}")
            meta = meta.reset_index(names="cell_id")
            if meta.cell_id.duplicated().any():
                raise ValueError(f"{prefix}: duplicate metadata cell IDs")
            if within_line:
                meta["experiment"] = meta.Mix.map(EMT_EXPERIMENTS)
                if meta.experiment.isna().any():
                    raise ValueError(f"{prefix}: unknown sequencing mix")
                chosen = []
                for experiment, cap in (("experiment1", (per_group + 1) // 2),
                                        ("experiment2", per_group // 2)):
                    subset = meta.loc[meta.experiment.eq(experiment)]
                    selected_indices = select_groups(subset.reset_index(drop=True), ["Time"], cap, rng)
                    chosen.extend(subset.index.to_numpy()[selected_indices])
                chosen = np.sort(np.asarray(chosen, dtype=int))
            else:
                chosen = select_groups(meta, ["Time"], per_group, rng)
            meta = meta.iloc[chosen].reset_index(drop=True)
            selected = set(meta.cell_id)
            path = data_dir / f"{prefix}_UMI_matrix.csv.gz"
            with gzip.open(path, "rt", newline="") as handle:
                header = next(csv.reader(handle))
            if len(set(header[1:])) != len(header) - 1 or not selected.issubset(header[1:]):
                raise ValueError(f"{prefix}: duplicate or missing matrix cell IDs")
            chunks, names = [], []
            first_column = header[0] or "Unnamed: 0"
            for chunk in pd.read_csv(path, index_col=0, usecols=lambda c: c == first_column or c in selected,
                                     chunksize=256):
                names.extend(chunk.index.astype(str))
                chunks.append(sparse.csr_matrix(chunk.loc[:, meta.cell_id].to_numpy(dtype=np.float32).T))
            if len(set(names)) != len(names):
                raise ValueError(f"{prefix}: duplicate gene symbols")
            matrices.append(sparse.hstack(chunks, format="csr"))
            panels.append(names)
            frame = pd.DataFrame({"cell_id": meta.cell_id, "group": line,
                                  "condition": meta.Time, "inducer": inducer,
                                  "run": meta.Mix, "panel": prefix})
            if within_line:
                frame["experiment"] = meta.experiment
            frames.append(frame)
    symbols = list(dict.fromkeys(symbol for panel in panels for symbol in panel))
    union_index = pd.Index(symbols)
    aligned, measured = [], {}
    for matrix, names, frame in zip(matrices, panels, frames):
        indices = union_index.get_indexer(names)
        coo = matrix.tocoo()
        aligned.append(sparse.csr_matrix((coo.data, (coo.row, indices[coo.col])),
                                         shape=(matrix.shape[0], len(symbols))))
        mask = np.zeros(len(symbols), dtype=bool)
        mask[indices] = True
        measured[frame.panel.iloc[0]] = mask
    genes = gene_ids_from_gtf(symbols, gtf)
    metadata = pd.concat(frames, ignore_index=True)
    counts, metadata = validate_counts(sparse.vstack(aligned, format="csr"), genes, metadata)
    return counts, genes, metadata, measured, np.asarray(symbols)


def load_h5ad(path, label_column, group_column, batch_column, layer, per_group, seed, gtf):
    data = ad.read_h5ad(path, backed="r")
    try:
        obs = data.obs
        columns = [label_column, group_column] + ([batch_column] if batch_column else [])
        if any(col not in obs or obs[col].isna().any() for col in columns):
            raise ValueError(f"AnnData metadata must contain non-null columns: {columns}")
        meta = pd.DataFrame({"cell_id": obs.index.astype(str), "condition": obs[label_column].astype(str).to_numpy(),
                             "group": obs[group_column].astype(str).to_numpy()})
        if batch_column:
            meta["run"] = obs[batch_column].astype(str).to_numpy()
        if (meta[["cell_id", "condition", "group"]] == "").any().any():
            raise ValueError("Cell IDs, labels and groups must not be empty")
        chosen = select_groups(meta, ["group", "condition"], per_group, np.random.default_rng(seed))
        matrix = data.X if layer == "X" else data.layers[layer]
        counts = matrix[chosen, :]
        genes = data.var_names.astype(str).to_numpy()
        if gtf:
            genes = gene_ids_from_gtf(genes, gtf)
        meta = meta.iloc[chosen].reset_index(drop=True)
        counts, meta = validate_counts(counts, genes, meta)
        return counts, genes, meta
    finally:
        data.file.close()


def normalized_counts(counts):
    totals = np.asarray(counts.sum(axis=1)).ravel()
    result = counts.multiply((10000.0 / totals)[:, None]).tocsr()
    result.data = np.log1p(result.data)
    return result


def extract_embeddings(model, converter, counts, genes, batch_size, device, meta=None, panels=None):
    parts = []
    model.eval()
    model.requires_grad_(False)
    with torch.inference_mode():
        for start in range(0, counts.shape[0], batch_size):
            measured = None
            if panels is not None:
                measured = np.stack([panels[p] for p in meta.panel.iloc[start:start + batch_size]])
            batch = converter.transform(counts[start:start + batch_size], genes,
                                        input_scale="counts", allow_unknown=True, measured=measured)
            batch = {key: value.to(device) for key, value in batch.items()}
            embedding = model(**batch).cpu().numpy()
            if embedding.ndim != 2 or not np.isfinite(embedding).all():
                raise ValueError("Invalid CellNet embeddings")
            parts.append(embedding)
            if start == 0:
                print(f"first batch: embeddings {embedding.shape}, mapping "
                      f"{converter.last_report['mapped_genes']}/{len(genes)}", flush=True)
    return np.concatenate(parts), converter.last_report


def prediction(kind, X, meta, train, test):
    if kind == "technical":
        transformers = [("numeric", StandardScaler(), ["library_size", "n_genes"])]
        if "run" in meta:
            transformers.append(("run", OneHotEncoder(handle_unknown="ignore"), ["run"]))
        prep = ColumnTransformer(transformers)
        model = make_pipeline(prep, LogisticRegression(C=1.0, max_iter=3000))
        model.fit(meta.loc[train], meta.loc[train, "condition"])
        return model.predict(meta.loc[test])
    model = make_pipeline(StandardScaler(with_mean=not sparse.issparse(X)),
                          LogisticRegression(C=1.0, max_iter=3000))
    model.fit(X[train], meta.loc[train, "condition"])
    return model.predict(X[test])


def zhu_splits(meta):
    tests = [
        ("main_validation_D3", meta.donor.isin(["D1", "D2"]), meta.donor.eq("D3"), CONDITIONS),
        ("main_test_D4", meta.donor.isin(["D1", "D2"]), meta.donor.eq("D4"), CONDITIONS),
    ]
    for source, target in [("D3", "D4"), ("D4", "D3")]:
        sel = meta.condition.isin(["Stim8hr", "Stim48hr"]) & meta.run.eq("CD4i_R2")
        tests.append((f"same_run_R2_{source}_to_{target}", sel & meta.donor.eq(source),
                      sel & meta.donor.eq(target), ("Stim8hr", "Stim48hr")))
    return tests


def zhu_same_donor_splits(meta, seed):
    rng = np.random.default_rng(seed)
    assignment = np.full(len(meta), "", dtype="<U10")
    for donor in DONORS:
        for condition in CONDITIONS:
            indices = np.flatnonzero(meta.donor.eq(donor) & meta.condition.eq(condition))
            if len(indices) < 10 or len(indices) % 10:
                raise ValueError(f"{donor} {condition}: 70/20/10 requires a multiple of 10 cells, at least 10")
            shuffled = rng.permutation(indices)
            n_train, n_val = len(indices) * 7 // 10, len(indices) * 2 // 10
            assignment[shuffled[:n_train]] = "train"
            assignment[shuffled[n_train:n_train + n_val]] = "validation"
            assignment[shuffled[n_train + n_val:]] = "test"
    if (assignment == "").any():
        raise ValueError("Unexpected donor or condition in Zhu metadata")
    tests = []
    for donor in DONORS:
        selected = meta.donor.eq(donor).to_numpy()
        train = selected & (assignment == "train")
        for split in ("validation", "test"):
            tests.append((f"same_donor_{donor}_{split}", train,
                          selected & (assignment == split), CONDITIONS))
    return tests, assignment


def grouped_splits(meta, stratify_inducer=False):
    tests = []
    strata = meta.groupby("inducer", sort=True) if stratify_inducer else [("all", meta)]
    for name, subset in strata:
        classes = tuple(sorted(subset.condition.unique()))
        if len(classes) < 2 or subset.group.nunique() < 2:
            raise ValueError(f"{name}: need at least two labels and two independent groups")
        for group in sorted(subset.group.unique()):
            eligible = meta.index.isin(subset.index)
            test = eligible & meta.group.eq(group)
            train = eligible & ~meta.group.eq(group)
            tests.append((f"{name}_holdout_{group}", train, test, classes))
    return tests


def emt_within_line_splits(meta):
    tests, coverage, excluded = [], [], []
    for (line, inducer), subset in meta.groupby(["group", "inducer"], sort=True):
        labels = {experiment: set(subset.loc[subset.experiment.eq(experiment), "condition"])
                  for experiment in ("experiment1", "experiment2")}
        classes = tuple(label for label in EMT_TIMES if all(label in values for values in labels.values()))
        missing = {experiment: [label for label in EMT_TIMES if label not in values]
                   for experiment, values in labels.items()}
        eligible_classes = len(classes) == len(EMT_TIMES)
        print(f"{line} {inducer}: {'included' if eligible_classes else 'excluded'}; missing {missing}", flush=True)
        coverage.append({"cell_line": line, "inducer": inducer, "classes": list(classes),
                         "missing_by_experiment": missing, "eligible": eligible_classes})
        eligible = meta.group.eq(line) & meta.inducer.eq(inducer) & meta.condition.isin(classes)
        for source, target in (("experiment1", "experiment2"), ("experiment2", "experiment1")):
            name = f"{inducer}_{line}_{source}_to_{target}"
            if not eligible_classes:
                excluded.append({"evaluation": name, "cell_line": line, "inducer": inducer,
                                 "train_experiment": source, "test_experiment": target,
                                 "missing_train_classes": missing[source], "missing_test_classes": missing[target]})
            else:
                tests.append((name, eligible & meta.experiment.eq(source),
                              eligible & meta.experiment.eq(target), classes))
    if not tests:
        raise ValueError("No line × inducer combinations have all eight classes in both experiments")
    return tests, coverage, excluded


def evaluate(features, meta, tests=None):
    if tests is None:
        tests = zhu_splits(meta)
    scores, predictions = [], []
    for name, train, test, classes in tests:
        train = np.asarray(train, dtype=bool)
        test = np.asarray(test, dtype=bool)
        if np.any(train & test):
            raise ValueError(f"Overlapping train/test cells in {name}")
        if set(meta.loc[train, "condition"]) != set(classes) or set(meta.loc[test, "condition"]) != set(classes):
            raise ValueError(f"Missing classes in {name}")
        for feature, X in features.items():
            pred = prediction(feature, X, meta, train, test)
            truth = meta.loc[test, "condition"].to_numpy()
            score = balanced_accuracy_score(truth, pred)
            scores.append({"evaluation": name, "features": feature, "train_n": int(train.sum()),
                           "test_n": int(test.sum()), "balanced_accuracy": float(score),
                           "chance": 1 / len(classes), "classes": list(classes),
                           "confusion_rows_true": confusion_matrix(truth, pred, labels=classes).tolist()})
            selected = meta.loc[test, [c for c in ("cell_id", "donor", "group", "inducer", "condition", "lane", "run", "experiment", "same_donor_split") if c in meta]].copy()
            selected["evaluation"], selected["features"], selected["predicted"] = name, feature, pred
            predictions.append(selected)
            print(f"{name} {feature}: balanced accuracy {score:.3f}", flush=True)
    return scores, pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("zhu", "emt", "h5ad"), default="zhu")
    parser.add_argument("--zhu-same-donor", action="store_true",
                        help="Also evaluate separate 70/20/10 cell splits within each Zhu donor")
    parser.add_argument("--emt-evaluation", choices=("cross-line", "within-line"), default="cross-line")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gene-gtf", type=Path, help="GTF for gene-symbol to Ensembl mapping; required for EMT")
    parser.add_argument("--label-column", help="AnnData observation column containing class labels")
    parser.add_argument("--group-column", help="AnnData observation column containing independent groups")
    parser.add_argument("--batch-column", help="Optional AnnData observation column for technical baseline")
    parser.add_argument("--counts-layer", default="X", help="AnnData counts layer or X (default)")
    parser.add_argument("--per-group", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.per_group < 2 or args.batch_size < 1:
        parser.error("--per-group must be at least 2 and --batch-size must be positive")
    if args.out_dir.resolve() in (args.data_dir.resolve(), args.release.resolve()):
        parser.error("output must differ from the input directories")
    if args.dataset == "emt" and not args.gene_gtf:
        parser.error("--dataset emt requires --gene-gtf")
    if args.dataset == "h5ad" and (not args.label_column or not args.group_column):
        parser.error("--dataset h5ad requires --label-column and --group-column")
    if args.dataset != "emt" and args.emt_evaluation != "cross-line":
        parser.error("--emt-evaluation within-line requires --dataset emt")
    if args.zhu_same_donor and args.dataset != "zhu":
        parser.error("--zhu-same-donor requires --dataset zhu")
    if args.zhu_same_donor and (args.per_group < 10 or args.per_group % 10):
        parser.error("--zhu-same-donor requires --per-group to be a multiple of 10, at least 10")
    verify_checkpoint(args.release)
    panels = None
    symbols = None
    coverage = None
    excluded = None
    if args.dataset == "zhu":
        counts, genes, meta = load_subset(args.data_dir, args.per_group, args.seed)
        tests = zhu_splits(meta)
        if args.zhu_same_donor:
            same_tests, meta["same_donor_split"] = zhu_same_donor_splits(meta, args.seed)
            tests.extend(same_tests)
    elif args.dataset == "emt":
        within_line = args.emt_evaluation == "within-line"
        counts, genes, meta, panels, symbols = load_emt(args.data_dir, args.per_group, args.seed, args.gene_gtf,
                                                        within_line=within_line)
        if within_line:
            tests, coverage, excluded = emt_within_line_splits(meta)
        else:
            tests = grouped_splits(meta, stratify_inducer=True)
    else:
        counts, genes, meta = load_h5ad(args.data_dir, args.label_column, args.group_column,
                                       args.batch_column, args.counts_layer, args.per_group, args.seed, args.gene_gtf)
        tests = grouped_splits(meta)
    for name, train, test, classes in tests:
        if set(meta.loc[train, "condition"]) != set(classes) or set(meta.loc[test, "condition"]) != set(classes):
            raise ValueError(f"Missing classes in {name}; check group and label coverage")
    converter = CellNetImageConverter(args.release, species="Human")
    model = CellNet.from_pretrained(args.release, device=args.device)
    emb, mapping = extract_embeddings(model, converter, counts, genes, args.batch_size, args.device, meta, panels)
    ids = converter.resolve_gene_ids(genes)
    mapped = (ids > 0) & np.array([int(i) in converter.id_to_pixel for i in ids])
    raw = normalized_counts(counts)[:, mapped]
    scores, preds = evaluate({"cellnet": emb, "rna": raw, "technical": None}, meta, tests)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "embeddings.npz", embeddings=emb,
                        cell_ids=meta.cell_id.to_numpy(dtype=str))
    if panels is not None:
        np.savez_compressed(args.out_dir / "gene_panels.npz", genes=genes, symbols=symbols,
                            panels=np.asarray(list(panels)), measured=np.stack(list(panels.values())))
    meta.to_csv(args.out_dir / "sample_metadata.csv", index=False)
    preds.to_csv(args.out_dir / "predictions.csv", index=False)
    pd.DataFrame([{**row, "classes": json.dumps(row["classes"]),
                   "confusion_rows_true": json.dumps(row["confusion_rows_true"])}
                  for row in scores]).to_csv(args.out_dir / "scores.csv", index=False)
    summary = {"model": "CellNet", "dataset": args.dataset, "release": str(args.release), "asset_sha256": HASHES,
               "checkpoint_loaded_strictly": True, "encoder_frozen": True, "seed": args.seed,
               "per_group_cap": args.per_group, "n_genes": len(genes),
               "gene_gtf": str(args.gene_gtf) if args.gene_gtf else None,
               "gene_gtf_sha256": file_sha256(args.gene_gtf) if args.gene_gtf else None,
               "mapping": mapping, "input": str(args.data_dir), "scores": scores}
    if args.dataset == "zhu":
        summary["per_donor_condition"] = args.per_group
        summary["lanes_by_donor_condition"] = [
                   {"donor": donor, "condition": condition, "lanes": sorted(group.lane.unique().tolist())}
                   for (donor, condition), group in meta.groupby(["donor", "condition"])
               ]
        summary["limitations"] = ["Rest is unstimulated, not a confirmed 0 h.",
                   "The smoke subset may not represent the full dataset; pretraining overlap is unknown.",
                   "D1/D2 48 h is confounded with sequencing run; R2 analysis cannot rule out lane effects.",
                   "Inspect lanes_by_donor_condition: distinct condition-specific lanes confound the outcome.",
                   "A time/condition prediction is not proof of intrinsic dynamics or individual trajectories."]
        if args.zhu_same_donor:
            summary["same_donor_split"] = {
                "seed": args.seed, "strategy": "random cells within each donor and condition",
                "fractions": {"train": 0.7, "validation": 0.2, "test": 0.1},
                "counts": meta.groupby(["donor", "condition", "same_donor_split"]).size().reset_index(name="cells").to_dict("records"),
            }
            summary["limitations"].append("Same-donor splits share experimental samples and sequencing lanes; cells are not independent biological replicates.")
    else:
        if args.dataset == "h5ad":
            summary["input_columns"] = {"label": args.label_column, "group": args.group_column,
                                        "batch": args.batch_column, "counts_layer": args.counts_layer}
        group_cols = (["inducer"] if args.dataset == "emt" else []) + ["group", "condition"]
        if coverage is not None:
            group_cols.append("experiment")
            summary["evaluation_coverage"] = coverage
            summary["excluded_evaluations"] = excluded
        if args.dataset == "emt":
            summary["emt_evaluation"] = args.emt_evaluation
        summary["group_label_counts"] = meta.groupby(group_cols).size().reset_index(name="cells").to_dict("records")
        summary["limitations"] = [
            "Time/condition prediction does not prove biological state change or individual trajectories.",
            "Cells from the same sample or sequencing batch are not independent biological replicates.",
            "Inspect condition-by-batch confounding and possible pretraining overlap.",
        ]
        if args.dataset == "emt":
            summary["limitations"].append("Withdrawal labels represent a different treatment history, not elapsed time alone.")
            summary["limitations"].append("RNA baseline represents absent panel genes as zeros; panel differences may be predictive.")
            if coverage is not None:
                summary["limitations"].append("Combinations missing any of the eight classes in either experiment are excluded.")
                summary["limitations"].append("The two splits reverse the same two independent experiments, not independent replications.")
                summary["limitations"].append("Unseen test mixes are ignored by the technical encoder; it cannot rule out batch confounding.")
        if "run" not in meta:
            summary["limitations"].append("Technical baseline excludes batch because no batch column was supplied.")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Results: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

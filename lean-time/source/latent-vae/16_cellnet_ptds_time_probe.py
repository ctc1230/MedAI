"""Explore frozen CellNet on PTDS protein profiles, not RNA or single cells.

Use step-1 replicate-averaged PTDS profiles and the existing condition split.
Within each cell line, predict 6/24/48 h for held-out treatment conditions.
Protein gene symbols are mapped to the human CellNet gene layout through a
GTF; ambiguous, duplicated, and unmapped genes are excluded and reported.

For CellNet, undo step-1 protein z-scoring, exponentiate the centered log2
intensities, normalize each profile to 10,000 over all observed proteins, and
apply log1p. These protein-derived values are NOT RNA counts. Centering is a
profile-wide shift, which cancels in this relative-intensity normalization.
Missing mapped proteins are passed as unmeasured, not as measured zeroes.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cellnet import CellNet, CellNetImageConverter
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TIMES = (6, 24, 48)
SPLITS = ("train", "val", "test")

spec = importlib.util.spec_from_file_location(
    "cellnet_rna_probe", Path(__file__).with_name("15_cellnet_rna_time_probe.py"))
rna_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rna_probe)


def load_profiles(work, cell_lines=None):
    proteins = pd.read_csv(work / "proteins.csv", keep_default_na=False)
    meta = pd.read_csv(work / "meta.csv", keep_default_na=False)
    with np.load(work / "data.npz", allow_pickle=False) as data:
        x, mask, split = data["X"], data["mask"], data["split"].astype(str)
    required = {"cell_line", "condition", "treatment", "machine", "time_h", "split", "dataset"}
    if not required.issubset(meta.columns) or not {"protein", "mean_log2", "sd_log2"}.issubset(proteins.columns):
        raise ValueError("Step-1 metadata or protein table is missing required columns")
    if x.ndim != 2 or mask.shape != x.shape or x.shape != (len(meta), len(proteins)):
        raise ValueError("Step-1 profile, mask, metadata and protein dimensions do not match")
    if not np.array_equal(split, meta["split"].astype(str).to_numpy()):
        raise ValueError("Step-1 profile splits do not match metadata")
    if proteins.protein.duplicated().any():
        raise ValueError("Step-1 protein identifiers must be unique")
    mean = pd.to_numeric(proteins.mean_log2, errors="raise").to_numpy()
    sd = pd.to_numeric(proteins.sd_log2, errors="raise").to_numpy()
    if not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Step-1 protein scaling parameters must be finite with positive SD")
    mask = mask.astype(bool)
    if not np.isfinite(x[mask]).all():
        raise ValueError("Measured step-1 protein values must be finite")
    meta["time_h"] = pd.to_numeric(meta.time_h, errors="raise")
    selected = (meta.dataset.eq("PTDS") & meta.time_h.isin(TIMES)
                & ~meta.treatment.str.startswith("untreated") & meta.treatment.ne("DMSO"))
    if cell_lines:
        missing = set(cell_lines) - set(meta.loc[selected, "cell_line"])
        if missing:
            raise ValueError(f"Unknown or unavailable cell lines: {sorted(missing)}")
        selected &= meta.cell_line.isin(cell_lines)
    rows = np.flatnonzero(selected.to_numpy())
    if not len(rows):
        raise ValueError("No matching drug-treated PTDS profiles")
    chosen = meta.iloc[rows].copy().reset_index(drop=True)
    if not chosen["split"].isin(SPLITS).all():
        raise ValueError("Selected PTDS profiles contain an unknown split")
    if chosen[["cell_line", "condition", "treatment", "machine"]].eq("").any().any():
        raise ValueError("Selected PTDS profiles have empty grouping or instrument metadata")
    chosen.insert(0, "profile_row", rows)
    return x[rows], mask[rows], proteins, chosen


def map_proteins(proteins, gtf, converter):
    keys = proteins.protein.astype(str)
    parts = keys.str.split("_", n=1, expand=True)
    if parts.shape[1] != 2 or parts.isna().any().any() or (parts == "").any().any():
        raise ValueError("Protein identifiers must use the UNIPROT_GENE format")
    symbols = parts[1]
    unique = symbols.drop_duplicates().to_numpy()
    ids = rna_probe.gene_ids_from_gtf(unique, gtf)
    gene_of = dict(zip(unique, ids))
    mapping = pd.DataFrame({"protein": keys, "uniprot": parts[0], "gene_symbol": symbols,
                            "ensembl": symbols.map(gene_of)})
    mapping["status"] = "mapped"
    unknown = mapping.ensembl.str.startswith("UNMAPPED_SYMBOL__")
    mapping.loc[unknown, "status"] = "unmapped_or_ambiguous_symbol"
    mapping.loc[unknown, "ensembl"] = ""
    duplicates = mapping.ensembl.ne("") & mapping.ensembl.duplicated(keep=False)
    mapping.loc[duplicates, "status"] = "duplicate_gene"
    resolved = converter.resolve_gene_ids(mapping.ensembl.to_numpy())
    in_layout = (resolved > 0) & np.asarray([int(gene) in converter.id_to_pixel for gene in resolved])
    mapping.loc[mapping.status.eq("mapped") & ~in_layout, "status"] = "not_in_cellnet_layout"
    if not mapping.status.eq("mapped").any():
        raise ValueError("No unambiguous PTDS proteins map to the CellNet layout")
    return mapping


def relative_log_intensities(x, mask, proteins):
    """Normalize each profile over all observed proteins before gene mapping."""
    centered_log2 = x * proteins.sd_log2.to_numpy() + proteins.mean_log2.to_numpy()
    values = np.where(mask, centered_log2, -np.inf)
    maximum = values.max(axis=1, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ValueError("A profile has no measured proteins")
    relative = np.where(mask, np.exp2(values - maximum), 0.0)
    total = relative.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Invalid relative protein intensity totals")
    return np.log1p(relative / total * 10000.0).astype(np.float32)


def extract_embeddings(model, converter, values, measured, genes, batch_size, device):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    model.eval()
    model.requires_grad_(False)
    result = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = converter.transform(values[start:start + batch_size], genes,
                                        input_scale="log1p", measured=measured[start:start + batch_size])
            output = model(**{key: value.to(device) for key, value in batch.items()}).cpu().numpy()
            if output.ndim != 2 or not np.isfinite(output).all():
                raise ValueError("Invalid CellNet embeddings")
            result.append(output)
    return np.concatenate(result)


def split_by_line(meta):
    for line, subset in meta.groupby("cell_line", sort=True):
        masks = {split: (meta.cell_line.eq(line) & meta.split.eq(split)).to_numpy() for split in SPLITS}
        conditions = {split: set(meta.loc[mask, "condition"]) for split, mask in masks.items()}
        for i, first in enumerate(SPLITS):
            for second in SPLITS[i + 1:]:
                if conditions[first] & conditions[second]:
                    raise ValueError(f"{line}: treatment conditions overlap {first}/{second}")
        for split, mask in masks.items():
            if set(meta.loc[mask, "time_h"]) != set(TIMES):
                raise ValueError(f"{line} {split}: missing one or more time classes")
        yield line, masks


def protein_features(values, mask, train):
    keep = mask[train].any(axis=0)
    if not keep.any():
        raise ValueError("No protein features observed in training profiles")
    missing_as_nan = np.where(mask[:, keep], values[:, keep], np.nan)
    imputer = SimpleImputer(strategy="mean").fit(missing_as_nan[train])
    filled = imputer.transform(missing_as_nan)
    return np.concatenate([filled, mask[:, keep].astype(np.float32)], axis=1)


def evaluate(meta, embeddings, mapped_values, mapped_mask, all_values, all_mask):
    scores, predictions = [], []
    for line, masks in split_by_line(meta):
        line_mask = meta.cell_line.eq(line).to_numpy()
        line_meta = meta.loc[line_mask].reset_index(drop=True)
        train = masks["train"][line_mask]
        mapped = protein_features(mapped_values[line_mask], mapped_mask[line_mask], train)
        all_proteins = protein_features(all_values[line_mask], all_mask[line_mask], train)
        n_components = min(10, int(train.sum()) - 1, mapped.shape[1])
        if n_components < 1:
            raise ValueError(f"{line}: insufficient training profiles for PCA")
        pca_scaler = StandardScaler().fit(mapped[train])
        scaled = pca_scaler.transform(mapped)
        pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0).fit(scaled[train])
        features = {"cellnet": embeddings[line_mask], "mapped_proteins": mapped, "all_proteins": all_proteins,
                    "pca_mapped": pca.transform(scaled)}
        technical = line_meta.assign(proteins_observed=all_mask[line_mask].sum(axis=1))
        for name, values in list(features.items()) + [("technical", None)]:
            if name == "technical":
                prep = ColumnTransformer([
                    ("machine", OneHotEncoder(handle_unknown="ignore"), ["machine"]),
                    ("coverage", StandardScaler(), ["proteins_observed"]),
                ])
                model = make_pipeline(prep, LogisticRegression(C=1.0, max_iter=3000))
                model.fit(technical.loc[train], line_meta.loc[train, "time_h"])
            else:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
                model.fit(values[train], line_meta.loc[train, "time_h"])
            for split in ("val", "test"):
                test = masks[split][line_mask]
                y = line_meta.loc[test, "time_h"].to_numpy()
                predicted = model.predict(technical.loc[test] if name == "technical" else values[test])
                score = {"cell_line": line, "split": split, "features": name,
                         "train_n": int(train.sum()), "test_n": int(test.sum()),
                         "accuracy": float(accuracy_score(y, predicted)),
                         "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
                         "chance": 1 / len(TIMES),
                         "confusion_rows_true": confusion_matrix(y, predicted, labels=TIMES).tolist()}
                scores.append(score)
                selected = line_meta.loc[test].copy()
                selected["features"], selected["predicted_time_h"] = name, predicted
                predictions.append(selected)
                print(f"{line} {split} {name}: balanced accuracy {score['balanced_accuracy']:.3f}", flush=True)
    return scores, pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Step-1 data.npz, meta.csv, proteins.csv")
    parser.add_argument("--release", type=Path, required=True, help="Pretrained CellNet release")
    parser.add_argument("--gene-gtf", type=Path, required=True, help="Human gene annotation GTF")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cell-line", action="append", help="Limit to a cell line; repeatable")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.out_dir.resolve() in (args.work_dir.resolve(), args.release.resolve()):
        parser.error("output must differ from the input directories")
    rna_probe.verify_checkpoint(args.release)
    x, mask, proteins, meta = load_profiles(args.work_dir, args.cell_line)
    list(split_by_line(meta))
    converter = CellNetImageConverter(args.release, species="Human")
    mapping = map_proteins(proteins, args.gene_gtf, converter)
    included = mapping.status.eq("mapped").to_numpy()
    values = relative_log_intensities(x, mask, proteins)
    mapped_values, mapped_mask = values[:, included], mask[:, included]
    if (~mapped_mask.any(axis=1)).any():
        raise ValueError("At least one selected profile has no observed mapped proteins")
    genes = mapping.loc[included, "ensembl"].to_numpy()
    model = CellNet.from_pretrained(args.release, device=args.device)
    embeddings = extract_embeddings(model, converter, mapped_values, mapped_mask, genes,
                                    args.batch_size, args.device)
    scores, predictions = evaluate(meta, embeddings, np.minimum(mapped_values, 6), mapped_mask,
                                   x, mask)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(args.out_dir / "protein_gene_mapping.csv", index=False)
    meta.to_csv(args.out_dir / "profile_metadata.csv", index=False)
    predictions.to_csv(args.out_dir / "predictions.csv", index=False)
    pd.DataFrame([{**row, "confusion_rows_true": json.dumps(row["confusion_rows_true"])}
                  for row in scores]).to_csv(args.out_dir / "scores.csv", index=False)
    np.savez_compressed(args.out_dir / "embeddings.npz", embeddings=embeddings,
                        profile_rows=meta.profile_row.to_numpy())
    summary = {
        "dataset": "PTDS", "input": str(args.work_dir), "release": str(args.release),
        "asset_sha256": rna_probe.HASHES, "checkpoint_loaded_strictly": True, "encoder_frozen": True,
        "gene_gtf": str(args.gene_gtf), "gene_gtf_sha256": rna_probe.file_sha256(args.gene_gtf),
        "mapping_status_counts": mapping.status.value_counts().to_dict(), "n_profiles": len(meta),
        "times_h": list(TIMES), "classes": "drug-treated, replicate-averaged PTDS profiles",
        "input_scale": "protein relative intensity, normalized over all measured proteins, log1p; not RNA counts",
        "split": "within cell line, existing condition-level train/validation/test",
        "scores": scores,
        "limitations": [
            "CellNet was pretrained on RNA; protein-derived inputs are out of distribution.",
            "Exact source gene symbols are matched to GTF names; UniProt-to-gene relationships are not independently validated.",
            "Test conditions are held out, not necessarily every drug ingredient or experimental batch.",
            "PTDS profiles are replicate averages; results do not describe individual cells.",
            "Step-1 protein filtering and centering were fit on all PTDS training lines, not each line separately.",
            "Sample handling and missingness may confound time; classification does not establish a trajectory.",
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Results: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

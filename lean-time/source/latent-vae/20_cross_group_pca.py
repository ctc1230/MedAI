"""Extend experiment 20 with pooled cross-line and cross-inducer PCA tests."""

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


spec = importlib.util.spec_from_file_location("experiment20", Path(__file__).with_name("20_ptds_emt_pca.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def fold_plan(meta, fixed_col, holdout_col, label_col, classes):
    """Pool other complete groups, excluding groups without required labels."""
    plans, exclusions = [], []
    for fixed, subset in meta.groupby(fixed_col, sort=True):
        complete = []
        for group, part in subset.groupby(holdout_col, sort=True):
            missing = [label for label in classes if not part[label_col].eq(label).any()]
            if missing:
                exclusions.append({"fixed": str(fixed), "holdout": str(group),
                                   "reason": "missing target or source labels", "labels": missing})
            else:
                complete.append(group)
        usable = subset[subset[holdout_col].isin(complete)]
        for target in complete:
            train = usable[usable[holdout_col] != target]
            counts = {label: int(train[label_col].eq(label).sum()) for label in classes}
            if min(counts.values()) < 4:
                exclusions.append({"fixed": str(fixed), "holdout": str(target),
                                   "reason": "fewer than four reference profiles per class",
                                   "reference_counts": counts})
                continue
            test = usable[usable[holdout_col] == target]
            plans.append({"fixed": str(fixed), "holdout": str(target),
                          "reference_groups": sorted(train[holdout_col].unique().tolist()),
                          "train_indices": train.index.to_numpy(), "test_indices": test.index.to_numpy()})
    return plans, exclusions


def fold_directory(root, suite, fixed, holdout):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{fixed}__{holdout}")[:65]
    digest = hashlib.sha256(json.dumps([suite, fixed, holdout]).encode()).hexdigest()[:12]
    return root / suite / f"{safe}_{digest}"


def run_fold(root, suite, plan, meta, embeddings, direct, classes, mask=None):
    indices = np.concatenate((plan["train_indices"], plan["test_indices"]))
    group = meta.loc[indices].copy().reset_index(drop=True)
    train = np.arange(len(indices)) < len(plan["train_indices"])
    if mask is not None:
        raw = base.protein_probe.protein_features(direct[indices], mask[indices], train)
        direct_features = base.protein_probe.StandardScaler().fit(raw[train]).transform(raw)
        direct_name = "protein"
    else:
        direct_features = direct[indices].toarray()
        direct_name = "rna"
    features = {direct_name: direct_features, "cellnet": embeddings[indices]}
    analysis = f"{suite}: {plan['fixed']} -> {plan['holdout']}"
    out = fold_directory(root, suite, plan["fixed"], plan["holdout"])
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    records, params = base.run_group(suite, analysis, group, features, train, classes, out)
    base.save_group(out, records, params, classes)
    return records, {
        "suite": suite, "fixed": plan["fixed"], "holdout": plan["holdout"],
        "reference_groups": plan["reference_groups"], "reference_n": int(train.sum()),
        "test_n": int((~train).sum()), "directory": str(out.relative_to(root)),
    }


def summarize(root, records, folds, exclusions, provenance):
    scores = pd.DataFrame(records)
    scores.to_csv(root / "scores.csv", index=False)
    grouped = scores.groupby(["dataset", "analysis", "representation", "model"], sort=True)
    summary = pd.concat([
        grouped.forced_recall.mean().rename("forced_balanced_accuracy"),
        grouped.test_n.sum().rename("test_n"),
        grouped.uncertain.sum().rename("uncertain"),
    ], axis=1).reset_index()
    summary.to_csv(root / "balanced_scores.csv", index=False)
    pd.DataFrame(folds).to_csv(root / "folds.csv", index=False)
    (root / "exclusions.json").write_text(json.dumps(exclusions, indent=2) + "\n")
    means = summary.groupby(["dataset", "representation", "model"]).forced_balanced_accuracy.agg(
        ["mean", "min", "max", "count"])
    lines = [
        "# Experiment 20 extension: cross-line and cross-inducer PCA",
        "", "## Target", "",
        "Compare direct-input and CellNet PCA time distributions when the target is a held-out "
        "cell line or inducer.",
        "", "## Methodology", "",
        "- PTDS: same exact treatment and dose, held-out cell line; reference pools other lines "
        "that have all three labels. Profiles are replicate averages; treatments may be combinations.",
        "- EMT same inducer: hold out a cell line and pool the other lines for that inducer.",
        "- EMT same cell line: hold out an inducer and pool other inducers for that line.",
        "", "PTDS labels are 6, 24 and 48 h; EMT labels are 0d, 8h, 1d, 3d and 7d. "
        "A target or reference group lacking any label is excluded; a fold also requires at least "
        "four reference profiles or cells per label. Exclusions are listed in exclusions.json.",
        "", "PCA and distribution models are separately fit on reference data for each fold and representation. "
        "The experiment 20 full-SVD PCA, Gaussian/KDE classifiers, common RMS scaling and heuristic "
        "low-density rule are reused. The forced-choice score includes uncertain predictions.",
        "", "## Materials", "", "Frozen embeddings and direct-input preprocessing are reused from "
        "experiments 15/16; source hashes are in summary.json.",
        "", "## Results", "",
        "Unweighted averages across folds, with overlapping reference groups; these folds are "
        "not independent replications. PTDS chance is 33.3%, EMT chance is 20%.",
        "", "| Test | Representation | Model | Folds | Mean | Range |",
        "|---|---|---|---:|---:|---:|",
    ]
    for (suite, representation, model), row in means.iterrows():
        lines.append(f"| {suite} | {representation} | {model} | {int(row['count'])} | "
                     f"{row['mean']:.1%} | {row['min']:.1%}–{row['max']:.1%} |")
    lines.extend([
        "", "[Fold index](folds.csv) · [Balanced scores](balanced_scores.csv) · "
        "[Per-time counts](scores.csv) · [Exclusions](exclusions.json).",
        "The fold index maps each treatment/inducer and held-out group to its figure, "
        "coordinates, model parameters and predictions.",
        "", "## Limitations", "",
        "- PTDS step-1 feature selection and preprocessing were fitted across multiple training "
        "lines, potentially including the target line. Reused CellNet embeddings therefore do not "
        "provide a strictly preprocessing-independent cell-line holdout.",
        "- Protein profiles are replicate averages; the RNA-pretrained CellNet is used on "
        "out-of-distribution protein inputs. Some folds have very few reference or test profiles.",
        "- EMT mixes both batches in each group; different sequencing panels, batch, inducer, "
        "cell line and missingness may confound time. Directions and folds reuse cells and are not "
        "independent experimental replications.",
        "- Different representations have different preprocessing and PC axes. Scores do not "
        "establish a biological trajectory or isolate the causal contribution of CellNet.",
    ])
    (root / "report.md").write_text("\n".join(lines) + "\n")
    (root / "summary.json").write_text(json.dumps({
        **provenance, "status": "complete", "fold_count": len(folds),
        "exclusion_count": len(exclusions), "pca": "full SVD; fitted on reference samples only",
        "classification": "Gaussian and KDE, equal priors, forced choice and heuristic uncertainty",
        "ptds_preprocessing": "saved step-1 and CellNet embeddings; not strictly held-out-line independent",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "ptds-dir", "emt-data", "emt-dir", "gtf", "release", "out-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.resolve() in {args.work_dir.resolve(), args.ptds_dir.resolve(), args.emt_data.resolve(),
                                 args.emt_dir.resolve(), args.gtf.resolve(), args.release.resolve()}:
        parser.error("output must differ from inputs")
    outputs = ("ptds_same_treatment", "emt_same_inducer", "emt_same_line", "scores.csv",
               "balanced_scores.csv", "folds.csv", "exclusions.json", "report.md", "summary.json")
    existing = [name for name in outputs if (args.out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.work_dir / "data.npz", args.work_dir / "meta.csv", args.work_dir / "proteins.csv",
             args.ptds_dir / "embeddings.npz", args.ptds_dir / "profile_metadata.csv",
             args.ptds_dir / "protein_gene_mapping.csv", args.ptds_dir / "summary.json",
             args.emt_dir / "embeddings.npz", args.emt_dir / "sample_metadata.csv",
             args.emt_dir / "summary.json", args.gtf]
    emt_files = sorted(args.emt_data.glob("GSE147405_*_TimeCourse_*.csv.gz"))
    if len(emt_files) != 24:
        raise ValueError("Expected 12 EMT matrices and 12 metadata files")
    provenance = {
        "input_sha256": {str(path): base.rna_probe.file_sha256(path) for path in paths},
        "emt_file_sha256": {str(path): base.rna_probe.file_sha256(path) for path in emt_files},
    }
    all_records, all_folds, all_exclusions = [], [], []
    emt_meta, emt_embeddings, rna = base.load_emt_inputs(args)
    emt_meta = emt_meta.loc[emt_meta.condition.isin(base.EMT_LABELS)].copy()
    emt_meta["time_label"] = emt_meta.condition
    for suite, fixed, holdout in (
            ("emt_same_inducer", "inducer", "group"), ("emt_same_line", "group", "inducer")):
        plans, exclusions = fold_plan(emt_meta, fixed, holdout, "time_label", base.EMT_LABELS)
        all_exclusions.extend({"suite": suite, **entry} for entry in exclusions)
        if not plans:
            raise ValueError(f"No valid folds for {suite}")
        for plan in plans:
            records, fold = run_fold(args.out_dir, suite, plan, emt_meta, emt_embeddings, rna, base.EMT_LABELS)
            all_records.extend(records)
            all_folds.append(fold)
            print(f"Completed {suite}: {plan['fixed']} -> {plan['holdout']}", flush=True)
    del emt_meta, emt_embeddings, rna
    meta, embeddings, values, mask = base.load_ptds_inputs(args)
    meta["time_label"] = meta.time_h.astype(int).astype(str)
    plans, exclusions = fold_plan(meta, "treatment", "cell_line", "time_label", base.PTDS_LABELS)
    all_exclusions.extend({"suite": "ptds_same_treatment", **entry} for entry in exclusions)
    if not plans:
        raise ValueError("No valid PTDS same-treatment folds")
    for index, plan in enumerate(plans, 1):
        try:
            records, fold = run_fold(args.out_dir, "ptds_same_treatment", plan, meta, embeddings,
                                     values, base.PTDS_LABELS, mask=mask)
        except base.distribution.SingularDistributionError as exc:
            all_exclusions.append({"suite": "ptds_same_treatment", "fixed": plan["fixed"],
                                   "holdout": plan["holdout"], "reason": str(exc)})
            print(f"Excluded PTDS {plan['fixed']} -> {plan['holdout']}: {exc}", flush=True)
            continue
        all_records.extend(records)
        all_folds.append(fold)
        if index % 20 == 0 or index == len(plans):
            print(f"Completed PTDS folds {index}/{len(plans)}", flush=True)
    summarize(args.out_dir, all_records, all_folds, all_exclusions, provenance)
    print(f"Completed cross-group experiment: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

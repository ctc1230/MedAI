# Experiment 21: Time information across PCs

## Target

Test whether time-label-associated information is present outside the first
two principal components in Zhu, PTDS and EMT.

## Methodology

Reuse experiment 19's D3-to-D4 Zhu split, with D1 and D2 as exploratory
test donors, and experiment 20's PTDS and EMT splits and five EMT labels.
Fit separate reference-only PCA models for direct inputs and frozen
CellNet embeddings. Evaluate fixed-C logistic regression with training-only
standardization on each PC individually, the first 2, 5, 10, 20 and 50
PCs when available, and the full representation. The script records
per-time recall and balanced accuracy, PC1–2, PC3–4 and PC5–6 plots,
and descriptive reference-only associations with available metadata.

The number of PCs is limited by training data and numerical rank.
Selecting an apparently best PC based on test scores is exploratory.
Metadata associations are unadjusted eta-squared, not significance tests;
high-cardinality categories can inflate them.

## Usage and results

Run [21_other_pcs.py](../../source/latent-vae/21_other_pcs.py) with
`--work-dir`, `--ptds-dir`, `--emt-data`, `--emt-dir`, `--gtf`, `--release`,
`--zhu-data`, `--zhu-dir`, `--zhu-pca-dir` and a fresh `--out-dir`.
For example, from the repository root, replacing the output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/mnt/hbnas/home/cellweb/miniconda3/envs/cellnet/bin/python \
  lean-time/source/latent-vae/21_other_pcs.py \
  --work-dir lean-time/experiments/results/exp_00_to_05_latent_vae_20261201/work_single \
  --ptds-dir lean-time/experiments/results/exp_16_cellnet_ptds_20261208 \
  --emt-data lean-time/datasets/emt_gse147405 \
  --emt-dir lean-time/experiments/results/exp_15_cellnet/emt_within_line_20261208 \
  --gtf /mnt/hbnas/home/cellweb/CellCodeSpace/data/reference_genome/release-98/Homo_sapiens.GRCh38.98.gtf.gz \
  --release /mnt/hbnas/home/cellweb/CellCodeSpace/repos/CellNet \
  --zhu-data /mnt/hbnas/home/cellweb/CellCodeSpace/data/zhu2025_cd4t/smoke_20k \
  --zhu-dir lean-time/experiments/results/exp_15_cellnet/zhu_20261208 \
  --zhu-pca-dir lean-time/experiments/results/exp_17_zhu_cellnet_pca/all_donors_20261209 \
  --out-dir <new-output-directory>
```

The 2026-12-15 run and its `run.log` are in
[exp_21_other_pcs_20261215](../results/exp_21_other_pcs_20261215/).
The completed run includes 3 Zhu, 18 PTDS and 20 EMT directional folds;
see its [results report](../results/exp_21_other_pcs_20261215/report.md).
The generated `report.md` and `summary.json` are written only after all
folds complete; their absence indicates an incomplete or failed run.
`scores.csv` contains per-time recalls, and `balanced_scores.csv` contains
fold-level balanced accuracy. Model parameters and coordinates are saved
per fold and representation.
PTDS's saved PCA parameters do not include the upstream imputer and scaler,
so they alone cannot transform new raw profiles.
PTDS labels are encoded as strings rather than the numeric labels used in
experiment 16; class ordering and solver convergence can produce small
baseline differences.

## Limitations

Zhu time and sequencing lane are confounded. PTDS earlier preparation
used statistics across lines, and RNA-pretrained CellNet is used on
protein-derived input outside its training domain. EMT batch and panel
effects can confound labels, and its two directions reuse batches.
Samples were previously examined. Classification of labels does not prove
biological state changes or individual-cell trajectories.

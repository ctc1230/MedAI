# Experiment 20: PTDS and EMT input versus CellNet PCA

## Target

Compare first-two-PC distributions from direct protein/RNA inputs and frozen
CellNet embeddings for the same PTDS profiles and EMT cells.

## Methodology

- **PTDS:** fit separately for each cell line using its training treatment
  conditions, and project held-out test conditions. The labels are 6, 24
  and 48 h. Direct protein PCA uses the experiment 16 mapped relative-log
  protein inputs and measurement masks, with training-only imputation and
  standardization. CellNet PCA uses unscaled embeddings.
- **EMT:** fit separately for each cell line and inducer, testing both
  experiment1 → experiment2 and experiment2 → experiment1. The five
  treatment-time labels are 0d, 8h, 1d, 3d and 7d; withdrawal conditions
  are excluded. RNA input is normalized and mapped as in experiment 15.
  Combinations lacking a label or sufficient reference cells are recorded
  as exclusions.

PCA is fitted without labels on reference data only, separately for each
representation. Gaussian and KDE class distributions use reference time
labels. Both coordinates are divided by a common reference-only RMS scale;
KDE bandwidths and heuristic low-density thresholds are selected from
reference cells only. PCA itself is fitted before the leave-one-out density
calculations. Low-density flags are not calibrated probabilities.
Figure axes include all plotted points and KDE low-density contours; each
representation uses its own scale.

## Materials

[Experiment script](../../source/latent-vae/20_ptds_emt_pca.py),
[PTDS experiment 16](../results/exp_16_cellnet_ptds_20261208/) and
[EMT within-line experiment 15](../results/exp_15_cellnet/emt_within_line_20261208/).

## Results

The completed run contains 18 PTDS line tests and 20 EMT directional tests.
Four EMT directions were excluded because the 7d label was missing.

[Results report](../results/exp_20_ptds_emt_pca_20261209/report.md) ·
[per-group balanced scores](../results/exp_20_ptds_emt_pca_20261209/balanced_scores.csv) ·
[per-time counts](../results/exp_20_ptds_emt_pca_20261209/scores.csv) ·
[run log](../results/exp_20_ptds_emt_pca_20261209/run.log).

### Cross-line and cross-inducer extension

The [cross-group results](../results/exp_20_ptds_emt_pca_20261209/cross_group_20261210/)
use pooled references and hold out one group at a time:

- PTDS: same exact treatment and dose, held-out cell line.
- EMT: same inducer, held-out cell line.
- EMT: same cell line, held-out inducer.

The extension uses the same three PTDS and five EMT time labels and the
same Gaussian/KDE two-PC comparisons. A group must contain all labels;
at least four reference profiles or cells per label are required. The
completed run writes `report.md`, `folds.csv`, `exclusions.json`, per-time
counts and a figure for each fold. Check `run.log` while it runs; an absent
`summary.json` means it has not completed successfully.

The reused PTDS preparation was fitted across training conditions from
multiple lines, potentially including a held-out line. Thus this PTDS
extension is **exploratory**, not a strictly preprocessing-independent
held-out-line test.

## Limitations

PTDS profiles are replicate averages, not individual cells; CellNet was
pretrained on RNA, so the protein-input adaptation is out of distribution.
Condition holdouts do not necessarily imply unseen drug ingredients or batches.
EMT directions reuse the same experimental batches and are not independent
replications. Batch, missingness and other technical effects may confound
time. Distinct representations have different axes and variance denominators;
their explained-variance percentages are not percentages of time information.

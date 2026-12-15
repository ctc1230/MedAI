# Experiment 19: Comparing RNA and CellNet PCA

## Target

Determine whether the 8 h and 48 h separation seen in the first two
principal components of CellNet embeddings is also present when PCA is
applied directly to the same cells' RNA expression.

## Methodology

Use the same 800 cells as experiments 17 and 18: 100 cells for each donor
and condition. For RNA, normalize each cell's UMI counts across all source
genes to 10,000, apply `log1p`, and retain the 18,122 CellNet-mapped genes,
matching the experiment 15 RNA baseline. No per-gene standardization or
highly-variable-gene filtering is applied.

Fit two-component PCA on the 200 D3 RNA profiles without time labels, and
project D4, D1 and D2 on those axes. Compare with experiment 17's separately
fitted D3 CellNet PCA for the exact same cells. Neither PCA uses held-out
donors or time labels. The axes, units and explained-variance denominators
are different between RNA and CellNet, and PCA signs are arbitrary.

For a quantitative comparison, fit experiment 18's two labeled 2D
distribution classifiers (Gaussian and KDE) separately for each
representation, using D3 only. Both PC coordinates in each representation
are divided by one D3-only RMS distance from the D3 centre, retaining their
relative geometry. This makes the same KDE bandwidth grid meaningful across
the different coordinate scales. KDE bandwidths are selected per class by
D3 leave-one-out likelihood, and the same fifth-percentile density rule
flags cells below both class thresholds. PCA is fit before this
leave-one-out calculation. The distribution classifiers use labels; PCA
does not.

The common RMS scaling changes the effective KDE bandwidth grid relative to
experiment 18, so its KDE flags and some counts need not be identical.
Reported balanced accuracies below are **forced-choice**: every cell receives
the higher-density label, including cells later flagged uncertain. Counts
under the uncertainty rule are available in the predictions and scores.

## Materials

- [Script](../../source/latent-vae/19_zhu_rna_cellnet_pca.py) and
  [results](../results/exp_19_zhu_rna_cellnet_pca_20261209/).
- Zhu `smoke_20k` h5ad files, matched by cell ID to the saved
  [experiment 15 embeddings](../results/exp_15_cellnet/zhu_20261208/).
  Lane, eligibility, library size and detected-gene counts are checked
  against the source metadata; hashes of the current input files are saved.
- [Experiment 17 D3 CellNet PCA](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/).

## Results

Both representations show visible separation of the 8 h and 48 h cells
in these first two PCs. In this dataset, RNA's groups appear more separated
in the projected view.

![RNA and CellNet PCA for the same Zhu cells](../results/exp_19_zhu_rna_cellnet_pca_20261209/pca_comparison.png)

For D3, RNA PC1 and PC2 explain **6.5% and 4.5%** of RNA variance
(10.95% combined); CellNet PC1 and PC2 explain **22.8% and 20.8%**
(43.6% combined). These fractions describe different feature spaces and
are **not** percentages of time information or directly comparable evidence
of better time encoding.

Each cell count below is out of 100. Balanced accuracy averages the two
per-time recalls. Uncertain counts are shown separately and are included in
the forced-choice accuracy.

| Test donor | Representation | Model | 8 h correct | 48 h correct | Balanced accuracy | Uncertain |
|---|---|---|---:|---:|---:|---:|
| D4 | RNA | Gaussian | 97 | 98 | 97.5% | 5 |
| D4 | CellNet | Gaussian | 93 | 88 | 90.5% | 3 |
| D4 | RNA | KDE | 96 | 97 | 96.5% | 8 |
| D4 | CellNet | KDE | 93 | 89 | 91.0% | 5 |
| D1 | RNA | Gaussian | 99 | 95 | 97.0% | 4 |
| D1 | CellNet | Gaussian | 97 | 82 | 89.5% | 10 |
| D1 | RNA | KDE | 99 | 93 | 96.0% | 9 |
| D1 | CellNet | KDE | 97 | 82 | 89.5% | 4 |
| D2 | RNA | Gaussian | 100 | 99 | 99.5% | 5 |
| D2 | CellNet | Gaussian | 97 | 92 | 94.5% | 7 |
| D2 | RNA | KDE | 100 | 99 | 99.5% | 9 |
| D2 | CellNet | KDE | 97 | 92 | 94.5% | 1 |

For D4, applying the uncertainty rule gives:

| Representation | Model | True condition | Predicted 8 h | Predicted 48 h | Uncertain |
|---|---|---|---:|---:|---:|
| RNA | Gaussian | 8 h | 92 | 3 | 5 |
| RNA | Gaussian | 48 h | 2 | 98 | 0 |
| CellNet | Gaussian | 8 h | 91 | 7 | 2 |
| CellNet | Gaussian | 48 h | 12 | 87 | 1 |
| RNA | KDE | 8 h | 92 | 1 | 7 |
| RNA | KDE | 48 h | 3 | 96 | 1 |
| CellNet | KDE | 8 h | 92 | 7 | 1 |
| CellNet | KDE | 48 h | 11 | 85 | 4 |

Thus, on these cells, the recorded labels are strongly reflected in the
first two RNA PCs even without CellNet. The tested 2D RNA classifiers score
higher than their CellNet counterparts; this is a descriptive comparison of
the selected data and settings, not proof of a general ranking.

[Coordinates](../results/exp_19_zhu_rna_cellnet_pca_20261209/pca_coordinates.csv) ·
[predictions](../results/exp_19_zhu_rna_cellnet_pca_20261209/predictions.csv) ·
[per-time scores](../results/exp_19_zhu_rna_cellnet_pca_20261209/scores.csv) ·
[PCA models](../results/exp_19_zhu_rna_cellnet_pca_20261209/pca_models.npz) ·
[distribution models](../results/exp_19_zhu_rna_cellnet_pca_20261209/distribution_models.npz) ·
[summary](../results/exp_19_zhu_rna_cellnet_pca_20261209/summary.json)

## Limitations

- Time and sequencing lane are confounded for all donors; D1/D2 time points
  also use different sequencing runs. Separation need not be biological.
- This is one D3 reference donor and three previously examined donors, not
  a new independent dataset or an estimate of population-level uncertainty.
- CellNet and RNA have different transformations and feature dimensions.
  The plot cannot establish what CellNet learned or why it separates cells.
- Both views show only two components. The higher fraction of CellNet
  variance captured by two PCs does not imply stronger time information.
- Low-density flags are heuristic, not calibrated error probabilities, and
  do not detect all ambiguous or out-of-distribution cells.

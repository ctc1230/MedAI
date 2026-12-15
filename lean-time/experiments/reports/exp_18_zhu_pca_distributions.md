# Experiment 18: Zhu PCA distribution classifiers

## Target

Test whether a cell's position on the two D3-fitted PCA axes can distinguish
the recorded 8 h and 48 h conditions, by comparing its fit to two
time-labeled reference distributions.

## Methodology

Use the frozen CellNet embeddings and saved PCA from experiments 15 and 17.
D3 supplies 100 cells for each condition; the PCA was fitted on those 200 D3
embeddings without time labels. No D4, D1 or D2 cells are used to fit PCA,
distributions, bandwidths or thresholds.

Two models are fitted separately to the D3 PC1/PC2 scores for each label:

1. **Gaussian:** the empirical centre and full covariance define an ellipse.
2. **KDE:** a mixture of equal-width circular Gaussian kernels centred on
   the reference points can describe more irregular shapes. The bandwidth is
   selected separately for each label by maximizing its D3 leave-one-out
   mean log density over the fixed grid in the script. Both selected 0.1.

Both use equal class priors and assign the label with higher density, not
simply the shorter distance to the centre. The densities are not calibrated
probabilities. Each class gets a heuristic threshold: the fifth percentile of
its D3 leave-one-out log densities. If a test cell is below **both** class
thresholds, its final output is `uncertain`; otherwise its final label is the
higher-density label. This flags low reference density, not every ambiguous
point, and does not guarantee a 5% rejection rate for new data. PCA was
fitted on all D3 cells before the leave-one-out calculation, so the latter is
not an independent end-to-end validation.

The comparison baseline is logistic regression trained on all 768 embedding
dimensions with D3-only standardization, C=1 and max_iter=3000, matching
experiment 15. It does not have an uncertainty rule. Raw scores below force
each distribution model to select a time even for flagged cells, making the
comparison with logistic regression explicit.

## Materials

- [Script](../../source/latent-vae/18_zhu_pca_distributions.py)
- [Experiment 15 Zhu embeddings](../results/exp_15_cellnet/zhu_20261208/)
- [Experiment 17 D3 PCA and four-donor coordinates](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/)
- 100 cells per donor × time; D4, D1 and D2 provide 200 test cells each.

## Results

The following table reports **raw forced-choice** correct counts, including
cells flagged uncertain. Each time point contains 100 cells. Balanced
accuracy is the average of the two per-time recalls.

| Test donor | Model | 8 h correct | 48 h correct | Balanced accuracy | Flagged uncertain |
|---|---|---:|---:|---:|---:|
| D4 | Gaussian 2D | 93/100 | 88/100 | 90.5% | 3/200 |
| D4 | KDE 2D | 93/100 | 89/100 | 91.0% | 5/200 |
| D4 | Logistic 768D | 96/100 | 98/100 | 97.0% | not applicable |
| D1 | Gaussian 2D | 97/100 | 82/100 | 89.5% | 10/200 |
| D1 | KDE 2D | 97/100 | 81/100 | 89.0% | 6/200 |
| D1 | Logistic 768D | 99/100 | 90/100 | 94.5% | not applicable |
| D2 | Gaussian 2D | 97/100 | 92/100 | 94.5% | 7/200 |
| D2 | KDE 2D | 97/100 | 92/100 | 94.5% | 3/200 |
| D2 | Logistic 768D | 100/100 | 99/100 | 99.5% | not applicable |

With the uncertainty rule applied, the D4 confusion tables are:

| Model | True condition | Predicted 8 h | Predicted 48 h | Uncertain |
|---|---|---:|---:|---:|
| Gaussian | 8 h | 91 | 7 | 2 |
| Gaussian | 48 h | 12 | 87 | 1 |
| KDE | 8 h | 91 | 7 | 2 |
| KDE | 48 h | 11 | 86 | 3 |

The figure shows D3 reference points and the per-class low-density threshold
contours, **not decision boundaries**. The KDE contours follow a more irregular
shape; its modest D4 advantage here does not establish that it generalizes
better. The comparison also changes model type, so the difference from 768D
logistic regression cannot be attributed solely to dimensionality.

![D3 reference distributions and low-density contours](../results/exp_18_zhu_pca_distributions_20261209/distributions.png)

[Predictions](../results/exp_18_zhu_pca_distributions_20261209/predictions.csv) ·
[per-time scores](../results/exp_18_zhu_pca_distributions_20261209/scores.csv) ·
[reference model](../results/exp_18_zhu_pca_distributions_20261209/reference_model.npz) ·
[summary and source hashes](../results/exp_18_zhu_pca_distributions_20261209/summary.json)

## Limitations

- The same D4, D1 and D2 cells were examined in previous experiments; this
  is a held-out-donor evaluation, not a fresh independent dataset.
- Each time point has its own lane, confounding lane with condition. D1 and
  D2 additionally have 8 h in R1 and 48 h in R2.
- The reference is one donor and 100 cells per class; cell counts are not
  independent donors. There is no estimate of between-donor uncertainty.
- A cell near both distributions can still be assigned despite ambiguity.
  Cells from other conditions or datasets can receive a label or an uncertain
  flag; neither output establishes their actual time or biological state.
- The current script evaluates saved embeddings only. Applying the reference
  to new data requires the same CellNet checkpoint and preprocessing and
  additional validation of the new dataset.

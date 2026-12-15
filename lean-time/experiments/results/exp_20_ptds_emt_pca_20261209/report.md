# Experiment 20: PTDS and EMT input versus CellNet PCA

## Target

Compare 2D PCA distributions of direct protein/RNA inputs and frozen CellNet embeddings.

## Methodology

PTDS: fit separately within each line on training treatment conditions, test held-out conditions; 6, 24 and 48 h.
Direct PTDS uses the experiment 16 mapped relative-log protein features plus measurement masks, training-only imputation and standardization; CellNet PCA uses unscaled embeddings.
PTDS profiles are replicate averages, not cells, and CellNet's protein input is out of distribution.

EMT: fit separately for each line and inducer, both directions across experiment1/experiment2; 0d, 8h, 1d, 3d and 7d only. RNA is normalized over all genes to 10,000, log1p, then mapped genes retained as in experiment 15, with absent panel genes represented as zero.

All PCAs use reference-only full-SVD PCA; each representation has its own axes. Gaussian and KDE distributions use reference time labels, D3-style common RMS scaling of both PCs and equal class priors. KDE bandwidths are selected within each training class by leave-one-out likelihood on the experiment 18 grid. The fifth percentile of leave-one-out density per class is a heuristic threshold: a test point is uncertain only if below every class threshold. PCA is fit before the leave-one-out estimates; flags are not calibrated probabilities.

## Materials

See [summary.json](summary.json) for input paths, hashes and limitations.

## Results

The table reports unweighted means of group-level forced-choice balanced accuracy, including uncertain cells. Chance is 33.3% for PTDS's three classes and 20% for EMT's five classes. It does not imply independent replicates or causal effects.

| Dataset | Representation | Model | Groups | Mean | Range |
|---|---|---|---:|---:|---:|
| EMT | cellnet | gaussian | 20 | 20.4% | 17.6%–23.2% |
| EMT | cellnet | kde | 20 | 20.8% | 14.8%–26.4% |
| EMT | rna | gaussian | 20 | 25.4% | 16.4%–56.5% |
| EMT | rna | kde | 20 | 25.5% | 18.4%–55.1% |
| PTDS | cellnet | gaussian | 18 | 39.6% | 25.6%–48.3% |
| PTDS | cellnet | kde | 18 | 39.1% | 25.0%–55.6% |
| PTDS | protein | gaussian | 18 | 40.5% | 30.6%–55.6% |
| PTDS | protein | kde | 18 | 46.3% | 34.2%–72.2% |

[Per-group balanced scores](balanced_scores.csv) · [Per-time counts](scores.csv) · [EMT exclusions](emt_exclusions.json).

Each analysis subfolder contains the matched reference and test coordinates, predictions, per-time scores, PCA/distribution parameters and a side-by-side distribution figure. The saved PTDS parameters do not include the imputer or scaler needed to preprocess new profiles. Contours mark per-class low-density thresholds, not classifier decision boundaries.

## Limitations

- RNA and CellNet, or protein and CellNet, have different feature dimensions and preprocessing; PCA variance percentages are not percentages of time information.
- PTDS condition holdouts can share drug ingredients; preprocessing before step 1 used training data across cell lines. Missingness, machine and treatment may confound time.
- EMT RNA panels differ by line/inducer; technical batches can influence patterns. Both directional tests reuse the same experimental batches and are not independent replications.
- Samples and cells were used in previous work. No biological causal interpretation or individual trajectory is established.

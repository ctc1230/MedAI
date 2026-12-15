# Experiment 21: Time information across PCs

Training-only PCA and fixed-C logistic regression. Values are held-out balanced accuracy;
PTDS and EMT are unweighted fold means. Zhu D3→D4 is the main test.

## Accuracy by number of PCs

| Dataset | Representation | Folds | 2 | 5 | 10 | 20 | 50 | Full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EMT | cellnet | 20 | 20.3% | 24.0% | 27.1% | 31.8% | 34.2% | 37.4% |
| EMT | rna | 20 | 25.1% | 30.8% | 34.9% | 38.8% | 41.2% | 38.1% |
| PTDS | cellnet | 18 | 37.5% | 46.5% | 55.3% | 63.8% | 72.3% | 76.9% |
| PTDS | protein | 18 | 39.9% | 55.7% | 71.7% | 84.1% | 90.8% | 92.5% |
| Zhu | cellnet | 1 | 90.5% | 91.0% | 92.0% | 95.5% | 97.0% | 97.0% |
| Zhu | rna | 1 | 97.5% | 98.5% | 98.5% | 98.5% | 98.5% | 98.5% |

Folds are included only where the specified number of PCs is available;
see the [fold scores](balanced_scores.csv) for per-probe counts. Chance: Zhu 50%, PTDS 33.3%, EMT 20%. Ranges below are not confidence intervals.

![Accuracy by number of PCs](pca_accuracy.png)

## First 50 PCs: range across folds

| Dataset | Representation | Folds | Mean | Min–max |
|---|---|---:|---:|---:|
| EMT | cellnet | 20 | 34.2% | 23.6%–60.1% |
| EMT | rna | 20 | 41.2% | 21.2%–77.5% |
| PTDS | cellnet | 18 | 72.3% | 54.2%–91.7% |
| PTDS | protein | 18 | 90.8% | 75.8%–100.0% |
| Zhu | cellnet | 1 | 97.0% | 97.0%–97.0% |
| Zhu | rna | 1 | 98.5% | 98.5%–98.5% |

## Zhu: additional exploratory donors, first 50 PCs

| Test donor | CellNet | RNA |
|---|---:|---:|
| D4 | 97.0% | 98.5% |
| D1 | 91.5% | 97.0% |
| D2 | 98.5% | 100.0% |

## PC pair examples

[Zhu D3→D4 CellNet](zhu/D3_to_D4/cellnet_pairs.png) · [PTDS BT20 CellNet](ptds/BT20/cellnet_pairs.png) · [EMT A549/EGF CellNet](emt/A549/EGF/experiment1_to_experiment2/cellnet_pairs.png)

[Per-time recalls and individual-PC scores](scores.csv) · [Fold scores](balanced_scores.csv) · [Reference metadata associations](reference_pc_associations.csv)

## Limitations

- D1/D2 and selecting individual PCs from test scores are exploratory.
- Zhu time and sequencing lane are confounded. EMT directions reuse batches; panel and batch effects may confound labels. PTDS earlier preprocessing used shared line statistics.
- CellNet protein inputs are out of distribution. Full and PC models use separately scaled features; PTDS label ordering differs from experiment 16, causing small solver differences.
- Metadata associations are unadjusted; label prediction does not establish a biological trajectory.

# Experiment 20 extension: cross-line and cross-inducer PCA

## Target

Compare direct-input and CellNet PCA time distributions when the target is a held-out cell line or inducer.

## Methodology

- PTDS: same exact treatment and dose, held-out cell line; reference pools other lines that have all three labels. Profiles are replicate averages; treatments may be combinations.
- EMT same inducer: hold out a cell line and pool the other lines for that inducer.
- EMT same cell line: hold out an inducer and pool other inducers for that line.

PTDS labels are 6, 24 and 48 h; EMT labels are 0d, 8h, 1d, 3d and 7d. A target or reference group lacking any label is excluded; a fold also requires at least four reference profiles or cells per label. Exclusions are listed in exclusions.json.

PCA and distribution models are separately fit on reference data for each fold and representation. The experiment 20 full-SVD PCA, Gaussian/KDE classifiers, common RMS scaling and heuristic low-density rule are reused. The forced-choice score includes uncertain predictions.

## Materials

Frozen embeddings and direct-input preprocessing are reused from experiments 15/16; source hashes are in summary.json.

## Results

Unweighted averages across folds, with overlapping reference groups; these folds are not independent replications. PTDS chance is 33.3%, EMT chance is 20%.

| Test | Representation | Model | Folds | Mean | Range |
|---|---|---|---:|---:|---:|
| emt_same_inducer | cellnet | gaussian | 12 | 20.7% | 15.2%–26.0% |
| emt_same_inducer | cellnet | kde | 12 | 19.9% | 17.4%–24.0% |
| emt_same_inducer | rna | gaussian | 12 | 21.8% | 18.6%–31.7% |
| emt_same_inducer | rna | kde | 12 | 19.6% | 15.8%–24.6% |
| emt_same_line | cellnet | gaussian | 12 | 21.1% | 17.8%–26.1% |
| emt_same_line | cellnet | kde | 12 | 19.5% | 15.6%–21.8% |
| emt_same_line | rna | gaussian | 12 | 23.3% | 16.1%–28.5% |
| emt_same_line | rna | kde | 12 | 21.8% | 18.9%–24.3% |
| ptds_same_treatment | cellnet | gaussian | 1382 | 34.5% | 0.0%–100.0% |
| ptds_same_treatment | cellnet | kde | 1382 | 34.5% | 0.0%–100.0% |
| ptds_same_treatment | protein | gaussian | 1382 | 35.9% | 0.0%–100.0% |
| ptds_same_treatment | protein | kde | 1382 | 34.5% | 0.0%–100.0% |

[Fold index](folds.csv) · [Balanced scores](balanced_scores.csv) · [Per-time counts](scores.csv) · [Exclusions](exclusions.json).
The fold index maps each treatment/inducer and held-out group to its figure, coordinates, model parameters and predictions.

## Limitations

- PTDS step-1 feature selection and preprocessing were fitted across multiple training lines, potentially including the target line. Reused CellNet embeddings therefore do not provide a strictly preprocessing-independent cell-line holdout.
- Protein profiles are replicate averages; the RNA-pretrained CellNet is used on out-of-distribution protein inputs. Some folds have very few reference or test profiles.
- EMT mixes both batches in each group; different sequencing panels, batch, inducer, cell line and missingness may confound time. Directions and folds reuse cells and are not independent experimental replications.
- Different representations have different preprocessing and PC axes. Scores do not establish a biological trajectory or isolate the causal contribution of CellNet.

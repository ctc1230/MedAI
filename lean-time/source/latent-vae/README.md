# PTDS and mtPTDS state-change experiments

These scripts prepare proteomics profiles and investigate state change with
protein-based analyses and pretrained encoders.

Experiment targets, methods, materials, results and limitations are collected
in the [experiment reports](../../experiments/reports/README.md).

## Files

| File | What it does | Where to run |
|---|---|---|
| `00_convert_excel.py` | Converts the Excel files once into `.npz` and `.csv`. The PTDS matrix takes about 30–40 min. | cool30 (needs openpyxl) |
| `01_prepare.py` | log2, per-sample centring, replicate averages, protein filter, split | cool30 |
| `05_time_classifier.py` | Classifies time from proteins and technical features | cool30 |
| `run_all.sh` | Prepares the converted data | cool30 |
| `tests/make_synthetic.py` | Fake Excel files in the real layout, for a quick smoke test | anywhere |

## How to run

**Full run guide, including Anaconda setup on cool30: see [RUNNING.md](../../docu/RUNNING.md).**

**1. Convert the Excel files (once), on cool30 with openpyxl installed.**

```
python 00_convert_excel.py --data_dir "C:/tsinghua/research/dataset" --out_dir converted
```

It reads `01_sample_info.xlsx`, `02_protein_intensity_matrix.xlsx`, `ptv_1_supplementary/TableS2_mtPTDS_260702-1630.xlsx` and `ptv_1_supplementary/TableS1_drug_cell_0702.xlsx`. It never changes them.

**2. Copy this folder plus `converted/` to cool30, then:**

```
pip install -r requirements.txt     # if anything is missing
bash run_all.sh
```

Optional smoke test (about 1 minute, on fake data):

```
python tests/make_synthetic.py --out fake_data
python 00_convert_excel.py --data_dir fake_data --out_dir fake_converted
IN=fake_converted WORK=fake_work bash run_all.sh
```

## Preparation outputs

`data.npz`, `meta.csv`, `proteins.csv` and `prep_summary.txt` contain the
prepared profiles, measurement masks, metadata and training-derived statistics.

## Choices you may want to change

| Setting | Default | Flag |
|---|---|---|
| Proteins | shared across datasets and present in ≥50% of PTDS training profiles | `--min_frac` in step 1 |
| Split | PTDS split 80/10/10 by condition, so all time points of one condition stay together | `--val_frac`, `--test_frac` |

## Changes after the code review (1 Dec)

- **No leakage into preprocessing.** The PTDS split is now made first. The centring reference, anchor proteins, protein filter and scaling all come from PTDS training samples only. mtPTDS coverage is no longer used to choose proteins (`--mt_min_frac` turns it back on).
- **Control pooling is an explicit choice.** `--controls single` (default) keeps only single-batch untreated controls, as in the BT20 analysis. `combo` keeps only combo-batch controls. `all` keeps both under one label.
- **One instrument per profile.** Replicates are averaged within condition × time × instrument, so no profile mixes instruments.
- **`blk` as baseline (chloe, 1 Dec).** The 32 mtPTDS `blk` samples are treated as untreated controls harvested at each time point. This is inferred, not documented; it is not a validated drug effect.
- **QC.** Samples with fewer than 200 measured proteins are dropped as failed runs, for example one `blk` technical replicate with 39 proteins.
- **Distance from 0 h computed per treatment.** Only treatments measured at every time point are used, so a changing treatment mix can't create a trend.
- **Conversion stops on misaligned rows.** It now halts if mtPTDS matrix rows and metadata rows are not in the same order, and it names any duplicated PTDS sample column it drops.

## Known limits

- **Averaging removes the spread between replicate dishes.**
- **The `blk` baseline is thin.** mtPTDS has DMSO controls only at 0 h. The `blk` baseline is one sample per cell line per time point, so check D is noisier than C.
- **Duplicate IDs are handled differently in each dataset.**
  - mtPTDS technical replicates reuse their parent's Sample_ID, so rows are matched by order and averaged into their condition.
  - In PTDS, only the first copy of a duplicated sample column is kept, and the converter prints which one.

## Untreated state changes in individual samples

`09_untreated_state_change.py` compares untreated 6, 24 and 48 h PTDS samples
within the same cell line, instrument and control batch. It reconstructs the
step-1 centering and scaling, then checks that averaging its individual samples
reproduces every prepared control profile before proceeding. Choose an existing
step-1 work folder; its control selection determines which controls are used.
The converted input and work folder are read-only.

```bash
python 09_untreated_state_change.py \
  --converted /path/to/converted --work-dir /path/to/work_single \
  --out-dir /path/to/new-results --bootstrap 1000
```

Outputs are `summary.json`, `control_design.csv`, `per_line_changes.csv` and
`per_protein_changes.csv`. A protein needs at least two observed samples at
each time within a matched instrument/batch block. Matched blocks receive equal
weight within a line; cell lines receive equal weight in the reported mean.
The per-protein bootstrap intervals resample cell lines, not measurements.
They describe variability across these lines and do not include measurement
uncertainty or correct for multiple comparisons. Within-group sample spread is
descriptive, not a significance threshold. The RMS changes include noise.

PTDS control BioRep identifiers are absent, and plate/run-order information is
not available in these prepared inputs. Thus matching does not remove all
confounding or establish independence; do not interpret the outputs as
significant biological drift or proof of an intrinsic flow. Samples are bulk
snapshots; centering also removes global abundance shifts. Run synthetic checks:

```bash
python -m unittest discover -s tests -p 'test_untreated_state_change.py' -v
```

## Uncentered protein intensity trajectories

`13_raw_intensity_trajectories.py` plots selected proteins without subtracting
a baseline or applying step-1 centering. Each panel keeps the cell line,
instrument, and drug condition separate; dots are individual input rows and
lines are per-time medians. Matching untreated samples are shown where available.
In mtPTDS, DMSO at 0 h and `blk` at later times are shown separately: `blk` is
an inferred control. Technical replicates may not be independent, and raw
intensities can reflect instrument, batch, or sample-loading effects.

```bash
python 13_raw_intensity_trajectories.py \
  --converted /path/to/converted --out_dir /path/to/new-results \
  --proteins RPL23,PGD,CPNE8
```

By default all cell lines and drug conditions are plotted; optional
`--cell_lines` and `--treatments` accept comma-separated exact labels.
PTDS uses single-batch controls by default (`--controls combo` selects the
other batch). Sample QC defaults to at least 200 measured shared proteins.
The output contains one multipage PDF per dataset, a CSV index mapping each
condition to its page, per-sample values, per-time medians and a summary. A
missing measurement or time point is not filled in. Results are descriptive,
not estimates of drug effects.

## All-protein treated versus untreated differences

`14_protein_treated_control.py` extends the raw-intensity comparison to every
protein available in each converted dataset. It uses step 13's shared-protein
sample QC and PTDS single-batch controls. For each cell line, instrument, time,
and drug condition, it subtracts the matching control's median log2 intensity
from the treated median. The output reports the median absolute difference
over available matched comparisons, their count, the signed median, and the
90th percentile. Proteins with no matched measurements have missing results.

```bash
python 14_protein_treated_control.py \
  --converted /path/to/converted --out_dir /path/to/new-results
```

The combined CSV includes proteins unique to either dataset, with missing
columns for the other dataset. Each comparison receives equal weight; a
control is reused across drugs and comparisons are not independent. In
mtPTDS, later-time controls are inferred `blk` samples, not verified untreated
controls; DMSO occurs only at 0 h. Uncentered intensities may include technical
effects. The statistics are descriptive and not significance tests.

## Frozen CellNet RNA condition probe

`15_cellnet_rna_time_probe.py` loads and verifies the local CellNet release,
freezes its pretrained encoder, and fits a logistic probe on non-targeting
control cells from the local Zhu CD4 RNA `smoke_20k` subset. Cells are sampled
equally per donor and condition. It compares CellNet embeddings with normalized
RNA and a sequencing-run/library-size/coverage technical baseline. The main
split holds out D3 for validation and D4 for testing (training D1/D2); a
separate D3-to-D4 and D4-to-D3 test compares 8 h and 48 h within run R2.
Logistic C is fixed at 1 for every probe.

```bash
python 15_cellnet_rna_time_probe.py \
  --data-dir /path/to/zhu2025_cd4t/smoke_20k \
  --release /path/to/CellNet --out-dir /path/to/new-results \
  --per-group 100 --device cuda:6
```

Use the existing CellNet Python environment and select an available device.
Outputs include embeddings, selected-cell metadata, predictions, scores and
the verified asset hashes. Rest means unstimulated, not verified 0 h. D1/D2's
48 h condition is confounded with sequencing run; the same-run comparison
still cannot rule out lane or other technical effects. The smoke subset is
exploratory; the selected cells in the example run occupy one distinct lane
per donor/condition, so lane and condition are confounded. Pretraining overlap
is unknown. Classification of
condition labels does not prove intrinsic dynamics or single-cell trajectories.

Add `--zhu-same-donor` to also run a separate classifier for each donor.
Within each donor × condition, randomly assign 70% of sampled cells to
training, 20% to validation and 10% to test (seeded by `--seed`). With
`--per-group 100`, this gives 210/60/30 cells per donor, respectively.
For exact proportions, the per-group cap must be a multiple of 10 and at
least 10. Assignments are recorded in the sample metadata and summary.
The existing held-out-donor tests are still included.

These are random splits of cells, not independent samples or sequencing
lanes: the same lane can occur in training and testing, and condition and
lane are confounded. The technical baseline omits lane, so it cannot rule
out lane effects. Scores do not measure donor or batch generalization.

### EMT time-course input

The downloaded GSE147405 time-course matrices can be used without converting
them to AnnData. Provide a human Ensembl GTF matching the source annotation:

```bash
python 15_cellnet_rna_time_probe.py \
  --dataset emt --data-dir /path/to/emt_gse147405 \
  --gene-gtf /path/to/Homo_sapiens.GRCh38.98.gtf.gz \
  --release /path/to/CellNet --out-dir /path/to/emt-results \
  --per-group 100 --device cpu
```

Each cell line × inducer × time group is sampled up to the cap, using all
available cells when fewer are present. All eight original time labels are
retained, including the three `_rm` withdrawal labels as distinct classes.
For each inducer, train on three cell lines and test on the held-out fourth;
repeat for all four lines. The technical baseline uses MULTI-seq mix, library
size and detected-gene count. Mix and other batch effects can remain confounded
with biological conditions. Withdrawal measures a different treatment history,
not simply elapsed time. The 12 source files do not necessarily correspond to
independent biological replicates.

GTF gene names map to Ensembl IDs only when unambiguous. Unknown or ambiguous
symbols remain unmapped, but their counts are still included in library
normalization. A duplicate mapped ID is an error. Source gene panels are
aligned to their union; CellNet receives a per-source measured-gene mask, saved
with the gene IDs in `gene_panels.npz`. The RNA baseline represents genes
absent from a source panel as zero, which can create technical signals. Panel
absence can also reflect source filtering rather than assay design. Inspect
the output mapping report and confirm the annotation is appropriate for the
source; CellNet's expected gene namespace is Ensembl, not gene symbols.

To evaluate within each cell line and inducer instead, add
`--emt-evaluation within-line`. Train on the first independent experiment
(Mix1/Mix2) and test on the second (Mix3a/Mix3b/Mix4a/Mix4b), then reverse
the direction. The paired `a`/`b` libraries belong to the same plate and
are kept in the same split. The per-group cap is divided between the two
experiments (50 each when `--per-group 100`; the minimum is 2). For each
line × inducer, both directions are evaluated only if all eight classes are
present in both experiments. Other combinations are excluded and their
missing train/test labels are recorded in the output.
The two directions reuse the same data and are not independent replications.
The technical baseline's mix encoder treats unseen test mixes as unknown, so
it cannot exclude batch confounding. The original processed gene panels were
filtered using all cells in each line × inducer, before this split.

### Other human RNA datasets

For an AnnData `.h5ad` file containing nonnegative **counts** (not normalized
or log-transformed values), pass the file as `--data-dir` and explicitly
identify the class and independent-group metadata columns:

```bash
python 15_cellnet_rna_time_probe.py \
  --dataset h5ad --data-dir /path/to/counts.h5ad \
  --label-column time --group-column donor --batch-column batch \
  --counts-layer counts --release /path/to/CellNet \
  --out-dir /path/to/results --per-group 100 --device cpu
```

`--counts-layer` defaults to `X`; use a named layer only if it contains counts.
Omit `--batch-column` if unavailable; the technical baseline then contains
only library size and detected genes. Features must be unique Ensembl IDs;
for gene symbols supply `--gene-gtf`. Each group and class must have at least
one cell, with at least two groups and classes. Evaluation holds out each
group once, and fails if a group lacks a class. A sampling cap is applied per
group × class, with actual counts saved in the summary. Preprocessing must not
be fitted on all cells before splitting. These supported input formats do not
automatically handle arbitrary species, expression scales, panels or study
designs; validate metadata and confounding for each dataset.

## Frozen CellNet PTDS protein probe

`16_cellnet_ptds_time_probe.py` is an exploratory cross-modality test, not
an RNA analysis. It loads step-1 drug-treated, replicate-averaged PTDS
profiles and tests 6/24/48 h separately within each cell line. The existing
condition-level split holds out treatment conditions, not necessarily every
drug ingredient or experimental batch. Each line and each split must contain
all three time classes; missing classes or overlapping conditions cause an
explicit error.

```bash
python 16_cellnet_ptds_time_probe.py \
  --work-dir /path/to/work_single \
  --release /path/to/CellNet \
  --gene-gtf /path/to/Homo_sapiens.GRCh38.98.gtf.gz \
  --out-dir /path/to/new-results --device cpu
```

Use `--cell-line BT20` (repeatable) for a smaller test; otherwise
all available PTDS lines are evaluated. The pretrained CellNet weights are
verified and frozen. Protein keys supply a gene symbol, which is matched
exactly to an unambiguous GTF gene name and CellNet layout entry. Every
protein mapping and exclusion is saved; duplicate gene mappings are excluded,
and UniProt-to-gene relationships are not independently validated.

Step-1 protein z-scoring is undone. The centered log2 intensities are converted
to relative linear intensities and normalized over **all** measured proteins
before selecting mapped genes; `log1p` values and each profile's measurement
mask are passed to CellNet. These are protein-derived numbers, not RNA counts.
Each classifier is trained only on its line's training conditions; the
protein mean imputation, scaling and 10-component PCA are fit on those
training profiles only. Baselines include mapped proteins, all proteins,
mapped-protein PCA, and instrument plus protein coverage. Step-1 preprocessing
was fit on PTDS training data across cell lines, not independently per line.

Outputs include `protein_gene_mapping.csv`, `profile_metadata.csv`,
`embeddings.npz`, `scores.csv`, `predictions.csv` and `summary.json`. Results
are descriptive: profiles are not individual cells, and the technical
baseline cannot rule out missingness, sample-handling or other confounding.
No biological trajectory or RNA-equivalence follows from a high score.

## Zhu CellNet embedding PCA

`17_zhu_cellnet_pca.py` reads the existing experiment 15 Zhu embeddings and
metadata; it does not rerun or fine-tune CellNet. It selects 100 cells for
each combination of D3/D4 and 8 h/48 h in sequencing run R2. PCA is fit on
the 200 D3 embeddings only, with mean centering but no feature scaling or
time labels. D4 is projected onto those same two axes.

```bash
python 17_zhu_cellnet_pca.py \
  --input-dir /path/to/exp_15_cellnet_zhu \
  --out-dir /path/to/new-pca-results
```

Add `--include-d1-d2` to project D1 and D2 on the same D3-fitted axes.
This adds 100 cells per donor/time group and a `pca_by_donor.png` with
separate panels sharing the same axes. For D1 and D2, 8 h is from R1 and
48 h is from R2, so time and sequencing run are confounded.

The output contains `pca.png`, per-cell `pca_coordinates.csv`, the fitted
`pca_model.npz`, and `summary.json` with source hashes and D3 explained
variance. Colours show time labels; marker shapes distinguish donors.
Variance percentages describe the D3 embeddings, not the percentage of
time information. A visual pattern is descriptive: each time point has a
different lane within each donor, and cells are snapshots rather than
tracked trajectories. The script refuses to overwrite an existing output.

## Zhu PCA distribution classifiers

`18_zhu_pca_distributions.py` fits D3-only Gaussian and kernel-density
distributions on experiment 17's saved PC1/PC2 coordinates. It evaluates
D4, D1 and D2 against their recorded labels, and compares with a
D3-standardized 768-dimensional logistic regression baseline.

```bash
python 18_zhu_pca_distributions.py \
  --input-dir /path/to/exp_15_cellnet/zhu_20261208 \
  --pca-dir /path/to/exp_17_zhu_cellnet_pca/all_donors_20261209 \
  --out-dir /path/to/new-distribution-results
```

Outputs include per-cell predictions and log densities, per-donor/time
scores, saved reference parameters and PCA axes, D3 distribution contours,
and a summary with source hashes. A heuristic low-density threshold flags
cells outside both references; it is not a calibrated probability or a
general out-of-distribution guarantee. The script evaluates existing saved
embeddings, not raw new cells. Lane remains confounded with condition, and
D1/D2 time points also differ by sequencing run.

## Zhu RNA versus CellNet PCA

`19_zhu_rna_cellnet_pca.py` compares separate D3-fitted PCAs on the same
cells: CellNet embeddings and library-normalized `log1p` RNA, retaining
CellNet-mapped genes as in experiment 15. It projects D1, D2 and D4 onto
each representation's own axes, then fits and evaluates the same Gaussian
and KDE distribution models on both 2D spaces.

```bash
python 19_zhu_rna_cellnet_pca.py \
  --data-dir /path/to/zhu/smoke_20k \
  --release /path/to/CellNet \
  --input-dir /path/to/exp_15_cellnet/zhu_20261208 \
  --pca-dir /path/to/exp_17_zhu_cellnet_pca/all_donors_20261209 \
  --out-dir /path/to/new-comparison-results
```

Outputs include a side-by-side plot, matched cell coordinates, per-cell
predictions, per-time scores, model parameters and source hashes. The 2D
distribution bandwidth grid is applied after each representation's D3-only
common RMS scaling. Raw forced-choice accuracy includes uncertain points;
the heuristic uncertainty flag is reported separately. Both views inherit
the lane/time confounding, and the axes and variance percentages are not
directly comparable across representations.

## PTDS and EMT PCA distributions

`20_ptds_emt_pca.py` compares first-two-PC input and CellNet distributions
within each PTDS line and each EMT line/inducer, using only training
conditions or the reference experimental batch for PCA and distribution
fitting. It tests PTDS 6/24/48 h and the five EMT treatment-time labels in
both experimental-batch directions. Source experiment 15/16 embeddings are
reused. The run writes a report, figures, predictions, scores, parameter
arrays and source hashes; existing outputs are not overwritten.

```bash
python 20_ptds_emt_pca.py \
  --work-dir /path/to/exp_00_to_05_latent_vae_20261201/work_single \
  --ptds-dir /path/to/exp_16_cellnet_ptds_20261208 \
  --emt-data /path/to/emt_gse147405 \
  --emt-dir /path/to/exp_15_cellnet/emt_within_line_20261208 \
  --gtf /path/to/Homo_sapiens.GRCh38.98.gtf.gz \
  --release /path/to/CellNet \
  --out-dir /path/to/new-results
```

Protein profiles are replicate-averaged and outside CellNet's RNA training
domain. Batch and other technical effects can confound time; PCA axes and
variance percentages are representation-specific. Saved PTDS PCA parameters
do not include the imputer or scaler required to process new profiles.

To regenerate only the figures from a completed run, use
`python 20_ptds_emt_pca.py --replot-dir /path/to/completed-results`.
Each panel's bounds include all reference and test points and the KDE
low-density contours; rescaling does not alter predictions or scores.

`20_cross_group_pca.py` adds pooled held-out-group tests: PTDS same
treatment/dose across lines, EMT same inducer across lines, and EMT same
line across inducers. It accepts the same input arguments as experiment 20
and requires a fresh `--out-dir`. It writes a fold index, exclusions,
per-time scores, plots and a report. PTDS reuses the saved embeddings and
step-1 preparation fitted across lines, so its line holdout is exploratory
and not preprocessing-independent.

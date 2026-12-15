# PTDS experiments

The scripts and generated results for these analyses are under
[`experiments/`](../experiments/). The original PTDS workbooks remain under
[`data/`](../../PTV-1/data) and should not be uploaded. The scripts use `numpy`,
`pandas`, `scipy`, and `matplotlib`. Reading the original Excel metadata also
requires `openpyxl`; it is not installed in the current `proteintalks310` environment.

## BT20 study design

The four experiments use BT20 samples from the main PTDS dataset: single-drug
abemaciclib recorded at 10 µM and no-drug samples at 6, 24 and 48 hours.
The metadata lists 3 treated and 12 no-drug samples at each time point. The
number of usable measurements may be smaller for each protein.

Experiments 2–4 calculate descriptive differences for each original protein
matrix row. They do not pair samples or use all pairwise sample differences.
Control independence and batch matching are unknown; the analysis proceeds
without adjusting for either. Difference-of-differences is deferred.

## BT20 abemaciclib: Experiment 1

[`exp1_bt20_abemaciclib.py`](../experiments/exp1_bt20_abemaciclib.py)
extracts BT20 single-drug abemaciclib (`#10`, 10 µM) and no-drug samples at
6, 24 and 48 hours, then inspects sample intensity distributions and missingness.
Its purpose is to inform the choice of comparison scale and assess whether
further normalization needs investigation.

From `lean-time/experiments/`, extract the samples once, then inspect them:

```bash
conda activate proteintalks310
python exp1_bt20_abemaciclib.py extract \
    --metadata ../../PTV-1/data/01_sample_info.xlsx \
    --matrix ../../PTV-1/data/02_protein_intensity_matrix.xlsx
python exp1_bt20_abemaciclib.py inspect
```

The large source workbook takes several minutes to stream. By default, both
commands use `experiments/results/ptds_exploratory/exp1_bt20_abemaciclib/`. Use
`--output-dir` with either command to choose another directory. After the
folder move, the default workbook paths point to `lean-time/data/`, so the
explicit source paths above are needed for the original workbooks.

The output contains:

- `protein_intensities.csv`: one row per original protein matrix row and one
  column per selected sample, plus the original row, UniProt ID and gene name.
  Blank cells mean missing measurements. Repeated protein IDs remain separate.
- `selected_samples.csv`: metadata for the 45 samples and their group.
- `sample_missingness.csv` and `protein_missingness.csv`: missing counts per
  sample and per protein/group/time. Nonpositive counts are reported per sample.
- `no_drug_intensity_distributions.png` and
  `treated_intensity_distributions.png`: original-scale histograms, one per
  sample at each time. The x-axis stops at the 99th percentile across selected
  observed values; each panel reports how many values fall outside.
- `no_drug_log2_histograms.png` and `treated_log2_histograms.png`: corresponding
  histograms on the full log2 scale. Each bar is the percentage of that sample's
  observed protein rows in the bin; original-scale percentages include values
  outside the displayed range in the denominator. Histograms describe protein
  rows, not biological replicates. Missing values are excluded, and nonpositive
  values are additionally excluded from the log2 plots. Bin boundaries are
  shared across times and treatment groups.
- `no_drug_sample_median_trend.png` and `treated_sample_median_trend.png`:
  sample-level trends at 6, 24 and 48 hours. Each dot is one sample's median
  across its observed protein rows; the line connects the median of those
  sample medians within each group and time. The two panels calculate medians
  separately on original intensities and on log2-transformed positive
  intensities. `n` shows usable samples / metadata samples; samples with no
  usable values are excluded, and a time without usable samples breaks the line.
  Dots are shifted slightly horizontally for visibility, not to change their time.
  These are not individual protein trajectories or paired sample measurements.
  Different proteins may be observed in different samples, so missingness and
  technical factors can influence these summaries; they do not establish a
  global biological change or demonstrate a need for normalization.
- `inspection_info.json`: counts and interpretation notes.

The original intensities are preserved; no imputation, additional normalization,
or statistical comparisons are performed. Control independence and batch
matching are unknown. These plots are descriptive, not evidence that
normalization is or is not needed.

## BT20 abemaciclib: Experiment 2 — drug versus no drug

**Purpose:** Compare treated and no-drug samples at the same time point.

**Calculation:** For each protein row and each of 6, 24 and 48 hours,
`mean(treated) − mean(no-drug)`. A positive value means the treated mean is
higher at that time.

**Script:** [`exp2_bt20_abemaciclib.py`](../experiments/exp2_bt20_abemaciclib.py).
From `lean-time/experiments/`, after activating `proteintalks310`:

```bash
python exp2_bt20_abemaciclib.py --protein CDK4
```

**Results:** [`exp2_bt20_abemaciclib/`](../experiments/results/ptds_exploratory/exp2_bt20_abemaciclib/)
contains `experiment2_differences.csv`, `analysis_info.json`, and Graph 3:
`graph3_drug_vs_no_drug.png` plus `graph3_drug_vs_no_drug_histogram.png`.
Graph 3 displays the treated and no-drug samples at each time.

## BT20 abemaciclib: Experiment 3 — treated samples across time

**Purpose:** Describe how intensities change over time among treated samples.
This is not adjusted for changes in the no-drug samples.

**Calculation:** For each protein row, compute `mean(later treated) −
mean(earlier treated)` for 6→24, 6→48 and 24→48 hours. A positive value means
the later treated mean is higher.

**Script:** [`exp3_bt20_abemaciclib.py`](../experiments/exp3_bt20_abemaciclib.py).

```bash
python exp3_bt20_abemaciclib.py --protein CDK4
```

**Results:** [`exp3_bt20_abemaciclib/`](../experiments/results/ptds_exploratory/exp3_bt20_abemaciclib/)
contains `experiment3_differences.csv`, `analysis_info.json`, and:

- Graph 4: `graph4_treated_all_times.png` and
  `graph4_treated_all_times_line.png`, showing treated samples at all
  three times.
- Graph 5: `graph5_treated_24_48.png` and
  `graph5_treated_24_48_line.png`, showing treated samples at 24 and 48 hours.

## BT20 abemaciclib: Experiment 4 — no-drug samples across time

**Purpose:** Describe how intensities change over time among no-drug samples.
This does not by itself measure a drug effect.

**Calculation:** For each protein row, compute `mean(later no-drug) −
mean(earlier no-drug)` for 6→24, 6→48 and 24→48 hours. A positive value means
the later no-drug mean is higher.

**Script:** [`exp4_bt20_abemaciclib.py`](../experiments/exp4_bt20_abemaciclib.py).

```bash
python exp4_bt20_abemaciclib.py --protein CDK4
```

**Results:** [`exp4_bt20_abemaciclib/`](../experiments/results/ptds_exploratory/exp4_bt20_abemaciclib/)
contains `experiment4_differences.csv`, `analysis_info.json`, and:

- Graph 6: `graph6_no_drug_all_times.png` and
  `graph6_no_drug_all_times_line.png`, showing no-drug samples at all
  three times.
- Graph 7: `graph7_no_drug_24_48.png` and
  `graph7_no_drug_24_48_line.png`, showing no-drug samples at 24 and 48 hours.

### Reading and running Experiments 2–4

All three scripts read the two Experiment 1 CSVs, `selected_samples.csv` and
`protein_intensities.csv`. Their difference tables include every original protein
matrix row, with the relevant groups' counts and means on both scales. A
difference is blank if either group has no usable values. Original-scale means
use observed values; log2 means use positive observed values only. A difference
of mean log2 intensities is the log2 ratio of geometric means, not the log2
ratio of arithmetic means. No imputation, additional normalization, or
significance testing is performed.

The figures show **sample intensities**, not the calculated differences, for
one selected protein on both scales. The box plots show individual observations
and boxes for groups with at least two values; one value is a point and empty
groups are labeled. Experiment 2's histogram bars count samples, not protein
rows; bin boundaries are shared within each scale. Experiments 3 and 4 also
show individual sample values and a line connecting group means at their actual
time coordinates. A missing group breaks the line. The line connects means,
not paired measurements or individual trajectories; it does not establish
what happened between time points. The displayed `n` is the number of usable
sample values. CDK4 has only 1–3 observed values per group, so the apparent
trends and distributions are uncertain.
The scripts no longer generate histograms for Experiments 3 and 4; older
histogram files, if present, remain in their result folders.

Each script defaults to CDK4. Use `--protein` for a different gene or
`--matrix-row` for an exact original matrix row if a gene matches multiple
rows. Use `--input-dir` to select the extracted CSVs and `--output-dir` to
choose an output folder. Use a separate output folder to preserve figures for
different proteins: reruns overwrite files in the chosen folder.

## Supporting Python files

### Shared BT20 comparisons

[`bt20_comparisons.py`](../experiments/bt20_comparisons.py) is the shared
module imported by the Experiment 2–4 scripts, not a separate experiment or
standalone entry point. It validates the extracted data through Experiment 1's
loader, calculates per-group counts and means and the requested differences,
selects the protein to plot, and writes the box plots, histogram or line plots and run
metadata. It also contains the comparison self-tests exposed through each
experiment script.

### General main PTDS time-point analysis

[`analyze_ptds_timepoints.py`](../experiments/analyze_ptds_timepoints.py)
compares 6, 24 and 48 hours within each cell line, drug or ordered combination,
and dose. It uses `data/01_sample_info.xlsx` and
`data/02_protein_intensity_matrix.xlsx`, not the reconstructed mtPTDS subset.
This is a separate exploratory analysis, not one of the four BT20 experiments:
unlike Experiments 2–4, it performs statistical tests and excludes no-drug
samples. Experiment 1 also imports its streaming matrix reader; it does not
run this general analysis when extracting data.

From `lean-time/experiments/`, for example:

```bash
conda activate proteintalks310
python analyze_ptds_timepoints.py \
    --metadata ../../PTV-1/data/01_sample_info.xlsx \
    --matrix ../../PTV-1/data/02_protein_intensity_matrix.xlsx \
    --cell-line HCC1143 --drug-type single --drug-id '#10' \
    --output-dir results/ptds_exploratory/ptds_hcc1143_abemaciclib
```

For combinations use `--drug-type combo --drug-id '#20' --drug2-id '#21'`.
IDs follow the order recorded in the sample metadata; doses remain separate.
Omit filters to analyze more conditions. Every run streams the large workbook,
and broad selections can require substantial memory, time and output space.
Start with a single cell line or drug. Use `--metadata` and `--matrix` for
alternative input paths.

The local metadata contains three treated sample IDs absent from the matrix
and one treated ID duplicated in the matrix. Selections including any of these
fail explicitly rather than guessing which profile to use. Check and resolve
the source identifiers before attempting a full-dataset run.

Outputs include `differential_proteins.csv.gz` with per-protein means, counts,
later-minus-earlier log2 changes, Welch p-values, BH q-values and significance;
`condition_summary.csv` with sample and test counts for all comparisons;
`selected_samples.csv` and `analysis_info.json` with run details; and
`timepoint_summary.png`. The original `matrix_row` identifies rows with repeated
protein IDs. Plot significance counts are protein-condition tests, not unique
proteins. For one condition, the second panel shows protein-level changes with
available means at both times; for multiple conditions it shows per-condition
medians. Boxes show medians and interquartile ranges, not confidence intervals.

The analysis uses log2 of positive protein intensities without imputation or
additional normalization. Missing and nonpositive values are excluded
protein-wise. At least two observations per time point and an estimable Welch
variance are needed for a p-value. Benjamini–Hochberg correction is applied
separately to testable proteins in each condition and time-pair, not across the
entire experiment. The default threshold is `--fdr 0.05`; optionally specify
`--min-log2-change` for a minimum absolute effect size.

Untreated/zero-dose rows are excluded. Tests are unpaired: the measurements are
destructive, even when replicate labels match between time points. These are
exploratory within-treatment comparisons, not vehicle-adjusted drug effects or
a direct test of single drugs versus combinations. No batch adjustment is
performed; small replicate counts and extensive missingness limit inference.

## Tests

From `lean-time/experiments/`, run the self-tests:

```bash
conda activate proteintalks310
python exp1_bt20_abemaciclib.py --self-test
python analyze_ptds_timepoints.py --self-test
python exp2_bt20_abemaciclib.py --self-test
python exp3_bt20_abemaciclib.py --self-test
python exp4_bt20_abemaciclib.py --self-test
```

Experiments 2–4 each invoke the same shared comparison tests. The Experiment 1
and general-analysis self-tests use synthetic data and mock Excel metadata
reading; they do not test the installed Excel reader.

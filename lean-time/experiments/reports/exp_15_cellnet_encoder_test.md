# Experiment 15: Frozen CellNet probes on Zhu and EMT RNA

## Target

Determine whether frozen pretrained CellNet embeddings contain information
that a simple classifier can use to distinguish RNA profiles from different
stimulation conditions and time points. This is a probe of encoded information,
not a model of individual-cell trajectories or proof of intrinsic dynamics.

We evaluate Zhu CD4 stimulation conditions both within donors and in held-out
donors, and EMT time/withdrawal categories both in held-out cell lines and
within the same cell line across independent experimental batches.

**Key results (balanced accuracy):** Zhu's held-out D4 test is **95.3%**
(three classes; chance 33.3%). EMT's mean across 12 inducer × held-out-line
tests is **17.4%**. The newer EMT within-line, cross-experiment test averages
**24.2%** across 16 directional tests (both EMT results use eight classes;
chance 12.5%). These tests use different labels, biological systems, samples
and split designs, so their percentages are not a like-for-like ranking.

## Methodology

### Phase 1: Frozen encoder and Zhu input

1. Select non-targeting-guide cells that pass the dataset's quality flag.
   Sample 100 per donor × condition, without replacement, using seed 0.
2. Align genes by Ensembl ID. Feed raw nonnegative UMI counts to the CellNet
   converter, which normalizes each cell to 10,000 counts, applies `log1p`,
   then maps expression and measurement masks to its fixed human gene layout.
3. Verify SHA-256 hashes for the pretrained checkpoint, configuration,
   vocabulary and layout. Load weights strictly, call evaluation mode, freeze
   parameters, and use inference mode.
4. Extract a **768-dimensional embedding per cell**. CellNet is not
   fine-tuned on this experiment.

Of 18,130 input gene IDs, 18,122 map to the CellNet layout. Unmapped genes do
not enter the layout; all supplied counts are used in library normalization.

### Phase 2: Building Classifier and baselines

A logistic regression predicts the condition from each embedding. Its
standardization is fit on the classifier's training cells, and its
regularization is fixed at C = 1; D3 was not used for hyperparameter tuning.

For comparison:

- **CellNet (target)**: input gene expression to the frozen CellNet encoder → embedding → classifier → predicted condition.
- **RNA baseline:** input the normalized expression value of each gene directly → classifier → predicted condition.
- **Technical baseline:** input three features per cell—sequencing run, total RNA counts, and number of detected genes → classifier → predicted condition.

### Zhu evaluation designs

`D1`–`D4` are **donors**, not time points. There are three condition labels:
Rest, Stim8hr and Stim48hr. Rest is unstimulated and is not established as
a 0 h measurement. `R2` denotes a sequencing run, not a time point.

| Analysis | Training | Validation | Testing | Labels |
|---|---|---|---|---|
| Main, different donors | D1 + D2: 600 cells | D3: 300 cells | D4: 300 cells | Rest, 8 h, 48 h |
| Additional binary, different donors | D3: 200 cells from R2 | None | D4: 200 cells from R2 | 8 h, 48 h |
| Additional binary, reversed | D4: 200 cells from R2 | None | D3: 200 cells from R2 | 8 h, 48 h |
| Same donor, added later | Per donor: 210 cells | Same donor: 60 cells | Same donor: 30 cells | Rest, 8 h, 48 h |

The two additional binary tests reuse cells from the main split and are not
independent replications. The previously shared table saying same-donor
testing was not performed described the earlier run, before the same-donor
analysis was added.

Balanced accuracy is the average of class-specific recalls; the random-guess
reference is 33.3% for three classes and 50% for two.

### Zhu same-donor evaluation

For each donor separately, randomly split the 100 selected cells in each
condition into 70 train, 20 validation and 10 test cells, using seed 0.
Each donor's classifier therefore trains on 210 cells and is evaluated on
60 validation and 30 test cells across the three conditions. CellNet stays
frozen, and logistic regression uses fixed C = 1; validation does not select
hyperparameters. The split assignments are saved in the sample metadata.

This is a random split of cells from the same donor and experimental samples,
not a donor, sample or sequencing-lane holdout. Each donor × condition has
one distinct lane, and that same lane appears in all three partitions. Cells
are not independent biological replicates; lane and condition remain
confounded. These tests reuse cells from the held-out-donor analyses and are
not independent replications of them.

### EMT input and evaluation

For each of three inducers, train a separate probe on three cell lines and
test on the held-out fourth, repeating for all four lines. Classes are `0d`,
`8h`, `1d`, `3d`, `7d`, and withdrawal labels `8h_rm`, `1d_rm`, `3d_rm`.
Withdrawal duration is not the same as elapsed time since treatment started.
The eight-class chance reference is 12.5%.

Sample up to 100 singlet cells per line × inducer × class, or all available
when fewer than 100, using seed 0. Map gene symbols to Ensembl IDs using GRCh38
release 98 only when unambiguous. Different source gene panels are aligned to
their union, and CellNet receives a source-specific visibility mask. Unmapped
genes still contribute to library normalization. The RNA baseline represents
genes absent from a panel as zero; the EMT technical baseline uses MULTI-seq
mix, library size and detected-gene count.

### EMT within-line, independent-experiment evaluation

For each cell line × inducer, train on the first independent time-course
experiment (Mix1/Mix2) and test on the second (Mix3a/Mix3b/Mix4a/Mix4b),
then reverse the direction. The `a`/`b` libraries from a plate stay together.
The [source paper's methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC7195456/)
describe the two independent time-course experiments and their plate/library
structure. This is a batch holdout within the same line and inducer, not a
held-out-line or held-out-donor test.

Sample up to 50 cells per line × inducer × class × independent experiment
(100 across both), seed 0. Only combinations containing all eight labels on
both sides are scored. A missing class excludes both directions for that
combination. The same frozen encoder, RNA and technical probes are used.
The two directions reuse the same experimental batches and are not independent
replications. Test mix categories are unseen by the technical probe's one-hot
encoder, so they are ignored; the technical baseline cannot rule out batch
effects.

## Materials

- **Data:** local Zhu 2025 human primary CD4+ T-cell Perturb-seq RNA
  [`smoke_20k` subset](/mnt/hbnas/home/cellweb/CellCodeSpace/data/zhu2025_cd4t/smoke_20k).
  Four donors × three conditions × 100 cells = 1,200 cells. Non-targeting
  guide refers to the genetic guide, not absence of stimulation.
- **EMT data:** [GSE147405 RNA time courses](../../datasets/emt_gse147405/)
  for A549, DU145, MCF7 and OVCA420 cells under EGF, TGFB1 or TNF. We used
  9,055 cells across 96 line × inducer × class groups (18–100 per group).
  Of 16,517 union features, 14,230 mapped to the CellNet layout.
- **EMT within-line run:** 8,698 sampled cells including excluded combinations;
  6,269 cells belong to the eight eligible line × inducer combinations. The
  same 14,230 of 16,517 union features map to CellNet.
- **Model:** [pretrained CellNet release](/mnt/hbnas/home/cellweb/CellCodeSpace/repos/CellNet),
  including its encoder weights, configuration, human vocabulary and layout.
  Published asset hashes are recorded in the results.
- **Code:** [15_cellnet_rna_time_probe.py](../../source/latent-vae/15_cellnet_rna_time_probe.py).
  The original Zhu run used GPU `cuda:6`; the 2026-12-08 rerun used `cuda:2`
  for Zhu and `cuda:3` for EMT. All used batch size 4, seed 0 and the existing
  CellNet Python environment. No model weights were modified. The EMT
  summary records the GTF and checkpoint hashes.

## Results

Balanced accuracy is the average recall across classes; it is not the
percentage of the embedding that represents time.

### Zhu: held-out donor

These are **four evaluation rows, not four conditions**. The first two use
the same D1 + D2 training set: D3 is the validation set and D4 is the test
set. The last two are separate, supplementary binary tests with different
training sets and no validation set.

| Evaluation | CellNet | RNA baseline | Technical baseline | Chance |
|---|---:|---:|---:|---:|
| D1/D2 → D3, three classes | 93.0% | 96.0% | 33.3% | 33.3% |
| D1/D2 → D4, three classes | 95.3% | 95.7% | 33.3% | 33.3% |
| D3 → D4, R2 8/48 h | 97.0% | 98.5% | 45.0% | 50.0% |
| D4 → D3, R2 8/48 h | 96.5% | 99.0% | 48.5% | 50.0% |

**CellNet accuracy for each true label** is shown below as correctly
classified cells / all evaluated cells with that label. This is the
class-specific recall, not the precision of predicted labels. A dash means
that label was not included in that evaluation.

| Training → evaluation | Rest | 8 h | 48 h | Balanced accuracy |
|---|---:|---:|---:|---:|
| D1/D2 → D3, validation | 92/100 (92%) | 87/100 (87%) | 100/100 (100%) | 93.0% |
| D1/D2 → D4, test | 94/100 (94%) | 92/100 (92%) | 100/100 (100%) | 95.3% |
| D3 → D4, binary test | — | 96/100 (96%) | 98/100 (98%) | 97.0% |
| D4 → D3, binary test | — | 99/100 (99%) | 94/100 (94%) | 96.5% |

For example, the **97.0%** D3 → D4 test averages only the 8 h and 48 h
recalls: (96% + 98%) / 2. Rest was not used. The separate D1/D2 → D4
three-class test includes Rest and averages (94% + 92% + 100%) / 3 = 95.3%.
Each class has the same number of cells here, so balanced accuracy also
equals the overall fraction of correctly classified cells.

For the main D4 CellNet test, rows are true labels and columns predicted labels:

| True | Rest | 8 h | 48 h |
|---|---:|---:|---:|
| Rest | 94 | 2 | 4 |
| 8 h | 1 | 92 | 7 |
| 48 h | 0 | 0 | 100 |

The probe can distinguish these labels in the selected cells, including a
donor excluded from the respective classifier fit. Direct RNA performs
similarly or better; these results do not demonstrate that CellNet improves
on the RNA baseline.

[Summary](../results/exp_15_cellnet/zhu_initial_20261207/summary.json) ·
[scores](../results/exp_15_cellnet/zhu_initial_20261207/scores.csv) ·
[predictions](../results/exp_15_cellnet/zhu_initial_20261207/predictions.csv) ·
[sample metadata](../results/exp_15_cellnet/zhu_initial_20261207/sample_metadata.csv)

The 2026-12-08 rerun reproduced the same scores and predictions; its outputs
are [here](../results/exp_15_cellnet/zhu_20261208/). The four identical
embeddings, predictions, metadata and scores files are shared via links;
each run retains its own summary.

### Zhu: same donor, random cell split

>If we look only at CellNet's frozen embedding, can a classifier distinguish the three labels for cells from one donor?

Each row uses a separate classifier for the indicated donor. Values are
balanced accuracy; the three-class chance reference is 33.3%.

| Donor | Split | CellNet | RNA | Technical |
|---|---|---:|---:|---:|
| D1 | Validation | 100.0% | 100.0% | 80.0% |
| D1 | Test | 100.0% | 100.0% | 83.3% |
| D2 | Validation | 100.0% | 100.0% | 75.0% |
| D2 | Test | 96.7% | 100.0% | 63.3% |
| D3 | Validation | 93.3% | 96.7% | 41.7% |
| D3 | Test | 96.7% | 100.0% | 50.0% |
| D4 | Validation | 100.0% | 100.0% | 51.7% |
| D4 | Test | 93.3% | 96.7% | 53.3% |

The corresponding **CellNet per-label recalls** are:

| Donor | Split | Rest | 8 h | 48 h |
|---|---|---:|---:|---:|
| D1 | Validation | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| D1 | Test | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| D2 | Validation | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| D2 | Test | 10/10 (100%) | 10/10 (100%) | 9/10 (90%) |
| D3 | Validation | 19/20 (95%) | 19/20 (95%) | 18/20 (90%) |
| D3 | Test | 9/10 (90%) | 10/10 (100%) | 10/10 (100%) |
| D4 | Validation | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| D4 | Test | 10/10 (100%) | 8/10 (80%) | 10/10 (100%) |

These are results from one seeded split, with only 30 test cells per donor.
The technical baseline, which uses sequencing run, library size and detected
genes but not lane, is also well above chance for several donors. High
accuracy cannot be attributed solely to biological time/state information.

[Summary](../results/exp_15_cellnet/zhu_same_donor_20261208/summary.json) ·
[scores and confusion matrices](../results/exp_15_cellnet/zhu_same_donor_20261208/scores.csv) ·
[predictions](../results/exp_15_cellnet/zhu_same_donor_20261208/predictions.csv) ·
[split assignments](../results/exp_15_cellnet/zhu_same_donor_20261208/sample_metadata.csv) ·
[run log](../results/exp_15_cellnet/zhu_same_donor_20261208/run.log)

### EMT: held-out cell line

Each value is the balanced accuracy for one inducer and held-out line:

| Inducer | Held-out line | CellNet | RNA | Technical |
|---|---|---:|---:|---:|
| EGF | A549 | 17.6% | 18.2% | 14.0% |
| EGF | DU145 | 13.1% | 15.5% | 16.5% |
| EGF | MCF7 | 13.4% | 16.1% | 16.1% |
| EGF | OVCA420 | 14.2% | 15.8% | 13.5% |
| TGFB1 | A549 | 30.8% | 41.5% | 17.0% |
| TGFB1 | DU145 | 15.4% | 28.9% | 16.2% |
| TGFB1 | MCF7 | 14.4% | 14.4% | 12.9% |
| TGFB1 | OVCA420 | 13.3% | 31.0% | 12.0% |
| TNF | A549 | 21.9% | 30.4% | 13.4% |
| TNF | DU145 | 19.8% | 17.5% | 14.0% |
| TNF | MCF7 | 12.9% | 20.9% | 14.4% |
| TNF | OVCA420 | 22.0% | 22.8% | 14.6% |

The unweighted mean of the four held-out-line scores is **14.6% for EGF**,
**18.5% for TGFB1** and **19.1% for TNF**; averaging all 12 scores gives
**17.4%**. These are descriptive means, not confidence intervals or
significance tests. The RNA baseline is higher in most folds.

[EMT summary](../results/exp_15_cellnet/emt_20261208/summary.json) ·
[scores and confusion matrices](../results/exp_15_cellnet/emt_20261208/scores.csv) ·
[predictions](../results/exp_15_cellnet/emt_20261208/predictions.csv) ·
[sample metadata](../results/exp_15_cellnet/emt_20261208/sample_metadata.csv) ·
[gene panels](../results/exp_15_cellnet/emt_20261208/gene_panels.npz) ·
[run log](../results/exp_15_cellnet/emt_20261208/run.log)

### EMT: same cell line, independent experimental batch

Each row trains and tests within the indicated line and inducer. E1 and E2
are the independent experiments described above. All rows are eight-class
balanced accuracy; chance is 12.5%.

| Line | Inducer | Train → test | CellNet | RNA | Technical |
|---|---|---|---:|---:|---:|
| A549 | EGF | E1 → E2 | 26.5% | 26.3% | 13.8% |
| A549 | EGF | E2 → E1 | 23.8% | 23.3% | 13.8% |
| DU145 | EGF | E1 → E2 | 16.3% | 18.8% | 13.8% |
| DU145 | EGF | E2 → E1 | 16.5% | 16.8% | 9.8% |
| MCF7 | EGF | E1 → E2 | 12.3% | 20.3% | 13.8% |
| MCF7 | EGF | E2 → E1 | 15.5% | 15.5% | 10.3% |
| OVCA420 | EGF | E1 → E2 | 21.0% | 22.8% | 12.0% |
| OVCA420 | EGF | E2 → E1 | 24.1% | 23.1% | 11.9% |
| DU145 | TGFB1 | E1 → E2 | 35.0% | 44.5% | 16.5% |
| DU145 | TGFB1 | E2 → E1 | 27.5% | 37.8% | 14.3% |
| A549 | TNF | E1 → E2 | 32.8% | 38.3% | 14.8% |
| A549 | TNF | E2 → E1 | 39.3% | 38.5% | 13.5% |
| DU145 | TNF | E1 → E2 | 24.0% | 23.5% | 13.0% |
| DU145 | TNF | E2 → E1 | 23.5% | 24.3% | 11.0% |
| MCF7 | TNF | E1 → E2 | 22.2% | 27.5% | 14.5% |
| MCF7 | TNF | E2 → E1 | 26.9% | 18.1% | 10.3% |

Across the 16 directional scores, the unweighted means are **24.2% CellNet**,
**26.2% RNA**, and **12.9% technical**. These descriptive means cover only
eight eligible combinations, not all twelve; they are not uncertainty estimates
or evidence that CellNet improves over RNA.

Both directions for four combinations are excluded because labels are absent:

| Line | Inducer | Missing in E1 | Missing in E2 |
|---|---|---|---|
| A549 | TGFB1 | `3d_rm` | — |
| MCF7 | TGFB1 | `3d_rm` | `7d` |
| OVCA420 | TGFB1 | `7d`, `1d_rm` | — |
| OVCA420 | TNF | `3d_rm` | — |

[Summary and exclusions](../results/exp_15_cellnet/emt_within_line_20261208/summary.json) ·
[scores and confusion matrices](../results/exp_15_cellnet/emt_within_line_20261208/scores.csv) ·
[predictions](../results/exp_15_cellnet/emt_within_line_20261208/predictions.csv) ·
[sample metadata](../results/exp_15_cellnet/emt_within_line_20261208/sample_metadata.csv) ·
[run log](../results/exp_15_cellnet/emt_within_line_20261208/run.log)

## Limitations

- The selected cells occupy one distinct sequencing lane for each
  donor × condition. Lane and condition are confounded, including in the
  same-run R2 test. The technical baseline cannot exclude lane effects.
- D1/D2 Stim48hr is also confounded with sequencing run in the main training
  split. Rest differs in stimulation as well as time.
- This is a small exploratory subset of four donors; cells within a donor/lane
  are not independent donor-level replications. CellNet pretraining overlap is
  unknown. No permutation test or independent-dataset validation was run.
- Accuracy is evidence of predictability in this dataset, not the percentage
  of latent variance due to time or a causal estimate of biological change.
- EMT weak cross-line classification does not prove that the encoder lacks
  state information. Biological responses may differ by line, and a linear
  probe may not transfer. Labels mix stimulation and withdrawal histories.
- EMT has only four held-out lines per inducer; cells from the same
  experimental sample are not independent biological replicates. No
  permutation test, confidence interval or independent validation was run.
- EMT sequencing mix and source panel can correlate with conditions. Panel
  absence may reflect filtering rather than assay design; the RNA baseline
  treats absent genes as zero, while CellNet receives a visibility mask.
  Neither the technical baseline nor the mask rules out confounding.
- In the within-line test, E1/E2 are two batches, not independent samples per
  cell. The source panels were filtered using cells from both batches before
  this split. Batch effects and treatment history remain possible explanations
  for predictability; this test does not establish a causal or continuous
  biological trajectory. No uncertainty intervals or permutation test were
  computed.

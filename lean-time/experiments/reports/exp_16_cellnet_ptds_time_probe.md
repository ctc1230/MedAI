# Experiment 16: Frozen CellNet probe on PTDS proteins

## Target

Explore whether a frozen, RNA-pretrained CellNet encoder produces features
from which a linear classifier can identify PTDS time labels. This is an
out-of-distribution protein-input experiment, not evidence that the encoder
was pretrained on proteomics or that it reconstructs individual trajectories.

## Methodology

Use step-1 drug-treated PTDS profiles at 6, 24 and 48 h. Each profile is a
replicate average for a cell line, treatment, time and instrument. Within
each line, train on the existing training conditions and score the held-out
validation and test conditions. The splits keep each cell-line × treatment
condition together; held-out conditions need not imply unseen drug
ingredients or independent experimental batches.

Map the source gene-symbol component of each `UNIPROT_GENE` protein key to
an unambiguous human GTF gene ID and the CellNet layout. Exclude ambiguous,
duplicate and unmapped genes and record every decision. The UniProt-to-gene
association itself is not independently verified.

Undo the step-1 per-protein z-score, exponentiate centered log2 intensities,
normalize over all observed proteins per profile to 10,000, and apply `log1p`.
Pass mapped genes and per-profile measurement masks to CellNet. These values
are protein-derived, not RNA counts; the model is used outside its training
distribution. Verify the pretrained release hashes, load its checkpoint,
freeze the encoder and fit a fixed-C logistic classifier to its embeddings.

Compare against mapped proteins and their measurement masks, all prepared
proteins and masks, PCA of mapped proteins, and a technical baseline of
instrument plus observed-protein count. Imputation, scaling, PCA and classifier
fitting use only the given line's training conditions; the earlier step-1
processing was fitted on PTDS training data across lines.

## Materials

- [Step-1 prepared data](../results/exp_00_to_05_latent_vae_20261201/work_single/).
- [CellNet release](/mnt/hbnas/home/cellweb/CellCodeSpace/repos/CellNet)
  and a human GTF annotation.
- [Experiment script](../../source/latent-vae/16_cellnet_ptds_time_probe.py)
  and its [usage instructions](../../source/latent-vae/README.md#frozen-cellnet-ptds-protein-probe).

## Results

The full run used 6,003 PTDS profiles across 18 lines: 4,782 training, 612
validation and 609 test profiles. The test set contains 168 held-out
cell-line × treatment conditions and 207, 203 and 199 profiles for 6, 24
and 48 h, respectively. Of 2,522 protein keys, 2,486 mapped; 33 had missing
or ambiguous GTF symbols, two mapped to a duplicated gene, and one was absent
from CellNet's layout.

The table gives **unweighted means across cell lines** of their held-out test
balanced accuracies. Each line's score averages the recall for its three time
classes; chance is 33.3%.

| Features | Mean | Range across lines |
|---|---:|---:|
| CellNet embedding | 76.9% | 57.6–89.7% |
| Mapped proteins + mask | 92.3% | 79.2–100.0% |
| All prepared proteins + mask | 91.8% | 78.8–100.0% |
| PCA of mapped proteins + mask | 71.8% | 44.4–95.8% |
| Instrument + protein coverage | 39.3% | 27.8–48.5% |

CellNet was above the 33.3% chance reference in all 18 lines, while the
mapped-protein baseline was higher than CellNet in every line. This indicates
that these protein-derived embeddings retain predictive information for the
chosen split, but does not show that CellNet improves on direct protein
features. The technical baseline is above chance on average and does not
include all potential confounders.

| Cell line | CellNet | Mapped proteins | Technical |
|---|---:|---:|---:|
| BT20 | 77.8% | 94.4% | 38.9% |
| BT549 | 87.5% | 95.8% | 37.5% |
| DU4475 | 89.7% | 100.0% | 45.2% |
| HCC1143 | 77.8% | 96.3% | 37.0% |
| HCC1187 | 78.6% | 88.1% | 47.6% |
| HCC1395 | 72.2% | 93.0% | 41.3% |
| HCC1806 | 76.4% | 96.8% | 34.6% |
| HCC1937 | 77.8% | 87.7% | 45.4% |
| HCC38 | 70.4% | 88.9% | 48.1% |
| HCC70 | 77.1% | 90.9% | 40.5% |
| HS578T | 75.6% | 93.3% | 33.3% |
| MCF7 | 57.6% | 81.8% | 48.5% |
| MDA-MB-231 | 79.2% | 100.0% | 41.7% |
| MDA-MB-436 | 66.7% | 79.2% | 37.5% |
| MDA-MB-453 | 69.0% | 93.9% | 33.0% |
| MDA-MB-453(ATCC) | 85.6% | 92.6% | 35.6% |
| MDA-MB-468 | 81.8% | 93.9% | 33.3% |
| T47D | 83.3% | 94.4% | 27.8% |

The run used the CellNet environment, GPU `cuda:2`, batch size 4, the
release-98 human GTF. The stored outputs include
the verified asset hashes, profiles, per-protein mapping, embeddings,
per-line validation/test scores, confusion matrices and predictions:

[Summary](../results/exp_16_cellnet_ptds_20261208/summary.json) ·
[scores](../results/exp_16_cellnet_ptds_20261208/scores.csv) ·
[predictions](../results/exp_16_cellnet_ptds_20261208/predictions.csv) ·
[profile metadata](../results/exp_16_cellnet_ptds_20261208/profile_metadata.csv) ·
[mapping](../results/exp_16_cellnet_ptds_20261208/protein_gene_mapping.csv) ·
[run log](../results/exp_16_cellnet_ptds_20261208/run.log).

## Limitations

The protein-to-RNA input adaptation is unvalidated and loses unmapped and
ambiguous proteins. The fixed source-symbol mapping may contain annotation
errors. Sample handling, instrument, treatment, and missingness may
confound time; the technical baseline does not rule out all such effects.
Replicate-averaged bulk profiles are not individual cells, and a classifier
score does not establish a causal or continuous biological trajectory.
Held-out conditions can share drug ingredients, and the same treatment
condition contributes several time/instrument profiles, which are not
independent treatment-level replicates. No permutation test or uncertainty
interval was computed. The PCA and CellNet representations have
different dimensions and preprocessing, so these are practical baselines,
not an isolated test of encoder architecture.

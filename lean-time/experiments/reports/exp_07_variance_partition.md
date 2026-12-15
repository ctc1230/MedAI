# Experiment 07: Protein variance partition

## Target
Describe how much protein variation is associated with time, treatment,
cell line and instrument.

## Methodology
For each protein, fit sequential terms: instrument, cell line, drug, time,
time × cell line, time × drug, and residual. Compare total time-related share
with time labels shuffled within condition.

## Materials
6,093 averaged PTDS profiles, 18 lines, 2,522 proteins, three permutations.
Script: [07_variance_partition.py](../../source/latent-vae/07_variance_partition.py).

## Results
Mean time-related share was 0.0412; the permutation-reference mean was 0.0304.
Mean cell-line share was 0.4699 and residual share 0.3518. The variance-weighted
time-associated share was 0.0087 for PCs 1–10 and 0.0446 for PCs 11–50.
[Detailed output](../results/exp_07_09_10_variance_drift_classifier_20261203/exp07/variance_partition/variance_partition.txt).

## Limitations
Shares depend on factor order and describe association, not causation or
state displacement. Only three permutations were run; shuffling can disrupt
instrument structure, so the difference from the null is not definitive.

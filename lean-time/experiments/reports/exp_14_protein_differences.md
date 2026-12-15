# Experiment 14: All-protein treated/control differences

## Target
Extend the experiment-13 treated versus control comparison to all proteins
available in each dataset.

## Methodology
For each protein, line, instrument, time and drug, subtract the control
median log2 intensity from the treated median. Report the median of absolute
differences across matched comparisons, their count, signed median and
additional descriptive statistics. PTDS uses single-batch untreated controls;
mtPTDS uses inferred time-matched `blk`.

## Materials
Converted raw PTDS and mtPTDS matrices; script
[14_protein_treated_control.py](../../source/latent-vae/14_protein_treated_control.py).

## Results
The combined table contains 5,700 unique protein keys. PTDS has 5,166 proteins
with at least one matched comparison; mtPTDS has 3,502. Restricting to at least
100 comparisons per protein, the median of protein-level median absolute
differences is 0.352 for 4,908 PTDS proteins and 0.293 for 2,716 mtPTDS
proteins.
[All-protein table](../results/exp_14_protein_treated_control_20261207/all_proteins_comparison.csv)
and [summary](../results/exp_14_protein_treated_control_20261207/summary.json).

## Limitations
The 100-comparison cutoff is descriptive, not a significance threshold.
Comparisons reuse controls and are not independent; raw intensities include
technical effects. `blk` is not a confirmed untreated control.

# Experiment 13: Raw log2 protein trajectories

## Target
Display treated and untreated protein intensities over time without taking
distances or subtracting a baseline.

## Methodology
Take log2 of positive step-00 intensities without step-01 centering. Within
each dataset show individual measurements and time-wise medians separately by
cell line × instrument × drug, alongside matching controls when present.

## Materials
Converted PTDS/mtPTDS; three reproducibly selected proteins RPL23, PGD and
CPNE8; script [13_raw_intensity_trajectories.py](../../source/latent-vae/13_raw_intensity_trajectories.py).

## Results
Plots cover 2,168 PTDS and 280 mtPTDS treated conditions.
[PTDS PDF](../results/exp_13_raw_intensity_trajectories_20261207/PTDS_trajectories.pdf),
[mtPTDS PDF](../results/exp_13_raw_intensity_trajectories_20261207/mtPTDS_trajectories.pdf),
[page index](../results/exp_13_raw_intensity_trajectories_20261207/plot_index.csv),
and [values](../results/exp_13_raw_intensity_trajectories_20261207/time_summary.csv).

## Limitations
These three proteins are not representative of the whole proteome. Intensities
can include loading and technical effects. mtPTDS `blk` is inferred and
technical replicates need not be independent.

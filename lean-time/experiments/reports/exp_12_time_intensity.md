# Experiment 12: Condition-start time intensity plots

## Target
Visualize individual proteins and profile coverage over time, generally
relative to each condition's own starting profile.

## Methodology
Use centered step-01 log2 intensities. In relative mode subtract each PTDS
condition's earliest available time; for mtPTDS use line × instrument 0 h
DMSO where available. Plot per-profile points, medians, IQRs, and Spearman
time trends. Absolute mode shows centered log2 levels.

## Materials
Step-01 `work_single` profiles and script
[12_plot_time_intensity.py](../../source/latent-vae/12_plot_time_intensity.py).
The archived results are the default real-data validation run of 4 December.

## Results
The run processed 6,093 PTDS and 2,205 mtPTDS profiles.
[PTDS overview](../results/exp_12_time_intensity_validation_20261204/PTDS_overview.png)
and [mtPTDS overview](../results/exp_12_time_intensity_validation_20261204/mtPTDS_overview.png)
show distance and profile-level measured-protein counts.
The [PTDS trend table](../results/exp_12_time_intensity_validation_20261204/PTDS_time_trend.csv)
and [mtPTDS trend table](../results/exp_12_time_intensity_validation_20261204/mtPTDS_time_trend.csv)
give descriptive correlations.

## Limitations
Some PTDS conditions start later than 6 h, and single-time conditions have no
relative trajectory. If mtPTDS baseline is missing the script falls back to a
condition's first time. Coverage counts measured proteins in the profile, not
the intersection with baseline. Trends pool conditions and are descriptive;
`blk` is an inferred control.

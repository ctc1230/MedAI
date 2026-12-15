# Experiment 11: Trajectories from untreated start

## Target
Visualize how treated and untreated protein profiles differ from the
line-matched untreated starting profile over time.

## Methodology
Undo step-01 protein scaling while retaining sample centering. Subtract the
same line × instrument untreated 6 h baseline in PTDS or 0 h DMSO in mtPTDS.
Plot profile RMS, RMS after averaging condition-series changes, selected
protein curves and a heatmap.

## Materials
Step-01 `work_single` profiles and script
[11_time_trajectories.py](../../source/latent-vae/11_time_trajectories.py).
The archived plots are the real-data validation run from 4 December 2026.

## Results
The run included 5,493 PTDS profiles and all 2,205 mtPTDS profiles; 600 PTDS
profiles lacked a same-line/instrument untreated baseline and were excluded.
See the [summary](../results/exp_11_time_trajectories_validation_20261204/summary.txt),
[distance overview](../results/exp_11_time_trajectories_validation_20261204/fig1_distance_from_baseline.png)
and [heatmap](../results/exp_11_time_trajectories_validation_20261204/fig3_heatmap.png).

## Limitations
Treated minus earliest untreated combines culture drift and treatment-related
change; it is not time-matched drug effect. The “shared” aggregate weights
line × instrument × treatment series, not lines equally, and series-based
intervals assume independence. `blk` is an inferred control.

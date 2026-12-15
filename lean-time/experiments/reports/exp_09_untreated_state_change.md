# Experiment 09: Untreated state change

## Target
Describe how untreated PTDS protein profiles change between 6, 24 and 48 h,
and compare changes with a replicate-scatter-based noise estimate.

## Methodology
Rebuild individual normalized controls and verify their averages against
step 01. Compare group means within cell line × instrument × control batch,
average matched blocks within each line, and bootstrap cell lines. Estimate
noise per protein from replicate variance and counts.

## Materials
730 untreated samples, 18 cell lines, 2,522 proteins; 1,000 line bootstraps.
Script: [09_untreated_state_change.py](../../source/latent-vae/09_untreated_state_change.py).

## Results
| Interval | Median line RMS | Median estimated noise RMS | Median excess RMS |
|---|---:|---:|---:|
| 6 → 24 h | 0.429 | 0.471 | 0.000 |
| 24 → 48 h | 0.386 | 0.393 | 0.000 |
| 6 → 48 h | 0.455 | 0.427 | 0.128 |

Values are protein-standardized units. RMS of the across-line mean change is
0.135, 0.128 and 0.168 respectively.
[Updated run](../results/exp_07_09_10_variance_drift_classifier_20261203/exp09/summary.json);
[earlier figure](../results/exp_07_09_10_variance_drift_classifier_20261203/exp09_initial_20261203/untreated_state_change_summary.png).

## Limitations
Excess is descriptive, not a significance test. Replicate dependence and
unrecorded plate/run effects make the noise estimate uncertain; the bootstrap
does not include within-line measurement uncertainty. The earlier figure
predates the noise-estimate addition.

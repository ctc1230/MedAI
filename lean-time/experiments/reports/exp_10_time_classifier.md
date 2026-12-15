# Experiment 10: Time classifier on unseen cell lines

## Target
Test whether PTDS time labels can be predicted for a cell line not used to
fit the classifier, separately for untreated and treated samples.

## Methodology
Use individual profiles and leave one line out. Compare protein classifiers
with a technical-only baseline and time-label shuffles within design blocks;
fit classification preprocessing within each outer fold.

## Materials
730 untreated and 13,817 treated samples, 18 lines, 2,522 selected proteins;
50 permutations per mode. Script:
[10_untreated_time_classifier.py](../../source/latent-vae/10_untreated_time_classifier.py).

## Results
| Mode | Balanced accuracy | Shuffled mean | Technical-only |
|---|---:|---:|---:|
| Untreated | 0.528 | 0.322 | 0.320 |
| Treated | 0.626 | 0.335 | 0.339 |

Chance is 0.333. See [untreated](../results/exp_07_09_10_variance_drift_classifier_20261203/exp10_untreated/summary.json)
and [treated](../results/exp_07_09_10_variance_drift_classifier_20261203/exp10_treated/summary.json).

## Limitations
The protein set was selected globally and untreated input was globally centered
before fold-local steps. The null uses fixed C rather than repeating observed
hyperparameter selection; reported permutation p-values are approximate.
Unrecorded plate/run effects and unknown replicate dependence remain.

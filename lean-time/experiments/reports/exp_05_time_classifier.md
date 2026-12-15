# Experiment 05: PTDS time classifier

## Target
Compare how well protein features classify PTDS profiles as 6, 24 or 48 h.

## Methodology
Train logistic regression on the condition-split PTDS training set; select its
regularization on validation and report test performance. Compare prepared
proteins plus mask, PCA-10, and cell-line/instrument features.

## Materials
Single-control PTDS treated profiles. Script:
[05_time_classifier.py](../../source/latent-vae/05_time_classifier.py).

## Results
| Features | PTDS test balanced accuracy | Held-out-line balanced accuracy |
|---|---:|---:|
| Proteins + mask | 0.875 | 0.643 |
| PCA-10 | 0.367 | 0.340 |
| Cell line + instrument | 0.340 | Not reported |

Chance is 0.333. The held-out-line check uses train+validation data; it is not
the same evaluation as the condition-held-out test. The results were rerun
after removing the model-based comparisons.
[Full results](../results/exp_00_to_05_latent_vae_20261201/work_single/time_classifier/time_classifier.txt).

## Limitations
Preparation was not fitted independently inside each held-out-line fold.
Accuracy can reflect technical structure and does not prove biological
time-dependent state change.

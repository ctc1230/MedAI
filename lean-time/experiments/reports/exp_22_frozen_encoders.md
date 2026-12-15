# Experiment 22: Frozen encoder comparison

Held-out balanced accuracy using frozen encoders and logistic regression.
PTDS and EMT values are **unweighted means across folds**; ranges are not
confidence intervals. [Methods, provenance and model inventory](exp_22_frozen_encoders_details.md).

## Test design

| Dataset | Labels | Train → test | Folds | Chance |
|---|---|---|---:|---:|
| Zhu | 8 h, 48 h | D3 → D4; D1/D2 exploratory | 3 | 50% |
| PTDS | 6, 24, 48 h | Same line; held-out treatment conditions | 18 | 33.3% |
| EMT | 0 d, 8 h, 1 d, 3 d, 7 d | Same line and inducer; held-out batch | 20 directions | 20% |

In the EMT graph, E1 and E2 denote the two experimental batches.

## Zhu: balanced accuracy

| D3 → | scOntoFM | CellNet | RNA | Technical |
|---|---:|---:|---:|---:|
| D4 | 92.0% | 97.0% | 98.5% | 45.0% |
| D1 | 92.0% | 94.5% | 97.0% | 46.0% |
| D2 | 98.0% | 99.5% | 100.0% | 53.5% |

![Zhu model comparison](../results/exp_22_scontofm_matched_20261215/zhu/balanced_accuracy.png)

**D3 → D4 per-time recall** (100 cells per time point):

| Representation | 8 h | 48 h |
|---|---:|---:|
| scOntoFM | 91% | 93% |
| CellNet | 96% | 98% |
| RNA | 98% | 99% |
| Technical | 21% | 69% |

## PTDS: balanced accuracy

| Representation | Mean | Min–max across 18 lines |
|---|---:|---:|
| OmicsFM | 47.1% | 29.2%–71.4% |
| CellNet | 76.9% | 57.6%–89.7% |
| Protein + mask | 92.3% | 79.2%–100.0% |
| Technical | 39.3% | 27.8%–48.5% |

![PTDS model comparison](../results/exp_22_omicsfm_ptds_20261215/test_balanced_accuracy.png)

**Mean per-time recall across lines:**

| Representation | 6 h | 24 h | 48 h |
|---|---:|---:|---:|
| OmicsFM | 51.4% | 40.7% | 49.2% |
| CellNet | 85.6% | 70.9% | 74.1% |
| Protein + mask | 95.4% | 86.3% | 95.2% |
| Technical | 43.6% | 54.8% | 19.4% |

## EMT: balanced accuracy

| Representation | Mean | Min–max across 20 directions |
|---|---:|---:|
| scOntoFM | 30.4% | 17.2%–51.6% |
| CellNet | 37.4% | 19.2%–66.5% |
| RNA | 38.8% | 23.6%–74.4% |
| Technical | 20.6% | 15.6%–26.8% |

![EMT model comparison](../results/exp_22_scontofm_matched_20261215/emt/balanced_accuracy.png)

**Mean per-time recall across directions:**

| Representation | 0 d | 8 h | 1 d | 3 d | 7 d |
|---|---:|---:|---:|---:|---:|
| scOntoFM | 40.9% | 27.2% | 24.9% | 31.2% | 27.6% |
| CellNet | 50.9% | 34.0% | 34.4% | 33.6% | 33.9% |
| RNA | 55.0% | 38.4% | 29.8% | 38.4% | 32.3% |
| Technical | 17.9% | 23.9% | 15.4% | 24.3% | 21.6% |

[Zhu scores and recalls](../results/exp_22_scontofm_matched_20261215/zhu/) ·
[PTDS scores and recalls](../results/exp_22_omicsfm_ptds_20261215/) ·
[EMT scores and recalls](../results/exp_22_scontofm_matched_20261215/emt/)

## Important limitations

- Zhu time and sequencing lane are confounded. D1/D2 are exploratory.
- EMT directions reuse batches; four directions lack a required class.
- PTDS profiles are replicate averages; earlier preparation used shared line
  statistics. CellNet's protein input is outside its RNA training domain.
- OmicsFM uses one stochastic protein subsample and reuses earlier training
  embeddings whose source matrix hash was not recorded.
- Preprocessing differs across models; label predictability does not establish
  biological causation or individual-cell trajectories.

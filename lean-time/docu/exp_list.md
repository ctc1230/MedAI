# Latent-state experiment overview

This list summarizes the numbered latent-state experiments. See the
[experiment report index](../experiments/reports/README.md) for detailed
methods, results and limitations.

## Data preparation and initial PTDS analyses

| Experiment | Purpose and main result |
|---|---|
| [00](../experiments/reports/exp_00_conversion.md) | Converted PTDS and mtPTDS spreadsheets into protein matrices and metadata. |
| [01](../experiments/reports/exp_01_preparation.md) | Prepared normalized, replicate-averaged profiles and train/test splits. |
| 02–04 | Earlier AE/VAE experiments; their scripts and results were later removed at the user's request. |
| [05](../experiments/reports/exp_05_time_classifier.md) | PTDS time classification: proteins gave 87.5% test balanced accuracy; PCA-10 gave 36.7%. |
| [06](../experiments/reports/exp_06_omicsfm.md) | Frozen OmicsFM validation: 45.7%, versus approximately 85.4% for prepared proteins. Validation only. |
| [07](../experiments/reports/exp_07_variance_partition.md) | Partitioned protein variance by factors. Cell line explained a much larger share than time-related terms; results depend on model order. |
| [08](../experiments/reports/exp_08_intrinsic_drift.md) | Proposed analysis of untreated drift. No verified real-data run. |
| [09](../experiments/reports/exp_09_untreated_state_change.md) | Compared untreated profiles over time against estimated replicate noise. Some 6–48 h change exceeded the estimated noise, descriptively. |
| [10](../experiments/reports/exp_10_time_classifier.md) | Predicted PTDS time on held-out cell lines: 52.8% untreated, 62.6% treated, versus 33.3% chance. Preprocessing limitations apply. |

## Protein-change visualization

| Experiment | Purpose and main result |
|---|---|
| [11](../experiments/reports/exp_11_time_trajectories.md) | Visualized profiles relative to an untreated starting point. Changes combine treatment effects and background drift. |
| [12](../experiments/reports/exp_12_time_intensity.md) | Plotted protein changes generally relative to each condition's starting point; trends were descriptive. |
| [13](../experiments/reports/exp_13_raw_intensity.md) | Plotted raw log2 intensities over time for three selected proteins. |
| [14](../experiments/reports/exp_14_protein_differences.md) | Extended treated-versus-control comparisons across available PTDS and mtPTDS proteins. |

## CellNet and PCA

| Experiment | Purpose and main result |
|---|---|
| [15](../experiments/reports/exp_15_cellnet_encoder_test.md) | Tested frozen CellNet embeddings with logistic regression on Zhu and EMT RNA. Zhu's held-out-donor three-class score was 95.3%; EMT results were lower under different split designs. |
| [16](../experiments/reports/exp_16_cellnet_ptds_time_probe.md) | Applied RNA-pretrained CellNet to PTDS protein inputs. Mean held-out-condition balanced accuracy: 76.9% CellNet, 92.3% direct protein. Protein input is outside CellNet's training domain. |
| [17](../experiments/reports/exp_17_zhu_cellnet_pca.md) | Fitted PCA on Zhu donor D3's CellNet embeddings and projected other donors. The 8 h and 48 h groups were visibly separated, with some overlap. |
| [18](../experiments/reports/exp_18_zhu_pca_distributions.md) | Tested two-PC distribution classifiers. On D4, Gaussian and KDE models scored 90.5% and 91.0% balanced accuracy; 768D logistic regression scored 97.0%. |
| [19](../experiments/reports/exp_19_zhu_rna_cellnet_pca.md) | Compared Zhu RNA PCA with CellNet PCA. Both separated the labels; on D4, the two-PC Gaussian scored 97.5% RNA versus 90.5% CellNet. |
| [20](../experiments/reports/exp_20_ptds_emt_pca.md) | Applied the two-PC distribution approach to PTDS and EMT, including cross-line and cross-inducer tests. Performance was generally weaker and varied by setting. |
| [21](../experiments/reports/exp_21_other_pcs.md) | Examined individual and cumulative PCs using the existing Zhu, PTDS and EMT splits, and compared them with full-feature classifiers. |
| [22](../experiments/reports/exp_22_frozen_encoders.md) | Compared frozen OmicsFM on PTDS and scOntoFM on Zhu and EMT against CellNet and direct-input baselines; inventoried other local encoders. |

These experiments test associations with recorded labels, not direct
observation of individual-cell trajectories. In Zhu, time and sequencing
lane are confounded; PTDS and EMT also have preprocessing, batch and
experimental-design limitations.

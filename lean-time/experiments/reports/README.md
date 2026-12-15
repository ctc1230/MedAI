# Latent-state experiment reports

Reports use the same structure: target, methodology, materials, results, and
limitations. Experiments 00 and 01 are preparation steps; 08 has no verified
real-data run. Experiments 11 and 12 are exploratory validation runs.

| Experiment | Report |
|---|---|
| 00 | [Excel conversion](exp_00_conversion.md) |
| 01 | [Data preparation](exp_01_preparation.md) |
| 05 | [Time classifier](exp_05_time_classifier.md) |
| 06 | [OmicsFM validation](exp_06_omicsfm.md) |
| 07 | [Variance partition](exp_07_variance_partition.md) |
| 08 | [Intrinsic drift proposal](exp_08_intrinsic_drift.md) |
| 09 | [Untreated state change](exp_09_untreated_state_change.md) |
| 10 | [Unseen-line time classifier](exp_10_time_classifier.md) |
| 11 | [Untreated-start trajectories](exp_11_time_trajectories.md) |
| 12 | [Condition-start trajectories](exp_12_time_intensity.md) |
| 13 | [Raw intensity trajectories](exp_13_raw_intensity.md) |
| 14 | [All-protein treated/control differences](exp_14_protein_differences.md) |
| 15 | [Frozen CellNet Zhu and EMT RNA probes](exp_15_cellnet_encoder_test.md) |
| 16 | [Frozen CellNet PTDS protein probe](exp_16_cellnet_ptds_time_probe.md) |
| 17 | [Zhu CellNet embedding PCA](exp_17_zhu_cellnet_pca.md) |
| 18 | [Zhu PCA distribution classifiers](exp_18_zhu_pca_distributions.md) |
| 19 | [Zhu RNA versus CellNet PCA](exp_19_zhu_rna_cellnet_pca.md) |
| 20 | [PTDS and EMT input versus CellNet PCA](exp_20_ptds_emt_pca.md) |
| 21 | [Time information across PCs](exp_21_other_pcs.md) |
| 22 | [Frozen encoder comparison and inventory](exp_22_frozen_encoders.md) |

Experiments 00, 01 and 05 use the prepared data in
[`exp_00_to_05_latent_vae_20261201`](../results/exp_00_to_05_latent_vae_20261201/).
Experiments 07, 09 and 10 share
[`exp_07_09_10_variance_drift_classifier_20261203`](../results/exp_07_09_10_variance_drift_classifier_20261203/).
Experiment 06 is in
[`exp_06_omicsfm_validation_20261201`](../results/exp_06_omicsfm_validation_20261201/);
its old-name compatibility link preserves its virtual environment's absolute
paths. Earlier PTDS analyses, including the separately numbered BT20 series,
are grouped in [`ptds_exploratory`](../results/ptds_exploratory/).

Experiment 09's earlier and updated outputs are both in the shared 07/09/10
directory. The runs for experiments 15 and 17 are grouped in
[`exp_15_cellnet`](../results/exp_15_cellnet/) and
[`exp_17_zhu_cellnet_pca`](../results/exp_17_zhu_cellnet_pca/), respectively.
Each run keeps its own metadata and summary; identical initial Zhu data files
are links to the later copies.

Selected old-name symlinks remain for dependent paths, including experiment
07's inputs and the experiment 06 environment. Experiment 15/17 and PTDS old
links were removed. Moved-run metadata records the original input path in
`input_dir_at_execution` where its current `input_dir` was updated; historical
logs retain paths recorded at execution.

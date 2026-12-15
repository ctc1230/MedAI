# Experiment 01: Prepare protein profiles

## Target
Create consistent protein profiles and train/validation/test splits for the
latent-state experiments.

## Methodology
Split PTDS by cell line × treatment condition, log2-transform intensities,
center samples using PTDS-training anchors, average replicates within condition
× time × instrument, select proteins and scale with PTDS-training statistics.
Single-batch controls are used in the main `work_single` run.

## Materials
PTDS and mtPTDS converted data; script
[01_prepare.py](../../source/latent-vae/01_prepare.py).

## Results
The main prepared set contains 6,093 PTDS and 2,205 mtPTDS profiles, with
2,522 retained proteins. Observed-entry coverage is 83.3% in PTDS and 53.9%
in mtPTDS. PTDS profiles are split 4,862 train, 618 validation and 613 test.
See [preparation summary](../results/exp_00_to_05_latent_vae_20261201/work_single/prep_summary.txt).

## Limitations
Replicate averaging hides within-group variability; sample centering removes
global abundance shifts. mtPTDS is not used to fit preprocessing statistics.

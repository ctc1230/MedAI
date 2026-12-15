# Experiment 06: Frozen OmicsFM validation

## Target
Explore whether a pretrained proteomics OmicsFM representation contains PTDS
time-associated information.

## Methodology
Verify the pretrained checkpoint and ESMC cache, encode treated PTDS
train/validation profiles, then fit a fixed-C logistic classifier. Compare with
protein and instrument/cell-line baselines on the same validation split.

## Materials
Frozen proteomics OmicsFM checkpoint and prepared PTDS profiles; 4,782 train
and 612 validation profiles. Scripts:
[06_omicsfm_validation.py](../../source/latent-vae/06_omicsfm_validation.py)
for OmicsFM and
[06_raw_protein_validation.py](../../source/latent-vae/06_raw_protein_validation.py)
for the direct-feature baselines.

## Results
Validation balanced accuracy was 0.457 for OmicsFM, approximately 0.854 for
prepared proteins, and 0.344 for instrument plus cell line; chance was 0.333.
The PTDS test split was not evaluated.
[OmicsFM summary](../results/exp_06_omicsfm_validation_20261201/validation/validation_summary.json)
and [baseline comparison](../results/exp_06_omicsfm_validation_20261201/validation/raw_protein_validation_comparison.json).
Rerunning the baseline script in `proteintalks310` (scikit-learn 1.7.2) reproduces
the comparison file exactly; scikit-learn 1.9.1 gives 0.855 instead of 0.854 for
proteins with mask, because the solver converges slightly differently.

## Limitations
This is validation-only, with one sampled encoding pass and at most 1,024
proteins per pass; it is not a final test-set comparison. A compatibility link
preserves the virtual environment's original path.

# Experiment 00: Convert input files

## Target
Convert the original proteomics Excel files into reusable, aligned matrices and
metadata for subsequent analyses. This is data preparation, not a model test.

## Methodology
Read the PTDS and mtPTDS tables, save samples × proteins matrices with protein
identifiers, and export metadata. PTDS duplicate sample columns use the first
copy; mtPTDS row order is checked because technical replicates reuse IDs.

## Materials
Original PTDS and mtPTDS supplementary spreadsheets; script
[00_convert_excel.py](../../source/latent-vae/00_convert_excel.py).

## Results
The converted matrices and metadata are in the shared
[converted directory](../results/exp_00_to_05_latent_vae_20261201/converted/).
They contain 5,585 PTDS protein keys and 3,631 mtPTDS keys, of which 3,516
are shared. Conversion alone produces no biological finding.

## Limitations
Matching depends on source identifiers and row order; converted intensities are
not yet normalized or quality filtered.

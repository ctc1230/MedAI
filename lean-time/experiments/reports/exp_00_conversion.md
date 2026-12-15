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

The PTDS matrix holds 16,266 sample columns and the metadata 15,073 rows.
15,070 columns match a metadata row; three metadata IDs (`2`, `3054`, `D791`)
have no matrix column. The other 1,196 columns are repeat runs named
`<Sample_ID>rep` (646 `D…rep`, 263 `B…rep`, 287 numeric). Each repeats a sample
that has metadata, but the repeats have no metadata row of their own, so step 01
keeps only the 15,070 matched columns.

## Limitations
Matching depends on source identifiers and row order; converted intensities are
not yet normalized or quality filtered. The 1,196 repeat runs are not used in
any later experiment.

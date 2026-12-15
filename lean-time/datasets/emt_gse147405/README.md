# Cook and Vanderhyden EMT time course

Source: [GEO GSE147405](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE147405)
and its [supplementary files](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE147nnn/GSE147405/suppl/).
Downloaded 2026-12-08.

This directory contains the 12 time-course UMI count matrices and corresponding
cell metadata tables for four cell lines and three inducers, plus the six
MULTI-seq barcode count and annotation pairs. The separate kinase inhibitor
screens and raw sequencing reads are not included. All data files are
unaltered, compressed GEO files.

All 36 gzip files passed `gzip -t`; the ordered cell IDs in each matrix
matched its metadata table. The 12 tables contain 53,290 unique cell IDs.
`SHA256SUMS` records hashes calculated locally after download; it is not an
independent publisher checksum.

The `Time` metadata distinguishes induction (`0d`, `8h`, `1d`, `3d`, `7d`)
from withdrawal (`8h_rm`, `1d_rm`, `3d_rm`). Verify the experimental design,
batch structure and biological controls before analysis.

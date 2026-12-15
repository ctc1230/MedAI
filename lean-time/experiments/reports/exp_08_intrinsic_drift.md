# Experiment 08: Intrinsic drift proposal

## Target
Ask whether untreated PTDS proteomes change over time, whether their change is
directional or shared across lines, and whether baseline drift affects apparent
drug-associated differences.

## Methodology
The script analyzes averaged untreated profiles, produces time-confounding
tables, within-line drift summaries, within-block shuffled-time references,
protein tests, and treated-versus-control comparisons.

## Materials
Prepared PTDS controls at 6/24/48 h; script
[08_intrinsic_drift.py](../../source/latent-vae/08_intrinsic_drift.py).

## Results
**No verified real-data run is available.** Synthetic results previously
reported for this script are not evidence about the real dataset. Experiment 09
was run instead to examine individual matched control samples.

## Limitations
The per-protein test does not adjust for instrument and batch. Averaged profiles
hide replicate variability; restricted shuffling preserves some block structure
but does not create independent biological replicates.

# Experiment 17: PCA of Zhu CellNet embeddings

## Target

Visualize whether the existing frozen CellNet embeddings for Zhu's 8 h and
48 h stimulated cells show structure in their first two principal components,
and project a different donor onto the same fitted axes.

## Methodology

Use the 768-dimensional embeddings saved by experiment 15. Fit two-component
PCA on D3's 200 cells (100 at each time point), without using time labels.
PCA centers embeddings using the D3 mean; no per-feature scaling is applied.
Project both the D3 fit cells and D4's 200 held-out cells onto the same
components. Each plotted point is a cell, colour denotes the recorded time
label, and marker shape denotes the donor.

The figure is an exploratory visualization, not a classifier or a test of
the significance of time. Component signs and orientations are arbitrary.
The PCA fit is independent of D4, but the embeddings and cells were already
used in experiment 15, so this is not a new independent dataset.

## Materials

- [Experiment 15 Zhu embeddings and metadata](../results/exp_15_cellnet/zhu_20261208/):
  selected QC-passing non-targeting-guide cells from sequencing run R2.
- [PCA script](../../source/latent-vae/17_zhu_cellnet_pca.py).
  It validates the source summary's frozen-checkpoint record, dimensions,
  cell-ID alignment and group coverage, and records input hashes.

## Results

The fit uses 200 D3 cells and the projection includes 200 D4 cells. PC1
explains **22.8%** and PC2 **20.8%** of the variation in D3's embeddings;
together they explain **43.6%**. These numbers describe variation in the
training embeddings, not the fraction of time information.

The plot shows visual structure associated with the two recorded time labels,
with overlap; this observation does not establish its biological cause.

![D3-fitted PCA of Zhu CellNet embeddings with D4 projected](../results/exp_17_zhu_cellnet_pca/d3_d4_20261209/pca.png)

[Figure](../results/exp_17_zhu_cellnet_pca/d3_d4_20261209/pca.png) ·
[coordinates](../results/exp_17_zhu_cellnet_pca/d3_d4_20261209/pca_coordinates.csv) ·
[fitted PCA](../results/exp_17_zhu_cellnet_pca/d3_d4_20261209/pca_model.npz) ·
[summary](../results/exp_17_zhu_cellnet_pca/d3_d4_20261209/summary.json)

### Adding D1 and D2

The four-donor view keeps the same D3-only fit and projects D1, D2, and D4.
There are 100 cells for each donor and time point: 200 fit cells and
600 projected cells. The separate donor panels share the same axes.

The 8 h and 48 h points are visibly separated for all four donors, although
some overlap remains. This is a descriptive observation, not an estimate of
classification accuracy or evidence that the separation is purely biological.

![Four donors projected onto D3-fitted PCA axes](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/pca_by_donor.png)

[Combined plot](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/pca.png) ·
[donor panels](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/pca_by_donor.png) ·
[coordinates](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/pca_coordinates.csv) ·
[summary](../results/exp_17_zhu_cellnet_pca/all_donors_20261209/summary.json)

For D1 and D2, the 8 h cells are from sequencing run R1 and the 48 h cells
are from R2. Therefore run effects are confounded with time in these donors.
D3 and D4 have both time points in R2, but use different lanes.

## Limitations

The 8 h and 48 h cells have different sequencing lanes within each donor.
Lane and condition effects cannot be
separated from this plot. Two components can hide information in the other
766 dimensions. A PCA plot of sampled cells is not an individual-cell
trajectory, a causal attribution, or proof of a general biological time axis.

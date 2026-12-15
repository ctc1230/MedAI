# Experiment 22: methods and model inventory

## Status and scope

The OmicsFM PTDS and matched scOntoFM RNA comparisons are complete.
Experiment 21 and experiment 20 are untouched.

The script [22_omicsfm_ptds_probe.py](../../source/latent-vae/22_omicsfm_ptds_probe.py)
uses the same 18 within-line treatment-condition splits and three time labels
as experiments 16 and 20, and compares a fixed-C=1 logistic probe on frozen
256-dimensional OmicsFM embeddings to the already computed CellNet, mapped
protein + mask and machine + observed-protein-count probes from experiment 16.
These are full-feature logistic probes, **not** experiment 20's two-PC density
classifiers. Per-line standardization and model fitting use training conditions
only. Train/validation/test conditions are checked for overlap. The original
PTDS preprocessing used training data across lines; profiles are replicate
averages, not single cells, and drugs and batches can remain confounded.

Train and validation embeddings are reused from experiment 06 (seed 0, batch
8); held-out test profiles are freshly encoded in a separate CPU call (seed 0,
batch 8). One stochastic protein subsample, capped at 1,024 proteins, is used
per profile. Test dataset row indices restart for deterministic tie-breaking
in the package; the separate pass is not equivalent to a single seeded pass
over all profiles. The reconstructed abundances use step-1 scaling parameters,
zero for unmeasured proteins, and UniProt IDs. The ESM-C cache must contain
every accession; it errors instead of downloading or recomputing. No model is
fine-tuned. Prior embeddings' row IDs, splits and times are checked but the
original source matrix was not hashed, so matching underlying values cannot
be independently proven from those embeddings alone.

The local checkpoint is `rednaSander/omicsfm/proteomics_esmc`, revision
`71d857da1db9de896514322aa8b8d7a85396a698`, SHA-256
`24d8ff13accde57846018f01c5db86c548004b64a36d553f9707651d02458e57`;
the ESM-C cache SHA-256 is
`4dd78c33dda5ff4fa5097416f96b7508ac537cbfadf1b45274aad6ad99520c7b`.
Both hashes were recomputed locally. The two-profile offline CPU smoke test
produced finite `(2, 256)` embeddings. Experiment 06's pooled validation
balanced accuracy of 45.7% is **not** a within-line test result.

## Execution and outputs

The detached, CPU-only run uses two PyTorch threads and offline HF flags. It
writes [its log](../results/exp_22_omicsfm_ptds_20261215.log) and a distinct
`../results/exp_22_omicsfm_ptds_20261215/` directory. Only a `COMPLETED`
marker indicates successful output of `scores.csv`, `predictions.csv`,
`embeddings.npz`, `profile_metadata.csv` and `summary.json`. A missing marker
means incomplete or failed; consult the log. Scores are per-line balanced
accuracy, and unweighted means across lines are descriptive, not independent
replicates or causal evidence. Compare only matching split and cell line.

The run completed with a success marker. Unweighted mean **test** balanced
accuracy across the 18 lines (chance 33.3%):

| Representation | Mean | Range |
|---|---:|---:|
| OmicsFM | 47.1% | 29.2–71.4% |
| CellNet | 76.9% | 57.6–89.7% |
| Mapped proteins + mask | 92.3% | 79.2–100.0% |
| Technical | 39.3% | 27.8–48.5% |

These are exploratory comparisons of unequal preprocessing and dimensions.
One sampled OmicsFM pass does not quantify its sampling variability.
[Per-line results](../results/exp_22_omicsfm_ptds_20261215/scores.csv) ·
[per-time recalls](../results/exp_22_omicsfm_ptds_20261215/per_time_recall.csv) ·
[test plot](../results/exp_22_omicsfm_ptds_20261215/test_balanced_accuracy.png) ·
[predictions](../results/exp_22_omicsfm_ptds_20261215/predictions.csv) ·
[provenance](../results/exp_22_omicsfm_ptds_20261215/summary.json).

Run in the existing experiment 06 environment with a **new** output directory:

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
V=lean-time/experiments/results/exp_06_omicsfm_validation_20261201
"$V/.venv/bin/python" -u lean-time/source/latent-vae/22_omicsfm_ptds_probe.py \
  --work-dir lean-time/experiments/results/exp_00_to_05_latent_vae_20261201/work_single \
  --ptds-dir lean-time/experiments/results/exp_16_cellnet_ptds_20261208 \
  --prior "$V/validation/embeddings.npz" --checkpoint "$V/model/best_model.ckpt" \
  --esmc-cache "$V/model/esmc_human_cache.pt" --out-dir <new-output-directory>
```

## Matched scOntoFM RNA comparison

Code: [preparation/evaluation](../../source/latent-vae/22_scontofm_comparison.py),
[embedding adapter](../../source/latent-vae/22_scontofm_embed.py), and
[bounded detached-run script](../../source/latent-vae/22_run_scontofm_matched.sh).
It reuses the 800 selected Zhu cells from experiment 15/17/19 (D3 train,
D4/D1/D2 test, 8 h and 48 h only) and experiment 20's five-class EMT
within-line/inducer batch directions and exclusions. Source row IDs and
metadata are checked against experiment 15; EMT input hashes and GTF hash are
checked against experiment 20/15. `split_membership.csv` records the exact
train and test cell IDs for each fold. All representations use those same
folds, fixed-C=1 logistic probes and training-only scaling; RNA is the same
CellNet-mapped library-normalized log1p input as experiment 20, and the
technical probe uses run/mix, total counts and detected genes. This is a
full-dimensional linear-probe comparison, not another two-PC density analysis.
The RNA probe scales sparse features without centering; experiment 21's
full RNA probe uses dense, centered scaling, so scores need not match exactly.

scOntoFM uses raw counts, library normalization to 10,000, the local
pretraining gene medians and vocabulary, official rank tokenization (up to
2,000 genes), and frozen 256-dimensional CLS output. Unmapped genes count
toward library size but cannot be tokens; EMT panel absence is represented as
zero, not an explicit measurement mask. We verified the model, config,
medians and vocabulary hashes recorded in each `scontofm.json`; model weights
and code were not downloaded. The model was loaded offline, frozen, in eval
mode. Two matched Zhu cells ran successfully on idle GPU 0 at batch size 2.
Five focused tests passed, including parity with the local official
tokenization functions and rejection of mismatched sample IDs.

Zhu evaluation completed (binary balanced accuracy; chance 50%):

| Train → test | scOntoFM | CellNet | RNA | Technical |
|---|---:|---:|---:|---:|
| D3 → D4 | 92.0% | 97.0% | 98.5% | 45.0% |
| D3 → D1 | 92.0% | 94.5% | 97.0% | 46.0% |
| D3 → D2 | 98.0% | 99.5% | 100.0% | 53.5% |

These are exploratory held-out-cell scores, not independent donor-level
replications. Per-time recalls and the matched IDs are in the Zhu outputs.

For EMT, unweighted mean balanced accuracy across 20 directions (chance
20%) was 30.4% scOntoFM, 37.4% CellNet, 38.8% RNA, and 20.6% technical.
There are four excluded directions. All 20 train/test cell-ID sets and all four
exclusions were independently checked against experiment 20's saved outputs.
Directions reuse batches and are not independent replications.

The detached workflow uses two CPU threads, GPU 0 only after an idle check,
and offline flags. Results:
`../results/exp_22_scontofm_matched_20261215/{zhu,emt}/` and
[run log](../results/exp_22_scontofm_matched_20261215.log). Each cohort writes
`scores.csv`, `per_time_recall.csv`, `predictions.csv`, `split_membership.csv`,
`balanced_accuracy.png`, one per-fold plot under `recall_plots/`, embeddings,
asset provenance and `EVALUATED`. The root `COMPLETED` marker is written only
after **both** cohorts finish; missing markers indicate unfinished/failed work.
The workflow stops rather than taking GPU 0 if another workload is detected.
To reproduce from the repository root, with a new result directory:

```bash
R=lean-time/experiments/results/exp_22_scontofm_new
mkdir -p "$R"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/mnt/hbnas/home/cellweb/miniconda3/envs/cellnet/bin/python \
  lean-time/source/latent-vae/22_scontofm_comparison.py prepare --dataset zhu --out "$R/zhu" \
  --source lean-time/experiments/results/exp_15_cellnet/zhu_20261208 \
  --data /mnt/hbnas/home/cellweb/CellCodeSpace/data/zhu2025_cd4t/smoke_20k \
  --release /mnt/hbnas/home/cellweb/CellCodeSpace/repos/CellNet
bash lean-time/source/latent-vae/22_run_scontofm_matched.sh "$R"
```

The selected cells are snapshots, not independent trajectories; Zhu lane and
time are confounded, and D1/D2 also confound time and sequencing run. EMT
experiments are batch holdouts, not independent biological replicates;
pre-filtered source panels, library/mix differences and treatment history may
confound results. Technical probes cannot exclude these effects. Different
encoder inputs, feature dimensions and pretraining histories prevent a causal
architecture comparison; pretraining data overlap is unknown.

## Local model inventory, 2026-12-15

This is an inventory and triage, not a claim that all models were tested on
these datasets. Base path `C` is `/mnt/hbnas/home/cellweb/CellCodeSpace`.
External deployment notes under `C/Baselines/` describe earlier smokes on
other datasets, often on a different L20 server; they do not prove this task
or this server can run a model.

| Candidate | Local evidence, input and reason not included here |
|---|---|
| CellNet | `C/repos/CellNet`, weights verified by experiments 15/16; existing matched PTDS results reused. RNA model, protein adaptation is out of distribution. |
| OmicsFM | Local checkpoint/cache verified and two-profile CPU inference passed as above; suitable for PTDS only, not a direct RNA encoder. |
| scOntoFM | `C/baselines/scOntoFM/code/resources/weights/scOntoFM/model.safetensors` (17 MB), SHA `9b4edaf6…`; local Zhu two-cell GPU smoke passed at batch 2. Matched analysis status is recorded above. |
| Geneformer | `C/baselines/Geneformer/code/Geneformer-V2-104M/model.safetensors` (418 MB) and V2-316M (1.27 GB); RNA ranking/tokenization and target-data inference remain unimplemented; another-server smoke is not target validation. |
| scFoundation | `C/baselines/scFoundation/weights/models.ckpt` (1.4 GB); RNA counts and fixed gene panel required; reported other-server peak 27.4 GB. Target adaptation and smaller-batch inference unverified. |
| CellMSA | `C/baselines/CellMSA/code/best_model.pt` (566 MB); other-server smoke used PCA-derived neighboring-cell context. Context construction without split leakage and target feasibility remain unresolved. |
| UCE | `C/baselines/UCE/model_files/4layer_model.torch` (3.2 GB) and `all_tokens.torch` (2.8 GB); requires RNA/gene-token inputs and additional protein embeddings. Target-data runtime and preprocessing unverified. |
| Nicheformer | `C/baselines/Nicheformer/hf/model.safetensors` (196 MB); prior CPU smoke used technology-specific tokenization and a documented NaN-mean workaround; platform tokens and target alignment require validation. |
| scPRINT | `C/baselines/scPRINT/weights/medium-v1.ckpt` (303 MB); raw RNA and local gene ontology/lamin setup, cell filtering and random gene sampling require careful matched-cohort validation. |
| TranscriptFormer | `C/baselines/TranscriptFormer/checkpoints/tf_sapiens/model_weights.pt` (1.72 GB); assay token and ordered gene truncation need validation for both RNA cohorts. |
| scGPT | `C/baselines/State-reproduce/weights/scGPT_human/best_model.pt` exists (205 MB) but is owner-only and not readable here; repository code exists at `C/repos/scGPT`. No usable checkpoint verified for this user. |
| scBERT, scLong | Code present in `C/baselines`; deployment notes say scBERT weights require login, scLong weights were incomplete. No usable local pretrained weights verified. |
| scDEBART | `C/baselines/scDEBART/weights/best_pretrained_scDEBART_model_weights.pt` (539 MB); deployment notes report strict loading but broken official downstream workflows; frozen target embedding procedure not established. |
| STATE, State-reproduce, UniPert, CPA/scVI/GEARS, CountsDiff, scLDM, Harmony | Local deployment notes primarily describe perturbation predictors, perturbation encoders, from-scratch generative models, or integration, not an immediately validated pretrained single-profile expression encoder for these matched splits. No comparison claimed. |

File sizes above establish presence/readability, not verified hashes or strict
checkpoint loading except where explicitly stated. No data or code was sent
externally. RNA pretraining overlap, library and panel effects, and differing
feature spaces prevent a causal architectural comparison even after implementation.

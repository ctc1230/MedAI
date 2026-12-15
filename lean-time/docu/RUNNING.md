# How to run PTDS preparation and analyses

This guide is self-contained. Follow the steps in order.

## 1. Purpose

The project prepares bulk mass-spectrometry proteomes and studies PTDS
6/24/48 h profiles and mtPTDS 0–60 h profiles.

## 2. Rules for the agent running this

- **Input files are read-only.** Never modify, move or delete them. The scripts only read inputs and only write into `--out_dir`, `--work_dir`, or folders under them.
- **Do not change the method without asking chloe.** That includes the protein filter, the split and the model settings. Report results as they come out.
- **Prefer reporting to fixing.** If a step fails, report the full error message. Only make fixes that are clearly bugs, and say exactly what you changed.

## 3. Folder layout

```
latent-vae/
  00_convert_excel.py   step 0: Excel -> .npz/.csv (run once)
  01_prepare.py         step 1: log2, centring, replicate averages, protein filter, split
  05_time_classifier.py classify time using protein and technical features
  run_all.sh            prepare converted data
  requirements.txt
  tests/make_synthetic.py   fake data in the real layout, for a smoke test
```

## 4. Input data (raw Excel; never modify)

| File | Sheet | Content |
|---|---|---|
| `dataset/01_sample_info.xlsx` | `Sheet 1` | PTDS sample metadata |
| `dataset/02_protein_intensity_matrix.xlsx` | `Sheet 1` | PTDS raw intensities. Proteins are rows, samples are columns. 334 MB |
| `dataset/ptv_1_supplementary/TableS2_mtPTDS_260702-1630.xlsx` | `A_Metadata`, `B_Protein_Matrix` | mtPTDS. Samples are rows, proteins are columns |
| `dataset/ptv_1_supplementary/TableS1_drug_cell_0702.xlsx` | `C_Efficacy` | Efficacy labels (converted now, not used yet) |

**PTDS metadata (`01_sample_info.xlsx`)**
- Columns: Sample_ID, Cell_Line, Pert_ID1, Pert_Name1, Pert_Does1, Pert_ID2, Pert_Name2, Pert_Does2, Pert_Time, BioRep, NY_Label, Machine, Drug_Type.
- Untreated controls have `Pert_ID1 = "no"`.

**mtPTDS metadata (`A_Metadata`)**
- Columns: Sample_ID, Cell_line, Cell_plate, Pert_time(hrs), DrugNum, Drug_ID, Anchor_ID, Anchor_dose, Library_ID, Library_dose, MS Machine, Sample_type(Pool/Techrep/Biorep).

**Protein keys**
- Both datasets are joined on the key `UNIPROT_GENE`.

**Missing values**
- Missing values are empty cells, and about 60% of entries are missing.
- Preparation retains missingness in a measurement mask.

## 5. Set up the environment on cool30 (Anaconda)

Two existing environments on cool30 cover everything, so there is nothing to install:

| Step | Environment | Why |
|---|---|---|
| 0 (Excel conversion) | Anaconda **base**: `/mnt/hbnas/home/chloe30/anaconda3/bin/python` | Has openpyxl |
| 1 and protein analyses | `proteintalks310` | Has the numerical libraries; preparation does not need openpyxl |

```bash
source /mnt/hbnas/home/chloe30/anaconda3/etc/profile.d/conda.sh
conda activate proteintalks310
python -c "import torch, sklearn, scipy, matplotlib; print(torch.__version__, torch.cuda.is_available())"
```

Preparation runs on CPU.

## 6. Run

### Step 0: convert Excel (once, about 30–40 min, mostly the 334 MB PTDS file)

The PTV-1 dataset is already on cool30. Run this step with the Anaconda base Python:

```bash
cd /mnt/hbnas/home/chloe30/lean-time/source/latent-vae   # the folder that holds these scripts
/mnt/hbnas/home/chloe30/anaconda3/bin/python 00_convert_excel.py \
    --data_dir /mnt/hbnas/home/chloe30/PTV-1/data \
    --supp_dir /mnt/hbnas/home/chloe30/PTV-1/source/41586_2026_11001_MOESM3_ESM \
    --out_dir converted
```

Check that `TableS1_drug_cell_0702.xlsx` is in the `--supp_dir` folder too:

```bash
find /mnt/hbnas/home/chloe30/PTV-1 -name "TableS1_drug_cell*.xlsx"
```

If it is in a different folder, add `--s1_path /full/path/to/TableS1_drug_cell_0702.xlsx`.

The converter stops with an error if the mtPTDS matrix rows and metadata rows are not in the same order. If that happens, report it.

**Expected outputs in `converted/`**

| File | Expected content |
|---|---|
| `ptds_meta.csv` | 15,073 rows |
| `ptds_matrix.npz` | 16,266 samples × 5,585 proteins. 15,070 match a `ptds_meta.csv` row; the other 1,196 are repeat runs named `<Sample_ID>rep`, which have no metadata row and are dropped in step 1 |
| `mtptds_meta.csv` | 2,487 rows |
| `mtptds_matrix.npz` | 2,487 × 3,631 |
| `efficacy.csv` | 1,116 rows |

**Notes**
- If the supplementary tables are elsewhere, add `--supp_dir /path/to/ptv_1_supplementary`.
- `--skip_ptds_matrix` skips the slow file. Use it only for re-runs where `ptds_matrix.npz` already exists.

### Optional smoke test on fake data (about 1–2 min)

Run this first to check the environment.

```bash
/mnt/hbnas/home/chloe30/anaconda3/bin/python tests/make_synthetic.py --out fake_data
/mnt/hbnas/home/chloe30/anaconda3/bin/python 00_convert_excel.py --data_dir fake_data --out_dir fake_converted
conda activate proteintalks310
IN=fake_converted WORK=fake_work bash run_all.sh
```

It should end with "Done." The numbers from fake data mean nothing.

### Step 1 on the real data

```bash
conda activate proteintalks310
IN=converted WORK=work bash run_all.sh 2>&1 | tee run_log.txt
```

chloe also wants the three control settings compared. Run each one into its own folder:

```bash
for C in single combo all; do
  CONTROLS=$C IN=converted WORK=work_$C bash run_all.sh 2>&1 | tee run_log_$C.txt
done
```

This runs the preparation step:

```bash
python 01_prepare.py   --in_dir converted --out_dir work
```

### Exploratory OmicsFM time classification

`06_omicsfm_validation.py` uses the public `proteomics_esmc` checkpoint as a
frozen encoder and fits a linear classifier for the PTDS 6, 24 and 48 h
classes. It uses only treated PTDS training and validation profiles from an
existing work folder, with the original condition split; it does not score the
test split. The regularization is fixed at C=1, so the validation result is
an exploratory score, not a final test result.

The existing per-protein scaling is reversed before within-profile ranking.
Each embedding uses one seeded pass of at most 1,024 randomly selected
measured proteins. This may omit proteins, so repeated passes are needed to
assess stability. Protein IDs must be unique and covered by the ESM-C cache.
The output includes embeddings, validation probabilities and a JSON summary.
Pretraining overlap with PTDS has not been independently established.

For the first run, OmicsFM 1.0.0 and CPU PyTorch 2.6.0 were installed in an
isolated environment under `experiments/results/exp_06_omicsfm_validation_20261201/`.
The original `omicsfm-validation-20261201` path is retained as a link for
environment scripts that use absolute paths.
The checkpoint and cache were downloaded from `rednaSander/omicsfm` at revision
`71d857da1db9de896514322aa8b8d7a85396a698`; their SHA-256 hashes are verified
before use. To repeat the run into a different output folder:

```bash
ROOT=/mnt/hbnas/home/chloe30/lean-time/experiments/results
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$ROOT/exp_06_omicsfm_validation_20261201/.venv/bin/python" \
  /mnt/hbnas/home/chloe30/lean-time/source/latent-vae/06_omicsfm_validation.py \
  --work-dir "$ROOT/exp_00_to_05_latent_vae_20261201/work_single" \
  --checkpoint "$ROOT/exp_06_omicsfm_validation_20261201/model/best_model.ckpt" \
  --esmc-cache "$ROOT/exp_06_omicsfm_validation_20261201/model/esmc_human_cache.pt" \
  --out-dir "$ROOT/exp_06_omicsfm_validation_20261201/repeat"
```

The direct-feature baselines on the same validation profiles (proteins with and
without the measured mask, and instrument plus cell line) come from
`06_raw_protein_validation.py`:

```bash
conda activate proteintalks310
python /mnt/hbnas/home/chloe30/lean-time/source/latent-vae/06_raw_protein_validation.py \
  --work-dir "$ROOT/exp_00_to_05_latent_vae_20261201/work_single" \
  --omicsfm-summary "$ROOT/exp_06_omicsfm_validation_20261201/validation/validation_summary.json" \
  --out-dir "$ROOT/exp_06_omicsfm_validation_20261201/repeat_baselines"
```

## 7. Outputs and what to check

**`work/prep_summary.txt`**
- Number of profiles and proteins.
- Expected with the default settings (`--controls single`): 6,093 PTDS profiles (4,862 train, 618 val, 613 test), 2,205 mtPTDS profiles and 2,522 proteins.

**`work/data.npz`, `work/meta.csv`, `work/proteins.csv`**
- Prepared profile values, measurement masks, metadata and protein statistics.

## 8. Settings that can be changed

Change these only if chloe asks.

| Step | Flag | Default | Meaning |
|---|---|---|---|
| 1 | `--min_frac` | 0.5 | Keep proteins present in at least this fraction of PTDS training profiles |
| 1 | `--mt_min_frac` | 0 (off) | Optional extra filter on mtPTDS coverage. Off by default, so mtPTDS stays independent |
| 1 | `--controls` (or `CONTROLS=` for run_all.sh) | `single` | PTDS untreated controls. `single` = single-batch controls only; `combo` = combo-batch controls only; `all` = both under one label |
| 1 | `--val_frac`, `--test_frac` | 0.1 each | PTDS split by condition, so all time points of a condition stay together |

## 9. Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: openpyxl` | `pip install openpyxl` (needed for step 0 only) |
| `FileNotFoundError` in step 0 | Check `--data_dir` and `--supp_dir`, and the exact file names in section 4 |
| `mtPTDS matrix and metadata row counts differ` | Report it. Do not edit the data |
| Step 0 is slow | Expected for the 334 MB file. It prints progress every 250 proteins |

## 9b. Design rules (do not undo)

- **PTDS training samples only.** All preprocessing statistics come from them: the centring reference, anchors, protein filter and scaling.
- **One instrument per averaged profile.** Replicates are averaged within condition × time × instrument.
- **Validation chooses, test reports.** Every model choice is made on validation profiles. Test profiles are only reported.
- **`blk` is an inferred baseline.** mtPTDS `blk` samples are inferred to be untreated controls harvested at each time point; missing time points are not filled in.
- **Failed samples are dropped.** Samples with fewer than 200 measured proteins are dropped as failed runs (`--min_proteins`), and step 1 prints which ones.
- **Rows are matched by position.** mtPTDS metadata and matrix are matched by row position, and the converter enforces that the order is identical.

## 10. What to send back to chloe

Send back the following:
- `work/prep_summary.txt`
- `run_log.txt`

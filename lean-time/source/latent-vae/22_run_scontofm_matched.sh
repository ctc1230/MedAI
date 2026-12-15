#!/usr/bin/env bash
# Run from repository root after preparing zhu/ in a new results directory.
set -euo pipefail
ROOT=${1:?provide the new results directory containing prepared zhu}
CELL=/mnt/hbnas/home/cellweb/miniconda3/envs/cellnet/bin/python
ONTO=/mnt/hbnas/home/cellweb/CellCodeSpace/baselines/scOntoFM/env/bin/python
CODE=/mnt/hbnas/home/cellweb/CellCodeSpace/baselines/scOntoFM/code
RELEASE=/mnt/hbnas/home/cellweb/CellCodeSpace/repos/CellNet
GTF=/mnt/hbnas/home/cellweb/CellCodeSpace/data/reference_genome/release-98/Homo_sapiens.GRCh38.98.gtf.gz
SRC=lean-time/source/latent-vae
mkdir -p "$ROOT/runtime"
export TMPDIR="$PWD/$ROOT/runtime" MPLCONFIGDIR="$PWD/$ROOT/runtime/matplotlib"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$CODE"

check_gpu() {
    local mem util
    IFS=, read -r mem util < <(nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    if (( mem >= 1000 || util >= 10 )); then
        echo "GPU 0 is not idle: ${mem} MiB, ${util}% utilization" >&2
        exit 1
    fi
}

check_gpu
"$ONTO" -u "$SRC/22_scontofm_embed.py" --cohort "$ROOT/zhu" --model-code "$CODE" --device cuda:0 --batch-size 2
"$CELL" -u "$SRC/22_scontofm_comparison.py" evaluate --dataset zhu --out "$ROOT/zhu"
"$CELL" -u "$SRC/22_scontofm_comparison.py" prepare --dataset emt --out "$ROOT/emt" \
    --source lean-time/experiments/results/exp_15_cellnet/emt_within_line_20261208 \
    --data lean-time/datasets/emt_gse147405 --release "$RELEASE" --gtf "$GTF" \
    --exp20-summary lean-time/experiments/results/exp_20_ptds_emt_pca_20261209/summary.json
check_gpu
"$ONTO" -u "$SRC/22_scontofm_embed.py" --cohort "$ROOT/emt" --model-code "$CODE" --device cuda:0 --batch-size 2 --smoke 2
"$ONTO" -u "$SRC/22_scontofm_embed.py" --cohort "$ROOT/emt" --model-code "$CODE" --device cuda:0 --batch-size 2
"$CELL" -u "$SRC/22_scontofm_comparison.py" evaluate --dataset emt --out "$ROOT/emt"
printf 'success\n' > "$ROOT/COMPLETED"
echo "Completed Zhu and EMT matched comparisons"

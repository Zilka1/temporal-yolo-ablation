#!/bin/bash
#SBATCH --job-name=temporal_yolo_ablation
#SBATCH --output=logs/ablation_%j.out
#SBATCH --error=logs/ablation_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
# Uncomment and edit these if your cluster requires a specific partition or account:
##SBATCH --partition=gpu
##SBATCH --account=your_account

set -euo pipefail

# --- Paths (edit DATA_ROOT if your dataset lives elsewhere) ---
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-/home/yoav.zilka/spatio_temporal/EuroFighter_YOLO}"
OUT_DIR="${PROJECT_DIR}/runs/temporal_ablation"
CONDA_ENV="${CONDA_ENV:-temporal_yolo}"

mkdir -p "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"

# --- Activate Conda in non-interactive SLURM shell ---
if [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]; then
    source "${HOME}/anaconda3/etc/profile.d/conda.sh"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "${CONDA_ENV}"

# --- Environment diagnostics ---
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

echo "============================================================"
echo "Job ID:      ${SLURM_JOB_ID:-local}"
echo "Node:        $(hostname)"
echo "Date:        $(date)"
echo "Project Dir: ${PROJECT_DIR}"
echo "Data Root:   ${DATA_ROOT}"
echo "Python:      $(which python)"
echo "============================================================"
nvidia-smi
python -c "import torch, ultralytics; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Ultralytics:', ultralytics.__version__)"

# --- 1. Fast causal-window sanity check ---
python temporal_yolo.py \
    --data-root "${DATA_ROOT}" \
    --frames 1 3 5 7 \
    --verify-data

# --- 2. Run controlled 1 / 3 / 5 / 7-frame ablation study ---
# Pass any extra CLI flags via EXTRA_ARGS, e.g.:
#   EXTRA_ARGS="--use-p2 --seeds 42 43 44" sbatch run_ablation.sbatch
python temporal_yolo.py \
    --data-root "${DATA_ROOT}" \
    --frames 1 3 5 7 \
    --epochs 100 \
    --patience 25 \
    --imgsz 256 \
    --batch 32 \
    --workers 8 \
    --seeds 42 \
    --device 0 \
    --project "${OUT_DIR}" \
    ${EXTRA_ARGS:-}

echo "Finished at $(date). Summary saved to: ${OUT_DIR}/summary"

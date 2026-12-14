#!/bin/bash
#SBATCH --job-name=git_yolo512
#SBATCH --output=/home/guy.nahum/spatio_temporal/temporal-yolo-ablation/logs/%x_%j.out
#SBATCH --error=/home/guy.nahum/spatio_temporal/temporal-yolo-ablation/logs/%x_%j.err
#SBATCH --partition=all
#SBATCH --gres=gpu:2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00

set -euo pipefail

FRAMES=("$@")
if [ ${#FRAMES[@]} -eq 0 ]; then
    echo "Usage: sbatch submit_git_ablation_512.sh <T1> [T2 ...]"
    exit 1
fi

cd /home/guy.nahum/spatio_temporal/temporal-yolo-ablation
source /home/guy.nahum/miniconda3/etc/profile.d/conda.sh
conda activate pt_env
export PYTHONUNBUFFERED=1

echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID} | Frames: ${FRAMES[*]} | GPU: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python temporal_yolo.py \
    --data-root /home/guy.nahum/spatio_temporal/EuroFighter_YOLO \
    --frames "${FRAMES[@]}" \
    --max-frames 7 \
    --imgsz 512 \
    --mosaic 0.0 \
    --lr0 0.002 \
    --epochs 100 \
    --patience 25 \
    --batch 32 \
    --workers 4 \
    --seeds 42 \
    --device 0 \
    --project /home/guy.nahum/spatio_temporal/temporal-yolo-ablation/runs/temporal_ablation_512

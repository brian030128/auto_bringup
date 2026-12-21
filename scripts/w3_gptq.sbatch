#!/bin/bash
#SBATCH -J w3-gptq
#SBATCH -A gov113008
#SBATCH -p 8gpus
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 6:00:00
#SBATCH -o logs/%x_%j.out
# W3 GPTQ of the text model on one GPU. env: OUT (default data/w3_gptq), ARGS (extra w3_gptq.py arguments),
# SHARAR (sharar checkout, default /work/u4320956/sharar). Submit from the repo root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
export PYTHONPATH=${SHARAR:-/work/u4320956/sharar} PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
echo "== $(date) $(hostname) job $SLURM_JOB_ID sharar $(git -C $PYTHONPATH rev-parse --short HEAD)"; nvidia-smi --query-gpu=name --format=csv,noheader
.venv/bin/python scripts/w3_gptq.py --out ${OUT:-data/w3_gptq} ${ARGS:-}

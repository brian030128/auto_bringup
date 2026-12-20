#!/bin/bash
#SBATCH -J muse-smoke
#SBATCH -p 8gpus
#SBATCH -A gov113008
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=110G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x_%j.out
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}" || exit 1
export OUT=data/smoke EXTRA="--limit 300" AFTER='python scripts/verify_engine.py vllm data/smoke'
bash scripts/rollout.sbatch; rc=$?; echo "rollout rc $rc"
[ $rc -eq 0 ] || exit $rc  # do not hold the GPU after a failure
export PORT=0; .venv/bin/python scripts/verify_engine.py hf data/smoke

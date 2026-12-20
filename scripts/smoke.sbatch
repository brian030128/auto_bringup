#!/bin/bash
#SBATCH -J muse-smoke
#SBATCH -p g3
#SBATCH -A abdelfattah
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=110G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x_%j.out
cd /home/cc2869/brianchan/auto_bringup
export OUT=data/smoke EXTRA="--limit 300" AFTER='python scripts/verify_engine.py vllm data/smoke'
bash scripts/rollout.sbatch; echo "rollout rc $?"
export PORT=0; .venv/bin/python scripts/verify_engine.py hf data/smoke

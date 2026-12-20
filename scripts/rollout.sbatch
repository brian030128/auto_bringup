#!/bin/bash
#SBATCH -J muse-rollout
#SBATCH -p 8gpus
#SBATCH -A gov113008
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=110G
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%A_%a.out
# WORKER is set by rollout_multi.sbatch, which runs several of these on one node.
# env: OUT (output dir), CONC (concurrency), EXTRA (extra rollout.py args), AFTER (command run while the server is still up)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}" || exit 1
export PATH=$PWD/.venv/bin:$PATH HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
ID=$SLURM_JOB_ID${WORKER:+_$WORKER}
export VLLM_CACHE_ROOT=/tmp/$USER-vllm-$ID
M=$PWD/models/Muse-Glimmer-1.5-30B; OUT=${OUT:-data/rollouts}; CONC=${CONC:-256}
export PORT=$((20000 + (SLURM_JOB_ID * 8 + ${WORKER:-0}) % 12000)); L=logs/server_$ID.log
echo "== $(date) $(hostname) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0}"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
vllm serve $M --served-model-name muse --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len 131072 \
  --max-num-seqs $CONC --gpu-memory-utilization 0.90 --generation-config vllm --limit-mm-per-prompt '{"image":0,"video":0}' \
  --disable-uvicorn-access-log >> $L 2>&1 &
S=$!; trap 'kill $S 2>/dev/null; wait $S 2>/dev/null; rm -rf $VLLM_CACHE_ROOT' EXIT
for i in $(seq 360); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $S 2>/dev/null || { echo "server died"; tail -40 $L; exit 1; }; sleep 5; done
curl -sf localhost:$PORT/health >/dev/null || { echo "server never became healthy"; exit 1; }
echo "== $(date) server up"
python scripts/rollout.py --model $M --prompts data/prompts --out $OUT --url http://127.0.0.1:$PORT --concurrency $CONC ${EXTRA:-}
rc=$?; echo "== $(date) rollout exit $rc"
[ -n "${AFTER:-}" ] && bash -c "$AFTER"
exit $rc

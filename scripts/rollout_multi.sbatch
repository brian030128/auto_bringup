#!/bin/bash
#SBATCH -J muse-rollout-multi
#SBATCH -p 8gpus
#SBATCH -A gov113008
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 48
#SBATCH --mem=440G
#SBATCH -t 5:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o logs/%x_%j.out
# One rollout worker per GPU in a single job, so it uses one of the 4 running jobs 8gpus allows per user.
# For N GPUs: sbatch --gres=gpu:N -c $((12*N)) --mem=$((110*N))G scripts/rollout_multi.sbatch
# Same env as rollout.sbatch. Worker output: logs/rollout_<jobid>_<worker>.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}" || exit 1
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
echo "== $(date) $(hostname) job $SLURM_JOB_ID, ${#GPUS[@]} workers"; pids=()
for w in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$w]} WORKER=$w bash scripts/rollout.sbatch >> logs/rollout_${SLURM_JOB_ID}_$w.out 2>&1 &
  pids+=($!)
done
trap 'kill "${pids[@]}" 2>/dev/null; wait' TERM INT
rc=0; for w in "${!pids[@]}"; do wait "${pids[$w]}"; r=$?; echo "== $(date) worker $w exit $r"; [ $r -eq 0 ] || rc=$r; done
exit $rc

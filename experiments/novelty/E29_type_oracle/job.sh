#!/bin/bash
# E29: train the two oracle-type arms concurrently on the v2 train set, one per A40 GPU:
#   GPU 0: e02_oracle_s<seed> (E02's trainer, behind E09)   GPU 1: e07_oracle_s<seed> (E07's trainer, behind E22)
# The baselines are E02 / E07 themselves (seed 0) and E27's retrains (seeds 1, 2), so no "none" arm is run.
# From the repo root:   sbatch experiments/novelty/E29_type_oracle/job.sh [train.py args, e.g. --seed 1 --allow-dirty]
# Resubmitting resumes each arm from its last.pt (every 5000 steps).
# A real run refuses uncommitted code unless --allow-dirty (recorded in each run's git.txt).
#SBATCH --job-name=E29_oracle
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/novelty/E29_type_oracle/logs/job_%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=4 FPR_DATA_VERSION=v2
LOGS=experiments/novelty/E29_type_oracle/logs

echo "== $(date)  E29 oracle arms on $(hostname), job ${SLURM_JOB_ID:-none}, ${SLURM_CPUS_PER_TASK:-?} CPUs, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
pids=()
for index in 0 1; do
    family=$([ "$index" = 0 ] && echo e02 || echo e07)
    CUDA_VISIBLE_DEVICES=$index $PY -u experiments/novelty/E29_type_oracle/train.py --family "$family" --type oracle \
        --workers 14 --launch-script experiments/novelty/E29_type_oracle/job.sh "$@" \
        > "$LOGS/train_${family}_oracle_${SLURM_JOB_ID:-local}.out" 2>&1 &
    pids+=($!)
done
( sleep 900; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader ) &
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "== $(date)  both arms finished, status $status"
exit $status

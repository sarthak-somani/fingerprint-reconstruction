#!/bin/bash
# E29 seed check: the oracle-type E07 arm (behind E22) with training seeds 1 and 2, one per GPU, so the oracle arm
# has 3 training seeds like E27's baselines. Same settings as e07_oracle_s0 (params.json), only --seed differs.
# From the repo root:   sbatch experiments/novelty/E29_type_oracle/job_seeds.sh --allow-dirty
# Resubmitting resumes each run from its last.pt. dgx (A100) is fine: training needs no NFIQ.
#SBATCH --job-name=E29_seeds
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=experiments/novelty/E29_type_oracle/logs/job_%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=4 FPR_DATA_VERSION=v2
LOGS=experiments/novelty/E29_type_oracle/logs

echo "== $(date)  E29 e07 oracle seeds 1, 2 on $(hostname), job ${SLURM_JOB_ID:-none}, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
pids=()
for index in 0 1; do
    seed=$((index + 1))
    CUDA_VISIBLE_DEVICES=$index $PY -u experiments/novelty/E29_type_oracle/train.py --family e07 --type oracle --seed $seed \
        --workers 14 --launch-script experiments/novelty/E29_type_oracle/job_seeds.sh "$@" \
        > "$LOGS/train_e07_oracle_s${seed}_${SLURM_JOB_ID:-local}.out" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "== $(date)  both seeds finished, status $status"
exit $status

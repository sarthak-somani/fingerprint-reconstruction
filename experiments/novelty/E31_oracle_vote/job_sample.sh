#!/bin/bash
# E31 sampling: extra sampler seeds of one oracle E22 run. From the repo root:
#   sbatch experiments/novelty/E31_oracle_vote/job_sample.sh <run> <split> <seeds>     e.g. e07_oracle_s0 val 0-8
# Resubmitting resumes (finished prints and sets are skipped).
#SBATCH --job-name=E31_sample
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/novelty/E31_oracle_vote/logs/%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=4 FPR_DATA_VERSION=v3
D=experiments/novelty/E31_oracle_vote
echo "== $(date)  E31 sample $* on $(hostname), job ${SLURM_JOB_ID:-none}, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
$PY -u $D/sample.py --run "$1" --split "$2" --seeds "$3" --allow-dirty --launch-script $D/job_sample.sh
status=$?
echo "== $(date)  done, status $status"
exit $status

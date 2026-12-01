#!/bin/bash
# E28 hyperparameter search on 2 A40s per job. From the repo root, submit it TWICE (4 GPUs in all):
#     sbatch experiments/novelty/E28_hpo_search/job.sh                  # all stages (driver.py), resumes what is done
#     sbatch experiments/novelty/E28_hpo_search/job.sh                  # a second job shares the same tasks (claim files)
#     sbatch experiments/novelty/E28_hpo_search/job.sh --max-stage 2    # stop after the 100k finalists
# The a40 QoS allows at most 2 GPUs per job and 3 running jobs per user (a 3-GPU job stays pending with
# QOSMaxGRESPerJob, although sbatch --test-only gives it a start time). Every job runs the same driver;
# each waits for the others' tasks before the next stage, so any number of jobs can run or die.
# One trial per GPU (two trainings on one GPU are no faster than one after the other, E27).
# Stage 4 (evaluate.py with NFIQ 2) needs an A40 or L40 node.
#SBATCH --job-name=E28_hpo
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=36:00:00
#SBATCH --output=experiments/novelty/E28_hpo_search/logs/job_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=4

echo "== $(date)  E28 on $(hostname), job ${SLURM_JOB_ID:-none}, ${SLURM_CPUS_PER_TASK:-?} CPUs, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
( sleep 1200; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader ) &
$PY experiments/novelty/E28_hpo_search/driver.py "$@"
echo "== $(date)  driver exit $?"

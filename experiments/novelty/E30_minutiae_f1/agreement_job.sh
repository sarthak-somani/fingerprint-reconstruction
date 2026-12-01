#!/bin/bash
# E30 check 3 (CPU only): minutiae agreement across E27's sampler seeds on v3 test, from cached MINDTCT output.
# From the repo root:   sbatch experiments/novelty/E30_minutiae_f1/agreement_job.sh
#SBATCH --job-name=E30_agree
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=experiments/novelty/E30_minutiae_f1/logs/%x_%j.out

set -uo pipefail
export OMP_NUM_THREADS=1 FPR_DATA_VERSION=v3
echo "== $(date)  E30 agreement on $(hostname), job ${SLURM_JOB_ID:-none}"
${PY:-python} -u experiments/novelty/E30_minutiae_f1/agreement.py --workers 32
status=$?
echo "== $(date)  done, status $status"
exit $status

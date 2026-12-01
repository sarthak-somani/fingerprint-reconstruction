#!/bin/bash
# Minutiae recovered / invented / missed + F1 (minutiae_metric.py) for every v3 test set (damaged, E27's 18 E09 / E22
# runs, E29's repaired sets), then analysis.py. CPU only. From the repo root, after the E29 repairs exist:
#     sbatch [--dependency=afterany:<eval job>] experiments/novelty/E29_type_oracle/minutiae_job.sh
# Finished sets are skipped on rerun.
#SBATCH --job-name=E29_minutiae
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/novelty/E29_type_oracle/logs/minutiae_%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=1 FPR_DATA_VERSION=v3
echo "== $(date)  E29 minutiae metric on $(hostname), job ${SLURM_JOB_ID:-none}, ${SLURM_CPUS_PER_TASK:-?} CPUs"
$PY -u experiments/novelty/E29_type_oracle/minutiae_metric.py --sets all --workers "${SLURM_CPUS_PER_TASK:-16}"
status=$?
$PY -u experiments/novelty/E29_type_oracle/analysis.py || status=1
echo "== $(date)  done, status $status"
exit $status

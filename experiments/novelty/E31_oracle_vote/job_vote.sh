#!/bin/bash
# E31 vote (CPU): MINDTCT on every repair, the k-vote grid on val and test, then analysis.py.
# From the repo root, after the sampling jobs:   sbatch --dependency=afterok:<ids> experiments/novelty/E31_oracle_vote/job_vote.sh
# A40 node (the evaluator module that MINDTCT is called through needs its libraries). MINDTCT output is cached.
#SBATCH --job-name=E31_vote
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=experiments/novelty/E31_oracle_vote/logs/%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=1 FPR_DATA_VERSION=v3
D=experiments/novelty/E31_oracle_vote
echo "== $(date)  E31 vote on $(hostname), job ${SLURM_JOB_ID:-none}"
status=0
$PY -u $D/vote.py --split val --workers 32 || status=1
$PY -u $D/vote.py --split test --workers 32 || status=1
[ $status = 0 ] && { $PY -u $D/analysis.py || status=1; }
echo "== $(date)  done, status $status"
exit $status

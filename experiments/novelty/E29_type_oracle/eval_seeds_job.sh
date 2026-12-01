#!/bin/bash
# E29 seed check, test stage: repair v3 test with e07_oracle_s1 / _s2 (true type), evaluate, minutiae F1, analyse
# (analysis.py then pools the oracle arm's 3 training seeds against E27's 9 runs of E09 and of E22).
# From the repo root:   sbatch --dependency=afterok:<training job> experiments/novelty/E29_type_oracle/eval_seeds_job.sh
# A40 node (evaluate.py needs NFIQ 2). Resubmitting resumes: finished repairs, evaluations and minutiae are skipped.
#SBATCH --job-name=E29_evseeds
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/novelty/E29_type_oracle/logs/eval_%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=4 FPR_DATA_VERSION=v3
D=experiments/novelty/E29_type_oracle

echo "== $(date)  E29 seed eval on $(hostname), job ${SLURM_JOB_ID:-none}, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
status=0
for run in e07_oracle_s1 e07_oracle_s2; do
    $PY -u $D/test_stage.py repair --run $run --types true || status=1
done
for run in e07_oracle_s1 e07_oracle_s2; do
    if [ -f "$D/eval/${run}__true/probes.csv" ]; then echo "${run}__true: already evaluated"
    else $PY -u $D/test_stage.py evaluate --run $run --types true || status=1; fi
done
OMP_NUM_THREADS=1 $PY -u $D/minutiae_metric.py --sets e07_oracle_s1__true e07_oracle_s2__true --workers 32 || status=1
$PY -u $D/analysis.py || status=1
echo "== $(date)  done, status $status"
exit $status

#!/bin/bash
# E29 test stage: repair v3 test with both oracle runs (true and wrong type), evaluate all four sets, then analyse.
# From the repo root:   sbatch experiments/novelty/E29_type_oracle/eval_job.sh
# Needs an A40 or L40 node (evaluate.py runs NFIQ 2; the dgx nodes lack libssl1.1). Resubmitting resumes: finished
# repairs are skipped, and an evaluated set is not evaluated again.
#SBATCH --job-name=E29_eval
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
STAGE=experiments/novelty/E29_type_oracle/test_stage.py

echo "== $(date)  E29 eval on $(hostname), job ${SLURM_JOB_ID:-none}, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
status=0
for run in e02_oracle_s0 e07_oracle_s0; do
    for types in true wrong; do
        $PY -u $STAGE repair --run $run --types $types || status=1
    done
done
for run in e02_oracle_s0 e07_oracle_s0; do
    for types in true wrong; do
        if [ -f "experiments/novelty/E29_type_oracle/eval/${run}__${types}/probes.csv" ]; then
            echo "${run}__${types}: already evaluated"
        else
            $PY -u $STAGE evaluate --run $run --types $types || status=1
        fi
    done
done
$PY -u experiments/novelty/E29_type_oracle/analysis.py || status=1
echo "== $(date)  done, status $status"
exit $status

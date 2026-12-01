#!/bin/bash
# E30: ceiling + val repairs (GPU), smoothing sweep on val, then the chosen setting on v3 test, evaluate, analyse.
# From the repo root:   sbatch experiments/novelty/E30_minutiae_f1/job.sh
# A40 node: evaluate.py needs NFIQ 2 (libssl1.1, missing on dgx). Resubmitting resumes every stage.
#SBATCH --job-name=E30_f1
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=experiments/novelty/E30_minutiae_f1/logs/%x_%j.out

set -uo pipefail
PY=${PY:-python}
export OMP_NUM_THREADS=1 FPR_DATA_VERSION=v3
D=experiments/novelty/E30_minutiae_f1
SELF=$D/job.sh

echo "== $(date)  E30 on $(hostname), job ${SLURM_JOB_ID:-none}, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
status=0
for model in E09 E22; do
    for mode in val ceiling; do
        OMP_NUM_THREADS=4 $PY -u $D/repair.py --model $model --mode $mode --allow-dirty --launch-script $SELF || status=1
    done
done
$PY -u $D/sweep.py --workers 32 || status=1
$PY -u $D/apply.py scores --workers 32 || status=1
if [ "$(grep -c '"setting": null' $D/selected.json)" = "0" ]; then
    for run in E09_s0_r0 E22_s0_r0; do
        $PY -u $D/apply.py evaluate --run $run || status=1
    done
else
    echo "val chose no smoothing: nothing to evaluate"
fi
$PY -u $D/apply.py analyse || status=1
echo "== $(date)  done, status $status"
exit $status

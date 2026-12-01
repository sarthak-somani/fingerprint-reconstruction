#!/bin/bash
# E30 preliminary k-sample combination. From the repo root:
#   sbatch experiments/novelty/E30_minutiae_f1/job_ensemble.sh samples   # GPU: sampler seeds r3, r4 for E09_s0 / E22_s0
#   sbatch experiments/novelty/E30_minutiae_f1/job_ensemble.sh k3        # k <= 3 combos, noise floor, E28 F1, evaluate.py
#   sbatch experiments/novelty/E30_minutiae_f1/job_ensemble.sh k5        # after both: 5-sample combos, evaluate, analyse
# A40 node (evaluate.py needs NFIQ 2). Every stage skips work already done, so resubmitting resumes.
#SBATCH --job-name=E30_ens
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
STAGE=${1:?stage: samples, k3 or k5}

echo "== $(date)  E30 ensemble/$STAGE on $(hostname), job ${SLURM_JOB_ID:-none}, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
status=0
case $STAGE in
    samples)
        for run in E09_s0_r3 E09_s0_r4 E22_s0_r3 E22_s0_r4; do
            if [ -f "$D/reconstructions/v3/test/$run/timing.csv" ]; then echo "$run: done before"; continue; fi
            OMP_NUM_THREADS=4 $PY -u experiments/main/E27_seed_study/sample.py --run $run --root $D || status=1
        done ;;
    k3)
        $PY -u $D/ensemble.py combine --workers 32 || status=1
        $PY -u $D/ensemble.py scores --workers 32 || status=1
        $PY -u $D/ensemble.py evaluate-all || status=1 ;;
    k5)
        $PY -u $D/ensemble.py combine --k5 --workers 32 || status=1
        $PY -u $D/ensemble.py scores --k5 --workers 32 || status=1
        $PY -u $D/ensemble.py evaluate-all --k5 || status=1
        $PY -u $D/ensemble.py analyse || status=1 ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "== $(date)  done, status $status"
exit $status

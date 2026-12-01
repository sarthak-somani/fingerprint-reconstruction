#!/bin/bash
# E28 GPU smoke test (about 15 minutes): every code path of the search on a few samples, nothing kept as a result.
#     sbatch experiments/novelty/E28_hpo_search/smoke.sh
#SBATCH --job-name=E28_smoke
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=experiments/novelty/E28_hpo_search/logs/smoke_%j.out
set -euo pipefail
PY=${PY:-python}
E=experiments/novelty/E28_hpo_search
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== $(date) train --smoke (r04: all four terms, kappa 3, eta_max 1)"
FPR_DATA_VERSION=v2 $PY $E/train.py --run r04_b25k --smoke
echo "== $(date) sampler on the kappa-3 smoke checkpoint"
FPR_DATA_VERSION=v3 $PY - <<'PYEOF'
import sys; sys.path.insert(0, ".")
from experiments.novelty.E28_hpo_search import space
from experiments.novelty.E28_hpo_search.reconstructor import TrialReconstructor
from fpr.data import eval_sets, image_io
m = TrialReconstructor(space.HERE / "checkpoints/checkpoints_smoke/last.pt", dict(space.PARAMS["sampler"]["fixed"], k=3))
s = eval_sets.load_meta("val")["sample_id"].iloc[0]
d, k = image_io.load_gray(eval_sets.triplet_path("val", s, "degraded")), image_io.load_mask(eval_sets.triplet_path("val", s, "mask"))
out = m.repair(d, k)
assert m.schedule["kappa"] == 3.0 and out.shape == d.shape and (out[~k] == d[~k]).all()
print("kappa", m.schedule["kappa"], "repair ok, pixels outside the mask unchanged")
PYEOF
echo "== $(date) val reference (tau, damaged row)"
[ -f $E/val_reference.json ] || FPR_DATA_VERSION=v3 $PY $E/score_val.py --prepare --workers 14
echo "== $(date) score base_E07: full sampler grid on 24 samples"
rm -rf $E/val_scores/_smoke
FPR_DATA_VERSION=v3 $PY $E/score_val.py --run base_E07 --samplers full --limit 24
echo "== $(date) test repair, 6 samples"
FPR_DATA_VERSION=v3 $PY $E/test_stage.py repair --run base_E07 --sampler-of fixed --limit 6
echo "== $(date) analysis on what exists"
FPR_DATA_VERSION=v3 $PY $E/analysis.py
echo "== $(date) smoke ok"

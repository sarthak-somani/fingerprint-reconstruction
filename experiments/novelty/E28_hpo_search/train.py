"""Train one E28 run: E07's trainer (fpr/training/train_aux.py, unchanged) with the run's searched settings.

Usage (on Prajna, via driver.py):  FPR_DATA_VERSION=v2 python experiments/novelty/E28_hpo_search/train.py --run r07_b25k
CPU check:                         python experiments/novelty/E28_hpo_search/train.py --run ref_e07_b25k --smoke
Starts from E07_aux_minutiae_cldice's params.json and changes only: aux_losses (the lams), aux.eta_max,
diffusion.kappa, diffusion.mask_loss_weight, and training.steps / seed / workers. The fixed validation patches
and their t / noise stay at seed 0 (as E27), so val.csv is comparable between runs with the same kappa and mask
weight. Writes to checkpoints/<run>/ (resumes from last.pt like E07) and trial_info.json there.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import config
from experiments.novelty.E28_hpo_search import space
from fpr import experiments
from fpr.training import common, train_aux

SOURCE = "E07_aux_minutiae_cldice"     # the experiment whose params.json and trainer every run starts from
TRAINER = "fpr.training.train_aux"
VAL_SEED = 0


def run_params(cfg: dict, workers: int | None = None) -> dict:
    """A copy of E07's params.json with one run's searched settings."""
    params = copy.deepcopy(experiments.load_params(SOURCE))
    params["aux_losses"] = dict(cfg["aux_losses"])
    params["aux"]["eta_max"] = cfg["eta_max"]
    params["diffusion"].update(kappa=cfg["kappa"], mask_loss_weight=cfg["mask_loss_weight"])
    params["training"].update(steps=cfg["steps"], seed=cfg["seed"])
    if workers is not None:
        params["training"]["workers"] = workers
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=space.PARAMS["budgets"]["workers_per_trial"])
    parser.add_argument("--smoke", action="store_true", help="E07's 20-step CPU check (writes checkpoints/checkpoints_smoke)")
    args = parser.parse_args()
    assert config.DATA_VERSION == space.PARAMS["base"]["train_data_version"], "train with FPR_DATA_VERSION=v2"

    cfg = space.settings(args.run)
    params = run_params(cfg, args.workers)
    train = dict(params["training"])
    out = space.checkpoint(args.run).parent
    if args.smoke:
        train.update(common.SMOKE)
        out = out.parent / "checkpoints_smoke"
    out.mkdir(parents=True, exist_ok=True)
    info = {"run": args.run, "settings": cfg, "source": SOURCE, "trainer": TRAINER, "val_seed": VAL_SEED,
            "data_version": config.DATA_VERSION}
    (out / "trial_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)
    train_aux.train_model(params, train, out, experiments.experiment_dir(SOURCE) / "calibration.json",
                          val_seed=VAL_SEED)


if __name__ == "__main__":
    main()

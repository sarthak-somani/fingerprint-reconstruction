"""Train one E29 run: E02's or E07's trainer (fpr/training/train_resshift.py or train_aux.py, unchanged) on the
v2 train set, with or without the oracle contaminant type as extra input channels.

Usage (FPR_DATA_VERSION=v2, from the repo root, on a GPU node via job.sh):
    python experiments/novelty/E29_type_oracle/train.py --family e07 --type oracle --seed 0
Debug run (20 tiny steps, writes runs/debug/debug_<run>/):  add --debug
Runs are named <family>_<type>_s<seed>; output goes to checkpoints/<run>/ and resumes from last.pt like the
family trainer. Changes to the family's params.json and trainer, all in memory:
  * training.seed / steps / workers;
  * --type oracle: model.cond_channels 4 -> 10 and fpr.models.inputs.batch_inputs appends the six type planes
    (type_cond.install); params saved in the checkpoints then carry cond_channels 10 and "type_conditioning";
  * val_batch: the fixed validation patches of E02 / E07 (same samples, same rng, so val.csv is comparable with
    theirs; also works on v3 meta, which has sample_id), plus the type for the oracle arm.
Run provenance (git, data hashes, environment) is written first (provenance.py). A real run on uncommitted code
stops unless --allow-dirty.
"""
import argparse
import copy
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import torch

import config
from experiments.novelty.E29_type_oracle import provenance, type_cond
from fpr import experiments
from fpr.data import datasets, eval_sets, foreground, image_io, patches

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "params.json").read_text())


def make_val_batch(typed: bool):
    """val_batch(n, seed) for the trainer module: fixed 128 px patches of v3 val samples, centred on the damage."""
    def val_batch(n: int, seed: int, normalized: bool = False) -> dict:
        assert not normalized, "E02 / E07 train on raw prints"
        meta, rng, items, names = eval_sets.load_meta("val"), np.random.default_rng(seed), [], []
        for k in range(n):
            row = meta.iloc[k % len(meta)]
            sample = row["sample_id"] if "sample_id" in row else row["probe_id"]     # v2 meta: sample_id = probe_id
            clean, degraded = (image_io.load_gray(eval_sets.triplet_path("val", sample, kind))
                               for kind in ("clean", "degraded"))
            mask = image_io.load_gray(eval_sets.triplet_path("val", sample, "mask")) > 127
            size = config.PATCH_SIZE
            top, left = patches.patch_corner(mask, rng, size, min_fg=0.0)
            window = (slice(top, top + size), slice(left, left + size))
            fg = foreground.foreground_mask(degraded)[window]
            c, d, m = clean[window], degraded[window], mask[window]
            items.append({"clean": datasets.to_tensor(c), "degraded": datasets.to_tensor(d),
                          "mask": datasets.to_tensor(m),
                          "orientation": torch.from_numpy(datasets.filled_orientation(d, m, fg))})
            names.append(row["contaminant"])
        batch = {key: torch.stack([item[key] for item in items]) for key in items[0]}
        if typed:
            batch["type"] = type_cond.one_hot(names)
        return batch
    return val_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=list(PARAMS["families"]))
    parser.add_argument("--type", required=True, choices=list(PARAMS["types"]), dest="type_mode")
    parser.add_argument("--seed", type=int, default=PARAMS["training"]["seed"])
    parser.add_argument("--steps", type=int, default=PARAMS["training"]["steps"])
    parser.add_argument("--workers", type=int, default=PARAMS["training"]["workers"])
    parser.add_argument("--label-dropout", type=float, default=PARAMS["training"]["label_dropout"],
                        help="oracle arm: probability of zeroing a training sample's type (the 'unknown' token)")
    parser.add_argument("--debug", action="store_true", help="20 tiny steps into runs/debug/debug_<run>/")
    parser.add_argument("--allow-dirty", action="store_true", help="run on uncommitted code (recorded in git.txt)")
    parser.add_argument("--launch-script", type=Path, default=None)
    args = parser.parse_args()
    assert config.DATA_VERSION == PARAMS["data_version"], f"train with FPR_DATA_VERSION={PARAMS['data_version']}"
    typed = args.type_mode == "oracle"
    assert typed or args.label_dropout == 0, "label dropout only applies to the oracle arm"

    run = f"{args.family}_{args.type_mode}_s{args.seed}" + (f"_ld{args.label_dropout:g}" if args.label_dropout else "")
    out = (HERE / "runs" / "debug" / f"debug_{run}_{config.DATA_VERSION}") if args.debug else (HERE / "checkpoints" / run)
    if (out / "config.json").exists():                        # resuming: it must be the same experiment
        before = json.loads((out / "config.json").read_text())
        for key, now in (("data_version", config.DATA_VERSION), ("family", args.family), ("type", args.type_mode)):
            if before.get(key) != now:
                raise SystemExit(f"{out} was started with {key}={before.get(key)!r}, not {now!r}; refusing to resume")

    family = PARAMS["families"][args.family]
    module = importlib.import_module(family["trainer"])
    params = copy.deepcopy(experiments.load_params(family["source"]))
    train = params["training"]
    train.update(seed=args.seed, steps=args.steps, workers=args.workers)
    if args.debug:
        train.update(PARAMS["debug"])
    if typed:
        params["model"]["cond_channels"] = type_cond.COND_CHANNELS
        params["type_conditioning"] = {"type": "oracle", "contaminants": type_cond.CONTAMINANTS,
                                       "label_dropout": args.label_dropout, "planes": type_cond.N_TYPES}
        type_cond.install(module.inputs, args.label_dropout)
    module.val_batch = make_val_batch(typed)

    provenance.check_data_unchanged(out)
    resolved = {"run": run, "family": args.family, "type": args.type_mode, "debug": args.debug,
                "data_version": config.DATA_VERSION, "trainer": family["trainer"], "params": params}
    data_files = {"train_meta": config.TRAIN_META_CSV, "val_meta": eval_sets.meta_path("val")}
    if not (out / "git.txt").exists():                        # a resume keeps the original run's record
        provenance.write_run_files(out, argv=sys.argv, config=resolved, data_files=data_files, debug=args.debug,
                                   launch_script=args.launch_script, allow_dirty=args.allow_dirty)
    print(json.dumps({"run": run, "out": str(out), "cond_channels": params["model"]["cond_channels"],
                      "steps": train["steps"], "seed": train["seed"]}), flush=True)
    if family["source"] == "E02_resshift":
        module.train_model(params, dict(train), out)
    else:
        module.train_model(params, dict(train), out, experiments.experiment_dir(family["source"]) / "calibration.json")


if __name__ == "__main__":
    main()

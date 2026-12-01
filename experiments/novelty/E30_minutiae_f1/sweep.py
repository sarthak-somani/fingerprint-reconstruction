"""Tune the Gabor smoothing on v3 VAL: minutiae F1 of E09's and E22's val repairs, raw and with every GRID setting.

Usage (FPR_DATA_VERSION=v3, from the repo root, after repair.py --mode val for both models):
    python experiments/novelty/E30_minutiae_f1/sweep.py [--workers N] [--limit N]
Per sample (E29's metric, common.py): region minutiae of the clean print vs those of the (smoothed) repair, plus
ridge fidelity in the mask. Smoothed images are not kept, only their MINDTCT output (minutiae/_mindtct/val/).
Writes minutiae/val/<set>.csv per set (skipped on rerun), sweep.csv (means per model and setting) and selected.json:
the setting with the highest val F1 averaged over the two models. The test set is not touched.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd

import config
from experiments.novelty.E30_minutiae_f1 import common, repair, smoothing
from fpr.data import eval_sets, image_io

SPLIT = "val"
MODELS = ("E09", "E22")
OUT = common.MINUTIAE / SPLIT


def set_name(model: str, setting: dict | None) -> str:
    return f"{repair.set_name(model, 'val')}__{smoothing.tag(setting) if setting else 'raw'}"


def one_sample(task: tuple) -> dict:
    name, setting, folder, key, probe_id, contaminant = task
    mask, region = common.mask_and_region(SPLIT, key)
    raw = image_io.load_gray(Path(folder) / f"{key}_rec.png")
    image = smoothing.smooth(raw, mask, **setting) if setting else raw
    orig = image_io.load_gray(eval_sets.layout_dir(SPLIT, "original") / f"{probe_id}.png")
    clean = common.in_region(common.clean_minutiae(SPLIT, probe_id), region)
    out = common.in_region(common.minutiae_of_image(SPLIT, name, key, image), region)
    return {"key": key, "id": probe_id, "type": contaminant, **common.score_row(clean, out),
            "ridge": common.ridge_region(orig, image, mask)}


def clean_only(probe_id: str) -> int:
    return len(common.clean_minutiae(SPLIT, probe_id))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, default=None, help="first N samples, 2 settings, read from repair.py --limit's debug folder, MINDTCT cache only")
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    for model in MODELS:
        assert args.limit or repair.repaired(model, "val"), f"{model}: run repair.py --mode val first"
    meta = eval_sets.load_meta(SPLIT).head(args.limit)
    settings = [None] + (smoothing.GRID[:1] if args.limit else smoothing.GRID)
    rows = []
    with Pool(args.workers) as pool:
        pool.map(clean_only, sorted(meta["probe_id"].unique()), chunksize=4)   # one writer per clean print
        for model in MODELS:
            for setting in settings:
                name = set_name(model, setting)
                target = OUT / f"{name}.csv"
                if target.exists() and not args.limit:
                    table = pd.read_csv(target)
                else:
                    folder = repair.recon_dir(model, "val") if not args.limit else \
                        common.HERE / "runs" / "debug" / f"debug_repair_{repair.set_name(model, 'val')}"
                    cache_name = name if not args.limit else f"debug_{name}"
                    tasks = [(cache_name, setting, str(folder), r.sample_id, r.probe_id, r.contaminant) for r in meta.itertuples()]
                    table = pd.DataFrame(pool.map(one_sample, tasks, chunksize=4)).sort_values("key")
                    if not args.limit:
                        OUT.mkdir(parents=True, exist_ok=True)
                        table.to_csv(target.with_suffix(".partial"), index=False)
                        os.replace(target.with_suffix(".partial"), target)
                row = {"model": model, "setting": smoothing.tag(setting) if setting else "raw",
                       **{c: table[c].mean() for c in ("f1", "precision", "recall", "invented", "missed",
                                                       "recovered", "ridge")}}
                rows.append(row)
                print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                      flush=True)
    sweep = pd.DataFrame(rows)
    if args.limit:
        return
    sweep.to_csv(common.HERE / "sweep.csv", index=False)
    mean_f1 = sweep.groupby("setting")["f1"].mean()
    best = mean_f1.idxmax()
    setting = next((s for s in smoothing.GRID if smoothing.tag(s) == best), None)
    chosen = {"setting": setting, "tag": best, "val_f1_mean_over_models": float(mean_f1[best]),
              "val_f1_raw_mean_over_models": float(mean_f1["raw"]),
              "per_model": sweep[sweep["setting"].isin([best, "raw"])].to_dict(orient="records"),
              "rule": "highest v3 val minutiae F1 averaged over E09 and E22; 'raw' (no smoothing) competes too"}
    (common.HERE / "selected.json").write_text(json.dumps(chosen, indent=1) + "\n")
    print(f"selected: {best} (val F1 {mean_f1[best]:.4f} vs raw {mean_f1['raw']:.4f})", flush=True)


if __name__ == "__main__":
    main()

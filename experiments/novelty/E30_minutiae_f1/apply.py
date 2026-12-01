"""v3 test, once: the smoothing chosen on val (selected.json) on all 18 E27 repair sets, plus the ceiling sets.

Usage (FPR_DATA_VERSION=v3, from the repo root):
    python experiments/novelty/E30_minutiae_f1/apply.py scores [--workers N]     # minutiae F1 + ridge, all sets
    python experiments/novelty/E30_minutiae_f1/apply.py evaluate --run E09_s0_r0  # evaluate.py on one smoothed set
    python experiments/novelty/E30_minutiae_f1/apply.py analyse                   # results.md
scores: for every E27 run, raw and smoothed: per sample minutiae counts / precision / recall / F1 (common.py) and
ridge fidelity in the mask (the evaluator's ridge_region, recomputed; checked against E27's per_image.csv for the
raw sets). Also the ceiling sets (repair.py --mode ceiling: clean print in, clean print as reference). Smoothed
images are saved only for E09_s0_r0 and E22_s0_r0 (reconstructions/v3/test/<run>__<tag>/), the sets evaluate
runs evaluate.py on (E27's procedure: private cache, nothing added to evaluation/results/).
analyse: smoothed - raw per model with E27's hierarchical bootstrap (training seeds, sampler seeds, fingers), raw /
smoothed / ceiling means, and the evaluate.py headline for the two evaluated sets.
"""
import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

import config
from experiments.main.E27_seed_study import analysis as e27, runs as e27runs
from experiments.novelty.E30_minutiae_f1 import common, repair, smoothing
from fpr.data import eval_sets, image_io

SPLIT = "test"
OUT = common.MINUTIAE / SPLIT
SAVE_RUNS = ("E09_s0_r0", "E22_s0_r0")
SCORES = ("f1", "precision", "recall", "invented", "missed", "ridge")


def selected() -> tuple[dict | None, str]:
    chosen = json.loads((common.HERE / "selected.json").read_text())
    return chosen["setting"], chosen["tag"]


def smoothed_dir(run: str, tag: str) -> Path:
    return common.HERE / "reconstructions" / config.DATA_VERSION / SPLIT / f"{run}__{tag}"


def one_sample(task: tuple) -> dict:
    name, source, setting, save_dir, key, probe_id, contaminant = task
    mask, region = common.mask_and_region(SPLIT, key)
    raw = image_io.load_gray(Path(source) / f"{key}_rec.png")
    image = smoothing.smooth(raw, mask, **setting) if setting else raw
    if save_dir:
        image_io.save_png(Path(save_dir) / f"{key}_rec.png", image)
    orig = image_io.load_gray(eval_sets.layout_dir(SPLIT, "original") / f"{probe_id}.png")
    clean = common.in_region(common.clean_minutiae(SPLIT, probe_id), region)
    out = common.in_region(common.minutiae_of_image(SPLIT, name, key, image), region)
    return {"key": key, "id": probe_id, "type": contaminant, **common.score_row(clean, out),
            "ridge": common.ridge_region(orig, image, mask)}


def all_sets(setting: dict | None, tag: str) -> dict[str, tuple]:
    """{set: (source folder, smoothing setting or None, folder to save smoothed images or None)}."""
    sets = {}
    for run in e27runs.all_runs():
        sets[f"{run}__raw"] = (e27runs.recon_dir(run), None, None)
        if setting:
            sets[f"{run}__{tag}"] = (e27runs.recon_dir(run), setting, smoothed_dir(run, tag) if run in SAVE_RUNS else None)
    for model in e27runs.MODELS:
        if repair.repaired(model, "ceiling"):
            sets[repair.set_name(model, "ceiling")] = (repair.recon_dir(model, "ceiling"), None, None)
    return sets


def cache_name(name: str) -> str:
    """Raw E27 sets reuse E29's MINDTCT cache (same images)."""
    return name[:-len("__raw")] if name.endswith("__raw") else name


def scores(workers: int) -> None:
    setting, tag = selected()
    meta = eval_sets.load_meta(SPLIT)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for name, (source, s, save_dir) in all_sets(setting, tag).items():
            target = OUT / f"{name}.csv"
            if target.exists():
                print(f"{name}: done before", flush=True)
                continue
            if save_dir:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
            tasks = [(cache_name(name), str(source), s, str(save_dir) if save_dir else None, r.sample_id, r.probe_id,
                      r.contaminant) for r in meta.itertuples()]
            table = pd.DataFrame(pool.map(one_sample, tasks, chunksize=4)).sort_values("key")
            if name.endswith("__raw"):                          # the recomputed ridge must equal the evaluator's
                ref = pd.read_csv(e27runs.eval_dir(name[:-5]) / "per_image.csv").set_index("key")["ridge_region_rec"]
                gap = (table.set_index("key")["ridge"] - ref).abs().max()
                assert gap < 1e-6, f"{name}: ridge differs from per_image.csv by up to {gap}"
            table.to_csv(target.with_suffix(".partial"), index=False)
            os.replace(target.with_suffix(".partial"), target)
            if save_dir:
                (Path(save_dir) / "smoothing.json").write_text(json.dumps({"source": str(source), "setting": s,
                                                                         "tag": tag}, indent=1) + "\n")
            print(f"{name}: F1 {table['f1'].mean():.4f} P {table['precision'].mean():.4f} "
                  f"R {table['recall'].mean():.4f} ridge {table['ridge'].mean():.4f}", flush=True)


def evaluate(run: str) -> None:
    from experiments.main.E27_seed_study import evaluate_run as e27eval
    _, tag = selected()
    rec = smoothed_dir(run, tag)
    assert (rec / "smoothing.json").exists(), f"{rec}: run apply.py scores first"
    out = common.HERE / "eval" / f"{run}__{tag}"
    if (out / "probes.csv").exists():
        print(f"{out}: evaluated before", flush=True)
        return
    assert not out.exists(), f"{out} exists but is incomplete; move it aside"
    work = common.HERE / "eval" / f".work_{run}__{tag}_{int(time.time())}"
    ev = e27eval.load_evaluator()
    ev.RESULTS_DIR, ev.CACHE_DIR, ev.EVAL_DIR = work / "results", e27eval.private_cache(ev, work), work
    args = [str(eval_sets.layout_dir(SPLIT, "original")), str(eval_sets.layout_dir(SPLIT, "degraded")), str(rec),
            str(eval_sets.layout_dir(SPLIT, "mask")), "--gallery", str(eval_sets.layout_dir(SPLIT, "gallery"))]
    sys.argv = ["evaluate.py"] + args
    print(f"{run}__{tag}: evaluate.py {' '.join(args)}", flush=True)
    ev.main()
    produced = [p for p in ev.RESULTS_DIR.iterdir() if p.is_dir()]
    assert len(produced) == 1, produced
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(produced[0]), out)
    for folder in e27eval.CACHE_FOLDERS:                     # unlink, never follow, the shared cache folders
        link = ev.CACHE_DIR / folder
        if link.is_symlink():
            link.unlink()
    (out / "e30_set.json").write_text(json.dumps({"run": run, "tag": tag, "evaluator_args": args,
                                                  "work_dir_left": str(work)}, indent=1) + "\n")
    print(f"{run}__{tag}: results in {out}", flush=True)


def table_md(df: pd.DataFrame, digits: int = 4) -> str:
    cell = lambda v: "" if pd.isna(v) else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def analyse() -> None:
    setting, tag = selected()
    chosen = json.loads((common.HERE / "selected.json").read_text())
    load = lambda name: pd.read_csv(OUT / f"{name}.csv", dtype={"id": str}).sort_values("key").reset_index(drop=True)
    means, boot_rows = [], []
    variants = ["raw"] + ([tag] if setting else [])
    for model in e27runs.MODELS:
        runs_ = [r for r in e27runs.all_runs() if e27runs.parse(r)[0] == model]
        tables = {(v, r): load(f"{r}__{v}") for v in variants for r in runs_}
        ids = tables[("raw", runs_[0])]["id"].to_numpy()
        for v in variants:
            means.append({"model": model, "variant": v, **{c: float(np.mean([tables[(v, r)][c].mean() for r in runs_]))
                                                          for c in SCORES}})
        if not setting:
            continue
        for c in SCORES:
            # paired: the same runs and prints, so bootstrap the per-sample differences (shared seed draws)
            values = {"d": {e27runs.parse(r)[1:]: tables[(tag, r)][c].to_numpy(float) - tables[("raw", r)][c].to_numpy(float)
                            for r in runs_}}
            d = e27.hierarchical(values, ids, f"E30/{model}/{c}")["d"]
            boot_rows.append({"model": model, "score": c, "smoothed_minus_raw": float(np.mean(d)),
                              "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                              "p_le_0": float((d <= 0).mean())})
    for model in e27runs.MODELS:
        name = repair.set_name(model, "ceiling")
        if (OUT / f"{name}.csv").exists():
            t = load(name)
            means.append({"model": model, "variant": "ceiling (clean in)", **{c: t[c].mean() for c in SCORES}})
    per_type = []
    for model in e27runs.MODELS:
        for v in variants:
            t = pd.concat([load(f"{r}__{v}") for r in e27runs.all_runs() if e27runs.parse(r)[0] == model])
            per_type.append({"model": model, "variant": v, **t.groupby("type")["f1"].mean().round(4).to_dict()})
    heads = []
    for run in SAVE_RUNS:
        for label, folder in (("raw", e27runs.eval_dir(run)), (tag, common.HERE / "eval" / f"{run}__{tag}")):
            if (folder / "probes.csv").exists():
                h = e27.EV.headline_scores(e27.read_probes(folder)).set_index("type").loc["all"]
                heads.append({"run": run, "variant": label, "rescued": int(h["rescued"]), "broken": int(h["broken"]),
                              "net_rescue_pts": 100 * h["net_rescue"], "gate": h["gate"],
                              "fmr_delta_hi_pts": 100 * h["fmr_delta_hi"], "ridge": h["ridge_repaired"]})
    text = ["# E30: minutiae F1 diagnostics and Gabor smoothing (v3 test)\n",
            f"Smoothing chosen on v3 val (sweep.csv, selected.json): `{tag}` = {json.dumps(setting)}; val F1 "
            f"{chosen['val_f1_mean_over_models']:.4f} vs raw {chosen['val_f1_raw_mean_over_models']:.4f} (mean of "
            "E09 / E22). Test touched once, with that setting.\n",
            "## Means over E27's 9 runs per model (ceiling: one run, clean print in)\n", table_md(pd.DataFrame(means)),
            "\n## Smoothed - raw, hierarchical bootstrap 95% CI (supported when the interval excludes 0)\n",
            table_md(pd.DataFrame(boot_rows)) if boot_rows else "_no smoothing selected_",
            "\n## F1 by contaminant (pooled over the 9 runs)\n", table_md(pd.DataFrame(per_type)),
            "\n## evaluate.py headline, seed-0 runs\n", table_md(pd.DataFrame(heads)) if heads else "_not run_"]
    (common.HERE / "results.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["scores", "evaluate", "analyse"])
    parser.add_argument("--run", choices=list(SAVE_RUNS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    if args.stage == "scores":
        scores(args.workers)
    elif args.stage == "evaluate":
        assert args.run, "--run is required"
        evaluate(args.run)
    else:
        analyse()


if __name__ == "__main__":
    main()

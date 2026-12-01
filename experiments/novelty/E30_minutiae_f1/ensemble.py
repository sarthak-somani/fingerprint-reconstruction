"""Preliminary: combine k CCDF samples into one repair (pixel mean or median), the image version of the 2-of-3 vote.
Plus the MINDTCT noise floor, and minutiae F1 / ridge for E28's test sets (for the summary across experiments).

Usage (FPR_DATA_VERSION=v3, from the repo root):
    python experiments/novelty/E30_minutiae_f1/ensemble.py combine [--k5]      # write the combined repairs (CPU)
    python experiments/novelty/E30_minutiae_f1/ensemble.py scores  [--workers N]  # minutiae F1 + ridge of every set
    python experiments/novelty/E30_minutiae_f1/ensemble.py evaluate --set NAME  # evaluate.py (net rescue) on one set
    python experiments/novelty/E30_minutiae_f1/ensemble.py analyse
Samples: E27's sampler seeds r0-r2 of each network (3 training seeds per model, no new GPU work), and for training
seed 0 also r3, r4 (E27's sample.py with --root = this folder; job_ensemble.sh). Combinations, per print:
  mean2 = mean(r0, r1)    mean3 = mean(r0..r2)    median3 = median(r0..r2)    (all 3 training seeds)
  mean5 / median5 = over r0..r4                                                 (training seed 0 only)
Pixels outside the mask are identical in every sample (the sampler's projection), so only the mask region changes.
Noise floor (no network): the clean print with a tiny change inside the mask only (Gaussian noise sd 2 grey levels,
Gaussian blur sd 0.5 px, JPEG quality 95 round trip), scored against the clean print like a repair.
PRELIMINARY: k and the combination rule are not tuned on val; every variant is reported, none is selected.
"""
import argparse
import io
import json
import os
import shutil
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import config
from experiments.main.E27_seed_study import analysis as e27, runs as e27runs
from experiments.novelty.E30_minutiae_f1 import common, repair
from fpr.data import eval_sets, image_io

SPLIT = "test"
HERE = common.HERE
OUT = common.MINUTIAE / SPLIT
COMBOS = {"mean2": ("mean", 2), "mean3": ("mean", 3), "median3": ("median", 3),
          "mean5": ("mean", 5), "median5": ("median", 5)}
NOISE = ("noise2", "blur0.5", "jpeg95")
E28_RUNS = ("base_E02", "base_E02_s1", "base_E02_s2", "r07_b100k", "r07_b100k_s1", "r07_b100k_s2")
E28 = common.HERE.parent / "E28_hpo_search"


def sample_dir(model: str, s: int, r: int) -> Path:
    name = e27runs.run_name(model, s, r)
    return e27runs.recon_dir(name) if r in e27runs.SAMPLER_SEEDS else e27runs.recon_dir(name, HERE)


def combo_name(model: str, s: int, combo: str) -> str:
    return f"{model}_s{s}__{combo}"


def combo_sets(k5: bool) -> list[tuple[str, int, str]]:
    out = [(m, s, c) for m in e27runs.MODELS for s in e27runs.TRAIN_SEEDS for c in ("mean2", "mean3", "median3")]
    if k5:
        out += [(m, 0, c) for m in e27runs.MODELS for c in ("mean5", "median5")]
    return out


def rec_dir(name: str) -> Path:
    return HERE / "reconstructions" / config.DATA_VERSION / SPLIT / name


def combine_one(task: tuple) -> None:
    model, s, combo, key = task
    rule, k = COMBOS[combo]
    target = rec_dir(combo_name(model, s, combo)) / f"{key}_rec.png"
    if target.exists():
        return
    stack = np.stack([image_io.load_gray(sample_dir(model, s, r) / f"{key}_rec.png") for r in range(k)]).astype(float)
    out = stack.mean(0) if rule == "mean" else np.median(stack, axis=0)
    image_io.save_png(target, np.clip(np.round(out), 0, 255).astype(np.uint8))


def combine(k5: bool, workers: int) -> None:
    meta = eval_sets.load_meta(SPLIT)
    if k5:
        for m in e27runs.MODELS:
            for r in (3, 4):
                assert (sample_dir(m, 0, r) / e27runs.TIME_FILE).exists(), f"{m} r{r} not repaired"
    with Pool(workers) as pool:
        for model, s, combo in combo_sets(k5):
            folder = rec_dir(combo_name(model, s, combo))
            if (folder / "combine.json").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            pool.map(combine_one, [(model, s, combo, key) for key in meta["sample_id"]], chunksize=8)
            assert sum(1 for _ in folder.glob("*_rec.png")) == len(meta)
            rule, k = COMBOS[combo]
            (folder / "combine.json").write_text(json.dumps({"rule": rule, "k": k, "samples": [
                str(sample_dir(model, s, r)) for r in range(k)]}, indent=1) + "\n")
            print(f"{combo_name(model, s, combo)}: written", flush=True)


def perturb(clean: np.ndarray, mask: np.ndarray, kind: str, key: str) -> np.ndarray:
    x = clean.astype(float)
    if kind == "noise2":
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        y = x + rng.normal(0, 2.0, x.shape)
    elif kind == "blur0.5":
        y = ndimage.gaussian_filter(x, 0.5)
    else:
        buffer = io.BytesIO()
        Image.fromarray(clean).save(buffer, format="JPEG", quality=95)
        y = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("L"), float)
    out = np.where(mask, y, x)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def score_one(task: tuple) -> dict:
    name, source, noise, key, probe_id, contaminant = task
    mask, region = common.mask_and_region(SPLIT, key)
    orig = image_io.load_gray(eval_sets.layout_dir(SPLIT, "original") / f"{probe_id}.png")
    image = perturb(orig, mask, noise, key) if noise else image_io.load_gray(Path(source) / f"{key}_rec.png")
    clean = common.in_region(common.clean_minutiae(SPLIT, probe_id), region)
    out = common.in_region(common.minutiae_of_image(SPLIT, name, key, image), region)
    return {"key": key, "id": probe_id, "type": contaminant, **common.score_row(clean, out),
            "ridge": common.ridge_region(orig, image, mask)}


def score_sets(k5: bool) -> dict[str, tuple[str | None, str | None]]:
    """{set: (source folder or None, noise kind or None)} for every set this script scores."""
    sets = {combo_name(m, s, c): (str(rec_dir(combo_name(m, s, c))), None) for m, s, c in combo_sets(k5)}
    sets.update({f"noise_{n}": (None, n) for n in NOISE})
    sets.update({f"E28_{r}": (str(E28 / "reconstructions" / "v3" / SPLIT / r), None) for r in E28_RUNS})
    if k5:
        sets.update({e27runs.run_name(m, 0, r): (str(sample_dir(m, 0, r)), None)
                     for m in e27runs.MODELS for r in (3, 4)})
    return sets


def scores(k5: bool, workers: int, only: list[str] | None = None) -> None:
    meta = eval_sets.load_meta(SPLIT)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for name, (source, noise) in score_sets(k5).items():
            target = OUT / f"{name}.csv"
            if target.exists() or (only and not any(name.startswith(o) for o in only)):
                continue
            if source:
                assert sum(1 for _ in Path(source).glob("*_rec.png")) == len(meta), f"{source} incomplete"
            tasks = [(name, source, noise, r.sample_id, r.probe_id, r.contaminant) for r in meta.itertuples()]
            table = pd.DataFrame(pool.map(score_one, tasks, chunksize=4)).sort_values("key")
            table.to_csv(target.with_suffix(".partial"), index=False)
            os.replace(target.with_suffix(".partial"), target)
            print(f"{name}: F1 {table['f1'].mean():.4f} P {table['precision'].mean():.4f} "
                  f"R {table['recall'].mean():.4f} ridge {table['ridge'].mean():.4f}", flush=True)


def eval_dir(name: str) -> Path:
    return HERE / "eval" / name


def evaluate(name: str) -> None:
    """E27's evaluate procedure on reconstructions/v3/test/<name>/ (private cache, nothing in evaluation/results/)."""
    from experiments.main.E27_seed_study import evaluate_run as e27eval
    rec = e27runs.recon_dir(name, HERE) if e27runs.NAME.match(name) else rec_dir(name)
    out = eval_dir(name)
    if (out / "probes.csv").exists():
        print(f"{name}: evaluated before", flush=True)
        return
    assert not out.exists(), f"{out} exists but is incomplete; move it aside"
    assert sum(1 for _ in rec.glob("*_rec.png")) == len(eval_sets.load_meta(SPLIT)), f"{rec} incomplete"
    work = HERE / "eval" / f".work_{name}_{int(time.time())}"
    ev = e27eval.load_evaluator()
    ev.RESULTS_DIR, ev.CACHE_DIR, ev.EVAL_DIR = work / "results", e27eval.private_cache(ev, work), work
    args = [str(eval_sets.layout_dir(SPLIT, "original")), str(eval_sets.layout_dir(SPLIT, "degraded")), str(rec),
            str(eval_sets.layout_dir(SPLIT, "mask")), "--gallery", str(eval_sets.layout_dir(SPLIT, "gallery"))]
    sys.argv = ["evaluate.py"] + args
    print(f"{name}: evaluate.py {' '.join(args)}", flush=True)
    ev.main()
    produced = [p for p in ev.RESULTS_DIR.iterdir() if p.is_dir()]
    assert len(produced) == 1, produced
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(produced[0]), out)
    for folder in e27eval.CACHE_FOLDERS:                     # unlink, never follow, the shared cache folders
        link = ev.CACHE_DIR / folder
        if link.is_symlink():
            link.unlink()
    (out / "e30_set.json").write_text(json.dumps({"set": name, "evaluator_args": args, "work_dir_left": str(work)},
                                                 indent=1) + "\n")
    print(f"{name}: results in {out}", flush=True)


def eval_names(k5: bool) -> list[str]:
    names = [combo_name(m, s, c) for m, s, c in combo_sets(k5)]
    names += [repair.set_name(m, "ceiling") for m in e27runs.MODELS]
    return names


def md(df: pd.DataFrame, digits: int = 4) -> str:
    cell = lambda v: "" if pd.isna(v) else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)])


def analyse() -> None:
    load_min = lambda name: pd.read_csv(OUT / f"{name}.csv", dtype={"id": str}).sort_values("key").reset_index(drop=True)
    e29_min = lambda name: pd.read_csv(common.HERE.parent / "E29_type_oracle" / "minutiae" / f"{name}.csv",
                                       dtype={"id": str}).sort_values("key").reset_index(drop=True)
    probes = lambda folder: e27.read_probes(folder) if (folder / "probes.csv").exists() else None
    ref = e27.read_probes(e27runs.eval_dir("E09_s0_r0"))
    ids = ref["id"].to_numpy()
    clean_net = 100 * (ref["acc_clean"].astype(float) - ref["acc_deg"].astype(float)).mean()

    def per_sample(p: pd.DataFrame | None, m: pd.DataFrame) -> dict:
        out = {"f1": m["f1"].to_numpy(float), "precision": m["precision"].to_numpy(float),
               "recall": m["recall"].to_numpy(float), "ridge": m["ridge"].to_numpy(float) if "ridge" in m else None}
        if p is not None:
            assert p["key"].equals(m["key"])
            out["net"] = 100 * (p["acc_rec"].astype(float) - p["acc_deg"].astype(float)).to_numpy()
            out["ridge"] = p["ridge_region_rec"].to_numpy(float)
        return out

    rows, diffs = [], []
    for model in e27runs.MODELS:
        single = {}
        for s in e27runs.TRAIN_SEEDS:
            for r in e27runs.SAMPLER_SEEDS:
                n = e27runs.run_name(model, s, r)
                single[(s, r)] = per_sample(e27.read_probes(e27runs.eval_dir(n)), e29_min(n))
        variants = {"single sample (E27 runs)": single}
        for combo in COMBOS:
            cells = {}
            for s in e27runs.TRAIN_SEEDS:
                name = combo_name(model, s, combo)
                if (OUT / f"{name}.csv").exists():
                    cells[(s, 0)] = per_sample(probes(eval_dir(name)), load_min(name))
            if cells:
                variants[combo] = cells
        for label, cells in variants.items():
            row = {"model": model, "variant": label, "runs": len(cells)}
            for c in ("net", "ridge", "f1", "precision", "recall"):
                vals = [v[c] for v in cells.values() if v.get(c) is not None]
                row[c] = float(np.mean([v.mean() for v in vals])) if len(vals) == len(cells) else np.nan
            rows.append(row)
            if label.startswith("single"):
                continue
            for c in ("net", "ridge", "f1"):              # paired with the single samples of the same network
                if any(v.get(c) is None for v in cells.values()):
                    continue
                values = {"d": {(s, 0): cells[(s, 0)][c] - np.mean([single[(s, r)][c] for r in e27runs.SAMPLER_SEEDS],
                                                                   axis=0) for s, _ in cells}}
                d = e27.hierarchical(values, ids, f"E30/ensemble/{model}/{label}/{c}")["d"]
                diffs.append({"model": model, "variant": label, "score": c, "runs": len(cells),
                              "minus_single": float(np.mean(d)), "lo": float(np.percentile(d, 2.5)),
                              "hi": float(np.percentile(d, 97.5))})
        ceiling = repair.set_name(model, "ceiling")
        p = probes(eval_dir(ceiling))
        v = per_sample(p, load_min(ceiling))                 # apply.py scored the ceiling sets into the same folder
        rows.append({"model": model, "variant": "ceiling (clean print in)", "runs": 1,
                     **{c: (float(v[c].mean()) if v.get(c) is not None else np.nan)
                        for c in ("net", "ridge", "f1", "precision", "recall")}})
    rows.append({"model": "-", "variant": "clean print itself", "runs": 0, "net": clean_net, "ridge": 1.0, "f1": 1.0,
                 "precision": 1.0, "recall": 1.0})
    dmg = e29_min("damaged")
    rows.append({"model": "-", "variant": "damaged print (no repair)", "runs": 0, "net": 0.0,
                 "ridge": float(pd.read_csv(e27runs.eval_dir("E09_s0_r0") / "per_image.csv")["ridge_region_deg"].mean()),
                 "f1": dmg["f1"].mean(), "precision": dmg["precision"].mean(), "recall": dmg["recall"].mean()})
    for n in NOISE:
        if (OUT / f"noise_{n}.csv").exists():
            t = load_min(f"noise_{n}")
            rows.append({"model": "-", "variant": f"noise floor: clean + {n} in mask", "runs": 0, "net": np.nan,
                         "ridge": t["ridge"].mean(), "f1": t["f1"].mean(), "precision": t["precision"].mean(),
                         "recall": t["recall"].mean()})
    table, diff_table = pd.DataFrame(rows), pd.DataFrame(diffs)
    table.to_csv(HERE / "ensemble_summary.csv", index=False)
    diff_table.to_csv(HERE / "ensemble_bootstrap.csv", index=False)
    text = ["# E30 preliminary: k-sample combination, ceiling and noise floor (v3 test)\n",
            "net = net rescue (points), ridge = ridge fidelity in the mask, f1 / precision / recall = minutiae in the "
            "region. Combinations are not tuned on val; all are shown. mean5 / median5: training seed 0 only.\n",
            md(table), "\n## Combination - single sample, same networks (hierarchical bootstrap 95% CI)\n",
            md(diff_table) if len(diff_table) else "_none_"]
    (HERE / "ensemble_results.md").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["combine", "scores", "evaluate", "evaluate-all", "analyse"])
    parser.add_argument("--k5", action="store_true", help="include the 5-sample combinations (needs r3, r4)")
    parser.add_argument("--set")
    parser.add_argument("--only", nargs="+", help="scores: only the sets whose name starts with one of these")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    if args.stage == "combine":
        combine(args.k5, args.workers)
    elif args.stage == "scores":
        scores(args.k5, args.workers, args.only)
    elif args.stage == "evaluate":
        evaluate(args.set)
    elif args.stage == "evaluate-all":
        status = 0
        for name in eval_names(args.k5):
            try:
                evaluate(name)
            except Exception as error:                       # report and go on with the other sets
                print(f"{name}: FAILED {error!r}", flush=True)
                status = 1
        sys.exit(status)
    else:
        analyse()


if __name__ == "__main__":
    main()

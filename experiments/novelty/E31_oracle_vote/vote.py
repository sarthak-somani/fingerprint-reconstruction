"""E31: minutiae voting over k repairs of the same print, for every k and vote threshold m.

Usage (FPR_DATA_VERSION=v3, from the repo root):
    python experiments/novelty/E31_oracle_vote/vote.py --split val [--workers N] [--limit N]
    python experiments/novelty/E31_oracle_vote/vote.py --split test [--workers N] [--limit N]
Sets: "oracle" = E29's e07_oracle_s<t> (the E22 network trained with the true contaminant type as input), sampler
seeds 0..K-1 from sample.py (val: training seed 0; test: training seeds 0-2). On test also "E22" (no type input),
from repairs that exist already: E27's E22_s<t>_r0-r2 plus E30's E22_s0_r3, r4 (so K = 5 for seed 0, 3 for 1, 2).

The vote (a minutiae set, not an image): the k repairs' region minutiae (MINDTCT, E29's region and matching rule)
are clustered in turn: each repair's minutiae are matched one-to-one (10 px, 30 deg) to the current cluster centres;
matched ones join their cluster, the rest start new clusters; a centre is its members' mean position and circular
mean direction. The vote keeps the clusters supported by at least m of the k repairs (each repair adds at most one
member per cluster), and its F1 against the clean print's region minutiae is E29's F1. k = 1, m = 1 is a single
repair. For each k the subsets of seeds are all C(K, k) when there are at most SUBSETS of them, else SUBSETS random
ones (in random order, since clustering depends on order), the same for every print; a print's score is the mean
over subsets. MINDTCT output is cached (E29's cache for the clean prints and test seed 0, E30's for val clean prints
and E22_s0_r3 / r4, E31's minutiae/_mindtct/ for the rest).
Writes vote/<split>.csv: one row per (model, training seed, print, k, m) with F1, precision, recall, output size.
"""
import argparse
import itertools
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import pandas as pd

import config
from experiments.main.E27_seed_study import runs as e27runs
from experiments.novelty.E29_type_oracle import minutiae_metric as mm, test_stage
from experiments.novelty.E30_minutiae_f1 import common
from experiments.novelty.E31_oracle_vote import sample
from fpr.data import eval_sets

HERE = Path(__file__).resolve().parent
OUT = HERE / "vote"
K_ORACLE = 9                    # sampler seeds 0-8
SUBSETS = 8
ORACLE_SEEDS = {"val": (0,), "test": (0, 1, 2)}
E30_DIR = common.HERE


def sources(split: str, model: str, s: int) -> list[tuple[str, Path, Path]]:
    """[(set name, folder of <key>_rec.png, MINDTCT cache folder)] for one (model, training seed), seed order."""
    out = []
    if model == "oracle":
        run = f"e07_oracle_s{s}"
        for r in range(K_ORACLE):
            folder = sample.recon_dir(split, run, r)
            name = folder.name
            e29_set = split == "test" and r == test_stage.PARAMS["sampler"]["seed"]   # E29 cached its MINDTCT
            cache = mm.MINDTCT_DIR / name if e29_set else HERE / "minutiae" / "_mindtct" / split / name
            out.append((name, folder, cache))
        return out
    assert model == "E22" and split == "test"
    for r in range(5 if s == 0 else 3):
        name = e27runs.run_name("E22", s, r)
        folder = e27runs.recon_dir(name) if r < 3 else e27runs.recon_dir(name, root=E30_DIR)
        out.append((name, folder, common.mindtct_root("test", name, "x").parent))
    return out


def groups(split: str) -> list[tuple[str, int]]:
    g = [("oracle", s) for s in ORACLE_SEEDS[split]]
    return g + ([("E22", s) for s in e27runs.TRAIN_SEEDS] if split == "test" else [])


def subsets(K: int, k: int) -> list[tuple[int, ...]]:
    rng = np.random.default_rng(1000 * K + k)
    combos = list(itertools.combinations(range(K), k))
    if len(combos) > SUBSETS:
        combos = [combos[i] for i in sorted(rng.choice(len(combos), SUBSETS, replace=False))]
    return [tuple(rng.permutation(c)) for c in combos]


def cluster(sets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(centres (n, 5), support (n,)) of the clusters formed by matching each set to the current centres."""
    width = sets[0].shape[1]
    sx, sy, sc, ss = (np.zeros(0) for _ in range(4))
    count, extra = np.zeros(0, int), np.zeros((0, width - 3))
    centres = np.zeros((0, width))
    for m in sets:
        ic, im = common.match_pairs(centres, m) if len(centres) and len(m) else (np.zeros(0, int), np.zeros(0, int))
        rad = np.deg2rad(m[:, 2])
        sx[ic] += m[im, 0]; sy[ic] += m[im, 1]; sc[ic] += np.cos(rad[im]); ss[ic] += np.sin(rad[im])
        count[ic] += 1
        new = np.setdiff1d(np.arange(len(m)), im)
        sx, sy = np.r_[sx, m[new, 0]], np.r_[sy, m[new, 1]]
        sc, ss = np.r_[sc, np.cos(rad[new])], np.r_[ss, np.sin(rad[new])]
        count, extra = np.r_[count, np.ones(len(new), int)], np.vstack([extra, m[new, 3:]])
        angle = np.rad2deg(np.arctan2(ss, sc)) % 360
        centres = np.column_stack([sx / np.maximum(count, 1), sy / np.maximum(count, 1), angle, extra])
    return centres, count


def mindtct_task(task: tuple) -> None:
    src, root = task
    mm.mindtct(src, root)


def print_task(task: tuple) -> list[dict]:
    split, model, s, key, probe_id, contaminant, srcs = task
    _, region = common.mask_and_region(split, key)
    clean = common.in_region(common.clean_minutiae(split, probe_id), region)
    sets = [common.in_region(mm.mindtct(folder / f"{key}_rec.png", cache / key), region) for _, folder, cache in srcs]
    K, rows = len(sets), []
    for k in range(1, K + 1):
        acc = {m: [] for m in range(1, k + 1)}
        for subset in subsets(K, k):
            centres, support = cluster([sets[i] for i in subset])
            for m in range(1, k + 1):
                acc[m].append(common.score_row(clean, centres[support >= m]))
        for m, scored in acc.items():
            rows.append({"model": model, "train_seed": s, "key": key, "id": probe_id, "type": contaminant, "K": K,
                         "k": k, "m": m, "n_subsets": len(scored),
                         **{c: float(np.mean([x[c] for x in scored])) for c in ("f1", "precision", "recall", "n_out")}})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, default=None, help="first N prints, writes vote/debug_<split>.csv")
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    meta = eval_sets.load_meta(args.split).head(args.limit)
    plan = {g: sources(args.split, *g) for g in groups(args.split)}
    for g, srcs in plan.items():
        for name, folder, _ in srcs:
            assert (folder / sample.TIME_FILE).exists() or args.limit, f"{g}: {folder} is incomplete"
    with Pool(args.workers) as pool:              # fill the MINDTCT caches first: no two workers on one file
        pool.map(mindtct_task, [(eval_sets.layout_dir(args.split, "original") / f"{p}.png",
                                 common.mindtct_root(args.split, "clean", p)) for p in meta["probe_id"].unique()])
        jobs = {(folder / f"{r.sample_id}_rec.png", cache / r.sample_id)
                for srcs in plan.values() for _, folder, cache in srcs for r in meta.itertuples()}
        print(f"{args.split}: MINDTCT on {len(jobs)} repairs (cached ones skipped)", flush=True)
        pool.map(mindtct_task, sorted(jobs), chunksize=16)
        tasks = [(args.split, model, s, r.sample_id, r.probe_id, r.contaminant, plan[(model, s)])
                 for (model, s) in plan for r in meta.itertuples()]
        print(f"{args.split}: voting on {len(tasks)} (model, seed, print) cells", flush=True)
        rows = [x for chunk in pool.map(print_task, tasks, chunksize=4) for x in chunk]
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"debug_{args.split}.csv" if args.limit else f"{args.split}.csv")
    table.to_csv(path, index=False)
    print(table.groupby(["model", "k", "m"])["f1"].mean().unstack("m").round(4).to_string(), flush=True)
    print(f"wrote {path} ({len(table)} rows)", flush=True)


if __name__ == "__main__":
    main()

"""Check 3: do invented minutiae change from sampler seed to sampler seed while recovered ones stay put?

Usage (FPR_DATA_VERSION=v3, from the repo root):  python experiments/novelty/E30_minutiae_f1/agreement.py [--workers N]
Diagnostic on v3 test, using only what E27 / E29 already produced: for every (model, training seed, print) there
are 3 repairs (sampler seeds r0-r2) with cached MINDTCT output. Each repaired minutia in the region gets a
*support* = how many of the other two seeds have a matching minutia (E29's rule, 10 px / 30 deg, one-to-one).
Then:
  support.csv   recovered vs invented minutiae by support 0 / 1 / 2 (the question above),
  missed.csv    clean minutiae by how many of the 3 seeds recover them (0 = systematically missed),
  per_print.csv F1 of each seed, of the seed whose minutiae agree best with the other two ("pick", realisable
                without the clean print), of the best seed in hindsight ("oracle", not realisable), and of the
                2-of-3 vote set (minutiae confirmed by at least two seeds; a minutiae set, not an image),
  summary.csv / summary.md  means per model.
Nothing here selects a method: anything it suggests must be tuned on val first.
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

import config
from experiments.main.E27_seed_study import analysis as e27, runs as e27runs
from experiments.novelty.E29_type_oracle import minutiae_metric as mm
from experiments.novelty.E30_minutiae_f1 import common
from fpr.data import eval_sets

OUT = common.HERE / "agreement"
SEEDS = e27runs.SAMPLER_SEEDS


def support_counts(sets: list[np.ndarray]) -> list[np.ndarray]:
    """support[r][i] = number of other seeds with a minutia matching minutia i of seed r."""
    support = [np.zeros(len(m), int) for m in sets]
    for a in range(len(sets)):
        for b in range(a + 1, len(sets)):
            ia, ib = common.match_pairs(sets[a], sets[b])
            support[a][ia] += 1
            support[b][ib] += 1
    return support


def vote_set(sets: list[np.ndarray], support: list[np.ndarray]) -> np.ndarray:
    """Minutiae confirmed by >= 2 of the 3 seeds, each counted once: r0's supported ones, then r1's supported by
    r2 but not by r0."""
    keep = [sets[0][support[0] >= 1]]
    in_r0 = np.zeros(len(sets[1]), bool)
    in_r0[common.match_pairs(sets[1], sets[0])[0]] = True
    r1_r2 = np.zeros(len(sets[1]), bool)
    r1_r2[common.match_pairs(sets[1], sets[2])[0]] = True
    keep.append(sets[1][r1_r2 & ~in_r0])
    return np.concatenate(keep) if sum(len(k) for k in keep) else np.zeros((0, sets[0].shape[1]))


def one_print(task: tuple) -> tuple[dict, list[dict], list[int]]:
    model, s, key, probe_id, contaminant = task
    _, region = common.mask_and_region("test", key)
    clean = common.in_region(common.clean_minutiae("test", probe_id), region)
    sets = []
    for r in SEEDS:
        name = e27runs.run_name(model, s, r)
        sets.append(common.in_region(common.minutiae_of_file(
            "test", name, key, e27runs.recon_dir(name) / f"{key}_rec.png"), region))
    support = support_counts(sets)
    rows, recovered_by = [], np.zeros(len(clean), int)
    f1 = []
    for r, (m, sup) in enumerate(zip(sets, support)):
        ic, im = common.match_pairs(clean, m)
        recovered = np.zeros(len(m), bool)
        recovered[im] = True
        recovered_by[ic] += 1
        for label, sel in (("recovered", recovered), ("invented", ~recovered)):
            rows.append({"model": model, "label": label, **{f"support_{k}": int((sup[sel] == k).sum())
                                                              for k in range(len(SEEDS))}})
        f1.append(common.score_row(clean, m)["f1"])
    agree = [sup.mean() if len(sup) else 0.0 for sup in support]
    pick = int(np.argmax(agree))
    vote = common.score_row(clean, vote_set(sets, support))
    row = {"model": model, "train_seed": s, "key": key, "id": probe_id, "type": contaminant,
           **{f"f1_r{r}": f for r, f in zip(SEEDS, f1)}, "f1_mean": float(np.mean(f1)), "pick": pick,
           "f1_pick": f1[pick], "f1_oracle": float(np.max(f1)), "f1_vote": vote["f1"],
           "precision_vote": vote["precision"], "recall_vote": vote["recall"]}
    return row, rows, list(recovered_by)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--limit", type=int, default=None, help="first N prints only (debug; writes nothing)")
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    meta = eval_sets.load_meta("test").head(args.limit)
    tasks = [(m, s, r.sample_id, r.probe_id, r.contaminant)
             for m in e27runs.MODELS for s in e27runs.TRAIN_SEEDS for r in meta.itertuples()]
    with Pool(args.workers) as pool:
        results = pool.map(one_print, tasks, chunksize=8)
    per_print = pd.DataFrame([r[0] for r in results])
    support = pd.DataFrame([x for r in results for x in r[1]]).groupby(["model", "label"]).sum().reset_index()
    cols = [f"support_{k}" for k in range(len(SEEDS))]
    support[[c.replace("support", "share") for c in cols]] = support[cols].div(support[cols].sum(axis=1), axis=0)
    missed = pd.DataFrame([{"model": t[0], "recovered_by": k} for t, r in zip(tasks, results) for k in r[2]])
    missed = missed.value_counts().rename("n").reset_index().sort_values(["model", "recovered_by"])
    missed["share"] = missed["n"] / missed.groupby("model")["n"].transform("sum")

    summary = per_print.groupby("model")[["f1_r0", "f1_r1", "f1_r2", "f1_mean", "f1_pick", "f1_oracle", "f1_vote",
                                          "precision_vote", "recall_vote"]].mean().reset_index()
    boot_rows = []
    if args.limit is None:                                   # pick - mean over seeds, E27's hierarchical bootstrap
        ids = None
        for model, g in per_print.groupby("model"):
            g = g.sort_values(["train_seed", "key"])
            ids = g[g["train_seed"] == 0]["id"].to_numpy()
            # paired per training seed: pick minus the mean over that seed's 3 sampler seeds, per print
            values = {"d": {(s, 0): (g[g["train_seed"] == s]["f1_pick"] - g[g["train_seed"] == s]["f1_mean"]).to_numpy()
                            for s in e27runs.TRAIN_SEEDS}}
            d = e27.hierarchical(values, ids, f"E30/agreement/{model}")["d"]
            boot_rows.append({"model": model, "pick_minus_seed_mean": float(np.mean(d)),
                              "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))})
    boot = pd.DataFrame(boot_rows)
    text = ["# E30 check 3: minutiae agreement across sampler seeds (v3 test, E27's repairs)\n",
            "## Repaired minutiae by support (number of the other 2 seeds that reproduce them)\n",
            support.round(3).to_string(index=False),
            "\n## Clean minutiae by how many of the 3 seeds recover them\n", missed.round(3).to_string(index=False),
            "\n## Mean F1 per print\n", summary.round(4).to_string(index=False),
            "\n## Pick (best-agreeing seed) minus a random seed, hierarchical bootstrap 95% CI\n",
            boot.round(4).to_string(index=False) if len(boot) else "(skipped: --limit)"]
    print("\n".join(text), flush=True)
    if args.limit is None:
        OUT.mkdir(parents=True, exist_ok=True)
        per_print.to_csv(OUT / "per_print.csv", index=False)
        support.to_csv(OUT / "support.csv", index=False)
        missed.to_csv(OUT / "missed.csv", index=False)
        summary.to_csv(OUT / "summary.csv", index=False)
        boot.to_csv(OUT / "pick_bootstrap.csv", index=False)
        (OUT / "summary.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()

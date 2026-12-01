"""Score one E28 run on v3 val: repair every val sample with a sampler configuration and measure it.

Usage (FPR_DATA_VERSION=v3):
    python experiments/novelty/E28_hpo_search/score_val.py --prepare                      # tau + the damaged prints' row (CPU, once)
    python experiments/novelty/E28_hpo_search/score_val.py --run r07_b25k                 # the fixed sampler (the 25k screen)
    python experiments/novelty/E28_hpo_search/score_val.py --run r07_b100k --samplers full   # grid -> rule -> k = 3, 5
    python experiments/novelty/E28_hpo_search/score_val.py --run r07_b100k_s1 --sampler-of r07_b100k
Each repaired print (raw, pasted back) is MSU-normalised, as evaluate.py does, then matched with MINDTCT +
bozorth3 against every val gallery print its probe is paired with (the gallery normalised too; E12's cache).
tau = the score at which 1% of the clean val probes' impostor comparisons are accepted (E12's functions).
Per configuration it writes val_scores/<run>/<sampler>.json: accept and fmr at tau, genuine_mean, eer and
ridge (evaluate.py's ridge fidelity in the damage mask, against the normalised clean print). A file that
exists is not recomputed. --limit N scores only the first N samples, into val_scores/_smoke/.
"""
import argparse
import json
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import pandas as pd

import config
from fpr.experiments import experiment_dir
from fpr.validation import ccdf_sweep_v3 as e12
from experiments.main.E27_seed_study.evaluate_run import load_evaluator
from experiments.novelty.E28_hpo_search import rules, space
from fpr.data import eval_sets, image_io
from fpr.metrics.matching import nbis
from fpr.data.normalization import normalize

SPLIT = "val"
REFERENCE_JSON = space.HERE / "val_reference.json"
EV = load_evaluator()                         # evaluation/evaluate.py, for ridge_fidelity (forked into the pool)


def _measure(job: tuple) -> tuple[pd.DataFrame, float]:
    """One image (worker process): its bozorth3 scores against the probe's pairs and its ridge fidelity."""
    sample_id, image_path, raw, group, xyts, tmp = job
    image = image_io.load_gray(image_path)
    image = normalize(image) if raw else image
    xyt, _ = nbis.run_mindtct(image, Path(tmp) / sample_id)
    scores = group.assign(sample_id=sample_id, score=nbis.bozorth_scores(xyt, [xyts[g] for g in group["gallery_path"]]))
    clean = image_io.load_gray(eval_sets.normalized_triplet_path(SPLIT, sample_id, "clean"))
    mask = image_io.load_mask(eval_sets.triplet_path(SPLIT, sample_id, "mask"))
    return scores, EV.ridge_fidelity(clean, image, [mask])[0]


def measure(images: dict[str, Path], raw: bool, meta: pd.DataFrame, pairs: pd.DataFrame, xyts: dict,
            tau: float, workers: int) -> dict:
    """Summary of {sample_id: png}: E12's matching summary at tau + ridge, overall and per contaminant."""
    groups, probe_of = dict(tuple(pairs.groupby("probe_id"))), meta.set_index("sample_id")["probe_id"]
    with tempfile.TemporaryDirectory() as tmp, Pool(workers) as pool:
        out = pool.map(_measure, [(s, p, raw, groups[probe_of[s]], xyts, tmp) for s, p in images.items()])
    scores = pd.concat([o[0] for o in out], ignore_index=True)
    ridge = pd.Series([o[1] for o in out], index=list(images))
    kind = meta.set_index("sample_id")["contaminant"]
    genuine = scores[scores["label"] == 1].set_index("sample_id")["score"]
    by = {c: {"accept": float((genuine[ids] > tau).mean()), "ridge": float(ridge[ids].mean()), "n": len(ids)}
          for c, ids in ((c, [s for s in images if kind[s] == c]) for c in sorted(kind[list(images)].unique()))}
    return {**e12.summary(scores, tau), "ridge": float(np.nanmean(ridge)), "n": len(images), "by_contaminant": by}


def load_reference() -> dict:
    assert REFERENCE_JSON.exists(), "run score_val.py --prepare first"
    return json.loads(REFERENCE_JSON.read_text())


def tables(limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    meta = eval_sets.load_meta(SPLIT).head(limit)
    pairs = pd.read_csv(eval_sets.pairs_path(SPLIT), dtype={"probe_id": str})
    return meta, pairs, e12.gallery_xyts(pairs, experiment_dir("E12_norm_ccdf_cldice_cv") / "checkpoints")


def prepare(workers: int) -> None:
    """tau from the clean val prints and the damaged prints' row (no model): val_reference.json."""
    meta, pairs, xyts = tables()
    first = meta.drop_duplicates("probe_id")
    clean = {s: eval_sets.normalized_triplet_path(SPLIT, s, "clean") for s in first["sample_id"]}
    clean_scores = e12.match(clean, meta, pairs, xyts, workers)
    tau = e12.tau_from_clean(clean_scores)
    damaged = {s: eval_sets.normalized_triplet_path(SPLIT, s, "degraded") for s in meta["sample_id"]}
    ref = {"split": SPLIT, "data_version": config.DATA_VERSION, "tau": tau,
           "clean": e12.summary(clean_scores, tau), "damaged": measure(damaged, False, meta, pairs, xyts, tau, workers)}
    REFERENCE_JSON.write_text(json.dumps(ref, indent=1) + "\n")
    print(json.dumps({k: ref[k] for k in ("tau", "clean")}), flush=True)
    print("damaged", {k: v for k, v in ref["damaged"].items() if k != "by_contaminant"}, flush=True)


class Scorer:
    """One run's model on the GPU + the val inputs in memory; score(cfg) is cached on disk."""

    def __init__(self, run: str, workers: int, limit: int | None = None):
        from experiments.novelty.E28_hpo_search.reconstructor import TrialReconstructor   # torch: not needed by --prepare
        self.run, self.workers, self.limit = run, workers, limit
        self.meta, self.pairs, self.xyts = tables(limit)
        ref = load_reference()
        self.tau, self.damaged_accept = ref["tau"], ref["damaged"]["accept"]
        self.inputs = {s: (image_io.load_gray(eval_sets.triplet_path(SPLIT, s, "degraded")),
                           image_io.load_mask(eval_sets.triplet_path(SPLIT, s, "mask"))) for s in self.meta["sample_id"]}
        sampler = space.PARAMS["sampler"]
        self.method = TrialReconstructor(space.checkpoint(run), sampler["fixed"], seed=sampler["seed"],
                                         tile_batch=sampler["tile_batch"])
        print(f"{run}: {space.checkpoint(run)} (step {self.method.trained_steps}), kappa {self.method.diffusion['kappa']}, "
              f"{len(self.inputs)} val samples, tau {self.tau:g}, {self.method.device}", flush=True)

    def path(self, cfg: dict) -> Path:
        folder = space.HERE / "val_scores" / "_smoke" / self.run if self.limit else space.score_dir(self.run)
        return folder / f"{space.sampler_name(cfg)}.json"

    def score(self, cfg: dict) -> dict:
        path = self.path(cfg)
        if path.exists():
            return json.loads(path.read_text())
        self.method.config, start = dict(cfg), time.time()
        with tempfile.TemporaryDirectory() as tmp:
            images = {}
            for s, (degraded, mask) in self.inputs.items():
                images[s] = Path(tmp) / f"{s}.png"
                image_io.save_png(images[s], self.method.repair(degraded, mask))
            repair_s = time.time() - start
            row = measure(images, True, self.meta, self.pairs, self.xyts, self.tau, self.workers)
        row = {"run": self.run, "sampler": space.sampler_name(cfg), **cfg, **row,
               "net_rescue": row["accept"] - self.damaged_accept, "tau": self.tau,
               "seconds_repair": round(repair_s), "seconds": round(time.time() - start)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row, indent=1) + "\n")
        print({k: v for k, v in row.items() if k != "by_contaminant"}, flush=True)
        return row

    def full(self) -> dict:
        """The sampler grid, the rule, then k = 3, 5 at the chosen configuration; writes selected_sampler.json."""
        sampler = space.PARAMS["sampler"]
        rows = [self.score(cfg) for cfg in space.sampler_grid()]
        chosen = rules.select_sampler(pd.DataFrame(rows), sampler["fmr_margin"])
        rows += [self.score(dict(chosen, k=k)) for k in sampler["k"]]
        chosen = rules.select_sampler(pd.DataFrame(rows), sampler["fmr_margin"])
        if not self.limit:
            space.selected_sampler_file(self.run).write_text(json.dumps(chosen, indent=1) + "\n")
        print("selected sampler", chosen, flush=True)
        return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run")
    parser.add_argument("--samplers", choices=["fixed", "full"], default="fixed")
    parser.add_argument("--sampler-of", help="score with this other run's selected sampler")
    parser.add_argument("--workers", type=int, default=space.PARAMS["budgets"]["score_workers"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    assert config.DATA_VERSION == space.PARAMS["base"]["eval_data_version"], "score with FPR_DATA_VERSION=v3"
    nbis.require_nbis()
    if args.prepare:
        prepare(args.workers)
        return
    scorer = Scorer(args.run, args.workers, args.limit)
    if args.sampler_of:
        scorer.score(json.loads(space.selected_sampler_file(args.sampler_of).read_text()))
    elif args.samplers == "full":
        scorer.full()
    else:
        scorer.score(space.PARAMS["sampler"]["fixed"])


if __name__ == "__main__":
    main()

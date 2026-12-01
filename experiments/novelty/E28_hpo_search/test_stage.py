"""E28 on v3 test, outside the leaderboard: repair with a run's selected sampler, then evaluation/evaluate.py.

Usage (FPR_DATA_VERSION=v3):
    python experiments/novelty/E28_hpo_search/test_stage.py repair --run r07_b100k_s1 --sampler-of r07_b100k [--limit N]
    python experiments/novelty/E28_hpo_search/test_stage.py evaluate --run r07_b100k_s1 [--workers N]
repair writes reconstructions/v3/test/<run>/<id>_<type>_rec.png (the names evaluate.py reads), timing.csv
last, and sampler.json (what was used). evaluate is E27_seed_study/evaluate_run.py's procedure (its
load_evaluator and private_cache, imported): the same evaluator and arguments as run_eval.py, with the
output in eval/<run>/ and a private copy of the shared cache, so several runs can be evaluated at once
and nothing is added to evaluation/results/. Needs an A40 / L40 node (NFIQ 2).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import pandas as pd

import config
from experiments.novelty.E28_hpo_search import space
from fpr.data import eval_sets, image_io

SPLIT = "test"


def repair(run: str, sampler_of: str, limit: int | None = None) -> None:
    from experiments.novelty.E28_hpo_search.reconstructor import TrialReconstructor
    sampler = space.PARAMS["sampler"]                    # sampler_of "fixed" = the screen's sampler (smoke test)
    cfg = sampler["fixed"] if sampler_of == "fixed" else json.loads(space.selected_sampler_file(sampler_of).read_text())
    method = TrialReconstructor(space.checkpoint(run), cfg, seed=sampler["seed"], tile_batch=sampler["tile_batch"])
    out = space.test_recon_dir(run) if not limit else space.HERE / "reconstructions" / "_smoke" / run
    out.mkdir(parents=True, exist_ok=True)
    meta = eval_sets.load_meta(SPLIT).head(limit)
    print(f"{run}: {space.checkpoint(run)} (step {method.trained_steps}), {json.dumps(cfg)}, {len(meta)} samples, "
          f"{method.device}", flush=True)
    rows = []
    for row in meta.itertuples():
        degraded = image_io.load_gray(eval_sets.triplet_path(SPLIT, row.sample_id, "degraded"))
        mask = image_io.load_mask(eval_sets.triplet_path(SPLIT, row.sample_id, "mask"))
        start = time.perf_counter()
        repaired = method.repair(degraded, mask)
        rows.append({"sample_id": row.sample_id, "seconds": time.perf_counter() - start, "device": method.device})
        image_io.save_png(out / eval_sets.layout_name(row.probe_id, row.contaminant, "reconstruction"), repaired)
    (out / "sampler.json").write_text(json.dumps({"run": run, "sampler_of": sampler_of, "sampler": cfg}, indent=1) + "\n")
    timing = pd.DataFrame(rows)
    timing.to_csv(out / space.TIME_FILE, index=False)
    print(f"{run}: wrote {len(timing)} repairs to {out} ({timing['seconds'].mean():.2f} s/image)", flush=True)


def evaluate(run: str, workers: int | None = None) -> None:
    from experiments.main.E27_seed_study import evaluate_run as e27
    assert space.test_repaired(run), f"{space.test_recon_dir(run)} is incomplete; run repair first"
    out, work = space.test_eval_dir(run), space.HERE / "eval" / f".work_{run}"
    shutil.rmtree(work, ignore_errors=True)
    ev = e27.load_evaluator()
    ev.RESULTS_DIR, ev.CACHE_DIR, ev.EVAL_DIR = work / "results", e27.private_cache(ev, work), work
    if workers:
        ev.N_WORKERS = workers
    sys.argv = ["evaluate.py", str(eval_sets.layout_dir(SPLIT, "original")), str(eval_sets.layout_dir(SPLIT, "degraded")),
                str(space.test_recon_dir(run)), str(eval_sets.layout_dir(SPLIT, "mask")),
                "--gallery", str(eval_sets.layout_dir(SPLIT, "gallery"))]
    print(f"{run}: evaluate.py {' '.join(sys.argv[1:])}", flush=True)
    ev.main()
    produced = [p for p in ev.RESULTS_DIR.iterdir() if p.is_dir()]
    assert len(produced) == 1, produced
    shutil.rmtree(out, ignore_errors=True)
    shutil.move(str(produced[0]), out)
    for sub in e27.INTERMEDIATES:
        shutil.rmtree(out / sub, ignore_errors=True)
    for name in e27.CACHE_FOLDERS:                      # unlink, never follow, the shared folders
        if (ev.CACHE_DIR / name).is_symlink():
            (ev.CACHE_DIR / name).unlink()
    shutil.rmtree(work)
    print(f"{run}: results in {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["repair", "evaluate"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--sampler-of")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    assert config.DATA_VERSION == space.PARAMS["base"]["eval_data_version"], "run with FPR_DATA_VERSION=v3"
    if args.stage == "repair":
        repair(args.run, args.sampler_of or args.run, args.limit)
    else:
        evaluate(args.run, args.workers)


if __name__ == "__main__":
    main()

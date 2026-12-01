"""E29 on v3 test, outside the leaderboard: repair with an oracle run (true or deliberately wrong type), then evaluate.py.

Usage (FPR_DATA_VERSION=v3, from the repo root):
    python experiments/novelty/E29_type_oracle/test_stage.py repair --run e07_oracle_s0 --types true [--limit N]
    python experiments/novelty/E29_type_oracle/test_stage.py evaluate --run e07_oracle_s0 --types true [--workers N]
A repair set is named <run>__<types>: "true" gives every print its own contaminant (the oracle), "wrong" the next
contaminant in fpr.data.degradations.CONTAMINANTS (a diagnostic: if the repairs do not change, the model ignores the
type). Sampler: params.json "sampler" (E09 / E22's fixed configuration), torch.manual_seed(seed) before every print
as E02's reconstructor does, so each print's repair is deterministic and an interrupted repair resumes by skipping
the prints already written.
repair writes reconstructions/v3/test/<set>/<id>_<type>_rec.png (the names evaluate.py reads), appends each print's
time to timing.partial.csv and renames it to timing.csv when all are done. evaluate is E27's procedure
(experiments/main/E27_seed_study/evaluate_run.py's load_evaluator and private_cache, imported): the same evaluator and
arguments as run_eval.py, output in eval/<set>/, nothing added to evaluation/results/. It keeps the evaluator's
intermediate folders and refuses to overwrite an existing eval/<set>/. Needs an A40 / L40 node (NFIQ 2).
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import config
from fpr.data import eval_sets, image_io
from fpr.data.degradations import CONTAMINANTS

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "params.json").read_text())
SPLIT = PARAMS["test"]["split"]
FINAL_STEP = PARAMS["training"]["steps"]
TIME_FILE = "timing.csv"


def oracle_runs() -> list[str]:
    """Every trained oracle run (checkpoints/<family>_oracle_s<seed>/ that reached the final step), sorted."""
    return sorted(d.name for d in (HERE / "checkpoints").glob("*_oracle_s*")
                  if (d / f"step_{FINAL_STEP:06d}.pt").exists())


def set_name(run: str, types: str) -> str:
    return f"{run}__{types}"


def recon_dir(name: str) -> Path:
    return HERE / "reconstructions" / PARAMS["test"]["data_version"] / SPLIT / name


def eval_dir(name: str) -> Path:
    return HERE / "eval" / name


def repaired(name: str) -> bool:
    return (recon_dir(name) / TIME_FILE).exists()


def evaluated(name: str) -> bool:
    return (eval_dir(name) / "probes.csv").exists() and (eval_dir(name) / "headline.csv").exists()


def given_type(contaminant: str, types: str) -> str:
    if types == "true":
        return contaminant
    assert types == "wrong", types
    return CONTAMINANTS[(CONTAMINANTS.index(contaminant) + 1) % len(CONTAMINANTS)]


def repair(run: str, types: str, limit: int | None = None) -> None:
    from experiments.novelty.E29_type_oracle.reconstructor import TypedReconstructor
    checkpoint = HERE / "checkpoints" / run / "last.pt"
    assert (checkpoint.parent / f"step_{FINAL_STEP:06d}.pt").exists(), f"{run} has not reached step {FINAL_STEP}"
    sampler = PARAMS["sampler"]
    cfg = {k: sampler[k] for k in ("init", "t0", "project", "k")}
    method = TypedReconstructor(checkpoint, cfg, seed=sampler["seed"], tile_batch=sampler["tile_batch"])
    assert method.typed, f"{run} is not a typed checkpoint"
    name = set_name(run, types)
    out = recon_dir(name) if not limit else HERE / "runs" / "debug" / f"debug_repair_{name}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / TIME_FILE).exists():
        print(f"{name}: already complete ({out})", flush=True)
        return
    meta = eval_sets.load_meta(SPLIT).head(limit)
    (out / "sampler.json").write_text(json.dumps({"run": run, "types": types, "checkpoint": str(checkpoint),
                                                  "trained_steps": method.trained_steps, "sampler": cfg,
                                                  "seed": sampler["seed"]}, indent=1) + "\n")
    print(f"{name}: {checkpoint} (step {method.trained_steps}), {json.dumps(cfg)}, {len(meta)} samples, "
          f"{method.device}", flush=True)
    partial, start_all = out / "timing.partial.csv", time.time()
    done = 0
    for k, row in enumerate(meta.itertuples()):
        target = out / eval_sets.layout_name(row.probe_id, row.contaminant, "reconstruction")
        if target.exists():                                  # resumed: this print was written before
            continue
        degraded = image_io.load_gray(eval_sets.triplet_path(SPLIT, row.sample_id, "degraded"))
        mask = image_io.load_mask(eval_sets.triplet_path(SPLIT, row.sample_id, "mask"))
        typed_as = given_type(row.contaminant, types)
        method.set_type(typed_as)
        start = time.perf_counter()
        repaired_image = method.repair(degraded, mask)
        seconds = time.perf_counter() - start
        image_io.save_png(target, repaired_image)
        new = not partial.exists()
        with partial.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "contaminant", "given_type", "seconds", "device"])
            if new:
                writer.writeheader()
            writer.writerow({"sample_id": row.sample_id, "contaminant": row.contaminant, "given_type": typed_as,
                             "seconds": round(seconds, 4), "device": method.device})
        done += 1
        if (k + 1) % 200 == 0:
            print(f"{name}: {k + 1}/{len(meta)}  {time.time() - start_all:.0f} s", flush=True)
    written = sum(1 for _ in out.glob("*_rec.png"))
    assert written == len(meta), f"{name}: {written} repairs for {len(meta)} samples"
    os.replace(partial, out / TIME_FILE)
    print(f"{name}: wrote {done} repairs this session, {written} in all, to {out}", flush=True)


def evaluate(run: str, types: str, workers: int | None = None) -> None:
    from experiments.main.E27_seed_study import evaluate_run as e27
    name = set_name(run, types)
    assert repaired(name), f"{recon_dir(name)} is incomplete; run repair first"
    out = eval_dir(name)
    assert not out.exists(), f"{out} exists; move it aside to re-evaluate"
    work = HERE / "eval" / f".work_{name}_{int(time.time())}"
    ev = e27.load_evaluator()
    ev.RESULTS_DIR, ev.CACHE_DIR, ev.EVAL_DIR = work / "results", e27.private_cache(ev, work), work
    if workers:
        ev.N_WORKERS = workers
    args = [str(eval_sets.layout_dir(SPLIT, "original")), str(eval_sets.layout_dir(SPLIT, "degraded")),
            str(recon_dir(name)), str(eval_sets.layout_dir(SPLIT, "mask")),
            "--gallery", str(eval_sets.layout_dir(SPLIT, "gallery"))]
    sys.argv = ["evaluate.py"] + args
    print(f"{name}: evaluate.py {' '.join(args)}", flush=True)
    ev.main()
    produced = [p for p in ev.RESULTS_DIR.iterdir() if p.is_dir()]
    assert len(produced) == 1, produced
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(produced[0]), out)
    for folder in e27.CACHE_FOLDERS:                         # unlink, never follow, the shared cache folders
        link = ev.CACHE_DIR / folder
        if link.is_symlink():
            link.unlink()
    (out / "e29_set.json").write_text(json.dumps({"set": name, "run": run, "types": types, "evaluator_args": args,
                                                  "work_dir_left": str(work)}, indent=1) + "\n")
    print(f"{name}: results in {out} (private cache copy left in {work})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["repair", "evaluate"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--types", required=True, choices=["true", "wrong"])
    parser.add_argument("--limit", type=int, default=None, help="repair only the first N samples (debug)")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    assert config.DATA_VERSION == PARAMS["test"]["data_version"], "run with FPR_DATA_VERSION=v3"
    if args.stage == "repair":
        repair(args.run, args.types, args.limit)
    else:
        evaluate(args.run, args.types, args.workers)


if __name__ == "__main__":
    main()

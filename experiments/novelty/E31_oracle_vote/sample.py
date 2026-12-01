"""E31: extra sampler seeds of the oracle E22 network (E29's e07_oracle_s<t>, true type) on v3 val or test.

Usage (FPR_DATA_VERSION=v3, from the repo root):
    python experiments/novelty/E31_oracle_vote/sample.py --run e07_oracle_s0 --split val --seeds 0-8 [--limit N] [--allow-dirty]
Same network, sampler and type input as E29's test_stage.repair (params.json "sampler", every print given its own
contaminant); only the sampler seed changes (the reconstructor seeds torch with it before every print, so each
print's repair is deterministic and an interrupted set resumes). Writes
reconstructions/v3/<split>/<run>_r<seed>/<id>_<type>_rec.png and timing.csv last. Sampler seed 0 on test is E29's
own set (<run>__true), which is used in place and never rewritten. Provenance via E29's provenance.py in
runs/<time>_sample_<split>_<run>/; --limit writes under runs/debug/.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import config
from experiments.novelty.E29_type_oracle import provenance, test_stage
from fpr.data import eval_sets, image_io

HERE = Path(__file__).resolve().parent
TIME_FILE = "timing.csv"


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return list(range(lo, hi + 1))
    return [int(x) for x in text.split(",")]


def recon_dir(split: str, run: str, seed: int) -> Path:
    """Where the repairs of (run, sampler seed) live; test seed 0 is E29's set."""
    if split == "test" and seed == test_stage.PARAMS["sampler"]["seed"]:
        return test_stage.recon_dir(test_stage.set_name(run, "true"))
    return HERE / "reconstructions" / config.DATA_VERSION / split / f"{run}_r{seed}"


def set_name(split: str, run: str, seed: int) -> str:
    """MINDTCT cache / table name of a set."""
    return recon_dir(split, run, seed).name


def done(split: str, run: str, seed: int) -> bool:
    return (recon_dir(split, run, seed) / TIME_FILE).exists()


def sample(run: str, split: str, seed: int, limit: int | None, allow_dirty: bool, launch: Path | None) -> None:
    from experiments.novelty.E29_type_oracle.reconstructor import TypedReconstructor
    debug = limit is not None
    out = recon_dir(split, run, seed) if not debug else HERE / "runs" / "debug" / f"debug_{split}_{run}_r{seed}"
    if (out / TIME_FILE).exists():
        print(f"{split}/{run}_r{seed}: already complete ({out})", flush=True)
        return
    checkpoint = test_stage.HERE / "checkpoints" / run / "last.pt"
    assert (checkpoint.parent / f"step_{test_stage.FINAL_STEP:06d}.pt").exists(), f"{run} is not fully trained"
    sampler = test_stage.PARAMS["sampler"]
    cfg = {k: sampler[k] for k in ("init", "t0", "project", "k")}
    method = TypedReconstructor(checkpoint, cfg, seed=seed, tile_batch=sampler["tile_batch"])
    assert method.typed, f"{run} is not a typed checkpoint"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out / "provenance" if debug else HERE / "runs" / f"{stamp}_sample_{split}_{run}_r{seed}"
    provenance.write_run_files(run_dir, argv=sys.argv, debug=debug, allow_dirty=allow_dirty, launch_script=launch,
                               config={"run": run, "split": split, "types": "true", "sampler": cfg,
                                       "sampler_seed": seed, "checkpoint": str(checkpoint), "out": str(out),
                                       "limit": limit},
                               data_files={split: eval_sets.meta_path(split)})
    meta = eval_sets.load_meta(split).head(limit)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{split}/{run}_r{seed}: step {method.trained_steps}, {json.dumps(cfg)}, {len(meta)} samples, "
          f"{method.device}", flush=True)
    partial, start_all, n = out / "timing.partial.csv", time.time(), 0
    for k, row in enumerate(meta.itertuples()):
        target = out / eval_sets.layout_name(row.probe_id, row.contaminant, "reconstruction")
        if target.exists():
            continue
        degraded = image_io.load_gray(eval_sets.triplet_path(split, row.sample_id, "degraded"))
        mask = image_io.load_mask(eval_sets.triplet_path(split, row.sample_id, "mask"))
        method.set_type(row.contaminant)
        start = time.perf_counter()
        result = method.repair(degraded, mask)
        seconds = time.perf_counter() - start
        image_io.save_png(target, result)
        new = not partial.exists()
        with partial.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "seconds", "device"])
            if new:
                writer.writeheader()
            writer.writerow({"sample_id": row.sample_id, "seconds": round(seconds, 4), "device": method.device})
        n += 1
        if (k + 1) % 200 == 0:
            print(f"{split}/{run}_r{seed}: {k + 1}/{len(meta)}  {time.time() - start_all:.0f} s", flush=True)
    written = sum(1 for _ in out.glob("*_rec.png"))
    assert written == len(meta), f"{out}: {written} repairs for {len(meta)} samples"
    os.replace(partial, out / TIME_FILE)
    print(f"{split}/{run}_r{seed}: wrote {n} this session, {written} in all", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--seeds", required=True, help="e.g. 0-8 or 1,2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--launch-script", type=Path, default=None)
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    for seed in parse_seeds(args.seeds):
        if args.split == "test" and seed == test_stage.PARAMS["sampler"]["seed"] and args.limit is None:
            assert done("test", args.run, seed), f"E29's {args.run}__true is missing"
            print(f"test/{args.run}_r{seed}: E29's set {recon_dir('test', args.run, seed)}", flush=True)
            continue
        sample(args.run, args.split, seed, args.limit, args.allow_dirty, args.launch_script)


if __name__ == "__main__":
    main()

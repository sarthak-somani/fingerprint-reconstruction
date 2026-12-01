"""Repairs E30 needs that do not exist yet, with E09's / E22's own network and sampler (E27's build, seed 0 / 0).

Usage (FPR_DATA_VERSION=v3, from the repo root):
    python experiments/novelty/E30_minutiae_f1/repair.py --model E09 --mode ceiling [--limit N] [--allow-dirty]
Modes:
  ceiling  v3 test, but the CLEAN print goes in as the damaged input (same mask): what the network + MINDTCT give
           when nothing is missing. Its minutiae F1 against the clean print is the ceiling for the real repair.
  val      v3 val, the damaged print as usual: the repairs the smoothing sweep is tuned on.
Writes reconstructions/v3/<split>/<model>_s0_r0__<mode>/<id>_<type>_rec.png, skips prints already written (each
print's repair is deterministic: the reconstructor seeds torch before every print), timing.csv last. Provenance
(git.txt, command.txt, config.json, data.json, env, GPU, deps, launcher) goes to runs/<time>_repair_<set>/ via
E29's provenance.py; --limit writes under runs/debug/ instead and counts as a debug run.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import config
from experiments.main.E27_seed_study import runs as e27runs, sample as e27sample
from experiments.novelty.E29_type_oracle import provenance
from fpr.data import eval_sets, image_io

HERE = Path(__file__).resolve().parent
MODES = {"ceiling": ("test", "original"), "val": ("val", "degraded")}   # mode -> (split, input image)
TIME_FILE = "timing.csv"


def set_name(model: str, mode: str) -> str:
    return f"{model}_s0_r0__{mode}"


def recon_dir(model: str, mode: str) -> Path:
    return HERE / "reconstructions" / config.DATA_VERSION / MODES[mode][0] / set_name(model, mode)


def repaired(model: str, mode: str) -> bool:
    return (recon_dir(model, mode) / TIME_FILE).exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=list(e27runs.MODELS))
    parser.add_argument("--mode", required=True, choices=list(MODES))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--launch-script", type=Path, default=None)
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    split, source = MODES[args.mode]
    name = set_name(args.model, args.mode)
    debug = args.limit is not None
    out = recon_dir(args.model, args.mode) if not debug else HERE / "runs" / "debug" / f"debug_repair_{name}"
    if (out / TIME_FILE).exists():
        print(f"{name}: already complete ({out})", flush=True)
        return
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out / "provenance" if debug else HERE / "runs" / f"{stamp}_repair_{name}"
    method = e27sample.build(args.model, 0, 0)
    provenance.write_run_files(run_dir, argv=sys.argv, debug=debug, allow_dirty=args.allow_dirty,
                               launch_script=args.launch_script,
                               config={"set": name, "model": args.model, "mode": args.mode, "split": split,
                                       "input": source, "checkpoint": str(e27runs.checkpoint(args.model, 0)),
                                       "sampler": method.config, "sampler_seed": 0, "out": str(out),
                                       "limit": args.limit},
                               data_files={split: eval_sets.meta_path(split)})
    meta = eval_sets.load_meta(split).head(args.limit)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {e27runs.checkpoint(args.model, 0)} (step {method.trained_steps}), {json.dumps(method.config)}, "
          f"input = {source}, {len(meta)} samples, {method.device}, provenance in {run_dir}", flush=True)
    partial, start_all, done = out / "timing.partial.csv", time.time(), 0
    for k, row in enumerate(meta.itertuples()):
        target = out / eval_sets.layout_name(row.probe_id, row.contaminant, "reconstruction")
        if target.exists():
            continue
        image = image_io.load_gray(eval_sets.layout_dir(split, "original") / f"{row.probe_id}.png") \
            if source == "original" else image_io.load_gray(eval_sets.triplet_path(split, row.sample_id, "degraded"))
        mask = image_io.load_mask(eval_sets.triplet_path(split, row.sample_id, "mask"))
        assert image.shape == mask.shape, f"{row.sample_id}: input {image.shape} vs mask {mask.shape}"
        start = time.perf_counter()
        result = method.repair(image, mask)
        seconds = time.perf_counter() - start
        image_io.save_png(target, result)
        new = not partial.exists()
        with partial.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample_id", "seconds", "device"])
            if new:
                writer.writeheader()
            writer.writerow({"sample_id": row.sample_id, "seconds": round(seconds, 4), "device": method.device})
        done += 1
        if (k + 1) % 200 == 0:
            print(f"{name}: {k + 1}/{len(meta)}  {time.time() - start_all:.0f} s", flush=True)
    written = sum(1 for _ in out.glob("*_rec.png"))
    assert written == len(meta), f"{name}: {written} repairs for {len(meta)} samples"
    os.replace(partial, out / TIME_FILE)
    print(f"{name}: wrote {done} this session, {written} in all, to {out}", flush=True)


if __name__ == "__main__":
    main()

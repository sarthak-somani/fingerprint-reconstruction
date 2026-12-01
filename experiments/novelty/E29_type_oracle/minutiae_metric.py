"""Minutiae recovered / invented / missed inside the damage region, and their F1, for any repair set of v3 test.

Usage (FPR_DATA_VERSION=v3, from the repo root, on a node with many CPUs):
    python experiments/novelty/E29_type_oracle/minutiae_metric.py [--sets all | NAME ...] [--workers N]
Sets: "damaged" (the damaged prints themselves: the no-repair floor), E27's 18 runs (E09_s0_r0 ... E22_s2_r2;
E09_s0_r0 / E22_s0_r0 are E09 / E22's own repairs), and E29's repaired sets (<run>__true, <run>__wrong).

Per sample, as evaluation/evaluate.py does it: every print MSU-normalised (fpr.data.normalization.normalize at
evaluate.NORMALIZE_SIGMA), MINDTCT run on it (evaluate.run_mindtct, .min read with evaluate.read_min), and only the
minutiae inside the region = mask grown by evaluate.REGION_DILATE_PX (8 px) count. Matching (ours, as in
inspection/make_failure_grids.py): a clean minutia is *recovered* if an unused repaired minutia lies within MATCH_PX
pixels and MATCH_DEG degrees of it (one-to-one, minimum total distance; ridge ending vs bifurcation ignored); the
other clean minutiae are *missed*, the other repaired ones *invented*.
Scores per sample: precision R / (R + I), recall R / (R + M), F1 = 2R / (2R + I + M) (= Dice of the two sets).
No minutiae on either side: F1 = precision = recall = 1 (nothing to recover, nothing invented); one side empty: the
undefined ratio is 0 and F1 is 0. Both cases are flagged per row (empty_clean, empty_out).

Output: minutiae/<set>.csv (one row per sample; written to .partial and renamed when complete, so a finished set is
skipped on rerun) and the MINDTCT files under minutiae/_mindtct/ (clean prints shared by all sets). Each set's
counts are checked against the evaluator's per_image.csv (n_minutiae_region_orig / _rec / _deg) where one exists:
the number of disagreeing samples goes in minutiae/checks.csv.
"""
import argparse
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

import config
from fpr.data import eval_sets, image_io

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "minutiae"
MINDTCT_DIR = OUT / "_mindtct"
SPLIT = "test"
MATCH_PX, MATCH_DEG = 10.0, 30.0
E27_DIR = REPO / "experiments" / "main" / "E27_seed_study"
_EV = None


def evaluator():
    """evaluation/evaluate.py, loaded once per process (E27's loader: registers it as sys.modules['evaluate'])."""
    global _EV
    if _EV is None:
        from experiments.main.E27_seed_study import evaluate_run
        _EV = evaluate_run.load_evaluator()
    return _EV


def all_sets() -> dict[str, tuple[Path, str, Path | None]]:
    """{set: (folder of the prints, file name pattern, folder of the evaluator's per_image.csv or None)}."""
    sets = {"damaged": (eval_sets.layout_dir(SPLIT, "degraded"), "{key}.png", None)}
    from experiments.main.E27_seed_study import runs as e27runs
    for name in e27runs.all_runs():
        sets[name] = (e27runs.recon_dir(name), "{key}_rec.png", e27runs.eval_dir(name))
    from experiments.novelty.E29_type_oracle import test_stage
    for run in test_stage.oracle_runs():
        for types in ("true", "wrong"):
            name = test_stage.set_name(run, types)
            if test_stage.repaired(name):
                sets[name] = (test_stage.recon_dir(name), "{key}_rec.png", test_stage.eval_dir(name))
    return sets


def mindtct(src: Path, root: Path) -> np.ndarray:
    """MINDTCT minutiae of the normalised print `src`, cached as root.min / root.xyt."""
    ev = evaluator()
    if not (root.with_suffix(".min").exists() and root.with_suffix(".xyt").exists()):
        from fpr.data.normalization import normalize
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "norm.png"
            Image.fromarray(normalize(image_io.load_gray(src), ev.NORMALIZE_SIGMA)).save(
                png, dpi=(ev.STANDARD_PPI, ev.STANDARD_PPI))
            ev.run_mindtct(ev.find_tool("mindtct"), png, root)
    return ev.read_min(root.with_suffix(".min"))


def compare(clean: np.ndarray, out: np.ndarray) -> tuple[int, int, int]:
    """(recovered, invented, missed) with the one-to-one matching described above."""
    if len(clean) and len(out):
        dist = np.hypot(clean[:, None, 0] - out[None, :, 0], clean[:, None, 1] - out[None, :, 1])
        turn = np.abs(clean[:, None, 2] - out[None, :, 2]) % 360
        turn = np.minimum(turn, 360 - turn)
        cost = np.where((dist <= MATCH_PX) & (turn <= MATCH_DEG), dist, 1e6)
        rows, cols = linear_sum_assignment(cost)
        recovered = int((cost[rows, cols] < 1e6).sum())
    else:
        recovered = 0
    return recovered, len(out) - recovered, len(clean) - recovered


def scores(recovered: int, invented: int, missed: int) -> dict:
    n_clean, n_out = recovered + missed, recovered + invented
    if n_clean == 0 and n_out == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    return {"precision": recovered / n_out if n_out else 0.0, "recall": recovered / n_clean if n_clean else 0.0,
            "f1": 2 * recovered / (2 * recovered + invented + missed)}


def clean_minutiae(probe_id: str) -> int:
    return len(mindtct(eval_sets.layout_dir(SPLIT, "original") / f"{probe_id}.png", MINDTCT_DIR / "clean" / probe_id))


def sample_row(task: tuple) -> dict:
    """One sample of one set: region minutiae of the clean print and of the set's print, matched and scored."""
    set_name, folder, pattern, key, probe_id, contaminant = task
    ev = evaluator()
    mask = image_io.load_gray(eval_sets.layout_dir(SPLIT, "mask") / f"{key}_mask.png") > 127
    region = ndimage.binary_dilation(mask, structure=ev.disk(ev.REGION_DILATE_PX)) if mask.any() else mask
    clean = mindtct(eval_sets.layout_dir(SPLIT, "original") / f"{probe_id}.png", MINDTCT_DIR / "clean" / probe_id)
    out = mindtct(Path(folder) / pattern.format(key=key), MINDTCT_DIR / set_name / key)
    clean, out = clean[ev.inside(clean, region)], out[ev.inside(out, region)]
    recovered, invented, missed = compare(clean, out)
    return {"key": key, "id": probe_id, "type": contaminant, "n_clean": len(clean), "n_out": len(out),
            "recovered": recovered, "invented": invented, "missed": missed, **scores(recovered, invented, missed),
            "empty_clean": len(clean) == 0, "empty_out": len(out) == 0}


def check(set_name: str, table: pd.DataFrame, eval_folder: Path | None) -> dict:
    """Disagreements with the evaluator's own region counts (per_image.csv), where it has them."""
    if set_name == "damaged":
        candidates = sorted(E27_DIR.glob("eval/*/per_image.csv"))
        source, column = (candidates[0] if candidates else None), "n_minutiae_region_deg"
    else:
        source, column = (eval_folder / "per_image.csv" if eval_folder else None), "n_minutiae_region_rec"
    if source is None or not source.exists():
        return {"set": set_name, "checked": 0, "clean_mismatch": None, "out_mismatch": None, "source": None}
    ref = pd.read_csv(source).set_index("key")
    joined = table.set_index("key").join(ref[["n_minutiae_region_orig", column]], how="inner")
    return {"set": set_name, "checked": len(joined),
            "clean_mismatch": int((joined["n_clean"] != joined["n_minutiae_region_orig"]).sum()),
            "out_mismatch": int((joined["n_out"] != joined[column]).sum()), "source": str(source)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", nargs="+", default=["all"])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    assert config.DATA_VERSION == "v3", "run with FPR_DATA_VERSION=v3"
    known = all_sets()
    wanted = list(known) if args.sets == ["all"] else args.sets
    missing = [s for s in wanted if s not in known]
    assert not missing, f"unknown or unrepaired sets: {missing}; known: {list(known)}"
    meta = eval_sets.load_meta(SPLIT)
    OUT.mkdir(parents=True, exist_ok=True)
    checks_path = OUT / "checks.csv"
    with Pool(args.workers) as pool:
        probes = sorted(meta["probe_id"].unique())           # clean prints first: one writer per file
        pool.map(clean_minutiae, probes, chunksize=4)
        print(f"clean prints: {len(probes)} done", flush=True)
        for set_name in wanted:
            target = OUT / f"{set_name}.csv"
            if target.exists():
                print(f"{set_name}: done before ({target})", flush=True)
                continue
            folder, pattern, eval_folder = known[set_name]
            tasks = [(set_name, str(folder), pattern, r.sample_id, r.probe_id, r.contaminant) for r in meta.itertuples()]
            table = pd.DataFrame(pool.map(sample_row, tasks, chunksize=8)).sort_values("key")
            partial = target.with_suffix(".partial")
            table.to_csv(partial, index=False)
            os.replace(partial, target)
            result = check(set_name, table, eval_folder)
            pd.DataFrame([result]).to_csv(checks_path, mode="a", header=not checks_path.exists(), index=False)
            pooled = 2 * table["recovered"].sum() / (2 * table["recovered"].sum() + table["invented"].sum()
                                                     + table["missed"].sum())
            print(f"{set_name}: F1 mean {table['f1'].mean():.4f} (pooled {pooled:.4f}), precision "
                  f"{table['precision'].mean():.4f}, recall {table['recall'].mean():.4f}; check {result}", flush=True)


if __name__ == "__main__":
    main()

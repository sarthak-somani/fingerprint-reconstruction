"""E30 shared pieces: region minutiae of any print, matched to the clean print's, plus ridge fidelity in the mask.

Everything follows E29's minutiae_metric.py (imported): MSU normalisation, MINDTCT, region = mask grown by the
evaluator's REGION_DILATE_PX, one-to-one matching within MATCH_PX / MATCH_DEG. MINDTCT output is cached per print:
on v3 test the clean, damaged and E27 sets reuse E29's cache (minutiae/_mindtct/), everything else goes to
E30's minutiae/_mindtct/<split>/<set>/.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: makes config/fpr importable

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from experiments.main.E27_seed_study import runs as e27runs
from experiments.novelty.E29_type_oracle import minutiae_metric as mm
from fpr.data import eval_sets, image_io
from fpr.data.normalization import normalize

HERE = Path(__file__).resolve().parent
MINUTIAE = HERE / "minutiae"
E29_SETS = {"clean", "damaged", *e27runs.all_runs()}       # cached by E29 on v3 test


def mindtct_root(split: str, set_name: str, name: str) -> Path:
    if split == "test" and set_name in E29_SETS:
        return mm.MINDTCT_DIR / set_name / name
    return MINUTIAE / "_mindtct" / split / set_name / name


def minutiae_of_file(split: str, set_name: str, name: str, src: Path) -> np.ndarray:
    return mm.mindtct(src, mindtct_root(split, set_name, name))


def minutiae_of_image(split: str, set_name: str, name: str, image: np.ndarray) -> np.ndarray:
    root = mindtct_root(split, set_name, name)
    if root.with_suffix(".min").exists() and root.with_suffix(".xyt").exists():
        return mm.evaluator().read_min(root.with_suffix(".min"))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "print.png"
        image_io.save_png(src, image)
        return mm.mindtct(src, root)


def clean_minutiae(split: str, probe_id: str) -> np.ndarray:
    return minutiae_of_file(split, "clean", probe_id, eval_sets.layout_dir(split, "original") / f"{probe_id}.png")


def mask_and_region(split: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    ev = mm.evaluator()
    mask = image_io.load_gray(eval_sets.layout_dir(split, "mask") / f"{key}_mask.png") > 127
    region = ndimage.binary_dilation(mask, structure=ev.disk(ev.REGION_DILATE_PX)) if mask.any() else mask
    return mask, region


def in_region(mnt: np.ndarray, region: np.ndarray) -> np.ndarray:
    return mnt[mm.evaluator().inside(mnt, region)]


def match_pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices (ia, ib) of the one-to-one matches between minutiae sets a and b (E29's rule)."""
    if not (len(a) and len(b)):
        return np.zeros(0, int), np.zeros(0, int)
    dist = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    turn = np.abs(a[:, None, 2] - b[None, :, 2]) % 360
    turn = np.minimum(turn, 360 - turn)
    cost = np.where((dist <= mm.MATCH_PX) & (turn <= mm.MATCH_DEG), dist, 1e6)
    rows, cols = linear_sum_assignment(cost)
    keep = cost[rows, cols] < 1e6
    return rows[keep], cols[keep]


def ridge_region(orig: np.ndarray, image: np.ndarray, mask: np.ndarray) -> float:
    """The evaluator's ridge_region score: ridge fidelity in the mask, both prints MSU-normalised first."""
    ev = mm.evaluator()
    return ev.ridge_fidelity(normalize(orig, ev.NORMALIZE_SIGMA), normalize(image, ev.NORMALIZE_SIGMA), [mask])[0]


def score_row(clean: np.ndarray, out: np.ndarray) -> dict:
    """clean / out: region minutiae. Counts and E29's precision / recall / F1."""
    recovered, invented, missed = mm.compare(clean, out)
    return {"n_clean": len(clean), "n_out": len(out), "recovered": recovered, "invented": invented,
            "missed": missed, **mm.scores(recovered, invented, missed)}

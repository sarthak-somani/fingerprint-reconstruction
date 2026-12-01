"""The E28 search space: which trials exist, what each run is called and where its files go.

A *trial* is one setting of the searched hyperparameters (params.json 'space' / 'references'), e.g. r07 or
ref_e07. A *run* is a trial trained for a budget with a training seed: r07_b25k, r07_b100k, r07_b100k_s1.
base_E02 / base_E07 (and base_E07_s1, ...) are the existing 100k checkpoints of E02_resshift and
E07_aux_minutiae_cldice (seeds 1, 2 from E27_seed_study): never retrained here, only sampled.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PARAMS = json.loads((HERE / "params.json").read_text())
TRIALS_JSON = HERE / "trials.json"
RUN = re.compile(r"^(?P<trial>r\d\d|ref_e02|ref_e07b?)_b(?P<k>\d+)k(_s(?P<seed>\d+))?$")
BASE = re.compile(r"^base_(?P<model>E02|E07)(_s(?P<seed>\d+))?$")
BASE_SOURCES = {"E02": "E02_resshift", "E07": "E07_aux_minutiae_cldice"}
TIME_FILE = "timing.csv"                 # written last by a test repair: the set is complete when it exists


def round_sig(x: float, digits: int = 2) -> float:
    return float(f"{x:.{digits}g}")


def sample_trials(space: dict = PARAMS["space"]) -> dict[str, dict]:
    """{r01: settings, ...}: `random_trials` draws from the space, the same for a given seed."""
    rng, trials = np.random.default_rng(space["seed"]), {}
    for i in range(1, space["random_trials"] + 1):
        aux = {}
        for name, r in space["aux_losses"].items():        # two draws per term, used or not: stable streams
            off, u = rng.random() < r["off"], rng.random()
            if not off:
                aux[name] = round_sig(math.exp(math.log(r["low"]) + u * (math.log(r["high"]) - math.log(r["low"]))))
        trials[f"r{i:02d}"] = {"aux_losses": aux, "eta_max": float(rng.choice(space["eta_max"])),
                               "kappa": float(rng.choice(space["kappa"])),
                               "mask_loss_weight": float(rng.choice(space["mask_loss_weight"])), "seed": 0}
    return trials


def all_trials() -> dict[str, dict]:
    """References first, then the random trials. trials.json (written once) is the record."""
    refs = {k: v for k, v in PARAMS["references"].items() if not k.startswith("_")}
    return {**refs, **sample_trials()}


def write_trials() -> dict[str, dict]:
    """Write trials.json if missing; otherwise check that it still equals what the space gives."""
    trials = all_trials()
    if TRIALS_JSON.exists():
        assert json.loads(TRIALS_JSON.read_text()) == trials, "trials.json differs from params.json's space"
    else:
        TRIALS_JSON.write_text(json.dumps(trials, indent=1) + "\n")
    return trials


def run_name(trial: str, steps: int, seed: int | None = None) -> str:
    """seed None = the trial's own seed (no suffix); otherwise a confirmation seed."""
    return f"{trial}_b{steps // 1000}k" + ("" if seed is None else f"_s{seed}")


def parse(run: str) -> tuple[str, int, int | None]:
    """run -> (trial, steps, seed or None)."""
    m = RUN.match(run)
    assert m, f"run names look like r07_b25k or r07_b100k_s1, got {run!r}"
    return m["trial"], int(m["k"]) * 1000, None if m["seed"] is None else int(m["seed"])


def settings(run: str) -> dict:
    """The trial's settings with the run's steps and training seed filled in."""
    trial, steps, seed = parse(run)
    cfg = dict(all_trials()[trial])
    return dict(cfg, steps=steps, seed=cfg["seed"] if seed is None else seed)


def checkpoint(run: str) -> Path:
    """last.pt of a run, or of an existing E02 / E07 model for base_* names."""
    base = BASE.match(run)
    if not base:
        return HERE / "checkpoints" / run / "last.pt"
    source, seed = BASE_SOURCES[base["model"]], int(base["seed"] or 0)
    from fpr.experiments import experiment_dir
    if seed == 0:
        return experiment_dir(source) / "checkpoints" / "last.pt"
    return experiment_dir("E27_seed_study") / "checkpoints" / f"{source}_s{seed}" / "last.pt"


def trained(run: str) -> bool:
    """The run reached its final step (the trainer saves step_<final>.pt together with last.pt)."""
    steps = 100_000 if BASE.match(run) else parse(run)[1]
    return (checkpoint(run).parent / f"step_{steps:06d}.pt").exists()


def sampler_name(cfg: dict) -> str:
    start = {"e02_x0": "one", "y0": "y0"}[cfg["init"]]
    return f"{start}_t{cfg['t0']}" + ("_proj" if cfg["project"] else "") + (f"_k{cfg['k']}" if cfg.get("k", 1) > 1 else "")


def sampler_grid(sampler: dict = PARAMS["sampler"]) -> list[dict]:
    """plain (the full chain), then every start x t0 x projection of the grid, all with k = 1."""
    grid = sampler["grid"]
    return [sampler["plain"]] + [{"init": i, "t0": t, "project": p, "k": 1}
                                 for i in grid["inits"] for t in grid["t0"] for p in grid["project"]]


def score_dir(run: str) -> Path:
    return HERE / "val_scores" / run


def score_file(run: str, cfg: dict) -> Path:
    return score_dir(run) / f"{sampler_name(cfg)}.json"


def selected_sampler_file(run: str) -> Path:
    """Written by score_val.py --samplers full: the run's sampler chosen on val."""
    return score_dir(run) / "selected_sampler.json"


def test_recon_dir(run: str) -> Path:
    return HERE / "reconstructions" / "v3" / "test" / run


def test_eval_dir(run: str) -> Path:
    return HERE / "eval" / run


def test_repaired(run: str) -> bool:
    return (test_recon_dir(run) / TIME_FILE).exists()


def test_evaluated(run: str) -> bool:
    return (test_eval_dir(run) / "probes.csv").exists() and (test_eval_dir(run) / "headline.csv").exists()

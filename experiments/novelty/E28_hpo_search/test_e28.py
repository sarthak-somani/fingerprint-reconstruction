"""Tests for E28_hpo_search: the space, run names, the trainer patch, the schedule and the selection rules."""
import json

import pandas as pd
import pytest

from experiments.novelty.E28_hpo_search import rules, space
from experiments.novelty.E28_hpo_search.reconstructor import numbers, schedule_of
from experiments.novelty.E28_hpo_search.train import SOURCE, run_params
from fpr import experiments
from fpr.training import train_aux


def test_space_is_deterministic_and_in_range():
    a, b = space.sample_trials(), space.sample_trials()
    assert a == b and len(a) == space.PARAMS["space"]["random_trials"]
    s = space.PARAMS["space"]
    for name, cfg in a.items():
        assert space.RUN.match(space.run_name(name, 25000))
        assert cfg["eta_max"] in s["eta_max"] and cfg["kappa"] in s["kappa"]
        assert cfg["mask_loss_weight"] in s["mask_loss_weight"]
        for term, lam in cfg["aux_losses"].items():
            assert s["aux_losses"][term]["low"] <= lam <= s["aux_losses"][term]["high"]
    assert len({json.dumps(c, sort_keys=True) for c in a.values()}) == len(a)       # no duplicate trials


def test_run_names_and_settings():
    assert space.parse("r07_b25k") == ("r07", 25000, None)
    assert space.parse("ref_e07b_b100k_s2") == ("ref_e07b", 100000, 2)
    assert space.settings("ref_e07b_b25k")["seed"] == 1                 # the trial's own seed
    assert space.settings("ref_e07_b100k_s2")["seed"] == 2 and space.settings("r01_b100k")["steps"] == 100000
    with pytest.raises(AssertionError):
        space.parse("base_E07")
    assert space.checkpoint("base_E07").parts[-3:] == ("E07_aux_minutiae_cldice", "checkpoints", "last.pt")
    assert "E27_seed_study" in str(space.checkpoint("base_E02_s1"))
    assert space.sampler_name(space.PARAMS["sampler"]["fixed"]) == "one_t2_proj"
    assert space.sampler_name({"init": "y0", "t0": 15, "project": False, "k": 3}) == "y0_t15_k3"
    assert len(space.sampler_grid()) == 9


def test_e07_settings_reproduce_e07():
    e07 = experiments.load_params(SOURCE)
    assert run_params(space.settings("ref_e07_b100k")) == e07


def test_run_settings_reach_the_trainer_params():
    cfg = dict(space.settings("r01_b25k"), aux_losses={"cv_edge": 0.3}, eta_max=0.75, kappa=3.0, mask_loss_weight=5.0)
    params = run_params(cfg, workers=4)
    assert params["aux_losses"] == {"cv_edge": 0.3} and params["aux"]["eta_max"] == 0.75
    assert params["diffusion"]["kappa"] == 3.0 and params["diffusion"]["mask_loss_weight"] == 5.0
    assert params["training"]["steps"] == 25000 and params["training"]["workers"] == 4
    assert train_aux.build_schedule(params["diffusion"])["kappa"] == 3.0
    assert experiments.load_params(SOURCE)["diffusion"]["kappa"] == 2.0      # E07's own params untouched


def test_schedule_follows_kappa():
    e02 = json.loads((space.REPO / "experiments/main/E02_resshift/params.json").read_text())["diffusion"]
    base, wide = schedule_of(numbers(e02)), schedule_of(dict(numbers(e02), kappa=3.0))
    assert base["kappa"] == 2.0 and wide["kappa"] == 3.0 and wide["steps"] == base["steps"]
    assert wide["eta"][1].item() == pytest.approx((e02["min_noise"] / 3.0) ** 2, rel=1e-4)
    assert wide["eta"][-1].item() == pytest.approx(e02["sqrt_eta_end"] ** 2, rel=1e-4)


def table(rows):
    return pd.DataFrame(rows, columns=["trial", "fmr", "accept", "genuine_mean", "ridge"])


def test_promotion_rule():
    t = table([("ref_e07", 0.006, 0.66, 43.0, 0.940), ("ref_e02", 0.006, 0.65, 42.5, 0.939),
               ("r01", 0.006, 0.67, 44.0, 0.945),          # best on both
               ("r02", 0.020, 0.70, 46.0, 0.950),          # fails the FMR check
               ("r03", 0.007, 0.66, 43.5, 0.930), ("r04", 0.005, 0.64, 42.0, 0.944)])
    assert rules.promote(t, "ref_e07", 0.005, 2) == ["r01", "r03"] or rules.promote(t, "ref_e07", 0.005, 2) == ["r01", "r04"]
    assert "r02" not in rules.promote(t, "ref_e07", 0.005, 5) and "ref_e07" not in rules.promote(t, "ref_e07", 0.005, 5)
    assert rules.ranked(t, 0.011)["trial"].iloc[0] == "r01"
    assert rules.beyond_noise(44.0, 43.0, 43.4) and not rules.beyond_noise(43.3, 43.0, 43.4)


def test_sampler_rule():
    rows = pd.DataFrame([
        {"init": "y0", "t0": 15, "project": False, "k": 1, "fmr": 0.006, "accept": 0.65, "genuine_mean": 43.0},
        {"init": "e02_x0", "t0": 2, "project": True, "k": 1, "fmr": 0.006, "accept": 0.66, "genuine_mean": 43.4},
        {"init": "e02_x0", "t0": 4, "project": True, "k": 1, "fmr": 0.006, "accept": 0.66, "genuine_mean": 43.4},
        {"init": "e02_x0", "t0": 3, "project": False, "k": 1, "fmr": 0.020, "accept": 0.70, "genuine_mean": 45.0}])
    assert rules.select_sampler(rows, 0.005) == {"init": "e02_x0", "t0": 2, "project": True, "k": 1}   # fewer steps
    better = {"init": "e02_x0", "t0": 2, "project": True, "k": 3, "fmr": 0.006, "accept": 0.67, "genuine_mean": 43.0}
    same = dict(better, k=5, accept=0.66, genuine_mean=43.4)
    assert rules.select_sampler(pd.concat([rows, pd.DataFrame([better, same])]), 0.005)["k"] == 3
    assert rules.select_sampler(pd.concat([rows, pd.DataFrame([same])]), 0.005)["k"] == 1           # not strictly better

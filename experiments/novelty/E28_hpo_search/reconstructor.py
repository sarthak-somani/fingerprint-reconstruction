"""E28 as a Reconstructor: a run's trained ResShift model, sampled with E09's CCDF sampler.

Differences from fpr.models.reconstructors.CcdfReconstructor (E09's sampler): the schedule is built from the checkpoint's own
'diffusion' settings (kappa is searched here, E09 assumes E02's), and `k` samples can be averaged (in the
model's range, before rounding to 8 bits). build_reconstructor reads selected.json, written by driver.py:
{"run": ..., "sampler": {"init", "t0", "project", "k"}}.
"""
import json
from pathlib import Path

import numpy as np
import torch

from fpr.models import inputs
from fpr.models.schedule import build_schedule, sqrt_eta_schedule
from fpr.models import ccdf
from experiments.main.E09_ccdf.reconstructor import E02_PARAMS
from fpr.models.reconstructors import CcdfReconstructor
from experiments.novelty.E28_hpo_search import space

HERE = Path(__file__).resolve().parent


def numbers(block: dict) -> dict:
    return {k: v for k, v in block.items() if not k.startswith("_")}


def schedule_of(diffusion: dict) -> dict:
    """ResShift's schedule for a checkpoint's 'diffusion' block (as E07's train.py builds it)."""
    sqrt_eta = sqrt_eta_schedule(diffusion["steps"], diffusion["kappa"], diffusion["min_noise"],
                                 diffusion["sqrt_eta_end"], diffusion["power"])
    return build_schedule(sqrt_eta, diffusion["kappa"])


class TrialReconstructor(CcdfReconstructor):
    name = "hpo_ccdf"

    def __init__(self, checkpoint: Path, config: dict, seed: int = 0, tile_batch: int = 64):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["params"]
        assert numbers(saved["model"]) == numbers(E02_PARAMS["model"]), f"{checkpoint}: network differs from E02's"
        # No 'diffusion' block is passed: kappa is searched, so the schedule comes from the checkpoint (below).
        super().__init__({"model": numbers(E02_PARAMS["model"])}, {"tile_batch": tile_batch, "seed": seed},
                         checkpoint, dict(config))
        self.diffusion = numbers(saved["diffusion"])
        self.schedule = schedule_of(self.diffusion)

    @torch.no_grad()
    def sample_tiles(self, tiles: np.ndarray, tile_masks: np.ndarray, tile_fgs: np.ndarray) -> np.ndarray:
        """uint8 (N, P, P) damaged tiles -> uint8 (N, P, P) repaired tiles: the mean of k CCDF samples."""
        out, batch, k = [], self.params["tile_batch"], self.config.get("k", 1)
        for start in range(0, len(tiles), batch):
            parts = [inputs.tile_inputs(t, m, f) for t, m, f in
                     zip(*(a[start:start + batch] for a in (tiles, tile_masks, tile_fgs)))]
            y0, mask, cond = (torch.cat(p).to(self.device) for p in zip(*parts))
            x_init = ccdf.starting_estimate(self.config["init"], self.net, None, y0, cond, self.schedule)
            x0 = sum(ccdf.sample(self.net, y0, mask, cond, x_init, self.config["t0"], self.config["project"],
                                 self.schedule) for _ in range(k)) / k
            out.append((inputs.from_model_range(x0) * 255).round().byte().cpu().numpy()[:, 0])
        return np.concatenate(out)


def build_reconstructor(params: dict) -> TrialReconstructor:
    selected = json.loads((HERE / params["inference"]["selected"]).read_text())
    return TrialReconstructor(space.checkpoint(selected["run"]), selected["sampler"],
                              seed=params["inference"]["seed"], tile_batch=params["inference"]["tile_batch"])

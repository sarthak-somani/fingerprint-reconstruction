"""E29 as a Reconstructor: a run's trained ResShift model, sampled with E09's CCDF sampler, with or without type planes.

Builds the network from the checkpoint's own saved 'model' block (cond_channels 4 for the baseline arms, 10 for the
oracle arms), and its schedule from the checkpoint's 'diffusion' block. The sampler is E09's (fpr/models/ccdf.py).
For a typed checkpoint, set_type() gives the print's type: a contaminant name (oracle), a 6-vector of
probabilities (a classifier, later), or None (unknown = zeros); every tile of the next repair() gets those planes.
Reconstructor.repair() has no sample argument, so the caller sets the type before each print.
"""
from pathlib import Path

import numpy as np
import torch

from fpr.models import inputs
from fpr.models.reconstructors import ResShiftReconstructor
from fpr.models.schedule import build_schedule, sqrt_eta_schedule
from fpr.models import ccdf
from fpr.models.reconstructors import CcdfReconstructor
from experiments.novelty.E29_type_oracle import type_cond


def numbers(block: dict) -> dict:
    return {k: v for k, v in block.items() if not k.startswith("_")}


def schedule_of(diffusion: dict) -> dict:
    sqrt_eta = sqrt_eta_schedule(diffusion["steps"], diffusion["kappa"], diffusion["min_noise"],
                                 diffusion["sqrt_eta_end"], diffusion["power"])
    return build_schedule(sqrt_eta, diffusion["kappa"])


class TypedReconstructor(CcdfReconstructor):
    name = "e29_ccdf"

    def __init__(self, checkpoint: Path, config: dict, seed: int = 0, tile_batch: int = 64):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["params"]
        self.typed = "type_conditioning" in saved
        expected = type_cond.COND_CHANNELS if self.typed else type_cond.BASE_COND_CHANNELS
        assert saved["model"]["cond_channels"] == expected, f"{checkpoint}: cond_channels does not match its type setting"
        # Skip CcdfReconstructor.__init__ (it builds E02's 4-channel network); take ResShiftReconstructor's.
        ResShiftReconstructor.__init__(self, {"model": numbers(saved["model"])},
                                       {"tile_batch": tile_batch, "seed": seed}, checkpoint)
        assert config["init"] != "regressor", "no regression control here"
        self.config, self.regressor = dict(config), None
        self.diffusion = numbers(saved["diffusion"])
        self.schedule = schedule_of(self.diffusion)
        self.type_vec = None

    def set_type(self, value: str | list[float] | None) -> None:
        """The type of the next print: a contaminant name, a 6-vector of probabilities, or None (unknown)."""
        if not self.typed:
            return
        if value is None or isinstance(value, str):
            self.type_vec = type_cond.one_hot([value])
        else:
            vec = torch.tensor(value, dtype=torch.float32)[None]
            assert vec.shape == (1, type_cond.N_TYPES), vec.shape
            self.type_vec = vec

    @torch.no_grad()
    def sample_tiles(self, tiles: np.ndarray, tile_masks: np.ndarray, tile_fgs: np.ndarray) -> np.ndarray:
        """uint8 (N, P, P) damaged tiles -> uint8 (N, P, P) repaired tiles: the mean of k CCDF samples."""
        assert not self.typed or self.type_vec is not None, "typed model: call set_type() before repair()"
        out, batch, k = [], self.params["tile_batch"], self.config.get("k", 1)
        for start in range(0, len(tiles), batch):
            parts = [inputs.tile_inputs(t, m, f) for t, m, f in
                     zip(*(a[start:start + batch] for a in (tiles, tile_masks, tile_fgs)))]
            y0, mask, cond = (torch.cat(p).to(self.device) for p in zip(*parts))
            if self.typed:
                cond = type_cond.append(cond, self.type_vec.expand(len(cond), -1))
            x_init = ccdf.starting_estimate(self.config["init"], self.net, None, y0, cond, self.schedule)
            x0 = sum(ccdf.sample(self.net, y0, mask, cond, x_init, self.config["t0"], self.config["project"],
                                 self.schedule) for _ in range(k)) / k
            out.append((inputs.from_model_range(x0) * 255).round().byte().cpu().numpy()[:, 0])
        return np.concatenate(out)

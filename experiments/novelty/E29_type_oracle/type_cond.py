"""The contaminant type as extra conditioning channels for E02's U-Net.

The type is a 6-vector over fpr.data.degradations.CONTAMINANTS: one-hot (the oracle, from the sample's own label),
softmax probabilities (a classifier, later) or all zeros ("unknown", also what label dropout produces). It is
broadcast to six constant planes and appended to the model's 4 condition channels (damaged print, mask,
cos 2theta, sin 2theta), so cond has 10 channels and UNet(cond_channels=10).

install() patches fpr.models.inputs.batch_inputs, which E02's and E07's trainers (fpr/training/train_resshift.py,
train_aux.py) both call, so neither trainer is edited. Repair tiles get the same planes from the reconstructor (reconstructor.py).
"""
import torch

from fpr.data.degradations import CONTAMINANTS

N_TYPES = len(CONTAMINANTS)
BASE_COND_CHANNELS = 4
COND_CHANNELS = BASE_COND_CHANNELS + N_TYPES


def one_hot(names: list[str | None]) -> torch.Tensor:
    """(B, 6) float32 one-hot rows; None or '' = unknown = zeros. Raises on a name that is not a contaminant."""
    vec = torch.zeros(len(names), N_TYPES)
    for row, name in enumerate(names):
        if name:
            if name not in CONTAMINANTS:
                raise ValueError(f"unknown contaminant {name!r}; expected one of {CONTAMINANTS}")
            vec[row, CONTAMINANTS.index(name)] = 1.0
    return vec


def planes(vec: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(B, 6) -> (B, 6, H, W) constant planes."""
    return vec[:, :, None, None].expand(-1, -1, height, width)


def append(cond: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """cond (B, 4, H, W) + the type planes -> (B, 10, H, W)."""
    assert cond.shape[1] == BASE_COND_CHANNELS, cond.shape
    vec = vec.to(device=cond.device, dtype=cond.dtype)
    return torch.cat([cond, planes(vec, cond.shape[2], cond.shape[3])], dim=1)


def batch_type_vector(batch: dict, label_dropout: float = 0.0) -> torch.Tensor:
    """(B, 6) type vector of a training or validation batch.

    A batch with a "type" entry (the fixed validation patches; later a classifier's probabilities) uses it as it
    is. Otherwise the vector is the one-hot of batch["contaminant"] (FixedTrainDataset's label), and each row is
    zeroed with probability label_dropout (the "unknown" token; no random number is drawn when it is 0, so the
    random streams stay those of the baseline run).
    """
    if "type" in batch:
        return batch["type"].float()
    vec = one_hot(list(batch["contaminant"]))
    if label_dropout > 0:
        vec = vec * (torch.rand(len(vec)) >= label_dropout).float()[:, None]
    return vec


def install(inputs_module, label_dropout: float = 0.0) -> None:
    """Make inputs_module.batch_inputs return the 10-channel cond (idempotent: refuses a second install)."""
    assert not getattr(inputs_module, "_type_conditioned", False), "type conditioning is already installed"
    original = inputs_module.batch_inputs

    def batch_inputs(batch: dict, device: torch.device):
        x0, y0, mask, cond = original(batch, device)
        return x0, y0, mask, append(cond, batch_type_vector(batch, label_dropout).to(device))

    inputs_module.batch_inputs = batch_inputs
    inputs_module._type_conditioned = True

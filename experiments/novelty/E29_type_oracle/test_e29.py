"""Tests for E29's type conditioning. Run from the repo root (the data test needs FPR_DATA_VERSION=v3):
    python -m pytest experiments/novelty/E29_type_oracle
"""
import types

import pytest
import torch

import config
from fpr.models.unet import UNet
from experiments.novelty.E29_type_oracle import train, type_cond
from fpr.data.degradations import CONTAMINANTS


def fake_inputs_module():
    def batch_inputs(batch, device):
        b = len(batch["contaminant"]) if "contaminant" in batch else len(batch["type"])
        z = torch.zeros(b, 1, 8, 8)
        return z, z, z, torch.zeros(b, 4, 8, 8)
    return types.SimpleNamespace(batch_inputs=batch_inputs)


def test_one_hot_and_unknown():
    vec = type_cond.one_hot(["oil", None, "", "lotion"])
    assert vec.shape == (4, 6)
    assert vec[0, CONTAMINANTS.index("oil")] == 1 and vec[0].sum() == 1
    assert vec[1].sum() == 0 and vec[2].sum() == 0
    assert vec[3, CONTAMINANTS.index("lotion")] == 1
    with pytest.raises(ValueError):
        type_cond.one_hot(["glitter"])


def test_append_makes_ten_constant_planes():
    cond = torch.randn(2, 4, 16, 16)
    out = type_cond.append(cond, type_cond.one_hot(["scar", "oil"]))
    assert out.shape == (2, 10, 16, 16)
    assert torch.equal(out[:, :4], cond)
    assert (out[0, 4 + CONTAMINANTS.index("scar")] == 1).all() and out[0, 4:].sum() == 16 * 16
    assert (out[1, 4 + CONTAMINANTS.index("oil")] == 1).all()


def test_install_uses_label_and_draws_no_random_numbers_without_dropout():
    module = fake_inputs_module()
    type_cond.install(module, label_dropout=0.0)
    batch = {"contaminant": ["pressure", "mehendi", "oil"]}
    state = torch.get_rng_state()
    cond = module.batch_inputs(batch, torch.device("cpu"))[3]
    assert torch.equal(torch.get_rng_state(), state)                 # baseline random streams stay untouched
    assert cond.shape[1] == 10
    assert (cond[1, 4 + CONTAMINANTS.index("mehendi")] == 1).all()
    with pytest.raises(AssertionError):
        type_cond.install(module)                                    # a second install is refused


def test_label_dropout_zeroes_rows_and_explicit_type_is_kept():
    module = fake_inputs_module()
    type_cond.install(module, label_dropout=1.0)
    cond = module.batch_inputs({"contaminant": ["oil", "scar"]}, torch.device("cpu"))[3]
    assert cond[:, 4:].sum() == 0                                    # every label dropped = unknown
    soft = torch.tensor([[0.5, 0.5, 0, 0, 0, 0]])
    cond = module.batch_inputs({"type": soft}, torch.device("cpu"))[3]
    assert torch.allclose(cond[0, 4:, 0, 0], soft[0])                # explicit / soft types are never dropped


def test_unet_takes_ten_condition_channels():
    net = UNet(cond_channels=type_cond.COND_CHANNELS, base_channels=8, channel_mults=(1, 2), res_blocks=1,
               attention_resolutions=(), groups=4).eval()
    out = net(torch.zeros(1, 1, 128, 128), torch.tensor([3]), torch.zeros(1, 10, 128, 128))
    assert out.shape == (1, 1, 128, 128)


@pytest.mark.skipif(config.DATA_VERSION != "v3", reason="needs FPR_DATA_VERSION=v3 val data")
def test_val_batch_has_matching_one_hot_type():
    from fpr.data import eval_sets
    batch = train.make_val_batch(typed=True)(4, 0)
    meta = eval_sets.load_meta("val")
    assert batch["type"].shape == (4, 6)
    for k in range(4):
        assert batch["type"][k].argmax().item() == CONTAMINANTS.index(meta.iloc[k]["contaminant"])
    assert "type" not in train.make_val_batch(typed=False)(2, 0)

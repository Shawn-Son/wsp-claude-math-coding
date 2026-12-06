import numpy as np
import pytest
import torch

from analysis import config

needs_weights = pytest.mark.skipif(not any(config.base_model_dir().glob("*.safetensors")), reason="original weights absent")


@pytest.fixture(scope="module")
def model():
    from analysis import mechanism
    return mechanism.Model(device="cpu", dtype=torch.float32)


@needs_weights
def test_identical_model_zero_kl(model):
    from analysis import mechanism
    ids = mechanism.tokenizer()("Natalia sold clips to 48 of her friends in April.", add_special_tokens=False)["input_ids"]
    h0, _ = model.run(ids)
    h1, _ = model.run(ids)
    kl, dll, dt = mechanism.compare(h0, h1, model, ids)
    assert kl.max() < 1e-6
    assert np.nanmax(np.abs(dll)) < 1e-5


@needs_weights
def test_apply_restore_roundtrip(model):
    s = next(s for s in config.SESSIONS if s.name == "fable-coding-r1")
    before = {k: v.detach().clone() for k, v in model.params.items() if "layers.23.mlp" in k}
    model.apply(s)
    assert any(not torch.equal(before[k], model.params[k]) for k in before)
    model.restore()
    assert all(torch.equal(before[k], model.params[k]) for k in before)

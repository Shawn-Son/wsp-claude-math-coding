import torch
import pytest

from analysis import anatomy, config


def test_effective_rank_of_rank3():
    g = torch.Generator().manual_seed(0)
    m = torch.randn(64, 3, generator=g) @ torch.randn(3, 48, generator=g)
    assert anatomy.effective_rank(m) == 3


def test_units_heads_and_neurons():
    d = torch.zeros(1024, 2048)
    d[:, 256 * 6 + 5] = 1
    d[:, 256 * 7] = 1
    assert anatomy.units("model.language_model.layers.15.self_attn.o_proj.weight", d) == ("heads", [6, 7])
    d = torch.zeros(1024, 3584)
    d[:, 3468] = 1
    assert anatomy.units("model.language_model.layers.23.mlp.down_proj.weight", d) == ("neurons", [3468])


needs_weights = pytest.mark.skipif(not any(config.base_model_dir().glob("*.safetensors")), reason="original weights absent")


@needs_weights
def test_opus_math_heads():
    s = next(s for s in config.SESSIONS if s.name == "opus-math-r1")
    got = {anatomy.parse(n)[0]: anatomy.units(n, d)[1] for n, d in anatomy.deltas(s).items()}
    assert got == {15: [6, 7], 19: [0]}


@needs_weights
def test_sparse_roundtrip():
    s = next(s for s in config.SESSIONS if s.name == "fable-coding-r1")
    path = config.out("edits", f"{s.name}.safetensors")
    if not path.exists():
        anatomy.save_sparse([s])
    for name, d in anatomy.deltas(s).items():
        base = anatomy.base_tensor(name)
        rebuilt = anatomy.apply_sparse(path, name, base.to(torch.bfloat16)).float()
        assert torch.equal(rebuilt - base, d)

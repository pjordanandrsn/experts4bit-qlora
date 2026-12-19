# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The LoRA ``A`` draw is selectable (e4b#2242, item 1): ``normal`` (the default, unchanged byte for byte),
``fanin_uniform`` and ``fanin_normal``, by the ``init=`` argument or ``E4B_LORA_INIT``. ``B`` is zero in every choice.

CPU only: the experts are stored in NF4 by bitsandbytes on the CPU. ``hidden`` (128) and ``intermediate`` (64) differ, so a
fan-in read from the wrong width shows.
"""
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("bitsandbytes")

from experts4bit_qlora import lora as L  # noqa: E402

E, HIDDEN, INTER, R = 4, 128, 64, 2


def _experts():
    from experts4bit_qlora._vendor.experts import Experts4bit

    g = torch.Generator().manual_seed(3)
    gate_up = torch.randn(E, 2 * INTER, HIDDEN, generator=g).to(torch.bfloat16)
    down = torch.randn(E, HIDDEN, INTER, generator=g).to(torch.bfloat16)
    return Experts4bit.from_float(gate_up, down, quant_type="nf4", blocksize=64)


def _wrapped(seed=11, **kw):
    base = _experts()
    torch.manual_seed(seed)
    return L.ExpertsLoRA(base, r=R, alpha=4, dtype=torch.float32, **kw)


def _bytes_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and bool((a.view(torch.int32) == b.view(torch.int32)).all())


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("E4B_LORA_INIT", raising=False)


def test_the_default_draw_is_the_one_it_always_was():
    m = _wrapped()
    torch.manual_seed(11)
    want_gu = torch.nn.init.normal_(torch.empty(E, R, HIDDEN), std=1.0 / R)
    want_dn = torch.nn.init.normal_(torch.empty(E, R, INTER), std=1.0 / R)
    assert m.lora_init == "normal"
    assert _bytes_equal(m.gate_up_lora_A.data, want_gu) and _bytes_equal(m.down_lora_A.data, want_dn)


def test_unset_empty_and_explicit_normal_draw_alike(monkeypatch):
    ref = _wrapped()
    monkeypatch.setenv("E4B_LORA_INIT", "")
    empty = _wrapped()
    monkeypatch.setenv("E4B_LORA_INIT", "normal")
    env = _wrapped()
    for m in (empty, env, _wrapped(init="normal")):
        assert _bytes_equal(m.gate_up_lora_A.data, ref.gate_up_lora_A.data)
        assert _bytes_equal(m.down_lora_A.data, ref.down_lora_A.data)


@pytest.mark.parametrize("init", L.LORA_INITS)
def test_b_is_zero_in_every_choice(init):
    m = _wrapped(init=init)
    assert m.lora_init == init
    assert not m.gate_up_lora_B.any() and not m.down_lora_B.any()


def test_fanin_uniform_is_bounded_by_each_matrixs_own_input_width():
    m = _wrapped(init="fanin_uniform")
    for a, d_in in ((m.gate_up_lora_A, HIDDEN), (m.down_lora_A, INTER)):
        bound = 1.0 / math.sqrt(d_in)
        assert a.abs().max().item() <= bound
        assert a.abs().max().item() > 0.9 * bound          # the full range is used, not a narrower one
    # each expert's slice is its own draw
    assert not torch.equal(m.gate_up_lora_A[0], m.gate_up_lora_A[1])


def test_fanin_uniform_reads_the_input_width_from_the_env_too(monkeypatch):
    monkeypatch.setenv("E4B_LORA_INIT", "fanin_uniform")
    m = _wrapped()
    assert m.lora_init == "fanin_uniform"
    assert m.down_lora_A.abs().max().item() <= 1.0 / math.sqrt(INTER)
    assert m.down_lora_A.abs().max().item() > 1.0 / math.sqrt(HIDDEN)   # wider than a hidden-width bound allows


def test_the_two_fanin_choices_have_one_variance_and_the_registered_ratio():
    # a large tensor, so the sample std is within a percent of its expectation
    torch.manual_seed(0)
    d_in, r = 2048, 2
    std = {k: L.init_lora_A_(torch.empty(64, r, d_in), r, k).std().item() for k in L.LORA_INITS}
    want = 1.0 / math.sqrt(3 * d_in)
    assert std["fanin_uniform"] == pytest.approx(want, rel=0.01)
    assert std["fanin_normal"] == pytest.approx(want, rel=0.01)
    assert std["normal"] == pytest.approx(1.0 / r, rel=0.01)
    # the scale fact e4b#2242 states: sqrt(3 * 2048) / 2 = 39.2 (gate/up), sqrt(3 * 512) / 2 = 19.6 (down)
    assert std["normal"] / std["fanin_uniform"] == pytest.approx(math.sqrt(3 * d_in) / r, rel=0.02)
    assert round(math.sqrt(3 * 2048) / 2, 1) == 39.2 and round(math.sqrt(3 * 512) / 2, 1) == 19.6


@pytest.mark.parametrize("init", L.LORA_INITS)
def test_lora_linear_takes_the_same_choices(init):
    base = torch.nn.Linear(48, 24, bias=False)
    torch.manual_seed(5)
    m = L.LoRALinear(base, r=4, alpha=8, dtype=torch.float32, init=init)
    assert m.lora_init == init and not m.lora_B.any()
    if init == "normal":
        torch.manual_seed(5)
        assert _bytes_equal(m.lora_A.data, torch.nn.init.normal_(torch.empty(4, 48), std=0.25))
    elif init == "fanin_uniform":
        assert m.lora_A.abs().max().item() <= 1.0 / math.sqrt(48)


def test_an_unknown_choice_is_refused_by_name(monkeypatch):
    with pytest.raises(ValueError, match="fanin_uniform"):
        _wrapped(init="kaiming")
    monkeypatch.setenv("E4B_LORA_INIT", "xavier")
    with pytest.raises(ValueError, match="E4B_LORA_INIT"):
        _wrapped()
    with pytest.raises(ValueError, match="E4B_LORA_INIT"):
        L.LoRALinear(torch.nn.Linear(8, 8, bias=False), r=2)

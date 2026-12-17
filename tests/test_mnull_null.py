# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's arm N (bench/mnull/mnull_null.py, MNULL-PREREG.md Stage 0) against the training forward as registered.

The forward is the one MNULL's box ran: hybrid_train.py at the registration (blob ce918a13, kept in tests/fixtures/mnull
since the shipped file moved; see mnull_registered.py), standing in for the shipped module in every test here. The
registered ``_train_forward`` runs in both gather modes (arms A and B), and arm N is the installer's patch of that same
function. Only the kernels are stood in for: dense matrices behind ``nf4_grouped`` / ``cpu_grouped``'s signatures,
injected with ``monkeypatch`` (the hot bus's stand-in dgrad returns bf16, as grouped-nf4-gemm's does). Nothing here
skips: the imports are plain, so a missing piece fails collection.
"""
import hashlib
import importlib.util
import inspect
import sys
import types
from fractions import Fraction
from pathlib import Path

import mnull_registered as reg
import pytest
import torch

ht = reg.load()

REPO = Path(__file__).resolve().parents[1]
NULL_PATH = REPO / "bench" / "mnull" / "mnull_null.py"
E, HID, INTER, RANK, TOKENS = 8, 64, 20, 4, 64


def _dense(x, w, sizes, eids, out_dtype, transpose):
    eids = eids.tolist() if torch.is_tensor(eids) else list(eids)
    outs, r = [], 0
    for s, e in zip(sizes, eids):
        m = w[e].float()
        outs.append((x[r:r + s].float() @ (m if transpose else m.t())).to(out_dtype))
        r += s
    assert r == x.shape[0]
    return torch.cat(outs)


@pytest.fixture(autouse=True)
def _registered_forward(monkeypatch):
    """The registered hybrid_train is ``experts4bit_qlora.engines.hybrid_train`` while each test runs."""
    reg.install(monkeypatch, ht)


@pytest.fixture
def null(monkeypatch):
    """A fresh arm-N module, the stand-in kernels, and the shipped ``_train_forward`` restored afterwards."""
    nf4 = types.ModuleType("nf4_grouped")
    nf4.gemm_4bit_grouped = lambda x, p, a, sizes, eids: _dense(x, p, sizes, eids, torch.bfloat16, False)
    nf4.dgrad_4bit_grouped = lambda g, p, a, sizes, eids, config=None: _dense(g, p, sizes, eids, torch.bfloat16, True)
    cpu = types.ModuleType("cpu_grouped")
    cpu.gemv_nf4_grouped_cpu = lambda x, p, a, sizes, eids, threads=None: _dense(x, p, sizes, eids, torch.float32, False)
    cpu.dgrad_nf4_grouped_cpu = lambda g, p, a, sizes, eids, threads=None: _dense(g, p, sizes, eids, torch.float32, True)
    monkeypatch.setitem(sys.modules, "nf4_grouped", nf4)
    monkeypatch.setitem(sys.modules, "cpu_grouped", cpu)
    monkeypatch.setattr(ht, "_train_forward", ht._train_forward)
    spec = importlib.util.spec_from_file_location("mnull_null_under_test", NULL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _state(cd):
    """Placement A: every expert on the hot bus."""
    g = torch.Generator().manual_seed(5)
    w_gu = torch.randn(E, 2 * INTER, HID, generator=g) * 0.05
    w_dn = torch.randn(E, HID, INTER, generator=g) * 0.05
    none = torch.zeros(E, dtype=torch.long)
    return types.SimpleNamespace(
        is_hot=torch.ones(E, dtype=torch.bool), is_dram=torch.zeros(E, dtype=torch.bool), g2h=torch.arange(E),
        g2d_cpu=none, g2c_cpu=none, h_gu_p=w_gu, h_dn_p=w_dn, h_gu_a=None, h_dn_a=None,
        shapes=(2 * INTER, HID, HID, INTER), _threads=1, device=torch.device("cpu"), has_gate=True, clamp_limit=None,
        act_fn=torch.nn.functional.silu, mod=types.SimpleNamespace(compute_dtype=cd))


def _adapters(g, scale):
    lora = types.SimpleNamespace(scaling=2.0)
    for name, shape in (("gate_up_lora_A", (E, RANK, HID)), ("gate_up_lora_B", (E, 2 * INTER, RANK)),
                        ("down_lora_A", (E, RANK, INTER)), ("down_lora_B", (E, HID, RANK))):
        setattr(lora, name, (torch.randn(*shape, generator=g) * (scale if name.endswith("_B") else 0.1)).requires_grad_())
    return lora


def _params(lora):
    return (lora.gate_up_lora_A, lora.gate_up_lora_B, lora.down_lora_A, lora.down_lora_B)


def _bytes(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    as_int = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return bool((a.contiguous().view(as_int) == b.contiguous().view(as_int)).all())


def run(null, *, b_scale=0.1, k=2, cd=torch.bfloat16, with_lora=True):
    """The shipped arms A (rows) and B (tokens) and arm N on the same inputs: forward under grad and no grad, the layer
    input's gradient and the adapters' gradients for one fixed upstream gradient."""
    shipped = ht._train_forward
    patched = null.STATE.fn if null.STATE.installed else null.install()
    st = _state(cd)
    g = torch.Generator().manual_seed(11)
    lora = _adapters(g, b_scale) if with_lora else None
    hidden = torch.randn(TOKENS, HID, generator=g).to(cd)
    idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(TOKENS)])
    weights = torch.rand(TOKENS, k, generator=g).to(cd)
    up = torch.randn(TOKENS, HID, generator=g).to(cd)
    out = {}
    for arm, fn, gather in (("A", shipped, "rows"), ("B", shipped, "tokens"), ("N", patched, "rows")):
        if lora is not None:
            for p in _params(lora):
                p.grad = None
        x = hidden.clone().requires_grad_()
        stats = {"train_forward_calls": 0, "token_gather_calls": 0}
        y = fn(st, lora, x, idx, weights, gather, stats)
        with torch.no_grad():
            y_ng = fn(st, lora, hidden, idx, weights, gather, stats)
        y.backward(up)
        out[arm] = {"y": y.detach(), "y_ng": y_ng, "gin": x.grad.clone(), "stats": stats,
                    "ad": [p.grad.clone() for p in _params(lora)] if lora is not None else []}
    return out


def _capturing(null, monkeypatch):
    """Record the per-row gradients arm N's backward receives."""
    seen = {}
    real = null.fold_once

    def fold_once(g_proj, g_delta, t, k, dtype):
        seen.update(g_proj=g_proj.clone(), g_delta=g_delta.clone(), t=t, k=k, dtype=dtype)
        return real(g_proj, g_delta, t, k, dtype)

    monkeypatch.setattr(null, "fold_once", fold_once)
    return seen


def _round_bf16_exact(q):
    """``q`` (a Fraction) rounded to the nearest bf16 value, ties to even: no float on the way."""
    if q == 0:
        return 0.0
    sign = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    ulp = Fraction(2) ** (e - 7)                  # bf16: 8 significant bits
    m = a / ulp
    n = m.numerator // m.denominator
    r = m - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2):
        n += 1
    return float(sign * n * ulp)


def _terms(g_proj, g_delta, t, k):
    """[t, 2k, K]: each element's 2k terms, every one a bf16 value (exact in fp64)."""
    return torch.cat([g_proj.double().view(t, k, -1), g_delta.double().view(t, k, -1)], dim=1)


def _spread(terms):
    """Per element, the binades between its largest and smallest non-zero term (0 when fewer than two)."""
    nonzero = terms != 0
    exps = torch.frexp(terms.abs()).exponent.double()
    hi = exps.masked_fill(~nonzero, -1e9).amax(1)
    lo = exps.masked_fill(~nonzero, 1e9).amin(1)
    return torch.where(nonzero.sum(1) >= 2, hi - lo, torch.zeros_like(hi))


def _correctly_rounded(terms):
    """Each element's terms added exactly (Fractions), rounded to bf16 once, ties to even."""
    t, n, K = terms.shape
    flat = terms.permute(0, 2, 1).reshape(-1, n).tolist()
    vals = [_round_bf16_exact(sum((Fraction(v) for v in row), Fraction(0))) for row in flat]
    return torch.tensor(vals, dtype=torch.float64).view(t, K).to(torch.bfloat16)


# --------------------------------------------------------------------------- #
# the checks, each a function that raises, so the mutants below can be run against them
# --------------------------------------------------------------------------- #

def check_forward_and_adapters(null):
    for b_scale in (0.0, 0.1):
        r = run(null, b_scale=b_scale)
        assert _bytes(r["A"]["y"], r["N"]["y"]) and _bytes(r["A"]["y_ng"], r["N"]["y_ng"]), "N's forward is not A's"
        assert all(_bytes(a, n) for a, n in zip(r["A"]["ad"], r["N"]["ad"])), "N's adapter gradients are not A's"
        assert r["N"]["stats"] == {"train_forward_calls": 2, "token_gather_calls": 0}


def check_zero_delta_identity(null):
    r = run(null, b_scale=0.0)
    assert torch.equal(r["A"]["gin"], r["N"]["gin"]) and torch.equal(r["B"]["gin"], r["N"]["gin"]), \
        "with every B zero the three arms' input gradients must be equal"


def check_correctly_rounded(null, monkeypatch):
    seen = _capturing(null, monkeypatch)
    r = run(null, b_scale=0.1)
    terms = _terms(seen["g_proj"], seen["g_delta"], TOKENS, 2)
    within = _spread(terms) <= 14                    # where the fp32 sum of the four terms is exact
    assert float(within.double().mean()) >= 0.99, "the test's B scale must keep almost every element within 14 binades"
    want = _correctly_rounded(terms)
    got = r["N"]["gin"]
    assert torch.equal(got[within], want[within]), "N's input gradient is not the correctly rounded sum"
    assert not torch.equal(got, r["A"]["gin"]) and not torch.equal(got, r["B"]["gin"])


def check_shadow(null, monkeypatch):
    seen = _capturing(null, monkeypatch)
    r = run(null, b_scale=0.1)
    g = seen["g_proj"] + seen["g_delta"].float()
    e_a, e_b = null.roundings(seen["g_proj"], seen["g_delta"], g, TOKENS, 2, torch.bfloat16)
    assert torch.equal(e_a, r["A"]["gin"]), "the shadow's arm-A rounding is not arm A's input gradient"
    assert torch.equal(e_b, r["B"]["gin"]), "the shadow's arm-B rounding is not arm B's input gradient"
    row = null.STATE.rows[null.STATE.backward - 1].tolist()
    c = dict(zip(null.COLUMNS, row))
    want = {"diff_A_N": (r["A"]["gin"] != r["N"]["gin"]).sum().item(),
            "diff_A_B": (r["A"]["gin"] != r["B"]["gin"]).sum().item(),
            "diff_B_N": (r["B"]["gin"] != r["N"]["gin"]).sum().item()}
    assert {k: int(c[k]) for k in want} == want and c["elements"] == TOKENS * HID
    assert all(v > 0 for v in want.values())
    assert c["sq_p"] > 0 and c["sq_d"] > 0


# --------------------------------------------------------------------------- #
# the tests
# --------------------------------------------------------------------------- #

def test_the_installed_source_is_the_registered_one_and_the_patch_is_two_lines(null):
    src = inspect.getsource(ht._train_forward)
    assert hashlib.sha256(src.encode()).hexdigest() == null.SHIPPED_SHA256
    patched = null.patched_source(src)
    assert hashlib.sha256(patched.encode()).hexdigest() == "c25c028867bf789393e6939f00f85ba8fdeb5c70ae5dd1ab0222ad3823e20b50"
    diff = [(a, b) for a, b in zip(src.splitlines(), patched.splitlines()) if a != b]
    assert len(diff) == 2 and len(src.splitlines()) == len(patched.splitlines())
    assert "_token_index" not in patched and "_fold_rows" not in patched.split("else:", 2)[-1]


def test_the_installer_refuses_another_source_and_a_line_not_there_once(null):
    src = inspect.getsource(ht._train_forward)
    with pytest.raises(null.NullError, match="not the registered source"):
        null.patched_source(src + "\n")
    null.SHIPPED_SHA256 = hashlib.sha256((src + src).encode()).hexdigest()     # the line now occurs twice
    with pytest.raises(null.NullError, match="occurs 2 times"):
        null.patched_source(src + src)


def test_install_sets_the_name_the_seam_reads_and_records_it(null):
    fn = null.install()
    assert ht._train_forward is fn
    ev = null.evidence()
    assert ev["installed"] and ev["train_forward_is_patched"] and ev["namespace_same"]
    assert ev["installed_sha256"] == null.SHIPPED_SHA256
    with pytest.raises(null.NullError, match="once per process"):
        null.install()


def test_n_forward_is_a_bytes_and_its_adapter_gradients_are_as(null):
    check_forward_and_adapters(null)


def test_with_every_b_zero_the_three_arms_agree(null):
    check_zero_delta_identity(null)


def test_n_is_the_correctly_rounded_sum_and_differs_from_a_and_b(null, monkeypatch):
    check_correctly_rounded(null, monkeypatch)


def test_the_shadow_is_the_three_arms_element_for_element(null, monkeypatch):
    check_shadow(null, monkeypatch)
    ev = null.evidence()
    assert ev["backward_calls"] == null.STATE.backward and ev["shadow_skipped"] == 0
    assert len(ev["shadow"]) == ev["backward_calls"] and ev["columns"] == list(null.COLUMNS)
    assert ev["forward_calls"] == {"grad": 1, "no_grad": 1}


# --------------------------------------------------------------------------- #
# N's other paths, each isolated (none is reachable on the box)
# --------------------------------------------------------------------------- #

def test_no_adapter_the_delta_gradient_arrives_as_zeros_and_n_still_folds_once(null):
    r = run(null, with_lora=False)
    assert _bytes(r["A"]["y"], r["N"]["y"])
    assert torch.equal(r["A"]["gin"], r["N"]["gin"]), "no delta: the per-row cast of one bf16 term changes nothing"
    assert null.STATE.shadow_skipped == 0 and null.STATE.backward == 1


def test_an_fp32_compute_dtype_gives_two_outputs_and_skips_the_shadow(null):
    x = torch.randn(4, 8, requires_grad=True)
    rows32, rows = null.twins(x, torch.arange(8) // 2)
    assert rows32 is not rows and torch.equal(rows32, rows)
    r = run(null, cd=torch.float32)
    assert _bytes(r["A"]["y"], r["N"]["y"]) and torch.equal(r["A"]["gin"], r["N"]["gin"]), \
        "at fp32 the per-row cast changes nothing: one fp32 fold either way"
    assert null.STATE.shadow_skipped == 1


@pytest.mark.parametrize("k", [1, 8])
def test_another_k_skips_the_shadow_and_still_folds_once(null, monkeypatch, k):
    seen = _capturing(null, monkeypatch)
    r = run(null, k=k)
    _g, want = null.fold_once(seen["g_proj"], seen["g_delta"], TOKENS, k, torch.bfloat16)
    assert torch.equal(r["N"]["gin"], want) and null.STATE.shadow_skipped == 1


def test_beyond_the_shadows_capacity_the_call_is_counted_not_recorded(null, monkeypatch):
    monkeypatch.setattr(null, "MAX_CALLS", 0)
    run(null)
    assert null.STATE.backward == 1 and null.STATE.shadow_skipped == 1 and null.evidence()["shadow"] == []


# --------------------------------------------------------------------------- #
# mutants: each, applied to arm N, turns a check red
# --------------------------------------------------------------------------- #

def _fold_per_row(g_proj, g_delta, t, k, dtype):
    g = g_proj + g_delta.to(torch.float32)
    return g, g.to(dtype).view(t, k, g.shape[-1]).sum(dim=1)                 # arm A's rounding


def _fold_without_delta(g_proj, g_delta, t, k, dtype):
    g = g_proj + g_delta.to(torch.float32)
    return g, g_proj.view(t, k, g.shape[-1]).sum(dim=1).to(dtype)


def _twins_reordered(x, row_token):
    rows = x.index_select(0, row_token)
    return rows.to(torch.float32), rows.flip(0)


def _roundings_swapped(real):
    def swapped(*a):
        e_a, e_b = real(*a)
        return e_b, e_a
    return swapped


MUTANTS = {
    "the fold cast per row": (("fold_once", _fold_per_row), check_correctly_rounded),
    "the delta's gradient dropped": (("fold_once", _fold_without_delta), check_correctly_rounded),
    "the twin gathered in another row order": (("twins", _twins_reordered), check_forward_and_adapters),
    "the shadow's A and B swapped": (("roundings", None), check_shadow),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_each_mutant_turns_a_check_red(null, monkeypatch, name):
    (attr, fn), check = MUTANTS[name]
    monkeypatch.setattr(null, attr, fn if fn is not None else _roundings_swapped(getattr(null, attr)))
    args = (null, monkeypatch) if check in (check_correctly_rounded, check_shadow) else (null,)
    with pytest.raises(AssertionError):
        check(*args)


def test_the_delta_still_reading_the_fp32_copy_is_caught_by_the_shadow(null, monkeypatch):
    """With only the first line changed the delta reads ``x_rows.to(cd)``: its gradient reaches arm N's function through
    the projection's copy, so N's input gradient is the same, and only the shadow's token-gather rounding goes wrong."""
    monkeypatch.setattr(null, "SUBSTITUTIONS", null.SUBSTITUTIONS[:1])
    patched_src = null.patched_source(inspect.getsource(ht._train_forward))
    assert "x_rows.to(cd)" in patched_src
    with pytest.raises(AssertionError):
        check_shadow(null, monkeypatch)

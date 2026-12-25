# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``bench/common/grad_gate.py`` and ``scripts/check_gradient_records.py``: no training speed is read without the same gradients.

``fixtures/grad_gate/kept-layers-0.60.0.json`` is the gate's own record of release 0.60.0's fault, made by running that release on the CPU
(a three-layer Qwen3-MoE, ``QLoRASetup(keep_moe_layers=3)`` against ``keep_moe_layers=0``): 24 of 36 adapter gradients missing, 8 wrong.
"""
from __future__ import annotations

import copy
import functools
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FAULT = json.loads((ROOT / "tests/fixtures/grad_gate/kept-layers-0.60.0.json").read_text(encoding="utf-8"))
COMMITS = {"experts4bit-qlora": "a" * 40, "grouped-nf4-gemm": "b" * 40}


def _load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gg = _load("bench/common/grad_gate.py")
claims = _load("scripts/check_gradient_records.py")


def _passing(**change):
    """A record that passes, as ``compare`` writes it."""
    r = copy.deepcopy(FAULT)
    r.update(missing=0, different=0, same_bytes=36, worst=None, examples={}, verdict="PASS", arm="fused",
             commits={"reference": COMMITS, "arm": COMMITS})
    r.update(change)
    return r


# -- a reducer ---------------------------------------------------------------------------------------------------------------------------
def _reduce(ratio, record):
    """What a lane's reducer does with a step ratio (new / reference) that its clock read as a win."""
    return gg.speed_reading("WIN" if ratio < 0.95 else "NO WIN", record, arm=record["arm"] if record else "fused",
                            commits=record["commits"]["arm"] if record else COMMITS)


def test_the_reducer_refuses_the_win_of_the_step_that_skipped_attention():
    says, why = _reduce(0.84, FAULT)                                   # the clock alone: 16 % faster
    assert says == "VOID" and "24 of 36 gradients missing" in why and "8 of 36 gradients different" in why


def test_the_reducer_refuses_a_win_without_a_record_or_with_another_arms():
    assert _reduce(0.84, _passing()) == ("WIN", [])
    assert _reduce(0.84, None)[0] == "VOID"
    for kw in ({"arm": "other"}, {"commits": {**COMMITS, "grouped-nf4-gemm": "c" * 40}}):
        assert gg.speed_reading("WIN", _passing(), **{"arm": "fused", "commits": COMMITS, **kw})[0] == "VOID"


@pytest.mark.parametrize("change,says", [
    ({"missing": 1, "same_bytes": 35}, "DIFFER"), ({"not_finite": 1, "same_bytes": 35}, "DIFFER"), ({"zero": 1, "same_bytes": 35}, "DIFFER"),
    ({"different": 1, "same_bytes": 35}, "DIFFER"), ({"same_bytes": 35}, "DIFFER"), ({"same_bytes": 35, "worst": {"relative": 0.5}}, "DIFFER"),
    ({"reference_zero": 1}, "VOID"), ({"reference_unrepeated": 1}, "VOID"), ({"reference_unusable": 1}, "VOID"), ({"expected": 0, "same_bytes": 0}, "VOID"), ({"missing": None}, "VOID"),
    ({"unlike": ["batch_sha256"]}, "VOID"), ({"unlike": None}, "VOID"), ({"base": {}}, "VOID"), ({"objective": " "}, "VOID"),
    ({"batch_sha256": None}, "VOID"), ({"loss": {"reference": 1.0, "arm": None}}, "VOID"), ({"commits": {"reference": COMMITS}}, "VOID"),
    ({"commits": {"reference": COMMITS, "arm": {"experts4bit-qlora": "0.60.0"}}}, "VOID"), ({"schema": "grad-gate/0"}, "VOID"),
    ({"tolerance": {"relative": 0.01, "reason": "", "registered": "x"}}, "VOID"), ({"tolerance": {"relative": 1.0, "reason": "r", "registered": "x"}}, "VOID"),
])
def test_an_edited_verdict_is_no_pass(change, says):
    assert gg.verdict(_passing()) == ("PASS", [])
    assert gg.verdict(_passing(**change, verdict=says))[0] == says
    assert gg.verdict(_passing(**change))[0] == "VOID"                 # the counts say one thing and the verdict PASS


# -- the claims --------------------------------------------------------------------------------------------------------------------------
def _row(**kw):
    return {"id": "e4b.train.x", "area": "train", "status": "measured", "measured_on": claims.SINCE, "unit": "ratio of s/step",
            "claim": "a step is faster", "evidence": ["bench/x/RESULTS.md"], "conditions": "", **kw}


def test_a_training_claim_names_a_record_that_passes(tmp_path):
    (tmp_path / "grad_gate-fused.json").write_text(json.dumps(_passing()), encoding="utf-8")
    (tmp_path / "grad_gate-kept.json").write_text(json.dumps(FAULT), encoding="utf-8")
    (tmp_path / "X-PREREG.md").write_text("x", encoding="utf-8")

    def found(**kw):
        return claims.findings(tmp_path, [_row(**kw)])
    assert found(evidence=["RESULTS.md", "grad_gate-fused.json"]) == []
    assert "names no gradient record" in found()[0]
    assert "24 of 36 gradients missing" in found(evidence=["grad_gate-kept.json", "grad_gate-fused.json"])[0]
    assert "not readable" in found(evidence=["grad_gate-absent.json"])[0]
    assert found(measured_on="2026-12-24") == found(status="retired") == found(area="serve") == []        # not touched
    assert found(area="offload") and not found(area="offload", unit="GB")
    none = "No gradient record: no training speed is claimed."
    assert found(conditions=none, unit="GB of peak memory", claim="the peak is 3 GB") == []
    assert "reads as one" in found(conditions=none, unit="GB of peak memory", claim="and the step is faster")[0]
    assert found(conditions=f"Seed 11. No gradient record: registered before {claims.SINCE} (X-PREREG.md).") == []
    assert "is not a file" in found(conditions=f"No gradient record: registered before {claims.SINCE} (Y-PREREG.md).")[0]
    assert "names no gradient record" in found(conditions="No gradient record: none was made.")[0]


def test_the_register_passes():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_gradient_records.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_a_record_is_read_with_the_standard_library_alone():
    script, record = ROOT / "bench/common/grad_gate.py", ROOT / "tests/fixtures/grad_gate/kept-layers-0.60.0.json"
    code = f"import runpy, sys; sys.modules['torch'] = None; sys.argv = ['g', 'check', {str(record)!r}]; runpy.run_path({str(script)!r}, run_name='__main__')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 1 and "24 of 36 gradients missing" in r.stdout, r.stdout + r.stderr


# -- two arms, live ----------------------------------------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")


class _Layer(torch.nn.Module):
    """Attention (its input by keyword, as Hugging Face passes it) and a second block, each a frozen linear with an adapter."""

    def __init__(self, lora):
        super().__init__()
        self.attn, self.mlp = (lora.LoRALinear(torch.nn.Linear(16, 16, bias=False), r=2, alpha=4) for _ in range(2))

    def attention(self, hidden_states):
        return torch.tanh(self.attn(hidden_states))

    def forward(self, x, ckpt=None):
        run = functools.partial(self.attention, hidden_states=x)
        return x + self.mlp(x + (ckpt(run) if ckpt else run()))


class _Net(torch.nn.Module):
    def __init__(self, ckpt=None, dtype=torch.float32):
        super().__init__()
        from experts4bit_qlora import lora
        torch.manual_seed(1)
        self.layers, self.ckpt = torch.nn.ModuleList(_Layer(lora) for _ in range(3)), ckpt
        for n, p in self.named_parameters():
            p.requires_grad_("lora" in n)
            if "lora" in n:
                p.data = p.data.to(dtype)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x, self.ckpt)
        return x


X = torch.randn(4, 16, generator=torch.Generator().manual_seed(2))


def _read(net, arm="fused", after=None, **kw):
    def backward():
        loss = net(X).square().mean()
        loss.backward()
        if after:
            after(dict(net.named_parameters()))
        return loss.detach()
    return gg.read(net, backward, **{"arm": arm, "base": {"model": "toy"}, "batch": {"x": X}, "objective": "mean square", "commits": COMMITS, **kw})


def _reentrant_with_no_input(run):
    """The fault: a reentrant checkpoint that is handed its input inside the function, so the graph ends there."""
    from torch.utils.checkpoint import checkpoint
    return checkpoint(run, use_reentrant=True)


@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad")
def test_the_fault_live_and_one_wrong_gradient_among_good_ones(tmp_path):
    ref = _read(_Net(), "reference")
    same = gg.compare(ref, _read(_Net()))
    assert (same["verdict"], same["expected"], same["same_bytes"]) == ("PASS", 12, 12)

    cut = gg.compare(ref, _read(_Net(_reentrant_with_no_input)))
    assert cut["missing"] == 6 and cut["different"] == 4 and cut["loss"]["arm"] == cut["loss"]["reference"]        # the loss cannot tell
    assert _reduce(0.84, cut)[0] == "VOID"

    name = "layers.1.mlp.lora_A"
    one = gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad.mul_(1.001)))
    assert (one["verdict"], one["different"], one["same_bytes"], one["worst"]["name"]) == ("DIFFER", 1, 11, name)
    assert _reduce(0.84, one)[0] == "VOID" and one["worst"]["relative"] == pytest.approx(1e-3, rel=1e-2)

    tol = {"relative": 0.01, "reason": "another order of one sum", "registered": "bench/x/X-PREREG.md"}
    ok = gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad.mul_(1.001)), tol)
    assert ok["verdict"] == "PASS" and _reduce(0.84, ok) == ("WIN", [])
    assert gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad.mul_(1.02)), tol)["verdict"] == "DIFFER"
    gg.write(ok, tmp_path / "grad_gate-fused.json")
    assert gg.main(["check", str(tmp_path / "grad_gate-fused.json")]) == 0


def test_each_kind_of_bad_gradient_is_named():
    ref, name = _read(_Net(), "reference"), "layers.0.attn.lora_B"
    for kind, change in (("zero", lambda p: p[name].grad.zero_()), ("not_finite", lambda p: p[name].grad.view(-1)[:1].fill_(float("nan"))),
                         ("missing", lambda p: setattr(p[name], "grad", None))):
        r = gg.compare(ref, _read(_Net(), after=change), {"relative": 0.5, "reason": "r", "registered": "x"})
        assert r["verdict"] == "DIFFER" and r[kind] == 1 and r["examples"] == {kind: [name]}, kind


def test_a_reference_that_proves_nothing_is_void():
    name = "layers.0.attn.lora_A"
    for change in (lambda p: p[name].grad.zero_(), lambda p: setattr(p[name], "grad", None)):       # two zeros, or two absent, agree
        r = gg.compare(_read(_Net(), "reference", after=change), _read(_Net(), after=change))
        assert r["verdict"] == "VOID" and name in str(r["examples"])
    ref = _read(_Net(), "reference")
    for kw in ({"batch": {"x": X + 1}}, {"objective": "a sum"}, {"base": {"model": "another"}}, {"seed": 1}):
        r = gg.compare(ref, _read(_Net(), **kw))
        assert r["verdict"] == "VOID" and r["unlike"]


def test_a_reference_that_does_not_repeat_itself_decides_nothing():
    name = "layers.2.mlp.lora_B"
    ref, new = _read(_Net(), "reference"), _read(_Net(), after=lambda p: p[name].grad.mul_(1.001))
    noisy = _read(_Net(), "reference", after=lambda p: p[name].grad.mul_(0.999))
    assert gg.compare(ref, new)["verdict"] == gg.compare(ref, new, control=_read(_Net(), "reference"))["verdict"] == "DIFFER"
    r = gg.compare(ref, new, control=noisy)
    assert r["verdict"] == "VOID" and r["examples"]["reference_unrepeated"] == [name] and "does not repeat itself" in gg.verdict(r)[1][0]
    tol = {"relative": 0.01, "reason": "the kernels do not repeat to the byte", "registered": "x"}
    assert gg.compare(ref, new, tol, control=noisy)["verdict"] == "PASS"                             # its noise lies inside the registered number
    assert gg.compare(ref, new, {**tol, "relative": 1e-4}, control=noisy)["verdict"] == "VOID"
    assert gg.compare(ref, new, tol, control=_read(_Net(), "reference", batch={"x": X + 1}))["unlike"] == ["batch_sha256"]
    lost = _read(_Net(), "reference", after=lambda p: setattr(p[name], "grad", None))
    assert gg.compare(ref, _read(_Net()), control=lost)["verdict"] == "VOID"


def test_the_table_has_a_row_for_every_expected_tensor():
    net, name = _Net(), "layers.0.attn.lora_B"
    rows = {r["name"]: r for r in gg.table(_read(net, after=lambda p: setattr(p[name], "grad", None)))}
    assert len(rows) == 12 and rows[name] == {"name": name, "missing": True, "finite": None, "zero": None, "norm": None, "sha256": None}
    zero = {r["name"]: r for r in gg.table(_read(net, after=lambda p: p[name].grad.zero_()))}
    assert zero[name]["zero"] is True and zero[name]["norm"] == 0 and zero[name]["finite"] is True
    a = "layers.0.attn.lora_A"
    assert rows[a] == zero[a] and rows[a]["norm"] > 0 and len(rows[a]["sha256"]) == 64 and rows[a]["sha256"] != zero[name]["sha256"]


def test_expected_are_the_installed_adapters_and_the_start_is_shared_and_put_back():
    net = _Net()
    assert all(not p.any() for n, p in net.named_parameters() if "lora_B" in n)                      # a fresh adapter: every A's gradient is zero
    before, rng = {n: p.detach().clone() for n, p in net.named_parameters()}, torch.random.get_rng_state()
    r = _read(net)
    assert len(r["grads"]) == 12 and all(g.any() for g in r["grads"].values())                       # not so from the gate's start
    assert all(torch.equal(p, before[n]) and p.grad is None for n, p in net.named_parameters())
    assert torch.equal(rng, torch.random.get_rng_state())
    net.layers[1].attn.lora_A.requires_grad_(False)                                                   # frozen by mistake: still expected
    assert gg.compare(_read(_Net(), "reference"), _read(net))["examples"]["missing"] == ["layers.1.attn.lora_A"]
    with pytest.raises(ValueError, match="non-empty"):
        _read(net, expected=[])


def test_an_arm_in_another_precision_has_the_same_start_and_needs_a_tolerance():
    """The seeded values are exact in bf16, so fp32 and bf16 adapters start equal; their gradients are only close."""
    ref, low = _read(_Net(), "reference"), _read(_Net(ckpt=lambda run: run().to(torch.bfloat16).float()))
    r = gg.compare(ref, low)
    assert r["verdict"] == "DIFFER" and r["unlike"] == [] and 0 < r["worst"]["relative"] < 0.05
    assert gg.compare(ref, low, {"relative": 0.05, "reason": "attention's output in bf16", "registered": "x"})["verdict"] == "PASS"
    a, b = ({"w": torch.zeros(8, 4, dtype=t)} for t in (torch.float32, torch.bfloat16))
    with torch.no_grad():
        for d in (a, b):
            gg._seed_values(list(d.items()), 0)
    assert a["w"].any() and torch.equal(a["w"], b["w"].float()) and gg._sha(a.items()) == gg._sha(b.items())


def test_two_processes_compare_through_files(tmp_path):
    for arm, name in (("reference", "ref.pt"), ("reference", "again.pt"), ("fused", "new.pt")):
        gg.save(_read(_Net(), arm), tmp_path / name)
    out = tmp_path / "grad_gate-fused.json"
    assert gg.main(["compare", str(tmp_path / "ref.pt"), str(tmp_path / "new.pt"), "--control", str(tmp_path / "again.pt"), "--out", str(out)]) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["same_bytes"] == 12 and record["control"] is True

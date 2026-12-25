# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``bench/common/grad_gate.py`` and ``scripts/check_gradient_records.py``: no training speed is read without the same gradients.

``fixtures/grad_gate/kept-layers-0.60.0.json`` is the gate's own record of release 0.60.0's fault, made by running that release on the CPU
(a three-layer Qwen3-MoE, ``QLoRASetup(keep_moe_layers=3)`` against ``keep_moe_layers=0``): 24 of 36 adapter gradients missing, 8 wrong.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FAULT = json.loads((ROOT / "tests/fixtures/grad_gate/kept-layers-0.60.0.json").read_text(encoding="utf-8"))
COMMITS = {"experts4bit-qlora": "a" * 40, "grouped-nf4-gemm": "b" * 40}
#: A registration of another lane: the gate asks that the file a tolerance names is here.
REGISTERED = "bench/rlg/RLG-PREREG.md"
TOL = {"relative": 0.01, "reason": "another order of one sum", "registered": f"{REGISTERED}#bars"}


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
def _reduce(ratio, record, **timed):
    """What a lane's reducer does with a step ratio (new / reference) that its clock read as a win; the timed run is the gated one, but for ``timed``."""
    r = record or _passing()
    run = {"arm": r["arm"], "commits": r["commits"]["arm"], "base": r["base"], "batch_sha256": r["batch_sha256"], "objective": r["objective"]}
    return gg.speed_reading("WIN" if ratio < 0.95 else "NO WIN", record, **{**run, **timed})


def test_the_reducer_refuses_the_win_of_the_step_that_skipped_attention():
    says, why = _reduce(0.84, FAULT)                                   # the clock alone: 16 % faster
    assert says == "VOID" and "24 of 36 gradients missing" in why and "8 of 36 gradients different" in why


def test_the_reducer_refuses_a_win_without_a_record_or_with_another_runs():
    assert _reduce(0.84, _passing()) == ("WIN", [])
    assert _reduce(0.84, None)[0] == "VOID"
    for timed in ({"arm": "other"}, {"commits": {**COMMITS, "grouped-nf4-gemm": "c" * 40}}, {"base": {"model": "another"}},
                  {"batch_sha256": "0" * 64}, {"objective": "a sum"}):
        says, why = _reduce(0.84, _passing(), **timed)
        assert says == "VOID" and len(why) == 1, timed


@pytest.mark.parametrize("change,says", [
    ({"missing": 1, "same_bytes": 35}, "DIFFER"), ({"not_finite": 1, "same_bytes": 35}, "DIFFER"), ({"zero": 1, "same_bytes": 35}, "DIFFER"),
    ({"different": 1, "same_bytes": 35}, "DIFFER"), ({"same_bytes": 35}, "DIFFER"), ({"same_bytes": 35, "worst": {"relative": 0.5}}, "DIFFER"),
    ({"reference_zero": 1}, "VOID"), ({"reference_unusable": 1}, "VOID"), ({"expected": 0, "same_bytes": 0}, "VOID"), ({"missing": None}, "VOID"),
    ({"arm": None}, "VOID"), ({"arm": FAULT["reference"]}, "VOID"), ({"mode": {"reference": "train", "arm": "eval"}}, "VOID"), ({"mode": None}, "VOID"),
    ({"kind": None}, "VOID"), ({"readings": {"reference": "a", "arm": "a"}}, "VOID"), ({"readings": None}, "VOID"),
    ({"control": {"reading": "c", "verdict": "DIFFER", "why": ["one"]}}, "VOID"), ({"control": {"reading": "c"}}, "VOID"),
    ({"unlike": ["batch_sha256"]}, "VOID"), ({"unlike": None}, "VOID"), ({"base": {}}, "VOID"), ({"objective": " "}, "VOID"),
    ({"batch_sha256": None}, "VOID"), ({"loss": {"reference": 1.0, "arm": None}}, "VOID"), ({"commits": {"reference": COMMITS}}, "VOID"),
    ({"commits": {"reference": COMMITS, "arm": {"experts4bit-qlora": "0.60.0"}}}, "VOID"), ({"schema": "grad-gate/0"}, "VOID"),
    ({"tolerance": {**TOL, "registered_sha256": "0" * 64, "reason": ""}}, "VOID"), ({"tolerance": {**TOL, "registered_sha256": None}}, "VOID"),
    ({"tolerance": {**TOL, "registered_sha256": "0" * 64, "relative": 0.051}}, "VOID"), ({"tolerance": {**TOL, "registered_sha256": "0" * 64, "relative": 0}}, "VOID"),
])
def test_an_edited_verdict_is_no_pass(change, says):
    assert gg.verdict(_passing()) == ("PASS", [])
    assert gg.verdict(_passing(**change, verdict=says))[0] == says
    assert gg.verdict(_passing(**change))[0] == "VOID"                 # the counts say one thing and the verdict PASS


# -- the claims --------------------------------------------------------------------------------------------------------------------------
MODEL = FAULT["base"]["model"]


def _row(**kw):
    return {"id": "e4b.train.x", "area": "train", "status": "measured", "measured_on": claims.SINCE, "unit": "ratio of s/step", "model": f"{MODEL} @ abc",
            "claim": "a step is faster", "evidence": ["bench/x/RESULTS.md"], "conditions": "", **kw}


def _found(root, *, entry=None, **kw):
    return claims.findings(root, [_row(**kw)], {} if entry is None else {"e4b.train.x": entry})


def test_a_training_claim_names_a_record_that_passes(tmp_path):
    twice = _passing(kind="repeat", control=None, arm=FAULT["reference"])
    assert gg.verdict(twice) == ("PASS", [])
    for name, record in {"fused": _passing(), "kept": FAULT, "repeat": twice, "other": _passing(base={"model": "another/model@1"}),
                         "nameless": _passing(base={"quantization": "nf4"})}.items():
        (tmp_path / f"grad_gate-{name}.json").write_text(json.dumps(record), encoding="utf-8")

    def why(*records, **kw):
        return _found(tmp_path, evidence=["RESULTS.md", *(f"grad_gate-{r}.json" for r in records)], **kw)[0]
    assert why("fused") == []
    assert len(why()) == 1 and "names no gradient record" in why()[0]
    assert "24 of 36 gradients missing" in why("fused", "kept")[0] and "24 of 36" in why("kept", "fused")[0]        # every one listed is read
    assert "one arm repeats itself" in why("repeat")[0] and "not readable" in why("absent")[0]
    alone = _passing(control=None)
    (tmp_path / "grad_gate-alone.json").write_text(json.dumps(alone), encoding="utf-8")
    assert gg.verdict(alone)[0] == "PASS" and "has no control" in why("alone")[0]
    sha = hashlib.sha256((ROOT / REGISTERED).read_bytes()).hexdigest()
    loose = _passing(tolerance={**TOL, "registered_sha256": sha})
    (tmp_path / "grad_gate-loose.json").write_text(json.dumps(loose), encoding="utf-8")
    assert gg.verdict(loose)[0] == "PASS" and "has a tolerance, but bench/rlg/RLG-PREREG.md is not a tracked file" in why("loose")[0]
    assert claims._record(gg, ROOT, str(tmp_path / "grad_gate-loose.json"), MODEL)[0] == []          # here it is
    (tmp_path / "grad_gate-loose.json").write_text(json.dumps({**loose, "tolerance": {**loose["tolerance"], "registered_sha256": "0" * 64}}), encoding="utf-8")
    assert claims._record(gg, ROOT, str(tmp_path / "grad_gate-loose.json"), MODEL)[0] == [
        f"has a tolerance, but no version of {REGISTERED} in git is the one it was read from"]
    (tmp_path / "grad_gate-open.json").write_text(json.dumps(_passing(slices={"compared": 48, "not_exercised": 5})), encoding="utf-8")
    assert _found(tmp_path, evidence=["grad_gate-open.json"]) == (
        [], ["e4b.train.x: grad_gate-open.json: is about the arm 'fused' on experts4bit-qlora aaaaaaaaaaaa, grouped-nf4-gemm bbbbbbbbbbbb",
             "e4b.train.x: grad_gate-open.json: 5 of 48 expert slices not exercised by this batch"])
    assert "is about another/model" in why("other")[0] and "is about no model" in why("nameless")[0] and "no model" in why("fused", model=None)[0]


def test_which_rows_the_rule_covers(tmp_path):
    def covered(**kw):
        bad = _found(tmp_path, **kw)[0]
        assert len(bad) < 2
        return bool(bad)
    for status in ("verified", "confirmed", "measured", "measured-private", "projected"):
        assert covered(status=status), status
    for status in ("retired", "superseded", "open"):
        assert not covered(status=status), status
    assert covered(measured_on=None) and covered(measured_on="2027-01-01") and not covered(measured_on="2026-12-24")
    quiet = {"claim": "the peak is 3 GB", "unit": "GB"}
    for area in ("offload", "serve", "kernel", "parity", "quality", "provenance", "portability", "roadmap"):
        assert not covered(area=area, **quiet), area
        assert covered(area=area, **{**quiet, "claim": "training peaks at 3 GB"}) and covered(area=area, **{**quiet, "unit": "s per training step"}), area
        assert covered(area=area, **{**quiet, "unit": "ms/step"}) is (area != "serve"), area         # serving counts decode steps
    for unit in ("s a step", "ms per optimizer step", "s/LoRA/optimizer step", "seconds per LoRA/optimizer step", "sec / step"):
        assert covered(area="offload", **{**quiet, "unit": unit}), unit
    for unit in ("steps", "GB a step", "tokens/s"):
        assert not covered(area="offload", **{**quiet, "unit": unit}), unit
    for word in ("fine tuning", "fine-tuned", "finetunes"):
        assert covered(area="offload", **{**quiet, "claim": f"{word} fits in 3 GB"}), word
    assert "has no area" in _found(tmp_path, area=None, **quiet)[0][0]


def test_a_row_without_a_record_says_why_and_is_listed(tmp_path):
    def git(*args, day="2026-12-24T23:59:00+00:00"):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], check=True,
                              capture_output=True, text=True, env={**os.environ, "GIT_AUTHOR_DATE": day, "GIT_COMMITTER_DATE": day}).stdout.strip()
    git("init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("x", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "start")
    before = git("rev-parse", "HEAD")
    git("checkout", "-qb", "registration/x")                     # a lane's registration is pushed on its own branch, and merged later
    (tmp_path / "X-PREREG.md").write_text("x", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "registered")
    pushed = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")
    git("branch", "-qD", "registration/x")                       # a squash merge, and the branch is gone
    for name in ("X-PREREG.md", "LATE-PREREG.md", "NOTES.md"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "merged", day="2026-12-25T00:00:00+00:00")
    merged = git("rev-parse", "HEAD")
    (tmp_path / "LOCAL-PREREG.md").write_text("x", encoding="utf-8")

    def said(why, registration=None, commit=pushed):
        return _found(tmp_path, entry={"why": why, "registration": registration, "commit": commit})
    bad, notes = said("not a training speed")
    assert bad == [] and notes == ["e4b.train.x: no record, not a training speed: ratio of s/step"]                # the reviewer sees that the unit is one
    bad, notes = said(claims.BEFORE, "X-PREREG.md")
    assert bad == [] and len(notes) == 1 and f"X-PREREG.md at {pushed[:12]}" in notes[0]
    for path, commit, why in (("X-PREREG.md", merged, "is not older than"), ("LATE-PREREG.md", merged, "is not older than"),
                              ("LATE-PREREG.md", pushed, "holds no LATE-PREREG.md"), ("X-PREREG.md", before, "holds no X-PREREG.md"),
                              ("X-PREREG.md", None, "names no commit"), ("X-PREREG.md", pushed[:12], "names no commit"),
                              ("LOCAL-PREREG.md", pushed, "not a tracked file"), ("NOTES.md", merged, "is not a *PREREG*.md"),
                              ("../X-PREREG.md", pushed, "not a tracked file"), (None, pushed, "is not a *PREREG*.md")):
        bad = said(claims.BEFORE, path, commit)[0]
        assert len(bad) == 1 and why in bad[0], (path, why)
    bad, notes = said(claims.BEFORE, "X-PREREG.md", "c" * 40)                                           # git may have dropped it: no red, a word
    assert bad == [] and "cccccccccccc is not in this clone" in notes[0]
    assert "gives no reason" in said("none was made")[0][0] and "gives no reason" in _found(tmp_path, entry="not a training speed")[0][0]
    for kw in ({"status": "retired"}, {"evidence": ["grad_gate-fused.json"]}):                           # an entry that nothing needs
        (tmp_path / "grad_gate-fused.json").write_text(json.dumps(_passing()), encoding="utf-8")
        assert "needs none" in _found(tmp_path, entry={"why": "not a training speed"}, **kw)[0][0]


def _run_checker(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/check_gradient_records.py"), *args], capture_output=True, text=True)


def test_the_register_passes_and_a_finding_fails_the_step(tmp_path):
    r = _run_checker()
    assert r.returncode == 0, r.stdout + r.stderr
    (tmp_path / "docs").mkdir()
    register = json.loads((ROOT / "docs/claims.json").read_text(encoding="utf-8"))
    (tmp_path / "docs/claims.json").write_text(json.dumps({**register, "claims": [_row()]}), encoding="utf-8")
    assert _run_checker("--root", str(tmp_path)).returncode == 2                                         # no file of reasons
    (tmp_path / claims.WITHOUT).write_text('{"rows": {}}', encoding="utf-8")
    r = _run_checker("--root", str(tmp_path))
    assert r.returncode == 1 and "FAIL: e4b.train.x" in r.stdout
    (tmp_path / claims.WITHOUT).write_text(json.dumps({"rows": {"e4b.train.x": {"why": claims.WHY[0]}}}), encoding="utf-8")
    r = _run_checker("--root", str(tmp_path))
    assert r.returncode == 0 and "TO REVIEW: e4b.train.x" in r.stdout


def test_ci_runs_the_check():
    yaml = pytest.importorskip("yaml")
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    steps = [s for s in jobs["discoverability"]["steps"] if "check_gradient_records" in str(s.get("run"))]
    assert [s["run"].strip() for s in steps] == ["python scripts/check_gradient_records.py"]
    assert not {"if", "continue-on-error"} & set(steps[0])
    checkout = next(s for s in jobs["discoverability"]["steps"] if str(s.get("uses")).startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0                  # the date of a registration is read from every branch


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
def test_the_fault_live_and_one_wrong_gradient_among_good_ones(tmp_path, capsys):
    ref = _read(_Net(), "reference")
    same = gg.compare(ref, _read(_Net()))
    assert (same["verdict"], same["expected"], same["same_bytes"], same["losses_equal"], same["zero_signs"]) == ("PASS", 12, 12, True, 0)

    cut = gg.compare(ref, _read(_Net(_reentrant_with_no_input)))
    assert cut["missing"] == 6 and cut["different"] == 4 and cut["loss"]["arm"] == cut["loss"]["reference"]        # the loss cannot tell
    assert _reduce(0.84, cut)[0] == "VOID"

    name = "layers.1.mlp.lora_A"
    one = gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad.mul_(1.001)))
    assert (one["verdict"], one["different"], one["same_bytes"], one["worst"]["name"]) == ("DIFFER", 1, 11, name)
    assert _reduce(0.84, one)[0] == "VOID" and one["worst"]["relative"] == pytest.approx(1e-3, rel=1e-2)

    ok = gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad.mul_(1.001)), TOL)
    assert ok["verdict"] == "PASS" and _reduce(0.84, ok) == ("WIN", [])
    assert gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad.mul_(1.02)), TOL)["verdict"] == "DIFFER"

    def two(p):
        p["layers.0.attn.lora_B"].grad.mul_(1.004)
        p[name].grad.mul_(1.03)
        p["layers.2.mlp.lora_B"].grad.mul_(1.002)
    worst = gg.compare(ref, _read(_Net(), after=two), TOL)
    assert (worst["different"], worst["same_bytes"], worst["worst"]["name"]) == (1, 9, name)          # the largest, not the first or the last
    assert worst["worst"]["relative"] == pytest.approx(0.03, rel=1e-2)
    gg.write(ok, tmp_path / "grad_gate-fused.json")
    assert gg.main(["check", str(tmp_path / "grad_gate-fused.json")]) == 0 and "no control" in capsys.readouterr().out


def test_each_kind_of_bad_gradient_is_named_and_no_tolerance_excuses_it():
    ref, name = _read(_Net(), "reference"), "layers.0.attn.lora_B"
    for kind, change in (("zero", lambda p: p[name].grad.zero_()), ("not_finite", lambda p: p[name].grad.view(-1)[:1].fill_(float("nan"))),
                         ("missing", lambda p: setattr(p[name], "grad", None))):
        r = gg.compare(ref, _read(_Net(), after=change), {**TOL, "relative": gg.CAP})
        assert r["verdict"] == "DIFFER" and r[kind] == 1 and r["examples"] == {kind: [name]}, kind
    for change in (lambda g: g[:1], lambda g: g.double()):                                           # another shape, or another dtype
        new = _read(_Net())
        new["grads"][name] = change(new["grads"][name])
        assert gg.compare(ref, new)["examples"] == {"different": [name]}
    new["grads"][name] = new["grads"][name][:1]
    r = gg.compare(ref, new, {**TOL, "relative": gg.CAP})
    assert r["verdict"] == "DIFFER" and r["worst"] == {"name": name, "slice": None, "relative": None}


def test_a_lost_slice_cannot_hide_and_one_the_batch_never_reached_is_counted(tmp_path, capsys):
    """An adapter over all experts is one tensor: at 1 % of the whole one dead expert of 64 passes, so each slice is held to the bar."""
    stack = torch.nn.Module()
    stack.lora_A = torch.nn.Parameter(torch.zeros(64, 2, 8))
    x = torch.randn(64, 2, 8, generator=torch.Generator().manual_seed(5))
    x[7], x[9] = 1e-3 * x[7], 0                                 # a rarely routed expert, and one the batch never reaches
    assert x[7].norm() < 0.01 * x.norm()

    def read(arm, change=None):
        def backward():
            loss = (stack.lora_A * x).sum()
            loss.backward()
            if change:
                change(stack.lora_A.grad)
            return loss.detach()
        return gg.read(stack, backward, arm=arm, base={"model": "toy"}, batch={"x": x}, objective="sum", commits=COMMITS, expected=[("lora_A", stack.lora_A)])

    def against(change, tolerance={**TOL, "relative": gg.CAP}):
        return gg.compare(read("reference"), read("new", change), tolerance)
    for tolerance in (None, {**TOL, "relative": gg.CAP}):
        dead = against(lambda g: g[7].zero_(), tolerance)
        assert dead["verdict"] == "DIFFER" and dead["examples"] == {"zero": ["lora_A[7]"]}
        assert dead["slices"] == {"compared": 64, "not_exercised": 1}                                # the other zero slice is no fault
        woken = against(lambda g: g[9].fill_(1e-9), tolerance)                                       # a gradient where the reference has none
        assert woken["verdict"] == "DIFFER" and woken["worst"] == {"name": "lora_A", "slice": 9, "relative": None}
        assert woken["slices"]["not_exercised"] == 0
    wrong = against(lambda g: g[7].mul_(1.1))
    assert wrong["verdict"] == "DIFFER" and wrong["examples"] == {"different": ["lora_A"]} and wrong["worst"]["slice"] == 7
    near = against(lambda g: g[7].mul_(1.01))
    gg.write(near, tmp_path / "g.json")
    assert gg.main(["check", str(tmp_path / "g.json")]) == 0 and "1 of 64 expert slices not exercised by this batch" in capsys.readouterr().out


def test_an_adapter_that_was_left_out_leaves_the_speed_unread(tmp_path, capsys):
    """left_out=["*"] with a short list of expected tensors reads PASS on the fault: the attention that got no gradient is not in the list."""
    def read(net, arm):
        return _read(net, arm, expected=[a for a in gg.installed_adapters(net) if "layers.2.mlp" in a[0]], left_out=["*"])
    r = gg.compare(read(_Net(), "reference"), read(_Net(_reentrant_with_no_input), "fused"), control=read(_Net(), "reference"))
    gg.write(r, tmp_path / "g.json")
    assert r["verdict"] == "PASS" and r["expected"] == 2 and r["left_out"]["count"] == len(r["left_out"]["adapters"]) == 10
    assert gg.main(["check", str(tmp_path / "g.json")]) == 0 and "10 parameters left out" in capsys.readouterr().out
    says, why = _reduce(0.84, r)
    assert says == "VOID" and "left out 10 installed adapter" in why[0]
    assert _reduce(0.84, r, left_out=["layers.0.*", "layers.1.*"])[1] == [
        "the gradient record left out 2 installed adapter tensor(s), such as ['layers.2.attn.lora_A', 'layers.2.attn.lora_B']"]
    assert _reduce(0.84, r, left_out=["layers.[01].*", "layers.2.attn.*"]) == ("WIN", [])
    assert "1 parameters left out, such as ['a.lora_A']" in gg._notes({**r, "left_out": {"count": 1, "names": ["a.lora_A"], "adapters": ["a.lora_A"]}})
    first = {"count": 0, "names": []}                            # a record of the first version does not list the adapters
    assert _reduce(0.84, _passing(left_out=first)) == ("WIN", []) and _reduce(0.84, _passing(left_out={**first, "count": 1}))[0] == "VOID"


def test_a_lost_row_of_a_matrix_is_not_excused_by_a_tolerance():
    name = "layers.1.mlp.lora_B"
    small = lambda p: p[name].grad[3].mul_(1e-4)                 # noqa: E731

    def lost(p):
        p[name].grad[3].zero_()
    ref, tol = _read(_Net(), "reference", after=small), {**TOL, "relative": gg.CAP}
    r = gg.compare(ref, _read(_Net(), after=lost), tol)
    assert r["verdict"] == "DIFFER" and r["examples"] == {"zero": [f"{name}[3]"]} and r["worst"]["relative"] < 1e-3
    assert gg.compare(ref, _read(_Net(), after=lambda p: p[name].grad[3].mul_(2e-4)), tol)["verdict"] == "PASS"


def test_losses_per_micro_batch_and_a_tuple_in_the_base_survive_the_file(tmp_path):
    def read(arm, last=2.0):
        net = _Net()

        def backward():
            net(X).square().mean().backward()
            return [torch.tensor(1.0), last]
        return gg.read(net, backward, arm=arm, base={"model": "toy", "layers": (0, 1)}, batch={"x": X}, objective="mean square", commits=COMMITS)
    r = gg.compare(read("reference"), read("fused"))
    gg.write(r, tmp_path / "g.json")
    back = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert back["loss"] == {"reference": [1.0, 2.0], "arm": [1.0, 2.0]} and back["losses_equal"]
    assert _reduce(0.84, back, base={"model": "toy", "layers": (0, 1)}) == ("WIN", [])
    assert gg.compare(read("reference"), read("fused", float("nan")))["verdict"] == "VOID"


def test_a_tolerance_is_capped_and_its_registration_is_here(tmp_path, monkeypatch):
    ref, new = _read(_Net(), "reference"), _read(_Net(), after=lambda p: p["layers.1.mlp.lora_A"].grad.mul_(1.001))
    assert gg.compare(ref, new, {**TOL, "relative": gg.CAP})["verdict"] == "PASS"
    for bad in ({"relative": gg.CAP + 1e-6}, {"relative": float("inf")}, {"registered": "bench/x/ABSENT-PREREG.md"}, {"registered": ""}, {"registered": "README.md"}, {"reason": " "}):
        assert gg.compare(ref, new, {**TOL, **bad})["verdict"] == "VOID", bad
        with pytest.raises(ValueError, match="tolerance"):       # and before any reading
            gg.check_tolerance({**TOL, **bad})
    gg.check_tolerance(TOL)
    gg.check_tolerance(None)
    flat = {**TOL, "registered": "bench/x/X-PREREG.md#bars"}     # a staging folder holds the file by its name alone
    (tmp_path / "X-PREREG.md").write_text("bars", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    gg.check_tolerance(flat)
    assert gg.compare(ref, new, flat)["verdict"] == "PASS"


def test_a_reference_that_proves_nothing_is_void(tmp_path):
    name = "layers.0.attn.lora_A"
    for change in (lambda p: p[name].grad.zero_(), lambda p: setattr(p[name], "grad", None)):       # two zeros, or two absent, agree
        r = gg.compare(_read(_Net(), "reference", after=change), _read(_Net(), after=change))
        assert r["verdict"] == "VOID" and name in str(r["examples"])
    ref = _read(_Net(), "reference")
    for kw in ({"batch": {"x": X + 1}}, {"objective": "a sum"}, {"base": {"model": "another"}}, {"seed": 1}):
        r = gg.compare(ref, _read(_Net(), **kw))
        assert r["verdict"] == "VOID" and r["unlike"]
    other = _read(_Net())
    other["adapters_sha256"] = "0" * 64                          # the adapters did not start equal
    assert gg.compare(ref, other)["unlike"] == ["adapters_sha256"]
    for same in (_read(_Net(), "reference"), ref):               # one name for two arms, and one reading for both
        assert gg.compare(ref, same)["verdict"] == "VOID"
    lost = _read(_Net())
    lost["loss"] = float("nan")
    r = gg.compare(ref, lost)
    gg.write(r, tmp_path / "grad_gate-nan.json")                 # a whole record, that says why
    assert gg.main(["check", str(tmp_path / "grad_gate-nan.json")]) == 2 and "loss" in gg.verdict(r)[1][0]


def test_the_same_gradients_with_another_loss_are_said_to_have_one(tmp_path, capsys):
    new = _read(_Net())
    new["loss"] += 1
    r = gg.compare(_read(_Net(), "reference"), new)
    gg.write(r, tmp_path / "g.json")
    assert r["verdict"] == "PASS" and r["losses_equal"] is False
    assert gg.main(["check", str(tmp_path / "g.json")]) == 0 and "the losses are not equal" in capsys.readouterr().out


def test_a_repeat_passes_as_a_repeat_only():
    ref, again = _read(_Net(), "reference"), _read(_Net(), "reference")
    r = gg.repeat(ref, again)
    assert gg.verdict(r) == ("PASS", []) and r["kind"] == "repeat"
    says, why = _reduce(0.84, r)
    assert says == "VOID" and "only shows that one arm repeats itself" in why[0]
    assert gg.verdict({**r, "kind": "arms", "verdict": "PASS"})[0] == "VOID"                         # relabelled: both arms have one name
    name = "layers.2.mlp.lora_B"

    def one_bit(p):
        g = p[name].grad.view(-1)
        g[0] = torch.nextafter(g[0], torch.tensor(float("inf")))
    r = gg.repeat(ref, _read(_Net(), "reference", after=one_bit))
    assert r["verdict"] == "DIFFER" and r["examples"] == {"different": [name]}
    other = {**COMMITS, "grouped-nf4-gemm": "c" * 40}
    for bad in (_read(_Net()), _read(_Net(), "reference", commits=other), ref, _read(_Net(), "reference", batch={"x": X + 1})):
        assert gg.repeat(ref, bad)["verdict"] == "VOID"
    assert gg.verdict({**gg.repeat(ref, again), "tolerance": {**TOL, "registered_sha256": "0" * 64}})[0] == "VOID"


def test_a_reference_that_does_not_repeat_itself_decides_nothing():
    name = "layers.2.mlp.lora_B"
    ref, new = _read(_Net(), "reference"), _read(_Net(), after=lambda p: p[name].grad.mul_(1.001))
    noisy = _read(_Net(), "reference", after=lambda p: p[name].grad.mul_(1 + 1e-5))
    assert gg.compare(ref, new)["verdict"] == gg.compare(ref, new, control=_read(_Net(), "reference"))["verdict"] == "DIFFER"
    assert gg.compare(ref, _read(_Net()), control=_read(_Net(), "reference"))["control"]["verdict"] == "PASS"
    for tolerance in (None, TOL):                                # a tolerance is the new arm's, never the reference's
        r = gg.compare(ref, new, tolerance, control=noisy)
        assert r["verdict"] == "VOID" and r["control"]["examples"] == {"different": [name]} and "does not repeat itself" in gg.verdict(r)[1][0]
    for control in (_read(_Net(), "reference", batch={"x": X + 1}), _read(_Net(), "another"), ref, new,
                    _read(_Net(), "reference", after=lambda p: setattr(p[name], "grad", None))):
        assert gg.compare(ref, _read(_Net()), control=control)["verdict"] == "VOID"


def test_the_sign_of_a_zero_is_no_difference_and_is_said(tmp_path, capsys):
    name = "layers.0.mlp.lora_B"

    def zero(sign):
        return lambda p: p[name].grad.view(-1)[:1].fill_(sign * 0.0)
    ref = _read(_Net(), "reference", after=zero(1))
    for r in (gg.compare(ref, _read(_Net(), after=zero(-1))), gg.repeat(ref, _read(_Net(), "reference", after=zero(-1)))):
        assert (r["verdict"], r["same_bytes"], r["zero_signs"]) == ("PASS", 12, 1)
        gg.write(r, tmp_path / "g.json")
        assert gg.main(["check", str(tmp_path / "g.json")]) == 0 and "1 but for the sign of a zero" in capsys.readouterr().out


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
    for p in net.parameters():                                   # a gradient from before the gate is not this step's
        p.grad = torch.ones_like(p) if p.requires_grad else None
    again = _read(net)
    assert all(torch.equal(again["grads"][n], g) for n, g in r["grads"].items()) and all(p.grad is None for p in net.parameters())
    assert (r["expected_from"], r["left_out"], r["mode"]) == ("installed adapters", {"trains": [], "adapters": []}, "train")
    net.layers[1].attn.lora_A.requires_grad_(False)              # frozen by mistake: still expected, and the message says what to do if not
    cut = gg.compare(_read(_Net(), "reference"), _read(net))
    assert cut["examples"]["missing"] == ["layers.1.attn.lora_A"] and "pass expected=" in gg.verdict(cut)[1][0]


def test_everything_is_put_back_when_the_step_crashes(monkeypatch):
    net = _Net()
    before, rng = {n: p.detach().clone() for n, p in net.named_parameters()}, torch.random.get_rng_state()

    def crash(params):
        torch.rand(3)
        raise RuntimeError("out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        _read(net, after=crash)
    assert all(torch.equal(p, before[n]) and p.grad is None for n, p in net.named_parameters())
    assert torch.equal(rng, torch.random.get_rng_state())

    forked, fork = [], torch.random.fork_rng                     # every card's state, not only those that hold adapters
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: forked.append(devices) or fork(devices=[]))
    _read(net)
    assert forked == [[0, 1, 2]]


def test_what_a_reading_refuses():
    for kw in ({"expected": []}, {"batch": {}}):
        with pytest.raises(ValueError, match="empty"):
            _read(_Net(), **kw)
    net = _Net()
    twice = list(gg.installed_adapters(net))
    for expected in (twice + twice[:1], twice + [("another name", twice[0][1])]):
        with pytest.raises(ValueError, match="one name for one tensor"):
            _read(net, expected=expected)
    with pytest.raises(ValueError, match="no optimizer step"):
        _read(net, after=lambda p: p["layers.0.mlp.lora_A"].data.add_(1))
    net.gate = torch.nn.Parameter(torch.ones(2))                 # a router that trains, which no adapter list knows
    with pytest.raises(ValueError, match=r"1 parameter\(s\) train but are not expected.*gate"):
        _read(net)
    named = _read(net, left_out=["gat*"])
    assert named["left_out"] == {"trains": ["gate"], "adapters": []}
    r = gg.compare(_read(_Net(), "reference"), named)            # the reference does not train it
    assert r["verdict"] == "VOID" and r["unlike"] == ["left_out"] and r["left_out"] == {"count": 1, "names": ["gate"], "adapters": []}
    some = twice[:4]
    for _, p in gg.installed_adapters(net)[4:]:
        p.requires_grad_(False)
    part = _read(net, expected=some, left_out=["gate"])          # the caller's list; the adapters that do not train are in the record
    assert part["expected_from"] == "the caller" and len(part["grads"]) == 4
    assert part["left_out"]["trains"] == ["gate"] and part["left_out"]["adapters"] == sorted(n for n, _ in twice[4:])


@pytest.mark.parametrize("off", [lambda net: net.eval(), lambda net: net.layers[1].eval(), lambda net: net.layers[1].attn.eval()])
def test_a_model_or_a_part_of_it_in_eval_mode_is_refused(off):
    net = _Net()
    off(net)
    before, ran = {n: p.detach().clone() for n, p in net.named_parameters()}, []
    with pytest.raises(ValueError, match=r"call model.train\(\) first"):
        _read(net, after=ran.append)
    assert ran == [] and all(torch.equal(p, before[n]) for n, p in net.named_parameters())
    net.train()
    with pytest.raises(ValueError, match=r"call model.train\(\) first"):       # or the step switches it off
        _read(net, after=lambda p: off(net))
    net.train()

    def there_and_back():
        off(net)
        loss = net(X).square().mean()
        loss.backward()
        net.train()
        return loss.detach()
    with pytest.raises(ValueError, match=r"call model.train\(\) first"):       # or only while it runs
        gg.read(net, there_and_back, arm="a", base={"model": "toy"}, batch={"x": X}, objective="o", commits=COMMITS)
    assert not net._forward_pre_hooks and not torch.nn.modules.module._global_forward_pre_hooks


# -- the fault of release 0.60.0 itself, in a real model -------------------------------------------------------------------------------------
def _keep_as_released(model):
    """``keep_moe_activations(model)`` as 0.49.0 to 0.60.0 had it: its loop, word for word, on the package's own choice of layers and children."""
    from experts4bit_qlora.engines import moe_keep
    for layer in moe_keep._decoder_layers(model):
        assert layer.gradient_checkpointing
        ckpt = layer._gradient_checkpointing_func
        for _name, child in moe_keep._recompute_children(layer):
            orig = child.forward

            def forward(*args, _orig=orig, _ckpt=ckpt, _layer=layer, **kwargs):
                if _layer.training:                  # the condition Hugging Face's own layer checkpointing uses
                    return _ckpt(functools.partial(_orig, **kwargs), *args)
                return _orig(*args, **kwargs)
            child.forward = forward
        layer.gradient_checkpointing = False


@pytest.mark.filterwarnings("ignore:None of the inputs have requires_grad")
def test_the_released_fault_in_a_real_model_is_caught_and_eval_mode_is_refused(tmp_path, monkeypatch):
    """A tiny Qwen3-MoE through the recipe. In eval mode the fault does not run, and ``from_pretrained`` returns eval mode."""
    tr = pytest.importorskip("transformers")
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("accelerate")
    from experts4bit_qlora.engines import fast
    from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training
    kernels = types.ModuleType("nf4_qlora")                      # the expert kernel needs CUDA: the module's own reference forward stands in
    kernels.fused_grouped_lora = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "nf4_qlora", kernels)
    monkeypatch.setattr(fast, "fused_experts_train_forward", lambda mod, hs, idx, w: mod._e4b_train_ref(hs, idx, w))
    for var in ("E4B_MOE_KEEP_LAYERS", "E4B_CKPT_OFFLOAD"):
        monkeypatch.delenv(var, raising=False)
    cfg = tr.Qwen3MoeConfig(hidden_size=64, intermediate_size=128, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2,
                            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=97,
                            max_position_embeddings=64, decoder_sparse_step=1, norm_topk_prob=True, tie_word_embeddings=False)
    torch.manual_seed(0)
    tr.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tmp_path)
    ids = torch.randint(0, 97, (2, 24), generator=torch.Generator().manual_seed(3))

    def model(kept):
        m = prepare_qlora_training(str(tmp_path), QLoRASetup(r=4, alpha=8, adapter_dtype="fp32", pin=False), device="cpu").model.train()
        if kept:
            _keep_as_released(m)
        return m

    def read(m, arm):
        def backward():
            loss = m(input_ids=ids, labels=ids).loss
            loss.backward()
            return loss.item()
        return gg.read(m, backward, arm=arm, base={"model": "tiny Qwen3-MoE"}, batch={"input_ids": ids}, objective="mean CE", commits=COMMITS)
    whole, kept = model(False), model(True)
    ref, new = read(whole, "whole layers"), read(kept, "kept")
    assert sum("experts" in n for n in ref["grads"]) == 12 and sum("self_attn" in n for n in ref["grads"]) == 24
    r = gg.compare(ref, new, control=read(whole, "whole layers"))
    assert (r["verdict"], r["expected"], r["missing"], r["different"], r["same_bytes"]) == ("DIFFER", 36, 24, 8, 4)
    assert {k: r[k] for k in ("missing", "different", "same_bytes")} == {k: FAULT[k] for k in ("missing", "different", "same_bytes")}
    assert r["losses_equal"] and r["control"]["verdict"] == "PASS"
    with pytest.raises(ValueError, match=r"call model.train\(\) first.*eval mode"):
        read(kept.eval(), "kept")
    monkeypatch.setattr(gg, "_must_train", lambda *a: None)      # what the refusal is for: in eval mode the same model reads right
    assert gg.compare(read(whole.eval(), "whole layers"), read(kept, "kept"))["same_bytes"] == 36


def test_an_arm_in_another_precision_has_the_same_start_and_needs_a_tolerance():
    """The seeded values are exact in bf16, so fp32 and bf16 adapters start equal; their gradients are only close."""
    ref, low = _read(_Net(), "reference"), _read(_Net(ckpt=lambda run: run().to(torch.bfloat16).float()))
    r = gg.compare(ref, low)
    assert r["verdict"] == "DIFFER" and r["unlike"] == [] and 0 < r["worst"]["relative"] < 0.05
    assert gg.compare(ref, low, {"relative": 0.05, "reason": "attention's output in bf16", "registered": REGISTERED})["verdict"] == "PASS"
    a, b = ({"w": torch.zeros(8, 4, dtype=t)} for t in (torch.float32, torch.bfloat16))
    with torch.no_grad():
        for d in (a, b):
            gg._seed_values(list(d.items()), 0)
    assert a["w"].any() and torch.equal(a["w"], b["w"].float()) and gg._sha(a.items()) == gg._sha(b.items())


def test_two_processes_compare_through_files(tmp_path):
    for arm, name in (("reference", "ref.pt"), ("reference", "again.pt"), ("fused", "new.pt")):
        gg.save(_read(_Net(), arm), tmp_path / name)
    out, twice = tmp_path / "grad_gate-fused.json", tmp_path / "grad_gate-repeat.json"
    assert gg.main(["repeat", str(tmp_path / "ref.pt"), str(tmp_path / "again.pt"), "--out", str(twice)]) == 0
    assert gg.main(["compare", str(tmp_path / "ref.pt"), str(tmp_path / "again.pt"), "--out", str(out)]) == 2
    assert gg.main(["compare", str(tmp_path / "ref.pt"), str(tmp_path / "new.pt"), "--control", str(tmp_path / "again.pt"), "--out", str(out)]) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["same_bytes"] == 12 and record["control"]["verdict"] == "PASS"

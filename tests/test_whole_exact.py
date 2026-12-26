# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The third calculation of a gradient, in fp32 (bench/wholeruns/whole_exact.py): on test_whole_train.py's tiny model, with e4b's own check, gate and plain
loop. Its expert kernel is a stand-in. What it reads on a card, no test shows."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("accelerate")

import test_whole_train as train  # noqa: E402
import whole_exact as X  # noqa: E402

T, W, kept = train.T, train.W, train.kept
checkpoint, _env, tiny = train.checkpoint, train._env, train.tiny


@pytest.fixture()
def looked(tiny, tmp_path, monkeypatch):
    A, _ = T.harness()
    from bench.fullpass import fullpass_bar as B
    monkeypatch.setattr(A.T, "DEV", "cpu")
    monkeypatch.setattr(A, "installed_commit", lambda package: None)
    monkeypatch.setattr(T, "CHECK_ROW", 16)
    monkeypatch.setattr(B, "LAYERS", {"experts": 0, "attention": 1, "norms": 0, "sums": 1})
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    given = [{k: v[:16] for k, v in r.items()} for r in train.rows(120)]
    return lambda what, **settings: X.look(what, given, {**train.START, "micro_tokens": 64, "accum": 4, **settings}, tmp_path, train.proof())


def test_all_three_calculations_are_of_the_same_step(looked):
    got = looked("again")
    found = X.slices(got)
    assert got["check"]["holds"] and len(got["table"]) == 4 * kept.LAYERS and found and got["planted"] is None
    assert all(0 < s[2] and s[1] > 0 for s in found)                                                                      # an expert with a gradient had a token
    judged = X.judge(found)
    assert 0 < judged["the furthest"]["plain"] < 0.05 and not any(r["beyond"] for r in judged.values())                   # near fp32, and not in it
    assert [r["what"] for r in (got, looked("other"))] == ["again", "other"] and looked("other")["tokens"] != got["tokens"]
    json.dumps(got)


def test_the_third_calculation_is_the_gradient(looked, monkeypatch):
    """Against a calculation of its own in fp64: one expert, its weights as they are stored, and autograd over the plain formula."""
    caught = {}
    real = X.in_fp32
    monkeypatch.setattr(X, "in_fp32", lambda kept: caught.setdefault("got", real(caught.setdefault("kept", kept))))
    seeds, seed = {}, X.T.harness()[0] and __import__("grad_gate")._seed_values
    monkeypatch.setattr(__import__("grad_gate"), "_seed_values", lambda named, s: (seed(named, s), seeds.update({n: p.detach().double().clone() for n, p in named}))[0])
    looked("again")
    calls = [c for c in caught["kept"]["tape"].calls if c["name"] == "1.mlp.experts"]
    module = calls[0]["module"]
    names = {n.rsplit(".", 1)[1]: n for n in caught["got"]["grads"] if ".layers.1.mlp.experts." in n}
    expert = max(range(module.base.num_experts), key=lambda e: sum(int((c["args"][1] == e).sum()) for c in calls))
    leaves = {k: seeds[n][expert].clone().requires_grad_(True) for k, n in names.items()}
    base = module.base
    up, down = (base._dequantize_expert(packed, absmax, shape, expert, torch.float32).double() for packed, absmax, shape in
                ((base.gate_up_proj, base.gate_up_absmax, base._gate_up_shape), (base.down_proj, base.down_absmax, base._down_shape)))
    for c in calls:
        x, chosen, weight = (t.detach() for t in c["args"])
        row, place = (chosen == expert).nonzero(as_tuple=True)
        x = x[row].double()
        gate, value = (x @ up.T + module.scaling * (x @ leaves["gate_up_lora_A"].T) @ leaves["gate_up_lora_B"].T).chunk(2, dim=-1)
        y = torch.nn.functional.silu(gate) * value
        y = y @ down.T + module.scaling * (y @ leaves["down_lora_A"].T) @ leaves["down_lora_B"].T
        (y * weight[row, place, None].double() * c["grads"][0][row].double()).sum().backward()
    for k, n in names.items():
        exact, got = leaves[k].grad, caught["got"]["grads"][n][expert].double()
        assert exact.norm() > 0 and (got - exact).norm() / exact.norm() < 1e-5, k


def test_a_kernel_that_is_wrong_everywhere_is_a_fault_and_a_planted_expert_is_found(looked, tmp_path, monkeypatch):
    monkeypatch.setattr(X.W, "e4b_used", lambda root: {"version": "1", "of_the_kit": False})
    docs = {what: looked(what) for what in X.RUNS}

    def reading():
        for what, d in docs.items():
            (tmp_path / f"exact-{what}.json").write_text(json.dumps(d), encoding="utf-8")
        return X.read(tmp_path)
    got = reading()
    assert got["verdict"] == "ROUNDING" and got["planted"]["seen"] and got["planted"]["reads"] == pytest.approx(0.1, abs=0.02), got["why"]
    assert not docs["planted"]["check"]["holds"] and docs["planted"]["check"]["only_too_far"]                             # the registered check sees the planted ones too
    assert "**ROUNDING**" in X.report(got) and "| tokens |" in X.report(got)

    def wrong(module, h, i, w):
        y = module._e4b_train_ref(h, i, w)
        return y * 1.05 - (y * 0.05).detach()
    monkeypatch.setattr(kept.fast, "fused_experts_train_forward", wrong)
    docs["other"] = looked("other")
    got = reading()
    assert got["verdict"] == "FAULT" and any(w.startswith("other: the middle one") for w in got["why"]) and not any(w.startswith("again") for w in got["why"])


# ---- the rule, on made-up distances ----------------------------------------------------------------------------------------------
NAME, N = "model.layers.4.mlp.experts.gate_up_lora_A", 10000


def made(what, fast=(), plain=()):
    """One stack of 10,000 experts, each 0.004 from fp32 on both paths, but for those given. The last ten got no token."""
    f, p = [0.004] * N, [0.004] * N
    for into, values in ((f, fast), (p, plain)):
        into[:len(values)] = values
    at, idle = None, range(N - 10, N)
    if what == "planted":
        at, f[N - 11] = {"experts": {"gradient": [f"{NAME}[{N - 11}]"]}}, 0.1
    size, apart = [1.0] * N, [a + b for a, b in zip(f, p, strict=True)]
    for column in (size, f, p, apart):
        for i in idle:
            column[i] = None
    return {"what": what, "settings": {}, "check": {"wrong": ["against the plain loop: 1 of 576 gradients different"], "against_plain": {"too_far": ["1 of 576 gradients different"]}}, "planted": at,
            "tokens": {"4": [0 if i in idle else 1 + i % 100 for i in range(N)]}, "table": {NAME: {"size": size, "fast": f, "plain": p, "apart": apart}}, "e4b": {"of_the_kit": False}}


@pytest.fixture()
def reads(tmp_path):
    def run(**given):
        for what in X.RUNS:
            (tmp_path / f"exact-{what}.json").write_text(json.dumps({**made(what), **given.get(what, {})}), encoding="utf-8")
        return X.read(tmp_path)
    return run


def test_one_adapter_that_is_far_apart_is_no_fault_by_itself(reads):
    """It was picked for being far apart, so one of the two paths is much further off, and as often as not that is the fast one."""
    for fast, plain in (((0.045,), (0.004, 0.03)), ((0.004,), (0.045,))):
        got = reads(again=made("again", fast, plain))
        assert got["verdict"] == "ROUNDING", got["why"]
        assert got["runs"]["again"]["furthest"][0]["name"] == f"{NAME}[0]" and got["runs"]["again"]["furthest"][0]["tokens"] == 1


def test_the_distances_as_a_whole_make_a_fault(reads):
    half, one = made("other", [0.0061] * 5100), made("other", [0.0061] * 99)
    assert "the middle one" in " ".join(reads(other=half)["why"]) and reads(other=half)["verdict"] == "FAULT"
    got = reads(other=one)
    assert got["verdict"] == "FAULT" and "the 1 in 100 furthest on either path" in " ".join(got["why"])


def test_the_means_are_over_the_same_adapters_on_both_paths(reads):
    """Each path has its own thirty bad ones, equally far off. Neither is worse than the other."""
    fast, plain = [0.02, 0.004] * 30, [0.004, 0.02] * 30
    got = X.judge(X.slices(made("again", fast, plain)))
    for name, bad, n in (("the 1 in 100 furthest on either path, mean", 30, 99), ("the 25 furthest on either path, mean", None, 25)):
        assert not got[name]["beyond"] and (bad is None or got[name]["fast"] == pytest.approx(got[name]["plain"]) == pytest.approx((bad * 0.02 + (n - bad) * 0.004) / n))


def test_a_few_adapters_beyond_twice_the_plain_loops_decide_nothing(reads):
    got = reads(again=made("again", [0.0161], [0.004, 0.008]))
    assert got["verdict"] == "CANNOT_TELL" and len(got["why"]) == 1 and got["why"][0].startswith("again: the furthest, 0.0161 from fp32 against the plain loop's 0.0080")
    got = reads(again=made("again", [0.01] * 24, [0.004] * 24 + [0.0055]))
    assert got["verdict"] == "CANNOT_TELL" and "the 25 furthest on either path" in got["why"][0] and len(got["why"]) == 1


def test_a_planted_error_that_is_not_seen_decides_nothing(reads):
    got = reads(planted=made("planted", (), [0.06]))       # the plain loop itself is that far off once, so a tenth is not clear of it
    assert got["verdict"] == "CANNOT_TELL" and not got["planted"]["seen"] and "the planted fault at" in got["why"][0]


def test_an_expert_without_a_token_is_left_out_before_a_distance_is_read(reads):
    got = reads()
    assert {(r["adapters"], r["without a token"]) for r in got["runs"].values()} == {(N - 10, 10), (N - 11, 10)}           # the planted one is read by itself
    ghost = made("again")
    for column in ghost["table"][NAME].values():
        column[N - 1] = 0.5
    got = reads(again=ghost)
    assert got["verdict"] == "NOT_READ" and got["why"] == ["again: 1 adapters have a gradient though their expert got no token"]
    none = made("again")
    for column in none["table"][NAME].values():
        column[7] = None
    assert "got a token have no gradient" in reads(again=none)["why"][0]


def test_what_is_no_distance_is_no_reading(reads):
    fault = made("again")
    fault["check"]["wrong"].append("against the plain loop: e4b's fused rotary still ran in the plain loop")
    alone = made("other")
    alone["table"][NAME]["fast"][3] = float("inf")
    for given, why in (({"again": fault}, "fused rotary"), ({"other": alone}, "none on one side"), ({"planted": {"e4b": {"of_the_kit": True}}}, "another e4b")):
        got = reads(**given)
        assert got["verdict"] == "NOT_READ" and why in " ".join(got["why"])
    assert X.read(Path("nowhere"))["why"] == [f"{what}: no receipt" for what in X.RUNS]


def test_the_tokens_make_groups(reads):
    got = reads()["runs"]["again"]["by_tokens"]
    assert [b["tokens"] for b in got] == ["1", "2 to 3", "4 to 7", "8 to 15", "16 to 63", "64 and more"] and sum(b["slices"] for b in got) == N - 10


def test_the_simulation_can_be_repeated():
    pytest.importorskip("numpy")
    got = X.simulate(times=2, faults=1, n=2000)
    assert got == X.simulate(times=2, faults=1, n=2000) and len(got.splitlines()) == 2 + 4 * 4 * 2 and "the 25 furthest on either path, mean" in got.splitlines()[0]
    assert {line.split("|")[5].strip() for line in got.splitlines()[2:] if "all by" in line} == {"100%"} and {line.split("|")[5].strip() for line in got.splitlines()[2:] if "none" in line} == {"0%"}


def test_the_settings_of_the_box_are_e4bs():
    given = json.loads((Path(X.__file__).with_name("whole_exact.json")).read_text(encoding="utf-8"))["settings"]
    assert set(given) == set(W.START["e4b"]) and T.check_rows([{"input_ids": [1]}] * 100, given, 1)[1] * given["accum"] == 16
    assert W.seconds(W.EXACT) == 5760

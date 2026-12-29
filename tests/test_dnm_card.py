# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM's two processes on the card (bench/dnm/dnm_card.py), on test_keep_layers.py's tiny model and stand-ins, which run on a CPU: the arms' switches, the tape, the
fp32 calculation, the planted faults, the turns and the receipts. What either way costs or how it rounds on a card, no test shows."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
bitsandbytes = pytest.importorskip("bitsandbytes")
kernel = pytest.importorskip("nf4_qlora")
route = pytest.importorskip("nf4_route")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "dnm"))
import test_backward_prefetch as stand_in  # noqa: E402
import test_keep_layers as layers  # noqa: E402
import dnm_card as K  # noqa: E402
import dnm_reduce as red  # noqa: E402
from experts4bit_qlora.engines import train_determinism  # noqa: E402

_cpu, checkpoint = layers._cpu, layers.checkpoint
OFF = {"forward": 0.0, "gradient": 0.0}                    # how far the stand-in of the decoded way lies from the other one


@pytest.fixture()
def rows():
    ids = [[1 + (7 * i + 3 * j) % (layers.VOCAB - 1) for j in range(6 + 5 * i % 23)] for i in range(150)]
    return [{"input_ids": x, "attention_mask": [1] * len(x), "labels": [-100] * 3 + x[3:]} for x in ids]


@pytest.fixture()
def card(checkpoint, monkeypatch, tmp_path):
    """The tiny model as the box's processes see the large one."""
    kernel_forward, kernel_backward = kernel.FusedGroupedNf4.forward, kernel.FusedGroupedNf4.backward

    def chunks(n, N, K):
        for _ in route.decoded_chunks(n, N, K, route.decoded_max_bytes()):
            route.dequant_groups()

    def forward(ctx, *a):
        ctx.route, ctx.shape = route.train_gemm_route(torch.device("cpu")), (len(a[3]), a[1].shape[1], 2 * a[1].shape[2])
        y = kernel_forward(ctx, *a)
        if ctx.route != "decoded":
            return y
        chunks(*ctx.shape)
        route.ROUTE_STATS["decoded_fwd"] += 1
        return y + OFF["forward"] * y.roll(1, 0)

    def backward(ctx, g):
        got = kernel_backward(ctx, g)
        if ctx.route != "decoded":
            kernel.DGRAD_STATS["kernel"] += 1
            return got
        chunks(*ctx.shape)
        route.ROUTE_STATS["decoded_dgrad"] += 1
        return (got[0] + OFF["gradient"] * got[0].roll(1, 0), *got[1:])
    monkeypatch.setattr(kernel.FusedGroupedNf4, "forward", staticmethod(forward))
    monkeypatch.setattr(kernel.FusedGroupedNf4, "backward", staticmethod(backward))
    monkeypatch.setattr(route, "dequant_groups", lambda *a: None)
    monkeypatch.setattr("bitsandbytes.nn.modules.has_avx512bf16", lambda: False, raising=False)
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(pad_token_id=0, eos_token_id=0)))
    for name, value in (("synchronize", lambda *a: None), ("reset_peak_memory_stats", lambda *a: None), ("max_memory_allocated", lambda *a: 5), ("memory_stats", lambda *a: {"num_alloc_retries": 0})):
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(K, "DEVICE", "cpu")
    monkeypatch.setattr(K, "host", lambda: (0, 0, K.time.perf_counter()))
    monkeypatch.setitem(K.W.MODEL, "e4b", str(checkpoint))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setitem(train_determinism.STATE, "enabled", False)
    monkeypatch.setattr(sys.modules["torch.utils.deterministic"], "fill_uninitialized_memory", True)
    for name, value in (("GNF4_TRAIN_GEMM", ""), ("GNF4_DECODED_MAX_BYTES", ""), ("E4B_TRAIN_DET_GATHER", "")):         # gone again after the test, whatever arm was last
        monkeypatch.setenv(name, value)
        monkeypatch.delenv(name)
    monkeypatch.setattr(red, "SETTINGS", {**red.SETTINGS, "micro_tokens": 96})
    monkeypatch.setattr(red, "LAYERS", layers.LAYERS)
    monkeypatch.setitem(OFF, "forward", 0.0)
    monkeypatch.setitem(OFF, "gradient", 0.0)
    monkeypatch.setattr(red, "UPDATES", 2)
    monkeypatch.setattr(red, "BLOCKS", 4)
    return tmp_path


@pytest.fixture()
def read(card, rows, monkeypatch):
    def go():
        K.gradients(rows, card)
        doc = json.loads((card / "dnm-gradients.json").read_text(encoding="utf-8"))
        assert doc["e4b"]["of_the_kit"] is True            # these tests run the checkout; the reading asks for the installed package
        return {**doc, "e4b": {"of_the_kit": False}}
    return go


def test_all_arms_are_read_against_fp32_and_the_planted_faults_are_seen(read):
    doc = read()
    got = red.gradients(doc)
    assert got["verdict"] == "READ", got["why"]
    assert {k: v["verdict"] for k, v in got["arms"].items()} == dict.fromkeys("BCE", red.NEAR_ENOUGH) and all(p["seen"] for p in got["planted"].values())
    assert doc["planted"]["expert"]["reads"] == pytest.approx(0.1, abs=0.02) and doc["planted"]["attention"]["reads"] == pytest.approx(0.1, abs=0.02)
    assert doc["layer_passes"] == 2 * layers.LAYERS and doc["switched_off"] == layers.LAYERS and doc["e_unlike_a"] == 0
    assert doc["counts"]["A"]["kernel"] == doc["counts"]["B"]["decoded_dgrad"] == 4 * layers.LAYERS and not doc["counts"]["A"]["decoded_fwd"]
    stacks = doc["table"][red.GROUPS[0]]
    assert len(stacks) == 4 * layers.LAYERS and all(0 < d < 0.05 for c in stacks.values() for d in c["A"] if d is not None)         # near fp32, and not in it


def test_without_the_mask_the_attention_gives_the_same_tokens_the_same_gradient(read):
    """The micro-batches are padded. A token that saw a padded place, or a later one, would be far off. The two ways may round differently, on some computers more than on others."""
    doc = read()
    assert all(b["padding"] for b in doc["batches"])
    adapters = doc["table"][red.GROUPS[1]]
    assert len(adapters) == 8 * layers.LAYERS and all(0 < c[arm] < 1.5 * c["A"] for c in adapters.values() for arm in "CE")


def test_a_mask_that_comes_back_is_seen(card, rows):
    m, batch = K.Model(), max(K.T.micro_batches(rows, 96), key=K.padding)

    def ran(name, spoil=lambda: None):
        m.arm(name)
        spoil()
        then = m.counts()
        m.loss(batch, 1).backward()
        return m.counts(then)
    got = {name: ran(name) for name in red.ARMS}
    assert not red.routes_wrong(got, layers.LAYERS, layers.LAYERS), got
    assert all(got[x]["masked"] == 0 < got[x]["unmasked"] for x in "CE") and got["C"]["chunks"] > got["A"]["chunks"] == got["E"]["chunks"] == 0
    given = {}
    first = m.model.model.layers[0]
    first.self_attn.register_forward_pre_hook(lambda mod, a, kw: given.update(kw), with_kwargs=True)
    ran("B")
    first.register_forward_pre_hook(lambda mod, a, kw: (a, {**kw, "attention_mask": given["mask"]}), with_kwargs=True)          # as a library could
    given["mask"] = given["attention_mask"]
    for arm in "CE":
        back = red.routes_wrong({**got, arm: ran(arm)}, layers.LAYERS, layers.LAYERS)
        assert len(back) == 1 and back[0].startswith(f"{arm}: its attention was to get no mask"), back


def test_a_whole_stack_without_a_gradient_has_no_distance():
    some = torch.ones(3, 2, 2)
    assert K.far(None, some, each=3) == K.far(some, None, each=3) == ([None] * 3, [None] * 3) and K.far(None, some) == (None, None)


def test_the_fp32_calculation_is_the_gradient_of_the_module(card, rows):
    """Against fp64, for one attention module: the stored 4-bit weights decoded and multiplied plainly, since bitsandbytes' own product knows no fp64."""
    m = K.Model(seeded=True)
    replay = K.Replay(m, K.two(K.T.micro_batches(K.shuffled(rows), 96)))
    layer = m.model.model.layers[1].self_attn
    exact = replay.in_fp32()["grads"]
    names = [n for n, _ in m.named if ".layers.1.self_attn." in n]
    want = {n: 0 for n in names}
    for proj in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
        stored = proj.base.weight
        proj.base = torch.nn.Linear(proj.base.in_features, proj.base.out_features, bias=False)
        proj.base.weight.data = bitsandbytes.functional.dequantize_4bit(stored.data, stored.quant_state)
        assert proj.base.weight.dtype == torch.float32      # in_fp32 has to say so, or the decoded weight is rounded to bf16
    layer.double()
    for c in replay.calls:
        if c["name"] == "1.self_attn":
            lift = lambda t: t.detach().double().requires_grad_(t.requires_grad) if isinstance(t, torch.Tensor) and t.is_floating_point() else t  # noqa: E731
            args, kwargs = torch.utils._pytree.tree_map(lift, (c["args"], c["kwargs"]))
            m.model.zero_grad(set_to_none=True)
            out = replay.tape._live(layer(*args, **kwargs))
            torch.autograd.backward(out, [g.double() for g in c["grads"] if g is not None])
            want = {n: want[n] + p.grad.double() for n, p in m.named if n in names}
    for n in names:
        assert want[n].norm() > 0 and (exact[n].double() - want[n]).norm() / want[n].norm() < 1e-5, n


@pytest.mark.parametrize("where", ["forward", "gradient"])
def test_a_decoded_way_that_is_clearly_worse_gets_no_time_named(read, monkeypatch, where):
    monkeypatch.setitem(OFF, where, 0.05)
    got = red.gradients(read())
    assert got["verdict"] == "READ" and {k: v["verdict"] for k, v in got["arms"].items()} == {"B": red.WORSE, "C": red.WORSE, "E": red.NEAR_ENOUGH}, got


def test_the_times_are_taken_by_turns_and_can_be_read(card, rows, monkeypatch):
    monkeypatch.setattr(red, "SIZES", (32, 64))
    monkeypatch.setattr(red, "CYCLES", 8)
    monkeypatch.setattr(red, "ENOUGH", 6)
    monkeypatch.setattr(red, "WARM", 1)
    monkeypatch.setitem(red.T95, 3, 3.1824)
    path = card / "rows.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    m, had = K.Model, []
    monkeypatch.setattr(K, "Model", lambda **k: had.append(m(**k)) or had[0])
    before = {}
    real = K.Clock.all
    monkeypatch.setattr(K.Clock, "all", lambda self: before.update({n: p.detach().clone() for n, p in self.m.named}) or real(self))
    assert K.main(["times", "--rows", str(path), "--training-rows", str(path), "--out", str(card), "--until", str(K.time.time() + 3600)]) == 0
    doc = json.loads((card / "dnm-times.json").read_text(encoding="utf-8"))
    assert doc["ended"] == "the plan's cycles are done" and len(doc["cycles"]) == 8 and all(torch.equal(before[n], p) for n, p in had[0].named)          # the weights never move
    assert not red.unsound(doc["cycles"], doc["padding"]), red.unsound(doc["cycles"], doc["padding"])
    assert any(p == 0 for block in doc["padding"] for p in block) and any(c["arms"]["A"]["counts"]["unmasked"] for c in doc["cycles"])           # a micro-batch without padding gets no mask in any arm
    assert all(k == layers.LAYERS for c in doc["cycles"] for a in c["arms"].values() for k in a["kept"])
    got = red.times(doc, "", *[dict.fromkeys("BCE", red.NEAR_ENOUGH)] * 2)
    assert got["verdict"] == "READ" and set(got["changes"]) == set(red.CHANGES) and set(got["sizes"]) == {"32", "64"}, got
    assert all("positions" in s for s in got["sizes"].values()), got["sizes"]
    assert set(doc["profiles"]) == set(red.ARMS) and not any("failed" in p for p in doc["profiles"].values()), doc["profiles"]
    assert len(doc["training_positions"]) == len(K.T.micro_batches(rows, 96))


def coarse(w):
    """Like bf16 with four bits, so that nothing else in this small model rounds as much."""
    m, e = torch.frexp(w)
    return torch.ldexp(torch.round(16 * m) / 16, e)


@pytest.fixture()
def one(card, rows, monkeypatch):
    monkeypatch.setattr(red, "ODD", (1, 2))

    def go():
        K.expert(rows, card)
        doc = json.loads((card / "dnm-expert.json").read_text(encoding="utf-8"))
        assert doc["e4b"]["of_the_kit"] is True
        return {**doc, "e4b": {"of_the_kit": False}}
    return go


def test_the_weights_own_rounding_is_named_and_another_error_is_not(one, monkeypatch):
    def says():
        got = red.one_expert(one())
        assert got["verdict"] == "READ" and got["pairs"] == 1 + red.OTHERS, got
        return got["halves"]
    plain = says()
    assert all(h["verdict"] == red.NO_MATTER and h["B"] == h["A"] > 0 == h["A from A again"] for h in plain.values()), plain               # the stand-in of B does what A does
    monkeypatch.setattr(K, "as_decoded", coarse)
    real = stand_in._decode
    monkeypatch.setattr(stand_in, "_decode", lambda *a: coarse(real(*a)) if K.os.environ.get("GNF4_TRAIN_GEMM") == "decoded" else real(*a))
    named = says()
    assert all(h["verdict"] == red.ROUNDING and abs(h["slope of A"]) < 0.1 and h["B from the rounded weights"] < h["B"] / 2 for h in named.values()), named
    monkeypatch.setattr(stand_in, "_decode", real)
    monkeypatch.setitem(OFF, "forward", 0.05)
    other = says()
    assert all(h["verdict"] == red.ELSEWHERE for h in other.values()), other


def test_a_pair_without_the_expert_and_a_deadline_lose_no_other_draw(one, card, rows, monkeypatch):
    """One expert gets no token in one of the pairs, as may happen on the real rows."""
    monkeypatch.setattr(red, "OTHERS", 6)
    real, made = K.Replay.__init__, []

    def replay(self, m, batches, only=None):
        real(self, m, batches, only)
        made.append(self)
        if len(made) in (3, 4):                            # in both micro-batches of the third pair, and in the first of the fourth
            for c in self.calls[:2 if len(made) == 3 else 1]:
                chosen = next(t for t in torch.utils._pytree.tree_leaves((c["args"], c["kwargs"])) if isinstance(t, torch.Tensor) and not t.is_floating_point())
                chosen[(chosen == 2).any(dim=1)] = torch.tensor([0, 1])
    monkeypatch.setattr(K.Replay, "__init__", replay)
    doc = one()
    got = red.one_expert(doc)
    assert len(doc["draws"]) == 10 and doc["ended"] == "all are done" and doc["draws"][2]["tokens"][2] == 0 == len(doc["draws"][2]["heaviest"]) and {h[1] for h in doc["draws"][3]["heaviest"]} == {1}
    assert got["verdict"] == "READ" and got["pairs"] == 6, got
    now = [0.0]
    monkeypatch.setattr(K.time, "time", lambda: now.__setitem__(0, now[0] + 1) or now[0])
    K.expert(rows, card, until=12.0)
    late = json.loads((card / "dnm-expert.json").read_text(encoding="utf-8"))
    assert late["ended"] == "the deadline" and 0 < len(late["draws"]) < 7 and [d["pair"] for d in late["draws"]] == list(range(len(late["draws"])))


def test_the_tokens_terms_are_the_experts_gradient(card, rows):
    m = K.Model(seeded=True)
    replay = K.Replay(m, K.two(K.T.micro_batches(K.shuffled(rows), 96)), only="1.mlp.experts")
    assert [c["name"] for c in replay.calls] == ["1.mlp.experts"] * 2
    module, terms = m.model.model.layers[1].mlp.experts, []
    replay.in_fp32()
    with K.watched(module, 2, terms):
        got = replay.run("A", fp32=True, keep=False)["grads"]
    grad = next(g for n, g in got.items() if n.endswith("layers.1.mlp.experts.gate_up_lora_A"))[2]
    assert torch.allclose(sum(back.T @ x for x, back in terms), grad, rtol=1e-4, atol=1e-9) and grad.norm() > 0
    found = K.heaviest(terms, replay, 2, most=10 ** 6)
    assert len(found) == sum(len(x) for x, _ in terms) and found == sorted(found, reverse=True) and found[0][0] > 0
    assert all(bool(replay.real[n][row, place]) for share, n, row, place, _ in found if share)          # a padded place has no share: rows and places are read right
    assert sum(1 for f in found if f[0]) == K.X.tokens({"tape": replay.tape})["1"][2]
    # an expert without a token in one micro-batch, then in both: the plain loop does not call it there
    def without(call):
        chosen = next(t for t in torch.utils._pytree.tree_leaves((call["args"], call["kwargs"])) if isinstance(t, torch.Tensor) and not t.is_floating_point())
        chosen[chosen == 2] = 99                           # no expert's number
    without(replay.calls[0])
    assert {f[1] for f in K.heaviest(terms[1:], replay, 2)} == {1}
    with pytest.raises(BaseException, match="more often"):
        K.heaviest([terms[1], terms[1]], replay, 2)
    without(replay.calls[1])
    assert K.heaviest([], replay, 2) == []
    assert "_lora" not in vars(module) and "_dequantize_expert" not in vars(module.base)
    with pytest.raises(BaseException, match="no weight was decoded"), K.rounded(module.base):
        pass


def test_the_losses_in_fp32_are_the_timed_updates_own(card, rows, monkeypatch):
    """The same rows as the times', the whole model in fp32, no adapter, and near the arms' own losses."""
    monkeypatch.setattr(red, "JUDGED", 6)
    monkeypatch.setitem(red.T95, 7, 2.3646)
    m, had = K.Model, []
    monkeypatch.setattr(K, "Model", lambda **k: had.append(m(**k)) or had[-1])
    K.gradients(rows, card)
    exact = json.loads((card / "dnm-losses.json").read_text(encoding="utf-8"))
    assert exact["ended"] == "all are done" and "failed" not in exact and [(x["block"], x["update"]) for x in exact["updates"]] == [(b, u) for u in range(2) for b in range(4)]
    assert {p.dtype for p in had[0].model.parameters() if p.is_floating_point()} == {torch.float32}
    clock = K.Clock(K.Model(), rows, card, None)
    clock.doc["cycles"] = [clock.cycle(i) for i in range(4)]
    got = red.losses(exact, clock.doc)
    assert got["verdict"] == "READ" and got["updates"] == 8, got
    assert 0 < got["arms"]["A"]["distance"][0] < 0.01 * got["fp32"], got                 # rounding, and not another calculation
    other = json.loads(json.dumps(exact))
    other["updates"][0]["positions"][0] += 1
    assert "other rows" in red.losses(other, clock.doc)["why"][0]


def test_the_reference_has_no_adapter_and_nothing_in_bf16(card, rows, monkeypatch):
    def said(seeded, fault=lambda m: None):
        m = K.Model(seeded=seeded)
        with pytest.raises(BaseException, match="fast path is still on"):
            K.losses(m, rows, card, float("inf"))
        K.Replay(m, K.two(K.T.micro_batches(K.shuffled(rows), 96))).in_fp32()
        fault(m)
        K.losses(m, rows, card, float("inf"))
        return [x["loss"] for x in json.loads((card / "dnm-losses.json").read_text(encoding="utf-8"))["updates"]]
    assert said(True) == said(False)
    with pytest.raises(BaseException, match="the reference ran in"):       # it runs, and only the outputs' own dtype gives it away
        said(False, lambda m: m.model.lm_head.register_forward_hook(lambda mod, a, y: y.bfloat16()))
    monkeypatch.setattr(K, "to_fp32", lambda module, real=K.to_fp32: None if hasattr(module, "lm_head") else real(module))
    with pytest.raises(RuntimeError, match="dtype"):        # a model left in bf16 does not get that far: torch refuses the mix
        said(False)


def test_the_fp32_losses_stop_in_time_and_say_what_failed(card, rows, monkeypatch):
    m = K.Model(seeded=True)
    K.Replay(m, K.two(K.T.micro_batches(K.shuffled(rows), 96))).in_fp32()
    K.losses(m, rows, card, 0.0)
    assert json.loads((card / "dnm-losses.json").read_text(encoding="utf-8")) == {"updates": [], "ended": "the deadline"}
    calls, real = [], K.Model.loss

    def third(self, *a):
        calls.append(1)
        if len(calls) > 2:
            raise torch.OutOfMemoryError("made up")
        return real(self, *a)
    monkeypatch.setattr(K.Model, "loss", third)
    with pytest.raises(torch.OutOfMemoryError):
        K.losses(m, rows, card, float("inf"))
    doc = json.loads((card / "dnm-losses.json").read_text(encoding="utf-8"))
    assert "made up" in doc["failed"] and len(doc["updates"]) == 1


def test_the_arms_run_as_they_train_and_only_fp32_in_the_deterministic_mode(card, rows, monkeypatch):
    seen, real = set(), K.Replay.of_tokens
    monkeypatch.setattr(K.Replay, "of_tokens", lambda self, t, n: seen.add((t.dtype, K.os.environ.get("E4B_TRAIN_DET_GATHER"))) or real(self, t, n))
    backward, modes = torch.autograd.backward, set()

    def said(t, g=None, *a, **k):
        if isinstance(g, tuple):                           # a module's replay; the tape's own step hands over a loss
            modes.add((t[0].dtype, torch.are_deterministic_algorithms_enabled()))
        return backward(t, g, *a, **k)
    monkeypatch.setattr(torch.autograd, "backward", said)
    K.gradients(rows, card)
    assert seen == {(torch.bfloat16, None), (torch.float32, "1")} and modes == {(torch.bfloat16, False), (torch.float32, True)}
    assert not torch.are_deterministic_algorithms_enabled()


def test_an_arm_is_its_variable_and_its_mask(card, rows, monkeypatch):
    m = K.Model()
    given = []
    m.model.register_forward_pre_hook(lambda mod, a, kw: given.append(kw["attention_mask"]), with_kwargs=True)
    batch = max(K.T.micro_batches(rows, 96), key=K.padding)
    for name, (env, mask) in red.ARMS.items():
        m.arm(name)
        assert K.os.environ.get("GNF4_TRAIN_GEMM") == env.get("GNF4_TRAIN_GEMM")
        m.loss(batch, 1)
        assert (given[-1] is not None) == mask
        assert m.model._e4b_kept_layers.choose is m.choose[name] and len({id(c) for c in m.choose.values()}) == 4

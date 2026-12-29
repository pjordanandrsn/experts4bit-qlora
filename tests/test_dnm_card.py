# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM's three processes on the card (bench/dnm/dnm_card.py), on test_keep_layers.py's tiny model and stand-ins, which run on a CPU: the arms' switches, the tape, the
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
import test_keep_layers as layers  # noqa: E402
import dnm_card as K  # noqa: E402
import dnm_reduce as red  # noqa: E402
from experts4bit_qlora.engines import train_determinism  # noqa: E402

_cpu, checkpoint = layers._cpu, layers.checkpoint
OFF = {"forward": 0.0, "gradient": 0.0}                    # how far the stand-in of the decoded way lies from the other one
LONG_FROM = 20                                             # rows for each present expert, for this small model: its micro-batches of 96 tokens have more, and those of 32 fewer


def by_rows(way, groups, rows):
    """The kernels' own rule where the installed ones have the switch, and otherwise the same in one line."""
    real = getattr(route, "route_by_rows", None)
    return real(way, groups, rows) if real else "decoded" if K.os.environ.get("GNF4_DECODED_FROM_ROWS") == "on" and rows >= LONG_FROM * groups else way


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
        ctx.route, ctx.shape = by_rows(route.train_gemm_route(torch.device("cpu")), len(a[3]), a[0].shape[0]), (len(a[3]), a[1].shape[1], 2 * a[1].shape[2])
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
    monkeypatch.setattr(route, "DECODED_FROM_ROWS", LONG_FROM, raising=False)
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
    for name, value in (("GNF4_DECODED_FROM_ROWS", ""), ("E4B_TRAIN_PAD_MASK", ""), ("E4B_TRAIN_DET_GATHER", "")):         # gone again after the test, whatever arm was last
        monkeypatch.setenv(name, value)
        monkeypatch.delenv(name)
    monkeypatch.setattr(red, "SETTINGS", {**red.SETTINGS, "micro_tokens": 96})
    monkeypatch.setattr(red, "LAYERS", layers.LAYERS)
    monkeypatch.setitem(OFF, "forward", 0.0)
    monkeypatch.setitem(OFF, "gradient", 0.0)
    monkeypatch.setattr(red, "UPDATES", 2)
    monkeypatch.setattr(red, "BLOCKS", 4)
    monkeypatch.setattr(red, "USED", 2)
    return tmp_path


def receipt(folder, name):
    doc = json.loads((folder / name).read_text(encoding="utf-8"))
    assert doc["e4b"]["of_the_kit"] is True                # these tests run the checkout; the reading asks for the installed package
    return {**doc, "e4b": {"of_the_kit": False}}


@pytest.fixture()
def read(card, rows):
    def go():
        K.gradients(rows, card)
        return receipt(card, "dnm-gradients.json")
    return go


@pytest.fixture()
def paired(card, rows):
    def go(**k):
        K.pairs(rows, card, **k)
        return receipt(card, "dnm-pairs.json")
    return go


def test_all_arms_are_read_against_fp32_and_the_planted_faults_are_seen(read, paired):
    doc, more = read(), paired()
    got = red.gradients(doc, more)
    assert got["verdict"] == "READ", got["why"]
    assert {k: v["verdict"] for k, v in got["arms"].items()} == dict.fromkeys("BCE", red.NEAR_ENOUGH) and all(p["seen"] for p in got["planted"].values())
    assert doc["planted"]["expert"]["reads"] == pytest.approx(0.1, abs=0.02) and doc["planted"]["attention"]["reads"] == pytest.approx(0.1, abs=0.02)
    assert doc["layer_passes"] == 2 * layers.LAYERS and doc["switched_off"] == layers.LAYERS and doc["e_unlike_a"] == doc["c_unlike_b"] == 0
    assert doc["counts"]["A"]["kernel"] == doc["counts"]["B"]["decoded_dgrad"] == 4 * layers.LAYERS and not doc["counts"]["A"]["decoded_fwd"]
    stacks = doc["table"][red.GROUPS[0]]
    assert len(stacks) == 4 * layers.LAYERS and all(0 < d < 0.05 for c in stacks.values() for d in c["A"] if d is not None)         # near fp32, and not in it
    assert len(more["pairs"]) == len(more["planted"]["reads"]) == red.NEW and more["ended"] == "all are done" and more["planted"]["reads"] == pytest.approx([0.1] * red.NEW, abs=0.03)
    assert more["layer_passes"] == 2 * red.NEW * layers.LAYERS and more["counts"]["A"]["kernel"] == more["counts"]["B"]["decoded_dgrad"] == 2 * more["layer_passes"]
    assert got["over the pairs"]["pairs"] == red.NEW and set(got["over the pairs"]["the furthest of one pair, B over A"]) == {1.0}              # the stand-in of B does what A does
    only = red.gradients(doc)["arms"]                      # without the pairs nothing is said of the arms that decode once
    assert {k: v["verdict"] for k, v in only.items()} == {"B": red.UNREAD, "C": red.UNREAD, "E": red.NEAR_ENOUGH}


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
    assert all(c["outs"] is c["passed"] is None for c in replay.tape.calls)              # the host's memory: nothing that no one reads is kept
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
def test_a_decoded_way_that_is_clearly_worse_gets_no_time_named(read, paired, monkeypatch, where):
    more = paired()
    monkeypatch.setitem(OFF, where, 0.05)
    got = red.gradients(read(), more)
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
    assert got["sizes"]["32"]["decoded once"] == 0 < got["sizes"]["64"]["decoded once"] and set(doc["sizes"]["32"]["counts"]) == {"A", "B"}      # the kernels' switch goes by the length
    assert set(doc["profiles"]) == set(red.ARMS) and not any("failed" in p for p in doc["profiles"].values()), doc["profiles"]
    assert len(doc["training_positions"]) == len(K.T.micro_batches(rows, 96))


def test_the_pairs_are_ones_that_no_box_has_read(card, rows):
    batches = K.T.micro_batches(K.shuffled(rows), 96)
    own, some = K.two(batches), K.unread_pairs(batches)
    third = [b for b in batches if all(b is not x for x in own) and K.positions(b) > 72][:red.USED]                     # as Amendment 2's program took them
    taken = [id(b) for p in some for b in p]
    assert len(some) == red.NEW and len(set(taken)) == 2 * red.NEW and not {id(b) for b in own + third} & set(taken) and all(K.positions(b) > 72 for p in some for b in p)
    with pytest.raises(BaseException, match="nobody has read"):
        K.unread_pairs(batches[:20])


def test_a_fault_that_only_the_pairs_show_is_seen(read, paired, monkeypatch):
    first = read()
    monkeypatch.setitem(OFF, "gradient", 0.05)
    got = red.gradients(first, paired())["arms"]
    assert {k: v["verdict"] for k, v in got.items()} == {"B": red.WORSE, "C": red.WORSE, "E": red.NEAR_ENOUGH} and all("pair" in w for w in got["B"]["why"]), got


def test_the_pairs_numbers_are_the_plain_ones(card, paired, monkeypatch):
    """One adapter's distances, the added gradients', and the planted fault's, from the gradients themselves. And the adapters are afterwards what they were."""
    monkeypatch.setitem(OFF, "gradient", 0.01)
    kept, real, m, had = {}, K.Replay.run, K.Model, []
    monkeypatch.setattr(K, "Model", lambda **k: had.append(m(**k)) or had[-1])
    before = {}

    def run(self, arm, fp32=False, keep=True, within=None):
        before.setdefault("adapters", {n: p.detach().clone() for n, p in self.m.named})
        got = real(self, arm, fp32=fp32, keep=keep, within=within)
        kept.setdefault("fp32" if fp32 else "strong" if within else arm, []).append({n: None if g is None else g.double() for n, g in got["grads"].items()})
        return got
    monkeypatch.setattr(K.Replay, "run", run)
    doc = paired()
    assert {k: len(v) for k, v in kept.items()} == dict.fromkeys(("A", "B", "fp32", "strong"), red.NEW)
    name = next(n for n in doc["added"] if n.endswith("layers.1.mlp.experts.down_lora_A"))
    away = lambda x, y: ((x - y).norm() / y.norm()).item()  # noqa: E731
    for e in range(4):
        for arm in red.PAIRED:
            for i, p in enumerate(doc["pairs"]):
                if p["tokens"]["1"][e]:
                    assert p["table"][name][arm][e] == pytest.approx(away(kept[arm][i][name][e], kept["fp32"][i][name][e]), rel=1e-3)
            assert doc["added"][name][arm][e] == pytest.approx(away(*(sum(g[name][e] for g in kept[k]) for k in (arm, "fp32"))), rel=1e-2)
    at, e = doc["planted"]["at"][:-1].split("[")
    assert doc["planted"]["reads"] == pytest.approx([away(kept["strong"][i][at][int(e)], kept["fp32"][i][at][int(e)]) for i in range(red.NEW)], rel=1e-3)
    assert all(torch.equal(before["adapters"][n].float(), p.detach().float()) for n, p in had[0].named)


def test_a_deadline_keeps_the_pairs_that_are_done(card, rows, monkeypatch):
    now, real, wrote = [0.0], K.write, []
    monkeypatch.setattr(K.time, "time", lambda: now.__setitem__(0, now[0] + 1) or now[0])
    monkeypatch.setattr(K, "write", lambda doc, path, *a: wrote.append(len(doc["pairs"])) or real(doc, path, *a))
    K.pairs(rows, card, until=8.0)
    doc = receipt(card, "dnm-pairs.json")
    assert doc["ended"] == "the deadline" and 0 < len(doc["pairs"]) < red.PAIRS_LEAST and wrote == [*range(1, len(doc["pairs"]) + 1), len(doc["pairs"])]
    assert "are the least: the deadline" in red.pairs_unread(doc)[0] and doc["added"]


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
    for name, (env, _, mask) in red.ARMS.items():
        m.arm(name)
        assert {k: K.os.environ.get(k) for k in ("GNF4_DECODED_FROM_ROWS", "E4B_TRAIN_PAD_MASK", "GNF4_TRAIN_GEMM")} == {"GNF4_DECODED_FROM_ROWS": env.get("GNF4_DECODED_FROM_ROWS"), "E4B_TRAIN_PAD_MASK": env.get("E4B_TRAIN_PAD_MASK"), "GNF4_TRAIN_GEMM": None}
        m.loss(batch, 1)
        assert (given[-1] is not None) == mask
        assert m.model._e4b_kept_layers.choose is m.choose[name] and len({id(c) for c in m.choose.values()}) == 4
    monkeypatch.setitem(red.ARMS, "E", ({}, False, False))                 # a switch that the trainer does not know
    with pytest.raises(BaseException, match="wants the mask in arm E"):
        m.arm("E")

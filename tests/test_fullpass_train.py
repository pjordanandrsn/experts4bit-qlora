"""bench/fullpass/fullpass_train.py on CPU, with the tiny models and the stand-in trainer of TC1's trainer arm.

What this shows: the masked labels reach both loops, the clock closes at the saved file and leaves nothing out, and every check after the
save can fail. What it cannot show: either library on a card, Unsloth's own trainer with these rows, or a real save.
"""
from __future__ import annotations

import copy
import importlib.metadata
import json
import logging
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

import test_tc1_trainer_arm as arm_tests  # noqa: E402
from test_tc1_trainer_arm import R  # noqa: E402, F401  (the arm, on a private copy that is set to CPU)

from bench.fullpass import fullpass_train as F  # noqa: E402  (puts bench/common on the path)
from bench.fullpass.fullpass_read import COMPARED  # noqa: E402

import grad_gate  # noqa: E402
from torch.utils import deterministic as deterministic_mode  # noqa: E402
from experts4bit_qlora.engines import train_determinism  # noqa: E402
from experts4bit_qlora.engines.ckpt_offload import reentrant_checkpoint  # noqa: E402  (what enable_fast_train runs every layer through)
from experts4bit_qlora.engines.rmsnorm_train import disable_fused_rmsnorm_train  # noqa: E402
from bench.hp1 import hp1_lib  # noqa: E402

STEPS, ACCUM, MICRO = 6, 2, 2
M = F.MASKED


def rows(n=STEPS * ACCUM * MICRO):
    out = []
    for i in range(n):
        ids = [1 + (7 * i + 3 * j) % 60 for j in range(6 + (i * 5) % 11)]
        head = 2 + i % 3
        out.append({"id": f"r{i}", "input_ids": ids, "labels": [M] * head + ids[head:]})
    return out


def end_to_end(features):
    """One row without padding, with the labels the rows bring."""
    return {"input_ids": torch.tensor([[t for f in features for t in f["input_ids"]]]), "labels": torch.tensor([[t for f in features for t in f["labels"]]]),
            "packed_seq_lengths": torch.tensor([len(f["input_ids"]) for f in features])}


class Data(torch.utils.data.Dataset):
    from_dict = classmethod(lambda cls, d: cls(d))

    def __init__(self, d):
        self.d = d

    def __len__(self):
        return len(self.d["input_ids"])

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.d.items()}


def trl_like(real, asked, count=True, outside=False):
    """TRL's trainer as far as our columns go: labels are built from ``completion_mask``, and only when ``completion_only_loss`` asks for it.
    ``outside``: the loss is divided after the forward, and Unsloth's counter logs the number, as at the pinned commits."""
    class Trainer(real):
        def __init__(self, train_dataset=None, **kw):
            d = dict(train_dataset.d)
            masks = d.pop("completion_mask", None)
            if "labels" not in d:
                masks = masks if masks and asked.get("completion_only_loss") else [[1] * len(ids) for ids in d["input_ids"]]
                d["labels"] = [[t if m else M for t, m in zip(ids, mask, strict=True)] for ids, mask in zip(d["input_ids"], masks, strict=True)]
            super().__init__(train_dataset=Data(d), **kw)

        def get_batch_samples(self, *a, **k):
            samples, n = super().get_batch_samples(*a, **k)
            if count and outside:
                logging.getLogger(F.Counts.LOGGER).info(f"Unsloth: num_items_in_batch = {n}")
            return samples, n

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not outside:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            return model(**inputs).loss * (inputs["labels"][:, 1:] != M).sum() / num_items_in_batch
    return Trainer


class Ticks:
    """A clock that moves by one second each time it is read."""
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        self.t += 1
        return self.t


@pytest.fixture()
def side(R, monkeypatch, tmp_path):  # noqa: F811
    def go(framework, given=None, collator=end_to_end, now=None, save=None, trainer=None, **over):
        asked = {}
        arm_tests.install_trl(monkeypatch, collator=collator)
        sys.modules["datasets"].Dataset = Data
        config = sys.modules["trl"].SFTConfig
        monkeypatch.setattr(sys.modules["trl"], "SFTConfig", lambda **kw: asked.update(kw) or config(**{k: v for k, v in kw.items() if k not in F.ASKED}))
        monkeypatch.setattr(sys.modules["trl"], "SFTTrainer", trl_like(sys.modules["trl"].SFTTrainer, asked, **(trainer or {})))
        a = arm_tests.args_for(R, tmp_path, framework, **over)
        hp1 = types.ModuleType("hp1_lib")
        hp1.export_canonical = lambda model, slots, path, meta: {"path": path, "n_slots": len(slots), "meta": meta}
        monkeypatch.setitem(sys.modules, "hp1_lib", hp1)
        monkeypatch.setattr(F, "base_weights", lambda T, model: {"digest": "d" * 64})
        monkeypatch.setattr(F, "live_tensors", lambda framework, model: {k: v for k, v in model.state_dict().items() if "lora" in k})

        def keep(framework, model, folder):
            path = Path(folder) / "adapter.pt"
            torch.save({k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k}, path)
            return path
        now = now or Ticks()
        cell = F.run(R, a, arm_tests.loader(R, framework), given or rows(), F.Clock(now.t if isinstance(now, Ticks) else now(), now), save_fn=save or keep)
        return cell, asked
    return go


# ---- the two loops ------------------------------------------------------------------------------------------------------
def in_fp32(R, monkeypatch):  # noqa: F811
    """The tiny models hold bf16 adapters, whose steps round. In fp32 the two loops have to agree to the last digit that is logged."""
    start = R.T.apply_matched_init

    def raised(model, *a, **k):
        for p in model.parameters():
            p.data = p.data.float()
        return start(model, *a, **k)
    monkeypatch.setattr(R.T, "apply_matched_init", raised)


def test_both_sides_train_on_the_answers_alone_and_agree(R, side, monkeypatch):  # noqa: F811
    in_fp32(R, monkeypatch)
    (ours, _), (theirs, asked) = side("e4b"), side("unsloth")
    assert ours["losses"] == pytest.approx(theirs["losses"], abs=1e-6) and len(ours["losses"]) == STEPS and ours["losses_finite"]
    assert ours["given"]["wrong"] == theirs["given"]["wrong"] == [] and ours["steps"] == theirs["steps"] == STEPS
    assert asked["packing"] is False and asked["max_steps"] == STEPS and asked["train_sampling_strategy"] == "sequential"
    assert theirs["given"]["in_one_row"] == STEPS * ACCUM and ours["given"]["in_one_row"] == 0
    assert sum(ours["given"]["positions"]) > sum(theirs["given"]["positions"]) == sum(len(r["input_ids"]) for r in rows())


def test_a_divisor_applied_outside_the_model_is_read_from_the_trainers_own_count(R, side, monkeypatch):  # noqa: F811
    monkeypatch.setattr(logging.getLogger(F.Counts.LOGGER), "level", logging.INFO)
    in_fp32(R, monkeypatch)
    (ours, _), (theirs, _) = side("e4b"), side("unsloth", trainer={"outside": True})
    assert theirs["given"]["wrong"] == [] and theirs["loop"]["counts"] == [F.trained(rows()[k:k + ACCUM * MICRO]) for k in range(0, STEPS * ACCUM * MICRO, ACCUM * MICRO)]
    assert ours["losses"] == pytest.approx(theirs["losses"], abs=1e-6) and logging.getLogger(F.Counts.LOGGER).handlers == []
    silent, _ = side("unsloth", trainer={"outside": True, "count": False})
    assert len(silent["given"]["wrong"]) == STEPS * ACCUM and "divided by None" in silent["given"]["wrong"][0]


# ---- the gradients of the first steps ---------------------------------------------------------------------------------------
class Norm(torch.nn.Module):
    """A frozen norm, as its class computes it."""
    def forward(self, x):
        return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()


class Router(torch.nn.Module):
    """As transformers' Qwen3MoeTopKRouter: logits that nothing reads here, the weights of the chosen experts, and their numbers."""
    def __init__(self, width, experts=4, chosen=2):
        super().__init__()
        self.weight, self.chosen = torch.nn.Parameter(torch.randn(experts, width, generator=torch.Generator().manual_seed(11)), requires_grad=False), chosen

    def forward(self, h):
        logits = torch.nn.functional.linear(h.reshape(-1, h.shape[-1]), self.weight)
        top, which = torch.topk(torch.softmax(logits, -1), self.chosen, dim=-1)
        return logits, top / top.sum(-1, keepdim=True), which


def weighed(out, weights):
    """The tiny experts' output with the router's weight, and large enough to count beside the residual."""
    return out[0] * weights[:, :1] * 1e4


def like_the_real_layer(model, checkpoint):
    """The tiny layers call their projections themselves, on every expert alike. A real layer runs through a checkpoint: a norm, its attention, called with
    keywords and giving a pair back, and the residual; then a norm, the router, the experts on flattened tokens with the router's weights, and the residual."""
    class Attention(torch.nn.Module):
        def forward(self, hidden_states, attention_mask=None):
            x = hidden_states
            return self.o_proj(self.v_proj(x) * torch.sigmoid(self.q_proj(x) * self.k_proj(x)).mean(-1, keepdim=True)), None

    class Experts(type(model.model.layers[0].mlp.experts)):
        def forward(self, h, chosen, weights):
            return weighed(super().forward(h[None]), weights)

    def forward(layer, x):
        def whole(x):
            to = layer.on_its_way_to
            x = x + layer.self_attn(hidden_states=to("self_attn", layer.input_layernorm(x)), attention_mask=None)[0]
            h = layer.post_attention_layernorm(to("post_attention_layernorm", x)).view(-1, x.shape[-1])
            _, weights, chosen = layer.mlp.gate(to("mlp.gate", h))
            return x + layer.mlp.experts(to("mlp.experts", h), chosen, to("weights", weights)).view_as(x)
        return layer.checkpoint(whole, x, use_reentrant=False)
    for layer in model.model.layers:
        layer.self_attn.__class__, layer.mlp.experts.__class__, layer.checkpoint = Attention, Experts, checkpoint
        layer.forward, layer.input_layernorm, layer.post_attention_layernorm = types.MethodType(forward, layer), Norm(), Norm()
        layer.mlp.gate, layer.on_its_way_to = Router(model.config.hidden_size), lambda module, t: t
    model.model.norm = Norm()
    model.lm_head.register_forward_pre_hook(lambda m, args: (model.model.norm(args[0]),))
    for m in model.modules():
        if isinstance(m, Norm):
            m.forward, m._e4b_rmsnorm_train, m._e4b_rmsnorm_variant, m._e4b_rmsnorm_ref = m.forward, True, None, None              # as e4b marks one it has replaced
    model.model.embed_tokens.register_forward_hook(lambda m, i, out: out.requires_grad_(True))


def to_plain(model):
    disable_fused_rmsnorm_train(model)
    experts = [layer.mlp.experts for layer in model.model.layers if layer.mlp.experts.patched]
    for m in experts:
        m.patched = False
    return len(experts)


@pytest.fixture()
def check(R, monkeypatch, tmp_path):  # noqa: F811
    """The first three steps, whose first learning rate is zero as in the registered recipe."""
    monkeypatch.setattr(grad_gate, "installed_adapters", lambda model: [(n, p) for n, p in model.named_parameters() if "lora" in n])
    monkeypatch.setattr(R, "installed_commit", lambda pkg: "c" * 40)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")                                        # as the box script sets it. The rest is what the deterministic mode leaves behind
    monkeypatch.setenv("E4B_TRAIN_DET_GATHER", "1")
    monkeypatch.setitem(train_determinism.STATE, "enabled", False)
    monkeypatch.setattr(deterministic_mode, "fill_uninitialized_memory", True)

    def go(framework, alter=None, steps=F.GRADIENT_STEPS, plain=to_plain, checkpoint=reentrant_checkpoint, loop=None):
        asked = {}

        def altered(model):
            if framework == "e4b":
                like_the_real_layer(model, checkpoint)
            if alter:
                alter(model)
        arm_tests.install_trl(monkeypatch, collator=end_to_end)
        sys.modules["datasets"].Dataset = Data
        config = sys.modules["trl"].SFTConfig
        monkeypatch.setattr(sys.modules["trl"], "SFTConfig", lambda **kw: asked.update(kw) or config(**{k: v for k, v in kw.items() if k not in F.ASKED}))
        monkeypatch.setattr(sys.modules["trl"], "SFTTrainer", trl_like(sys.modules["trl"].SFTTrainer, asked))
        return F.gradients(R, arm_tests.args_for(R, tmp_path, framework, steps=steps), arm_tests.loader(R, framework, altered), rows(steps * ACCUM * MICRO), loop=loop, out=tmp_path, plain=plain)
    return go


SIDES = pytest.mark.parametrize("framework", ["e4b", "unsloth"])


@SIDES
def test_the_b_halves_have_a_gradient_at_step_1_and_the_a_halves_at_step_3(check, framework):
    got = check(framework)
    a, b = got["trained"]["A"], got["trained"]["B"]
    assert got["holds"] and got["wrong"] == [] and a == b > 0 and got["lr_per_step"][0] == 0.0 < got["lr_per_step"][1]
    assert got["kinds"] == [{"some": b, "zero": a}, {"some": b, "zero": a}, {"some": a + b}]             # a check of the first step alone would have passed on A halves without one


def through(name, how):
    """A fault in the gradient of one adapter half."""
    def alter(model):
        [p] = [p for n, p in model.named_parameters() if name in n and p.requires_grad][:1]
        p.register_hook(how)
    return alter


@SIDES
@pytest.mark.parametrize("name,step", [("lora_A", 3), ("lora_B", 1)])
def test_an_adapter_half_without_a_gradient_is_named(check, framework, name, step):
    got = check(framework, through(name, torch.zeros_like))
    assert not got["holds"] and got["wrong"][0].startswith(f"step {step}: 1 of ") and name in got["wrong"][0] and ": zero" in got["wrong"][0], got["wrong"]


@SIDES
@pytest.mark.parametrize("name", ["lora_A", "lora_B"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_gradient_that_is_not_finite_is_named_at_once(check, framework, name, value):
    got = check(framework, through(name, lambda g: g + value))                                      # clipping by the norm then spoils the others too
    assert not got["holds"] and got["wrong"][0].startswith("step 1: ") and "not finite" in got["wrong"][0], got["wrong"]


@SIDES
def test_an_adapter_that_the_loss_does_not_reach_is_named(check, framework):
    def cut(model):
        layer = model.model.layers[0]
        real = layer.forward
        layer.forward = lambda h, *a, **k: real(h, *a, **k).detach().requires_grad_(True)              # the layers above keep theirs
    got = check(framework, cut)
    assert not got["holds"] and "step 1: " in got["wrong"][0] and ": none" in got["wrong"][0]
    if framework == "e4b":
        assert got["against_plain"]["verdict"] == "DIFFER" and "against the plain loop: no gradient reaches the output of 5 modules, first 0.input_layernorm, 0.mlp.experts, 0.mlp.gate" in got["wrong"]


def most(held, what):
    """The largest distance of one sort, over all kinds of modules."""
    return max(rows[0]["relative"] for by in held["furthest"].values() for w, rows in by.items() if w == what)


def fast_path(how, layer=1):
    """The fast path of one layer's experts computes something else than the plain loop."""
    def alter(model):
        m = model.model.layers[layer].mlp.experts
        real = m.forward
        m.forward = lambda h, chosen, weights: weighed(how(m, h[None]), weights) if m.patched else real(h, chosen, weights)
    return alter


def test_the_fast_path_is_held_against_the_plain_loop_module_by_module(check, tmp_path):
    got = check("e4b")
    held, record = got["against_plain"], json.loads((tmp_path / "grad_gate-e4b.json").read_text())
    assert held["verdict"] == "PASS" and held["why"] == [] and held["training"] is True and (held["modules"], held["calls"]) == (11, 4 * ACCUM + 7)
    assert held["switched_off"] == 2 and held["still_replaced"] == 0 and most(held, "output") == most(held, "passed_down") == most(held, "gradient") == held["positions_lost"] == 0 and most(held, "joint") < 1e-6
    assert {k: list(v) for k, v in held["furthest"].items()} == {k: [w for w in ("output", "passed_down", "joint", "gradient") if w in whats] for k, whats in COMPARED.items()} and held["too_far"] == []
    assert held["fused_calls"] == {"rotary": 0, "q/k/v": 0, "norms": 0}                              # none of them runs on a CPU, and there is no card to ask it of
    assert grad_gate.verdict(record) == ("PASS", []) and record["same_bytes"] == record["expected"] == got["trained"]["A"] + got["trained"]["B"]           # the replay is the step itself, to the byte
    assert record["control"]["verdict"] == "PASS" and {k: record["tolerance"][k] for k in F.GATE} == F.GATE and record["slices"] == held["slices"] and record["commits"]["arm"] == dict.fromkeys(F.GATED, "c" * 40) and record["reference_zero"] == record["zero"] == 0
    assert check("unsloth")["against_plain"] is None


def test_another_checkpoint_is_read_the_same_way(check, tmp_path):
    """e4b's own runs a layer first without gradients, and again in the backward. Hugging Face's has them in the first run."""
    names, counts = ("same_bytes", "expected", "slices"), ("verdict", "why", "modules", "calls", "switched_off", "positions_lost", "slices")
    [mine, theirs] = [(check("e4b", checkpoint=c)["against_plain"], json.loads((tmp_path / "grad_gate-e4b.json").read_text()))
                      for c in (reentrant_checkpoint, torch.utils.checkpoint.checkpoint)]
    assert [mine[0][k] for k in counts] == [theirs[0][k] for k in counts] and [mine[1][k] for k in names] == [theirs[1][k] for k in names] and mine[0]["verdict"] == "PASS"


def cut_input(m, x):
    return m._reference(x.detach())


def tenth_too_small_an_input(m, x):
    return m._reference(x * 0.9 + (x * 0.1).detach())


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("how,gap", [(cut_input, "1"), (tenth_too_small_an_input, "0.1")])
@pytest.mark.parametrize("checkpoint", [reentrant_checkpoint, torch.utils.checkpoint.checkpoint])
def test_a_wrong_gradient_for_the_layers_below_is_named_where_it_arises(check, how, gap, layer, checkpoint):
    """Its own adapters are right and so is its output. The layers below replay the wrong gradient they were given, so they agree too."""
    got = check("e4b", fast_path(how, layer), checkpoint=checkpoint)
    [why, *more] = got["wrong"]
    assert why == f"against the plain loop: the gradient passed down by {layer}.mlp.experts is {gap} away" and got["against_plain"]["worst_gradient"] is None and got["against_plain"]["verdict"] == "DIFFER"
    assert more == []                                          # one that is missing whole is not named a second time for its positions


def between(alter_layer):
    """A fault between the modules of the second layer: in its checkpoint, or in a sum."""
    def alter(model):
        layer = model.model.layers[1]
        real = layer.checkpoint
        layer.checkpoint = lambda whole, x, **k: alter_layer(real, whole, x, k)
    return alter


def doubled(real, whole, x, k):
    y = real(whole, x, **k)
    return y * 2 - y.detach()


def without_the_residual(real, whole, x, k):
    return real(lambda x: whole(x) - x + x.detach(), x, **k)


@pytest.mark.parametrize("fault,where", [(doubled, "1.mlp.experts is 1 away"), (without_the_residual, "0.mlp.experts is ")])
@pytest.mark.parametrize("checkpoint", [reentrant_checkpoint, torch.utils.checkpoint.checkpoint])
def test_a_wrong_gradient_between_two_modules_is_named(check, fault, where, checkpoint):
    """Every module is right on its own, and each layer below agrees with the wrong gradient it was given."""
    got = check("e4b", between(fault), checkpoint=checkpoint)
    [why] = got["wrong"]
    assert why.startswith("against the plain loop: what the modules above passed down, against the gradient given to " + where) and most(got["against_plain"], "joint") > 0.03


@pytest.mark.parametrize("to,at", [("weights", "mlp.gate"), ("mlp.experts", "post_attention_layernorm"), ("mlp.gate", "post_attention_layernorm"), ("post_attention_layernorm", "self_attn"), ("self_attn", "input_layernorm")])
def test_a_gradient_that_changes_on_its_way_to_the_module_below_is_named(check, to, at):
    """What the experts pass down reaches the router and the norm below them, and from there the attention, through sums that no module holds."""
    def alter(model):
        model.model.layers[1].on_its_way_to = lambda module, t: t * 1.5 - (t * 0.5).detach() if module == to else t
    got = check("e4b", alter)
    [why] = got["wrong"]
    assert why.startswith(f"against the plain loop: what the modules above passed down, against the gradient given to 1.{at} is ") and got["against_plain"]["positions_lost"] == 0


def reads_something_else(change):
    """The checkpoint's second run is given another input than its first one had."""
    def fault(real, whole, x, k):
        runs = []

        def body(x):
            runs.append(x)
            return whole(x if len(runs) == 1 else change(x))
        return real(body, x, **k)
    return fault


@pytest.mark.parametrize("change", [lambda x: x.flip(0), lambda x: x * 1.1, lambda x: x * 1.01])
@pytest.mark.parametrize("layer", [0, 1])
def test_a_recompute_that_reads_another_input_is_named(check, change, layer):
    """Every gradient then belongs to another input than the loss does, and the plain loop would replay that same wrong input. The norm after the last
    layer runs once, so what it was given is the first run's."""
    def alter(model):
        at = model.model.layers[layer]
        real, fault = at.checkpoint, reads_something_else(change)
        at.checkpoint = lambda whole, x, **k: fault(real, whole, x, k)
    got = check("e4b", alter)
    held = got["against_plain"]
    assert got["wrong"][0].startswith("against the plain loop: what the modules ") and most(held, "joint") > F.BARS["sums"] and most(held, "output") == most(held, "passed_down") == 0, got["wrong"]


@pytest.mark.parametrize("module", ["mlp.gate", "self_attn", "self_attn.q_proj"])
def test_a_module_that_is_still_replaced_in_the_plain_loop_is_named(check, module):
    """It was held against itself then. e4b's own switch does not know a router that something else replaced."""
    def alter(model):
        m = model.model.layers[1].get_submodule(module)
        m.forward = m.forward
    got = check("e4b", alter)
    assert got["wrong"] == [f"against the plain loop: 1 modules do not run their class's own forward in the plain loop, first 1.{module}"] and got["against_plain"]["still_replaced"] == 1


@pytest.mark.parametrize("module", ["self_attn", "mlp.experts"])
def test_one_position_that_gets_no_gradient_is_named(check, module):
    """Its share of the whole is far inside the bar."""
    def alter(model):
        m = model.model.layers[0].get_submodule(module)
        real = m.forward

        def hole(x):
            keep = torch.ones(x.shape[:-1] + (1,))
            keep.view(-1)[-2] = 0.0
            return x * keep + (x * (1 - keep)).detach()
        m.forward = (lambda h, chosen, weights: real(hole(h) if m.patched else h, chosen, weights)) if module == "mlp.experts" else lambda hidden_states, attention_mask=None: real(hole(hidden_states) if model.model.layers[0].mlp.experts.patched else hidden_states)
    why = check("e4b", alter)["against_plain"]["why"]
    assert f"1 positions of the gradient passed down by 0.{module} are zero on one side alone" in why, why


def test_a_position_that_only_rounding_kept_apart_from_zero_is_not_lost():
    ref = torch.tensor([[3.0, 4.0], [0.0, 0.0], [1e-9, 0.0]])
    assert F.lost(torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]), ref) == 0 and F.lost(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]), ref) == 2
    assert F.lost(None, ref) == F.lost(ref, None) == 0


@pytest.mark.parametrize("part,stats", [("rotary", "rope_train.ROPE_TRAIN_STATS"), ("q/k/v", "train_qkv_fuse.TRAIN_QKV_STATS"), ("norms", "rmsnorm_train.RMSNORM_TRAIN_STATS")])
def test_a_fused_part_that_the_plain_loop_still_runs_is_named(R, check, monkeypatch, part, stats):  # noqa: F811
    """Then the module was held against itself. On a card each part also has to run in the timed path."""
    module, name = stats.split(".")
    count = getattr(importlib.import_module(f"experts4bit_qlora.engines.{module}"), name)
    monkeypatch.setitem(count, "calls", 0)

    def alter(model):
        m = model.model.layers[0].self_attn
        real = m.forward
        m.forward = lambda *a, **k: (count.__setitem__("calls", count["calls"] + 1), real(*a, **k))[1]
    got = check("e4b", alter)
    assert got["wrong"][0] == f"against the plain loop: e4b's fused {part} still ran in the plain loop" and got["against_plain"]["fused_calls"][part] > 0 == sum(got["against_plain"]["fused_calls"].values()) - got["against_plain"]["fused_calls"][part]


def test_a_norm_that_e4b_replaced_is_held_against_its_class(check):
    """Its output alone would not tell: the second one has the right output and passes down a gradient that is too large."""
    def said(how):
        def alter(model):
            model.model.layers[1].input_layernorm.forward = how
        return check("e4b", alter)["wrong"]
    where, own = "1.input_layernorm is 0.05", Norm().forward
    out, down = said(lambda x: own(x) * 1.05)
    assert out.startswith(f"against the plain loop: the output of {where}") and down.startswith(f"against the plain loop: the gradient passed down by {where}")
    [why] = said(lambda x: own(x) * 1.05 - (own(x) * 0.05).detach())
    assert why.startswith(f"against the plain loop: the gradient passed down by {where}")


def test_a_missing_gradient_and_an_empty_one_are_told_apart():
    one, none = torch.ones(3), torch.zeros(3)
    assert F.apart(None, one) == 1.0 and F.apart(one, None) == F.apart(one, none) == float("inf") and F.apart(None, None) == F.apart(none, None) == F.apart(None, none) == 0.0
    assert F.apart(one * float("nan"), one) != F.apart(one * float("nan"), one) and F.worst([(0.5, "a"), (float("nan"), "b"), (0.7, "c")])[1] == "b" and F.worst([])[1] == "no module"


def rounded(m, x):
    y = m._reference(x)
    return y + (y * 0.004).detach()


def scaled_gradient(m, x):
    y = m._reference(x)
    return y * 1.1 - (y * 0.1).detach()


@pytest.mark.parametrize("how,word", [
    (scaled_gradient, "different"),                                                                                  # the output is right and every gradient a tenth too large
    (lambda m, x: m._reference(x) + 0.1 * m._reference(x).detach(), "the output of 1.mlp.experts"),                  # the gradients of this module are right, its output is not
    (lambda m, x: m.base(x, m.gate_up_lora_A.detach(), m.gate_up_lora_B, m.down_lora_A, m.down_lora_B, m.scaling), "gate_up_lora_A"),
])
def test_a_fast_path_that_computes_something_else_is_named(check, how, word):
    got = check("e4b", fast_path(how))
    assert not got["holds"] and any(w.startswith("against the plain loop: ") and word in w for w in got["wrong"]) or word in got["wrong"][0], got["wrong"]


def in_the_backward(what):
    """``what(module, gradient)`` for the B half of the second layer's experts, in every backward."""
    def alter(model):
        m = model.model.layers[1].mlp.experts
        m.gate_up_lora_B.register_hook(lambda g: what(m, g))
    return alter


def test_one_expert_beyond_the_bar_is_named_though_the_whole_tensor_is_inside_it(check, tmp_path):
    def fifth(m, g):
        g = g.clone()
        g[0] *= 1.0 + 0.04 * m.patched
        return g
    got = check("e4b", in_the_backward(fifth))
    assert "against the plain loop: 1 of 24 gradients different" in got["wrong"] and got["against_plain"]["worst_gradient"]["slice"] == 0, got["wrong"]


def test_a_plain_loop_that_does_not_repeat_itself_proves_nothing(check):
    calls = []
    got = check("e4b", in_the_backward(lambda m, g: g if m.patched else g * (1 + 1e-3 * (calls.append(0) or len(calls)))))
    assert got["against_plain"]["verdict"] == "VOID" and any("does not repeat itself" in w for w in got["wrong"]), got["wrong"]


def test_only_the_plain_loop_runs_in_the_deterministic_mode(check):
    seen = set()
    got = check("e4b", in_the_backward(lambda m, g: seen.add((m.patched, torch.are_deterministic_algorithms_enabled()))))
    assert got["holds"] and seen == {(True, False), (False, True)} and not torch.are_deterministic_algorithms_enabled(), (seen, got["wrong"])


def test_the_timed_run_names_the_step_that_the_check_looked_at(check, side, tmp_path, R, monkeypatch):  # noqa: F811
    check("e4b")
    record, (ours, _) = json.loads((tmp_path / "grad_gate-e4b.json").read_text()), side("e4b")
    did = ours["first_step"]
    ask = dict(arm="fused", commits=did["commits"], base=did["base"], batch_sha256=did["batch"], objective=did["objective"])
    assert grad_gate.speed_reading("TIME", record, **ask) == ("TIME", [])
    other = side("e4b", given=rows()[4:] + rows()[:4])[0]["first_step"]
    assert grad_gate.speed_reading("TIME", record, **{**ask, "batch_sha256": other["batch"]})[0] == "VOID"
    assert "first_step" not in side("unsloth")[0]


def test_whether_the_fused_rotary_ran_is_on_the_receipt_and_stops_the_check(R, check, side, monkeypatch):  # noqa: F811
    from experts4bit_qlora.engines import rope_train
    real = importlib.metadata.version
    monkeypatch.setitem(rope_train.ROPE_TRAIN_STATS, "calls", 7)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.9" if name == "kernels" else real(name))
    assert side("e4b")[0]["rotary"] == {**rope_train.ROPE_TRAIN_STATS, "calls": 7, "kernels": "0.9"} and "rotary" not in side("unsloth")[0]
    assert F.rotary_why({"calls": 7}) == F.rotary_why({"calls": 0}, "cpu") == [] and all("never ran" in F.rotary_why(t)[0] for t in ({"calls": 0, "kernels": "0.9"}, {}, {"calls": True}))
    monkeypatch.setattr(F, "rotary_why", lambda turned, device: [f"asked with {turned['calls']} on {device}"])
    assert check("e4b")["wrong"] == ["asked with 7 on cpu"]


def test_the_receipt_holds_the_settings_the_process_was_started_with(R, monkeypatch, tmp_path):  # noqa: F811
    """Unsloth sets four variables of its own when it is imported. They are not knobs that somebody turned."""
    monkeypatch.setattr(F, "read_rows", lambda path, doc: [])
    monkeypatch.setitem(sys.modules, "tc1_trainer_arm", R)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(R, "environment", lambda a: {"torch": "t", "unsloth_env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}})

    def run(A, a, model_of, rows, clock):
        monkeypatch.setenv("UNSLOTH_IS_PRESENT", "1")
        return {"clock": {"seconds": 1.0}, "given": {"wrong": []}, "base": {"digest": "d" * 64}}
    monkeypatch.setattr(F, "run", run)
    for k in [k for k in os.environ if k.startswith("UNSLOTH_")]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("UNSLOTH_ENABLE_LOGGING", "1")
    monkeypatch.setenv(F.STARTED, "0")
    F.main(["unsloth", "--rows", "x", "--out", str(tmp_path)])
    assert json.loads((tmp_path / "train-unsloth.json").read_text())["env"] == {"torch": "t", "unsloth_env": {"UNSLOTH_ENABLE_LOGGING": "1"}}


def test_rounding_inside_the_bar_passes(check):
    got = check("e4b", fast_path(rounded))
    assert got["holds"] and 0.003 < most(got["against_plain"], "output") < 0.005, got["wrong"]


def test_a_check_that_did_not_leave_the_fast_path_shows_nothing(check):
    got = check("e4b", plain=lambda model: 0)
    assert got["wrong"] == ["against the plain loop: 5 modules do not run their class's own forward in the plain loop, first 0.input_layernorm, 0.post_attention_layernorm, 1.input_layernorm",
                            "0 of 2 expert modules went back to the plain loop"]


def test_an_adapter_that_no_module_holds_is_refused(check):
    def alter(model):
        model.lora_extra = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    with pytest.raises(F.Refused, match="outside the modules"):
        check("e4b", alter)


def test_start_values_that_were_not_all_set_are_named(check, monkeypatch, R):  # noqa: F811
    real = R.T.apply_matched_init
    monkeypatch.setattr(R.T, "apply_matched_init", lambda *a, **k: {**real(*a, **k), "complete": False})
    assert check("e4b")["wrong"] == ["the matched start values are incomplete"]


def test_only_a_line_of_the_counter_is_a_count():
    c, log = F.Counts(), logging.getLogger("a test's own")
    for text in ("Unsloth: num_items_in_batch = 400", "Unsloth: num_items_in_batch = None", "Unsloth: something else = 3"):
        c.emit(log.makeRecord(log.name, logging.INFO, "f", 1, text, (), None))
    assert c.counts == [400, None]


def test_every_argument_that_is_not_the_trainers_default_is_on_the_receipt(side):
    """The masks go in as TRL's own column: with a ``labels`` column Unsloth pads, and without ``completion_only_loss`` it trains on every token."""
    cell, asked = side("unsloth")
    plain = {"output_dir", "per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "warmup_steps", "learning_rate", "weight_decay", "lr_scheduler_type",
             "optim", "seed", "logging_steps", "report_to", "train_sampling_strategy"}
    assert {k: v for k, v in asked.items() if k not in plain} == F.ASKED == {"packing": False, "completion_only_loss": True, "router_aux_loss_coef": 0.0, "save_strategy": "no"}
    assert {**cell["loop"]["asked"], "output_dir": asked["output_dir"]} == asked and cell["recipe"]["lr"] == asked["learning_rate"] and cell["given"]["forwards"] == STEPS * ACCUM


def test_masks_that_the_trainer_ignores_are_caught(side, monkeypatch):
    monkeypatch.setattr(F, "ASKED", {k: v for k, v in F.ASKED.items() if k != "completion_only_loss"})
    cell, _ = side("unsloth")
    assert len(cell["given"]["wrong"]) == STEPS * ACCUM and all("other labels than row" in w for w in cell["given"]["wrong"])


def test_the_labels_decide_the_loss(side):
    whole = [dict(r, labels=[M] + r["input_ids"][1:]) for r in rows()]
    assert side("e4b")[0]["losses"] != pytest.approx(side("e4b", given=whole)[0]["losses"], abs=1e-3)


def test_our_loop_clips_as_the_trainer_does(R, side, monkeypatch):  # noqa: F811
    """The trainer clips at 1.0 by its default. Our loop is ours to get right, so what it passes on is written down."""
    real, asked = torch.nn.utils.clip_grad_norm_, []
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, most, **k: asked.append((len(list(params)), float(most))) or real(params, most, **k))
    cell, _ = side("e4b")
    tensors = sum(n for group in cell["adapter_precision"]["before_step_1"].values() for n in (group or {}).values())
    assert asked == [(tensors, 1.0)] * STEPS


def test_a_collator_that_drops_the_masks_is_caught(side):
    def drops(features):
        return dict(end_to_end(features), labels=torch.tensor([[t for f in features for t in [M] + f["input_ids"][1:]]]))
    cell, _ = side("unsloth", collator=drops)
    assert len(cell["given"]["wrong"]) == STEPS * ACCUM and all("other labels than row" in w for w in cell["given"]["wrong"])


# ---- the clock -----------------------------------------------------------------------------------------------------------
def test_the_clock_closes_at_the_saved_file_and_leaves_nothing_out(side):
    now, order = Ticks(), []

    def save(framework, model, folder):
        order.append(("saved", now.t))
        path = Path(folder) / "adapter.pt"
        torch.save({k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k}, path)
        return path
    cell, _ = side("e4b", now=now, save=save)
    parts = cell["clock"]["parts"]
    assert tuple(parts) == F.PARTS and all(v > 0 for v in parts.values())
    assert cell["clock"]["with_our_start"] == pytest.approx(sum(parts.values())) and 100 + sum(parts.values()) == order[0][1] + 1 == now.t
    assert cell["clock"]["seconds"] == pytest.approx(sum(parts.values()) - parts["matched_start"])


def test_a_saved_value_that_is_no_number_is_on_the_receipt(side):
    def save(framework, model, folder, spoil=True):
        path, kept = Path(folder) / "adapter.pt", {k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k}
        if spoil:
            next(iter(kept.values())).view(-1)[0] = float("inf")
        torch.save(kept, path)
        return path
    assert side("e4b", save=save)[0]["saved"]["finite"] is False
    assert side("e4b", save=lambda *a: save(*a, spoil=False))[0]["saved"]["finite"] is True


def test_the_first_step_is_one_step(side, monkeypatch):
    """Time stands still except where our loop prepares a micro-batch, so each part shows how many it holds. A step ends where the next
    one's first forward begins, so the first part also holds the preparing of one micro-batch of step 2."""
    now, real = Ticks(), F.collate
    now.__class__ = type("Still", (Ticks,), {"__call__": lambda self: self.t})

    def one(*a):
        now.t += 1
        return real(*a)
    monkeypatch.setattr(F, "collate", one)
    assert side("e4b", now=now)[0]["clock"]["parts"] == {**dict.fromkeys(F.PARTS, 0), "first_step": ACCUM + 1, "other_steps": (STEPS - 1) * ACCUM - 1}


def test_the_card_can_be_read_over_the_steps(side):
    """Amendment 85's clock rule takes these stamps as they are."""
    from bench.common import card_clock_timed as C
    doc, _ = side("e4b")
    edges = doc["arm_hook"]["record"]["edges"]
    windows, why = C.step_windows(edges, doc["step_ms"])
    assert [e["i"] for e in edges] == list(range(STEPS + 1)) and windows and not why


def test_both_sides_start_from_the_same_values_and_say_what_was_loaded(side):
    (ours, _), (theirs, _) = side("e4b"), side("unsloth")
    assert ours["start_sha_as_bf16"] == theirs["start_sha_as_bf16"] and len(ours["start_sha_as_bf16"]) == 64
    assert ours["loaded"]["n_patched"] == ours["loaded"]["n_layers"] and "moe_backend_selected" in theirs["loaded"]


def test_a_clock_out_of_order_or_open_is_refused():
    c = F.Clock(0, Ticks())
    with pytest.raises(F.Refused, match="out of order"):
        c.close("load")
    c.close("start")
    with pytest.raises(F.Refused, match="not closed"):
        c.report()
    with pytest.raises(F.Refused, match="ahead"):
        F.Clock(1e9, Ticks())


def test_what_the_model_was_given_does_not_stay_on_the_card(R, side, monkeypatch):  # noqa: F811
    moved = []
    host = R._host
    monkeypatch.setattr(R, "_host", lambda v: moved.append(v) or host(v))
    side("e4b")
    assert len(moved) >= STEPS * ACCUM * 3


# ---- what the model was given --------------------------------------------------------------------------------------------
def batch(two, **over):
    b = end_to_end(two)
    return {"input_ids": b["input_ids"], "labels": b["labels"], "attention_mask": None, "packed_seq_lengths": b["packed_seq_lengths"], **over}


def padded(two, **over):
    ids, mask, labels = F.collate(torch, two, 0, "cpu")
    return {"input_ids": ids, "labels": labels, "attention_mask": mask, "packed_seq_lengths": None, **over}


@pytest.mark.parametrize("form", [batch, padded])
def test_a_forward_with_the_registered_rows_passes_and_any_other_does_not(form):
    two, other = rows(2), rows(4)[2:]
    assert F.given(torch, form(two), two) is None
    assert "tokens" in F.given(torch, form(other), two) or "lengths" in F.given(torch, form(other), two)
    assert F.given(torch, form(two[::-1]), two)                                              # the order inside a micro-batch
    one = copy.deepcopy(two)
    one[1]["labels"][-1] = M
    assert "labels than row r1" in F.given(torch, form(one), two)
    assert F.given(torch, form(two, labels=None), two)


def test_filler_is_allowed_only_when_nothing_in_it_is_trained_on():
    two = rows(2)
    b = batch(two)
    more = {"input_ids": torch.cat([b["input_ids"], torch.tensor([[5, 6]])], 1), "packed_seq_lengths": torch.cat([b["packed_seq_lengths"], torch.tensor([2])])}
    assert F.given(torch, dict(b, **more, labels=torch.cat([b["labels"], torch.tensor([[M, M]])], 1)), two) is None
    assert F.given(torch, dict(b, **more, labels=torch.cat([b["labels"], torch.tensor([[M, 6]])], 1)), two) == "labels outside the rows"
    assert F.given(torch, dict(b, packed_seq_lengths=None), two) == "rows end to end without their lengths"
    n, m = (len(r["input_ids"]) for r in two)                                                 # Unsloth's CPU route says it by positions alone
    for at, right in (([*range(n), *range(m)], True), (list(range(n + m)), False), ([*range(m), *range(n)], n == m), ([*range(n), 0, *range(2, m + 1)], False), ([0] * (n + m), False)):
        why = F.given(torch, dict(b, packed_seq_lengths=None, position_ids=torch.tensor([at])), two)
        assert why == (None if right else "rows end to end without their lengths"), at
    assert F.given(torch, dict(b, position_ids=torch.tensor([[0] * (n + m)])), two) is None      # said outright, the lengths are taken as said
    p = padded(two)
    p["attention_mask"][0, 0] = 0
    assert "mask" in F.given(torch, p, two)


def steps_of(r):
    out = []
    for i in range(len(r) // (ACCUM * MICRO)):
        want = F.step_rows(r, i, MICRO, ACCUM)
        n = F.trained([x for b in want for x in b])
        out.append([batch(b, items=torch.tensor(n)) for b in want])
    return out


def test_every_row_once_in_its_step_with_the_registered_divisor():
    r = rows(8)
    assert F.ran(torch, steps_of(r), r, MICRO, ACCUM)["wrong"] == []
    again = steps_of(r)
    again[0].insert(1, again[0][0])
    seen = F.ran(torch, again, r, MICRO, ACCUM)
    assert seen["wrong"] == [] and seen["again"] == 1
    for alter, why in ((lambda s: s[0].pop(), "1 micro-batches instead of 2"), (lambda s: s[1].reverse(), "forward 1"), (lambda s: s.reverse(), "step 1"),
                       (lambda s: s[0][0].update(items=torch.tensor(3)), "divided by 3"), (lambda s: s[0][0].update(items=None), "divided by None"),
                       (lambda s: s[1].append(s[0][0]), "too many")):
        bad = steps_of(r)
        alter(bad)
        assert any(why in w for w in F.ran(torch, bad, r, MICRO, ACCUM)["wrong"]), why
    with pytest.raises(F.Refused, match="every row once"):
        F.ran(torch, steps_of(r), rows(12), MICRO, ACCUM)
    counts = [int(s[0]["items"]) for s in steps_of(r)]
    unseen = [[dict(b, items=None) for b in s] for s in steps_of(r)]
    assert F.ran(torch, unseen, r, MICRO, ACCUM, counts)["wrong"] == [] == F.ran(torch, steps_of(r), r, MICRO, ACCUM, counts)["wrong"]
    for other in ([counts[0] + 1, *counts[1:]], counts[:1], [None, *counts[1:]]):                # another count, one too few, one unread
        assert len(F.ran(torch, unseen, r, MICRO, ACCUM, other)["wrong"]) == ACCUM * (len(counts) - 1 if len(other) == 1 else 1)
    assert "or" in F.ran(torch, steps_of(r), r, MICRO, ACCUM, [counts[0] + 1, *counts[1:]])["wrong"][0]      # the model was given one number and the trainer counted another


# ---- the saved file -------------------------------------------------------------------------------------------------------
def test_the_saved_file_must_hold_the_live_values(side):
    assert side("e4b")[0]["saved"]["differs"] is None

    def rounded(framework, model, folder):
        path = Path(folder) / "adapter.pt"
        torch.save({k: v.detach().clone().to(torch.bfloat16) for k, v in model.state_dict().items() if "lora" in k}, path)
        return path
    cell, _ = side("e4b", save=rounded)
    assert "another value" in cell["saved"]["differs"] and cell["saved"]["types"] == ["torch.bfloat16"]


def test_a_missing_or_infinite_value_is_named():
    live = {"a": torch.tensor([1.0, 2.0], dtype=torch.bfloat16)}
    assert F.same_values(torch, {"a": torch.tensor([1.0, 2.0])}, live) is None                # another type, the same values
    assert "1 tensors missing" in F.same_values(torch, {}, live) and F.same_values(torch, {}, {})
    bad = {"a": torch.tensor([1.0, float("inf")])}
    assert "not finite" in F.same_values(torch, bad, bad)


# ---- the rows and the recipe ----------------------------------------------------------------------------------------------
def test_rows_that_are_not_the_frozen_ones_are_refused(tmp_path):
    from bench.fullpass import fullpass_set as S
    r, path = rows(4), tmp_path / "rows.json"
    path.write_text(json.dumps(r))
    doc = {"train": {"ids": [x["id"] for x in r], "inputs_sha256": S.digest([x["input_ids"] for x in r]), "labels_sha256": S.digest([x["labels"] for x in r])}}
    assert F.read_rows(path, doc) == r
    for key in doc["train"]:
        with pytest.raises(F.Refused, match="not the frozen ones"):
            F.read_rows(path, {"train": {**doc["train"], key: "other"}})


@pytest.mark.parametrize("framework", ["e4b", "unsloth"])
def test_the_recipe_is_amendment_85s(R, tmp_path, framework):  # noqa: F811
    """The options in the box script of amendment 85, and nothing its trainer arm would refuse."""
    a = F.options(R, framework, model="Qwen/Qwen3-30B-A3B", revision="0" * 40, out=tmp_path, steps=375, micro=2, accum=4)
    script = (arm_tests.TC1 / "tc1_run.sh").read_text()
    body = script[script.index("tc1_pos85_family(){"):]
    body = body[:body.index("\n  can_run")]
    assert '--adapter-dtype native --lora-init matched:$MATCHED_SEED' in body and (a.adapter_dtype, a.lora_init) == ("native", "matched:3407")
    assert '"--attn-4bit 1 $MATCH"' in body and '"--grad-ckpt unsloth --unsloth-targets $UT7 $MATCH"' in body
    if framework == "e4b":
        assert (a.arm, a.attn_4bit, a.dgrad) == ("fused", 1, 1)
    else:
        assert a.arm == "unsloth" and a.grad_ckpt == "unsloth" and f'UT7="{a.unsloth_targets}"' in script
    parser = R.T.build_parser()
    given = {k: parser.get_default(k) for k in vars(a)}
    assert R.refused_options(a, given) == [] and not a.offload and not a.profile_steps
    recipe = json.loads((arm_tests.REPO / "bench/h2h-2026-10-02/tc1/receipts/tc1-5090-pos80/public/qwen3pos80_e4b_fused_attn4_m_fd.json").read_text())
    assert {k: getattr(a, k) for k in ("lr", "r", "alpha", "seed", "micro_batch", "accum", "seq")} == {k: recipe[k] for k in ("lr", "r", "alpha", "seed", "micro_batch", "accum", "seq")}
    assert f"{a.optim}(lr={a.lr}, weight_decay={a.weight_decay}) schedule={a.lr_schedule} warmup_steps={a.warmup_steps}" == recipe["optimizer"]


# ---- the base weights -------------------------------------------------------------------------------------------------------
class Base:
    """Weights by name, as ``hp1_base_slots`` hands them over."""

    def __init__(self, raw_ok=True):
        g = torch.Generator().manual_seed(1)
        self.w = {(L, kind, e): torch.randn(shape, generator=g).to(torch.bfloat16) for L in (0, 1)
                  for kind, e, shape in (("gate_up", 0, (4, 6)), ("gate_up", 1, (4, 6)), ("down", 0, (6, 4)), ("norm:input", -1, (6,)))}
        self.w[(-1, "embed", -1)] = torch.randn(10, 6, generator=g).to(torch.bfloat16)
        marks = {"raw_ok": raw_ok, "raw_checked": 3, "raw_mismatch": []}
        self.T = types.SimpleNamespace(torch=torch, hp1_base_slots=lambda model: ({k: (None, lambda k=k: self.w[k]) for k in self.w}, {"expert": "nf4"}, 2),
                                       hp1_base_digest=lambda model, slots: marks)

    def read(self, **k):
        return F.base_weights(self.T, None, **k)


def test_the_base_digest_covers_every_weight_by_name_shape_type_and_bytes():
    b = Base()
    got = b.read()
    assert (got["n_slots"], got["n_layers"], got["bytes"]) == (9, 2, 2 * (6 * 24 + 2 * 6 + 60)) and got["kinds"]["gate_up"] == {"4x6 torch.bfloat16": 4} and got["raw_ok"] is True
    assert set(got["parts"]) == {"0|gate_up", "0|down", "0|norm:input", "1|gate_up", "1|down", "1|norm:input", "-1|embed"}
    assert all(b.read(at_once=n)["digest"] == got["digest"] for n in (1, 2, 9)) and Base(raw_ok=False).read()["raw_ok"] is False
    b.w = dict(reversed(b.w.items()))
    assert b.read()["digest"] == got["digest"]                                                 # the order in which a library holds them is nothing
    json.dumps(got)


@pytest.mark.parametrize("what", ["a value", "two values that keep both sums", "two bytes swapped", "a shape", "a type", "a name", "a missing weight", "two weights swapped"])
def test_any_other_base_has_another_digest(what):
    b = Base()
    was, k = b.read(), (1, "gate_up", 1)
    if what == "a value":
        b.w[k].view(torch.int16)[3, 5] ^= 1
    elif what == "two values that keep both sums":                                              # +1 -2 +1 on neighbours: the older fingerprint does not move
        x = b.w[k].view(torch.int16)
        old = hp1_lib.slot_fingerprint(b.w[k])
        x[0, 0] += 1
        x[0, 1] -= 2
        x[0, 2] += 1
        assert hp1_lib.slot_fingerprint(b.w[k]) == old
    elif what == "two bytes swapped":
        x = b.w[k].view(torch.uint8)
        i = next(i for i in range(1, x.numel()) if x.flatten()[i] != x.flatten()[0])
        x.view(-1)[[0, i]] = x.view(-1)[[i, 0]]
    elif what == "a shape":
        b.w[k] = b.w[k].reshape(6, 4)
    elif what == "a type":
        b.w[k] = b.w[k].view(torch.int16)
    elif what == "a name":
        b.w[(1, "gate_up", 2)] = b.w.pop(k)
    elif what == "a missing weight":
        del b.w[k]
    else:
        b.w[k], b.w[(1, "gate_up", 0)] = b.w[(1, "gate_up", 0)], b.w[k]
    got = b.read()
    assert got["digest"] != was["digest"] and [p for p in was["parts"] if got["parts"].get(p) != was["parts"][p]] == ["1|gate_up"]

"""bench/tc1/tc1_trainer_arm.py on CPU: each library in its own loop, read by one watch.

Tiny models of tc1_arm.py's self-test stand in for both libraries, and transformers' own ``Trainer`` stands in for Unsloth's, with a
collator that lays a micro-batch end to end in one row, as Unsloth's does. What this shows: the receipts, the watch, the row check and the
two loops. What it cannot show: anything about Unsloth's kernels, its planner or its cache on a card.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

REPO = Path(__file__).resolve().parents[1]
TC1 = REPO / "bench" / "tc1"
STEPS, ACCUM, MICRO = 6, 2, 2


@pytest.fixture()
def R(monkeypatch):
    """The arm under test, on a private copy of tc1_arm.py that is set to CPU."""
    monkeypatch.syspath_prepend(str(TC1))
    for name in ("tc1_arm", "tc1_trainer_arm", "nf4_qlora", "trl", "datasets", "unsloth_zoo", "unsloth_zoo.temporary_patches", "unsloth_zoo.mxfp4_gemm",
                 "unsloth_zoo.temporary_patches.moe_utils", "unsloth_zoo.temporary_patches.moe_utils_bnb4bit", "unsloth.kernels.dequant_cache",
                 "unsloth.models._block_compile", "unsloth.optimizers.bf16_stochastic_rounding", "unsloth.bnb_shim.bitsandbytes.optim.optimizer"):
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
    import tc1_trainer_arm as arm
    monkeypatch.setattr(arm.T, "DEV", "cpu")
    arm.T._install_fake_modules()
    install_trl(monkeypatch)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield arm
    torch.set_num_threads(threads)


class Rows(torch.utils.data.Dataset):
    def __init__(self, d):
        self.d = d

    @classmethod
    def from_dict(cls, d):
        return cls(d)

    def __len__(self):
        return len(self.d["input_ids"])

    def __getitem__(self, i):
        return {"input_ids": self.d["input_ids"][i]}


def end_to_end(features):
    """One row without padding; the first token of every document carries no label."""
    ids, labels, lengths = [], [], []
    for f in features:
        ids += f["input_ids"]
        labels += [-100] + f["input_ids"][1:]
        lengths.append(len(f["input_ids"]))
    return {"input_ids": torch.tensor([ids]), "labels": torch.tensor([labels]), "packed_seq_lengths": torch.tensor(lengths)}


def install_trl(monkeypatch, collator=end_to_end, before_step=None, **forced):
    trl, data = types.ModuleType("trl"), types.ModuleType("datasets")
    data.Dataset = Rows

    def config(**kw):
        return transformers.TrainingArguments(**dict(kw, use_cpu=True, remove_unused_columns=False, disable_tqdm=True, save_strategy="no", **forced))

    class SFTTrainer(transformers.Trainer):
        def __init__(self, processing_class=None, **kw):
            super().__init__(data_collator=collator, **kw)

        def training_step(self, model, inputs, num_items_in_batch=None):
            again = before_step(self.state.global_step) if before_step else 0
            for _ in range(again):                          # a forward that ran out of memory, and is about to be done again
                model.train()
                model(**self._prepare_inputs(inputs), num_items_in_batch=num_items_in_batch)
            return super().training_step(model, inputs, num_items_in_batch)
    trl.SFTConfig, trl.SFTTrainer = config, SFTTrainer
    monkeypatch.setitem(sys.modules, "trl", trl)
    monkeypatch.setitem(sys.modules, "datasets", data)


class Out(dict):
    __getattr__ = dict.__getitem__


def with_token_count(T, mode):
    """The tiny model with a loss that takes the step's token count, as both libraries' real models do."""
    class Model(T._TinyLM):
        def forward(self, input_ids, labels=None, attention_mask=None, packed_seq_lengths=None, num_items_in_batch=None, **kw):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            logits = self.lm_head(h)
            reduction = "mean" if num_items_in_batch is None else "sum"
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), reduction=reduction)
            return Out(loss=loss if num_items_in_batch is None else loss / num_items_in_batch, logits=logits)
    return Model(mode)


def loader(R, side, alter=None):
    T = R.T

    def load(a):
        m, x = (T._selftest_load_e4b if side == "e4b" else T._selftest_load_unsloth)(a)
        full = with_token_count(T, side)
        if side == "e4b":
            for layer in full.model.layers:
                layer.mlp.experts.patched = True
        if alter:
            alter(full)
        return full, x
    return load


def args_for(R, tmp_path, side, **over):
    T = R.T
    (tmp_path / "adapters").mkdir(exist_ok=True)
    rows = [[1 + (7 * i + 3 * j) % 60 for j in range(5 + (i * 5) % 11)] for i in range(STEPS * ACCUM * MICRO + 3)]
    held = [[2 + (i + j) % 50 for j in range(9)] for i in range(4)]
    body = json.dumps({"train": rows, "eval": held}, separators=(",", ":")).encode()
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps({"train": rows, "eval": held, "sha256": T.sha_bytes(body), "pad_id": 0, "fam": "tiny", "template": "none"}))
    a = T.build_parser().parse_args(
        ["--framework", side, "--arm", "fused" if side == "e4b" else "unsloth", "--tag", side, "--fam", "tiny", "--model", "selftest/tiny", "--revision", "0" * 40,
         "--steps", str(STEPS), "--accum", str(ACCUM), "--micro-batch", str(MICRO), "--autocast", "0", "--lr", "0.01", "--r", "2", "--alpha", "4", "--seed", "3407",
         "--optim", "adamw_torch", "--weight-decay", "0.001", "--lr-schedule", "linear", "--warmup-steps", "2", "--tokens", str(tokens), "--eval-n", "4",
         "--lora-init", "matched:3407", "--prereg", "p.md", "--out", str(tmp_path), "--adapter-dir", str(tmp_path / "adapters"),
         *(["--attn-4bit", "1"] if side == "e4b" else [])])
    for k, v in over.items():
        setattr(a, k, v)
    return a


def run(R, tmp_path, side, alter=None, **over):
    a = args_for(R, tmp_path, side, **over)
    R.run(a, loader(R, side, alter), sampler=False)
    return json.loads(Path(R.T.receipt_path(a)).read_text())


def hook(monkeypatch, tmp_path):
    """A lane's hook that writes down each edge, loaded through tc1_arm.py's own mechanism."""
    import hashlib
    path = tmp_path / "edges_hook.py"
    path.write_text("class H:\n    def __init__(self): self.edges = []\n    def step_edge(self, i): self.edges.append(i)\n    def record(self): return {'edges': self.edges}\n"
                    "def make(): return H()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "edges_hook", raising=False)
    monkeypatch.setenv("TC1_ARM_HOOK", "edges_hook:make")
    monkeypatch.setenv("TC1_ARM_HOOK_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


# -- the two loops ------------------------------------------------------------------------------------------------------------------
def test_both_loops_minimise_the_same_thing_the_same_way(R, tmp_path):
    """The tiny models compute the same function a token at a time, so the same rule on the same rows gives the same numbers, padded or not."""
    ours, theirs = run(R, tmp_path, "e4b"), run(R, tmp_path, "unsloth")
    assert ours["status"] == theirs["status"] == "ok"
    assert ours["matched_init_sha"] == theirs["matched_init_sha"] and ours["trainable_params"] == theirs["trainable_params"]
    assert ours["losses"] == pytest.approx(theirs["losses"], abs=2e-4) and len(ours["losses"]) == STEPS
    assert ours["losses"][-1] < ours["losses"][0]
    for cell in (ours, theirs):
        assert cell["lr_per_step"] == pytest.approx([0, 0.005, 0.01, 0.0075, 0.005, 0.0025])
    assert ours["eval_loss_step0"] == theirs["eval_loss_step0"] and ours["eval_loss_final"] == pytest.approx(theirs["eval_loss_final"], abs=2e-4)


def test_the_receipt_says_what_each_side_ran(R, tmp_path):
    ours, theirs = run(R, tmp_path, "e4b"), run(R, tmp_path, "unsloth")
    assert ours["loop"]["loop"] == "plain" and theirs["loop"]["loop"] == "trainer" and theirs["loop"]["trainer_class"].endswith("SFTTrainer")
    assert ours["trained_tokens_per_step"] == theirs["trained_tokens_per_step"]
    assert all(p > q for p, q in zip(ours["positions_per_step"], theirs["positions_per_step"]))
    assert theirs["packed_forwards_per_step"] == [ACCUM] * STEPS and ours["packed_forwards_per_step"] == [0] * STEPS
    for cell in (ours, theirs):
        assert cell["wrong_batches"] == [] and cell["forwards_per_step"] == [ACCUM] * STEPS and cell["extra_forwards_per_step"] == [0] * STEPS
        assert [sum(s) for s in cell["slots_per_forward"]] == cell["positions_per_step"] and len(cell["step_ms"]) == STEPS
        assert cell["other_optimizer_steps"] == 0 and cell["arm_file"]["name"] == "tc1_trainer_arm.py" and cell["C1_bit_exact"] is True
    assert ours["kernel_calls_per_step"] == [2 * ACCUM] * STEPS and ours["counter_note"] is None and ours["layers_kept_per_forward"] is None
    assert theirs["kernel_calls_per_step"] is None and "compiled block" in theirs["counter_note"] and theirs["layers_kept_per_forward"] == [[0] * ACCUM] * STEPS


def test_nothing_of_ours_is_inside_unsloths_layers(R, tmp_path):
    """No hook below the top of the model, and none of the backend's functions replaced, in any training forward."""
    from importlib import import_module
    names = [(m, f) for m, f, _ in R.T.UNSLOTH_BACKEND_FUNCS]
    before = {n: getattr(import_module(n[0]), n[1]) for n in names}
    seen = []

    def alter(model):
        def look(module, args, kwargs):
            if module.training:
                seen.append(({n: getattr(import_module(n[0]), n[1]) for n in names} == before,
                             [name for name, m in module.named_modules() if name and (m._forward_pre_hooks or m._forward_hooks or m._backward_hooks)]))
        model.register_forward_pre_hook(look, with_kwargs=True)
    run(R, tmp_path, "unsloth", alter)
    assert seen == [(True, [])] * (STEPS * ACCUM)


def test_no_callback_of_ours_and_no_setting_beyond_the_recipe(R, tmp_path):
    """Unsloth switches its decoded-weight cache off when it meets a callback it does not know. So we add none, on either way in."""
    loop = run(R, tmp_path, "unsloth")["loop"]
    assert loop["callbacks"] and all(c.startswith("transformers.") for c in loop["callbacks"])
    assert set(loop["asked"]) == {"per_device_train_batch_size", "gradient_accumulation_steps", "max_steps", "warmup_steps", "learning_rate", "weight_decay",
                                  "lr_scheduler_type", "optim", "seed", "logging_steps", "report_to", "train_sampling_strategy"}
    assert loop["settings"]["train_sampling_strategy"] == "sequential" and loop["settings"]["max_grad_norm"] == R.MAX_GRAD_NORM == 1.0


def test_our_loop_clips_the_norm_and_weights_by_tokens(R, tmp_path, monkeypatch):
    seen = []
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, m, **k: seen.append(m) or real(p, m, **k))
    counts = []

    def alter(model):
        forward = type(model).forward
        monkeypatch.setattr(type(model), "forward", lambda self, *a, **k: counts.append(k.get("num_items_in_batch")) or forward(self, *a, **k))
    cell = run(R, tmp_path, "e4b", alter)
    assert seen == [1.0] * STEPS
    counts = [int(c) for c in counts if c is not None]
    assert counts == [n for n in cell["trained_tokens_per_step"] for _ in range(ACCUM)]


# -- the watch ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", ["e4b", "unsloth"])
def test_every_step_has_two_edges_and_the_last_one_ends_the_run(R, tmp_path, monkeypatch, side):
    hook(monkeypatch, tmp_path)
    cell = run(R, tmp_path, side)
    assert cell["arm_hook"]["record"] == {"edges": list(range(STEPS + 1))} and cell["arm_hook"]["calls"]["step_edge"] == STEPS + 1


@pytest.mark.parametrize("side", ["e4b", "unsloth"])
def test_the_steps_add_up_to_the_loop(R, tmp_path, side):
    """Nothing between the first forward and the last optimizer step falls outside a step."""
    cell = run(R, tmp_path, side)
    inside = sum(cell["step_ms"]) / 1e3
    assert inside <= cell["loop_wall_s"] + 0.05 and cell["first_forward_s"] >= 0


@pytest.mark.parametrize("side", ["e4b", "unsloth"])
def test_the_profiled_steps_are_the_ones_named(R, tmp_path, side):
    cell = run(R, tmp_path, side, profile_steps=2, profile_warm=3)
    assert cell["profile_steps"] == 2 and cell["profile_warm"] == 3 and cell["profile"]
    assert len(cell["step_ms"]) == STEPS and cell["profile"]["profiled_steps"] == 2


def test_a_step_that_was_done_again_reads_as_a_retry(R, tmp_path, monkeypatch):
    """Two more forwards in step 4: they are counted, they are not a wrong row, and their tokens are not counted twice."""
    plain = run(R, tmp_path, "unsloth")
    fired = []

    def once(step):
        if step == 3 and not fired:
            fired.append(1)
            return 2
        return 0
    install_trl(monkeypatch, before_step=once)
    cell = run(R, tmp_path, "unsloth")
    # the stand-in repeats the first micro-batch, so its forwards come before the one that counts
    assert cell["forwards_per_step"] == [2, 2, 2, 4, 2, 2] and cell["extra_forwards_per_step"] == [0, 0, 0, 2, 0, 0]
    assert cell["wrong_batches"] == [] and cell["trained_tokens_per_step"] == plain["trained_tokens_per_step"]
    assert cell["positions_per_step"][3] > plain["positions_per_step"][3]


def test_a_forward_without_gradients_is_not_a_step(R, tmp_path):
    a = args_for(R, tmp_path, "e4b")
    model, _ = loader(R, "e4b")(a)
    watch = R.StepWatch(a, model, R.T.Counters(), None)
    ids = torch.ones(1, 4, dtype=torch.long)
    with watch:
        with torch.no_grad():
            model(input_ids=ids, labels=ids)
        model.eval()
        model(input_ids=ids, labels=ids)
    assert watch.batches == [[]] and watch.t_step is None


def test_a_second_optimizer_is_counted_and_is_not_a_step(R, tmp_path):
    a = args_for(R, tmp_path, "e4b")
    model, _ = loader(R, "e4b")(a)
    w = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    one, two = torch.optim.SGD([w[0]], lr=0.1), torch.optim.SGD([w[1]], lr=0.1)
    ids = torch.ones(1, 4, dtype=torch.long)
    with R.StepWatch(a, model, R.T.Counters(), None) as watch:
        for opt in (one, two, one):
            model(input_ids=ids, labels=ids)
            opt.step()
    assert watch.steps_done == 2 and watch.other_optimizer_steps == 1


# -- the rows -----------------------------------------------------------------------------------------------------------------------
ROWS = [[5, 6, 7], [8, 9], [10, 11, 12, 13], [14, 15]]


def one_step(R, batches):
    return R.read_batches([batches], ROWS, 2, 2)


def padded(R, rows):
    ids, mask, labels = R.T.collate(rows, 0)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels, "packed_seq_lengths": None}


def packed(rows, extra=0):
    b = end_to_end([{"input_ids": r} for r in rows])
    if extra:
        b["input_ids"] = torch.cat([b["input_ids"], torch.zeros(1, extra, dtype=torch.long)], 1)
        b["labels"] = torch.cat([b["labels"], torch.full((1, extra), -100)], 1)
    return dict(b, attention_mask=None)


def test_the_rows_are_checked_in_both_layouts(R):
    a, b = one_step(R, [padded(R, ROWS[:2]), padded(R, ROWS[2:])]), one_step(R, [packed(ROWS[:2]), packed(ROWS[2:])])
    assert a["wrong"] == b["wrong"] == [] and a["trained_tokens"] == b["trained_tokens"] == [2 + 1 + 3 + 1]
    assert a["positions"] == [6 + 8] and b["positions"] == [5 + 6] and a["packed"] == [0] and b["packed"] == [2]


def test_a_padded_out_row_counts_its_positions_and_no_more_tokens(R):
    """Unsloth pads a packed row to a round length while it may still record graphs. The extra positions are work, not training."""
    got = one_step(R, [packed(ROWS[:2], extra=11), packed(ROWS[2:])])
    assert got["wrong"] == [] and got["positions"] == [16 + 6] and got["trained_tokens"] == [7]


@pytest.mark.parametrize("fault", ["order", "missing", "token", "padding_trained", "mask", "extra", "tail_trained"])
def test_a_batch_that_is_not_the_registered_rows_is_named(R, fault):
    first, second = padded(R, ROWS[:2]), padded(R, ROWS[2:])
    if fault == "order":
        first, second = second, first
    elif fault == "token":
        first["input_ids"] = first["input_ids"].clone()
        first["input_ids"][0, 1] = 60
    elif fault == "padding_trained":
        first["labels"] = first["labels"].clone()
        first["labels"][1, 2] = 0
    elif fault == "mask":
        first["attention_mask"] = torch.ones_like(first["attention_mask"])
    elif fault == "tail_trained":
        first = packed(ROWS[:2], extra=2)
        first["labels"][0, -1] = 3
    batches = [first] if fault == "missing" else [first, second] + ([padded(R, [ROWS[0], ROWS[3]])] if fault == "extra" else [])
    assert one_step(R, batches)["wrong"]


def test_a_shuffled_trainer_is_caught_in_the_receipt(R, tmp_path, monkeypatch):
    real = R.trainer_settings
    monkeypatch.setattr(R, "trainer_settings", lambda a, out: dict(real(a, out), train_sampling_strategy="random"))
    cell = run(R, tmp_path, "unsloth")
    assert cell["n_wrong_batches"] >= STEPS


# -- Unsloth's own record -----------------------------------------------------------------------------------------------------------
def features(monkeypatch, phase="off", why="bound by the GPU"):
    cache = types.ModuleType("unsloth.kernels.dequant_cache")
    cache.STATS, cache.cached_count = {"hits": 40, "misses": 8, "user_callbacks_off": 0, "note": "x"}, lambda: 3
    graphs = types.ModuleType("unsloth.models._block_compile")
    graphs._CUDAGRAPH_STATE = {"auto": {"phase": phase, "why": why, "decision": "eager", "detail": None}, "off": None}
    graphs._CUDAGRAPH_MODE, graphs._GRAPH_COSTS, graphs.BUCKET_STATS = "auto", {"graphs": 2, "seconds": 0.5}, {"batches": 4}
    optimizer = types.ModuleType("unsloth.bnb_shim.bitsandbytes.optim.optimizer")          # its own Adam; bitsandbytes' module of the same tail has no such counts
    optimizer.CLIP_DEFERRED, optimizer.CLIP_FOLDED = [6], [5]
    monkeypatch.setitem(sys.modules, "unsloth.bnb_shim.bitsandbytes.optim.optimizer", optimizer)
    monkeypatch.setitem(sys.modules, "unsloth.kernels.dequant_cache", cache)
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", graphs)


def test_the_receipt_carries_unsloths_own_record_of_its_features(R, tmp_path, monkeypatch):
    features(monkeypatch)

    def planner(model):
        model._unsloth_auto_skip = types.SimpleNamespace(retries=True)
        calls = []

        def plan(module, args):                             # as the planner does it: a new choice before a forward, in force from then on
            if module.training:
                calls.append(1)
                if len(calls) == 2:
                    module.model.layers[1].__dict__["_unsloth_skip_checkpoint"] = True
        model.register_forward_pre_hook(plan)
    cell = run(R, tmp_path, "unsloth", planner)
    assert cell["layers_kept_per_forward"] == [[0, 1]] + [[1, 1]] * (STEPS - 1)
    state = cell["unsloth_state"]
    assert state["weight_cache"] == {"hits": 40, "misses": 8, "user_callbacks_off": 0, "held_now": 3} and state["layers_retry_rule"] is True
    assert state["block_graphs"]["phase"] == "off" and state["block_graphs"]["why"] == "bound by the GPU" and state["block_graphs"]["graphs_recorded"] == 2
    assert state["steps"] == [{"cache_hits": 40, "cache_misses": 8, "cache_held": 3, "cache_foreign_off": 0, "graphs": "off", "foreign_step_hooks": []}] * STEPS
    assert state["clip_folding"] == {"deferred": 6, "folded": 5} and state["packed_rows"] is None


def test_unsloths_own_verdict_on_rows_end_to_end_is_read_from_the_model_it_tried(R):
    """Its check leaves the verdict on the model inside the adapters, not on the wrapper that the trainer was given."""
    base, wrapper = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    wrapper.get_base_model = lambda: base
    assert R.UnslothState(wrapper).packed_rows() is None
    base._unsloth_packed_rows_verdict = "mixes"
    assert R.UnslothState(wrapper).packed_rows() == "mixes" == R.UnslothState(base).packed_rows()


# -- the adapters' precision, and the values they start from ------------------------------------------------------------------------
def rounding_module(monkeypatch, seed=3407, cover=None):
    """A stand-in for Unsloth's own step: at the point where its trainer builds the schedule, the fp32 adapters become bf16 and the optimizer
    is marked, as its source does it. ``cover``: how many of them the rounding covers, all of them when None."""
    mod = types.ModuleType("unsloth.optimizers.bf16_stochastic_rounding")
    mod.bf16_stochastic_rounding_enabled = lambda: True
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.bf16_stochastic_rounding", mod)
    trainer = sys.modules["trl"].SFTTrainer
    before = trainer.create_scheduler

    def create_scheduler(self, num_training_steps, optimizer=None):
        optimizer = inner = optimizer or self.optimizer
        while hasattr(getattr(inner, "optimizer", None), "param_groups"):
            inner = inner.optimizer
        params = [p for g in inner.param_groups for p in g["params"]]
        for p in params:
            p.data = p.data.to(torch.bfloat16)
        inner._unsloth_sr_index = {id(p): i for i, p in enumerate(params[:cover])}

        def update_step(self, *args):
            pass
        update_step._unsloth_sr_bnb = True
        inner.update_step = types.MethodType(update_step, inner)
        inner.__dict__["_unsloth_sr_seed_for"] = lambda p, step: seed + step
        inner.__dict__["_unsloth_sr_multi_tensor_steps"] = 4
        return before(self, num_training_steps, optimizer)
    monkeypatch.setattr(trainer, "create_scheduler", create_scheduler)


def in_type(dtype, only=""):
    """The adapters as a loader leaves them, before anything trains."""
    def alter(model):
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(dtype if only in name else torch.float32)
    return alter


def kinds(rec):
    return {k: v for k, v in rec.items() if k != "rounding"}


def test_the_types_are_read_before_the_first_step_and_after_the_last_and_not_at_the_load(R, tmp_path, monkeypatch):
    """Unsloth's trainer changes its adapters after the load, so what the load left says nothing about what was trained."""
    rounding_module(monkeypatch)
    cell = run(R, tmp_path, "unsloth", in_type(torch.float32), adapter_dtype="native")
    n = cell["trainable_tensors"]
    assert cell["adapter_dtypes_after"] == {"torch.float32": n}
    first, last = (cell["adapter_precision"][k] for k in ("before_step_1", "after_the_last_step"))
    assert kinds(first) == kinds(last) and {t for v in kinds(first).values() for t in v} == {"torch.bfloat16"} and sum(sum(v.values()) for v in kinds(first).values()) == n
    assert "experts" in first and "attention" in first
    x = dict(last["rounding"])
    assert x.pop("optimizer_class").endswith(".AdamW")
    assert x == {"enabled": True, "in_the_update": True, "bf16_weights": n, "bf16_weights_covered": n, "seed": 3407, "by_itself": False, "counts": {"_unsloth_sr_multi_tensor_steps": 4}}


def test_a_rounding_that_covers_only_some_weights_is_counted_as_it_is(R, tmp_path, monkeypatch):
    rounding_module(monkeypatch, cover=2)
    x = run(R, tmp_path, "unsloth", in_type(torch.float32), adapter_dtype="native")["adapter_precision"]["after_the_last_step"]["rounding"]
    assert x["bf16_weights_covered"] == 2 < x["bf16_weights"]


def test_an_optimizer_that_rounds_by_itself_is_named(R, monkeypatch):
    rounding_module(monkeypatch)
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))])
    state = R.UnslothState(torch.nn.Linear(1, 1), trainer=types.SimpleNamespace(optimizer=optimizer))
    assert (state.rounding()["bf16_weights"], state.rounding()["bf16_weights_covered"], state.rounding()["by_itself"]) == (1, 0, False)
    optimizer._unsloth_rounds_bf16 = True
    assert state.rounding()["by_itself"] is True


def test_each_side_keeps_the_types_it_was_loaded_with_unless_its_own_code_changes_them(R, tmp_path):
    half = in_type(torch.bfloat16, "experts")              # e4b's own default: the experts in bf16, attention in fp32
    ours, theirs = run(R, tmp_path, "e4b", half, adapter_dtype="native"), run(R, tmp_path, "unsloth", in_type(torch.float32), adapter_dtype="native")
    for rec in ours["adapter_precision"].values():
        assert set(rec["experts"]) == {"torch.bfloat16"} and set(rec["attention"]) == {"torch.float32"} and rec["rounding"] is None
    for rec in theirs["adapter_precision"].values():
        assert set(rec["experts"]) == set(rec["attention"]) == {"torch.float32"} and rec["rounding"] is None       # its module is not there: unread, not off
    assert ours["matched_init_sha"] != theirs["matched_init_sha"] and ours["start_sha_as_bf16"] == theirs["start_sha_as_bf16"]
    assert run(R, tmp_path, "e4b", half, adapter_dtype="native", lora_init="matched:3408")["start_sha_as_bf16"] != ours["start_sha_as_bf16"]


def torch_has():
    m = torch.backends.cuda.matmul
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(), "cuda_fp32_precision": m.fp32_precision, "cuda_allow_tf32": m.allow_tf32}


@pytest.mark.parametrize("side", ["e4b", "unsloth"])
def test_torchs_settings_for_products_are_read_at_both_ends_and_left_alone(R, tmp_path, side):
    """A library that changes them while it trains shows in the second reading."""
    start = torch_has()

    def alter(model):
        model.register_forward_pre_hook(lambda module, args: torch.set_float32_matmul_precision("medium") if module.training else None)
    try:
        assert run(R, tmp_path, side)["matmul_settings"] == {"before_step_1": start, "after_the_last_step": start} and torch_has() == start
        seen = run(R, tmp_path, side, alter)["matmul_settings"]
        assert seen == {"before_step_1": start, "after_the_last_step": torch_has()} and seen["after_the_last_step"]["float32_matmul_precision"] == "medium"
    finally:
        torch.set_float32_matmul_precision(start["float32_matmul_precision"])
        torch.backends.cuda.matmul.fp32_precision = start["cuda_fp32_precision"]


@pytest.mark.parametrize("card", ["ieee", "none"])
def test_a_setting_that_torch_will_not_read_says_so_and_stops_nothing(R, monkeypatch, card):
    before = torch.backends.cuda.matmul.fp32_precision                                              # another test of this process may have set it
    try:
        torch.backends.cuda.matmul.fp32_precision = card
        has = torch_has()

        def refuses():
            raise RuntimeError("mixed")
        monkeypatch.setattr(torch, "get_float32_matmul_precision", refuses)
        assert has["cuda_fp32_precision"] == card and R.matmul_settings() == {**has, "float32_matmul_precision": "unread: RuntimeError"}
    finally:
        torch.backends.cuda.matmul.fp32_precision = before


def test_the_autocast_of_each_loop_is_in_the_receipt(R, tmp_path, monkeypatch):
    """Ours is our own option. Unsloth's trainer decides for itself, so its is what accelerate runs its forwards under."""
    accelerate = pytest.importorskip("accelerate")
    assert run(R, tmp_path, "e4b")["loop"]["mixed_precision"] == "no" == run(R, tmp_path, "unsloth")["loop"]["mixed_precision"]
    assert run(R, tmp_path, "e4b", autocast=1)["loop"]["mixed_precision"] == "bf16"
    monkeypatch.setattr(accelerate.Accelerator, "mixed_precision", property(lambda self: "bf16"))
    assert run(R, tmp_path, "unsloth")["loop"]["mixed_precision"] == "bf16"


def test_reading_the_types_falls_into_no_step(R, tmp_path, monkeypatch):
    seen, real = [], R.adapter_types
    monkeypatch.setattr(R, "adapter_types", lambda model: (seen.append(1), __import__("time").sleep(0.4), real(model))[2])
    cell = run(R, tmp_path, "e4b")
    assert len(seen) == 2 and max(cell["step_ms"]) < 400


def test_a_count_that_never_moved_is_zero_and_a_missing_cache_is_unread(R, monkeypatch):
    """Unsloth's counters have no entry before their first event. A cache that has served nothing yet must not read as no cache."""
    features(monkeypatch)
    state = R.UnslothState(torch.nn.Linear(1, 1))
    sys.modules["unsloth.kernels.dequant_cache"].STATS = {"safe_points": 2}
    assert [state.at_edge()[k] for k in ("cache_hits", "cache_misses", "cache_foreign_off")] == [0, 0, 0]
    monkeypatch.delitem(sys.modules, "unsloth.kernels.dequant_cache")
    assert [state.at_edge()[k] for k in ("cache_hits", "cache_misses", "cache_foreign_off")] == [None] * 3


# -- what our own arm must not switch off in Unsloth --------------------------------------------------------------------------------
def test_our_optimizer_hook_carries_unsloths_mark_and_any_other_is_named(R, tmp_path, monkeypatch):
    """Unsloth folds the gradient clip into its optimizer step only when every optimizer hook is its own or marked as harmless."""
    from torch.optim.optimizer import _global_optimizer_post_hooks as hooks, register_optimizer_step_post_hook, register_optimizer_step_pre_hook
    seen = []

    def look(step):
        seen.extend(h for h in hooks.values() if getattr(h, "_unsloth_step_observer", False) is not True)
        return 0
    install_trl(monkeypatch, before_step=look)
    cell = run(R, tmp_path, "unsloth")
    assert seen == [] and [s["foreign_step_hooks"] for s in cell["unsloth_state"]["steps"]] == [[]] * STEPS and not hooks

    def stranger(optimizer, args, kwargs):
        pass
    stranger.__module__ = "tc1_elsewhere"
    handles = [register_optimizer_step_post_hook(stranger), register_optimizer_step_pre_hook(stranger)]
    theirs = lambda *a: None                                # noqa: E731
    theirs.__module__ = "unsloth.trainer"
    handles.append(register_optimizer_step_post_hook(theirs))
    try:
        cell = run(R, tmp_path, "unsloth")
    finally:
        for h in handles:
            h.remove()
    assert all(len(s["foreign_step_hooks"]) == 2 and all(n.startswith("tc1_elsewhere.") for n in s["foreign_step_hooks"]) for s in cell["unsloth_state"]["steps"])


def test_the_peak_of_our_own_checks_is_gone_before_unsloth_plans_from_it(R, tmp_path, monkeypatch):
    """Unsloth sizes the layers it keeps from the highest peak so far. It must find the load's peak, not that of our evaluation and hashes."""
    order, real = [], R.T.eval_loss
    monkeypatch.setattr(R.T, "eval_loss", lambda *a, **k: (order.append("eval"), real(*a, **k))[1])
    monkeypatch.setattr(R, "restore_peak", lambda n: order.append("restore"))
    install_trl(monkeypatch, before_step=lambda step: order.append("train") or 0)
    run(R, tmp_path, "unsloth")
    assert order[:3] == ["eval", "restore", "train"] and order.count("restore") == 1


def test_the_peak_is_set_back_to_what_the_load_left(R, monkeypatch):
    calls, now = [], {"peak": 900, "held": 400}
    monkeypatch.setattr(R.T, "DEV", "cuda")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: now["peak"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: now["held"])
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: (calls.append("reset"), now.update(peak=now["held"])))

    def empty(n, dtype=None, device=None):
        calls.append((n, dtype, device))
        now["peak"] = max(now["peak"], now["held"] + n)
        return object()
    monkeypatch.setattr(R.torch, "empty", empty)
    assert R.restore_peak(650) == {"after_load": 650, "with_our_checks": 900, "restored": 650}
    assert calls == ["reset", (250, torch.uint8, "cuda")]
    now.update(peak=900)
    assert R.restore_peak(300)["restored"] == 400 and calls[2:] == ["reset"]                    # nothing to raise when the load left less than is held now


def test_unsloth_is_loaded_with_its_own_checkpointing(R, tmp_path, monkeypatch):
    """Kept layers exist only under ``use_gradient_checkpointing="unsloth"``: the box asks for it, and the loader passes it on."""
    asked = []

    class Stop(Exception):
        pass

    class Fast:
        @staticmethod
        def from_pretrained(*a, **k):
            return torch.nn.Linear(1, 1), None

        @staticmethod
        def get_peft_model(model, **k):
            asked.append(k["use_gradient_checkpointing"])
            raise Stop
    stub = types.ModuleType("unsloth")
    stub.FastLanguageModel = stub.FastModel = Fast
    monkeypatch.setitem(sys.modules, "unsloth", stub)
    monkeypatch.setattr(R.T, "snapshot_dir_for", lambda model, revision: str(tmp_path))
    for mode, want in (("unsloth", "unsloth"), ("hf", True)):
        with pytest.raises(Stop):
            R.T.load_unsloth(args_for(R, tmp_path, "unsloth", grad_ckpt=mode))
        assert asked.pop() == want
    assert R.T.build_parser().get_default("grad_ckpt") == "unsloth"
    family = (TC1 / "tc1_run.sh").read_text().split("tc1_pos85_family(){")[1].split("\n  export ")[0]
    assert 'U="--grad-ckpt unsloth ' in family


def test_the_receipt_names_the_commit_each_package_was_installed_from(R, monkeypatch):
    import importlib.metadata as md
    origin = {"unsloth": json.dumps({"url": "u", "vcs_info": {"vcs": "git", "commit_id": "ab" * 20}}), "unsloth_zoo": None, "experts4bit-qlora": "not json"}

    def distribution(name):
        if name not in origin:
            raise md.PackageNotFoundError(name)
        return types.SimpleNamespace(read_text=lambda file: origin[name] if file == "direct_url.json" else None)
    monkeypatch.setattr(md, "distribution", distribution)
    assert {p: R.installed_commit(p) for p in R.GIT_PACKAGES} == {"experts4bit-qlora": None, "grouped-nf4-gemm": None, "unsloth": "ab" * 20, "unsloth_zoo": None}


def test_kept_layers_are_not_guessed(R):
    """Without exactly one list of the model's depth there is no reading, rather than a zero."""
    two = torch.nn.ModuleDict({"a": torch.nn.ModuleList([torch.nn.Identity()] * 2), "b": torch.nn.ModuleList([torch.nn.Identity()] * 2)})
    assert R.UnslothState(two, 2).layers_kept() is None and R.UnslothState(two, 3).layers_kept() is None
    assert R.UnslothState(torch.nn.ModuleDict({"a": two["a"]}), 2).layers_kept() == 0


def test_a_release_without_those_features_reads_none(R, tmp_path):
    state = run(R, tmp_path, "unsloth")["unsloth_state"]
    assert state["weight_cache"] is None and state["block_graphs"] is None and state["layers_retry_rule"] is None and state["clip_folding"] is None
    assert run(R, tmp_path, "e4b")["unsloth_state"] is None


# -- what goes wrong ----------------------------------------------------------------------------------------------------------------
def fails_with(R, tmp_path, message):
    calls = []

    def alter(model):
        def stop(module, args, kwargs):
            if module.training:
                calls.append(1)
                if len(calls) == 2 * ACCUM + 1:
                    raise RuntimeError(message)
        model.model.layers[0].register_forward_pre_hook(stop, with_kwargs=True)
    a = args_for(R, tmp_path, "e4b")
    with pytest.raises(SystemExit) as e:
        R.run(a, loader(R, "e4b", alter), sampler=False)
    return e.value.code, json.loads(Path(R.T.receipt_path(a)).read_text())


def test_out_of_memory_and_any_other_error_write_their_own_rows(R, tmp_path):
    code, cell = fails_with(R, tmp_path, "CUDA out of memory. Tried to allocate 1 GiB")
    assert code == 5 and cell["status"] == "oom" and cell["steps_done"] == 2 and cell["arm_file"]["name"] == "tc1_trainer_arm.py"
    code, cell = fails_with(R, tmp_path, "something else")
    assert code == 3 and cell["status"] == "refused" and "something else" in cell["reason"]


def test_a_frozen_weight_that_moves_fails_the_arm(R, tmp_path):
    def alter(model):
        stack, done = model.model.layers[0].mlp.experts.base, []

        def corrupt(module, args, kwargs):
            if module.training and not done:
                done.append(1)
                with torch.no_grad():
                    stack.gate_up_proj.data.view(-1)[0] ^= 1
        model.model.layers[1].register_forward_pre_hook(corrupt, with_kwargs=True)
    a = args_for(R, tmp_path, "e4b")
    with pytest.raises(SystemExit) as e:
        R.run(a, loader(R, "e4b", alter), sampler=False)
    cell = json.loads(Path(R.T.receipt_path(a)).read_text())
    assert e.value.code == 4 and cell["status"] == "c1_failed" and cell["C1_experts_changed"] == 1 and cell["C1_bit_exact"] is False


def test_rows_that_are_not_the_registered_ones_never_load_a_model(R, tmp_path):
    a = args_for(R, tmp_path, "e4b", tokens_sha="f" * 64)
    with pytest.raises(SystemExit) as e:
        R.run(a, lambda _: pytest.fail("loaded"), sampler=False)
    assert e.value.code == 13


# -- the command line ---------------------------------------------------------------------------------------------------------------
def command(R, tmp_path, *more, side="unsloth", arm="unsloth"):
    return ["--framework", side, "--arm", arm, "--prereg", "p.md", "--out", str(tmp_path), "--adapter-dir", str(tmp_path / "adapters"), *more]


@pytest.mark.parametrize("option", [("--layer-major", "1"), ("--unsloth-double-quant", "default"), ("--mem-census", "1"), ("--vram-cap-gib", "24"),
                                    ("--frozen-4bit", "1"), ("--offload", "1"), ("--order-seed", "1")])
def test_an_option_this_file_does_not_act_on_is_refused(R, tmp_path, option):
    with pytest.raises(SystemExit) as e:
        R.main(command(R, tmp_path, *option))
    assert e.value.code == 3 and option[0][2:].replace("-", "_") in json.loads(next(tmp_path.glob("*.json")).read_text())["reason"]


def test_the_options_of_the_box_script_are_all_acted_on(R, tmp_path, monkeypatch):
    """The runner's fixed options and this lane's own get as far as the card."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    box = ("--steps 60 --seq 512 --micro-batch 2 --accum 4 --autocast 1 --lr 2e-4 --r 16 --alpha 16 --seed 3407 --offload 0 --optim adamw_8bit --weight-decay 0.001 "
           "--lr-schedule linear --warmup-steps 5 --tokens t.json --tokens-sha x --eval-every 20 --eval-n 48 --unsloth-loader FastLanguageModel --expect-trainable 5 "
           "--grad-ckpt unsloth --unsloth-moe-backend grouped_mm --adapter-dtype native --lora-init matched:3407 --profile-steps 3 --profile-warm 22").split()
    with pytest.raises(SystemExit) as e:
        R.main(command(R, tmp_path, *box))
    assert e.value.code == 10 and json.loads(next(tmp_path.glob("*.json")).read_text())["reason"] == "no CUDA device"


@pytest.mark.parametrize("side, arm", [("e4b", "reference"), ("unsloth", "fused"), ("hf", "hf")])
def test_only_the_two_arms_run_here(R, tmp_path, side, arm):
    with pytest.raises(SystemExit) as e:
        R.main(command(R, tmp_path, side=side, arm=arm))
    assert e.value.code == 2


def test_the_shared_arm_file_is_not_touched():
    """tc1_arm.py is pinned by another lane's kit, so this lane adds a file beside it."""
    text = (TC1 / "tc1_trainer_arm.py").read_text()
    assert "import tc1_arm as T" in text and "T.run_arm" not in text and os.path.exists(TC1 / "tc1_arm.py")

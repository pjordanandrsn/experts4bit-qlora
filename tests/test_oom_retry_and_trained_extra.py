# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Two things the CLI trainer lost without saying so: its place in the data after an out-of-memory retry, and every trained
weight that is not a LoRA tensor.

CPU only. The trainer tests run the shipped ``train.main()`` on a stand-in model that records the rows of each training
forward and raises ``torch.cuda.OutOfMemoryError`` where told; under ``LAYER_MAJOR=1`` a stand-in step runs the micro-batches'
forwards and then one backward, as ``layer_major_step`` does. What a real card holds after a real failure is not tested here.
"""
import os
import random
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cuda_card import Card, put_under  # noqa: E402

import experts4bit_qlora.train as train  # noqa: E402
from experts4bit_qlora.trained_extra import EXTRA_KEY, extra_path, load_extra, read_adapter, save_adapter_files  # noqa: E402

STEPS, ACCUM = 10, 4
_ACCELERATOR = getattr(torch, "AcceleratorError", None)              # from PyTorch 2.8 on
CUDAS_OWN = "CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported at some other API call"
_OVER = {}


def _rows(n, seed=0, longest=120):
    """Encoded examples whose ids are their own 1-based index."""
    r = random.Random(seed)
    lengths = [r.randint(1, longest) for _ in range(n)]
    return [{"input_ids": [i] * k, "labels": [i] * k} for i, k in enumerate(lengths, start=1)]


def _ids(batch):
    return [int(x) for x in batch[0][:, 0]]


def _reference_batches(data, budget, bucket=64):
    """The generator the trainer shipped through 0.60.0, as row ids."""
    buf, rows, width, it = [], [], 0, iter(data)
    while True:
        if not buf:
            for _ in range(bucket):
                try:
                    buf.append(next(it))
                except StopIteration:
                    break
            if not buf:
                break
            buf.sort(key=lambda r: len(r["input_ids"]))
        r = buf.pop(0)
        w = max(width, len(r["input_ids"]))
        if rows and (len(rows) + 1) * w > budget:
            yield [x["input_ids"][0] for x in rows]
            rows, width = [], 0
            w = len(r["input_ids"])
        rows.append(r)
        width = w
    if rows:
        yield [x["input_ids"][0] for x in rows]


# ------------------------------------------------------------------------------------------------------------- the stream

@pytest.mark.parametrize("budget", [1, 100, 256, 2048, 10**6])
@pytest.mark.parametrize("n", [1, 63, 64, 65, 300])
def test_without_a_retry_the_batches_are_the_ones_it_always_made(n, budget):
    data = _rows(n, seed=n)
    want = list(_reference_batches(data, budget))
    assert [_ids(b) for b in train._token_budget_batches(data, budget, 0, "cpu")] == want
    stream = train._BatchStream(data, budget, 0, "cpu")
    assert [_ids(stream.next()) for _ in range(2 * len(want))] == want * 2          # and pass after pass


def test_a_budget_of_zero_is_one_row_per_forward_in_the_datas_order():
    data = _rows(5)
    stream = train._BatchStream(data, 0, 0, "cpu")
    got = [stream.next() for _ in range(7)]
    assert [_ids(b) for b in got] == [[1], [2], [3], [4], [5], [1], [2]]
    for (ids, lbl, att), row in zip(got, data):
        assert ids.tolist() == [row["input_ids"]] and lbl.tolist() == [row["labels"]]
        assert att.dtype == torch.long and bool((att == 1).all()) and att.shape == ids.shape


def test_no_rows_is_an_error_not_an_endless_loop():
    with pytest.raises(ValueError, match="no training rows"):
        train._BatchStream([], 256, 0, "cpu").next()


def test_rows_survive_running_out_of_memory_while_the_batch_is_built(monkeypatch):
    stream = train._BatchStream(_rows(100), 1024, 0, "cpu")
    want = [i for b in _reference_batches(_rows(100), 1024) for i in b]
    real = train._pad_batch
    monkeypatch.setattr(train, "_pad_batch", lambda *a: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("x")))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        stream.next()
    monkeypatch.setattr(train, "_pad_batch", real)
    stream.rewind(512)
    got = []
    while len(got) < 100:
        got += _ids(stream.next())
    assert got == want


def test_a_rewind_across_the_end_of_a_pass_never_mixes_two_passes():
    data = _rows(10, longest=8)
    stream = train._BatchStream(data, 256, 0, "cpu")
    order = [i for b in _reference_batches(data, 256) for i in b]
    first = [_ids(stream.next()) for _ in range(3)]
    for budget in (128, 128, 10**6):                                                # rewound again and again, wider too
        stream.rewind(budget)
        got = []
        while sum(map(len, got)) < 40:
            got.append(_ids(stream.next()))
        assert sum(got, []) == order * 4 and all(len(set(b)) == len(b) for b in got)
    assert sum(first, []) == order * 3


# ------------------------------------------------------------------------------------------------------------ the trainer

class _Backward(torch.autograd.Function):
    """The identity, whose backward runs out of memory."""

    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        raise _Model.error()


class _Model(torch.nn.Module):
    """A LoRA pair, a router and a frozen weight. The loss is linear in each, so a step's gradient names its rows."""

    error = staticmethod(lambda: torch.cuda.OutOfMemoryError("stand-in"))   # a new one each time: its traceback holds the step

    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.ones(1))
        self.lora_B = torch.nn.Parameter(torch.zeros(1))
        self.gate = torch.nn.Linear(2, 3, bias=False)
        self.base = torch.nn.Linear(2, 2, bias=False)
        self.config = SimpleNamespace(use_cache=False)
        self.fail_at, self.forwards, self.step_rows, self.backward_fails, self.held = set(), 0, [], False, []

    def gradient_checkpointing_enable(self, **kw):
        pass

    gradient_checkpointing_disable = enable_input_require_grads = gradient_checkpointing_enable

    def forward(self, input_ids, labels=None, attention_mask=None):
        if self.training:
            self.forwards += 1
            self.held += [weakref.ref(t) for t in (input_ids, labels, attention_mask) if t is not None]
            if self.forwards in self.fail_at and not self.backward_fails:
                raise self.error()
            self.step_rows.append(([int(x) for x in input_ids[:, 0]], None if attention_mask is None else int(attention_mask.sum())))
        x = input_ids[:, 0].float().mean()
        loss = x * (self.lora_A.sum() + self.lora_B.sum()) + self.gate.weight.sum() + self.base.weight.sum()
        if self.training:
            loss = _Backward.apply(loss) if self.forwards in self.fail_at else loss
            self.held.append(weakref.ref(loss))
        return SimpleNamespace(loss=loss)


def _run(monkeypatch, *args, **kwargs):
    with monkeypatch.context() as mine:                 # so that a second run does not wrap the first one's stand-ins
        return _run_once(mine, *args, **kwargs)


def _run_once(monkeypatch, tmp_path, data, fail_at=(), layer_major=False, router=False, budget=1024, backward=False):
    """The shipped main() on the stand-in; what each optimizer step was made of."""
    import transformers

    from experts4bit_qlora.engines import layer_major as lm
    torch.manual_seed(0)
    model, lines, steps = _Model(), [], []
    model.fail_at, model.backward_fails, alive, sizes = set(fail_at), backward, [], []
    model.emptied = alive                                            # one entry for each time the cache was emptied
    for k, v in dict(DEVICE="cpu", STEPS=STEPS, GRAD_ACCUM=ACCUM, EVAL_EVERY=5, TOKEN_BUDGET=budget, DO_GEN=False,
                     TRAIN_EXPERTS=False, TRAIN_ATTENTION=True, TRAIN_ATTN_4BIT=False, TRAIN_ROUTER=router, FAST_TRAIN=False,
                     _FAST_TRAIN_ENV="0", LAYER_MAJOR=layer_major, OFFLOAD_EXPERTS=layer_major, ABSMAX_DQ=False,
                     ABSMAX_DQ_REQUIRED=False, OUT=str(tmp_path / "out"), log=lines.append,
                     time=SimpleNamespace(time=lambda: 0.0),        # tokens per second is then the token count itself
                     load_moe_4bit_streaming=lambda *a, **kw: (model, None), add_attention_lora=lambda *a: 1,
                     trainable_lora_param_ids=lambda m: (set(), {id(m.lora_A), id(m.lora_B)}),
                     router_param_ids=lambda m: {id(m.gate.weight)},
                     encode_alpaca=lambda tok, split: data if split.startswith("train[:") else data[:3]).items():
        monkeypatch.setattr(train, k, v)
    for k, v in _OVER.items():
        monkeypatch.setattr(train, k, v)
    monkeypatch.setattr("experts4bit_qlora.lora.ROUTER_AMBIGUOUS", [])       # the faked router_param_ids clears it no longer
    monkeypatch.setattr(train.sys, "argv", ["train"])
    monkeypatch.setenv("E4B_CHUNKED_LM_LOSS", "0")
    for k in ("TRAIN_ARENA", "TR1_PROFILE_OUT", "E4B_TRAIN_DETERMINISTIC"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: SimpleNamespace(pad_token_id=0))

    class Allocator(Card):
        def empty(self):
            alive.append(sum(r() is not None for r in model.held))
    put_under(monkeypatch, Allocator())
    pad = train._pad_batch
    monkeypatch.setattr(train, "_pad_batch", lambda rows, *a: (sizes.append(
        (sum(x.startswith("rewind") for x in lines), len(rows), max(len(r["input_ids"]) for r in rows))), pad(rows, *a))[1])

    def step_all(m, batches, weights):
        losses = [m(**b).loss for b in batches]
        sum(w * x for w, x in zip(weights, losses)).backward()
        return [x.detach() for x in losses]

    monkeypatch.setattr(lm, "layer_major_step", step_all)
    clip, lr, adamw = torch.nn.utils.clip_grad_norm_, [], torch.optim.AdamW
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: (lr.append(adamw(*a, **kw)), lr[0])[1])

    def update(params, norm):
        steps.append((model.step_rows[-ACCUM:], float(model.lora_A.grad), lr[0].param_groups[0]["lr"]))
        return clip(params, norm)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", update)
    real = train._BatchStream.rewind
    monkeypatch.setattr(train._BatchStream, "rewind", lambda self, b: (lines.append(f"rewind {b}"), real(self, b))[1])
    train.main()
    return SimpleNamespace(model=model, steps=[s[:2] for s in steps], lrs=[s[2] for s in steps], lines=lines, alive=alive,
                           sizes=sizes, out=tmp_path / "out", rows=[i for mbs, _, _ in steps for ids, _n in mbs for i in ids])


@pytest.mark.parametrize("layer_major", [False, True], ids=["standard", "layer-major"])
@pytest.mark.parametrize("n", [400, 90], ids=["one-pass", "several-passes"])
@pytest.mark.parametrize("fail_at", [(1,), (15,), (15, 17), (16, 40)],
                         ids=["first-step", "mid-accumulation", "retry-fails-too", "two-steps"])
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_a_retry_neither_repeats_nor_skips_a_row(monkeypatch, tmp_path, fail_at, n, layer_major, backward):
    data = _rows(n)
    got = _run(monkeypatch, tmp_path, data, fail_at, layer_major, backward=backward)
    one_pass = [i for b in _reference_batches(data, 1024) for i in b]
    assert got.rows == (one_pass * 9)[:len(got.rows)]                               # the uninterrupted order, from its start
    assert len(got.steps) == STEPS and sum("[oom]" in x for x in got.lines) == len(fail_at)
    length = {r["input_ids"][0]: len(r["input_ids"]) for r in data}
    tokens = sum(length[i] for i in got.rows)
    assert tokens == sum(k for mbs, _ in got.steps for _, k in mbs)
    last = next(x for x in got.lines if f"step {STEPS}/{STEPS}" in x)
    assert int(last.split("(")[1].split(", ")[1].split()[0]) == round(tokens / 1e-9)   # the failed steps' tokens are not counted
    assert got.alive == [0] * len(fail_at)                                          # no loss or input of the failed step is held
    assert all(k * w <= 1024 >> tries or k == 1 for tries, k, w in got.sizes)       # each retry runs at half the budget
    assert any(k * w > 512 for tries, k, w in got.sizes if tries == 0)
    clean = _run(monkeypatch, tmp_path / "clean", data)
    assert got.lrs == clean.lrs                                                     # a failed attempt moves no schedule
    for mbs, grad in got.steps:                                                     # and no failed forward left a gradient
        assert grad == pytest.approx(sum(sum(ids) / len(ids) for ids, _ in mbs) / ACCUM, rel=1e-5)


@pytest.mark.parametrize("layer_major", [False, True], ids=["standard", "layer-major"])
def test_without_the_padding_mask_the_rows_and_the_token_count_stay(monkeypatch, tmp_path, layer_major):
    """E4B_TRAIN_PAD_MASK=0 reaches every training forward, a retried step's too, and changes neither the rows nor what is counted."""
    monkeypatch.delenv(train.PAD_MASK_ENV, raising=False)
    length = {r["input_ids"][0]: len(r["input_ids"]) for r in _rows(90)}
    told = lambda r: int(next(x for x in r.lines if f"step {STEPS}/{STEPS}" in x).split("(")[1].split(", ")[1].split()[0])  # noqa: E731
    a = _run(monkeypatch, tmp_path / "a", _rows(90), (15,), layer_major)
    monkeypatch.setenv(train.PAD_MASK_ENV, "0")
    b = _run(monkeypatch, tmp_path / "b", _rows(90), (15,), layer_major)
    assert all(k is not None for _, k in a.model.step_rows) and all(k is None for _, k in b.model.step_rows)
    assert a.rows == b.rows and b.alive == [0]
    assert told(a) == told(b) == round(sum(length[i] for i in b.rows) / 1e-9)       # the padding is never counted


def test_out_of_memory_at_the_smallest_budget_is_still_an_error(monkeypatch, tmp_path):
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _run(monkeypatch, tmp_path, _rows(90), (3, 4), budget=512)


@pytest.mark.skipif(_ACCELERATOR is None, reason="this PyTorch has no AcceleratorError")
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("layer_major", [True, False], ids=["layer-major", "one by one"])       # one by one, the failed step already has gradients
def test_cudas_own_out_of_memory_error_is_retried_like_pytorchs(monkeypatch, tmp_path, layer_major, backward):
    from experts4bit_qlora.engines import offload
    data, released = _rows(90), []
    monkeypatch.setattr(offload, "release_staged_experts", lambda model: released.append(
        (model, len(model.emptied), sum(p.grad is not None for p in model.parameters()))))
    want = _run(monkeypatch, tmp_path / "1", data, (15,), layer_major, backward=backward)
    monkeypatch.setattr(_Model, "error", staticmethod(lambda: _ACCELERATOR(CUDAS_OWN)))
    got = _run(monkeypatch, tmp_path / "2", data, (15,), layer_major, backward=backward)
    assert got.steps == want.steps and got.lrs == want.lrs and len(got.steps) == STEPS
    assert got.lines[:-1] == want.lines[:-1]                         # the last one names the folder
    assert got.alive == want.alive == [0]
    assert sum("[oom]" in x for x in got.lines) == 1
    assert released == [(want.model, 0, 0), (got.model, 0, 0)]       # once a failure, after the gradients went and before the cache is emptied


@pytest.mark.parametrize("kind, text", [(RuntimeError, CUDAS_OWN), (RuntimeError, "shape mismatch"), *(() if _ACCELERATOR is None else (
    (_ACCELERATOR, "CUDA error: device-side assert triggered"), (_ACCELERATOR, "CUDA error: an illegal memory access was encountered")))])
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_any_other_error_still_ends_the_run(monkeypatch, tmp_path, kind, text, backward):
    monkeypatch.setattr(_Model, "error", staticmethod(lambda: kind(text)))
    with pytest.raises(kind) as caught:
        _run(monkeypatch, tmp_path, _rows(90), (15,), True, backward=backward)
    assert text in str(caught.value)


def test_the_run_says_what_it_leaves_for_the_driver(monkeypatch, tmp_path):
    from experts4bit_qlora.engines import card_memory
    asked = []
    monkeypatch.setattr(card_memory, "leave_room_for_the_driver", lambda device: asked.append(device) or {
        "total": 12_386_893_824, "outside": 340_000_000, "margin": 256 << 20, "cap": 11_778_458_368, "free": 90 << 20})
    lines = _run(monkeypatch, tmp_path, _rows(90)).lines
    said = [i for i, x in enumerate(lines) if x.startswith("card memory:")]
    assert asked == ["cpu"] and [lines[i] for i in said] == [
        "card memory: PyTorch may hold 11.78 of 12.39 GB, to leave 256 MiB for the driver beside the 0.34 GB in use outside it; 90 MiB are free now "
        "(E4B_DRIVER_MARGIN_MIB)"]
    assert next(i for i, x in enumerate(lines) if "held-out eval loss BEFORE" in x) < said[0] < next(i for i, x in enumerate(lines) if "step 1/" in x)


# ---------------------------------------------------------------------------------------------------------- what is saved

@pytest.mark.parametrize("tag", ["best", "last"])
def test_a_trained_router_is_saved_beside_a_lora_only_adapter(monkeypatch, tmp_path, tag):
    got = _run(monkeypatch, tmp_path, _rows(90), router=True)
    lora = torch.load(got.out / f"adapter_{tag}.pt", weights_only=True)
    extra = torch.load(got.out / f"adapter_{tag}.extra.pt", weights_only=True)
    assert set(lora) == {"lora_A", "lora_B", EXTRA_KEY} and set(extra) == {"gate.weight"}       # no frozen weight in either
    assert _Model().load_state_dict(lora, strict=False).unexpected_keys == [EXTRA_KEY]          # what a LoRA-only tool sees
    if tag == "last":
        assert torch.equal(extra["gate.weight"], got.model.gate.weight)
    torch.manual_seed(0)
    assert not torch.equal(extra["gate.weight"], _Model().gate.weight)              # it did train


def test_a_run_that_trains_only_lora_writes_the_file_it_always_wrote_and_clears_a_stale_one(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for tag in ("best", "last"):
        torch.save({"gate.weight": torch.zeros(3, 2)}, out / f"adapter_{tag}.extra.pt")     # an earlier run's, here
    got = _run(monkeypatch, tmp_path, _rows(90))
    assert sorted(p.name for p in got.out.iterdir()) == ["adapter_best.pt", "adapter_last.pt"]
    assert list(torch.load(out / "adapter_last.pt", weights_only=True)) == [k for k in got.model.state_dict() if "lora" in k]


@pytest.mark.parametrize("router", [False, True])
def test_inference_gets_back_every_trained_weight(monkeypatch, tmp_path, router):
    import transformers

    import experts4bit_qlora.infer as infer
    trained = _run(monkeypatch, tmp_path, _rows(90), router=router).model
    fresh = _Model()
    before = {k: v.clone() for k, v in fresh.state_dict().items()}
    monkeypatch.setattr(infer, "ADAPTER", str(tmp_path / "out" / "adapter_last.pt"))
    monkeypatch.setattr(infer, "DEVICE", "cpu")
    monkeypatch.setattr(infer, "OFFLOAD_EXPERTS", False)
    monkeypatch.setattr(infer, "load_moe_4bit_streaming", lambda *a, **kw: (fresh, None))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    infer.load_for_inference()
    for k, v in fresh.state_dict().items():
        back = "lora" in k or (router and k == "gate.weight")
        assert torch.equal(v, trained.state_dict()[k] if back else before[k]), k


def test_the_extra_weights_must_fit_the_model():
    model = _Model()
    before = model.gate.weight.clone()
    for bad in ({"gate.other": torch.zeros(3, 2)}, {"gate.weight": torch.zeros(1, 2)}):         # the second would broadcast
        with pytest.raises(RuntimeError, match="do not match the model"):
            load_extra(model, {"gate.weight": torch.zeros(3, 2), **bad})
    assert torch.equal(model.gate.weight, before)


def _saved(folder, fill, lora=()):
    """A router-only save: the LoRA part is the same (here empty) whatever the router holds."""
    folder.mkdir(parents=True, exist_ok=True)
    model = _Model().requires_grad_(False)
    model.gate.weight.requires_grad_(True).data.fill_(fill)
    save_adapter_files(model, dict(lora), folder / "adapter_last.pt")
    return folder / "adapter_last.pt"


def test_an_adapter_takes_only_the_router_it_was_trained_with(tmp_path):
    one, two = _saved(tmp_path / "1", 1.0), _saved(tmp_path / "2", 2.0)
    assert read_adapter(two)[0] == {} and float(read_adapter(two)[1]["gate.weight"][0, 0]) == 2.0
    good = open(extra_path(two), "rb").read()
    with open(extra_path(two), "wb") as f:                                          # equal LoRA parts, the other run's router
        f.write(open(extra_path(one), "rb").read())
    with pytest.raises(RuntimeError, match="different saves"):
        read_adapter(two)
    os.remove(extra_path(two))                                                      # moved without it
    with pytest.raises(RuntimeError, match="is missing"):
        read_adapter(two)
    with open(extra_path(two), "wb") as f:
        f.write(good)
    link = tmp_path / "link" / "a.pt"
    link.parent.mkdir()
    link.symlink_to(two)
    assert set(read_adapter(link)[1]) == {"gate.weight"}
    torch.save({"lora_A": torch.zeros(1)}, two)                                     # an ordinary adapter saved over it
    with pytest.raises(RuntimeError, match="different saves"):
        read_adapter(two)
    os.remove(extra_path(two))
    assert set(read_adapter(two)[0]) == {"lora_A"} and read_adapter(two)[1] == {}   # and every adapter from before this change


def test_a_crash_between_the_two_files_leaves_a_pair_that_is_refused(monkeypatch, tmp_path):
    path, real = _saved(tmp_path, 1.0), torch.save
    monkeypatch.setattr(torch, "save", lambda obj, p: real(obj, p) if str(p).endswith(".extra.pt") else (_ for _ in ()).throw(OSError))
    with pytest.raises(OSError):
        _saved(tmp_path, 2.0)
    with pytest.raises(RuntimeError, match="different saves"):
        read_adapter(path)


def test_the_last_line_names_a_best_adapter_only_when_there_is_one(monkeypatch, tmp_path):
    assert "adapter_best.pt" in _run(monkeypatch, tmp_path / "a", _rows(90)).lines[-1]
    monkeypatch.setitem(_OVER, "EVAL_EVERY", 50)
    got = _run(monkeypatch, tmp_path / "b", _rows(90))
    assert "adapter_best" not in got.lines[-1] and not (got.out / "adapter_best.pt").exists()


def test_the_server_refuses_an_adapter_whose_router_it_would_drop(monkeypatch, tmp_path):
    from experts4bit_qlora import serve
    engine = next(c for c in vars(serve).values() if isinstance(c, type) and hasattr(c, "_load"))
    path = tmp_path / "adapter_best.pt"
    torch.save({"lora_A": torch.zeros(1)}, path)
    loaded = []
    monkeypatch.setattr("experts4bit_qlora.loader.load_moe_4bit_streaming", lambda *a, **kw: loaded.append(1))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: (_ for _ in ()).throw(KeyError("past the check")))
    me = SimpleNamespace(cfg=SimpleNamespace(adapters={"a": str(path)}, vram_fraction=0, model="m", quant_type="nf4",
                                             offload=False, prefetch=False))
    with pytest.raises(KeyError, match="past the check"):                           # a LoRA-only adapter loads as before
        engine._load(me)
    _saved(tmp_path, 1.0).rename(path)                                              # moved here without its router file
    with pytest.raises(ValueError, match="also trained weights besides LoRA"):
        engine._load(me)
    torch.save({"lora_A": torch.zeros(1)}, path)                                    # or beside a router file it does not name
    torch.save({"gate.weight": torch.zeros(3, 2)}, extra_path(path))
    with pytest.raises(ValueError, match="also trained weights besides LoRA"):
        engine._load(me)
    assert not loaded

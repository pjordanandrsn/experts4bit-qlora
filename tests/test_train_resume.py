# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``SAVE_EVERY`` / ``RESUME_FROM``: an interrupted trainer run that is resumed ends as the uninterrupted one does.

CPU only, through the shipped ``train.main()`` on the stand-in model of ``test_oom_retry_and_trained_extra.py``, here with a
random term in its loss so that a lost random state shows. Every run is interrupted by an exception in the middle of a step and
resumed with a new model, optimizer and stream. Nothing here says how close a resumed run is on CUDA.
"""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import test_oom_retry_and_trained_extra as base  # noqa: E402

from experts4bit_qlora import resume, train  # noqa: E402

ROWS = base._rows(90)                                   # several passes in ten steps


class _Killed(Exception):
    pass


class _Model(base._Model):
    die_at = 0

    def forward(self, input_ids, labels=None, attention_mask=None):
        if self.training and self.forwards + 1 == type(self).die_at:
            raise _Killed
        out = super().forward(input_ids, labels, attention_mask)
        if self.training:
            out.loss = (out.loss - 3) ** 2 / 1e4 * (1 + torch.rand(()))
        return out


class _Swapped(_Model):
    """The same tensors with the two LoRA factors, of one shape, registered the other way round."""

    def __init__(self):
        super().__init__()
        a = self._parameters.pop("lora_A")
        self._parameters["lora_A"] = a


def _checkpoint(folder, shards=1, change=None, config=None):
    """Six small tensors in safetensors files; ``change`` moves one value of one of them by one."""
    save_file = pytest.importorskip("safetensors.torch").save_file
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {f"model.layers.{i}.w": torch.arange(400, dtype=torch.float32).view(20, 20) + i for i in range(6)}
    if change:
        tensors[change][10, 5] += 1
    names = sorted(tensors)
    config = {"num_experts_per_tok": 2, "rope": {"theta": 1e4}, "transformers_version": folder.name, **(config or {})}
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k: f"model-{i % shards}.safetensors" for i, k in enumerate(names)}}))
    (folder / "consolidated.safetensors").write_bytes(b"not one of the index's files")
    for i in range(shards):
        save_file({k: tensors[k] for k in names[i::shards]}, str(folder / f"model-{i}.safetensors"), metadata={"format": "pt"})
    return str(folder)


def _groups(doc, model):
    """The parameters the snapshot's optimizer held, in its groups."""
    names, params = list(doc["weights"]), dict(model.named_parameters())
    return [[params[names[i]] for i in g["params"]] for g in doc["optimizer"]["param_groups"]]


def _go(monkeypatch, out, model=_Model, die_at=0, fail_at=(), data=ROWS, env=(), **settings):
    settings.setdefault("MODEL", _checkpoint(out / "base"))
    with monkeypatch.context() as m:
        for k in resume.MATH_ENV:
            m.delenv(k, raising=False)
        for k, v in dict(env).items():
            m.setenv(k, v)
        m.setattr(base, "_Model", model)
        m.setattr(model, "die_at", die_at)
        for k, v in {"SAVE_EVERY": 1, **settings}.items():
            m.setitem(base._OVER, k, v)
        return base._run(m, out, data, fail_at, router=True, budget=settings.get("TOKEN_BUDGET", 1024))


def _same(a, b, where=""):
    if isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            _same(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}/{i}")
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b), where
    else:
        assert a == b, where


def _snapshot(out):
    return resume.read(str(out / "out" / "resume.pt"))


@pytest.mark.parametrize("die_at,fail_at,fail_later,done", [
    (6, (), (), 1),                     # after the first step
    (22, (), (), 5),                    # right after an evaluation that saved the best adapter
    (28, (), (), 6),
    (18, (14,), (14,), 3),              # in the retry of a step that ran out of memory: the resumed run meets that again
    (22, (14,), (), 4),                 # right after that step, under the halved budget
    (26, (14,), (), 5),
    (30, (14,), (35,), 6),              # and out of memory again after the resume
    (39, (), (), 9),
], ids=["first", "after-eval", "middle", "in-the-retry", "after-the-retry", "later", "retry-on-both-sides", "last"])
def test_a_resumed_run_ends_as_the_uninterrupted_one(monkeypatch, tmp_path, die_at, fail_at, fail_later, done):
    want = _go(monkeypatch, tmp_path / "a", fail_at=fail_at + fail_later)
    with pytest.raises(_Killed):
        _go(monkeypatch, tmp_path / "b", die_at=die_at, fail_at=fail_at)
    snap = _snapshot(tmp_path / "b")
    assert snap["progress"]["step"] == done
    forwards = done * base.ACCUM + (2 if fail_at and done > 3 else 0)                # 13 and 14 of the failed fourth step
    later = tuple(f - forwards for f in fail_later)
    got = _go(monkeypatch, tmp_path / "b", fail_at=later, RESUME_FROM=str(tmp_path / "b" / "out" / "resume.pt"))
    assert got.rows == want.rows[len(want.rows) - len(got.rows):] and len(got.steps) == base.STEPS - done
    assert got.lrs == want.lrs[done:]
    a, b = _snapshot(tmp_path / "a"), _snapshot(tmp_path / "b")
    for s in (a, b):
        s["progress"].pop("seconds")
    _same(a, b)                                         # weights, optimizer, schedule, random state, place, budget, best
    for name in ("adapter_best.pt", "adapter_best.extra.pt", "adapter_last.pt", "adapter_last.extra.pt"):
        _same(*(torch.load(tmp_path / x / "out" / name, weights_only=True) for x in "ab"), name)
    assert [x for x in got.lines if "[eval]" in x or "BEFORE" in x or f"step {base.STEPS}/" in x][-3:] == \
        [x for x in want.lines if "[eval]" in x or "BEFORE" in x or f"step {base.STEPS}/" in x][-3:]


def test_the_place_in_the_data_is_the_number_of_rows_whatever_budgets_led_there():
    for budgets in ((1024,), (1024, 512, 256), (0,)):
        stream = train._BatchStream(ROWS, budgets[0], 0, "cpu")
        for step in range(30):
            stream.next(), stream.next()
            if step % 7 == 3 and len(budgets) > 1:
                stream.rewind(budgets[min(step // 7 + 1, len(budgets) - 1)])
                stream.next(), stream.next()
            stream.commit()
            fresh = train._BatchStream(ROWS, stream.budget, 0, "cpu")
            fresh.skip(stream.trained)
            probe = train._BatchStream(ROWS, budgets[0], 0, "cpu")
            assert fresh.trained == stream.trained and probe.trained == 0
        a = [base._ids(stream.next()) for _ in range(40)]
        assert a == [base._ids(fresh.next()) for _ in range(40)]


def _interrupted(monkeypatch, tmp_path):
    with pytest.raises(_Killed):
        _go(monkeypatch, tmp_path, die_at=28)
    return tmp_path / "out" / "resume.pt"


@pytest.mark.parametrize("change,says", [
    (dict(LR=1e-3), "setting LR"), (dict(STEPS=20), "setting STEPS"), (dict(R=4), "setting R:"),
    (dict(TOKEN_BUDGET=512), "setting TOKEN_BUDGET"), (dict(data=ROWS[:-1]), "data: "),
    (dict(data=[dict(ROWS[0], labels=[-100] * len(ROWS[0]["labels"]))] + ROWS[1:]), "data: "),
    (dict(model=_Swapped), "trained tensors: "),
    *[({k: v}, f"setting {k}:") for k, v in dict(
        QUANT_TYPE="fp4", ALPHA=99, GRAD_ACCUM=2, SEQ=77, N_TRAIN=5, EVAL_EVERY=3, TRAIN_EXPERTS=True, TRAIN_ATTENTION=False,
        TRAIN_ATTN_4BIT=True).items()],
    (dict(LAYER_MAJOR=True, OFFLOAD_EXPERTS=True), "setting LAYER_MAJOR:"),
    *[(dict(env={k: v}), f"environment {k}:") for k, v in dict(
        SEED="7", E4B_LORA_INIT="fanin_uniform", E4B_REFERENCE_EXPERT_ORDER="descending", E4B_TRAIN_DET_GATHER="1",
        E4B_EXPERT_ADAPTER="scale=0.25").items()],
])
def test_another_run_is_refused_by_name_and_nothing_is_touched(monkeypatch, tmp_path, change, says):
    path = _interrupted(monkeypatch, tmp_path)
    if says.startswith(("setting", "environment")):                                     # before anything is loaded
        change = dict(change, load_moe_4bit_streaming=lambda *a, **k: pytest.fail("loaded a model"))
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    with pytest.raises(SystemExit) as e:
        _go(monkeypatch, tmp_path, RESUME_FROM=str(path), **change)
    assert says in str(e.value) and len(str(e.value).splitlines()) == 2                 # that field, and no other
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


@pytest.mark.parametrize("change", [*({"change": f"model.layers.{i}.w"} for i in (0, 3, 5)),
                                    {"config": {"num_experts_per_tok": 1}}, {"config": {"rope": {"theta": 1e6}}}], ids=str)
def test_another_base_is_refused_before_it_loads(monkeypatch, tmp_path, change):
    path = _interrupted(monkeypatch, tmp_path)
    other = _checkpoint(tmp_path / "other", **change)
    with pytest.raises(SystemExit, match="base model: "):
        _go(monkeypatch, tmp_path, RESUME_FROM=str(path), MODEL=other,
            load_moe_4bit_streaming=lambda *a, **k: pytest.fail("loaded a model"))


def test_the_same_base_in_another_folder_and_other_shards_goes_on(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    got = _go(monkeypatch, tmp_path, RESUME_FROM=str(path), MODEL=_checkpoint(tmp_path / "moved", shards=3))
    assert len(got.steps) == base.STEPS - 6


def test_the_fingerprint_reads_names_types_and_shapes(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    seen = set()
    for i, t in enumerate([{"a": torch.zeros(4, 2)}, {"b": torch.zeros(4, 2)}, {"a": torch.zeros(2, 4)},
                           {"a": torch.zeros(4, 2, dtype=torch.int32)}, {"a": torch.zeros(4, 2), "b": torch.zeros(1)}]):
        (tmp_path / str(i)).mkdir()
        save_file(t, str(tmp_path / str(i) / "model.safetensors"))
        (tmp_path / str(i) / "config.json").write_text("{}")
        seen.add(resume.base_fingerprint(str(tmp_path / str(i))))
    assert len(seen) == 5


def test_a_trained_tensor_of_another_dtype_or_another_absmax_is_refused():
    model = _Model()
    opt = SimpleNamespace(param_groups=[{"params": [model.lora_A, model.lora_B]}])
    ident = resume.after_load(model, opt, ROWS, ROWS[:2], 0)
    resume.check({"identity": ident}, ident)
    with pytest.raises(SystemExit, match="double-quantized absmax: snapshot 0, this run 48"):
        resume.check({"identity": ident}, resume.after_load(model, opt, ROWS, ROWS[:2], 48))
    model.lora_A.data = model.lora_A.data.double()
    with pytest.raises(SystemExit, match="trained tensors: .*float64"):
        resume.check({"identity": ident}, resume.after_load(model, opt, ROWS, ROWS[:2], 0))


def test_a_move_to_offload_says_why_the_base_differs(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="start with E4B_ABSMAX_DQ=0"):
        _go(monkeypatch, tmp_path, RESUME_FROM=str(path), ABSMAX_DQ=True)


def test_other_kernel_switches_are_logged_not_refused(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    got = _go(monkeypatch, tmp_path, RESUME_FROM=str(path), env={"E4B_BACKWARD_PREFETCH": "0", "E4B_TOKEN": "hunter2hunter2", "E4B_LATER": "swordfish"})
    assert any("E4B_BACKWARD_PREFETCH is set differently" in x for x in got.lines)
    assert not any("E4B_TOKEN" in x for x in got.lines)
    written = (tmp_path / "out" / "resume.pt").read_bytes()
    assert b"E4B_LATER" in written and b"swordfish" not in written and b"hunter2hunter2" not in written


@pytest.mark.parametrize("saved,now", [(1, 1), (2, 2), (0, 0), (2, 1), (1, 2), (0, 1), (1, 0)])
def test_cuda_random_states_come_back_or_their_absence_is_said(monkeypatch, tmp_path, saved, now):
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    states, path, given, said = [torch.full((16,), i, dtype=torch.uint8) for i in range(saved)], str(tmp_path / "r.pt"), [], []

    def devices(n):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: n > 0)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: n)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: states)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", given.append)
    devices(saved)
    assert resume.save(path, model, opt, sched, {}, {"step": 1, "best": float("inf")}, [], said.append)
    devices(now)
    assert resume.restore(resume.read(path), model, opt, sched, str(tmp_path), said.append)["step"] == 1      # it goes on either way
    if saved == now:
        assert said == [] and [[s.tolist() for s in g] for g in given] == ([[s.tolist() for s in states]] if saved else [])
    else:
        assert given == [] and len(said) == 1 and "\n" not in said[0]
        assert "CUDA random states were not restored" in said[0] and "dropout will not repeat the original run" in said[0]
        assert f"has {saved}, this machine {now}" in said[0]


def test_nothing_of_the_run_stays_in_the_snapshot_file(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    doc, seen, real = resume.read(str(path)), [], torch.optim.AdamW.load_state_dict

    def spy(self, state):
        real(self, state)
        seen.extend(t.untyped_storage().data_ptr() for s in self.state.values() for t in s.values() if torch.is_tensor(t))
    model = _Model()
    opt = torch.optim.AdamW([{"params": g} for g in _groups(doc, model)])
    monkeypatch.setattr(torch.optim.AdamW, "load_state_dict", spy)
    resume.restore(doc, model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), str(tmp_path / "out"))
    mapped = {t.untyped_storage().data_ptr() for s in doc["optimizer"]["state"].values() for t in s.values()}
    mapped |= {t.untyped_storage().data_ptr() for t in doc["weights"].values()}
    seen += [p.untyped_storage().data_ptr() for p in model.parameters()]
    assert len(seen) > 3 and not mapped & set(seen)


def test_a_snapshot_of_a_finished_run_only_finishes(monkeypatch, tmp_path):
    _go(monkeypatch, tmp_path)
    last = tmp_path / "out" / "adapter_last.pt"
    want = torch.load(last, weights_only=True)
    last.unlink()
    got = _go(monkeypatch, tmp_path, RESUME_FROM=str(tmp_path / "out" / "resume.pt"))
    assert got.steps == []
    _same(want, torch.load(last, weights_only=True))


def test_it_saves_every_nth_step_only(monkeypatch, tmp_path):
    seen, real = [], resume.save
    monkeypatch.setattr(resume, "save", lambda *a: (seen.append(a[5]["step"]), real(*a))[1])
    _go(monkeypatch, tmp_path, SAVE_EVERY=4)
    assert seen == [n for n in range(1, base.STEPS + 1) if n % 4 == 0]


@pytest.mark.parametrize("damage", ["cut", "empty", "missing", "adapter"])
def test_an_unreadable_snapshot_is_refused_before_the_model_loads(monkeypatch, tmp_path, damage):
    path = _interrupted(monkeypatch, tmp_path)
    if damage == "cut":
        path.write_bytes(path.read_bytes()[:-2000])
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "missing":
        path.unlink()
    else:
        path = path.with_name("adapter_best.pt")
    with pytest.raises(SystemExit, match="RESUME_FROM"):
        _go(monkeypatch, tmp_path, RESUME_FROM=str(path),
            load_moe_4bit_streaming=lambda *a, **k: pytest.fail("loaded a model"))


@pytest.mark.parametrize("error", [OSError("disk full"), RuntimeError("[enforce fail at inline_container.cc] . unexpected pos")])
def test_a_full_disk_costs_the_snapshot_not_the_run(monkeypatch, tmp_path, error):
    path = _interrupted(monkeypatch, tmp_path)
    good = path.read_bytes()

    def cut(doc, f):
        f.write(b"half")
        raise error

    lines, model = [], _Model()
    opt = torch.optim.AdamW([model.lora_A])
    with monkeypatch.context() as m:
        m.setattr(resume.torch, "save", cut)
        assert not resume.save(str(path), model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), {}, {"step": 7}, [],
                               lines.append)
    assert path.read_bytes() == good and not path.with_name("resume.pt.tmp").exists()
    assert "step 7: snapshot not written" in lines[0]


@pytest.mark.parametrize("bad", ["folder", "empty"])
def test_a_best_adapter_that_cannot_be_read_costs_the_snapshot_not_the_run(tmp_path, bad):
    best, path = tmp_path / "adapter_best.pt", tmp_path / "resume.pt"
    best.mkdir() if bad == "folder" else best.write_bytes(b"")
    path.write_bytes(b"the previous one")
    lines, model = [], _Model()
    opt = torch.optim.AdamW([model.lora_A])
    assert not resume.save(str(path), model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), {}, {"step": 7}, [str(best)],
                           lines.append)
    assert path.read_bytes() == b"the previous one" and "step 7: snapshot not written" in lines[0]


def test_a_kill_while_the_best_adapter_is_put_back_leaves_a_whole_one(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    best = path.with_name("adapter_best.pt")
    best.write_bytes(b"a whole file")

    def killed(src, dst):
        raise _Killed
    with monkeypatch.context() as m, pytest.raises(_Killed):
        m.setattr(resume.os, "replace", killed)
        _go(m, tmp_path, RESUME_FROM=str(path))
    assert best.read_bytes() == b"a whole file"


def test_another_torch_is_said_not_refused(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    doc = torch.load(path, weights_only=True)
    doc["written_with"]["torch"] = "2.0.0"
    torch.save(doc, path)
    got = _go(monkeypatch, tmp_path, RESUME_FROM=str(path))
    assert any("written with torch 2.0.0" in x for x in got.lines)


@pytest.mark.parametrize("layer_major, then, now, said", [
    (True, 16, 24, True), (True, 24, 16, True), (True, 24, 24, False), (False, 16, 24, False), (True, None, 24, False), (True, 24, None, False),
    (True, "absent", 24, False)])                                        # a snapshot of an older version
def test_a_card_with_another_limit_for_whole_logits_is_said_not_refused(monkeypatch, tmp_path, layer_major, then, now, said):
    limit = {None: None, 16: 16 * 2**30 // 5, 24: 24 * 2**30 // 5}
    path, lines, model = tmp_path / "resume.pt", [], _Model()
    opt = torch.optim.AdamW([model.lora_A])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    monkeypatch.setattr(resume, "update_logits_limit", lambda m: limit.get(then))
    assert resume.save(str(path), model, opt, sched, {"setting LAYER_MAJOR": layer_major}, {"step": 7, "best": float("inf")}, [])
    doc = resume.read(str(path))
    if then == "absent":
        del doc["written_with"]["update_logits_limit"]
    monkeypatch.setattr(resume, "update_logits_limit", lambda m: limit[now])
    assert resume.restore(doc, model, opt, sched, str(tmp_path), lines.append)["step"] == 7
    told = [x for x in lines if "whole logits" in x]
    assert len(told) == said and (not said or (f"{limit[now] / 2**30:.2f} GiB of whole logits on this card" in told[0] and f"{limit[then] / 2**30:.2f} on" in told[0]))


def test_the_best_adapter_comes_from_the_snapshot_not_from_steps_that_are_run_again(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    best = path.with_name("adapter_best.pt")
    mine = best.read_bytes()
    best.write_bytes(b"from a step after the snapshot")
    seen = []
    real = resume.restore
    monkeypatch.setattr(resume, "restore", lambda *a: (real(*a), seen.append(best.read_bytes()))[0])
    _go(monkeypatch, tmp_path, RESUME_FROM=str(path))
    assert seen == [mine]


def test_a_best_adapter_newer_than_a_snapshot_without_one_is_removed(monkeypatch, tmp_path):
    with pytest.raises(_Killed):
        _go(monkeypatch, tmp_path, die_at=6)                            # one step done, no evaluation yet
    best = tmp_path / "out" / "adapter_best.pt"
    best.write_bytes(b"from a step after the snapshot")
    seen, real = [], resume.restore
    monkeypatch.setattr(resume, "restore", lambda *a: (real(*a), seen.append(best.exists()))[0])
    _go(monkeypatch, tmp_path, RESUME_FROM=str(tmp_path / "out" / "resume.pt"))
    assert seen == [False]


def test_a_best_adapter_moved_away_is_said(monkeypatch, tmp_path):
    with monkeypatch.context() as m:
        m.setattr(resume, "_files", lambda paths: {})
        path = _interrupted(m, tmp_path)
    got = _go(monkeypatch, tmp_path, RESUME_FROM=str(path))
    assert any("adapter_best.pt was gone when the snapshot was written" in x for x in got.lines)


def test_it_is_off_by_default_and_refuses_an_arena(monkeypatch, tmp_path):
    got = _go(monkeypatch, tmp_path, SAVE_EVERY=0)
    assert not (got.out / "resume.pt").exists()
    monkeypatch.setenv("TRAIN_ARENA", "/nonexistent/arena")
    monkeypatch.setattr(train, "SAVE_EVERY", 1)
    monkeypatch.setattr(train, "FAST_TRAIN", False)
    monkeypatch.setattr(train, "LAYER_MAJOR", False)
    monkeypatch.setattr(train, "ABSMAX_DQ_REQUIRED", False)
    monkeypatch.setattr(train.sys, "argv", ["train"])
    with pytest.raises(SystemExit, match="do not cover TRAIN_ARENA"):
        train.main()

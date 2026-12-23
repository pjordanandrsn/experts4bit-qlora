# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``SAVE_EVERY`` / ``RESUME_FROM``: an interrupted trainer run that is resumed ends as the uninterrupted one does.

CPU only, through the shipped ``train.main()`` on the stand-in model of ``test_oom_retry_and_trained_extra.py``, here with a
random term in its loss so that a lost random state shows. Every run is interrupted by an exception in the middle of a step and
resumed with a new model, optimizer and stream. Nothing here says how close a resumed run is on CUDA.
"""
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


class _OtherBase(_Model):
    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.base.weight += 1


def _go(monkeypatch, out, model=_Model, die_at=0, fail_at=(), data=ROWS, **settings):
    with monkeypatch.context() as m:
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
    (dict(model=_Swapped), "trained tensors: "), (dict(model=_OtherBase), "another base"),
], ids=["lr", "steps", "rank", "budget", "rows", "labels", "swapped-tensors", "base"])
def test_another_run_is_refused_by_name_and_nothing_is_touched(monkeypatch, tmp_path, change, says):
    path = _interrupted(monkeypatch, tmp_path)
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    with pytest.raises(SystemExit) as e:
        _go(monkeypatch, tmp_path, RESUME_FROM=str(path), **change)
    assert says in str(e.value) and len(str(e.value).splitlines()) == 2                 # that field, and no other
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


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


def test_a_crash_while_writing_leaves_the_previous_snapshot(monkeypatch, tmp_path):
    path = _interrupted(monkeypatch, tmp_path)
    good = path.read_bytes()

    def cut(doc, f):
        f.write(b"half")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(resume.torch, "save", cut)
        with pytest.raises(OSError):
            model = _Model()
            opt = torch.optim.AdamW([model.lora_A])
            resume.save(str(path), model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0), {}, {}, [])
    assert path.read_bytes() == good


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

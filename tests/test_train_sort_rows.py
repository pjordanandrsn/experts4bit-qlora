# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``SORT_ROWS``: how many rows the trainer sorts by length at a time before it cuts them into micro-batches. CPU only, through ``train.main()`` on the stand-in model of
``test_oom_retry_and_trained_extra.py``. What it saves on a card, and whether a training learns as much, no test here says."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import test_train_resume as again  # noqa: E402

from experts4bit_qlora import resume, train  # noqa: E402

base = again.base


def _data(n=600):
    """Rows as an instruction set has them: many short ones, a few long. Each begins with its own number."""
    rng = random.Random(0)
    return [{"input_ids": [i + 1] + [7] * int(min(500, 20 + rng.expovariate(1 / 60))), "labels": [1]} for i in range(n)]


def _micro_batches(data, **k):
    stream, out = train._BatchStream(data, 4096, 0, "cpu", **k), []
    while rows := stream.rows():
        out.append(rows)
    return out


def _padding(batches):
    places = sum(len(b) * max(len(r["input_ids"]) for r in b) for b in batches)
    return 1 - sum(len(r["input_ids"]) for b in batches for r in b) / places


def test_more_rows_at_a_time_leave_less_padding_and_no_row_out():
    data, padding = _data(), []
    for bucket in (64, 128, 256):
        batches = _micro_batches(data, bucket=bucket)
        assert sorted(r["input_ids"][0] for b in batches for r in b) == list(range(1, 601))
        assert all(len(b) * max(len(r["input_ids"]) for r in b) <= 4096 for b in batches)
        padding.append(_padding(batches))
    assert padding[0] > 0.35 and padding[0] > padding[1] > padding[2] < 0.6 * padding[0]
    assert _micro_batches(data, bucket=64) == _micro_batches(data)          # what it always was
    assert [r["input_ids"][0] for b in _micro_batches(data, bucket=1) for r in b] == list(range(1, 601))


def test_the_trainer_sorts_as_many_as_it_is_told(monkeypatch, tmp_path):
    seen, real = [], train._BatchStream.__init__
    monkeypatch.setattr(train._BatchStream, "__init__", lambda self, *a, **k: (real(self, *a, **k), seen.append(self.bucket))[0])
    usual = again._go(monkeypatch, tmp_path / "a")
    more = again._go(monkeypatch, tmp_path / "b", SORT_ROWS=20)
    assert seen == [64, 20] and usual.rows != more.rows and len(usual.steps) == len(more.steps) == base.STEPS
    assert not any("sorted" in x for x in usual.lines) and any("rows sorted 20 at a time" in x for x in more.lines)


@pytest.mark.parametrize("value", [0, -5])
def test_no_rows_at_a_time_is_refused(monkeypatch, tmp_path, value):
    with pytest.raises(SystemExit, match=f"SORT_ROWS={value}"):
        again._go(monkeypatch, tmp_path, SORT_ROWS=value)


def test_a_resumed_run_goes_on_in_the_same_order(monkeypatch, tmp_path):
    want = again._go(monkeypatch, tmp_path / "a", SORT_ROWS=20)
    with pytest.raises(again._Killed):
        again._go(monkeypatch, tmp_path / "b", die_at=22, SORT_ROWS=20)
    snapshot = str(tmp_path / "b" / "out" / "resume.pt")
    with pytest.raises(SystemExit, match="setting SORT_ROWS: snapshot 20, this run 64"):
        again._go(monkeypatch, tmp_path / "b", RESUME_FROM=snapshot)
    got = again._go(monkeypatch, tmp_path / "b", SORT_ROWS=20, RESUME_FROM=snapshot)
    assert got.rows == want.rows[len(want.rows) - len(got.rows):] and 0 < len(got.steps) < base.STEPS
    a, b = (again._snapshot(tmp_path / x) for x in "ab")
    for s in (a, b):
        s["progress"].pop("seconds")
    again._same(a, b)


def test_a_snapshot_from_before_the_setting_sorted_64_at_a_time(monkeypatch, tmp_path):
    with pytest.raises(again._Killed):
        again._go(monkeypatch, tmp_path, die_at=22)
    path = tmp_path / "out" / "resume.pt"
    doc = torch.load(path, weights_only=True)
    assert doc["identity"].pop("setting SORT_ROWS") == 64
    torch.save(doc, path)
    with pytest.raises(SystemExit, match="setting SORT_ROWS: snapshot 64, this run 20"):
        again._go(monkeypatch, tmp_path, SORT_ROWS=20, RESUME_FROM=str(path))
    assert 0 < len(again._go(monkeypatch, tmp_path, RESUME_FROM=str(path)).steps) < base.STEPS
    assert resume.differences({"setting SORT_ROWS": 64}, {"setting SORT_ROWS": 64}) == []

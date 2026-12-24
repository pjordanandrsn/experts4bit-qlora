# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RCT's processes for real on a tiny CPU model cut in the published layout: the package trainer, the memory cap's order, a run
that does not fit, generation, and the verdict."""

import importlib.util
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CARD = 85_000_000_000


def helper(name):
    spec = importlib.util.spec_from_file_location("rct_" + name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shrink(mp):
    from bench.rct import rct_reduce as R

    sapi = helper("test_sapi_smoke")
    for k, v in sapi.SMALL.items():
        mp.setattr(R.base, k, v)
    mp.setattr(R, "MODULES", 2)
    mp.setattr(R, "EXPERTS", 4)
    whole = R.nmoe.expert_bytes
    mp.setattr(R.nmoe, "expert_bytes", lambda n: whole(n, layers=2, hidden=64, inter=64))
    mp.setattr(R.base, "frozen_ids", lambda: {t: [it["id"] for it in p["test"]] for t, p in sapi.tiny_items().items()})
    mp.setattr(R, "launched", lambda out: {})                       # the pins are the box's; tests/test_rct.py covers them
    return R, sapi.tiny_items()


def child(task, snapshot, out, fault):
    """One task in its own process, as ``rct_run`` starts it, with stand-in kernels and a card that only keeps the order of calls."""
    mp = pytest.MonkeyPatch()
    fx = helper("test_lin_measure_smoke")
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    R, items = shrink(mp)
    from bench.rct import rct_run
    from bench.sapi import sapi_run

    directory = out.parent / f"trainer-{task}"
    directory.mkdir()
    sapi_run.environment(task, snapshot, directory)
    fx.install_standins(mp)
    fx.install_fused_standin(mp)
    from experts4bit_qlora import train
    mp.setattr(train, "DEVICE", "cpu")
    seen = []
    mp.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=CARD))
    mp.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f: seen.append(f"limit {round(f * CARD)}"))
    mp.setattr(torch.cuda, "memory_reserved", lambda *a: fx.MEM)
    mp.setattr(torch.cuda, "mem_get_info", lambda *a: (CARD - fx.MEM - 5 * 10**8, CARD))
    load, main, answer, bound = train.load_moe_4bit_streaming, train.main, sapi_run.one_pass, rct_run.bound

    def loading(*a, **k):
        seen.append("load")
        if fault == "load":
            raise torch.cuda.OutOfMemoryError("a stand-in for the cap")
        return load(*a, **k)

    def training():
        main()
        seen.append("trained")

    def answering(*a, **k):
        seen.append("answer")
        return answer(*a, **k)

    def watched(model, snap):
        calls = []

        def full(module, args, kwargs):
            if module.training and torch.is_grad_enabled():
                calls.append(1)
                if fault == "step" and len(calls) == 6:             # the second micro-batch of the second step
                    raise torch.cuda.OutOfMemoryError("a stand-in for the cap")
        model.register_forward_pre_hook(full, with_kwargs=True)
        return bound(model, snap)
    mp.setattr(train, "load_moe_4bit_streaming", loading)
    mp.setattr(train, "main", training)
    mp.setattr(sapi_run, "one_pass", answering)
    mp.setattr(rct_run, "bound", watched)
    rct_run.trial(torch, train, task, items, types.SimpleNamespace(snapshot=snapshot, out=out, device="cpu", cap=6), directory)
    print("SEEN " + json.dumps(seen))


def start(*argv):
    env = helper("test_lin_measure_smoke")._inherited_env()
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, __file__, *map(str, argv)], cwd=ROOT, env=env, timeout=280, text=True, capture_output=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    return r.stdout


@pytest.fixture()
def tiny(tmp_path):
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors", "nf4_qlora"):
        pytest.importorskip(dep)
    start("build", tmp_path)
    (tmp_path / "out" / "passes").mkdir(parents=True)
    return tmp_path


def play(tiny, monkeypatch, fault=""):
    """``rct_run.tasks`` over real processes. The other arm is a copy of what they wrote: SAPI's receipts are of the real model."""
    R, _ = shrink(monkeypatch)
    from bench.rct import rct_run

    out, seen = tiny / "out", {}

    def record(task):
        docs = [json.loads((out / n).read_text()) for n in (f"train-{task}.json", f"passes/cut-raw-{task}.json")]
        monkeypatch.setattr(R, "TRAINABLE", docs[0]["path"]["trainable_params"])
        return docs
    monkeypatch.setattr(R, "reference", record)
    (out / "launch.json").write_text("{}")

    def call(task, seconds):
        seen[task] = json.loads(start("task", task, tiny / "cut", out, fault).split("SEEN ")[1])
    rct_run.tasks(types.SimpleNamespace(out=out, deadline=time.time() + 1e5), call)
    return R, seen, R.reduce_dir(out)


def test_the_whole_run(tiny, monkeypatch):
    R, seen, doc = play(tiny, monkeypatch)
    assert doc["verdict"] == "WITHIN" and doc["both"] == {"loss": 0, "se": 0}, doc
    # The model is loaded and trained under the cap; it is lifted before the answers and nothing sets it again.
    assert seen == dict.fromkeys(R.TASKS, [f"limit {R.CAP_BYTES}", "load", "trained", f"limit {CARD}", "answer"])
    for t in R.TASKS:
        tr = json.loads((tiny / "out" / f"train-{t}.json").read_text())
        assert [s["step"] for s in tr["steps"]] == [1, 2, 3, 4] and tr["experts"] == tr["router_rows"] == [4, 4]
        assert tr["memory"] == {"cap": R.CAP_BYTES, "allocated": 20 * 2**30, "reserved": 20 * 2**30, "outside": 5 * 10**8, "card": CARD}
        assert tr["path"]["trainable_params"] - 2 * 4 * 2 * (64 + 128 + 64 + 64) > 0 and tr["path"]["fused"]["patched"] == 2
        assert len(json.loads((tiny / "out" / "passes" / f"cut-raw-{t}.json").read_text())["rows"]) == 6


@pytest.mark.parametrize("fault, said", [("step", "NoFit: [oom] step 2: halving TOKEN_BUDGET"), ("load", "OutOfMemoryError: a stand-in for the cap")])
def test_a_run_that_does_not_fit_stops_there(tiny, monkeypatch, fault, said):
    R, seen, doc = play(tiny, monkeypatch, fault)
    assert doc["verdict"] == "NO_FIT" and doc["nofit"]["said"].startswith(said), doc
    assert seen == {"sql": [f"limit {R.CAP_BYTES}", "load"]}                        # no smaller budget, no answers, no second task
    assert {p.name for p in (tiny / "out").rglob("*.json")} == {"launch.json", "nofit.json"}


def test_a_model_of_another_size_is_refused(tiny):
    with pytest.raises(AssertionError, match="not the 128-expert model"):
        start("task", "sql", tiny / "original", tiny / "out", "")


class Card:
    """What ``cap_holds`` asks of torch.cuda, with a limit that works, or one that is ignored."""
    uint8, OutOfMemoryError = None, MemoryError

    def __init__(self, share=1.0, obeys=True, total=CARD):
        self.cuda, self.limit, self.share, self.obeys, self.total = self, total, share, obeys, total

    def get_device_properties(self, i):
        return types.SimpleNamespace(total_memory=self.total)

    def set_per_process_memory_fraction(self, f):
        self.limit = int(f * self.total * self.share) if self.obeys else self.total

    def empty(self, size, dtype, device=None):
        if size > self.limit:
            raise MemoryError

    def empty_cache(self):
        pass


def test_the_cap_is_tried_before_it_is_trusted():
    from bench.rct import rct_reduce as R
    from bench.rct import rct_run

    fine = {"bytes": R.CAP_BYTES, "allowed_below": True, "refused_above": True, "lifted": True}
    assert rct_run.cap_holds(Card()) == fine
    assert rct_run.cap_holds(Card(obeys=False)) == dict(fine, refused_above=False)
    assert rct_run.cap_holds(Card(share=0.9)) == dict(fine, allowed_below=False)
    with pytest.raises(R.base.Void, match="too small"):
        rct_run.cap_holds(Card(total=R.CAP_BYTES + R.ROOM - 1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        where = Path(sys.argv[2])
        helper("test_nmoe_smoke").build(where)
        from bench.nmoe import nmoe_cut
        nmoe_cut.cut(where / "original", where / "cut", where / "razor.json", 4)
    else:
        child(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])

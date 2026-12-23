# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""SAPI's three processes for real on a tiny CPU model: the trainer, generation, adapter files, the stack check, the verdict."""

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
SMALL = dict(N_TEST=6, BATCH=4, CAP=6, STEPS=4, EVAL_EVERY=2, REPEAT=2, REPEAT_BATCH=1, PROBES=2, MODULES=2, MIN_GAIN=-1.0,
             MAX_FLIPS=1.0)


def _fixture():
    spec = importlib.util.spec_from_file_location("lin_cpu_helpers", ROOT / "tests" / "test_lin_measure_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny_items():
    def sql(i):
        return dict(task="sql", id=f"sql-{i}", context=f"CREATE TABLE t (a INT); INSERT INTO t VALUES ({i});",
                    question=f"Value {i}?", reference="SELECT a FROM t")

    def api(i):
        return dict(task="api", id=f"api-{i}", tools='[{"name": "f"}]', question=f"Call f with {i}", reference=f"[f(x={i})]")
    parts = {"test": range(6), "val": range(10, 14), "train": range(100, 116)}
    return {t: {p: [fn(i) for i in r] for p, r in parts.items()} for t, fn in (("sql", sql), ("api", api))}


def one(process, tmp, headroom):
    mp = pytest.MonkeyPatch()
    fx = _fixture()
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    from bench.sapi import sapi_reduce as rule
    from bench.sapi import sapi_run as runner
    for k, v in SMALL.items():
        mp.setattr(rule, k, v)
    mp.setattr(rule, "launched", lambda out: {})                    # the pins are the box's; tests/test_sapi.py covers them
    mp.setattr(rule, "frozen_ids", lambda: {t: [it["id"] for it in p["test"]] for t, p in tiny_items().items()})
    if not headroom:
        mp.setattr(rule, "MAX_BASE", -1.0)
    snap = next((tmp / "snapshots").iterdir())
    d = tmp / "adapters" / process
    d.mkdir(parents=True)
    runner.environment(process, snap, d)
    fx.install_standins(mp)
    fx.install_fused_standin(mp)
    from transformers import AutoTokenizer

    from experts4bit_qlora import train
    mp.setattr(train, "DEVICE", "cpu")
    load = AutoTokenizer.from_pretrained

    def with_template(*a, **k):
        tok = load(*a, **k)
        tok.chat_template = "{% for m in messages %}<u>{{ m['content'] }}</u>{% endfor %}<a>"
        return tok
    mp.setattr(AutoTokenizer, "from_pretrained", with_template)
    args = types.SimpleNamespace(process=process, out=tmp / "out", scratch=tmp / "scratch", device="cpu", cap=rule.CAP,
                                 deadline=time.time() + 1e5)
    try:
        if process == "stack":
            runner.stack(torch, train, tiny_items(), args)
        else:
            runner.specialist(torch, train, process, tiny_items(), args, d)
    except runner.Built:
        print("stopped before training")
    if process == "stack":
        print("REDUCED " + json.dumps(rule.reduce_dir(tmp / "out")))


def go(tmp, process, headroom="1"):
    env = _fixture()._inherited_env()
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, __file__, process, str(tmp), headroom], cwd=ROOT, env=env, timeout=280, text=True,
                       capture_output=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    return r.stdout


@pytest.fixture()
def tiny(tmp_path):
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors", "nf4_qlora"):
        pytest.importorskip(dep)
    subprocess.run([sys.executable, __file__, "build", str(tmp_path), "1"], check=True, cwd=ROOT, timeout=120,
                   env=dict(os.environ, PYTHONPATH=str(ROOT)))
    (tmp_path / "out" / "passes").mkdir(parents=True)
    (tmp_path / "scratch").mkdir()
    return tmp_path


def test_the_whole_run(tiny):
    go(tiny, "sql")
    go(tiny, "api")
    text = go(tiny, "stack")
    doc = json.loads(text.split("REDUCED ")[1])
    s = json.loads((tiny / "out" / "stack.json").read_text())
    # On the CPU both paths run the same arithmetic: each half equals its own adapter, and dropping a half is visible.
    assert s["modules"] == 2 and max(s["sql_half_vs_single"], s["api_half_vs_single"]) < 0.02, s
    assert min(s["control_drop_sql"], s["control_drop_api"]) > 0, s
    names = {p.stem for p in (tiny / "out" / "passes").glob("*.json")}
    assert len(names) == 10
    tr = json.loads((tiny / "out" / "train-sql.json").read_text())
    assert [x["step"] for x in tr["steps"]] == [1, 2, 3, 4] and sorted(tr["validation"]) == ["2", "4"]
    assert doc["verdict"] in ("PROCEED", "STACK_UNTESTED", "STACK_FAIL"), doc
    assert doc["specialists"]["sql"]["sql"]["tokens"] > 0


def test_a_base_without_headroom_stops_before_training(tiny):
    assert "stopped before training" in go(tiny, "sql", "0")
    assert not (tiny / "out" / "train-sql.json").exists()
    assert len(list((tiny / "out" / "passes").glob("*.json"))) == 6


if __name__ == "__main__":
    if sys.argv[1] == "build":
        _fixture().build_tiny(Path(sys.argv[2]))
    else:
        one(sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "1")

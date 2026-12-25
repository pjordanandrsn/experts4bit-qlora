# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""XSK's processes for real on a tiny CPU model and its cut, with the adapters HSR's own run leaves behind: both arms of both models,
the losses against the ones HSR recorded, and the verdict."""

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


def helper(name):
    spec = importlib.util.spec_from_file_location("xsk_" + name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shrink(mp, root):
    """HSR's small sizes, both tasks' items, and as registered adapters the files and losses of HSR's run in ``root``."""
    from bench.sapi.sapi_data import digest
    from bench.xsk import xsk_reduce as R

    _, sql = helper("test_hsr_smoke").shrink(mp)
    items = dict(helper("test_sapi_smoke").tiny_items(), sql=sql)
    for k, v in dict(MODULES=2, BATCH=4, N_TEST=6).items():
        mp.setattr(R, k, v)
    told = {m: json.loads((root / "out" / f"train-{m}-11.json").read_text()) for m in R.MODELS}
    mp.setattr(R, "ADAPTERS", {m: {"sha256": d["last_adapter"]["sha256"], "base": d["untrained_validation"], "sql": d["validation"]["4"]} for m, d in told.items()})
    mp.setattr(R, "CLOSE", 1e-4)
    mp.setattr(R, "frozen_items", lambda: {"api-test": digest(items["api"]["test"]), "sql-val": digest(items["sql"]["val"])})
    mp.setattr(R, "launched", lambda out: {"prompts": {m: json.loads((out / f"model-{m}.json").read_text())["prompts_sha256"] for m in R.MODELS
                                                       if (out / f"model-{m}.json").exists()}})        # tests/test_xsk.py covers the pins
    mp.setattr(R.base, "frozen_ids", lambda: {t: [it["id"] for it in p["test"]] for t, p in items.items()})
    return R, items


def child(name, snapshot, adapter, root):
    mp = pytest.MonkeyPatch()
    fx = helper("test_lin_measure_smoke")
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    R, items = shrink(mp, root)
    from bench.xsk import xsk_run

    environment = xsk_run.hsr_run.environment

    def prepared(*a):
        environment(*a)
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
    mp.setattr(xsk_run.hsr_run, "environment", prepared)
    (root / "both.json").write_text(json.dumps(items))
    xsk_run.worker(types.SimpleNamespace(model=name, snapshot=snapshot, adapter=adapter, items=root / "both.json", out=root / "xsk", device="cpu", cap=R.base.CAP))


def start(*argv, script=__file__):
    env = helper("test_lin_measure_smoke")._inherited_env()
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONPATH=os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, str(script), *map(str, argv)], cwd=ROOT, env=env, timeout=280, text=True, capture_output=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    return r.stdout


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A tiny model and its cut, and the adapters of HSR's seed 11 on both, from HSR's own processes."""
    for dep in ("torch", "transformers", "bitsandbytes", "safetensors", "nf4_qlora"):
        pytest.importorskip(dep)
    root, hsr = tmp_path_factory.mktemp("xsk"), ROOT / "tests" / "test_hsr_smoke.py"
    start("build", root, script=hsr)
    (root / "out" / "passes").mkdir(parents=True)
    for m in ("whole", "cut"):
        start("run", m, 11, root / m, root / "out", "", script=hsr)
    return root


def test_the_whole_run(trained, monkeypatch):
    R, items = shrink(monkeypatch, trained)
    from bench.xsk import xsk_run

    out, calls = trained / "xsk", []
    (out / "passes").mkdir(parents=True)

    def call(name, more, seconds):
        calls.append(name)
        assert more == ["--model", name, "--snapshot", trained / name, "--adapter", trained / "adapters" / f"last-{name}-11.pt"]
        start("run", name, more[3], more[5], trained)
    xsk_run.models(types.SimpleNamespace(out=out, deadline=time.time() + 1e5, whole=trained / "whole", cut=trained / "cut", adapters=trained / "adapters"), call)
    doc = R.reduce_dir(out)
    assert calls == ["whole", "cut"] and doc["verdict"] == "NO_LOSS" and set(doc["models"]) == {"whole", "cut"}, doc
    for m, n in (("whole", 8), ("cut", 4)):
        held, was = json.loads((out / f"model-{m}.json").read_text()), json.loads((trained / "out" / f"train-{m}-11.json").read_text())
        assert held["experts"] == [n, n] and held["fused"] is True
        # Zero, then trained: the two losses are HSR's own readings of this model before its first and after its last step.
        assert held["loss"] == pytest.approx({"base": was["untrained_validation"], "sql": was["validation"]["4"]}, abs=1e-6)
        assert abs(held["loss"]["base"] - held["loss"]["sql"]) > 1e-3
        for arm in R.ARMS:
            told = json.loads((out / "passes" / f"{m}-{arm}.json").read_text())
            assert (told["task"], told["form"], told["batch"]) == ("api", "chat", 4) and [r["id"] for r in told["rows"]] == [it["id"] for it in items["api"]["test"]]


def test_another_adapter_is_refused(trained):
    with pytest.raises(AssertionError, match="not the registered adapter"):
        start("run", "whole", trained / "whole", trained / "adapters" / "last-cut-11.pt", trained)


if __name__ == "__main__":
    child(sys.argv[2], *map(Path, sys.argv[3:6]))

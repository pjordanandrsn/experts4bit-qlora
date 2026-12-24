# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""HSR's processes for real on a tiny CPU model and its cut: the package trainer with both probes, the memory cap's order, the losses
and answers of a test, the untrained readings, a run that does not fit, and the verdict."""

import hashlib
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
CARD = 33_670_758_400
TRAINABLE = {"cut": 2 * 4 * 640 + 1024, "whole": 2 * 8 * 640 + 1024}          # rank 2: 640 a expert, and attention
SEEDS = (11, 12)


def helper(name):
    spec = importlib.util.spec_from_file_location("hsr_" + name, ROOT / "tests" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shrink(mp):
    from bench.hsr import hsr_reduce as R

    sapi = helper("test_sapi_smoke")
    for k, v in sapi.SMALL.items():
        mp.setattr(R.base, k, v)
    for k, v in dict(MODULES=2, EXPERTS={"whole": 8, "cut": 4}, TRAINABLE=TRAINABLE, SEEDS=SEEDS, N_TEST=6, UNTRAINED=4, BATCH=4, WARM=1).items():
        mp.setattr(R, k, v)
    whole = R.nmoe.expert_bytes
    mp.setattr(R.nmoe, "expert_bytes", lambda n: whole(n, layers=2, hidden=64, inter=64))
    mp.setattr(R, "launched", lambda out: R.read(out / "launch.json"))          # the pins are the box's; tests/test_hsr.py covers them
    items = sapi.tiny_items()["sql"]
    # Longer questions for some rows, so that a batch of them has padding.
    items = {p: [dict(it, question=it["question"] + " please" * (k % 5 * 3)) for k, it in enumerate(v)] for p, v in items.items()}
    return R, items


def child(name, seed, snapshot, out, fault):
    """One run in its own process, as ``hsr_run`` starts it, with stand-in kernels and a card that only keeps the order of calls."""
    mp = pytest.MonkeyPatch()
    fx = helper("test_lin_measure_smoke")
    for k in fx.KERNELS:
        mp.setitem(sys.modules, k, None)
    import torch

    torch.set_num_threads(2)
    _, items = shrink(mp)
    from bench.hsr import hsr_run
    from bench.sapi import sapi_run

    (out.parent / "items.json").write_text(json.dumps(items))
    seen, environment, answer, bound, losses = [], hsr_run.environment, sapi_run.one_pass, hsr_run.bound, hsr_run.row_losses
    mp.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f: seen.append(f"limit {round(f * CARD)}"))
    mp.setattr(torch.cuda, "memory_reserved", lambda *a: fx.MEM)
    mp.setattr(torch.cuda, "mem_get_info", lambda *a: (CARD - fx.MEM - 5 * 10**8, CARD))

    def prepared(*a):
        environment(*a)
        fx.install_standins(mp)
        fx.install_fused_standin(mp)
        from experts4bit_qlora import train
        main = train.main

        def training():
            main()
            seen.append("trained")
        mp.setattr(train, "DEVICE", "cpu")
        mp.setattr(train, "main", training)

    def answering(*a, **k):
        seen.append("answer")
        if (fault, name) in (("answer", "cut"), ("untrained", "whole")) and seen.count("answer") == 1 + (fault == "untrained"):
            raise torch.cuda.OutOfMemoryError("a stand-in for a full card")
        return answer(*a, **k)

    def reading(torch, model, rows, budget, device):
        """Every row's loss next to the trainer's own reading of that row alone."""
        seen.append("loss")
        out = losses(torch, model, rows, budget, device)
        from experts4bit_qlora import train
        assert any(x != x for x in out) or out == pytest.approx([train.eval_loss(model, [r]) for r in rows], abs=2e-3)
        return out

    def watched(model, which, snap):
        calls = []

        def full(module, args, kwargs):
            if module.training and torch.is_grad_enabled():
                calls.append(1)
                if fault == "step" and len(calls) == 6:                         # the second micro-batch of the second step
                    raise torch.cuda.OutOfMemoryError("a stand-in for the cap")
                if fault == "nan" and len(calls) == 6:
                    with torch.no_grad():
                        for p in sapi_run.params(model).values():
                            p.fill_(float("nan"))
        model.register_forward_pre_hook(full, with_kwargs=True)
        return bound(model, which, snap)
    mp.setattr(hsr_run, "environment", prepared)
    mp.setattr(sapi_run, "one_pass", answering)
    mp.setattr(hsr_run, "bound", watched)
    mp.setattr(hsr_run, "row_losses", reading)
    if fault == "no probes":
        real = torch.nn.utils.clip_grad_norm_
        mp.setattr(hsr_run.Probes, "clip", lambda self, parameters, *a, **k: (self.norms.append([]), self.tokens.append(1), self.seconds.append(0.0),
                                                                             real(parameters, *a, **k))[-1])
    hsr_run.worker(types.SimpleNamespace(model=name, seed=seed, snapshot=snapshot, items=out.parent / "items.json", out=out, device="cpu", cap=6))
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


def rows_of(R, items):
    """The digests the runs have to record, from the encoder itself: the frozen ones are the real tokenizer's."""
    from transformers import AutoTokenizer

    from bench.hsr import hsr_select
    from bench.sapi import sapi_run

    def of(tok, seed):
        n, parts = int(R.settings(seed)["N_TRAIN"]), (hsr_select.ordered(items["train"], seed), items["val"])
        both = [sapi_run.lin._rows_sha256(sapi_run.encode(tok, p, 1024)) for p in parts]
        return {name: {"rows": k, "sha256": d} for name, (d, k) in zip((f"train[:{n}]", f"train[{n}:{n + 64}]"), both)}
    return lambda where: {s: of(AutoTokenizer.from_pretrained(where), s) for s in SEEDS}


def play(tiny, monkeypatch, fault=""):
    """``hsr_run.pairs`` over real processes."""
    R, items = shrink(monkeypatch)
    from bench.hsr import hsr_run

    out, seen, made = tiny / "out", {}, rows_of(R, items)(tiny / "whole")
    monkeypatch.setattr(R, "rows_of", lambda seed: made[seed])
    monkeypatch.setattr(R, "frozen", lambda: {"test": {"ids": [it["id"] for it in items["test"]]}})
    (out / "launch.json").write_text(json.dumps({"schema": R.SCHEMA, "head": "h", "main": "m", "gpu": "g", "gpu_bytes": CARD, "first": SEEDS[0]}))

    def call(who, more, seconds):
        said = start("run", *who.rsplit("-", 1), tiny / who.rsplit("-", 1)[0], out, fault)
        seen[who] = json.loads(said.split("SEEN ")[1])
        return said
    hsr_run.pairs(types.SimpleNamespace(out=out, deadline=time.time() + 1e5, first=SEEDS[0], whole=tiny / "whole", cut=tiny / "cut"), call)
    return R, seen, R.reduce_dirs([out])


def test_the_whole_run(tiny, monkeypatch):
    R, seen, doc = play(tiny, monkeypatch)
    assert "lines" in doc, doc
    # The cut is loaded and trained under the cap, the whole model never; each seed's two runs follow each other, in turn.
    capped, read = [f"limit {R.CAP_BYTES}", "trained", f"limit {CARD}"], ["loss", "answer"]
    assert list(seen) == ["whole-11", "cut-11", "cut-12", "whole-12"]
    assert seen == {"whole-11": ["trained"] + 2 * read, "cut-11": capped + 2 * read, "cut-12": capped + read, "whole-12": ["trained"] + read}
    told = {w: json.loads((tiny / "out" / f"train-{w}.json").read_text()) for w in seen}
    for w, tr in told.items():
        n = 8 if w.startswith("whole") else 4
        assert tr["experts"] == tr["router_rows"] == [n, n] and tr["path"]["trainable_params"] == TRAINABLE[w[:-3]]
        assert tr["memory"]["cap"] == (R.CAP_BYTES if n == 4 else None) and tr["load"]["seconds"] > 0 and tr["load"]["allocated"] == 20 * 2**30
        assert tr["norm_groups"] == ["00-experts", "01-attention", "01-experts"] and len(tr["layer_norms"]) == 4
        for s, each in zip(tr["steps"], tr["layer_norms"]):                     # the parts make up the norm the trainer clipped
            assert sum(x * x for x in each) ** .5 == pytest.approx(s["grad_norm"], rel=1e-2) and 0 < s["probe_s"] < s["wall_s"]
    # The first seed's last adapters stay, beside the evidence and with their digests; nothing else is kept.
    kept = {w: tr["last_adapter"] for w, tr in told.items() if "last_adapter" in tr}
    assert set(kept) == {"whole-11", "cut-11"} and {p.name for p in (tiny / "adapters").iterdir()} == {k["file"] for k in kept.values()}
    import torch
    for w, k in kept.items():
        path, n = tiny / "adapters" / k["file"], sum(t.numel() for t in torch.load(tiny / "adapters" / k["file"], weights_only=True).values())
        assert k == {"file": f"last-{w}.pt", "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} and n == TRAINABLE[w[:-3]]
    # One seed, the same rows and tokens in both models; another seed, another order. (Every step of this small set takes all of it.)
    tokens = {w: [s["tokens"] for s in tr["steps"]] for w, tr in told.items()}
    assert tokens["whole-11"] == tokens["cut-11"] and tokens["cut-12"] == tokens["whole-12"]
    assert told["cut-11"]["rows"] == told["whole-11"]["rows"] != told["cut-12"]["rows"] == told["whole-12"]["rows"]
    assert told["cut-11"]["steps"][0]["micro_losses"] != told["cut-12"]["steps"][0]["micro_losses"]
    free = {m: json.loads((tiny / "out" / "passes" / f"{m}-untrained.json").read_text()) for m in R.MODELS}
    assert all(len(d["rows"]) == R.UNTRAINED for d in free.values()) and doc["untrained"]["cut"]["of"] == R.UNTRAINED
    clock = json.loads((tiny / "out" / "pair-11.json").read_text())
    assert 0 < clock["untrained_s"] < clock["wall_s"] and json.loads((tiny / "out" / "pair-12.json").read_text())["untrained_s"] == 0
    assert doc["lines"]["memory"]["saved"] == 0 and not doc["lines"]["memory"]["ok"]                      # the stood-in card reads alike


def test_the_probes_change_nothing_that_is_trained(tiny, monkeypatch):
    """The adapter with both probes on and with neither: the same bytes, the same losses."""
    _, items = shrink(monkeypatch)
    docs = []
    for k, fault in enumerate(("", "no probes")):
        out = tiny / f"probe{k}"
        (out / "passes").mkdir(parents=True)
        start("run", "cut", 12, tiny / "cut", out, fault)
        docs.append(json.loads((out / "train-cut-12.json").read_text()))
    with_, without = docs
    assert with_["layer_norms"][0] and not without["layer_norms"][0]
    assert with_["adapter_sha256"] == without["adapter_sha256"] and with_["validation"] == without["validation"]
    assert [(s["loss"], s["grad_norm"]) for s in with_["steps"]] == [(s["loss"], s["grad_norm"]) for s in without["steps"]]


def test_a_run_that_ends_in_nonsense_is_read_to_the_end(tiny, monkeypatch):
    """An adapter that is not a number is a result: the process must not fail on it, or the pair would be run again. Nor when the last
    adapter cannot be kept."""
    R, items = shrink(monkeypatch)
    (tiny / "adapters").write_text("in the way")
    start("run", "cut", 11, tiny / "cut", tiny / "out", "nan")
    told = json.loads((tiny / "out" / "train-cut-11.json").read_text())
    assert [s["loss"] == "nan" for s in told["steps"]] == [False, True, True, True] and told["reload_validation"] == 0.0
    assert set(told["last_adapter"]) == {"failed"}
    assert set(json.loads((tiny / "out" / "loss-cut-11.json").read_text())["rows"]) == {"nan"}
    assert all(isinstance(x, float) for x in json.loads((tiny / "out" / "loss-cut-untrained.json").read_text())["rows"])
    made = rows_of(R, items)(tiny / "cut")
    monkeypatch.setattr(R, "rows_of", lambda seed: made[seed])
    ids = [it["id"] for it in items["test"]]
    assert not R.trained(tiny / "out", "cut", 11)["finite"] and len(R.answers(tiny / "out", "cut-11", ids)["rows"]) == 6
    assert all(x != x for x in R.losses(tiny / "out", "cut-11", ids))


def test_a_run_that_does_not_fit_stops_there(tiny, monkeypatch):
    R, seen, doc = play(tiny, monkeypatch, "step")
    assert doc["verdict"] == "NO_FIT" and doc["boxes"][0]["stop"]["said"].startswith("NoFit: [oom] step 2: halving TOKEN_BUDGET"), doc
    assert doc["boxes"][0]["stop"]["during"] == "training"
    assert seen == {"whole-11": []}                                             # no smaller budget, no answers, no second run
    assert {p.name for p in (tiny / "out").rglob("*.json")} == {"launch.json", "stop.json"}


@pytest.mark.parametrize("fault, model", [("answer", "cut"), ("untrained", "whole")])
def test_a_test_that_does_not_fit_stops_there_too(tiny, monkeypatch, fault, model):
    """Memory that runs out while the test is answered is the same result, and the pair is not run again."""
    R, seen, doc = play(tiny, monkeypatch, fault)
    stop = doc["boxes"][0]["stop"]
    assert doc["verdict"] == "NO_FIT" and doc["boxes"][0]["void_pair"] == 11 and not doc["pairs"], doc
    assert (stop["model"], stop["during"], stop["memory"]["cap"]) == (model, "test", None) and "a stand-in for a full card" in stop["said"]
    assert list(seen) == ["whole-11", "cut-11"][:1 + (model == "cut")]


def test_the_wrong_model_is_refused(tiny):
    with pytest.raises(AssertionError, match="not the whole model"):
        start("run", "whole", 11, tiny / "cut", tiny / "out", "")
    assert not list((tiny / "out").rglob("*.json"))


def test_the_launch_check(tiny, monkeypatch):
    """The real check on the tiny snapshots: the digests of the rows are the ones a run records, and foreign settings are refused."""
    R, items = shrink(monkeypatch)
    from bench.hsr import hsr_run

    (tiny / "items.json").write_text(json.dumps(items))
    args = types.SimpleNamespace(whole=tiny / "whole", cut=tiny / "cut", items=tiny / "items.json", first=SEEDS[0])
    for k in hsr_run.sapi.lin.foreign_env({}):                                  # the test suite's own switches (tests/conftest.py)
        monkeypatch.delenv(k)
    monkeypatch.setattr(hsr_run, "stack", lambda: {"head": "h"})
    monkeypatch.setattr(hsr_run.rct, "cap_holds", lambda t: {"seen": True})
    doc = hsr_run.launch(args)
    assert doc["head"] == "h" and doc["cap"] == {"seen": True} and {k: v["revision"] for k, v in doc["snapshots"].items()} == {"whole": "whole", "cut": "cut"}
    want = {str(s): d for s, d in rows_of(R, items)(tiny / "whole").items()}
    assert doc["rows"] == want and want["11"] != want["12"]
    monkeypatch.setenv("LR", "1e-3")
    with pytest.raises(R.base.Void, match="foreign training settings: .*LR"):
        hsr_run.launch(args)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        where = Path(sys.argv[2])
        helper("test_nmoe_smoke").build(where)
        from bench.nmoe import nmoe_cut
        nmoe_cut.cut(where / "original", where / "cut", where / "razor.json", 4)
        (where / "original").rename(where / "whole")
    else:
        child(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6])

"""Lane OFP's kit (bench/ofp): the reducer's rules on made-up records, each beside a change that must flip it, the arms'
bindings, and the box scripts as real processes on tiny CPU models (never a reading)."""
import copy
import json
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OFP = os.path.join(ROOT, "bench", "ofp")
sys.path.insert(0, OFP)
import ofp_common as C  # noqa: E402
import ofp_reduce as R  # noqa: E402
import ofp_sustain  # noqa: E402

GB = 10 ** 9


def long_record(slope=0.0, cycles=30, size=4, noise=0.0, clock_late=2500, leak=0, rss=0):
    steps = []
    for s in range(cycles * size):
        c = s // size
        wall = (2.0 + s % size) * (1 + slope * c / cycles) * (1 + (noise if c % 2 else 0))
        r = {"wall_s": wall, "pos": s % size, "cycle": c, "allocated_after": GB + leak * c, "rss_anon_bytes": GB + rss * c}
        if s % size == size - 1:
            r["gpu"] = {"sm_mhz": 2500 if c < cycles // 2 else clock_late}
        steps.append(r)
    return {"smoke": False, "cycle": size, "long": steps, "binding": []}


@pytest.mark.parametrize("kw,verdict", [
    ({}, "HOLDS"), ({"slope": 0.012}, "HOLDS"), ({"slope": 0.05}, "UNCLEAR"), ({"slope": 0.12}, "SLOWS"),
    ({"slope": 0.12, "clock_late": 2200}, "UNTESTED"), ({"noise": 0.05}, "UNTESTED"), ({"cycles": 8}, "UNTESTED")])
def test_q1_sustained(kw, verdict):
    assert R.q1_sustained(long_record(**kw))["verdict"] == verdict


def test_q1_compares_equal_content():
    """Positions differ 2.5-fold in time. A cut inside a cycle would mix them; whole cycles are required."""
    rec = long_record()
    rec["long"] = rec["long"][:-1]
    assert R.q1_sustained(rec)["verdict"] == "UNTESTED"


def test_q1_memory_binding_and_smoke():
    assert R.q1_sustained(long_record())["memory"] == "FLAT"
    assert R.q1_sustained(long_record(leak=1 << 20))["memory"] == "GROWS"
    assert R.q1_sustained(long_record(rss=16 << 20))["memory"] == "GROWS"
    assert R.q1_sustained({**long_record(), "binding": ["lm1 made 3 exact-row copies"]})["verdict"] == "VOID"
    assert R.q1_sustained({**long_record(), "smoke": True})["verdict"] == "UNTESTED"
    assert R.q1_sustained(None)["verdict"] == "UNTESTED"


def cell(arm="lm1", tokens=4096, shipped=9 * GB, terms=12 * GB, group=17 * GB, peak=10 * GB, **kw):
    c = {"arm": arm, "tokens": tokens, "estimate": {"shipped": shipped, "terms": terms, "group": group}, **kw}
    if peak:
        c["measured"] = {"peak_requested": peak}
    return c


def verdicts(cells):
    return {k: v["verdict"] for k, v in R.q2_peak({"smoke": False, "cells": cells, "device_total": 32 * GB}).items()}


def test_q2_peak():
    assert verdicts([cell()]) == {"shipped": "SHORT", "terms": "COVERS", "group": "COVERS"}
    assert verdicts([cell(peak=8 * GB), cell(peak=13 * GB)]) == {"shipped": "SHORT", "terms": "SHORT", "group": "COVERS"}
    assert verdicts([cell(peak=8 * GB)]) == dict.fromkeys(("shipped", "terms", "group"), "COVERS")
    assert set(verdicts([cell(peak=0)]).values()) == {"UNTESTED"}                      # a CPU's zero peak never covers
    assert set(verdicts([cell(peak=8 * GB), cell(peak=None, oom="x")]).values()) == {"SHORT"}
    assert verdicts([cell(peak=8 * GB), cell(peak=None, oom="x", group=31 * GB)])["group"] == "UNTESTED"
    assert set(verdicts([cell(binding="no staging recorded")]).values()) == {"VOID"}


def decode_child(saving, tokens=(1, 2), miss=5):
    def run(name, first, m, tk=tokens):
        return {"name": name, "prompt_s": 1.0, "token_s": [0.1 + first / 8] * 8 + [0.1] * 4, "misses": m, "tokens": list(tk)}
    return {"kind": "decode", "arm": "warm", "runs": [run("first_use", 5, 9, (1, 2)), run("empty", saving, 9, (1, 2)),
                                                      run("same_prompt", 0, miss), run("other_prompt", saving / 2, 7)]}


@pytest.mark.parametrize("child,verdict", [
    (decode_child(0.05), "NOT_WORTH_BUILDING"), (decode_child(0.2), "WORTH_BUILDING"), (decode_child(0.2, tokens=(1, 3)), "VOID"),
    (decode_child(0.2, miss=9), "VOID"), ({**decode_child(0.2), "arm": "fill"}, "UNTESTED")])
def test_q3_warmup(child, verdict):
    assert R.q3_cold({"smoke": False, "children": [child]})["warmup"]["verdict"] == verdict


def test_q4():
    c = dict.fromkeys(("rows", "prefill_share", "decode_share", "prefill_hook_cost", "decode_hook_cost"))
    assert R.q4_gdn({"smoke": False, "quantized_in_mixer": 0, "cells": [c]})["verdict"] == "NOTHING_TO_FUSE"
    assert R.q4_gdn({"smoke": False, "quantized_in_mixer": 30, "cells": [c]})["verdict"] == "BOUNDARY_EXISTS"


def test_bindings_and_levers(monkeypatch):
    r = {"arm": "stock_exact", "by_policy": {"sync": 4}, "stagings": 4}
    assert C.binding_error(r, True) and not C.binding_error({**r, "by_policy": {"routed": 4}}, True)
    assert C.binding_error({**r, "arm": "stock_full", "by_policy": {"routed": 1}}, True)
    assert not C.binding_error({**r, "arm": "lm1"}, True) and C.binding_error({**r, "arm": "lm1", "stagings": 0}, True)
    assert C.refuse_levers({"E4B_BACKWARD_PREFETCH": "0", "E4B_OFFLOAD_STATS": "1", "PATH": ""}) == ["E4B_BACKWARD_PREFETCH"]
    monkeypatch.setenv(C.EXACT, "1")
    with C.arm_env("stock_full"):
        assert os.environ[C.EXACT] == "0"
    with C.arm_env("stock_exact"):
        assert C.EXACT not in os.environ
    assert os.environ[C.EXACT] == "1"
    monkeypatch.setattr(C, "exact_available", lambda: False)
    assert C.arms_here(("stock_full", "stock_exact")) == (["stock_full"], ["stock_exact"])


def test_split_wall_and_packing():
    iv = [(0, 4 * GB, False), (2 * GB, 6 * GB, True)]                                  # a copy overlapped by a kernel
    assert ofp_sustain.split_wall(iv, 10.0) == {"kernel_s": 4.0, "copy_only_s": 2.0, "idle_s": 4.0}
    mbs = C.packed([([1, 2, 3], [-100, 2, 3])], 4, 3)
    assert C.tokens_of(mbs) == [8, 8, 8] and mbs[0][0] == ([1, 2, 3, 1], [-100, 2, 3, -100])


# ------------------------------------------------------------------------------------------------- the rehearsal --

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from test_bix_kit import _tiny_checkpoint
    torch.set_num_threads(2)
    d = tmp_path_factory.mktemp("ofp")
    (d / "tiny").mkdir()
    _tiny_checkpoint(str(d / "tiny"))
    r, w = random.Random(3), "the cat sat on a mat and ran to town for some bread".split()
    (d / "data.json").write_text(json.dumps([{"instruction": " ".join(r.choice(w) for _ in range(r.randint(3, 9))), "input": "",
                                              "output": " ".join(r.choice(w) for _ in range(r.randint(3, 14)))}
                                             for _ in range(60)]))
    return d


def box(tiny, script, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env.update(PYTHONPATH=ROOT, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    r = subprocess.run([sys.executable, os.path.join(OFP, script), "--smoke", "--model", str(tiny / "tiny"), "--data",
                        str(tiny / "data.json"), "--outdir", str(tiny / "out"), *args], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]


def test_rehearse_sustain(tiny):
    box(tiny, "ofp_sustain.py", "--steps", "8", "--cycle", "4", "--packed-row", "32")
    d = json.loads((tiny / "out" / "sustain.json").read_text())
    assert [r["pos"] for r in d["long"]] == [0, 1, 2, 3] * 2 and len({r["loss"] for r in d["long"]}) == 8
    assert {r["shape"] for r in d["where"]} == {"fixture", "packed"} and d["where"][-1]["tokens"] == [64] * 4
    losses = {(r["shape"], r["arm"]): r["loss"] for r in d["where"]}                  # every arm trains the same step
    assert losses["packed", "stock_full"] == pytest.approx(losses["packed", "lm1"], rel=1e-6)


def test_rehearse_peak(tiny):
    box(tiny, "ofp_peak.py", "--rows", "32", "64")
    d = json.loads((tiny / "out" / "peak.json").read_text())
    assert [c["tokens"] for c in d["cells"]][-1] == 128 and {"stock_full", "lm1", "lm4"} <= {c["arm"] for c in d["cells"]}
    for c in d["cells"]:
        e = c["estimate"]
        assert e["shipped"] == e["terms"] == e["group"] if c["arm"].startswith("stock") else e["shipped"] < e["terms"] <= e["group"]
    v = copy.deepcopy(R.reduce({"peak": d}))
    assert v["q2"]["shipped"]["verdict"] == "UNTESTED"


@pytest.mark.parametrize("kind,args", [("train", ("--steps", "4")), ("decode", ("--new-tokens", "6", "--prompt-tokens", "24"))])
def test_rehearse_cold_child(tiny, kind, args):
    box(tiny, "ofp_cold.py", "--child", kind, "--label", "t", *args)
    d = json.loads((tiny / "out" / f"cold_{kind}_t.json").read_text())
    if kind == "train":
        assert len(d["steps"]) == 4 and d["guard_step"]["wall_s"] > 0
    else:
        r = {x["name"]: x for x in d["runs"]}
        assert r["same_prompt"]["misses"] < r["empty"]["misses"] and r["same_prompt"]["tokens"] == r["empty"]["tokens"]

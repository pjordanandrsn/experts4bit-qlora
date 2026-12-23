"""Lane OFP's kit (bench/ofp): the reducer's rules on made-up records, each beside a change that must flip it, the arms'
bindings, and the box scripts as real processes on tiny CPU models (never a reading)."""
import copy
import json
import os
import random
import re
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
NAN, INF = float("nan"), float("inf")


def long_record(slope=0.0, noise=0.0, clock_late=2500, leak=0, rss=0):
    """A made-up run of the registered 480 steps; positions differ 2.5-fold in time, as real micro-batches do."""
    steps = []
    for s in range(480):
        c, pos = s // 16, s % 16
        wall = (2.0 + pos / 5) * (1 + slope * c / 30) * (1 + (noise if c % 2 else 0))
        r = {"arm": "lm1", "step": s, "pos": pos, "cycle": c, "wall_s": wall, "allocated_after": GB + leak * c,
             "rss_anon_bytes": GB + rss * c}
        if pos == 15:
            r["gpu"] = {"sm_mhz": 2500 if c < 15 else clock_late}
        steps.append(r)
    return {"smoke": False, "cycle": 16, "long": steps, "binding": []}


@pytest.mark.parametrize("kw,verdict", [
    ({}, "HOLDS"), ({"slope": 0.012}, "HOLDS"), ({"slope": 0.05}, "UNCLEAR"), ({"slope": 0.12}, "SLOWS"),
    ({"slope": 0.12, "clock_late": 2200}, "UNTESTED"), ({"slope": 0.12, "clock_late": NAN}, "UNTESTED"), ({"noise": 0.05}, "UNTESTED")])
def test_q1_sustained(kw, verdict):
    v = R.reduce({"sustain": long_record(**kw)})
    assert v["q1_sustained"]["verdict"] == verdict and v["gate"]["S"] == "OK"         # read whole, whatever the verdict


def _cut(n):
    return lambda r: r.update(long=r["long"][:n])


def _step(i, **kw):
    return lambda r: r["long"][i].update(kw)


def _retime(size):
    def f(r):
        r["cycle"] = size
        for x in r["long"]:
            x.update(pos=x["step"] % size, cycle=x["step"] // size)
    return f


@pytest.mark.parametrize("damage", [
    _cut(479), _cut(12 * 16), _cut(0), lambda r: r["long"].extend(r["long"][:16]), lambda r: r.pop("long"), lambda r: r.pop("binding"),
    lambda r: r.update(binding=None), lambda r: r.pop("smoke"), _retime(8), _retime(4), lambda r: r.update(cycle=8), _step(7, wall_s=-2.0), _step(7, wall_s=0),
    _step(7, wall_s=NAN), _step(7, wall_s=INF), _step(7, wall_s=True), _step(7, wall_s="2"), _step(7, wall_s=None),
    lambda r: r["long"].__setitem__(7, None), _step(300, arm="lm4"), _step(300, step=299), _step(300, pos=0), _step(300, cycle=2)])
def test_q1_damaged_or_short_runs_are_not_read(damage):
    rec = long_record()
    damage(rec)
    v = R.reduce({"sustain": rec})
    assert v["q1_sustained"]["verdict"] == "UNTESTED" and v["gate"]["S"].startswith("INCOMPLETE")


def test_q1_memory_and_binding():
    mem = lambda rec: R.q1_sustained(rec)["memory"]  # noqa: E731
    assert mem(long_record()) == "FLAT" and mem(long_record(leak=1 << 20)) == "GROWS" == mem(long_record(rss=16 << 20))
    for i, key in ((479, "allocated_after"), (20, "allocated_after"), (479, "rss_anon_bytes"), (31, "rss_anon_bytes")):
        for x in (NAN, -1, 0, None, True, INF):
            rec = long_record()
            rec["long"][i][key] = x
            assert mem(rec) == "UNTESTED" and R.q1_sustained(rec)["verdict"] == "HOLDS", (i, key, x)
    v = R.reduce({"sustain": {**long_record(), "binding": ["lm1: copies by policy {}"]}})
    assert v["q1_sustained"]["verdict"] == "VOID" and v["gate"]["S"].startswith("VOID")
    for rec in ({**long_record(), "smoke": True}, None):
        assert R.reduce({"sustain": rec})["gate"]["S"].startswith("INCOMPLETE")


def test_q1_where_leaves_out_rows_that_were_not_their_arm():
    row = {"shape": "packed", "kind": "timed", "staged_bytes": 100, "binding": None}
    rows = [{**row, "arm": "stock_full", "wall_s": 4.0}, {**row, "arm": "stock_exact", "wall_s": 3.0, "staged_bytes": 40}]
    assert R.q1_where({"where": rows})["packed"]["exact_over_full"] == {"wall_s": 0.75, "staged_bytes": 0.4}
    for kw in ({"binding": "stock_exact: copies by policy"}, {"wall_s": NAN}, {"wall_s": -1.0}):
        t = R.q1_where({"where": rows + [{**rows[1], "wall_s": 99.0, **kw}]})
        assert t["packed"]["exact_over_full"]["wall_s"] == 0.75 and len(t["dropped"]) == 1
    assert len(R.q1_where({"where": [{k: v for k, v in rows[0].items() if k != "binding"}]})["dropped"]) == 1
    split = {"kernel_s": 1.0, "copy_only_s": 1.0, "idle_s": 0.0}
    prof = {**rows[0], "kind": "profiled", **split}
    assert R.q1_where({"where": rows + [prof]})["packed"]["stock_full"]["idle_s"] == 0.0
    for r in (None, "x", [], {}, {**rows[0], "arm": 3}, {**rows[0], "shape": None}, {**rows[0], "kind": "x"}, {**rows[0], "staged_bytes": NAN},
              {**rows[0], "staged_bytes": "5"}, {**prof, "kernel_s": NAN}, {k: v for k, v in prof.items() if k != "idle_s"}):
        t = R.q1_where({"where": rows + [r]})
        assert len(t["dropped"]) == 1 and t["packed"]["stock_full"]["n"] == 1, r
    assert R.q1_where({"where": "x"}) == {"dropped": []} == R.q1_where(None)
    # a wrong exact-row row never voids the long run, which it does not enter
    assert R.reduce({"sustain": {**long_record(), "where": [{**rows[1], "binding": "wrong"}]}})["gate"]["S"] == "OK"


def peak_record(peak=10 * GB, shipped=9 * GB, terms=12 * GB, group=17 * GB, **kw):
    """The twelve registered cells, all alike, plus the exact-row ones; the shipped estimate is short in each."""
    cells = [{"arm": a, "row_tokens": t // 2, "tokens": t, "estimate": {"shipped": shipped, "terms": terms, "group": group},
              "measured": {"arm": a, "peak_requested": peak, "peak_alloc": peak + 10 ** 7, "peak_reserved": peak + 10 ** 8},
              "binding": None} for t in R.P_TOKENS for a in ("stock_full", "stock_exact", "lm1", "lm4")]
    return {"smoke": False, "device_total": 32 * GB, "cells": cells, **kw}


def verdicts(rec):
    v = R.q2_peak(rec)
    return {k: v[k]["verdict"] for k in R.ESTIMATES}


def p_gate(rec):
    return R.reduce({"peak": rec})["gate"]["P"]


ALL = dict.fromkeys(("shipped", "terms", "group"))


def test_q2_peak():
    assert verdicts(peak_record()) == {"shipped": "SHORT", "terms": "COVERS", "group": "COVERS"} and p_gate(peak_record()) == "OK"
    assert verdicts(peak_record(peak=9 * GB))["shipped"] == "COVERS"                        # equal is covered
    rec = peak_record(peak=8 * GB)
    assert verdicts(rec) == dict.fromkeys(ALL, "COVERS")
    rec["cells"][-1]["measured"]["peak_requested"] = 9 * GB + 1                             # one short cell decides
    rec["cells"][-1]["measured"]["peak_alloc"] = rec["cells"][-1]["measured"]["peak_reserved"] = 9 * GB + 2
    assert R.q2_peak(rec)["shipped"]["short"] == ["lm4@4096"] and verdicts(rec)["terms"] == "COVERS"


def test_q2_only_the_registered_cells_decide():
    rec = peak_record(peak=8 * GB)
    for c in rec["cells"]:
        if c["arm"] == "stock_exact":
            c["measured"] = {"arm": "stock_exact", "peak_requested": 20 * GB, "peak_alloc": 20 * GB, "peak_reserved": 20 * GB}
    assert verdicts(rec) == dict.fromkeys(ALL, "COVERS") and p_gate(rec) == "OK"            # REPORTING: no verdict moves
    assert R.q2_peak(rec)["reporting"] == {f"stock_exact@{t}": -11 * GB for t in R.P_TOKENS}
    rec["cells"][1]["binding"] = "stock_exact: copies by policy {'sync': 383, 'routed': 1}"
    assert p_gate(rec) == "OK" and R.q2_peak(rec)["reporting"]["stock_exact@512"].startswith("stock_exact: copies")
    without = {**rec, "cells": [c for c in rec["cells"] if c["arm"] != "stock_exact"]}
    assert verdicts(without) == dict.fromkeys(ALL, "COVERS") and p_gate(without) == "OK"
    for drop in range(12):                                                                  # every registered cell is needed
        r = {**without, "cells": without["cells"][:drop] + without["cells"][drop + 1:]}
        assert verdicts(r) == dict.fromkeys(ALL, "UNTESTED") and "missing" in p_gate(r)


def _peak(x, key="peak_requested"):
    return lambda r: r["cells"][-1]["measured"].update({key: x})


def _cell(**kw):
    return lambda r: r["cells"][-1].update(kw)


def _only(key, value):
    """The last cell without a measurement, and with ``key`` in its place."""
    return lambda r: (r["cells"][-1].pop("measured"), r["cells"][-1].pop("binding"), r["cells"][-1].update({key: value}))


@pytest.mark.parametrize("damage", [
    *(_peak(x) for x in (NAN, INF, -INF, -8 * GB, 0, True, 1, None, "8", 8e9, 20 * GB)), _peak(NAN, "peak_alloc"), _peak(1, "peak_alloc"),
    _peak(None, "peak_reserved"), _peak(1, "peak_reserved"), _peak(9 * GB, "peak_alloc"), _peak(5 * GB),
    lambda r: r["cells"][-1]["measured"].update(dict.fromkeys(("peak_requested", "peak_alloc", "peak_reserved"), 10 ** 6)),
    lambda r: r["cells"][-1]["measured"].pop("peak_requested"),
    _peak("lm1", "arm"), lambda r: r["cells"][-1]["measured"].pop("arm"), _cell(row_tokens=1024), _cell(row_tokens=None),
    _cell(row_tokens=2048.0), _cell(tokens=2048), _cell(tokens=4096.0), _cell(arm="lm1"), _cell(measured=None), _cell(measured=[]),
    lambda r: r["cells"][-1].pop("binding"), lambda r: r["cells"][-1].pop("measured"), lambda r: r["cells"].append(dict(r["cells"][-1])),
    lambda r: r["cells"].append({**r["cells"][-1], "measured": {**r["cells"][-1]["measured"], "peak_requested": 9 * GB + 1}}),
    _cell(skipped="after an out-of-memory error"), _cell(oom=None), _cell(oom="out of memory"), _cell(oom=""), _only("oom", None),
    _only("oom", " "), _only("oom", True), _only("skipped", "after an out-of-memory error"), _cell(tokens="4096"), _cell(arm=["lm4"]),
    lambda r: r["cells"][-2].update(tokens="4096", arm="lm4") or r["cells"].pop(), _peak(33 * GB, "peak_reserved"),
    lambda r: r.pop("cells"), lambda r: r.update(cells=[]), lambda r: r.update(cells={"a": 1}), lambda r: r.update(cells=5), lambda r: r["cells"].append(None),
    lambda r: r["cells"].append("x"), lambda r: r.pop("device_total"), lambda r: r.update(device_total=NAN), lambda r: r.pop("smoke"),
    lambda r: r.update(smoke=True)])
def test_q2_a_damaged_cell_is_unread(damage):
    """Neither COVERS nor SHORT, for any of the three estimates, and the box does not go on."""
    rec = peak_record(peak=8 * GB)
    damage(rec)
    assert verdicts(rec) == dict.fromkeys(ALL, "UNTESTED") and p_gate(rec).startswith("INCOMPLETE")


@pytest.mark.parametrize("arm", ["lm4", "stock_exact"])
def test_q2_a_cell_recorded_twice_is_named(arm):
    rec = peak_record(peak=8 * GB)
    rec["cells"].append(dict(next(c for c in rec["cells"] if c["arm"] == arm and c["tokens"] == 4096)))
    v = R.q2_peak(rec)
    assert {**v["unread"], **v["reporting"]}[f"{arm}@4096"] == "recorded 2 times"


@pytest.mark.parametrize("x", [NAN, INF, -INF, 0, -1, True, None, "9", 9e9])
def test_q2_a_damaged_estimate_is_unread(x):
    for n in ALL:
        rec = peak_record(peak=8 * GB)
        rec["cells"][-1]["estimate"][n] = x
        assert verdicts(rec) == {**dict.fromkeys(ALL, "COVERS"), n: "UNTESTED"} and p_gate(rec).startswith("INCOMPLETE")
    for whole in ("bad", ["shipped"], None, 9 * GB, x):
        rec["cells"][-1]["estimate"] = whole
        assert verdicts(rec) == dict.fromkeys(ALL, "UNTESTED") and p_gate(rec).startswith("INCOMPLETE")
    rec["cells"][-1].pop("estimate")
    assert verdicts(rec) == dict.fromkeys(ALL, "UNTESTED") and p_gate(rec).startswith("INCOMPLETE")


@pytest.mark.parametrize("kw", [{"estimate": "bad"}, {"estimate": None}, {"tokens": "4096"}, {"tokens": None}, {"arm": None}, {"measured": "x"},
                                {"oom": None}, {"row_tokens": "2048"}])
def test_q2_a_damaged_reporting_cell_moves_no_verdict(kw):
    rec = peak_record(peak=8 * GB)
    rec["cells"][-3].update(kw)
    v = R.q2_peak(rec)
    assert verdicts(rec) == dict.fromkeys(ALL, "COVERS") and p_gate(rec) == "OK" and type(v["reporting"]["stock_exact@4096"]) is str


def test_q2_an_out_of_memory_error_ends_the_part():
    """Only a real one, once, and with everything after it skipped: anything else is no record of this script's."""
    skip = {"skipped": "after an out-of-memory error"}

    def rec(states):
        r = peak_record(peak=8 * GB)
        for c, s in zip(r["cells"][-len(states):], states):
            if s != "read":
                del c["measured"], c["binding"]
                c.update({"oom": "CUDA out of memory"} if s == "oom" else skip)
        return r
    for ok in (["oom"], ["oom", "skip"], ["oom", "skip", "skip", "skip"], ["read", "oom", "skip"]):
        assert p_gate(rec(ok)) == "OK" and verdicts(rec(ok))["shipped"] == "SHORT", ok
    for bad in (["oom", "read"], ["oom", "read", "skip"], ["skip"], ["skip", "oom"], ["oom", "oom"], ["skip", "read"], ["oom", "skip", "read"]):
        assert p_gate(rec(bad)).startswith("INCOMPLETE") and verdicts(rec(bad)) == dict.fromkeys(ALL, "UNTESTED"), bad
    for damage in (lambda c: c.insert(-1, {"oom": "CUDA out of memory"}), lambda c: c.insert(-1, {**c[-2], "arm": "other"}),
                   lambda c: c[-2].update(arm="other"), lambda c: c[-2].update(tokens="4096"), lambda c: c[-2].update(row_tokens=2048.0),
                   lambda c: c[-2].update(row_tokens=1024), lambda c: c[-2].update(tokens=8192, row_tokens=4096), lambda c: c.pop(-2),
                   lambda c: c[-3].update(tokens=4096.0), lambda c: c[-3].pop("arm"), lambda c: c.pop(1), lambda c: c.pop(),
                   lambda c: c.append(dict(c[-1])), lambda c: c.reverse(), lambda c: c.insert(0, c.pop(1))):
        r = rec(["oom", "skip"])                                 # the error must be a known cell's, in the script's own list
        damage(r["cells"])
        assert p_gate(r).startswith("INCOMPLETE") and verdicts(r) == dict.fromkeys(ALL, "UNTESTED")
    r = rec(["oom", "skip"])                                     # the same without #2319: no exact-row cells, and none missing
    r["cells"] = [c for c in r["cells"] if c["arm"] != "stock_exact"]
    assert p_gate(r) == "OK" and verdicts(r)["shipped"] == "SHORT"
    r = rec(["read", "read", "skip"])                            # a made-up error on a measured reporting cell admits no skipped one
    r["cells"][-3]["oom"] = None
    assert p_gate(r).startswith("INCOMPLETE") and verdicts(r) == dict.fromkeys(ALL, "UNTESTED")


def test_q2_out_of_memory_and_binding():
    rec = peak_record(peak=8 * GB, group=30 * GB)
    last = rec["cells"][-1]
    del last["measured"], last["binding"]
    last["oom"] = "out of memory"                                # 9 and 12 of 32 GB said it fits; 30 did not
    assert verdicts(rec) == {"shipped": "SHORT", "terms": "SHORT", "group": "UNTESTED"} and p_gate(rec) == "OK"
    before = rec["cells"][-2]
    del before["measured"], before["binding"]
    before["skipped"] = "after an out-of-memory error"
    assert p_gate(rec).startswith("INCOMPLETE")                  # skipped before the error: not what the script does
    last["arm"], before["arm"] = before["arm"], last["arm"]
    rec["cells"][-2:] = [last, before]
    assert p_gate(rec) == "OK" and R.q2_peak(rec)["shipped"]["unread"] == ["lm4@4096"]
    for total in (NAN, None, 0, True):                           # no card size: an out-of-memory error reads nothing
        assert verdicts({**rec, "device_total": total}) == dict.fromkeys(ALL, "UNTESTED")
    rec["cells"][0]["binding"] = "stock_full: copies by policy {'routed': 3}"
    assert verdicts(rec) == dict.fromkeys(ALL, "VOID") and p_gate(rec).startswith("VOID")


def test_the_registered_estimates():
    """The plan's table, the reducer's copy and the estimator agree, under the setting the box runs with."""
    text = open(os.path.join(OFP, "OFP-PREREG.md")).read()
    rows = {int(m[0].replace(",", "")): m[1:] for m in re.findall(r"^\| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", text, re.M)}
    assert rows == {t: tuple(f"{x / 1e9:.3f}" for x in v) for t, v in R.FROZEN.items()}
    setting = re.search(r"CUBLAS_WORKSPACE_CONFIG=(\S+)", open(os.path.join(OFP, "ofp_run.sh")).read()).group(1)
    assert setting == ":4096:8" and f"`CUBLAS_WORKSPACE_CONFIG={setting}`" in text
    rec = peak_record(peak=8 * GB)
    for c in rec["cells"]:
        c["estimate"] = R.frozen(c["arm"], c["tokens"])
    assert R.q2_peak(rec)["estimates_as_registered"] is True
    rec["cells"][0]["estimate"]["shipped"] -= 50_069_504
    assert R.q2_peak(rec)["estimates_as_registered"] is False


def test_the_estimator_reads_the_boxs_setting(monkeypatch):
    pytest.importorskip("transformers")
    from transformers import AutoConfig

    from experts4bit_qlora.arch.topology import describe_moe
    import ofp_peak
    topo = describe_moe(AutoConfig.from_pretrained(os.path.join(ROOT, "tests", "fixtures", "topology_controls", "qwen3-30b-a3b")))
    kw = {"cc": (12, 0), "torch_version": "2.8.0"}
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for k in ("NF4_QLORA_COMPACT_BUCKETS", "NF4_QLORA_PAD_BUCKETS_LADDER"):
        monkeypatch.delenv(k, raising=False)
    ofp_peak._ESTIMATES.clear()
    assert ofp_peak.predict(topo, 512, "lm1", **kw) == R.frozen("lm1", 512)
    # what the plan says of the kernel: the registered figure with 0.52.0 priced, this much more without
    for tokens, more in ((2048, (0, 0, 402_653_184)), (4096, (201_326_592, 201_326_592, 805_306_368))):
        more = dict(zip(("shipped", "terms", "group"), (0, 0, 0) if C.release_priced() else more))
        assert ofp_peak.predict(topo, tokens, "lm4", **kw) == {k: v + more[k] for k, v in R.frozen("lm4", tokens).items()}
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
    ofp_peak._ESTIMATES.clear()
    assert R.FROZEN[512][0] - ofp_peak.predict(topo, 512, "stock_full", **kw)["shipped"] == 50_069_504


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


def bound(arm, by, consumed=None, on_cuda=True):
    links = 47 if arm.startswith("lm") else 0
    return C.binding_error({"arm": arm, "layers": 48, "micro_batches": 4, "by_policy": by,
                            "bpf": {"consumed": links if consumed is None else consumed}}, on_cuda) is None


def test_binding():
    for arm in ("lm1", "lm4"):
        assert bound(arm, {"sync": 48, "prefetch": 47}) and bound(arm, {"sync": 49, "prefetch": 47})
        for by in ({"sync": 96}, {"sync": 95}, {}, None, {"prefetch": 95}, {"sync": 49, "prefetch": 46}, {"sync": 47, "prefetch": 47},
                   {"sync": 336, "prefetch": 47}, {"sync": 48, "prefetch": 47, "routed": 1}):
            assert not bound(arm, by), (arm, by)
        assert not bound(arm, {"sync": 48, "prefetch": 47}, consumed=0) and not bound(arm, {}, consumed=0, on_cuda=False)
    assert bound("stock_full", {"sync": 380}) and bound("stock_full", {"sync": 381})
    for by in ({"sync": 379}, {"sync": 385}, {"sync": 380, "routed": 1}, {"sync": 192, "prefetch": 188}, {}, {"routed": 380}):
        assert not bound("stock_full", by), by
    assert bound("stock_exact", {"routed": 380}) and not bound("stock_exact", {"routed": 1, "sync": 383})
    assert not bound("stock_exact", {"sync": 380}) and not bound("stock_exact", {"routed": 191}) and not bound("stock_exact", {})
    assert not bound("stock_full", {"sync": 380}, consumed=47)


@pytest.mark.parametrize("lane", ["bix", "bxs"])
def test_binding_against_committed_records(lane):
    """Every recorded presentation of the default step passes as lm1 / lm4; every one with prefetch off fails."""
    d = json.load(open(os.path.join(ROOT, "bench", lane, "receipts", f"{lane}-5090-1", "speed.json")))
    n = {"bpfx": 0, "off": 0}
    for s in d["steps"]:
        for p in s["presentations"]:
            if p["arm"][:-1] in n:
                n[p["arm"][:-1]] += 1
                assert bound("lm" + p["arm"][-1], p["by_policy"], p["bpf"]["consumed"]) == p["arm"].startswith("bpfx"), p["arm"]
    assert n == {"bpfx": 136, "off": 136}


def test_release_priced(monkeypatch):
    recipe = pytest.importorskip("experts4bit_qlora.recipe")
    for x, want in ((lambda: True, True), (lambda: False, False), (lambda: None, False)):
        monkeypatch.setattr(recipe, "_compact_grad_released", x, raising=False)
        assert C.release_priced() is want
    monkeypatch.delattr(recipe, "_compact_grad_released")
    assert C.release_priced() is False                           # a package from before #2319


def test_levers_and_arms(monkeypatch):
    assert C.refuse_levers({"E4B_BACKWARD_PREFETCH": "0", "E4B_OFFLOAD_STATS": "1", "PATH": ""}) == ["E4B_BACKWARD_PREFETCH"]
    monkeypatch.setenv(C.EXACT, "1")
    with C.arm_env("stock_full"):
        assert os.environ[C.EXACT] == "0"
    with C.arm_env("stock_exact"):
        assert C.EXACT not in os.environ
    assert os.environ[C.EXACT] == "1"
    monkeypatch.setattr(C, "exact_available", lambda: False)
    assert C.arms_here(("stock_full", "stock_exact")) == (["stock_full"], ["stock_exact"])


def test_the_box_runs_the_registered_sizes():
    """The box script passes no size, so the scripts' defaults are what runs; they are the reducer's."""
    import ofp_peak
    import ofp_sustain
    run, long = (open(os.path.join(OFP, f)).read() for f in ("ofp_run.sh", "ofp_sustain.py"))
    assert not re.search(r"--(rows|steps|cycle|packed-row|smoke)\b", run)
    assert tuple(R.MB_ROWS * r for r in ofp_peak.ROW_TOKENS) == R.P_TOKENS and C.P.MB_ROWS == R.MB_ROWS
    assert set(R.P_ARMS) == set(ofp_peak.PEAK_ARMS) - {"stock_exact"} and ofp_sustain.CYCLE == R.LONG_CYCLE
    assert f'"--steps", type=int, default={R.LONG_STEPS})' in long


def test_split_wall_and_packing():
    iv = [(0, 4 * GB, False), (2 * GB, 6 * GB, True)]                                  # a copy overlapped by a kernel
    assert ofp_sustain.split_wall(iv, 10.0) == {"kernel_s": 4.0, "copy_only_s": 2.0, "idle_s": 4.0}
    mbs = C.packed([([1, 2, 3], [-100, 2, 3])], 4, 3)
    assert C.tokens_of(mbs) == [8, 8, 8] and mbs[0][0] == ([1, 2, 3, 1], [-100, 2, 3, -100])
    prompt = [([1] * 40, [-100] * 40), ([2] * 8, [2] * 8)]
    assert len(C.packed(prompt, 24, 1)) == 1
    for rows, n in ((prompt, 8), ([([1, 2], [1, -100])], 1)):       # all prompt; and a label only where no token predicts it
        with pytest.raises(SystemExit, match="no supervised token"):
            C.packed(rows, n, 1)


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
                                             for _ in range(140)]))          # 128 fill the 16 steps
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
    assert d["binding"] == [] and {r["binding"] for r in d["where"]} == {None}                 # the prefetch counter is read on a CPU too
    assert {r["bpf"]["consumed"] for r in d["long"]} == {d["long"][0]["layers"] - 1}


def test_rehearse_peak(tiny):
    box(tiny, "ofp_peak.py", "--rows", "32", "64")
    d = json.loads((tiny / "out" / "peak.json").read_text())
    assert [c["tokens"] for c in d["cells"]][-1] == 128 and {"stock_full", "lm1", "lm4"} <= {c["arm"] for c in d["cells"]}
    for c in d["cells"]:
        e = c["estimate"]
        assert e["shipped"] == e["terms"] == e["group"] if c["arm"].startswith("stock") else e["shipped"] < e["terms"] <= e["group"]
    v = copy.deepcopy(R.reduce({"peak": d}))
    assert v["q2"]["shipped"]["verdict"] == "UNTESTED"
    assert v["gate"]["P"].startswith("INCOMPLETE")                                              # a CPU run never passes for a reading
    for c in d["cells"]:
        m = c["measured"]
        assert c["binding"] is None and m["bpf"]["consumed"] == (m["layers"] - 1 if c["arm"].startswith("lm") else 0)


@pytest.mark.parametrize("kind,args", [("train", ("--steps", "4")), ("decode", ("--new-tokens", "6", "--prompt-tokens", "24"))])
def test_rehearse_cold_child(tiny, kind, args):
    box(tiny, "ofp_cold.py", "--child", kind, "--label", "t", *args)
    d = json.loads((tiny / "out" / f"cold_{kind}_t.json").read_text())
    if kind == "train":
        assert len(d["steps"]) == 4 and d["guard_step"]["wall_s"] > 0
    else:
        r = {x["name"]: x for x in d["runs"]}
        assert r["same_prompt"]["misses"] < r["empty"]["misses"] and r["same_prompt"]["tokens"] == r["empty"]["tokens"]


def test_rehearse_gdn(tiny):
    """A tiny Qwen3.6-class model with one linear and one full-attention layer: every phase is timed, nothing quantizes there."""
    from hybrid_reference import reference_modeling
    from safetensors.torch import save_file
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    torch, d = pytest.importorskip("torch"), tiny / "tiny36"
    d.mkdir()
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=97, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"], max_position_embeddings=512, eos_token_id=1, bos_token_id=1)
    torch.manual_seed(0)
    m = reference_modeling("qwen3_5_moe").Qwen3_5MoeForCausalLM(cfg).to(torch.bfloat16)
    sd = {k: v.contiguous().clone() for k, v in m.state_dict().items()}
    save_file(sd, str(d / "model.safetensors"))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(sd, "model.safetensors")}))
    cfg.save_pretrained(str(d))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    r = subprocess.run([sys.executable, os.path.join(OFP, "ofp_gdn.py"), "--smoke", "--model", str(d), "--outdir", str(tiny / "out"),
                        "--rows", "1", "--prompt-tokens", "16", "--new-tokens", "4", "--reps", "1"], capture_output=True, text=True,
                       env={**env, "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "2"})
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((tiny / "out" / "gdn.json").read_text())
    assert rec["quantized_in_mixer"] == 0 and rec["smoke"] is True

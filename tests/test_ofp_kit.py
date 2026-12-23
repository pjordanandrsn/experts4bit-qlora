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
#: the allocator's message (torch 2.8), with room for its sizes; test_the_allocators_message reads the real ones on record
OOM = ("CUDA out of memory. Tried to allocate {} GiB. GPU 0 has a total capacity of 29.80 GiB of which 1.17 GiB is free. Including non-PyTorch "
       "memory, this process has 28.18 GiB memory in use. Of the allocated memory {} GiB is allocated by PyTorch, and {} is reserved by "
       "PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
OURS = OOM.format("2.50", "26.10", "412.00 MiB")


def counters(arm, n=48, m=4):
    """The raw counters of a healthy step of ``arm`` on a card."""
    major, split = arm.startswith("lm"), arm == "lm4"
    by = {"sync": n, "prefetch": n - 1} if major else {"sync": 2 * n * m - 1} if arm == "stock_full" else {"routed": 2 * n * m}
    return {"arm": arm, "layers": n, "micro_batches": m, "by_policy": by, "bpf": {"consumed": n - 1 if major else 0},
            "xmb": {"dispatches": 2 * n * split, "micro_batches": 2 * n * m * split}, "loss": 1.25}


def as_arm(rec, arm):
    """A record changed, with its stated binding, into a step that ran as another arm: what the script itself would write."""
    kept = rec["arm"]
    rec.update({**counters(arm), "arm": kept})
    return C.binding_error(rec, True)


def long_record(slope=0.0, noise=0.0, clock_late=2500, leak=0, rss=0):
    """A made-up run of the registered 480 steps; positions differ 2.5-fold in time, as real micro-batches do."""
    steps = []
    for s in range(480):
        c, pos = s // 16, s % 16
        wall = (2.0 + pos / 5) * (1 + slope * c / 30) * (1 + (noise if c % 2 else 0))
        r = {**counters("lm1"), "step": s, "pos": pos, "cycle": c, "wall_s": wall, "allocated_after": GB + leak * c,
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
    *(lambda r, x=x: r.update(binding=x) for x in (None, True, 5, {}, "x", ["lm1: copies by policy {}"])), lambda r: r.pop("smoke"),
    *(_step(7, loss=x) for x in (NAN, INF, -INF, -1.0, None, "1.2", True, False)), lambda r: r["long"][7].pop("loss"), lambda r: r.update(long="x"),
    *(_step(7, **{k: x}) for k in ("layers", "micro_batches", "by_policy", "bpf", "xmb") for x in (None, "x", 0, NAN)), _step(7, layers=True), _step(7, **counters("lm1", n=24)), _step(7, **counters("lm1", m=3)),
    _step(7, xmb={"dispatches": 0}), _step(7, xmb={"dispatches": 0, "micro_batches": 0.0}), _step(7, bpf={"consumed": 47.0}), _step(7, by_policy={"sync": 48, "prefetch": "47"}), _step(7, layers=2),
    _step(7, by_policy=counters("stock_full")["by_policy"]), _step(7, xmb=counters("lm4")["xmb"]), _retime(8), _retime(4), lambda r: r.update(cycle=8), _step(7, wall_s=-2.0), _step(7, wall_s=0),
    _step(7, wall_s=NAN), _step(7, wall_s=INF), _step(7, wall_s=True), _step(7, wall_s="2"), _step(7, wall_s=None),
    lambda r: r["long"].__setitem__(7, None), _step(300, arm="lm4"), _step(300, **counters("lm4")), _step(300, **counters("stock_full")), _step(300, step=299), _step(300, pos=0), _step(300, cycle=2)])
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
    for arm in ("lm4", "stock_full", "stock_exact"):                # one step that ran as another arm, and the script said so
        for cut in (480, 32):
            rec = long_record()
            rec["binding"] = [as_arm(rec["long"][20], arm)]
            rec["long"] = rec["long"][:cut]
            v = R.reduce({"sustain": rec})
            assert v["q1_sustained"] == {"verdict": "VOID", "why": rec["binding"]} and v["gate"]["S"].startswith("VOID")
    for rec in ({**long_record(), "smoke": True}, None):
        assert R.reduce({"sustain": rec})["gate"]["S"].startswith("INCOMPLETE")


def test_q1_where_leaves_out_rows_that_were_not_their_arm():
    row = {"shape": "packed", "kind": "timed", "staged_bytes": 100, "binding": None}
    rows = [{**row, **counters("stock_full"), "wall_s": 4.0}, {**row, **counters("stock_exact"), "wall_s": 3.0, "staged_bytes": 40}]
    wrong = {**rows[1], "by_policy": {"routed": 383, "sync": 1}}
    wrong["binding"] = C.binding_error(wrong, True)
    assert R.q1_where({"where": rows})["packed"]["exact_over_full"] == {"wall_s": 0.75, "staged_bytes": 0.4}
    for kw in (wrong, {**wrong, "binding": None}, {"binding": "stock_exact: copies by policy"}, {"binding": True}, {"xmb": None}, {"loss": NAN},
               {"wall_s": NAN}, {"wall_s": -1.0}):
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
    assert R.reduce({"sustain": {**long_record(), "where": [{**wrong, "wall_s": 1.0}]}})["gate"]["S"] == "OK"


def peak_record(peak=None, **kw):
    """The twelve registered cells and the exact-row ones, with the registered estimates. All peak at ``peak``; by default at 8 GB,
    below every estimate, but for the last cell, lm4 at 4,096 tokens, whose 10 GB only ``shipped`` is short of."""
    cells = []
    for t in R.P_TOKENS:
        for a in ("stock_full", "stock_exact", "lm1", "lm4"):
            x = peak or (10 * GB if (a, t) == ("lm4", 4096) else 8 * GB)
            cells.append({"arm": a, "row_tokens": t // 2, "tokens": t, "estimate": R.frozen(a, t), "binding": None,
                          "measured": {**counters(a), "peak_requested": x, "peak_alloc": x + 10 ** 7, "peak_reserved": x + 10 ** 8}})
    return {"smoke": False, "device_total": 32 * GB, "cells": cells, **kw}


def verdicts(rec):
    v = R.q2_peak(rec)
    return {k: v[k]["verdict"] for k in R.ESTIMATES}


def p_gate(rec):
    return R.reduce({"peak": rec})["gate"]["P"]


ALL = dict.fromkeys(("shipped", "terms", "group"))


def test_q2_peak():
    assert verdicts(peak_record()) == {"shipped": "SHORT", "terms": "COVERS", "group": "COVERS"} and p_gate(peak_record()) == "OK"
    rec = peak_record(peak=8 * GB)
    assert verdicts(rec) == dict.fromkeys(ALL, "COVERS")
    m, e = rec["cells"][-1]["measured"], R.frozen("lm4", 4096)
    for n, short in (("shipped", {"shipped"}), ("terms", {"shipped", "terms"}), ("group", set(ALL))):
        for over in (0, 1):                                                     # equal is covered; one byte more in one cell is short
            m.update(peak_requested=e[n] + over, peak_alloc=e[n] + 2, peak_reserved=e[n] + 2)
            got = {k for k, v in verdicts(rec).items() if v == "SHORT"}
            assert got == (short if over else short - {n}) and p_gate(rec) == "OK"
    assert R.q2_peak(rec)["shipped"]["short"] == ["lm4@4096"] and R.q2_peak(rec)["group"]["margin_bytes"]["lm4@4096"] == -1


def test_q2_only_the_registered_cells_decide():
    rec = peak_record(peak=8 * GB)
    for c in rec["cells"]:
        if c["arm"] == "stock_exact":
            c["measured"].update(dict.fromkeys(("peak_requested", "peak_alloc", "peak_reserved"), 20 * GB))
    assert verdicts(rec) == dict.fromkeys(ALL, "COVERS") and p_gate(rec) == "OK"            # REPORTING: no verdict moves
    assert R.q2_peak(rec)["reporting"] == {f"stock_exact@{t}": R.FROZEN[t][0] - 20 * GB for t in R.P_TOKENS}
    rec["cells"][1]["binding"] = as_arm(rec["cells"][1]["measured"], "stock_full")
    assert p_gate(rec) == "OK" and R.q2_peak(rec)["reporting"]["stock_exact@512"].startswith("stock_exact: copies")
    without = {**rec, "cells": [c for c in rec["cells"] if c["arm"] != "stock_exact"]}
    assert verdicts(without) == dict.fromkeys(ALL, "COVERS") and p_gate(without) == "OK"
    for drop in range(12):                                                                  # every registered cell is needed
        r = {**without, "cells": without["cells"][:drop] + without["cells"][drop + 1:]}
        assert verdicts(r) == dict.fromkeys(ALL, "UNTESTED") and "missing" in p_gate(r)


def test_a_part_that_is_not_whole_has_no_verdict():
    """A cell that is short decides nothing while another is unread."""
    rec = peak_record()
    assert verdicts(rec)["shipped"] == "SHORT"
    rec["cells"][0]["measured"]["peak_requested"] = NAN
    assert verdicts(rec) == dict.fromkeys(ALL, "UNTESTED") and p_gate(rec).startswith("INCOMPLETE")


def _peak(x, key="peak_requested"):
    return lambda r: r["cells"][-1]["measured"].update({key: x})


def _cell(**kw):
    return lambda r: r["cells"][-1].update(kw)


def _measured(**kw):
    return lambda r: r["cells"][-1]["measured"].update(kw)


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
    *(_measured(loss=x) for x in (NAN, INF, -1.0, None, "1.2", True)), lambda r: r["cells"][-1]["measured"].pop("loss"),
    *(_measured(**{k: x}) for k in ("layers", "micro_batches", "by_policy", "bpf", "xmb") for x in (None, "x", 0, NAN)),
    *(_cell(binding=x) for x in (True, 5, {}, [], "", "lm4: copies by policy {}")),                     # stated, and the counters disagree
    *(_measured(**counters(a)) for a in ("lm1", "stock_full", "stock_exact")),                          # another arm's whole reading
    _measured(xmb=counters("lm1")["xmb"]), _measured(xmb={"dispatches": 96.0, "micro_batches": 384}), _measured(by_policy={"sync": 380}), _measured(bpf={"consumed": 0}), _measured(layers=47),
    _measured(**{**counters("lm1", m=1), "arm": "lm4"}), _measured(**counters("lm4", m=3)), _measured(**counters("lm4", n=36)),
    _cell(skipped="after an out-of-memory error"), _cell(oom=None), _cell(oom=OURS), _cell(oom=""), _only("oom", None), _only("oom", " "), _only("oom", True),
    *(_only("oom", x) for x in ("out of memory", "CUDA out of memory", "CUDA error: out of memory", OURS[:250], OURS[5:], "RuntimeError: " + OURS, OURS.replace("26.10 GiB", "all"),
                                OOM.format("2.50", "14.10", "412.00 MiB"), OOM.format("2.50", "41.90", "412.00 MiB"))), _only("skipped", "after an out-of-memory error"), _cell(tokens="4096"), _cell(arm=["lm4"]),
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
def test_an_estimate_that_is_not_the_registered_one_reads_nothing(x):
    """Card, torch and kernel are pinned, so another number means that something else was priced: no verdict, for any estimate."""
    def unread(rec):
        return verdicts(rec) == dict.fromkeys(ALL, "UNTESTED") and p_gate(rec).startswith("INCOMPLETE") and "registered" in p_gate(rec)
    for i in (0, -1, -2):
        for n in ALL:
            for y in (x, peak_record()["cells"][i]["estimate"][n] + 1):
                rec = peak_record()                                             # one whose last cell is short, were it read
                rec["cells"][i]["estimate"][n] = y
                assert unread(rec), (i, n, y)
        for whole in ("bad", ["shipped"], None, 9 * GB, x, {}, {"shipped": R.FROZEN[4096][0]}):
            rec = peak_record()
            rec["cells"][i]["estimate"] = whole
            assert unread(rec), (i, whole)
        rec["cells"][i].pop("estimate")
        assert unread(rec)


@pytest.mark.parametrize("kw", [{"estimate": "bad"}, {"estimate": None}, {"tokens": "4096"}, {"tokens": None}, {"arm": None}, {"measured": "x"},
                                {"oom": None}, {"row_tokens": "2048"}, {"binding": True}, {"binding": "stock_exact: copies"}, {"measured": {}}])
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
                c.update({"oom": OURS} if s == "oom" else skip)
        return r
    for ok in (["oom"], ["oom", "skip"], ["oom", "skip", "skip", "skip"], ["read", "oom", "skip"]):
        assert p_gate(rec(ok)) == "OK" and verdicts(rec(ok))["shipped"] == "SHORT", ok
    for bad in (["oom", "read"], ["oom", "read", "skip"], ["skip"], ["skip", "oom"], ["oom", "oom"], ["skip", "read"], ["oom", "skip", "read"]):
        assert p_gate(rec(bad)).startswith("INCOMPLETE") and verdicts(rec(bad)) == dict.fromkeys(ALL, "UNTESTED"), bad
    for damage in (lambda c: c.insert(-1, {"oom": OURS}), lambda c: c.insert(-1, {**c[-2], "arm": "other"}),
                   lambda c: c[-2].update(arm="other"), lambda c: c[-2].update(tokens="4096"), lambda c: c[-2].update(row_tokens=2048.0),
                   lambda c: c[-2].update(row_tokens=1024), lambda c: c[-2].update(tokens=8192, row_tokens=4096), lambda c: c.pop(-2),
                   lambda c: c[-3].update(tokens=4096.0), lambda c: c[-3].pop("arm"), lambda c: c.pop(1), lambda c: c.pop(),
                   lambda c: c[-2].update(oom="CUDA out of memory"), lambda c: c[-1].update(estimate=None), lambda c: c.append(dict(c[-1])), lambda c: c.reverse(), lambda c: c.insert(0, c.pop(1))):
        r = rec(["oom", "skip"])                                 # the error must be a known cell's, in the script's own list
        damage(r["cells"])
        assert p_gate(r).startswith("INCOMPLETE") and verdicts(r) == dict.fromkeys(ALL, "UNTESTED")
    r = rec(["oom", "skip"])                                     # the same without #2319: no exact-row cells, and none missing
    r["cells"] = [c for c in r["cells"] if c["arm"] != "stock_exact"]
    assert p_gate(r) == "OK" and verdicts(r)["shipped"] == "SHORT"
    r = rec(["read", "read", "skip"])                            # a made-up error on a measured reporting cell admits no skipped one
    r["cells"][-3]["oom"] = None
    assert p_gate(r).startswith("INCOMPLETE") and verdicts(r) == dict.fromkeys(ALL, "UNTESTED")


def test_q2_out_of_memory():
    """SHORT needs the allocator to say that PyTorch itself asked for more than the estimate."""
    def rec(text, i=-1):
        r = peak_record(peak=8 * GB)
        del r["cells"][i]["measured"], r["cells"][i]["binding"]
        r["cells"][i]["oom"] = text
        return r
    assert verdicts(rec(OURS)) == dict.fromkeys(ALL, "SHORT") and p_gate(rec(OURS)) == "OK"         # 28.6 GiB asked for
    assert R.q2_peak(rec(OURS))["shipped"]["short"] == ["lm4@4096 (out of memory)"]
    scraps = rec(OOM.format("2.50", "9.50", "16.50 GiB"))                                          # 12 GiB asked for, the rest in scraps
    assert verdicts(scraps) == {"shipped": "SHORT", "terms": "UNTESTED", "group": "UNTESTED"} and p_gate(scraps) == "OK"
    assert R.q2_peak(scraps)["terms"]["unread"] == ["lm4@4096"]
    others = OOM.format("2.00", "10.00", "1.00 GiB").replace("Including", "Process 77 has 14.62 GiB memory in use. Including")
    other_card = [OURS.replace("29.80 GiB", x) for x in ("79.00 GiB", "23.52 GiB", "29.82 GiB", "29.78 GiB", "29.80 MiB")]
    for text in (others, "out of memory", OURS[:250], OURS.replace("GPU 0", "GPU 1"), *other_card):
        assert verdicts(rec(text)) == dict.fromkeys(ALL, "UNTESTED") and p_gate(rec(text)).startswith("INCOMPLETE"), text
    for total in (NAN, None, 0, True, 48 * GB, 24 * GB):         # no card size, or another card's
        assert verdicts({**rec(OURS), "device_total": total}) == dict.fromkeys(ALL, "UNTESTED"), total
    for x in (29.7951, 29.8049):                                # the message rounds the card's size to two decimals
        assert R.oom_bytes(OURS, round(x * (1 << 30)))
    low, high = (next(t for t in range(100) if R.oom_bytes(OOM.format("1.00", t, "0 bytes").replace("29.80", f"{x * GB / (1 << 30):.2f}"), x * GB))
                 for x in (24, 32))
    assert (low, high) == (20, 26)                               # 0.9 of the card, the request included
    assert R.oom_bytes(OOM.format("1.00", "25.00", "900.00 MiB"), 32 * GB) == 26 * (1 << 30)


def test_what_a_whole_part_leaves_untested():
    """Out of memory at 12 GiB asked for, 18.5 GiB in scraps: ``shipped`` is SHORT and stands, the part is whole, and a rerun may fill
    only the two estimates above that."""
    rec = peak_record(peak=8 * GB)
    del rec["cells"][-1]["measured"], rec["cells"][-1]["binding"]
    rec["cells"][-1]["oom"] = OOM.format("2.00", "10.00", "18.50 GiB")
    assert verdicts(rec) == {"shipped": "SHORT", "terms": "UNTESTED", "group": "UNTESTED"} and p_gate(rec) == "OK"


def test_the_allocators_message():
    """Every whole message on record in bench/ is read, and says that PyTorch had the card; cut short, none is."""
    found = {}
    names = subprocess.run(["git", "grep", "-lE", "Tried to allocate.*reserved by PyTorch but unallocated", "--", "bench"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    for f in names:
        for m in re.finditer(r"CUDA out of memory\. Tried to allocate.*?reserved by PyTorch but unallocated", open(os.path.join(ROOT, f)).read()):
            found[m.group()] = float(re.search(r"total capacity of ([\d.]+) GiB", m.group()).group(1)) * (1 << 30)
    if not names:
        pytest.skip("not a git checkout")
    assert len(found) > 30 and any("private pools" in x for x in found)
    for text, total in found.items():
        held = R.oom_bytes(text, total)
        assert 0.5 * total < held < 1.2 * total and not R.oom_bytes(text[:200], total) and not R.oom_bytes(text, 2 * total), text


@pytest.mark.parametrize("ran", ["stock_full", "stock_exact", "lm1", "lm4"])
def test_a_cell_that_was_another_arm_voids_the_part(ran):
    """Whatever arm ran in its place, lm1 for lm4 included; and saying nothing of it is a record nobody can read."""
    for i, c in enumerate(peak_record()["cells"][:4]):
        if c["arm"] in (ran, "stock_exact"):
            continue
        rec = peak_record()
        rec["cells"][i]["binding"] = as_arm(rec["cells"][i]["measured"], ran)
        assert verdicts(rec) == dict.fromkeys(ALL, "VOID") and p_gate(rec).startswith("VOID: " + str([rec["cells"][i]["binding"]])[:40])
        for stated in (None, "lm1: something else", True):
            rec["cells"][i]["binding"] = stated
            assert verdicts(rec) == dict.fromkeys(ALL, "UNTESTED") and "by its counters" in p_gate(rec)


def test_a_binding_error_is_void_whatever_else_is_unread():
    """The binding errors come first: a rejected out-of-memory error, a lost cell or a lost step beside one leaves VOID, not UNTESTED."""
    def part(*harm):
        rec = peak_record()
        c = next(c for c in rec["cells"] if (c["arm"], c["tokens"]) == ("lm1", 512))
        c["binding"] = as_arm(c["measured"], "lm4")
        for f in harm:
            f(rec)
        return rec

    def rejected_oom(rec):                                      # lm1 at 4,096 tokens, and lm4 skipped after it
        for c, kw in zip(rec["cells"][-2:], ({"oom": OURS.replace("29.80 GiB", "79.00 GiB")}, {"skipped": "after an out-of-memory error"})):
            del c["measured"], c["binding"]
            c.update(kw)
    harms = [(), (rejected_oom,), (lambda r: r["cells"].pop(),), (lambda r: r.update(device_total=None),), (lambda r: r["cells"].append("x"),),
             (lambda r: r["cells"][0].update(estimate={}),), (lambda r: r["cells"][0].update(binding=True),), (lambda r: r["cells"][0]["measured"].clear(),)]
    for harm in harms:
        v = R.q2_peak(part(*harm))
        assert {v[n]["verdict"] for n in ALL} == {"VOID"} and "grouped expert calls" in v["shipped"]["why"][0]
        assert p_gate(part(*harm)).startswith("VOID")
    for harm in (lambda r: r.update(smoke=True), lambda r: r.update(cells=None), lambda r: r["cells"][2].update(binding=None),
                 lambda r: r["cells"][2].update(tokens=1024 + 1)):      # no card record, or no binding error of a registered cell
        assert verdicts(part(harm)) == dict.fromkeys(ALL, "UNTESTED")
    for i, c in enumerate(peak_record()["cells"]):              # each of the twelve, beside a record with no card size
        if c["arm"] != "stock_exact":
            rec = peak_record()
            rec["cells"][i]["binding"] = as_arm(rec["cells"][i]["measured"], "lm1" if c["arm"] == "lm4" else "lm4")
            assert verdicts({**rec, "device_total": None}) == dict.fromkeys(ALL, "VOID"), (c["arm"], c["tokens"])
    exact = peak_record()                                       # and the REPORTING arm's error stays out of the verdict
    exact["cells"][1]["binding"] = as_arm(exact["cells"][1]["measured"], "stock_full")
    assert verdicts(exact)["shipped"] == "SHORT" and p_gate(exact) == "OK"

    def run(*harm):
        rec = long_record()
        rec["binding"] = [as_arm(rec["long"][20], "lm4"), as_arm(rec["long"][400], "lm4")]
        for f in harm:
            f(rec)
        return rec
    for harm in ((), (lambda r: r["long"][7].clear(),), (lambda r: r["long"].__setitem__(450, None),), (lambda r: r["long"][7].update(loss=NAN),),
                 (lambda r: r["binding"].pop(),), (lambda r: r.update(cycle=8),), (lambda r: r.update(long=r["long"][:100]),)):
        v = R.reduce({"sustain": run(*harm)})
        assert v["q1_sustained"]["verdict"] == "VOID" and v["gate"]["S"].startswith("VOID") and "grouped expert calls" in v["q1_sustained"]["why"][0]
    for harm in (lambda r: r.update(smoke=True), lambda r: r.update(binding=None), lambda r: r["binding"].clear(), lambda r: r.update(binding=["lm1: other"])):
        assert R.q1_sustained(run(harm))["verdict"] == "UNTESTED"


def test_the_registered_estimates():
    """The plan's table, the reducer's copy and the estimator agree, under the setting the box runs with."""
    text = open(os.path.join(OFP, "OFP-PREREG.md")).read()
    rows = {int(m[0].replace(",", "")): m[1:] for m in re.findall(r"^\| ([\d,]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", text, re.M)}
    assert rows == {t: tuple(f"{x / 1e9:.3f}" for x in v) for t, v in R.FROZEN.items()}
    setting = re.search(r"CUBLAS_WORKSPACE_CONFIG=(\S+)", open(os.path.join(OFP, "ofp_run.sh")).read()).group(1)
    assert setting == ":4096:8" and f"`CUBLAS_WORKSPACE_CONFIG={setting}`" in text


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


def test_the_early_check_prices_this_card_in_every_cell(monkeypatch, capsys):
    """``ofp_peak.check`` asks for this card's and this torch's estimate of each of the sixteen cells, and one byte in one of them stops it."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import ofp_peak
    asked, off = [], None

    def predict(topology, tokens, arm, cc=None, torch_version=None):
        asked.append((arm, tokens, cc, torch_version, topology.n_layers))
        return {k: v + (k == "group" and (arm, tokens) == off) for k, v in R.frozen(arm, tokens).items()}
    monkeypatch.setattr(ofp_peak, "predict", predict)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    monkeypatch.setattr(torch, "__version__", "2.8.0+made.up")
    model = os.path.join(ROOT, "tests", "fixtures", "topology_controls", "qwen3-30b-a3b")
    ofp_peak.check(model)
    cells = [(a, t) for t in R.P_TOKENS for a in C.ARMS]
    assert asked == [(a, t, (7, 5), "2.8.0+made.up", 48) for a, t in cells] and "as registered, 16 cells" in capsys.readouterr().out
    for off in cells:
        with pytest.raises(SystemExit, match=f'OFP REFUSED: 1 of 16 cells .*"{off[0]}@{off[1]}": {{"group": 1}}'):
            ofp_peak.check(model)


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
    rec = {**counters(arm), "by_policy": by}
    return C.binding_error(rec if consumed is None else {**rec, "bpf": {"consumed": consumed}}, on_cuda) is None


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


def test_binding_tells_the_arms_apart():
    """A step's own counters pass under its own name and no other, on a card and, for lm1 and lm4, on a CPU."""
    for ran in C.ARMS:
        for name in C.ARMS:
            assert (C.binding_error({**counters(ran), "arm": name}, True) is None) == (ran == name), (ran, name)
    for ran, name in (("lm1", "lm4"), ("lm4", "lm1")):
        assert "grouped expert calls" in C.binding_error({**counters(ran), "arm": name}, False)
    for n, m in ((96, 383), (95, 384), (48, 192), (192, 384), (0, 384)):          # a recompute missing, or groups of two
        assert C.binding_error({**counters("lm4"), "xmb": {"dispatches": n, "micro_batches": m}}, True)
    assert R.SHAPE == (48, C.P.ACCUM) and R.GROUP == {a: (group if loop == "layer_major" else 0) for a, (loop, group, _) in C.ARMS.items()}


def test_grouped_calls_against_committed_records():
    """Lane FRP recorded the same counter, a step at a time, on a card: 16 layers, at ``moe_group`` 1 and 4."""
    d, seen = os.path.join(ROOT, "bench", "frp", "receipts", "frp-olmoe-5090-2"), {"lm1": 0, "lm4": 0}
    for f in sorted(os.listdir(d)):
        if f.startswith("arm_"):
            rec = json.load(open(os.path.join(d, f)))
            arm = f"lm{rec['moe_group']}"
            for step in rec["steps"]:
                seen[arm] += 1
                assert step["xmb"] == counters(arm, n=16)["xmb"]
    assert min(seen.values()) > 600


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


def box(tiny, script, *args, code=None):
    """One of the scripts as its own process; ``code`` runs in place of the script, with the same arguments."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env.update(PYTHONPATH=ROOT, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    head = [os.path.join(OFP, script)] if code is None else ["-c", code]
    r = subprocess.run([sys.executable, *head, "--smoke", "--model", str(tiny / "tiny"), "--data",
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
    assert all(r["xmb"] == {"dispatches": 0, "micro_batches": 0} for r in d["long"] + d["where"])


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
        n = m["layers"] if c["arm"] == "lm4" else 0                    # one grouped call a layer in the forward, one in the recompute
        assert m["xmb"] == {"dispatches": 2 * n, "micro_batches": 2 * n * m["micro_batches"]} and m["micro_batches"] == 4


@pytest.mark.parametrize("group,wrong", [(1, "lm4"), (4, "lm1")])
def test_a_wrong_group_is_caught(tiny, group, wrong):
    """The kit with ``moe_group`` stuck at one value: the arm that asked for the other says it is not itself."""
    box(tiny, "ofp_peak.py", "--rows", "32", code=f"""
import sys
sys.path.insert(0, {OFP!r})
import experts4bit_qlora.engines.layer_major as L
real = L.layer_major_step
L.layer_major_step = lambda *a, **k: real(*a, **{{**k, "moe_group": {group}}})
import ofp_peak
ofp_peak.main(sys.argv[1:])""")
    said = {c["arm"]: c["binding"] for c in json.loads((tiny / "out" / "peak.json").read_text())["cells"]}
    assert "grouped expert calls" in said.pop(wrong) and len(said) >= 2 and set(said.values()) == {None}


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

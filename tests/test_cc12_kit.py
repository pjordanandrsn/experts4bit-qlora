# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/cc12: the rule that picks the worst steps, the plan against the constants, and the reducer on made-up evidence. No torch."""
import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "bench" / "cc12"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, KIT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rule():
    return _load("cc12_recipes")


@pytest.fixture(scope="module")
def red(rule):
    before, had = list(sys.path), sys.modules.get("cc12_recipes")
    sys.modules["cc12_recipes"] = rule
    try:
        yield _load("cc12_reduce")
    finally:
        sys.path[:] = before
        sys.modules.pop("cc12_recipes")
        if had:
            sys.modules["cc12_recipes"] = had


TABLE = json.loads((KIT / "cc12_steps.json").read_text())


# ---- the worst steps ------------------------------------------------------------------------------------------------
def test_the_rule_picks_by_whole_logits_then_place_then_size(rule):
    steps = [[(1, 100), (1, 100)],        # 0
             [(9, 100), (1, 100)],        # 1: over the gate of 500 in the first place, most padded tokens
             [(4, 100), (3, 100)],        # 2: most tokens under the gate, and the most in the first place
             [(1, 100), (4, 101)],        # 3: the most under the gate in the second place
             [(2, 300), (2, 100)],        # 4: the longest rows
             [(12, 10), (8, 10)]]         # 5: the most rows
    assert rule.worst(steps, 500) == [2, 3, 1, 4, 5]
    assert rule.worst(steps, 0) == [1, 4, 5]                          # every loss chunked: the first two rules have nothing to rank
    assert rule.worst([steps[0]] * 3, 500) == [0]                     # ties go to the earliest


def test_the_rule_finds_the_step_that_peaked_in_p146(rule):
    """P146 ran `default`'s first 34 steps on another card. The rule sees only their sizes, and names the step that held the most."""
    peaks = [s["peak_alloc"] for s in json.loads((REPO / "bench/p146/receipts/p146-4090-6/arm_L1a.json").read_text())["steps"]]
    first = TABLE[rule.key("default")]["first"]
    assert len(peaks) == len(first) == 34
    assert peaks.index(max(peaks)) in rule.worst(first, rule.CHUNK_FROM)


def test_the_gate_is_the_packages(rule):
    text = (REPO / "experts4bit_qlora/engines/chunked_lm_loss.py").read_text()
    assert "AUTO_MIN_LOGITS_BYTES = 1 << 30" in text and "labels.numel() * st.vocab * 4 < st.min_bytes" in text
    assert (rule.CHUNK_FROM - 1) * rule.VOCAB * 4 < 1 << 30 <= rule.CHUNK_FROM * rule.VOCAB * 4


def test_the_table_covers_every_arm(rule):
    for name, a in rule.ARMS.items():
        t = TABLE[rule.key(name)]
        w = t["worst"][str(rule.chunk_from(name))]
        assert t["steps"] == (a["run"] or t["steps"]) and len(t["first"]) == rule.WARM + rule.TIMED and w
        assert all(len(s) == rule.settings(name)["GRAD_ACCUM"] for s in [*t["first"], *(x["micro_batches"] for x in w)])
        assert all(r * wd <= 2048 for x in w for r, wd in x["micro_batches"])
        assert rule.steps_wanted(name, TABLE) == rule.WARM + a["timed"] + len(w) + a["spare"]
        if a["run"] is None:
            assert round(t["rows_a_step"] * t["steps"]) >= t["train_rows"] == rule.settings(name)["N_TRAIN"]
        if a["spare"]:                                                # after a halving there are worst steps to go to, and room for them
            half = TABLE[rule.key(name, 1024)]["worst"][str(rule.chunk_from(name))]
            assert len(half) <= len(w) + a["spare"]


def test_the_plan_says_what_the_constants_say(rule):
    text = re.sub(r"\s+", " ", (KIT / "CC12-PREREG.md").read_text())
    for s in (rule.REVISION, rule.GNF4_SHA, rule.ALPACA["revision"], rule.TOOLS["revision"], "11.0 GB", "8 hours", "under 5 GB/s",
              "under 40 GiB of host memory or 90 GB of disk", "less than 11.0 or more than 12.1 GiB", "more than 600 MiB", "below 1,767 padded"):
        assert s in text, s
    assert (rule.MAX_ALLOCATED, rule.MAX_HOURS, rule.MIN_LINK_GBPS, rule.MIN_RAM_GIB, rule.MIN_DISK_GB, rule.MAX_USED_MIB) == (
        11 * 10**9, 8.0, 5.0, 40, 90, 600)
    for name, a in rule.ARMS.items():
        row = next(x for x in text.split(" | | ") if x.startswith(f"`{name}` ") or f"| `{name}` |" in x)
        n = len(TABLE[rule.key(name)]["worst"][str(rule.chunk_from(name))])
        assert f"2 warm-up, {a['timed']} timed, {n} worst" in row or f"2 warm-up, {n} worst, {a['spare']} more" in row, (name, row)
    long = rule.ARMS["long"]["env"]
    assert "`" + " ".join(f"{k}={long[k]}" for k in ("LAYER_MAJOR", "SEQ", "TOKEN_BUDGET", "GRAD_ACCUM", "N_TRAIN", "E4B_CHUNKED_LM_LOSS")) + "`" in text
    ids = json.loads((REPO / "bench/sapi/sapi_ids.json").read_text())
    assert ids["items"]["api"]["train"]["sha256"] in text
    assert {k: ids["sources"]["api"][k] for k in rule.TOOLS} == rule.TOOLS


def test_every_exit_code_is_one_the_driver_hands_on():
    text = (KIT / "cc12_run.sh").read_text()
    codes = {int(x) for x in re.findall(r"\b(?:stop|finish) (\d+)\b", text)} | {9, 12, 18}
    driver = (REPO / "bench/tc1/tc1_drive.sh").read_text()
    passed = set(map(int, re.search(r'drive_finish "\$RUN_DIR/tc1" "\$NONCE" TC1 "([\d ]+)"', driver)[1].split())) | {0, 13, 14, 17, 18}
    assert codes <= passed, codes - passed


# ---- the reducer ----------------------------------------------------------------------------------------------------
def evidence(rule, name, budget=2048, peak=9.0e9):
    """One arm's events and process row, as a run that fits leaves them."""
    env, t = rule.ARMS[name]["env"], TABLE[rule.key(name)]
    gate = rule.chunk_from(name)
    timed = rule.WARM + rule.ARMS[name]["timed"]
    steps = [[i, m] for i, m in enumerate(t["first"][:timed])] + [[x["step"], x["micro_batches"]] for x in t["worst"][str(gate)]]
    steps += [[None, m] for m in t["first"][:rule.ARMS[name]["spare"]]]
    mem = {"allocated": int(peak), "reserved": int(peak) + 10**9, "requested": int(peak) - 5}
    ev = [{"kind": "start", "t": 0.0, "name": name, "settings": rule.settings(name), "steps": rule.steps_wanted(name, TABLE), "fast": True,
           "layer_major": env.get("LAYER_MAJOR") == "1", "offload": True, "attention": True, "experts": True, "allocator": None,
           "chunk": [512, None if gate == 0 else 1 << 30]},
          {"kind": "fast", "t": 90.0, "patched": 48, "offloaded": 48, "adapters": {"torch.bfloat16": 9}}, {"kind": "reset", "t": 91.0, **mem},
          {"kind": "eval", "t": 120.0, "loss": 1.5, "seconds": 20.0, "rows": 64, **mem}, {"kind": "ready", "t": 120.0}]
    clock = 120.0
    passes = 1 if env.get("LAYER_MAJOR") == "1" else 4
    for i, (of, m) in enumerate(steps):
        chunked = sum(r * w >= gate for r, w in m)
        ev.append({"kind": "step", "t": clock + 10, "i": i, "of": of, "epoch": 1.8e9 + clock, "began": clock, "wall_s": 9.9, "loss": 1.0,
                   "micro_batches": m, "tokens": sum(r * w for r, w in m), "answer_tokens": 99, "budget": budget, "copies": {"sync": 95 * passes if i else 336},
                   "losses": {"chunked_calls": chunked, "small_calls": 4 - chunked, "stock_calls": 0}, "padding": 5.5, **mem})
        clock += 10
        if i == timed - 1 > rule.WARM:
            ev.append({"kind": "host", "t": clock, "wall_s": 320.0})
    ev += [{"kind": "eval", "t": clock + 20, "loss": 1.2, "seconds": 20.0, "rows": 64, **mem}, {"kind": "end", "t": clock + 21, **mem}]
    return ev, {"name": name, "rc": 0, "seconds": clock + 25, "idle_mib": 3, "device_mib": 10900, "device_samples": 400, "host": {"VmHWM": 3 * 10**10}}


@pytest.fixture
def read(rule, red, tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "PACKAGE_SHA256", "p" * 64)

    def go(change=lambda arms, box: None, only=tuple(rule.ARMS)):
        arms = {n: list(copy.deepcopy(evidence(rule, n))) for n in only}
        box = {"versions": rule.VERSIONS, "gnf4": rule.GNF4_SHA, "e4b": "e" * 40, "package_sha256": "p" * 64, "card": rule.CARDS["3060"],
               "card_bytes": int(11.8 * 2**30), "idle_mib": 3, "link_gbps": 11.0, "smi": []}
        change(arms, box)
        w = tmp_path
        (w / "events").mkdir(exist_ok=True)
        (w / "pins.json").write_text(json.dumps(box))
        (w / "plan.json").write_text((KIT / "cc12_steps.json").read_text())
        (w / "processes.jsonl").write_text("".join(json.dumps(p) + "\n" for _, p in arms.values()))
        for n, (ev, _) in arms.items():
            (w / "events" / f"{n}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
            (w / f"card_{n}.txt").write_text("".join(f"{int(1.8e9) + s} 1{s % 10}00, 7300, 60, 0x0000000000000004, 9000, 165.5\n" for s in range(700)))
        return red.reduce(w)
    return go


def steps_of(ev):
    return [e for e in ev if e["kind"] == "step"]


def test_a_run_that_fits(read, rule):
    v = read()
    assert v["verdict"] == "READ" and {a["verdict"] for a in v["arms"].values()} == {"FITS"}, v
    t = v["arms"]["default"]["time"]
    assert t["step_s_median"] == 9.9 and t["timed_steps"] == 32 and t["load_and_setup_s"] == 100.0 and t["run_evals"] == 22
    scale = max(1, TABLE[rule.key("default")]["padded_a_step"] / rule.padded(TABLE[rule.key("default")]["first"][2:34]))
    assert t["run_hours"] == pytest.approx((120 + 1000 * 9.9 * scale + 21 * 20) / 3600) and v["arms"]["default"]["within_8_h"]
    assert t["answer_tokens_a_s"] == pytest.approx(10.0) and v["arms"]["default"]["padding_timed"] == 5.5
    long = v["arms"]["long"]["time"]
    assert (long["run_steps"], long["run_evals"], long["run_rows"], long["distinct_rows"]) == (190, 5, 3014, 3000)
    assert t["clock"]["read"] and t["clock"]["reasons_seen"] == "0x4" and t["clock"]["watts_median"] == 165.5
    assert v["stock_over_default"] == 1.0 and "time" not in v["arms"]["long_auto"]


def back_off(at):
    """From step ``at`` on the arm runs at half the budget it was asked for."""
    def change(arms, box):
        ev = arms["long"][0]
        s = steps_of(ev)
        ev.insert(ev.index(s[at]), {"kind": "oom", "t": s[at]["t"] - 5, "step": at, "of": s[at]["of"], "micro_batches": s[at]["micro_batches"],
                                    "was": 2048, "budget": 1024, "allocated": 1, "reserved": 1, "requested": 1})
        for x in s[at:]:
            x.update(budget=1024, micro_batches=[[1, 9]] * 4, of=None)
    return change


@pytest.mark.parametrize("at", [0, 5, 34, 37])
def test_a_run_that_backed_off_does_not_fit_however_well_it_ended(read, at):
    v = read(back_off(at))
    a = v["arms"]["long"]
    assert a["verdict"] == "DOES_NOT_FIT" and a["how"].startswith("backed off") and v["verdict"] == "READ"
    assert a["token_budget"] == {"asked": 2048, "settled": 1024} and "time" not in a and a["ran_out"]["after_steps"] == at


@pytest.mark.parametrize("keep", [0, 3, 20])
def test_a_run_that_died_of_memory_does_not_fit(read, keep):
    def change(arms, box):
        ev, p = arms["default"]
        last = steps_of(ev)[keep]
        del ev[ev.index(last):]
        ev.append({"kind": "died", "t": last["t"], "type": "OutOfMemoryError", "out_of_memory": True, "message": "CUDA out of memory", "allocated": 11,
                   "reserved": 11, "requested": 11})
        p["rc"] = 1
    a = read(change)["arms"]["default"]
    assert a["verdict"] == "DOES_NOT_FIT" and a["how"].startswith("ran out") and a["token_budget"]["settled"] is None and "time" not in a


@pytest.mark.parametrize("kind", ["reset", "eval", "step", "end"])
def test_the_bar_is_on_every_moment_of_the_process(read, kind):
    def change(arms, box):
        next(e for e in reversed(arms["long"][0]) if e["kind"] == kind)["allocated"] = 11_000_000_001
    a = read(change)["arms"]["long"]
    assert a["verdict"] == "DOES_NOT_FIT" and a["how"] == "held more than the bar" and a["peak"]["allocated"] == 11_000_000_001


def _set(kind, which=0, **fields):
    return lambda ev, p: [e for e in ev if e["kind"] == kind][which].update(fields)


@pytest.mark.parametrize("change,why", [
    (lambda ev, p: p.update(rc=124), "time limit"), (lambda ev, p: p.update(rc=-9), "did not end by itself"),
    (lambda ev, p: p.update(idle_mib=5000), "in use before"), (lambda ev, p: p.update(idle_mib=None), "in use before"),
    (lambda ev, p: ev.pop(), "did not end by itself"), (lambda ev, p: ev.remove(steps_of(ev)[-1]), "steps, not"),
    (lambda ev, p: steps_of(ev)[36].update(micro_batches=[[1, 9]] * 4), "not the registered one"),
    (lambda ev, p: steps_of(ev)[35].update(of=1), "not the registered one"), (_set("step", 9, loss=float("nan")), "the loss is"),
    (_set("step", 9, copies={"sync": 380}), "stagings"), (_set("step", 9, losses={"chunked_calls": 0, "small_calls": 4, "stock_calls": 0}), "losses"),
    (_set("start", allocator="expandable_segments:True"), "another recipe"), (_set("start", layer_major=False), "another recipe"),
    (_set("start", chunk=[512, 1 << 30]), "another recipe"), (_set("start", steps=9), "other settings"),
    (_set("fast", adapters={"torch.float32": 9}), "not bf16"), (_set("fast", offloaded=47), "not every layer"),
    (lambda ev, p: ev.append({"kind": "died", "t": 1, "type": "ValueError", "out_of_memory": False, "message": "x", "allocated": 1}), "ValueError"),
    (lambda ev, p: ev.clear(), "no single start"), (lambda ev, p: steps_of(ev)[3].pop("wall_s"), "unreadable")])
def test_evidence_of_another_run_is_void_and_the_other_arms_are_still_read(read, change, why):
    v = read(lambda arms, box: change(*arms["long"]))
    assert v["arms"]["long"]["verdict"] == "VOID" and why in v["arms"]["long"]["why"], v["arms"]["long"]
    assert v["arms"]["default"]["verdict"] == "FITS" and v["verdict"] == "PART"


def test_an_arm_without_time_is_not_run(read):
    assert read(only=("default", "long"))["arms"]["stock"] == {"verdict": "NOT_RUN"}
    assert read(only=("default", "long"))["verdict"] == "READ" and read(only=("default",))["verdict"] == "PART"


@pytest.mark.parametrize("box", [dict(package_sha256="q" * 64), dict(gnf4="0" * 40), dict(card="NVIDIA GeForce RTX 5090"), dict(card_bytes=8 << 30),
                                 dict(versions={})])
def test_another_box_is_void(read, box):
    v = read(lambda arms, b: b.update(box))
    assert v["verdict"] == "VOID" and not v["arms"]


def test_a_missing_card_log_costs_only_the_clock(read, monkeypatch, tmp_path, red):
    read()
    (tmp_path / "card_long.txt").write_text("1800000000 not a line\n")
    a = red.reduce(tmp_path)["arms"]["long"]
    assert a["verdict"] == "FITS" and a["time"]["clock"] == {"read": False, "why": "0 samples inside the timed steps"}


def test_run_ids_name_the_card(rule):
    assert rule.card_of("cc12-4070s-2") == "NVIDIA GeForce RTX 4070 SUPER"
    assert [rule.card_of(x) for x in ("cc12-5090-1", "cc12-3060", "p146-3060-1", "cc12-3060-x")] == [None] * 4

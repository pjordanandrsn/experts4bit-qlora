# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/cc12: the rule that picks the worst steps, the plan against the constants, and the reducer on made-up evidence. No torch, except in
the check of the memory bound."""
import ast
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tarfile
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
UPDATE = json.loads((KIT / "cc12_steps_update.json").read_text())       # Amendment 1's


# ---- the worst steps ------------------------------------------------------------------------------------------------
def test_the_rule_picks_by_whole_logits_then_place_then_size(rule):
    steps = [[(1, 100), (1, 100)],        # 0
             [(9, 100), (1, 100)],        # 1: over the gate of 500 in the first place, most padded tokens
             [(4, 100), (3, 100)],        # 2: most tokens under the gate, and the most in the first place
             [(1, 100), (4, 101)],        # 3: the most under the gate in the second place
             [(2, 300), (2, 100)],        # 4: the longest rows
             [(12, 10), (8, 10)]]         # 5: the most rows
    answers = [[90, 20], [30, 10], [99, 99], [99, 100], [31, 40], [50, 40]]
    assert rule.worst(steps, 500, answers) == [2, 3, 1, 4, 5]         # answers count only where the loss is chunked: 30 in step 1, 31 in step 4
    assert rule.worst(steps, 0, answers) == [1, 4, 5, 3]              # every loss chunked: nothing to rank by whole logits, all answers count
    assert rule.worst([steps[0]] * 3, 500, answers) == [0]            # ties go to the earliest


def test_the_rule_finds_the_step_that_peaked_in_p146(rule):
    """P146 ran `default`'s first 34 steps on another card. The rule sees only their sizes, and names the step that held the most."""
    peaks = [s["peak_alloc"] for s in json.loads((REPO / "bench/p146/receipts/p146-4090-6/arm_L1a.json").read_text())["steps"]]
    first = TABLE[rule.key("default")]["first"]
    assert len(peaks) == len(first) == 34
    assert peaks.index(max(peaks)) in rule.worst(first, rule.CHUNK_FROM, [[0] * 4] * 34)


def test_the_bound_is_the_packages(rule, tmp_path, monkeypatch):
    """BOUND_GB is what cc12_bound.py makes of the package's estimate, here from the model's published sizes."""
    pytest.importorskip("bitsandbytes")
    config = pytest.importorskip("transformers").Qwen3MoeConfig(
        vocab_size=rule.VOCAB, hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768, num_hidden_layers=rule.LAYERS, head_dim=128,
        num_attention_heads=32, num_key_value_heads=4, num_experts=128, num_experts_per_tok=8, architectures=["Qwen3MoeForCausalLM"])
    config.save_pretrained(tmp_path)
    for name in ("E4B_CHUNKED_LM_LOSS", "E4B_CHUNKED_EVAL_LOSS"):
        monkeypatch.setenv(name, "1")                                 # the script sets them: put back afterwards
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "cc12_recipes", rule)
    assert _load("cc12_bound").bounds(tmp_path, (8, 6)) == rule.BOUND_GB


def test_the_gate_is_the_packages(rule):
    text = (REPO / "experts4bit_qlora/engines/chunked_lm_loss.py").read_text()
    assert "AUTO_MIN_LOGITS_BYTES = 1 << 30" in text and "labels.numel() * st.vocab * 4 < st.min_bytes" in text
    assert (rule.CHUNK_FROM - 1) * rule.VOCAB * 4 < 1 << 30 <= rule.CHUNK_FROM * rule.VOCAB * 4


def test_the_table_covers_every_arm(rule):
    for name, a in rule.ARMS.items():
        t = TABLE[rule.key(name)]
        w = t["worst"][rule.worst_by(name)]
        assert t["steps"] == (a["run"] or t["steps"]) and len(t["first"]) == rule.WARM + rule.TIMED and w
        assert all(len(s) == rule.settings(name)["GRAD_ACCUM"] for s in [*t["first"], *(x["micro_batches"] for x in w)])
        assert all(r * wd <= 2048 for x in w for r, wd in x["micro_batches"])
        assert rule.steps_wanted(name, TABLE) == rule.WARM + a["timed"] + len(w) + a["spare"]
        if a["run"] is None:
            assert round(t["rows_a_step"] * t["steps"]) >= t["train_rows"] == rule.settings(name)["N_TRAIN"]
        if a["spare"]:                                                # after a halving there are worst steps to go to, and room for them
            half = TABLE[rule.key(name, 1024)]["worst"][rule.worst_by(name)]
            assert len(half) <= len(w) + a["spare"]


def test_the_plan_says_what_the_constants_say(rule):
    text = re.sub(r"\s+", " ", (KIT / "CC12-PREREG.md").read_text())
    for s in (rule.REVISION, rule.GNF4_SHA, rule.ALPACA["revision"], rule.TOOLS["revision"], "11.0 GB", "8 hours", "under 5 GB/s",
              "under 40 GiB of host memory or 90 GB of disk", "less than 11.0 or more than 12.1 GiB", "more than 600 MiB", "below 1,767 padded"):
        assert s in text, s
    assert (rule.MAX_ALLOCATED, rule.MAX_HOURS, rule.MIN_LINK_GBPS, rule.MIN_RAM_GIB, rule.MIN_DISK_GB, rule.MAX_USED_MIB, rule.DESKTOP) == (
        11 * 10**9, 8.0, 5.0, 40, 90, 600, 8 * 10**8)
    b = rule.BOUND_GB
    assert f"{b['default']}, {b['long']} and {b['long_auto']} GB" in text and f"and {b['stock']} for `stock`" in text
    assert f"MODEL={rule.MODEL} OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 python -m experts4bit_qlora.train" in text
    for name, a in ((n, rule.ARMS[n]) for n in rule.PLANNED):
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


def test_nothing_the_trainer_reads_can_come_from_outside():
    """Each setting train.py takes from the environment is one the box script refuses to find there."""
    refused = re.search(r"grep -E '([^']+)'", (KIT / "cc12_run.sh").read_text())[1]
    calls = [c for c in ast.walk(ast.parse((REPO / "experts4bit_qlora/train.py").read_text())) if isinstance(c, (ast.Call, ast.Subscript))]
    read = {n.value for c in calls if "environ" in ast.unparse(c).split("(")[0] for n in ast.walk(c)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"[A-Z][A-Z0-9_]+|R", n.value)}
    assert {"MODEL", "LAYER_MAJOR", "OFFLOAD_EXPERTS", "SEQ", "R", "SAVE_EVERY"} <= read
    assert [n for n in sorted(read) if not re.search(refused, n)] == []


def test_the_required_arms_run_first(rule):
    order = re.findall(r"^arm (\w+)|; arm (\w+)", (KIT / "cc12_run.sh").read_text(), re.M)
    assert [a or b for a, b in order] == ["long_auto", "long_set", *rule.PLANNED] and rule.PLANNED[:2] == rule.REQUIRED
    assert rule.arms_of("cc12-5070u-1") == rule.required_of("cc12-5070u-1") == ("long_auto",)
    assert {f(f"cc12-{card}c-1") for card in ("5070", "3060") for f in (rule.arms_of, rule.required_of)} == {("long_set",)}
    assert {*rule.PLANNED, "long_set"} == set(rule.ARMS) and rule.arms_of("cc12-5070-1") == rule.PLANNED and rule.required_of("cc12-3060-1") == rule.REQUIRED


# ---- the reducer ----------------------------------------------------------------------------------------------------
def evidence(rule, name, budget=2048, peak=9.0e9, update=None):
    """One arm's events and process row, as a run that fits leaves them."""
    env, t = rule.ARMS[name]["env"], TABLE[rule.key(name)]
    gate = rule.chunk_from(name)
    timed = rule.WARM + rule.ARMS[name]["timed"]
    steps = [[i, m] for i, m in enumerate(t["first"][:timed])] + [[x["step"], x["micro_batches"]] for x in t["worst"][rule.worst_by(name)]]
    numbers = rule.spare_numbers(name, t["worst"][rule.worst_by(name)])
    steps += [[n, m] for n, m in zip(numbers, update["spare"] if update else t["first"])]
    steps += [[x["step"], x["micro_batches"]] for x in (update["more"] if update else ())]
    mem = {"allocated": int(peak), "reserved": int(peak) + 10**9, "requested": int(peak) - 5}
    ev = [{"kind": "start", "t": 0.0, "name": name, "settings": rule.settings(name), "steps": rule.steps_wanted(name, TABLE, update), "fast": True,
           "layer_major": env.get("LAYER_MAJOR") == "1", "offload": True, "attention": True, "experts": True, "allocator": None,
           "chunk": [512, None if gate == 0 else 1 << 30]},
          {"kind": "fast", "t": 90.0, "patched": 48, "offloaded": 48, "adapters": {"torch.bfloat16": 9}}, {"kind": "reset", "t": 91.0, **mem},
          {"kind": "eval", "t": 120.0, "loss": 1.5, "seconds": 20.0, "rows": 64, **mem}, {"kind": "ready", "t": 120.0}]
    clock = 120.0                                                     # the warm-up steps take 99 s, the timed ones 9.9, every eighth 19.9
    passes = 1 if env.get("LAYER_MAJOR") == "1" else 4
    for i, (of, m) in enumerate(steps):
        wall = 99.0 if i < rule.WARM else 19.9 if i % 8 == 2 else 9.9
        calls = ["small_calls" if k else "chunked_calls" for k in rule.kept_whole(m, gate, rule.LIMIT if update and gate else None)]
        chunked = calls.count("chunked_calls")
        done = clock + (wall + 0.1)
        ev.append({"kind": "step", "t": done, "i": i, "of": of, "epoch": 1.8e9 + clock, "began": clock, "wall_s": wall, "loss": 1.0,
                   "micro_batches": m, "tokens": sum(r * w for r, w in m), "answer_tokens": 99, "budget": budget,
                   "copies": {"sync": 95 * passes if i else 336},
                   "losses": {"chunked_calls": chunked, "small_calls": 4 - chunked, "stock_calls": 0}, "calls": calls,
                   "logits_limit": rule.LIMIT if update and gate else None,
                   "padding": 5.5, **mem})
        clock = done
        if i == timed - 1 > rule.WARM:
            ev.append({"kind": "host", "t": clock, "wall_s": 320.0})
    ev += [{"kind": "eval", "t": clock + 20, "loss": 1.2, "seconds": 20.0, "rows": 64, **mem}, {"kind": "end", "t": clock + 21, **mem}]
    return ev, {"name": name, "rc": 0, "seconds": clock + 25, "idle_mib": 3, "device_mib": 10900, "device_samples": 400,
                "host": {"VmHWM": 3 * 10**10}}


@pytest.fixture
def read(rule, red, tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "PACKAGE_SHA256", "p" * 64)
    letter = {rule.UPDATED_PACKAGE_SHA256: "a", rule.SET_PACKAGE_SHA256: "s", rule.ROOM_PACKAGE_SHA256: "r", rule.NUMBERED_PACKAGE_SHA256: "n"}
    monkeypatch.setattr(rule, "AMENDED", {run: (arm, letter[digest] * 64) for run, (arm, digest) in rule.AMENDED.items()})

    def go(change=lambda arms, box: None, only=rule.PLANNED, more=False, update=None, room=None):
        arms = {n: list(copy.deepcopy(evidence(rule, n, update=update))) for n in only}
        box = {"run_id": "cc12-3060-1", "cards": 1, "versions": rule.VERSIONS, "gnf4": rule.GNF4_SHA, "e4b": "e" * 40, "package_sha256": "p" * 64,
               "card": rule.CARDS["3060"],
               "card_bytes": int(11.8 * 2**30), "idle_mib": 3, "link_gbps": 11.0, "smi": []}
        plans, w = copy.deepcopy(TABLE), tmp_path
        if update:
            run, digest = next((run, digest) for run, (arm, digest) in rule.AMENDED.items() if (arm,) == only)
            box.update(run_id=f"{run}1", card=rule.CARDS["5070"], card_bytes=12344426496, package_sha256=digest)
            (w / "plan_update.json").write_text(json.dumps(update))
        change(arms, box, plans) if more else change(arms, box)
        (w / "events").mkdir(exist_ok=True)
        (w / "pins.json").write_text(json.dumps(box))
        (w / "plan.json").write_text(json.dumps(plans))
        (w / "processes.jsonl").write_text("".join(json.dumps(p) + "\n" for _, p in arms.values()))
        for n, rows in (room or {}).items():
            (w / f"room_{n}.jsonl").write_text(rows if isinstance(rows, str) else "".join(json.dumps(r) + "\n" for r in rows))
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
    a, long = v["arms"]["default"], v["arms"]["long"]["time"]
    t = a["time"]
    assert t["step_s_median"] == 9.9 and t["step_s_mean"] == pytest.approx(11.15) and t["step_s_range"] == [9.9, 19.9] and t["timed_steps"] == 32
    assert t["load_and_setup_s"] == 100.0 and t["run_evals"] == 22 and a["time_verdict"] == "WITHIN_8_H"
    scale = max(1, TABLE[rule.key("default")]["padded_a_step"] / rule.padded(TABLE[rule.key("default")]["first"][2:34]))
    assert t["run_hours"] == pytest.approx((120 + 1000 * 11.15 * scale + 21 * 20) / 3600)
    assert t["answer_tokens_a_s"] == pytest.approx(99 / 11.15) and a["padding_timed"] == 5.5
    assert (long["run_steps"], long["run_evals"], long["run_rows"], long["distinct_rows"]) == (190, 5, 3014, 3000)
    assert t["clock"]["read"] and t["clock"]["reasons_seen"] == "0x4" and t["clock"]["watts_median"] == 165.5
    assert v["stock_over_default"] == 1.0 and not {"time", "time_verdict"} & set(v["arms"]["long_auto"])
    whole = 10900 * 2**20
    assert a["peak"] == {"allocated": 9 * 10**9, "reserved": 10**10, "requested": 9 * 10**9 - 5, "whole_card_at_least": whole}
    assert a["with_a_desktop"] == {"needs_at_least": whole + 8 * 10**8, "card": int(11.8 * 2**30), "room": True} and a["bound_gb_of_the_measured_steps"] == 11.61


def test_the_projection_by_hand(red):
    """Steps of 10 and 20 s (mean 15), 100 padded tokens where the run has 150: 22.5 s each. 100 steps, 3 evaluations of 6 s after the first."""
    plan = {"padded_a_step": 150.0, "steps": 100, "rows_a_step": 2.0, "train_rows": 180}
    got = red.project(200.0, [10.0, 20.0, 10.0, 20.0], [5.0, 7.0], 100.0, plan)
    assert got["run_hours"] == pytest.approx((200 + 100 * 22.5 + 3 * 6) / 3600) and got["scaled_by"] == 1.5 and got["run_evals"] == 4
    assert got["rows_in_8_h"] == round(2 * (28800 - 200 - 6) / (22.5 + 6 / 50)) and (got["run_rows"], got["distinct_rows"]) == (200, 180)
    assert red.project(200.0, [10.0, 20.0], [6.0], 300.0, plan)["run_hours"] == pytest.approx((200 + 100 * 15 + 3 * 6) / 3600)    # never faster


def slowly(ev, p, longer=50.0):
    """The same process with every step ``longer`` seconds slower, and every stamp after it that much later."""
    late = 0.0
    for e in ev:
        if e["kind"] == "step":
            e.update(began=e["began"] + late, epoch=e["epoch"] + late, wall_s=e["wall_s"] + longer)
            late += longer
        e["t"] += late
    p["seconds"] += late


def test_a_slow_card_can_fit_and_still_be_over_the_hours(read):
    def change(arms, box):
        slowly(*arms["default"])
        arms["default"][1]["device_mib"] = 11500
    v = read(change)
    a = v["arms"]["default"]
    assert (a["verdict"], a["time_verdict"], v["verdict"]) == ("FITS", "OVER_8_H", "READ") and a["time"]["run_hours"] > 16
    assert a["with_a_desktop"]["room"] is False and v["arms"]["long"]["time_verdict"] == "WITHIN_8_H"


def back_off(at):
    """From step ``at`` on the arm runs at half the budget it was asked for."""
    def change(arms, box):
        ev = arms["long"][0]
        s = steps_of(ev)
        ev.insert(ev.index(s[at]), {"kind": "oom", "t": s[at]["began"] + 1, "step": at, "of": s[at]["of"], "micro_batches": s[at]["micro_batches"],
                                    "was": 2048, "budget": 1024, "allocated": 1, "reserved": 1, "requested": 1})
        for x in s[at:]:
            x.update(budget=1024, micro_batches=[[1, 9]] * 4, of=None)
        s[at].update(began=s[at]["began"] + 1, wall_s=s[at]["wall_s"] - 1)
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
        next(e for e in reversed(arms["long"][0]) if e["kind"] == kind).update(allocated=11_000_000_001, reserved=12 * 10**9)
    a = read(change)["arms"]["long"]
    assert a["verdict"] == "DOES_NOT_FIT" and a["how"] == "held more than the bar" and a["peak"]["allocated"] == 11_000_000_001
    assert a["time_verdict"] == "WITHIN_8_H"                          # its steps were the ones asked for


@pytest.mark.parametrize("seen", [4000, None])
@pytest.mark.parametrize("held,room", [(11_000_000_000, True), (11_871_000_000, False)])
def test_the_desktops_room_is_never_taken_from_a_smaller_look(read, seen, held, room):
    """The card is looked at once a second, or not at all; what the allocator reserved is known."""
    def change(arms, box):
        ev, p = arms["default"]
        steps_of(ev)[9].update(reserved=held)
        p["device_mib"] = seen
    a = read(change)["arms"]["default"]
    assert a["verdict"] == "FITS" and a["peak"]["whole_card_at_least"] == (seen and seen * 2**20)
    assert a["with_a_desktop"] == {"needs_at_least": held + 8 * 10**8, "card": int(11.8 * 2**30), "room": room}


def test_running_out_twice_is_followed_down_to_the_budget_it_settled_at(read):
    def change(arms, box):
        back_off(5)(arms, box)
        ev = arms["long"][0]
        s = steps_of(ev)[20]
        ev.insert(ev.index(s), {"kind": "oom", "t": s["began"], "step": 20, "of": None, "micro_batches": s["micro_batches"], "was": 1024, "budget": 512,
                                "allocated": 1, "reserved": 1, "requested": 1})
        for x in steps_of(ev)[20:]:
            x["budget"] = 512
    a = read(change)["arms"]["long"]
    assert a["token_budget"] == {"asked": 2048, "settled": 512} and a["ran_out"]["backed_off_to"] == [1024, 512]

    def lost(arms, box):                                              # the second one's record is missing
        change(arms, box)
        ev = arms["long"][0]
        ev.remove([e for e in ev if e["kind"] == "oom"][1])
    assert "without an out-of-memory" in read(lost)["arms"]["long"]["why"]


@pytest.mark.parametrize("wrong", [dict(was=1024), dict(budget=2048), dict(budget=512)])
def test_a_back_off_that_contradicts_the_budget_in_force_is_void(read, wrong):
    def change(arms, box):
        back_off(5)(arms, box)
        _set("oom", **wrong)(*arms["long"])
    a = read(change)["arms"]["long"]
    assert a["verdict"] == "VOID" and "token budget of" in a["why"], a


@pytest.mark.parametrize("over", [0, 1])
def test_the_bar_itself_still_fits(read, over):
    def change(arms, box):
        steps_of(arms["long"][0])[35].update(allocated=11_000_000_000 + over, reserved=12_000_000_000)
    assert read(change)["arms"]["long"]["verdict"] == ("DOES_NOT_FIT" if over else "FITS")


def _set(kind, which=0, **fields):
    return lambda ev, p: [e for e in ev if e["kind"] == kind][which].update(fields)


def _drop(kind, which=0, field=None):
    def change(ev, p):
        e = [e for e in ev if e["kind"] == kind][which]
        e.pop(field) if field else ev.remove(e)
    return change


def _again(kind):
    return lambda ev, p: ev.insert(3, dict(next(e for e in ev if e["kind"] == kind)))


def _every(**fields):
    return lambda ev, p: [e.update(fields) for e in ev if "allocated" in e]


def _no_work(ev, p):
    s = steps_of(ev)[5]
    s.update(wall_s=0.0, t=s["began"] + 0.5)


def _overlap(ev, p):
    """A step as long as its own stamps say, that began before the one before it was done."""
    s = steps_of(ev)[5]
    s.update(began=s["began"] - 5, wall_s=s["wall_s"] + 5)


def _half_unasked(ev, p):
    """One more step than the run has, at half the token budget, and nothing that says why."""
    last = steps_of(ev)[-1]
    more = dict(last, i=last["i"] + 1, budget=1024, began=last["t"], t=last["t"] + 1.0, wall_s=0.9)
    ev.insert(ev.index(last) + 1, more)
    for e in ev[ev.index(more) + 1:]:
        e["t"] += 1.0


def _nan_first(ev, p):
    _every(allocated=11_500_000_000, reserved=12_000_000_000)(ev, p)
    _set("reset", allocated=float("nan"))(ev, p)


@pytest.mark.parametrize("change,why", [
    (lambda ev, p: ev.insert(9, {"kind": "allocator", "t": 1.0, "message": "CUDA out of memory"}), "did not answer"),
    (_drop("reset"), "one whole process"), (_drop("eval", 1), "one whole process"), (_again("reset"), "one whole process"),
    (_again("eval"), "one whole process"), (_again("end"), "did not end"), (_again("fast"), "one whole process"),
    (_drop("reset", 0, "allocated"), "unreadable"), (_drop("eval", 1, "allocated"), "unreadable"), (_drop("end", 0, "allocated"), "unreadable"),
    (_drop("step", 36, "allocated"), "unreadable"), (_nan_first, "no card can have had"), (_set("step", 36, allocated=float("nan")), "no card"),
    (_every(allocated=0), "no card can have had"), (_every(allocated=11500, reserved=11600), "no card can have had"),
    (_every(reserved=1), "no card can have had"), (_set("step", 9, reserved=13 * 10**9), "no card can have had"),
    (_set("eval", 1, requested=float("inf")), "requested peak"), (_set("eval", 1, loss=float("nan")), "held-out loss"),
    (lambda ev, p: p.update(device_mib=20000), "in use on the card"), (lambda ev, p: p.pop("seconds"), "unreadable"),
    (lambda ev, p: [s.update(wall_s=0.01) for s in steps_of(ev)], "s of work"), (_set("step", 5, wall_s=-5.0), "s of work"),
    (_set("step", 5, wall_s=float("inf")), "s of work"), (_set("step", 5, wall_s=8.9), "s of work"), (_set("step", 5, wall_s=11.1), "s of work"),
    (_set("step", 5, began=0.0), "s of work"), (_overlap, "s of work"), (_no_work, "no time"), (_set("eval", 0, seconds=-1e4), "no time"),
    (_set("eval", 1, seconds=0.01), "an evaluation of"), (_set("eval", 1, seconds=500.0), "an evaluation of"),
    (_set("eval", 0, seconds=60.0), "an evaluation of"), (_set("eval", 0, seconds=float("nan")), "an evaluation of"),
    (_set("ready", t=0.0), "out of order"), (_set("step", 9, t=float("nan")), "out of order"),
    (lambda ev, p: ev.insert(5, ev.pop(-2)), "out of order"), (lambda ev, p: ev.insert(0, ev.pop()), "out of order"),
    (lambda ev, p: ev.append(dict(steps_of(ev)[-1], i=99)), "out of order"), (_half_unasked, "without an out-of-memory"),
    (lambda ev, p: p.update(seconds=5), "a process of 5 s"), (lambda ev, p: p.update(seconds=float("nan")), "a process of")])
def test_a_lost_or_broken_reading_is_never_a_fit(read, change, why):
    v = read(lambda arms, box: change(*arms["default"]))
    a = v["arms"]["default"]
    assert a["verdict"] == "VOID" and why in a["why"], a
    assert v["arms"]["long"]["verdict"] == "FITS" and v["verdict"] == "PART"
    json.dumps(v, allow_nan=False)


@pytest.mark.parametrize("change,why", [
    (lambda ev, p: p.update(rc=124), "time limit"), (lambda ev, p: p.update(rc=-9), "did not end by itself"),
    (lambda ev, p: p.update(idle_mib=5000), "in use before"), (lambda ev, p: p.update(idle_mib=None), "in use before"),
    (lambda ev, p: ev.pop(), "did not end by itself"), (lambda ev, p: ev.remove(steps_of(ev)[-1]), "steps, not"),
    (lambda ev, p: steps_of(ev)[36].update(micro_batches=[[1, 9]] * 4), "not the registered one"),
    (lambda ev, p: steps_of(ev)[35].update(of=1), "not the registered one"), (_set("step", 9, loss=float("nan")), "the loss is"),
    (_set("step", 9, copies={"sync": 380}), "stagings"), (_set("step", 9, copies={"sync": 97}), "stagings"),
    (_set("step", 9, copies={"sync": 93}), "stagings"), (_set("step", 9, copies={}), "stagings"), (_set("step", 9, losses={"chunked_calls": 0, "small_calls": 4, "stock_calls": 0}), "losses"),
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
                                 dict(versions={}), dict(run_id="cc12-5070-1"), dict(cards=2), dict(link_gbps=1.0), dict(idle_mib=5000)])
def test_another_box_is_void(read, box):
    v = read(lambda arms, b: b.update(box))
    assert v["verdict"] == "VOID" and not v["arms"]


def test_other_micro_batches_than_the_registered_ones_are_void(read, rule):
    v = read(lambda arms, box, plans: plans[rule.key("long")]["first"][40 % 34][0].__setitem__(0, 99), more=True)
    assert v["verdict"] == "VOID" and "other micro-batches" in v["why"] and not v["arms"]


def test_a_missing_card_log_costs_only_the_clock(read, monkeypatch, tmp_path, red):
    read()
    (tmp_path / "card_long.txt").write_text("1800000000 not a line\n")
    a = red.reduce(tmp_path)["arms"]["long"]
    assert a["verdict"] == "FITS" and a["time"]["clock"] == {"read": False, "why": "0 samples inside the timed steps"}


# ---- amendment 1 ----------------------------------------------------------------------------------------------------
@pytest.fixture
def again(read):
    """``long_auto`` alone, as a run of Amendment 1 leaves it."""
    return lambda change=lambda arms, box: None, **k: read(change, only=("long_auto",), update=UPDATE, **k)


def test_the_added_steps_are_the_rules_own(rule):
    """The step that ran out goes into chunks, and the added one keeps the most whole logits of all that are measured."""
    listed = TABLE[rule.key("long_auto")]["worst"][str(rule.CHUNK_FROM)]
    whole = {x["step"]: sum(rule.kept_whole(x["micro_batches"], rule.CHUNK_FROM, rule.LIMIT)) for x in listed + UPDATE["more"]}
    assert [x["step"] for x in listed] == [43, 78, 91, 114, 87, 89, 17, 33, 178, 150] and [x["step"] for x in UPDATE["more"]] == [36]
    assert whole[43] == 0 < sum(rule.kept_whole(listed[0]["micro_batches"], rule.CHUNK_FROM)) and max(whole, key=whole.get) == 36
    assert max(sum(rule.kept_whole(m, rule.CHUNK_FROM, rule.LIMIT)) for m in UPDATE["spare"]) < whole[36]
    assert rule.LIMIT == int(2.4 * 2**30) and len(UPDATE["spare"]) == rule.ARMS["long_auto"]["spare"]
    assert rule.steps_wanted("long_auto", TABLE, UPDATE) == rule.steps_wanted("long_auto", TABLE) + 1 == 19


def test_the_limit_is_the_packages(rule):
    pytest.importorskip("torch")
    from experts4bit_qlora.engines import chunked_lm_loss as C
    listed = [x["micro_batches"] for x in TABLE[rule.key("long_auto")]["worst"][str(rule.CHUNK_FROM)]]
    steps = [*TABLE[rule.key("long_auto")]["first"], *listed, *UPDATE["spare"], *(x["micro_batches"] for x in UPDATE["more"])]
    for card in (12344426496, 11 << 30, 12 << 30, (12 << 30) + 1, 4 << 30, 24 << 30):
        assert rule.limit_of(card) == C._update_limit(card, C.AUTO_MIN_LOGITS_BYTES)[0]
        for m in steps:
            whole, small = C.auto_chunks_update([r * w for r, w in m], rule.VOCAB, card), rule.kept_whole(m, rule.CHUNK_FROM)
            assert rule.kept_whole(m, rule.CHUNK_FROM, rule.limit_of(card)) == ([0] * 4 if whole else small)


def test_a_cured_step_and_a_recipe_that_fits(again, rule):
    v = again()
    a = v["arms"]["long_auto"]
    got = a["the_step_that_ran_out"]
    assert v["verdict"] == "READ" and list(v["arms"]) == ["long_auto"] and a["verdict"] == "FITS", v
    assert (got["reading"], got["step"], got["micro_batches"]) == ("CURED", 43, [[3, 516], [3, 525], [3, 540], [3, 574]])
    assert got["counts_match_after_the_first_step"] and [s["step"] for s in got["steps"]] == [
        0, 1, 43, 78, 91, 114, 87, 89, 17, 33, 178, 150, *[None] * 6, 36] and got["allocated"] == 9 * 10**9
    assert a["bound_gb_of_the_measured_steps"] == rule.BOUND_GB["updated"] and "time" not in a and a["steps_taken"] == 19
    assert {"after_steps", "ran_out"}.isdisjoint(a) and a["worst"][-1]["step"] == 36


def by_size(ev, which=2):
    """That step's losses as the older rule takes them."""
    steps_of(ev)[which]["losses"] = {"chunked_calls": 0, "small_calls": 4, "stock_calls": 0}


def test_a_pass_with_whole_logits_is_not_a_cure(again):
    a = again(lambda arms, box: by_size(arms["long_auto"][0]))["arms"]["long_auto"]
    assert a["verdict"] == "FITS" and a["the_step_that_ran_out"]["reading"] == "PASSED_WITH_WHOLE_LOGITS"
    assert a["the_step_that_ran_out"]["counts_match_after_the_first_step"] is False

    def three(arms, box):                                             # nor is one with a single whole loss
        steps_of(arms["long_auto"][0])[2]["losses"] = {"chunked_calls": 3, "small_calls": 1, "stock_calls": 0}
    assert again(three)["arms"]["long_auto"]["the_step_that_ran_out"]["reading"] == "PASSED_WITH_WHOLE_LOGITS"


def test_another_steps_loss_is_said_and_changes_neither_reading(again):
    a = again(lambda arms, box: by_size(arms["long_auto"][0], 18) or steps_of(arms["long_auto"][0])[18]["losses"].update(
        chunked_calls=4, small_calls=0))["arms"]["long_auto"]
    assert (a["verdict"], a["the_step_that_ran_out"]["reading"], a["the_step_that_ran_out"]["counts_match_after_the_first_step"]) == ("FITS", "CURED", False)


def test_the_first_steps_count_is_not_graded(again):
    def change(arms, box):                                            # as a real first step counts, its self-check's calls before its own
        s = steps_of(arms["long_auto"][0])[0]
        s.update(losses={"chunked_calls": 6, "small_calls": 3, "stock_calls": 0}, calls=["small_calls", "chunked_calls"] * 2 + s["calls"])
    got = again(change)["arms"]["long_auto"]["the_step_that_ran_out"]
    assert got["counts_match_after_the_first_step"] and got["steps"][0]["chunked"] == 6 != got["steps"][0]["chunked_by_the_rule"]
    assert got["steps"][0]["the_same_ones"]


def test_two_swapped_calls_keep_the_count_and_show_only_in_the_order(again):
    def change(arms, box):
        s = steps_of(arms["long_auto"][0])[18]
        assert len(set(s["calls"])) == 2 and s["calls"] != s["calls"][::-1]
        s["calls"].reverse()
    a = again(change)["arms"]["long_auto"]
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], got["reading"], got["counts_match_after_the_first_step"]) == ("FITS", "CURED", True)
    assert [r["i"] for r in got["steps"] if not r["the_same_ones"]] == [18]


@pytest.mark.parametrize("at,reading", [(1, "NOT_REACHED"), (2, "RAN_OUT"), (3, "CURED"), (18, "CURED")])
def test_running_out_is_read_by_the_step_it_happened_at(again, at, reading):
    def change(arms, box):
        ev = arms["long_auto"][0]
        s = steps_of(ev)
        ev.insert(ev.index(s[at]), {"kind": "oom", "t": s[at]["began"] + 1, "step": at, "of": s[at]["of"], "micro_batches": s[at]["micro_batches"],
                                    "all_in_chunks": True, "was": 2048, "budget": 1024, "allocated": 1, "reserved": 1, "requested": 1})
        for x in s[at:]:
            x.update(budget=1024, micro_batches=[[1, 9]] * 4, of=None)
        s[at].update(began=s[at]["began"] + 1, wall_s=s[at]["wall_s"] - 1)
        if at < 18:                                                   # and once more at the smaller budget, at a step of that run's own
            ev.insert(ev.index(s[at + 1]), {**ev[ev.index(s[at]) - 1], "t": s[at + 1]["began"], "step": at + 1, "of": 76, "was": 1024, "budget": 512})
            for x in s[at + 1:]:
                x["budget"] = 512
    v = again(change)
    a = v["arms"]["long_auto"]
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], got["reading"], v["verdict"]) == ("DOES_NOT_FIT", reading, "READ"), a
    assert a["ran_out"]["after_steps"] == at and len(got["steps"]) == at and got["to_be_all_in_chunks"] == (True if reading == "RAN_OUT" else None)


def dies(at, **said):
    """The process ends out of memory in step ``at``, where the trainer has no answer: in the clip or the optimizer."""
    def change(arms, box):
        ev, p = arms["long_auto"]
        s = steps_of(ev)[at]
        del ev[ev.index(s):]
        ev.append({"kind": "died", "t": s["t"], "type": "OutOfMemoryError", "out_of_memory": True, "message": "CUDA out of memory", "step": at,
                   "of": s["of"], "micro_batches": s["micro_batches"], "all_in_chunks": False, "allocated": 11, "reserved": 11, "requested": 11, **said})
        p["rc"] = 1
    return change


@pytest.mark.parametrize("at,reading", [(0, "NOT_REACHED"), (1, "NOT_REACHED"), (2, "RAN_OUT"), (3, "CURED"), (18, "CURED")])
def test_dying_out_of_memory_is_read_by_the_step_it_happened_in(again, at, reading):
    v = again(dies(at))
    a = v["arms"]["long_auto"]
    got = a["the_step_that_ran_out"]
    assert (a["verdict"], a["how"], got["reading"], v["verdict"]) == ("DOES_NOT_FIT", "ran out of memory and died", reading, "READ"), a
    assert got["to_be_all_in_chunks"] == (False if reading == "RAN_OUT" else None) and a["ran_out"]["after_steps"] == at


def test_dying_between_the_steps_says_nothing_of_the_step(again):
    a = again(dies(2, of=None, micro_batches=None))["arms"]["long_auto"]
    assert (a["verdict"], a["the_step_that_ran_out"]["reading"]) == ("DOES_NOT_FIT", "NOT_REACHED")


def test_running_out_on_other_micro_batches_is_void(again):
    a = again(dies(2, micro_batches=[[1, 9]] * 4))["arms"]["long_auto"]
    assert a["verdict"] == "VOID" and "other micro-batches" in a["why"]


@pytest.mark.parametrize("made", [0, 2])
def test_running_out_while_the_micro_batches_are_made_is_that_step(again, made):
    a = again(dies(2, micro_batches=[[3, 516], [3, 525]][:made], all_in_chunks=None))["arms"]["long_auto"]
    assert a["verdict"] == "DOES_NOT_FIT" and a["the_step_that_ran_out"]["reading"] == "RAN_OUT" and a["the_step_that_ran_out"]["to_be_all_in_chunks"] is None


def _without_the_last(ev, p):
    """A process that ended one step early, its later stamps moved up."""
    last = steps_of(ev)[-1]
    for e in ev[ev.index(last) + 1:]:
        e["t"] -= last["wall_s"] + 0.1
    ev.remove(last)


def test_a_cured_step_over_the_bar_does_not_fit(again):
    a = again(lambda arms, box: steps_of(arms["long_auto"][0])[18].update(allocated=11_000_000_001, reserved=12 * 10**9))["arms"]["long_auto"]
    assert (a["verdict"], a["how"], a["the_step_that_ran_out"]["reading"]) == ("DOES_NOT_FIT", "held more than the bar", "CURED")


@pytest.mark.parametrize("change,why", [
    (_without_the_last, "18 steps, not 19"), (_set("step", 18, of=64), "not the registered one"),
    (_set("step", 14, micro_batches=[[1, 9]] * 4), "not the registered one"), (_set("step", 2, micro_batches=[[1, 9]] * 4), "not the registered one"),
    (_set("start", steps=18), "other settings"), (_set("step", 4, logits_limit=None), "not the registered"),
    (_set("step", 4, logits_limit=1 << 30), "not the registered"), (_drop("step", 4, "logits_limit"), "unreadable"),
    (_set("step", 2, losses={"chunked_calls": 5, "small_calls": -1, "stock_calls": 0}), "the losses"),
    (_set("step", 2, losses={"chunked_calls": 3, "small_calls": 0, "stock_calls": 1}), "the losses"),
    (_set("step", 2, losses={"chunked_calls": 4, "small_calls": 4, "stock_calls": 0}), "the losses")])
def test_an_amended_run_with_other_evidence_is_void(again, change, why):
    v = again(lambda arms, box: change(*arms["long_auto"]))
    a = v["arms"]["long_auto"]
    assert (a["verdict"], v["verdict"]) == ("VOID", "VOID") and why in a["why"] and "the_step_that_ran_out" not in a, a


@pytest.mark.parametrize("box", [dict(package_sha256="p" * 64), dict(run_id="cc12-5070-1"), dict(card="NVIDIA GeForce RTX 3060"),
                                 dict(card_bytes=11 << 30), dict(card_bytes=(12 << 30) + (1 << 26))])
def test_an_amended_run_on_another_box_is_void(again, box):
    v = again(lambda arms, b: b.update(box))
    assert v["verdict"] == "VOID" and not v["arms"]


def test_other_added_steps_are_void(again, tmp_path, red):
    again()
    (tmp_path / "plan_update.json").write_text(json.dumps({**UPDATE, "more": []}))
    assert "other micro-batches" in red.reduce(tmp_path)["why"]
    (tmp_path / "plan_update.json").unlink()
    assert red.reduce(tmp_path)["verdict"] == "VOID"


def test_the_amendment_says_what_the_constants_say(rule):
    text = re.sub(r"\s+", " ", (KIT / "CC12-PREREG-AMENDMENT-1.md").read_text())
    listed = TABLE[rule.key("long_auto")]["worst"][str(rule.CHUNK_FROM)]
    whole = [sum(rule.kept_whole(x["micro_batches"], rule.CHUNK_FROM)) * 4 * rule.VOCAB / 2**30 for x in (listed[0], *UPDATE["more"])]
    for s in (f"({', '.join(str(x['step']) for x in listed[:-1])}, {listed[-1]['step']})", "(151 to 156)", "**The 19th is step 36.**", "takes 19 steps",
              f"({rule.LIMIT / 2**30:.1f} GiB on 12 GB)", f"keeps {whole[1]:.2f} GiB", f"holds {whole[0]:.2f} GiB",
              f"at most {rule.BOUND_GB['updated']:.2f} GB", f"{rule.BOUND_GB['long_auto']:.2f} before", f"more than {rule.MAX_ALLOCATED / 1e9:.1f} GB allocated"):
        assert s in text, s


# ---- amendment 2 ----------------------------------------------------------------------------------------------------
@pytest.fixture
def with_the_setting(read):
    """``long_set`` alone, as a run of Amendment 2 leaves it."""
    return lambda change=lambda ev, proc: None, **k: read(lambda arms, box: change(*arms["long_set"]), only=("long_set",), update=UPDATE, **k)


def test_amendment_2_takes_amendment_1s_steps_with_the_plans_setting(rule):
    a, b, c = (rule.ARMS[n] for n in ("long_auto", "long_set", "long"))
    assert b["env"] == c["env"] == {**a["env"], "E4B_CHUNKED_LM_LOSS": "1"} and {k: b[k] for k in ("rows", "timed", "spare", "run")} == {
        k: a[k] for k in ("rows", "timed", "spare", "run")}
    assert rule.key("long_set") == rule.key("long_auto") and rule.worst_by("long_set") == rule.worst_by("long_auto") != rule.worst_by("long")
    assert rule.steps_wanted("long_set", TABLE, UPDATE) == rule.steps_wanted("long_auto", TABLE, UPDATE) == 19


def test_the_steps_that_ran_out_run_with_the_setting(with_the_setting, rule):
    v = with_the_setting()
    a = v["arms"]["long_set"]
    assert v["verdict"] == "READ" and list(v["arms"]) == ["long_set"] and a["verdict"] == "FITS", v
    after = [43, 78, 91, 114, 87, 89, 17, 33, 178, 150, 151, 152, 153, 154, 155, 156, 36]
    assert [x["step"] for x in a["worst"]] == after and [n for n, _ in a["allocated_by_step"]] == [0, 1, *after] and a["steps_taken"] == 19
    assert a["bound_gb_of_the_measured_steps"] == rule.BOUND_GB["long_set"] and {"time", "the_step_that_ran_out", "ran_out"}.isdisjoint(a)


def _runs_out(at, **other):
    """The run runs out in its step ``at`` and goes on with half the budget. ``other`` is what that event says instead."""
    def change(ev, proc):
        s = steps_of(ev)
        ev.insert(ev.index(s[at]), {"kind": "oom", "t": s[at]["began"] + 1, "step": at, "of": s[at]["of"], "micro_batches": s[at]["micro_batches"],
                                    "all_in_chunks": None, "was": 2048, "budget": 1024, "allocated": 10**10, "reserved": 11 * 10**9, "requested": 1,
                                    **other})
        for x in s[at:]:
            x.update(budget=1024, began=x["began"] + 2 if x is s[at] else x["began"], wall_s=x["wall_s"] - 2 if x is s[at] else x["wall_s"])
    return change


@pytest.mark.parametrize("at,made", [(0, 4), (2, 4), (4, 4), (4, 1), (12, 4), (17, 4), (18, 4)])
def test_running_out_with_the_setting_does_not_fit_and_names_the_step(with_the_setting, at, made):
    def change(ev, proc):
        _runs_out(at, micro_batches=steps_of(ev)[at]["micro_batches"][:made])(ev, proc)
    a = with_the_setting(change)["arms"]["long_set"]
    of = {0: 0, 2: 43, 4: 91, 12: 151, 17: 156, 18: 36}[at]
    assert (a["verdict"], a["ran_out"]["of"], a["ran_out"]["after_steps"], a["ran_out"]["where"]) == ("DOES_NOT_FIT", of, at, "in this step"), a


@pytest.mark.parametrize("other", [dict(of=36), dict(of=None), dict(of=12), dict(step=11), dict(micro_batches=[]), dict(micro_batches=[[1, 9]])])
def test_running_out_is_not_pinned_on_a_step_the_evidence_contradicts(with_the_setting, other):
    a = with_the_setting(_runs_out(12, **other))["arms"]["long_set"]
    assert (a["verdict"], a["how"]) == ("DOES_NOT_FIT", "backed off to a smaller token budget") and a["ran_out"]["after_steps"] == 12
    assert (a["ran_out"]["of"], a["ran_out"]["where"]) == (None, "in a step the evidence does not name")


@pytest.mark.parametrize("keep,died,where", [
    ("reset", dict(step=0, of=None, micro_batches=None), (None, "outside a step")),                     # the first evaluation
    (3, dict(step=4, of=91), (91, "in this step")), (3, dict(step=4, of=36), (None, "in a step the evidence does not name")),
    (3, dict(step=4, of=None, micro_batches=None), (None, "outside a step")),                           # between two steps
    (18, dict(step=19, of=None, micro_batches=None), (None, "outside a step"))])                        # the last evaluation
def test_dying_out_of_memory_with_the_setting(with_the_setting, keep, died, where):
    def change(ev, proc):
        s = steps_of(ev)
        cut = next(e for e in ev if e["kind"] == "reset") if keep == "reset" else s[keep]
        event = {"kind": "died", "t": cut["t"] + 1, "type": "OutOfMemoryError", "out_of_memory": True, "message": "CUDA out of memory.",
                 "all_in_chunks": None, "allocated": 10**10, "reserved": 11 * 10**9, "requested": 1, **died}
        event.setdefault("micro_batches", s[4]["micro_batches"])
        ev[ev.index(cut) + 1:] = [event]
        proc.update(rc=1, seconds=event["t"] + 5)
    a = with_the_setting(change)["arms"]["long_set"]
    assert (a["verdict"], a["how"]) == ("DOES_NOT_FIT", "ran out of memory and died"), a
    assert (a["ran_out"]["of"], a["ran_out"]["where"]) == where


def test_over_the_bar_with_the_setting_does_not_fit(with_the_setting):
    a = with_the_setting(lambda ev, proc: steps_of(ev)[13].update(allocated=11 * 10**9 + 1, reserved=11 * 10**9 + 2))["arms"]["long_set"]
    assert (a["verdict"], a["how"]) == ("DOES_NOT_FIT", "held more than the bar") and max(a["allocated_by_step"], key=lambda x: x[1])[0] == 152


def test_the_self_checking_first_step_is_not_judged_by_its_losses(with_the_setting):
    assert with_the_setting(lambda ev, proc: by_size(ev, 0))["arms"]["long_set"]["verdict"] == "FITS"


@pytest.mark.parametrize("change,why", [
    (_set("step", 1, losses={"chunked_calls": 3, "small_calls": 1, "stock_calls": 0}), "the losses"),
    (_set("step", 4, losses={"chunked_calls": 0, "small_calls": 4, "stock_calls": 0}), "the losses"),
    (_set("step", 18, losses={"chunked_calls": 3, "small_calls": 0, "stock_calls": 1}), "the losses"),
    (_without_the_last, "18 steps, not 19"), (_set("step", 18, of=64), "not the registered one"), (_set("step", 4, of=43), "not the registered one"),
    (_set("step", 12, of=None), "not the registered one"), (_set("step", 12, of=152), "not the registered one"),
    (_set("step", 17, of=None), "not the registered one"), (_set("step", 17, of=36), "not the registered one"), (_drop("step", 17, "of"), "unreadable"),
    (_set("step", 4, calls=["chunked_calls"] * 3 + ["small_calls"]), "its calls"), (_set("step", 12, calls=[]), "its calls"),
    (_set("step", 4, micro_batches=[[1, 9]] * 4), "not the registered one"), (_set("start", chunk=[512, 1 << 30]), "another recipe")])
def test_a_run_with_the_setting_and_other_evidence_is_void(with_the_setting, change, why):
    v = with_the_setting(change)
    assert v["verdict"] == "VOID" and why in v["arms"]["long_set"]["why"], v


THE_3060 = dict(run_id="cc12-3060c-1", card="NVIDIA GeForce RTX 3060", card_bytes=12489916416)


def test_amendment_3_reads_the_other_card_alike(read, rule):
    v = read(lambda arms, b: b.update(THE_3060), only=("long_set",), update=UPDATE)
    assert v["verdict"] == "READ" and v["arms"]["long_set"]["verdict"] == "FITS" and v["box"]["card"] == rule.CARDS["3060"], v
    assert v["arms"]["long_set"]["steps_taken"] == 19 and len(v["arms"]["long_set"]["allocated_by_step"]) == 19


@pytest.mark.parametrize("box", [dict(run_id="cc12-5070u-1"), dict(run_id="cc12-5070-1"), dict(package_sha256="a" * 64), dict(card="NVIDIA GeForce RTX 3060"),
                                 {**THE_3060, "card": "NVIDIA GeForce RTX 5070"}, {**THE_3060, "package_sha256": "p" * 64}, {**THE_3060, "run_id": "cc12-3060-1"}])
def test_a_run_with_the_setting_on_another_box_is_void(read, box):
    v = read(lambda arms, b: b.update(box), only=("long_set",), update=UPDATE)
    assert v["verdict"] == "VOID" and not v["arms"]


# ---- Amendment 4 --------------------------------------------------------------------------------------------------------
CARD_M, MIB = 12386893824, 1 << 20


def free_memory(rule):
    """What the watch of a run that keeps the margin leaves: a sample every tenth of a second, the four looks, and what the package kept."""
    ev, _ = evidence(rule, "long_set", update=UPDATE)
    steps, end = steps_of(ev), next(e["t"] for e in ev if e["kind"] == "end")

    def look(t, free, reserved):
        return {"t": t, "free": free * MIB, "total": CARD_M, "reserved": reserved * MIB}
    kept = {"total": CARD_M, "outside": 200 * MIB, "margin": 256 * MIB, "cap": CARD_M - 456 * MIB, "free": 5000 * MIB}
    rows = [{"kind": "stream", "before": look(80.0, 9000, 2000), "after": look(80.01, 8990, 2000)},
            {"kind": "margin", "before": look(119.9, 5000, 6613), "after": look(119.95, 5000, 6613)}, {"kind": "kept", "t": 119.96, "kept": kept},
            {"kind": "backward", "before": look(150.0, 900, 10713), "after": look(170.0, 300, 11283)}]
    rows += [{"t": k / 10, "free": (9000 if k < 1200 else 230 if k != 5000 else 180) * MIB} for k in range(10, int(end * 10))]
    assert steps[0]["began"] == 120.0 and steps[-1]["t"] > 500
    return sorted(rows, key=lambda r: r.get("t") or r["before"]["t"])


@pytest.fixture
def with_room(read, rule):
    """A run of Amendment 4: Amendment 2's arm, with the package that keeps room for the driver and the watch beside it."""
    def go(change=lambda rows: None, arm=lambda ev, proc: None, **box):
        rows = free_memory(rule)
        other = change(rows)
        rows = rows if other is None else other

        def both(arms, b):
            b.update({"run_id": "cc12-5070m-1", "package_sha256": rule.package_of("cc12-5070m-1"), "card_bytes": CARD_M, **box})
            arm(*arms["long_set"])
        return read(both, only=("long_set",), update=UPDATE, room={"long_set": rows})
    return go


def test_the_room_that_was_kept(with_room, rule):
    v = with_room()
    a = v["arms"]["long_set"]
    r = a["room"]
    assert (v["verdict"], a["verdict"], r["reading"]) == ("READ", "FITS", "KEPT"), v
    assert r["least_free"] == 180 * MIB and r["in_step"] == next(s["of"] for s in steps_of(evidence(rule, "long_set", update=UPDATE)[0]) if s["t"] >= 500)
    assert 9.9 < r["samples_a_second"] < 10.1 and r["longest_gap_s"] < 0.2 and r["least_free_afterwards"] == 230 * MIB
    assert r["around"]["stream"]["free"] == [9000 * MIB, 8990 * MIB] and r["around"]["stream"]["outside_pytorch"][1] - r["around"]["stream"]["outside_pytorch"][0] == 10 * MIB
    assert r["around"]["backward"]["outside_pytorch"][1] - r["around"]["backward"]["outside_pytorch"][0] == 30 * MIB and r["package"]["margin"] == 256 * MIB


def _sample(at, free):
    """The sample at ``at`` seconds says ``free`` MiB."""
    def change(rows):
        next(r for r in rows if r.get("t") == at and "kind" not in r)["free"] = free * MIB
    return change


@pytest.mark.parametrize("at,free,reading", [
    (400.0, 128, "KEPT"), (400.0, 127, "NOT_KEPT"), (120.0, 127, "NOT_KEPT"), (119.9, 5, "KEPT")])      # the last one is before the margin was set
def test_the_bar_is_on_every_sample_from_the_margin_on(with_room, at, free, reading):
    a = with_room(_sample(at, free))["arms"]["long_set"]
    assert (a["verdict"], a["room"]["reading"], a["room"]["least_free"]) == ("FITS", reading, min(free, 180) * MIB if at != 119.9 else 180 * MIB), a


def test_a_look_after_the_last_step_is_apart(with_room, rule):
    last = steps_of(evidence(rule, "long_set", update=UPDATE)[0])[-1]["t"]
    inside, after = (int(last * 10) - 1) / 10, (int(last * 10) + 2) / 10
    a, b = (with_room(_sample(t, 7))["arms"]["long_set"]["room"] for t in (inside, after))
    assert (a["reading"], a["in_step"]) == ("NOT_KEPT", 36) and (b["reading"], b["least_free"], b["least_free_afterwards"]) == ("KEPT", 180 * MIB, 7 * MIB)


def _cut(a, b):
    return lambda rows: [r for r in rows if "kind" in r or not a < r["t"] < b]


def _every_nth(n):
    """Every look by name, and one sample in ``n``."""
    return lambda rows: [r for k, r in enumerate(rows) if "kind" in r or k % n == 0]


def _less(kind):
    return lambda rows: [r for r in rows if r.get("kind") != kind]


def _with(kind, **fields):
    def change(rows):
        r = next(r for r in rows if r.get("kind") == kind)
        r.update({k: {**r[k], **v} if isinstance(v, dict) else v for k, v in fields.items()})
    return change


def _failed(a, b):
    """The samples between ``a`` and ``b`` seconds could not be taken."""
    return lambda rows: [{"kind": "unread", "t": r["t"], "why": "x"} if "kind" not in r and a < r["t"] < b else r for r in rows]


@pytest.mark.parametrize("change,why", [
    (_failed(300, 304.55), "45 of "), (_failed(300, 300.15), "1 of "), (lambda rows: [*rows[:-1], {"kind": "unread", "t": rows[-1]["t"], "why": "x"}], "1 of "), (_with("stream", before=None), "1 of "),
    (_cut(300, 306), "without a sample"), (_cut(119.9, 126), "without a sample"), (_cut(-1, 10**6), "without a sample"),
    (_every_nth(40), "samples a second"), (_every_nth(3), "only 3.33 samples a second"), (_less("stream"), "not one of each"), (_less("kept"), "not one of each"), (_less("backward"), "not one of each"),
    (lambda rows: [*rows, next(r for r in rows if r.get("kind") == "margin")], "not one of each"),
    (_with("kept", kept=None), "the package kept None"), (_with("kept", kept={"margin": 128 * MIB}), "the package kept"),
    (_with("kept", kept={"margin": 128 * MIB, "cap": CARD_M - 328 * MIB}), "the package kept"),       # a cap that fits it, but not the registered margin
    (_with("kept", kept={"cap": CARD_M}), "the package kept"), (_with("kept", t=121.0), "not in this order"),
    (_with("backward", before={"t": 119.0}), "not in this order"), (_with("backward", after=None), "1 of "), (_with("backward", after={"t": 300.0}), "not in this order"),
    (_with("stream", after={"t": 200.0}), "not in this order"), (_with("stream", after={"t": 79.0}), "ended before it began"),
    (_with("stream", before={"total": 24 * 10**9}), "cannot be"), (_with("margin", before={"reserved": 9000 * MIB}), "cannot be"),
    (_sample(400.0, -1), "out of order"), (_sample(400.0, 13000), "out of order"), (_sample(400.0, float("nan")), "out of order"),
    (lambda rows: [*rows, {"t": 200.0, "free": 230 * MIB}], "out of order"),
    (lambda rows: "", "not one of each"), (lambda rows: "{", "unreadable"), (lambda rows: '{"t": 1}\n', "not one of each")])
def test_a_watch_that_did_not_see_everything_is_unread_and_the_steps_are_still_read(with_room, change, why):
    a = with_room(change)["arms"]["long_set"]
    assert (a["verdict"], a["room"]["reading"]) == ("FITS", "UNREAD") and why in a["room"]["why"], a["room"]


def test_a_missing_watch_is_unread(read, rule):
    v = read(lambda arms, b: b.update(run_id="cc12-5070m-1", package_sha256=rule.package_of("cc12-5070m-1"), card_bytes=CARD_M), only=("long_set",), update=UPDATE)
    assert v["arms"]["long_set"]["verdict"] == "FITS" and v["arms"]["long_set"]["room"]["reading"] == "UNREAD"


def test_running_out_and_the_room_are_two_readings(with_room):
    """The trainer's retry leaves the steps after it, so the room is read over all of them; the steps do not fit all the same."""
    a = with_room(arm=_runs_out(4))["arms"]["long_set"]
    assert (a["verdict"], a["ran_out"]["of"], a["room"]["reading"]) == ("DOES_NOT_FIT", 91, "KEPT"), a


ERRORS = {"PyTorch": {"type": "OutOfMemoryError", "code": None, "message": "CUDA out of memory. Tried to allocate 2.00 GiB."},
          "CUDA": {"type": "AcceleratorError", "code": 2, "message": "CUDA error: out of memory"}}


@pytest.mark.parametrize("said,whose,message", [(dict(error=e), k, e["message"]) for k, e in ERRORS.items()] + [
    ({}, "unknown", None), (dict(error=None), "unknown", None), (dict(error={"type": "RuntimeError", "message": "x"}), "unknown", "x")])
def test_whose_error_it_was_is_read_from_that_very_failure(with_room, said, whose, message):
    """And never from a later one: here PyTorch's own error, two steps on, is the first message the allocator left."""
    def change(ev, proc):
        _runs_out(4, micro_batches=steps_of(ev)[4]["micro_batches"][:1], **said)(ev, proc)
        s = steps_of(ev)[6]
        ev[ev.index(s):ev.index(s)] = [
            {"kind": "allocator", "t": s["began"] + 1, "message": "CUDA out of memory. A later one."},
            {"kind": "oom", "t": s["began"] + 1, "step": 6, "of": 87, "micro_batches": [], "all_in_chunks": None, "was": 1024, "budget": 512,
             "allocated": 10**10, "reserved": 11 * 10**9, "requested": 1, "error": ERRORS["PyTorch"]}]
        s.update(began=s["began"] + 2, wall_s=s["wall_s"] - 2)
        for x in steps_of(ev)[6:]:
            x["budget"] = 512
    a = with_room(arm=change)["arms"]["long_set"]
    assert a["verdict"] == "DOES_NOT_FIT", a
    r = a["ran_out"]
    assert (r["of"], r["times"], r["whose_error"], r["message"], r["every_error"]) == (91, 2, whose, message, [whose, "PyTorch"]), r


def test_dying_of_cudas_own_error_is_running_out(with_room):
    def change(ev, proc):
        s = steps_of(ev)
        event = {"kind": "died", "t": s[3]["t"] + 1, "type": "AcceleratorError", "out_of_memory": True, "message": ERRORS["CUDA"]["message"], "step": 4, "of": 91,
                 "micro_batches": s[4]["micro_batches"], "all_in_chunks": None, "allocated": 10**10, "reserved": 11 * 10**9, "requested": 1, "error": ERRORS["CUDA"]}
        ev[ev.index(s[3]) + 1:] = [event]
        proc.update(rc=1, seconds=event["t"] + 5)
    a = with_room(arm=change)["arms"]["long_set"]
    assert (a["verdict"], a["how"], a["ran_out"]["of"], a["ran_out"]["whose_error"], a["ran_out"]["every_error"]) == (
        "DOES_NOT_FIT", "ran out of memory and died", 91, "CUDA", ["CUDA"]), a
    assert a["room"]["reading"] == "KEPT" and a["room"]["in_step"] is not None


@pytest.mark.parametrize("before_it,reading,least", [(0.5, "NOT_KEPT", 9), (-0.5, "KEPT", 230)])
@pytest.mark.parametrize("i,of", [(0, 0), (1, 1), (4, 91)])
def test_the_last_moments_of_a_run_that_died_are_under_the_bar(with_room, rule, i, of, before_it, reading, least):
    """The step it died in never ended, and that is where the card was fullest. It may have been the first, with no whole step to look back to."""
    whole = steps_of(evidence(rule, "long_set", update=UPDATE)[0])
    dead = whole[i - 1]["t"] + 5 if i else whole[0]["t"] - 5

    def change(ev, proc):
        s = steps_of(ev)
        event = {"kind": "died", "t": dead, "type": "AcceleratorError", "out_of_memory": True, "message": ERRORS["CUDA"]["message"], "step": i, "of": of,
                 "micro_batches": s[i]["micro_batches"], "all_in_chunks": None, "allocated": 10**10, "reserved": 11 * 10**9, "requested": 1, "error": ERRORS["CUDA"]}
        ev[ev.index(s[i]):] = [event]
        proc.update(rc=1, seconds=dead + 5)
    a = with_room(_sample(round(dead - before_it, 1), 9), change)["arms"]["long_set"]
    r = a["room"]
    assert (a["verdict"], a["ran_out"]["of"], a["ran_out"]["whose_error"]) == ("DOES_NOT_FIT", of, "CUDA"), a
    assert (r["reading"], r["least_free"]) == (reading, least * MIB) and (reading == "KEPT" or r["in_step"] is None), r


def test_a_first_step_that_was_tried_again_does_not_blind_the_watch(with_room):
    """Its first backward ran in the attempt that failed, before the step that counts began."""
    def change(ev, proc):
        _runs_out(0, error=ERRORS["PyTorch"])(ev, proc)
        s = steps_of(ev)[0]
        later = 40.0
        next(e for e in ev if e["kind"] == "oom")["t"] = s["began"] - 2 + later
        s.update(began=s["began"] - 1 + later, wall_s=s["wall_s"] + 1 - later)
    a = with_room(arm=change)["arms"]["long_set"]
    assert (a["verdict"], a["ran_out"]["of"], a["ran_out"]["whose_error"], a["room"]["reading"]) == ("DOES_NOT_FIT", 0, "PyTorch", "KEPT"), a


def test_only_a_run_of_amendment_4_reads_the_room(with_the_setting, rule):
    assert "room" not in with_the_setting()["arms"]["long_set"]
    assert [r for r in ("cc12-5070m-1", "cc12-3060m-2", "cc12-5070c-1", "cc12-3060c-1", "cc12-5070u-1", "cc12-5070-1", "cc12-5070mm-1", "cc12-4070sm-1")
            if rule.watches_the_room(r)] == ["cc12-5070m-1", "cc12-3060m-2"]


@pytest.mark.parametrize("box", [dict(package_sha256="s" * 64), dict(card="NVIDIA GeForce RTX 3060"), dict(run_id="cc12-3060m-1"), dict(run_id="cc12-5070c-1"),
                                 dict(package_sha256="n" * 64), dict(run_id="cc12-5070m-2")])       # the corrected package under the first id, and the reverse
def test_a_run_of_amendment_4_on_another_box_is_void(with_room, box):
    v = with_room(**box)
    assert v["verdict"] == "VOID" and not v["arms"], v


def test_the_repeat_is_read_as_the_first_box_would_have_been(with_room):
    first, again = with_room(), with_room(run_id="cc12-5070m-2", package_sha256="n" * 64)
    assert first["verdict"] == again["verdict"] == "READ" and first["arms"] == again["arms"]
    assert again["arms"]["long_set"]["room"]["reading"] == "KEPT"


def test_amendment_2_says_what_the_constants_say(rule):
    text = re.sub(r"\s+", " ", (KIT / "CC12-PREREG-AMENDMENT-2.md").read_text())
    listed, own = ([x["step"] for x in TABLE[rule.key("long_set")]["worst"][g]] for g in (rule.worst_by("long_set"), rule.worst_by("long")))
    assert f"0, 1, then {', '.join(map(str, listed))}, then 151 to 156, then 36." in text
    assert f"picks five as the worst: {', '.join(map(str, own[:-1]))} and {own[-1]}." in text and set(own) - {*listed, 36} == {90}
    assert f"at most {rule.BOUND_GB['long_set']:.2f} GB" in text and f"more than {rule.MAX_ALLOCATED / 1e9:.1f} GB allocated" in text
    assert "at 2,048 tokens" in text and rule.settings("long_set")["TOKEN_BUDGET"] == 2048
    ran = {b: {s["of"]: s["allocated"] / 1e9 for s in map(json.loads, (KIT / "receipts" / b / "events" / "long.jsonl").read_text().splitlines())
               if s["kind"] == "step"} for b in ("cc12-3060-1", "cc12-5070-1")}
    a, b = ran.values()
    assert f"at {a[89]:.2f} and {b[89]:.2f} GB" in text and f"no more than {max(a[90], b[90]):.2f} GB" in text
    assert not {43, 91, 36} & (a.keys() | b.keys())


def test_amendment_3_says_what_the_constants_and_the_receipts_say(rule):
    text, second = (re.sub(r"\s+", " ", (KIT / f"CC12-PREREG-AMENDMENT-{n}.md").read_text()) for n in (3, 2))
    tree = re.compile(r"package tree `([0-9a-f]{40})`")
    assert tree.findall(text) == tree.findall(second) and f"at most {rule.BOUND_GB['long_set']:.2f} GB" in text
    b = KIT / "receipts" / "cc12-3060-1"
    ran, card = json.loads((b / "verdict.json").read_text())["arms"]["long_auto"]["ran_out"], json.loads((b / "pins.json").read_text())["card_bytes"]
    total, free, used, idle = (float(re.search(p, ran["message"])[1]) for p in (
        r"capacity of ([\d.]+) GiB", r"of which ([\d.]+) MiB is free", r"memory ([\d.]+) GiB is allocated", r"and ([\d.]+) GiB is reserved"))
    outside = (total - free / 1024 - used - idle) * 2**30 / 1e9
    larger = max(json.loads((KIT / "receipts" / x / "pins.json").read_text())["card_bytes"] for x in ("cc12-5070-1", "cc12-5070u-1"))
    assert (ran["of"], ran["backed_off_to"]) == (43, [1024]) and "too, at step 43" in text and "went on at 1,024 tokens" in text
    assert f"reports {card / 1e9:.2f} GB, {(card - larger) / 1e9:.2f} more than" in text and f"held {idle:.2f} GiB" in text
    assert f"about {outside:.2f} GB of the card" in text and f"{card / 1e9 - outside - idle * 2**30 / 1e9:.1f} GB in use would fill" in text
    assert "$1.10 is used" in text and "$1.10 is used" in second and "at most $2.23 in all" in text and round(1.10 + 0.60 + 0.53, 2) == 2.23


def _outside_pytorch(box, arm):
    """MiB: the card's fullest one-second sample less PyTorch's highest reservation, for the first evaluation, and at most in a later step."""
    folder = KIT / "receipts" / box
    log = folder / f"card_{arm}.txt"
    text = log.read_text() if log.exists() else gzip.decompress(log.with_name(log.name + ".gz").read_bytes()).decode()
    card = [(int(x.split(" ", 1)[0]), int(x.split(", ")[4])) for x in text.splitlines()]
    ev = [json.loads(x) for x in (folder / "events" / f"{arm}.jsonl").read_text().splitlines()]
    steps, first = steps_of(ev), next(e for e in ev if e["kind"] == "eval")
    start = steps[0]["epoch"] - steps[0]["began"]

    def outside(begun, done, reserved):
        return max(used for at, used in card if begun + 1 <= at <= done) - reserved / MIB
    return outside(start + first["t"] - first["seconds"], start + first["t"], first["reserved"]), max(
        (outside(x["epoch"], x["epoch"] + x["wall_s"], x["reserved"]) for x in steps[1:]), default=None), ev


def test_amendment_4_says_what_the_constants_and_the_receipts_say(rule):
    text = re.sub(r"\s+", " ", (KIT / "CC12-PREREG-AMENDMENT-4.md").read_text())
    for said in (f"so that {rule.MARGIN_MIB} MiB of a card", f"at least {rule.LEAST_FREE_MIB} MiB of the card were free at every sample",
                 f"over {rule.LONGEST_GAP_S:.0f} s without a sample", f"fewer than {rule.LEAST_SAMPLES_A_S:.0f} samples a second overall"):
        assert said in text, said
    assert "ten times a second" in text and rule.SAMPLE_S == 0.1
    # the package's own numbers
    from experts4bit_qlora.engines import card_memory
    assert (card_memory.MARGIN_MIB, card_memory.SMALL_CARD_GIB) == (rule.MARGIN_MIB, 16) and "a card of up to 16 GB" in text
    # the run it stands beside
    ran = steps_of([json.loads(x) for x in (KIT / "receipts" / "cc12-3060c-1" / "events" / "long_set.jsonl").read_text().splitlines()])
    assert f"{sum(s['wall_s'] for s in ran):.1f} s for the 19 steps and {sum(s['wall_s'] for s in ran[1:]):.1f} s without the first" in text
    assert [max(ran, key=lambda s: s[k])["of"] for k in ("allocated", "reserved")] == [33, 36] and "33 and 36 are among them" in text
    # what grew outside PyTorch
    grew = {box: _outside_pytorch(box, arm) for box, arm in (("cc12-3060-1", "long"), ("cc12-3060c-1", "long_set"), ("cc12-5070-1", "long"),
                                                           ("cc12-5070u-1", "long_auto"), ("cc12-5070c-2", "long_set"))}
    more = {box: round(later - first) for box, (first, later, _) in grew.items() if later is not None}
    assert more == {"cc12-3060-1": 30, "cc12-3060c-1": 30, "cc12-5070-1": 82, "cc12-5070u-1": 78}, more
    assert "by 30 MiB on the RTX 3060 and by 78 to 82 on the RTX 5070" in text and f"about {256 - 30} and {256 - 82} MiB should stay free" in text
    first, _, ev = grew["cc12-5070c-2"]
    left = json.loads((KIT / "receipts" / "cc12-5070c-2" / "pins.json").read_text())["card_bytes"] / MIB - ev[-1]["reserved"] / MIB
    assert ev[-1]["kind"] == "died" and f"had {left:.0f} MiB left" in text and f"need {first + 78:.0f} to {first + 82:.0f}." in text
    # the same estimate against the figures PyTorch gave where it ran out itself
    for box in ("cc12-3060-1", "cc12-5070-1", "cc12-5070u-1"):
        _, later, ev = _outside_pytorch(box, "long_auto")
        said = next(e["message"] for e in ev if e["kind"] == "allocator")
        total, free, used, idle = (float(re.search(p, said)[1]) for p in (
            r"capacity of ([\d.]+) GiB", r"of which ([\d.]+) MiB is free", r"memory ([\d.]+) GiB is allocated", r"and ([\d.]+) GiB is reserved"))
        assert abs((total - used - idle) * 1024 - free - later) < 16                  # the message rounds to 0.01 GiB
    # the shapes
    sizes = [r * w for s in ran for r, w in s["micro_batches"]]
    assert len(sizes) == 76 and sum(2000 <= n < 2048 for n in sizes) == 10 and sorted(sizes)[-3:] == [2028, 2028, 2048]
    near = {}
    for box in ("cc12-3060-1", "cc12-5070-1"):
        for x in steps_of([json.loads(line) for line in (KIT / "receipts" / box / "events" / "long.jsonl").read_text().splitlines()]):
            if x["of"] == 33 or any(2028 < r * w < 2048 for r, w in x["micro_batches"]):
                near.setdefault(box, {})[x["of"]] = max(x["allocated"], near.get(box, {}).get(x["of"], 0))         # that run took step 33 twice
    assert [sorted(x) for x in near.values()] == [[4, 16, 33, 90]] * 2 and all(max(x, key=x.get) == 33 for x in near.values())
    assert "4, 16 and 90, each below that box's step 33" in text and f"as little as {(near['cc12-5070-1'][33] - near['cc12-5070-1'][16]) / 1e6:.1f} MB" in text
    assert 2048 * 8 == 16384 and "ten have 2,000 to 2,047 padded tokens, the largest of them 2,028, and one has 2,048" in text
    assert "$1.46 is used: at most $2.59 in all" in text and round(1.46 + 0.60 + 0.53, 2) == 2.59


def test_amendment_5_changes_the_package_and_the_run_ids_only(rule):
    text = re.sub(r"\s+", " ", (KIT / "CC12-PREREG-AMENDMENT-5.md").read_text())
    for run in ("cc12-5070m-2", "cc12-3060m-2"):
        first = run[:-1] + "1"
        assert f"`{run}`" in text and rule.package_of(run) == rule.NUMBERED_PACKAGE_SHA256 != rule.package_of(first) == rule.ROOM_PACKAGE_SHA256
        assert (rule.amended(run)[0], rule.card_of(run), rule.arms_of(run)) == (rule.amended(first)[0], rule.card_of(first), rule.arms_of(first))
        assert rule.watches_the_room(run) and rule.watches_the_room(first)
    used, most = re.search(r"of which \$([\d.]+) is used: at most \$([\d.]+) in all", text).groups()
    assert "At most $0.60 for the RTX 5070 and $0.53 for the RTX 3060, inside the plan's $3" in text
    assert round(float(used) + 0.60 + 0.53, 2) == float(most) <= 3


def test_the_registered_texts_and_tables_are_unchanged():
    """What earlier boxes were registered with: a later amendment adds, and changes none of it."""
    got = {n: hashlib.sha256((KIT / n).read_bytes()).hexdigest()[:16] for n in (
        "CC12-PREREG.md", "CC12-PREREG-AMENDMENT-1.md", "CC12-PREREG-AMENDMENT-2.md", "CC12-PREREG-AMENDMENT-3.md", "CC12-PREREG-AMENDMENT-4.md",
        "cc12_steps.json", "cc12_steps_update.json")}
    assert got == {"CC12-PREREG.md": "20bbd2a745d6974c", "CC12-PREREG-AMENDMENT-1.md": "544f5233ce3959dc",
                   "CC12-PREREG-AMENDMENT-2.md": "1ad3b9d95ca1df53", "CC12-PREREG-AMENDMENT-3.md": "6377a9c876a512d8",
                   "CC12-PREREG-AMENDMENT-4.md": "556e2b3aeda32324",
                   "cc12_steps.json": "be1f4f20845ebbdb", "cc12_steps_update.json": "921a1c986334b13c"}


@pytest.mark.parametrize("which,text", [("PACKAGE_SHA256", "CC12-PREREG.md"), ("UPDATED_PACKAGE_SHA256", "CC12-PREREG-AMENDMENT-1.md"),
                                        ("SET_PACKAGE_SHA256", "CC12-PREREG-AMENDMENT-2.md"), ("ROOM_PACKAGE_SHA256", "CC12-PREREG-AMENDMENT-4.md"),
                                        ("NUMBERED_PACKAGE_SHA256", "CC12-PREREG-AMENDMENT-5.md")])
def test_the_pinned_digests_are_those_trees(rule, tmp_path, which, text):
    tree = re.search(r"package tree\s+`([0-9a-f]{40})`", (KIT / text).read_text())[1]
    assert which != "PACKAGE_SHA256" or tree == "c161040fff18edcb67432476d5b610216771c160"
    got = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", tree], capture_output=True)
    if got.returncode:
        pytest.skip("a clone without that tree")
    with tarfile.open(fileobj=io.BytesIO(got.stdout)) as t:
        t.extractall(tmp_path / "p", filter="data")
    assert rule.package_digest(tmp_path / "p") == getattr(rule, which)


def test_run_ids_name_the_card(rule):
    assert rule.card_of("cc12-5070u-1") == rule.card_of("cc12-5070c-1") == "NVIDIA GeForce RTX 5070"
    assert rule.card_of("cc12-3060c-1") == rule.card_of("cc12-3060-1") == "NVIDIA GeForce RTX 3060"
    assert rule.amended("cc12-5070u-2")[0] == "long_auto" and rule.amended("cc12-5070c-12")[0] == "long_set"
    assert not any(rule.amended(x) for x in ("cc12-5070-1", "cc12-3060u-1", "cc12-4070sc-1", "cc12-3060-1", "cc12-5070c-x", "cc12-3060c-x"))
    assert [rule.card_of(x) for x in ("cc12-3060u-1", "cc12-4070sc-1", "cc12-5070c-", "cc12-5070c-x", "cc12-3060c-")] == [None] * 5
    assert len({rule.package_of(x) for x in ("cc12-5070-1", "cc12-5070u-1", "cc12-5070c-1", "cc12-5070m-1", "cc12-5070m-2")}) == 5
    assert {rule.package_of(x) for x in ("cc12-3060m-2", "cc12-5070m-2")} == {rule.NUMBERED_PACKAGE_SHA256}
    assert [rule.card_of(x) or rule.amended(x) for x in ("cc12-5070m-3", "cc12-3060m-3", "cc12-5070m-11", "cc12-5070m-0")] == [None] * 4       # one repeat a card
    assert rule.package_of("cc12-3060m-1") == rule.package_of("cc12-5070m-1") and rule.amended("cc12-3060m-1")[0] == "long_set"
    assert rule.card_of("cc12-3060m-1") == "NVIDIA GeForce RTX 3060" and rule.card_of("cc12-5070m-2") == "NVIDIA GeForce RTX 5070"
    assert rule.package_of("cc12-3060c-1") == rule.package_of("cc12-5070c-1")
    assert rule.card_of("cc12-4070s-2") == "NVIDIA GeForce RTX 4070 SUPER"
    assert [rule.card_of(x) for x in ("cc12-5090-1", "cc12-3060", "p146-3060-1", "cc12-3060-x")] == [None] * 4

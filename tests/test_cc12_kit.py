# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""bench/cc12: the rule that picks the worst steps, the plan against the constants, and the reducer on made-up evidence. No torch, except in
the check of the memory bound."""
import ast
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
    assert (rule.MAX_ALLOCATED, rule.MAX_HOURS, rule.MIN_LINK_GBPS, rule.MIN_RAM_GIB, rule.MIN_DISK_GB, rule.MAX_USED_MIB, rule.DESKTOP) == (
        11 * 10**9, 8.0, 5.0, 40, 90, 600, 8 * 10**8)
    b = rule.BOUND_GB
    assert f"{b['default']}, {b['long']} and {b['long_auto']} GB" in text and f"and {b['stock']} for `stock`" in text
    assert f"MODEL={rule.MODEL} OFFLOAD_EXPERTS=1 LAYER_MAJOR=1 python -m experts4bit_qlora.train" in text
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
    assert [a or b for a, b in order] == list(rule.ARMS) and tuple(rule.ARMS)[:2] == rule.REQUIRED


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
    clock = 120.0                                                     # the warm-up steps take 99 s, the timed ones 9.9, every eighth 19.9
    passes = 1 if env.get("LAYER_MAJOR") == "1" else 4
    for i, (of, m) in enumerate(steps):
        wall = 99.0 if i < rule.WARM else 19.9 if i % 8 == 2 else 9.9
        chunked = sum(r * w >= gate for r, w in m)
        done = clock + (wall + 0.1)
        ev.append({"kind": "step", "t": done, "i": i, "of": of, "epoch": 1.8e9 + clock, "began": clock, "wall_s": wall, "loss": 1.0,
                   "micro_batches": m, "tokens": sum(r * w for r, w in m), "answer_tokens": 99, "budget": budget,
                   "copies": {"sync": 95 * passes if i else 336},
                   "losses": {"chunked_calls": chunked, "small_calls": 4 - chunked, "stock_calls": 0}, "padding": 5.5, **mem})
        clock = done
        if i == timed - 1 > rule.WARM:
            ev.append({"kind": "host", "t": clock, "wall_s": 320.0})
    ev += [{"kind": "eval", "t": clock + 20, "loss": 1.2, "seconds": 20.0, "rows": 64, **mem}, {"kind": "end", "t": clock + 21, **mem}]
    return ev, {"name": name, "rc": 0, "seconds": clock + 25, "idle_mib": 3, "device_mib": 10900, "device_samples": 400,
                "host": {"VmHWM": 3 * 10**10}}


@pytest.fixture
def read(rule, red, tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "PACKAGE_SHA256", "p" * 64)

    def go(change=lambda arms, box: None, only=tuple(rule.ARMS), more=False):
        arms = {n: list(copy.deepcopy(evidence(rule, n))) for n in only}
        box = {"run_id": "cc12-3060-1", "cards": 1, "versions": rule.VERSIONS, "gnf4": rule.GNF4_SHA, "e4b": "e" * 40, "package_sha256": "p" * 64,
               "card": rule.CARDS["3060"],
               "card_bytes": int(11.8 * 2**30), "idle_mib": 3, "link_gbps": 11.0, "smi": []}
        plans = copy.deepcopy(TABLE)
        change(arms, box, plans) if more else change(arms, box)
        w = tmp_path
        (w / "events").mkdir(exist_ok=True)
        (w / "pins.json").write_text(json.dumps(box))
        (w / "plan.json").write_text(json.dumps(plans))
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


def test_run_ids_name_the_card(rule):
    assert rule.card_of("cc12-4070s-2") == "NVIDIA GeForce RTX 4070 SUPER"
    assert [rule.card_of(x) for x in ("cc12-5090-1", "cc12-3060", "p146-3060-1", "cc12-3060-x")] == [None] * 4

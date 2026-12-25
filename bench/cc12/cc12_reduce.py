# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CC12's verdict from one box's evidence folder (CC12-PREREG.md): python cc12_reduce.py DIR > verdict.json. Standard library only.

Each arm is read alone. FITS: it finished at the token budget it was asked for, with no out-of-memory, and never held more than
MAX_ALLOCATED. DOES_NOT_FIT says which of the three it was. VOID: the evidence does not show the registered run, and nothing is concluded.
NOT_RUN: the box had no time for it. Time has its own verdict, WITHIN_8_H or OVER_8_H, unless the arm backed off or died.

A run of Amendment 1 has the arm `long_auto` alone, and one more reading: what became of the step that ran out of memory before. A run of
Amendment 2 or 3 has the arm `long_set` alone, and one of Amendment 4 reads beside it how much of the card stayed free."""
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]                # flat on the box, in the tree elsewhere
import card_clock_timed  # noqa: E402
import cc12_recipes as R  # noqa: E402


class Void(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Void(why)


def finite(*xs):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)


def loads(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def pins(w):
    d = loads(w / "pins.json")
    need(d["versions"] == R.VERSIONS and d["gnf4"] == R.GNF4_SHA and d["package_sha256"] == R.package_of(d["run_id"]), "another install")
    need(d["card"] == R.card_of(d["run_id"]) and d["cards"] == 1 and R.MIN_CARD_GIB <= d["card_bytes"] / 2**30 <= R.MAX_CARD_GIB, "another card")
    need(finite(d["link_gbps"], d["idle_mib"]) and d["link_gbps"] >= R.MIN_LINK_GBPS and d["idle_mib"] <= R.MAX_USED_MIB, "a host the box refuses")
    need(loads(w / "plan.json") == loads(HERE / "cc12_steps.json"), "other micro-batches than the registered ones")
    if R.amended(d["run_id"]):
        need(R.limit_of(d["card_bytes"]) == R.LIMIT, "another card")
        need(loads(w / "plan_update.json") == loads(HERE / "cc12_steps_update.json"), "other micro-batches than the registered ones")
    return {k: d[k] for k in ("run_id", "card", "card_bytes", "idle_mib", "link_gbps", "smi", "e4b", "gnf4", "package_sha256")}


def check_memory(by, card, finished):
    """Every peak is there and is one a card can have had. A lost or broken one must never read as a small one."""
    seen = {k: len(by[k]) for k in ("fast", "ready", "reset", "eval", "end")}
    need(not finished or seen == {"fast": 1, "ready": 1, "reset": 1, "eval": 2, "end": 1}, f"not one whole process: {seen}")
    for kind in ("reset", "eval", "step", "end", "oom", "died"):
        least = 0 if kind in ("oom", "died") else R.MIN_ALLOCATED
        for e in by[kind]:
            a, r = e["allocated"], e["reserved"]
            need(finite(a, r) and least < a <= r <= card, f"a peak no card can have had, in {kind}: allocated {a}, reserved {r}")
            need(e["requested"] is None or finite(e["requested"]), f"a requested peak of {e['requested']}")


LETTERS = {"start": "S", "fast": "F", "reset": "R", "eval": "V", "ready": "Y", "step": "P", "host": "H", "allocator": "A", "oom": "O", "died": "D",
           "end": "E"}


def check_story(events, seconds, budget):
    """One process as its own stamps tell it: the events in the trainer's order, every time as long as the stamps around it, and a smaller
    token budget only after an out-of-memory."""
    told = "".join(LETTERS.get(e["kind"], "?") for e in events)
    need(re.fullmatch("SFRVY(PH?|A?O)*(VE|V?D|AD)|S(F(R(V)?)?)?D", told), f"events out of order: {told}")
    last = 0.0
    for i, e in enumerate(events):
        need(finite(e["t"]) and e["t"] >= last, f"events out of order: {e['kind']} at {e['t']} s, after {last} s")
        if e["kind"] == "step":
            need(finite(e["began"], e["wall_s"]) and e["began"] >= last and abs(e["t"] - e["began"] - e["wall_s"]) <= 1,
                 f"step {e['i']}: {e['wall_s']} s of work, begun at {e['began']} s and done at {e['t']} s")
            need(e["budget"] == budget, f"step {e['i']}: a token budget of {e['budget']}, not {budget}, without an out-of-memory")
        elif e["kind"] == "oom":
            need(e["was"] == budget > e["budget"], f"backed off from {e['was']} to {e['budget']} at a token budget of {budget}")
            budget = e["budget"]
        elif e["kind"] == "eval":
            gap = e["t"] - last
            need(finite(e["seconds"]) and e["seconds"] <= gap + 1, f"an evaluation of {e['seconds']} s in {gap} s")
            need(i == 3 or e["seconds"] >= gap - 10, f"an evaluation of {e['seconds']} s in {gap} s")     # the rows are made before the first
        last = e["t"]
    need(finite(seconds) and seconds >= last - 1, f"a process of {seconds} s with an event at {last} s")


def check_steps(name, steps, plan, whole_run, update=None):
    """Every step taken at the requested budget is the registered one, and went through the loop the arm names. In a run of Amendment 1 the way
    each loss was taken is a reading, not a condition; in one of Amendment 2, whose setting asks for it, every loss must be in chunks."""
    env, gate, listed = R.ARMS[name]["env"], R.chunk_from(name), plan["worst"][R.worst_by(name)]
    timed, accum = R.WARM + R.ARMS[name]["timed"], R.settings(name)["GRAD_ACCUM"]
    want = [[i, plan["first"][i]] for i in range(timed)] + [[x["step"], x["micro_batches"]] for x in listed]
    spare = R.ARMS[name]["spare"]
    if update:
        want += [[n, m] for n, m in zip(R.spare_numbers(name, listed), update["spare"], strict=True)] + [[x["step"], x["micro_batches"]] for x in update["more"]]
        spare = 0
    need([s["i"] for s in steps] == list(range(len(steps))), "the steps are not numbered in order")
    need([[s["of"], s["micro_batches"]] for s in steps[:len(want)]] == want[:len(steps)], "a step is not the registered one")
    need(not whole_run or len(steps) == len(want) + spare, f"{len(steps)} steps, not {len(want) + spare}")
    for s in steps:
        need(finite(s["loss"], s["padding"]), f"step {s['i']}: the loss is {s['loss']}, the padding {s['padding']}")
        if not s["i"]:
            continue                                                  # layer_major_step's first call also checks itself against the stock forward
        chunked = s["losses"]["chunked_calls"] if update and gate else sum(r * w >= gate for r, w in s["micro_batches"])
        need(0 <= chunked <= accum and s["losses"] == {"chunked_calls": chunked, "small_calls": accum - chunked, "stock_calls": 0},
             f"step {s['i']}: the losses {s['losses']}")
        if name == "long_set":                                        # the plan's boxes did not write the calls down
            need(s["calls"] == ["chunked_calls"] * accum, f"step {s['i']}: its calls {s['calls']} are not the losses it counted")
        # A pass brings every layer's experts once forward and once backward, less the one or two that are still there from the pass before.
        passes, n = 1 if env.get("LAYER_MAJOR") == "1" else accum, sum(s["copies"].values())
        need(passes * (2 * R.LAYERS - 2) <= n <= passes * 2 * R.LAYERS, f"step {s['i']}: {n} stagings of an expert layer in {passes} passes")
    return want


def named(ran_out, first, taken, want):
    """Amendment 2: the step that ran out goes by its name only where the event is of the next registered step, as far as its micro-batches were
    made. Running out stays the reading either way."""
    made = first.get("micro_batches")
    if made is None:
        return {**ran_out, "of": None, "where": "outside a step"}
    there = taken < len(want) and made and [first.get("step"), first.get("of"), made] == [taken, want[taken][0], want[taken][1][:len(made)]]
    return {**ran_out, "where": "in this step"} if there else {**ran_out, "of": None, "where": "in a step the evidence does not name"}


def whose(event):
    """Amendment 4: the error of this very failure, as its own record has it, and who raised it. Without one the cause stays unknown."""
    e = event.get("error") or {}
    return {"whose_error": {"OutOfMemoryError": "PyTorch", "AcceleratorError": "CUDA"}.get(e.get("type"), "unknown"), "code": e.get("code"),
            "message": e.get("message")}


def clock(w, name, steps):
    """What the card did during the timed steps: recorded, never judged. The samples are the ones card_clock_timed takes for its rule."""
    windows, why = card_clock_timed.step_windows([{"i": k, "t": s["epoch"]} for k, s in enumerate(steps)], [s["wall_s"] * 1e3 for s in steps[:-1]])
    if windows is None:
        return {"read": False, "why": why}
    rows = []
    for line in (w / f"card_{name}.txt").read_text().splitlines():
        epoch, rest = line.split(" ", 1)
        f = [x.strip() for x in rest.split(",")]
        try:
            rows.append((int(epoch), float(f[0]), float(f[1]), float(f[2]), int(f[3], 16), float(f[5])))
        except (ValueError, IndexError):
            continue
    rows = card_clock_timed.timed_samples(rows, windows)
    if len(rows) < card_clock_timed.MIN_SAMPLES:
        return {"read": False, "why": f"{len(rows)} samples inside the timed steps"}
    seen = 0
    for r in rows:
        seen |= r[4]
    return {"read": True, "samples": len(rows), "sm_mhz_median": st.median(r[1] for r in rows), "mem_mhz_median": st.median(r[2] for r in rows),
            "temperature_max": max(r[3] for r in rows), "watts_median": st.median(r[5] for r in rows), "reasons_seen": hex(seen)}


def project(ready, wall, evals, padded, plan):
    """The arithmetic of a whole run: the start (its first evaluation included), every step at the mean of the timed ones, and an evaluation
    every EVAL_EVERY steps and at the end. ``padded`` is the timed steps' mean of padded tokens. Not in it: sample texts, saving adapters."""
    scale = max(1.0, plan["padded_a_step"] / padded)                  # the run's steps are larger: slower, never taken as faster
    step, a_eval, n = st.mean(wall) * scale, st.mean(evals), plan["steps"]
    later = n // R.EVAL_EVERY + 1
    rows = plan["rows_a_step"] * (R.MAX_HOURS * 3600 - ready - a_eval) / (step + a_eval / R.EVAL_EVERY)
    return {"run_steps": n, "scaled_by": scale, "run_rows": round(plan["rows_a_step"] * n), "distinct_rows": plan["train_rows"],
            "run_evals": later + 1, "run_hours": (ready + n * step + later * a_eval) / 3600, "rows_in_8_h": round(rows)}


def times(w, name, steps, events, plan):
    """Seconds a step over the timed steps, and what they make of a whole run."""
    cfg = R.ARMS[name]
    timed = steps[R.WARM:R.WARM + cfg["timed"]]
    wall = [s["wall_s"] for s in timed]
    ready = next(e["t"] for e in events if e["kind"] == "ready")
    ev = [e["seconds"] for e in events if e["kind"] == "eval"]
    need(len(ev) == 2 and len(timed) == cfg["timed"], "not two evaluations around all the timed steps")
    need(finite(ready, *ev, *wall) and min(ev + wall) > 0 and ready > ev[0], "a time that is no time")
    return {"step_s_median": st.median(wall), "step_s_mean": st.mean(wall), "step_s_range": [min(wall), max(wall)], "timed_steps": len(wall),
            "load_and_setup_s": ready - ev[0], "eval_s": st.mean(ev), **project(ready, wall, ev, R.padded([s["micro_batches"] for s in timed]), plan),
            "tokens_a_s": sum(s["tokens"] for s in timed) / sum(wall), "answer_tokens_a_s": sum(s["answer_tokens"] for s in timed) / sum(wall),
            "host": next((e for e in events if e["kind"] == "host"), None),
            "clock": clock(w, name, steps[R.WARM:R.WARM + cfg["timed"] + 1])}


def losses_read(steps, by, plan, update):
    """Amendment 1: the step that ran out of memory before, and how many of each step's losses were in chunks against what the package's rule
    says. The number does not say which ones; their order is information. The first step also checks itself, so it is not graded."""
    gate, budget, asked = R.CHUNK_FROM, R.settings("long_auto")["TOKEN_BUDGET"], plan["worst"][str(R.CHUNK_FROM)][0]
    rows = []
    for s in steps:
        if s["budget"] != budget:
            continue
        need(s["logits_limit"] == R.LIMIT, f"step {s['i']}: a limit of {s['logits_limit']} bytes, not the registered {R.LIMIT}")
        rule = [not k for k in R.kept_whole(s["micro_batches"], gate, R.LIMIT)]
        rows.append({"i": s["i"], "step": s["of"], "whole_logits_if_by_size": sum(R.kept_whole(s["micro_batches"], gate)) * 4 * R.VOCAB,
                     "chunked": s["losses"]["chunked_calls"], "chunked_by_the_rule": sum(rule),
                     "the_same_ones": [c == "chunked_calls" for c in s["calls"][-len(rule):]] == rule, "allocated": s["allocated"]})
    then = next((r for r in rows if r["step"] == asked["step"]), None)
    first = (by["oom"] or by["died"] or [None])[0]                     # the trainer answers only what runs out before its optimizer
    there = first is not None and (first["step"], first["of"]) == (R.WARM, asked["step"])
    if then:
        what = "CURED" if then["chunked"] == len(asked["micro_batches"]) else "PASSED_WITH_WHOLE_LOGITS"
    else:
        made = first["micro_batches"] if there else []                # all four, unless it ran out while they were made
        need(made == asked["micro_batches"][:len(made)], "the step that ran out had other micro-batches")
        what = "RAN_OUT" if there else "NOT_REACHED"
    return {"step": asked["step"], "micro_batches": asked["micro_batches"], "reading": what, "allocated": then and then["allocated"],
            "to_be_all_in_chunks": first["all_in_chunks"] if what == "RAN_OUT" else None, "steps": rows, "counts_match_after_the_first_step": all(r["chunked"] == r["chunked_by_the_rule"] for r in rows if r["i"])}


def room(w, name, events, card):
    """Amendment 4: KEPT if no sample from the moment the package set its margin to the end of the last step, or to the death of a run that died,
    found less than LEAST_FREE_MIB of the card free, NOT_KEPT if one did, UNREAD if that stretch was not watched as registered. It never changes
    the verdict on the steps."""
    try:
        rows = lines(w / f"room_{name}.jsonl")
        by = {k: [r for r in rows if r.get("kind") == k] for k in ("stream", "margin", "kept", "backward", "unread")}
        need([len(by[k]) for k in ("stream", "margin", "kept", "backward")] == [1, 1, 1, 1], f"not one of each: { {k: len(v) for k, v in by.items()} }")
        pairs = [r[x] for k in ("stream", "margin", "backward") for r in by[k] for x in ("before", "after")]
        failed = len(by["unread"]) + pairs.count(None)
        need(not failed, f"{failed} of {len(rows) + 2} looks at the card failed")            # three rows hold two looks, and one none
        for k in ("stream", "margin", "backward"):
            a, b = by[k][0]["before"], by[k][0]["after"]
            for x in (a, b):
                need(finite(*(x[n] for n in ("t", "free", "total", "reserved"))) and x["total"] == card and 0 <= x["free"] <= card
                     and 0 <= x["reserved"] <= card - x["free"], f"a card that cannot be, around the {k}: {x}")
            need(a["t"] <= b["t"], f"the {k} ended before it began")
        kept, steps = by["kept"][0], [e for e in events if e["kind"] == "step"]
        ready, died = (next((e["t"] for e in events if e["kind"] == k), None) for k in ("ready", "died"))
        k = kept["kept"]
        need(k is not None and k["margin"] == R.MARGIN_MIB << 20 and k["total"] == card and k["cap"] == card - k["outside"] - k["margin"],
             f"the package kept {k}")
        end = steps[-1]["t"] if died is None else died
        need(by["stream"][0]["after"]["t"] < kept["t"] < ready <= by["backward"][0]["before"]["t"]
             and by["backward"][0]["after"]["t"] <= (steps[0]["t"] if steps else died), "the stream, the margin and the first backward are not in this order")
        all_ = [(r["t"], r["free"]) for r in rows if "kind" not in r]
        need(all(finite(t, f) and 0 <= f <= card for t, f in all_) and [t for t, _ in all_] == sorted(t for t, _ in all_), "samples out of order")
        mine = [(t, f) for t, f in all_ if kept["t"] <= t <= end]
        at = [kept["t"], *(t for t, _ in mine), end]
        gap = max(b - a for a, b in zip(at, at[1:]))
        need(mine and gap <= R.LONGEST_GAP_S, f"{gap:.1f} s without a sample")
        rate = len(mine) / (end - kept["t"])
        need(rate >= R.LEAST_SAMPLES_A_S, f"only {rate:.2f} samples a second")
    except Void as e:
        return {"reading": "UNREAD", "why": str(e)}
    except (OSError, ArithmeticError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        return {"reading": "UNREAD", "why": f"unreadable evidence: {type(e).__name__}: {e}"[:300]}
    t, least = min(mine, key=lambda x: x[1])
    after = [f for x, f in all_ if x > end]

    def outside(x):
        return card - x["free"] - x["reserved"]
    around = {k: {"free": [by[k][0][x]["free"] for x in ("before", "after")], "outside_pytorch": [outside(by[k][0][x]) for x in ("before", "after")]}
              for k in ("stream", "margin", "backward")}
    return {"reading": "KEPT" if least >= R.LEAST_FREE_MIB << 20 else "NOT_KEPT", "least_free": least,
            "in_step": next((s["of"] for s in steps if s["began"] <= t <= s["t"]), None), "samples": len(mine), "samples_a_second": rate,
            "longest_gap_s": gap, "least_free_afterwards": min(after, default=None), "package": k, "around": around}


def arm(w, name, procs, plans, card, update=None, watched=False):
    env, plan = R.ARMS[name]["env"], plans[R.key(name)]
    need(len(procs) == 1, f"{len(procs)} processes")
    proc = procs[0]
    need(proc["idle_mib"] is not None and proc["idle_mib"] <= R.MAX_USED_MIB, f"{proc['idle_mib']} MiB of the card in use before the start")
    need(proc["rc"] != 124, "cut at its time limit")
    events = lines(w / "events" / f"{name}.jsonl")
    by = {k: [e for e in events if e["kind"] == k] for k in ("start", "fast", "reset", "eval", "ready", "step", "allocator", "oom", "died", "end")}
    need(len(by["start"]) == 1, "no single start")
    s = by["start"][0]
    chunk = None if env.get("E4B_CHUNKED_LM_LOSS") == "1" else R.GATE
    need((s["name"], s["settings"], s["steps"]) == (name, R.settings(name), R.steps_wanted(name, plans, update)), "other settings than the registered ones")
    need((s["fast"], s["layer_major"], s["offload"], s["attention"], s["experts"], s["allocator"], s["chunk"][1]) == (
        True, env.get("LAYER_MAJOR") == "1", True, True, True, None, chunk), "another recipe than the registered one")
    died = by["died"][0] if by["died"] else None
    memory = died is not None and died["out_of_memory"]
    need(memory or (proc["rc"] == 0 and died is None and len(by["end"]) == 1), "the process did not end by itself (exit "
         f"{proc['rc']}{': ' + died['type'] + ': ' + died['message'][:200] if died else ''})")
    need(not by["fast"] or (by["fast"][0]["patched"], by["fast"][0]["offloaded"]) == (R.LAYERS, R.LAYERS), "not every layer is offloaded and fused")
    adapters = by["fast"][0]["adapters"] if by["fast"] else None
    need(adapters is None or list(adapters) == ["torch.bfloat16"], f"the adapters are {adapters}, not bf16")
    need(len(by["allocator"]) <= len(by["oom"]) + memory, "an out-of-memory the trainer did not answer")
    check_memory(by, card, finished=not memory)
    need(finite(*(e["loss"] for e in by["eval"])), "a held-out loss is not a number")
    steps, budget = by["step"], R.settings(name)["TOKEN_BUDGET"]
    check_story(events, proc["seconds"], budget)
    asked = [x for x in steps if x["budget"] == budget]
    want = check_steps(name, asked, plan, whole_run=not memory and not by["oom"], update=update)
    held, timed = [e for e in events if "allocated" in e], R.WARM + R.ARMS[name]["timed"]
    whole = None if proc["device_mib"] is None else proc["device_mib"] * 2**20                                 # seen once a second
    need(whole is None or 0 < whole <= R.MAX_CARD_GIB * 2**30, f"{proc['device_mib']} MiB in use on the card")
    peak = {"allocated": max(e["allocated"] for e in held), "reserved": max(e["reserved"] for e in held),
            "requested": max((e["requested"] or 0) for e in held) or None, "whole_card_at_least": whole}
    parts = {"load": [e for e in held if e["kind"] == "reset"], "evaluations": [e for e in held if e["kind"] == "eval"],
             "timed_steps": [x for x in asked if x["i"] < timed], "worst_steps": [x for x in asked if x["i"] >= timed]}
    least = max(whole or 0, peak["reserved"]) + R.DESKTOP              # a look once a second can miss a peak the allocator held
    desktop = {"needs_at_least": least, "card": card, "room": least <= card}
    out = {"peak": peak, "peak_by_part": {k: max((e["allocated"] for e in v), default=None) for k, v in parts.items()},
           "bound_gb_of_the_measured_steps": R.BOUND_GB["updated" if update and name == "long_auto" else name], "with_a_desktop": desktop,
           "worst": [{"step": x["of"], "micro_batches": x["micro_batches"], "allocated": x["allocated"], "wall_s": x["wall_s"],
                    "padding": x["padding"]}
                     for x in asked if x["i"] >= timed and x["of"] is not None],
           "padding_timed": max((x["padding"] for x in parts["timed_steps"]), default=None),
           "settings": s["settings"], "adapters": adapters, "host_memory": proc["host"], "seconds": proc["seconds"],
           "steps_taken": len(steps), "token_budget": {"asked": budget, "settled": budget}}
    if update and name == "long_auto":
        out["the_step_that_ran_out"] = losses_read(steps, by, plan, update)
    if name == "long_set":
        out["allocated_by_step"] = [[x["of"], x["allocated"]] for x in asked]
    if watched:
        out["room"] = room(w, name, events, card)
    if memory or by["oom"]:
        first = by["oom"][0] if by["oom"] else died
        out["token_budget"]["settled"] = None if memory else steps[-1]["budget"]
        out["ran_out"] = {"times": len(by["oom"]) + memory, "after_steps": sum(x["t"] < first["t"] for x in steps), "of": first.get("of"),
                          "micro_batches": first.get("micro_batches"), "backed_off_to": [x["budget"] for x in by["oom"]],
                          "message": next((e["message"] for e in by["allocator"]), died and died["message"])}
        if name == "long_set":
            out["ran_out"] = named(out["ran_out"], first, len(asked), want)
        if watched:
            out["ran_out"] = {**out["ran_out"], **whose(first), "every_error": [whose(e)["whose_error"] for e in by["oom"] + by["died"]]}
        return {"verdict": "DOES_NOT_FIT", "how": "ran out of memory and died" if memory else "backed off to a smaller token budget", **out}
    if R.ARMS[name]["timed"]:
        out["time"] = times(w, name, steps, events, plan)
        out["time_verdict"] = "WITHIN_8_H" if out["time"]["run_hours"] <= R.MAX_HOURS else "OVER_8_H"
    if peak["allocated"] > R.MAX_ALLOCATED:
        return {"verdict": "DOES_NOT_FIT", "how": "held more than the bar", **out}
    return {"verdict": "FITS", **out}


def reduce(w):
    doc = {"lane": "CC12", "arms": {}}
    try:
        doc["box"] = pins(w)
        procs, plans, run_id = lines(w / "processes.jsonl"), loads(HERE / "cc12_steps.json"), doc["box"]["run_id"]
        update = loads(HERE / "cc12_steps_update.json") if R.amended(run_id) else None
    except (Void, OSError, ValueError, KeyError, TypeError) as e:
        return {**doc, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"[:300]}
    for name in R.arms_of(run_id):
        mine = [p for p in procs if p["name"] == name]
        try:
            doc["arms"][name] = arm(w, name, mine, plans, doc["box"]["card_bytes"], update, R.watches_the_room(run_id)) if mine else {"verdict": "NOT_RUN"}
        except Void as e:
            doc["arms"][name] = {"verdict": "VOID", "why": str(e)}
        except (OSError, ArithmeticError, ValueError, KeyError, TypeError, IndexError, AttributeError, StopIteration) as e:
            doc["arms"][name] = {"verdict": "VOID", "why": f"unreadable evidence: {type(e).__name__}: {e}"[:300]}
    t = {n: a.get("time") for n, a in doc["arms"].items()}
    if t.get("default") and t.get("stock"):
        doc["stock_over_default"] = t["stock"]["step_s_median"] / t["default"]["step_s_median"]
    read = [doc["arms"][n]["verdict"] in ("FITS", "DOES_NOT_FIT") for n in R.required_of(run_id)]
    return {**doc, "verdict": "READ" if all(read) else "PART" if any(read) else "VOID"}


if __name__ == "__main__":
    print(json.dumps(reduce(Path(sys.argv[1])), indent=1, allow_nan=False))

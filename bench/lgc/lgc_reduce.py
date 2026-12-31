# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""LGC's verdict from one box's evidence folder (LGC-PREREG.md): ``python lgc_reduce.py DIR > verdict.json``. Standard library only.

READ: every bar has an answer, a failed one included. PART: a bar is UNRESOLVED, with its reason. VOID: the evidence does not show the
registered run, and nothing is concluded. A bar is never called passed on evidence that is missing, nor failed because our own time ran out.
What no bar reads voids nothing: where it is not as registered, or cannot be read, ``looks_wrong`` has a line."""
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lgc_plan as P  # noqa: E402


class Void(Exception):
    pass


#: what reading evidence of another shape raises
UNREADABLE = (AttributeError, KeyError, TypeError, IndexError, ValueError)


def need(ok, why) -> None:
    if not ok:
        raise Void(why)


def beside(looks_wrong: list, what: str, make):
    """``make()``, which reads what no bar reads. Where that is not as registered, or cannot be read, the page gets a line and None comes back."""
    try:
        return make()
    except Void as why:
        looks_wrong.append(str(why) if str(why).startswith(what) else f"{what}: {why}")
    except UNREADABLE as error:
        looks_wrong.append(f"{what}: cannot be read: {type(error).__name__}: {error}")


def number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def bar(verdict, why="", **figures) -> dict:
    return {"verdict": verdict, **({"why": why} if why else {}), **figures}


def passed(ok, **figures) -> dict:
    return bar("PASS" if ok else "FAIL", **figures)


def check_pins(d, run_id) -> dict:
    (name, least, most, _), host = P.box(run_id)
    need(d and d["run_id"] == run_id and d["host"] == host, "no pins of this run")
    need(P.CANDIDATES and d["wheels"] == {c["wheel"]: c["sha256"] for c in P.CANDIDATES.values()} and not any(d["unlike"].values()), "another install")
    need(all(d["versions"].get(n) == v for n, v in {**{n: c["version"] for n, c in P.CANDIDATES.items()}, **P.PACKAGES}.items()), "another version")
    need(d["cannot_plan"] == "", "an install that cannot plan a way of the screen")
    need(d["rotary_off"] == "", "an install that trains without the fused rotary")
    need(d["card"][0] == name and d["cards"] == 1 and least <= d["card_bytes"] / 2**30 <= most, "another card")
    need(not P.driver_refused(d["card"][1]) and int(d["card"][3]) <= P.MAX_USED_MIB and d["ram_gib"] >= P.MIN_RAM_GIB
         and d["link"]["link_h2d_gbps"] >= P.MIN_LINK_GBPS, "a host that is refused")
    return {k: d[k] for k in ("card", "card_bytes", "ram_gib", "versions", "link")}


def loss_of(r):
    return (r["engaged"].get("chunked_lm_loss") or {}).get("branch")


def check_run(run, name) -> None:
    """The run is the one it says: its own command, one whole receipt, and a time as long as the steps inside it."""
    need(run["name"] == name and number(run["seconds"]) and abs(run["steady_ended"] - run["steady_began"] - run["seconds"]) < 1, f"{name}: no clock of the whole run")
    need(number(run["alive_seconds"]) and 0 <= run["alive_seconds"] <= run["seconds"], f"{name}: a clock that saw it running after its end")
    need(run["seconds"] > 0 and (name == "finalist") == bool(run["options"]), f"{name}: another command")
    need({"memory_lines", "system_kills"} <= set(run), f"{name}: nobody looked whether memory ran out")
    if not P.finished(run):
        return
    r = run["receipt"]
    steps = r["measured"]["step_seconds"]
    need(r["model"]["model"] == P.MODEL, f"{name}: another model")
    need(len(steps) == P.UPDATES and all(number(s) and s > 0 for s in steps) and sum(steps) <= run["seconds"], f"{name}: step times no run can have had")
    need(all(map(number, r["correctness"]["losses"])), f"{name}: a loss that is no number")
    left = P.off_path(run["paths"], loss_of(r), r["workload"].get("loss_in_chunks"), P.UPDATES)
    need(not left, f"{name}: {left}")


def ended(run) -> str:
    """Why a run did not count, in a few words; empty for one that did."""
    if run is None:
        return "not started"
    if P.finished(run):
        return ""
    why = "was seen running after the time limit" if run["rc"] == P.LATE else f"ended with code {run['rc']}, status {(run['receipt'] or {}).get('status')}"
    why += " and could not be ended" if run["stuck"] else ""
    return why + (f"; what it left of {', '.join(run['unreadable'])} cannot be read" if run["unreadable"] else "")


def without(final, fixed, none) -> str:
    """Why there is nothing to hold the automatic run against, in a few words; empty when the finalist counts. That there never was a finalist is
    an outcome of its own: no way of the screen ended, or the planner took none."""
    if final is None and not fixed:
        return f"there was no finalist: {none['why'] if none else 'its step left nothing'}"
    return f"the finalist {bad}" if (bad := ended(final)) else ""


def no_answer(auto):
    """The bar of an automatic run that did not count; None for one that did. One that was seen running after our limit, or never started, says
    nothing about the candidate: only a run that ended by itself can fail."""
    why = ended(auto)
    return bar("UNRESOLVED" if auto is None or auto["rc"] == P.LATE else "FAIL", f"the automatic run {why}") if why else None


def ran_out(run) -> dict:
    """What shows that memory ran out in this run: a count of the tool's own, an error that says so, or the system's record that it ended a
    process for it. Empty when nothing does. The code of a run is none of the three, -9 included."""
    pace = ((run or {}).get("receipt") or {}).get("pace") or {}
    before, after = (run or {}).get("system_kills") or (None, None)
    shown = {"counts": {k: n for k, n in (pace.get("out_of_memory") or {}).items() if n}, "errors": [x for x in pace.get("errors") or () if x["memory"]],
             "lines": (run or {}).get("memory_lines"), "system_kills": after - before if number(before) and number(after) else 0}
    return {k: v for k, v in shown.items() if v}


def way_of(run) -> dict:
    r = run["receipt"]
    pace = r.get("pace") or {}
    return {"micro_batch": r["workload"]["micro_batch"], "grad_accum": r["workload"]["grad_accum"], "loop": r["workload"]["loop"],
            "experts": r["setup"]["expert_residency"], "attn_4bit": r["setup"]["attn_4bit"],
            "ways": [{k: w.get(k) for k in ("from_update", "to_update", "micro_batch", "loop", "why")} for w in pace.get("ways", ())]}


def check_screen(g, s, host) -> None:
    """The screen timed its registered ways in this host's order, as far as it came, and looked again at the best of them."""
    for look, listed, updates in (("first", P.ways(g, host), P.FIRST), ("second", P.best(s["first"], P.BEST), P.SECOND)):
        got = [(r["micro_batch"], r["loop"]) for r in s[look]]
        need(got == [(w["micro_batch"], w["loop"]) for w in listed][:len(got)], f"screen {g}: other ways than the registered ones")
        need(all(r["updates"] == updates and len(r["step_seconds"]) == updates and all(number(x) and x > 0 for x in r["step_seconds"])
                 for r in s[look] if r["status"] == "TIMED"), f"screen {g}: a reading of other updates")
        left = [why for r in s[look] if r["status"] == "TIMED" and (why := P.off_path(r["paths"], r["loss"], s["loss_in_chunks"], updates))]
        need(not left, f"screen {g}: {left and left[0]}")
    need(not s["second"] or len(s["first"]) == len(P.ways(g, host)), f"screen {g}: a second look before the first was whole")
    need(all(s["setup"][k] == v for k, v in P.GROUPS[g][0].items()), f"screen {g}: another setup")


def check_loss_rule(screens, *runs) -> None:
    """A step that takes its losses whole and one that takes them in chunks are not the same step: every screen loaded by the full runs' rule."""
    ran = {repr(r["workload"].get("loss_in_chunks")) for run in runs if P.finished(run) and (r := run["receipt"])}
    need(len(ran | {repr(s["loss_in_chunks"]) for s in screens.values()}) <= 1, "the screens and the full runs took their losses by different rules")


def ways_seen(s) -> dict:
    """What is published of a screen."""
    return {k: [{"status": r["status"], **{x: r.get(x) for x in ("micro_batch", "loop", "step_seconds", "device_peak_bytes", "optimizer_step_peak_bytes", "paths", "loss", "error")}}
                for r in s[k]] for k in ("first", "second")}


def check_finalist(fixed, none, screens, final) -> None:
    """The finalist written down is the best way of these screens after those that the planner refused, and it is the one that ran. Without one,
    the planner refused them all."""
    need(final is None or fixed, "a finalist ran that was never written down")
    need(not (fixed and none), "a finalist, and a reason for having none")
    ways, said = P.finalists(screens), fixed or none
    refused = said["refused"] if said else []
    need([(P.name_of(r), r["median_step_seconds"]) for r in refused] == [(P.name_of(w), P.median(w)) for w in ways[:len(refused)]] and all(r["why"] for r in refused),
         "the refused ways are not the best ones of these screens")
    need(not none or len(refused) == len(ways), "no finalist, and a way that the planner was not asked for")
    if not fixed:
        return
    way = ways[len(refused)] if len(refused) < len(ways) else None
    need(way and all(fixed[k] == v for k, v in P.name_of(way).items()) and abs(fixed["median_step_seconds"] - P.median(way)) < 1e-9,
         "the frozen finalist is not the best way of these screens")
    need(fixed["options"] in (P.options(way), P.options(way) + P.ANYWAY), "the frozen finalist's settings are not its way's")
    need(final is None or final["options"] == fixed["options"], "the finalist ran with other settings than the frozen ones")


def strayed(final, fixed, screens) -> str:
    """How the finalist's run left the way that was frozen; empty when it kept it from the first update to the last."""
    r, frozen = final["receipt"], (fixed["micro_batch"], fixed["loop"])
    if r["setup"] != screens[fixed["group"]]["setup"]:
        return "the finalist ran with another setup than its screen"
    used = [(w["from_update"], w["to_update"], w["micro_batch"], w["loop"]) for w in r["pace"]["ways"]]
    kept = used == [(1, P.UPDATES, *frozen)] and frozen == (r["workload"]["micro_batch"], r["workload"]["loop"])
    return "" if kept else f"the finalist did not keep its way: {used}"


def choice(auto, final, fixed, none_because, screens, groups, card=None) -> dict:
    """One pair of runs on one host, no more: it has an answer only when both trained the frozen rows to the end, or when the automatic run was
    seen running after it had already taken too long beside a finalist that counts. The finalist may be slower than the best way: the screen was not
    whole, the planner refused a faster way, its own run was held back, or another program used the card in it. Then nothing passes beside it. None
    of that hides a failure: a way that is more than the bar faster was found and run in full. Another program in the automatic run can only have
    slowed it: then it may pass, and does not fail."""
    none, stopped = no_answer(auto), auto is not None and auto["rc"] == P.LATE
    if none and not stopped:
        return none
    others = {n: c["another_program"] for n, c in (card or {}).items() if c and c.get("another_program")}
    screen, refused, why = P.unfinished(screens, groups), (fixed or {}).get("refused"), without(final, fixed, none_because)
    held = {} if why else P.held_back(final, fixed, screens[fixed["group"]]["load_seconds"])
    beside = {"screen": screen, "refused": refused, "finalist_against_its_screen": held}
    beside["against"] = "the fastest way that was timed" + (" and that the planner takes" if refused else "") + ", not of the whole screen" if screen or refused else ""
    beside = {k: v for k, v in beside.items() if v}
    doubts = [x for x in (screen, f"the planner refused {len(refused)} faster way{'s' * (len(refused) > 1)}" if refused else "",
                          f"the finalist took {held['times']:.2f} times what its own screen says" if held and held["times"] > P.HELD_BACK else "",
                          "another program used the card during the finalist's run" if "finalist" in others else "") if x]
    if not why and (P.recipe_faults(final["receipt"]) or not stopped and P.recipe_faults(auto["receipt"])):
        why = "the two runs did not both train the frozen rows"
    why = why or strayed(final, fixed, screens)
    if stopped:
        so_far, setup = auto["alive_seconds"], auto.get("planned_setup")               # without the time it took to die
        late = not why and so_far > P.CHOICE_AT_MOST * final["seconds"]
        if late and (not setup or P.learned({"setup": setup}) != P.learned(final["receipt"])):
            none["why"] += ", and " + ("the two runs learned on differently stored weights" if setup else "it left no plan that shows on which weights it learned")
        elif late:
            return bar("FAIL", "seen running after the time limit, and already too slow", ratio_at_least=so_far / final["seconds"],
                       automatic_seconds_so_far=so_far, finalist_seconds=final["seconds"], **beside)
        return {**none, "automatic_seconds_so_far": so_far, **beside}
    if why:
        return bar("UNRESOLVED", "; ".join([*doubts, why]))
    if P.learned(auto["receipt"]) != P.learned(final["receipt"]):
        return bar("UNRESOLVED", "the two runs learned on differently stored weights", automatic=P.learned(auto["receipt"]), finalist=P.learned(final["receipt"]))
    ratio = auto["seconds"] / final["seconds"]
    figures = {"ratio": ratio, "automatic_seconds": auto["seconds"], "finalist_seconds": final["seconds"], **beside}
    if doubts and ratio <= P.CHOICE_AT_MOST:
        return bar("UNRESOLVED", "; ".join(doubts), **figures)
    if "automatic" in others and ratio > P.CHOICE_AT_MOST:
        return bar("UNRESOLVED", "another program used the card during the automatic run", **figures)
    return passed(ratio <= P.CHOICE_AT_MOST, **figures)


def forecast(auto, card=None) -> dict:
    if none := no_answer(auto):
        return none
    made = (auto["receipt"].get("pace") or {}).get("forecasts") or []
    if not made:
        return bar("FAIL", "it made no forecast")
    first = made[0]
    error = first["total_seconds"] / auto["seconds"] - 1
    if ((card or {}).get("automatic") or {}).get("another_program"):
        return bar("UNRESOLVED", "another program used the card during the run, which no forecast can know", error=error, said_seconds=first["total_seconds"], true_seconds=auto["seconds"])
    return passed(abs(error) <= P.FORECAST_WITHIN, error=error, said_seconds=first["total_seconds"], true_seconds=auto["seconds"], after_update=first["after_update"],
                  later_forecasts=[{"after_update": f["after_update"], "error": f["total_seconds"] / auto["seconds"] - 1} for f in made[1:]])


def recipe(auto, final, fixed, none_because) -> dict:
    if none := no_answer(auto):
        return none
    faults = {n: f for n, run in (("automatic", auto), ("finalist", final)) if P.finished(run) and (f := P.recipe_faults(run["receipt"]))}
    if not faults and (why := without(final, fixed, none_because)):
        return bar("UNRESOLVED", f"the automatic run trained the frozen rows; {why}")
    return passed(not faults, faults=faults)


def result(auto, score) -> dict:
    if none := no_answer(auto):
        return none
    if not score or not score.get("loss"):
        return bar("UNRESOLVED", "the adapter was not scored")
    a, b = score["loss"]["adapter"], score["loss"]["base"]
    need(score["name"] == "automatic" and score["held_rows"] == 64 and number(a) and number(b), "the held-out loss is not of the 64 rows")
    return passed(a < b, adapter=a, base=b, rows=64)


def memory(auto) -> dict:
    """A run that ended badly fails, and so does any run in which something shows that memory ran out (:func:`ran_out`), one that was seen running
    after our limit too. Nothing else is called that. The system's count holds for the whole container: alone it names no process."""
    shown, none = ran_out(auto), no_answer(auto)
    ran = "memory ran out" if set(shown) - {"system_kills"} else "the system ended a process of this container for want of memory"
    if none and none["verdict"] == "FAIL" and not shown:
        none["why"] += "; cause unknown: no count, no error and no record of the system says that memory ran out"
    if shown:
        return bar("FAIL", f"{none['why']}; {ran}" if none else ran, shown=shown)
    if none:
        return {**none, "shown": shown}
    if auto["memory_lines"] is None or not all(map(number, auto["system_kills"] or [None])):
        return bar("UNRESOLVED", "its output, or the system's count of the processes that it ended for want of memory, was not read")
    pace = auto["receipt"].get("pace") or {}
    out = pace.get("out_of_memory")
    if not out or set(out) != {"probe", "trial", "training", "any"} or "errors" not in pace:
        return bar("UNRESOLVED", "its record of running out of memory is not whole", counts=out)
    return passed(True, counts=out)


#: the steps that no bar reads: the log that the box opens when it starts one, and what the step writes
STEPS = {"the optimizer's own test": ("optimizer", "optimizer.json"), "the tool calls": ("calls", "scores/automatic-calls.json"),
         f"screen {P.APART}": (f"screen-{P.APART}", f"screens/{P.APART}.json"), "the adapter's score": ("score", "scores/killed.json")}


def left_nothing(w: Path, what: str, looks_wrong: list) -> str:
    """Why this step left nothing, in a few words; empty when it left something. One that was started gets a line on the page."""
    log, doc = STEPS[what]
    if (w / doc).exists():
        return ""
    if not (w / "logs" / f"{log}.log").exists():
        return "it was not started"
    why = "it ended before it wrote anything"
    looks_wrong.append(f"{what}: {why}")
    return why


def calls(score, nothing: str = "") -> dict:
    """The tool calls both models answered, over the same items; no bar. Not counted when the answers were not written as the model reads."""
    if score is None:
        return {"items": 0, "not_counted": nothing}
    c, s = score.get("calls") or {}, score.get("by_step") or []
    if why := score.get("not_counted") or P.says_otherwise(s):
        return {"items": 0, "not_counted": why, "by_step": s}
    n = min(len(c.get(k) or ()) for k in ("adapter", "base"))
    if not n:
        return {"items": 0, "not_counted": "it ended before both models had answered a question", "by_step": s}
    need([x["id"] for x in c["adapter"][:n]] == [x["id"] for x in c["base"][:n]], "the two models answered other items")
    return {"items": n, **{k: sum(x["ok"] for x in c[k][:n]) for k in ("adapter", "base")}, "by_step": s}


def first_use(d, no_compiler: bool) -> dict:
    """The install cell: the reader's script, graded for what it reported about itself."""
    if not d:
        return bar("UNRESOLVED", "no record")
    if no_compiler:
        return passed(d["exit"] == 4 and "no working C compiler" in (d["refusal"] or "") and all(s["step"] != "execute" for s in d["steps"]), refusal=d["refusal"])
    return passed(d["exit"] == 0, exit=d["exit"], refusal=d["refusal"], gpu=d["gpu"], torch_index=d["torch_index"], versions=d["versions"],
                  seconds=d["seconds_to_trained"])


def optimizer(d, nothing: str) -> dict:
    """The candidate's own test on this card: both number formats passed, or not."""
    if not d:
        return bar("UNRESOLVED", nothing)
    if not [x for x in d["tests"] if not x.startswith("SKIPPED")]:
        return bar("UNRESOLVED", "it did not run on a card")
    if d["sha256"] != P.OPTIMIZER_TEST[2]:
        return bar("UNRESOLVED", "it was another test than the registered one")
    return passed(d["rc"] == 0 and sum(x.startswith("PASSED") for x in d["tests"]) == 2, tests=d["tests"])


def clocks(path) -> dict:
    """The card's own word on one full run, over its busy seconds. Beside the bars: a slower clock in one of the two runs is there to be seen."""
    rows = [x.split() for x in path.read_text().splitlines()] if path.exists() else []
    busy = [[float(v) for v in r[1:]] for r in rows if len(r) == 6 and all(v.replace(".", "", 1).isdigit() for v in r[1:]) and float(r[5]) >= 50]
    if not busy:
        return {"busy_samples": 0}
    return {"busy_samples": len(busy), "clock_mhz": statistics.median(b[1] for b in busy), "hottest_c": max(b[2] for b in busy), "watts": statistics.median(b[3] for b in busy)}


def another_program(run, path) -> dict:
    """What somebody else held of the card during a run, by the card's own count; empty when nobody did, and for a run without a figure of its own."""
    own = (((run.get("receipt") or {}).get("measured") or {}).get("driver_process_peak_bytes") or 0) / 2**20
    if not own or run["idle_mib"] is None or not path.exists():
        return {}
    looks = [x.split() for x in path.read_text().splitlines()]
    more = [over for x in looks if len(x) == 6 and x[1].isdigit() and (over := int(x[1]) - run["idle_mib"] - own) > P.SHARED_MIB]
    return {"looks": len(more), "of": len(looks), "most_mib": round(max(more))} if len(more) > P.SHARED_LOOKS else {}


def summary(run) -> dict:
    """What is worth reading of one full run beside the bars."""
    out = {k: run[k] for k in ("rc", "code", "ending", "stuck", "seconds", "alive_seconds", "system_kills", "memory_lines", "options", "host_held_peak_bytes", "card_peak_mib", "card_unanswered", "paths", "last_line")}
    if P.finished(run):
        r = run["receipt"]
        out.update(way=way_of(run), device_peak_bytes=r["measured"]["device_peak_bytes"], host_required_peak_bytes=r["measured"].get("host_required_peak_bytes"),
                   planned_device_bytes=r["plan"]["selected"]["device_bytes"], planned_host_bytes=r["plan"]["selected"]["host_bytes"],
                   median_step_seconds=r["measured"]["s_per_step_median"], loss=r["engaged"].get("chunked_lm_loss"))
    return out


# ---- the extra box ----------------------------------------------------------------------------------------------------------
def losses_of(run) -> list:
    return (run["receipt"].get("correctness") or {}).get("losses") or []


def short_faults(run) -> list:
    """Why a short run did not do every one of its frozen updates once; empty when it did. Without a loss it did none."""
    if why := ended(run):
        return [f"the run {why}"]
    return P.recipe_faults(run["receipt"], P.SHORT, P.SHORT_UPDATES) + ([] if all(map(number, losses_of(run))) else ["a loss that is no number"])


def steps_taken(run):
    return ((run.get("paths") or {}).get("optimizer_step") or {}).get("steps")


def tight(run) -> dict:
    h, free = run["helper"], (run["start"]["free"] or 0) / 2**30
    if not h["alive"] or h["swapped"] or run["host_swapped_bytes"] or h["holds"] < 0.98 * h["took"]:
        return bar("UNRESOLVED", "the helper did not hold its memory to the end", helper=h)
    if abs(free - P.FREE_GIB) > P.FREE_WITHIN:
        return bar("UNRESOLVED", f"{free:.2f} GiB were free at the start, not {P.FREE_GIB}")
    faults = short_faults(run)
    if not faults and steps_taken(run) != P.SHORT_UPDATES:
        faults.append(f"it took {steps_taken(run)} optimizer steps, not {P.SHORT_UPDATES}")
    return passed(not faults, faults=faults, counts=((run["receipt"] or {}).get("pace") or {}).get("out_of_memory"), free_gib=free, held_peak_gib=run["host_held_peak_bytes"] / 2**30, limit_gib=run["start"]["limit"] / 2**30, start=run["start"]["raw"], end=run["end"]["raw"])


def cut(run) -> dict:
    """The card was cut after the registered update, memory ran out in training after that and not before, and from there on another way,
    which stayed inside what was granted, did the failed update again and every one after it."""
    pace, done = (run["receipt"] or {}).get("pace") or {}, (run.get("paths") or {}).get("cut") or {}
    if done.get("after_optimizer_steps") != P.CUT_AFTER or done["granted_bytes"] != int(P.CUT_SHARE * done["needed_bytes"]):
        return bar("UNRESOLVED", f"the card was not cut to {P.CUT_SHARE} after update {P.CUT_AFTER}", cut=done)
    faults, out = short_faults(run), pace.get("out_of_memory")
    if not faults:
        errors, ways = [x for x in pace["errors"] if x["memory"]], pace["ways"]
        if not errors:
            return bar("UNRESOLVED", "the run did not run out of memory", cut=done)
        if any(x["update"] <= P.CUT_AFTER for x in errors) or any(x["while"] == "optimizer step" for x in errors) or steps_taken(run) != P.SHORT_UPDATES:
            return bar("UNRESOLVED", "memory did not run out where it was cut: before it, or inside an optimizer step", cut=done, errors=errors)
        last = ways[-1]
        if not all(x["while"] == "training" for x in errors) or out != {"probe": 0, "trial": 0, "training": len(errors), "any": True}:
            faults.append("memory ran out outside training, or was counted otherwise")
        left, used = ([(x["micro_batch"], x["loop"]) for x in xs] for xs in (pace["errors"], ways))
        follows = all(x["update"] == a["to_update"] + 1 == b["from_update"] for x, a, b in zip(pace["errors"], ways, ways[1:]))
        whole = ways[0]["from_update"] == 1 and last["to_update"] == P.SHORT_UPDATES and all(w["from_update"] <= w["to_update"] + 1 for w in ways)
        if left != used[:-1] or used[-1] in left or not follows or not whole:
            faults.append("the failed update was not done again in another way that finished the run")
        if P.DEVICE == "cuda" and not 0 < last["device_peak_bytes"] <= done["granted_bytes"] <= done["needed_bytes"]:
            faults.append("the way that finished did not stay inside what was granted")
    return passed(not faults, faults=faults, cut=done, counts=out, ways=pace.get("ways"))


def killed(run) -> dict:
    """It was killed after the registered update with whole saves on the disk, and one more command went on right after the newest of them."""
    before, saves = run["first"], [int(s.removeprefix("update-")) for s in run["saves"]]
    if before["rc"] != -9 or len(saves) < P.SAVES_BY_THEN or saves != sorted(set(saves)) or before["said_update"] != P.KILL_AT or saves[-1] > P.KILL_AT:
        return bar("UNRESOLVED", f"the run was not killed after update {P.KILL_AT} with {P.SAVES_BY_THEN} saves on the disk", saves=run["saves"], first=before)
    faults, again = short_faults(run), (run["receipt"] or {}).get("continued") or {}
    if again.get("times") != 1 or again.get("at_updates") != saves[-1:]:
        faults.append(f"it did not go on once, after update {saves[-1]}")
    elif steps_taken(run) != P.SHORT_UPDATES - saves[-1]:
        faults.append(f"the second command took {steps_taken(run)} optimizer steps, not {P.SHORT_UPDATES - saves[-1]}")
    return passed(not faults, faults=faults, saves=run["saves"], killed_after=before["said_update"], went_on_after=again.get("at_updates"))


def started_over(run) -> dict:
    """The experts lost their room on the card, and the same command trained every update from the first one on with the experts in host memory. A
    run that ended badly fails, whatever became of the shortage. One that finished without starting over never met it."""
    r, name, cut_to = run["receipt"] or {}, run["name"], (run.get("paths") or {}).get("cut") or {}
    if name == "crowded":
        if not run["helper"]["alive"] or run["helper"]["took"] != int(P.TAKEN_GIB * 2**30):
            return bar("UNRESOLVED", f"the helper did not hold {P.TAKEN_GIB} GiB of the card to the end", helper=run["helper"])
    elif cut_to.get("after_optimizer_steps") != P.CUT_AFTER or cut_to["granted_bytes"] != int(P.SQUEEZED_SHARE * cut_to["needed_bytes"]):
        return bar("UNRESOLVED", f"the card was not cut to {P.SQUEEZED_SHARE} after update {P.CUT_AFTER}", cut=cut_to)
    faults, note = short_faults(run), ((r.get("plan") or {}).get("provenance") or {}).get("started_over")
    if not faults and not note:
        return bar("UNRESOLVED", f"it finished with the experts in {r['setup']['expert_residency']} memory and never had to start over")
    if not faults:
        if r["setup"]["expert_residency"] != "host" or not P.OUT_OF_MEMORY.search(note["why"]):
            faults.append(f"it started over with the experts in {r['setup']['expert_residency']} memory, because: {note['why']}")
        if steps_taken(run) != P.SHORT_UPDATES:
            faults.append(f"the second start took {steps_taken(run)} optimizer steps, not {P.SHORT_UPDATES}")
        if name == "squeezed" and (not cut_to.get("again") or P.DEVICE == "cuda" and not 0 < r["measured"]["device_reserved_peak_bytes"] <= cut_to["granted_bytes"]):
            faults.append("the second start did not stay inside what was granted")
    return passed(not faults, faults=faults, started_over=note, **({"cut": cut_to} if name == "squeezed" else {"helper": run["helper"]}), seconds=run["seconds"],
                  way=way_of(run) if P.finished(run) else None)


def over(w: Path, names) -> dict:
    """The bars of the runs that have to start over. One that could not be set up, or was not started, has no answer."""
    bars = {}
    for name in names:
        run = read(w / "runs" / name / "run.json")
        need(run is None or run["name"] == name and run["options"] == [] and run["rc"] is not None, f"{name}: another command")
        need(not P.finished(run) or run["receipt"]["model"]["model"] == P.MODEL, f"{name}: another model")
        bars[name] = bar("UNRESOLVED", "not started" if run is None else f"the run {ended(run)}") if run is None or run["rc"] == P.LATE else started_over(run)
    return bars


def extra(w: Path, looks_wrong: list) -> dict:
    """The three extra runs, each with its own bar. A run that could not be set up has no answer."""
    runs, bars = {n: read(w / "runs" / n / "run.json") for n in P.EXTRA}, {}
    for name, judge in (("tight", tight), ("cut", cut), ("killed", killed)):
        run, not_done = runs[name], read(w / "runs" / name / "not-done.json")
        if run is None or not_done:
            bars[name] = bar("UNRESOLVED", (not_done or {}).get("why", "not started"))
            continue
        need(run["name"] == name and run["options"] == (["--save-minutes", "1"] if name == "killed" else []) and run["rc"] is not None, f"{name}: another command")
        bars[name] = bar("UNRESOLVED", f"the run {ended(run)}") if run["rc"] == P.LATE else judge(run)
    done = {n: r for n, r in runs.items() if P.finished(r)}
    need(all(r["receipt"]["model"]["model"] == P.MODEL for r in done.values()), "another model")
    losses = {n: losses_of(r) for n, r in done.items()}
    apart = {n: beside(looks_wrong, f"the losses of {n} against tight's", lambda v=v: max(abs(a - b) for a, b in zip(v, losses["tight"])))
             for n, v in losses.items() if n != "tight" and "tight" in losses}
    score = beside(looks_wrong, "the adapter's score", lambda: {"not_scored": why} if (why := left_nothing(w, "the adapter's score", looks_wrong))
                   else read(w / "scores" / "killed.json")["loss"])
    return {"bars": bars, "runs": {n: beside(looks_wrong, f"the figures of {n}", lambda r=r: summary(r)) for n, r in runs.items() if r}, "losses": losses,
            "largest_loss_difference_from_tight": apart, "score": score}


def reduce(w: Path) -> dict:
    run_id, looks_wrong = (read(w / "pins.json") or {}).get("run_id") or "", []
    try:
        need(P.RUN_ID.fullmatch(run_id), "no pins")
        pins, ((*_, groups), host) = check_pins(read(w / "pins.json"), run_id), P.box(run_id)
        need((read(w / "fetched.json") or {}) == {"model": P.MODEL, "revision": P.REVISION, "missing": []}, "another checkpoint, or not a whole one")
        cells = {"install": first_use(read(w / "first" / "first_run.json"), False)}
        need(cells["install"]["verdict"] != "UNRESOLVED", "the install left no record")
        tested = beside(looks_wrong, "the optimizer's own test", lambda: optimizer(read(w / "optimizer.json"), left_nothing(w, "the optimizer's own test", looks_wrong)))
        if host == "x":
            got = extra(w, looks_wrong)
            whole = all(b["verdict"] != "UNRESOLVED" for b in got["bars"].values())
            return {"schema": P.SCHEMA, "run_id": run_id, "verdict": "READ" if whole else "PART", "first_use": cells, "pins": pins, "optimizer_test": tested,
                    "looks_wrong": looks_wrong, **got}
        auto, final = (read(w / "runs" / n / "run.json") for n in ("automatic", "finalist"))
        for name, run in (("automatic", auto), ("finalist", final)):
            if run:
                check_run(run, name)
        if auto and final:
            first, second = (auto, final) if host == 1 else (final, auto)
            need(first["steady_ended"] <= second["steady_began"], "the two full runs were not one after the other in this host's order")
        fixed, none, screens = read(w / "finalist.json"), read(w / "no_finalist.json"), {g: s for g in P.GROUPS if g != P.APART and (s := read(w / "screens" / f"{g}.json"))}
        for g, s in screens.items():
            check_screen(g, s, host)
        check_loss_rule(screens, auto, final)
        seen, what = {g: ways_seen(s) for g, s in screens.items()}, f"screen {P.APART}"
        if P.APART in groups:
            left_nothing(w, what, looks_wrong)
        apart = beside(looks_wrong, what, lambda: read(w / "screens" / f"{P.APART}.json"))
        if apart and (ways := beside(looks_wrong, what, lambda: ways_seen(apart))):
            seen[P.APART] = ways
            for check in (lambda: check_screen(P.APART, apart, host), lambda: check_loss_rule({P.APART: apart}, auto, final)):
                beside(looks_wrong, what, check)
        check_finalist(fixed, none, screens, final)
        score = read(w / "scores" / "automatic.json")
        card = {n: beside(looks_wrong, f"the card's clocks in the {n} run", lambda n=n, run=run: {**clocks(w / "runs" / n / "card.txt"), "another_program": another_program(run, w / "runs" / n / "card.txt")})
                for n, run in (("automatic", auto), ("finalist", final)) if run}
        bars = {"choice": choice(auto, final, fixed, none, screens, groups, card), "forecast": forecast(auto, card), "recipe": recipe(auto, final, fixed, none), "result": result(auto, score), "memory": memory(auto)}
        bars["choice"]["card"] = card                                 # a host that was held back slows a run as a bad choice does
        if host == 2:
            cells["no compiler"] = beside(looks_wrong, "the first run without a compiler", lambda: first_use(read(w / "first-refused" / "first_run.json"), True))
        if P.nothing_trained(screens, auto, final, bool(ran_out(auto) or ran_out(final))):
            why = f"{P.NOTHING_TRAINED}: no word about the choice; the automatic run {ended(auto)}"
            bars = {n: bar("UNRESOLVED", why) for n in bars}
        bars.update(over(w, P.start_over(run_id).split()))
        whole = all(b["verdict"] != "UNRESOLVED" for b in bars.values())
        return {"schema": P.SCHEMA, "run_id": run_id, "verdict": "READ" if whole else "PART", "bars": bars, "first_use": cells,
                "tool_calls": beside(looks_wrong, "the tool calls", lambda: calls(read(w / "scores" / "automatic-calls.json"), left_nothing(w, "the tool calls", looks_wrong))),
                "finalist": fixed, "no_finalist": none, "pins": pins, "optimizer_test": tested,
                "automatic": beside(looks_wrong, "the automatic run's figures", lambda: {**summary(auto), "card": card["automatic"]}) if auto else None,
                "finalist_run": beside(looks_wrong, "the finalist's figures", lambda: {**summary(final), "card": card["finalist"]}) if final else None,
                "screens": seen, "looks_wrong": looks_wrong}
    except Void as why:
        return {"schema": P.SCHEMA, "run_id": run_id, "verdict": "VOID", "why": str(why)}
    except UNREADABLE as error:
        return {"schema": P.SCHEMA, "run_id": run_id, "verdict": "VOID", "why": f"evidence that cannot be read: {type(error).__name__}: {error}"}


if __name__ == "__main__":
    print(json.dumps(reduce(Path(sys.argv[1])), indent=1, sort_keys=True))

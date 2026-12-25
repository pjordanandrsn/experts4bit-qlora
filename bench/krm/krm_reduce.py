#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KRM: what is more room for kept layers worth, and does a step wait when the optimizer's state travels? Its pins, settings and rules, the next check or draw
for the box script, and the reading (KRM-PREREG.md). Standard library only.

    krm_reduce.py next FOLDER     the next gradient check or draw as SETTING/TAG, "DONE", or "STOP"
    krm_reduce.py score FOLDER    krm_reading.json, and the verdict on the last line

Every setting is lane KBR's arm F at another limit, in a folder of its own and under that lane's names. So lane KBR's rules judge it as they were registered; only
the limit and the table of layers are exchanged for the time of the question (``at``)."""
import argparse
import contextlib
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not (HERE / "kbr_reduce.py").exists():                  # in the repository; on the box all files lie in one folder
    sys.path.insert(0, str(HERE.parent / "kbr"))
import kbr_reduce as kbr  # noqa: E402

kbl, kml = kbr.kbl, kbr.kml

# -- the pins ----------------------------------------------------------------------------------------------------------------------------------------
E4B_SHA, GNF4_SHA, PLAN = "2e3c374f83551dfddae76fd91a123d836ac3d618", "6641b32b16b21dadff05697dae5712fc1fbbeca5", "KRM-PREREG.md"
OPEN = ()                                             # a box is refused while anything is
for _module in (kbr, kbl, kml):
    _module.E4B_SHA, _module.GNF4_SHA = E4B_SHA, GNF4_SHA


def _wrong_check(name, doc, start, _kbr=kbr.wrong_check):
    """Where every layer of the checked step is kept none runs again. The hook then writes down no count of those, and lane KBR's rule asks for a count of 0."""
    form = doc.get("compact_form") or {}
    if name == "F" and form.get("recomputed") == {}:
        doc = {**doc, "compact_form": {**form, "recomputed": {"on": 0}}}
    return _kbr(name, doc, start)


kbr.wrong_check = _wrong_check

# -- the settings ------------------------------------------------------------------------------------------------------------------------------------
#: GB that the setting may reach: lane KBR's; what the optimizer's state (1.305 GB) and the word table (0.622 GB) would free; every layer kept
SETTINGS = {"now": 24.0, "room": 25.93, "all": 30.0}
ORDER = ("now/F-1", "room/F-1", "all/F-1", "all/F-2", "room/F-2", "now/F-2")
GATES = ("now/gate-D", "now/gate-D-again", "now/gate-F", "room/gate-F", "all/gate-F")
OF_D = ("gate-D.json", "gate-D-again.json", "start-gate-D.json", "start-gate-D-again.json", "grad_gate-D.json")      # one reference for all settings
#: {setting: arm F's row of lane KBL's table at that setting's limit}, from the pinned package on a CPU. The box computes it again
TABLES = json.loads((HERE / "krm_layers.json").read_text(encoding="utf-8"))

# -- what travels in setting "room", in every other step: stand-ins, as large as a layer's state each --------------------------------------------------
PIECES, PIECE = 48, 27_189_760
BACK_AFTER = 16                                       # layers whose backward is over. By then all of it fits under 24.0 GB in every recorded step of lane KBR

# -- the rules, on the pairs (now/F-1, room/F-1) and (now/F-2, room/F-2) -------------------------------------------------------------------------------
GO_MS, STOP_MS, COPIES_MS, PACE = 100.0, 60.0, 25.0, 0.50
LONG = 870                                            # padded positions above which the card sets the pace
FIRST, UNPROFILED = 10, 57                            # steps 11 to 57; the last three are profiled
KBR_MS, NEAR_MS = (1740.0, 1789.0), 50.0             # lane KBR's two draws of arm F, and how far outside them "now" may lie: the bars above were set for such a host
QUICKEST, SLOWEST = min(KBR_MS) - NEAR_MS, max(KBR_MS) + NEAR_MS
KBR_CPU = r"AMD EPYC 7\w\d2P?\b"                      # the processor generation of lane KBR's machine; every model of it ends in 2
GO, STOP = "GO ON WITH THE STATE, THE WORD TABLE AND THE LOSS", "STOP: MORE ROOM IS NOT WORTH IT"
SOME = "THE WORD TABLE AND THE LOSS ONLY: THE STATE STAYS ON THE CARD"
REDO = "THE CARD IS SLOWER THAN THE BUDGET SAYS: REDO IT FIRST"
#: a slower host takes longer to run a layer again, so the same room saves more there and the bars are easier to pass; on a quicker one it is the other way
SLOW = "NO ANSWER: THIS HOST IS SLOWER THAN LANE KBR'S, AND ROOM SAVES MORE ON IT"
QUICK = "NO ANSWER: THIS HOST IS QUICKER THAN LANE KBR'S, AND ROOM SAVES LESS ON IT"
NO_REFERENCE = "VOID: D DOES NOT REPEAT ITS OWN GRADIENTS, SO NOTHING CAN BE HELD AGAINST THEM"
NO_ROOM = "NO ANSWER: OUT OF MEMORY ON THIS CARD"      # what is done next is not the same for every setting: the plan's table says it
#: what a gradient check that did not pass makes of the run, the most telling first
CHECKS = {"DIFFER": "STOP: WITH OTHER LAYERS KEPT THE GRADIENTS ARE OTHERS", "DID NOT FIT": "NO ANSWER: OUT OF MEMORY IN A GRADIENT CHECK", "VOID": "VOID: A GRADIENT CHECK SAYS NOTHING",
          "NOT RUN": "INCOMPLETE: A GRADIENT CHECK LEFT NO RECORD"}


def split(tag):
    setting, _, name = tag.partition("/")
    return setting, name


@contextlib.contextmanager
def at(setting):
    """Lane KBR's rules, with this setting's limit and table in the place of its own."""
    old = kbl.LIMIT_GB, kbl.TABLE
    kbl.LIMIT_GB, kbl.TABLE = SETTINGS[setting], {"up_to": TABLES["up_to"], "F": TABLES[setting]}
    try:
        yield
    finally:
        kbl.LIMIT_GB, kbl.TABLE = old


def travels(tag, step):
    """Whether the stand-ins go out and come back in ``step``, counted from 1: the even steps of the first draw, the odd ones of the second."""
    return split(tag)[0] == "room" and step % 2 == (tag == "room/F-2")


def wrong_moves(tag, r):
    """Why what travelled is not the plan's; empty when it is."""
    m = kml.record(r).get("moves") or {}
    want = [s for s in range(1, kbr.STEPS + 1) if travels(tag, s)]
    out = []
    if [x.get("step") for x in m.get("steps") or []] != want:
        out.append(f"the stand-ins travelled in {len(m.get('steps') or [])} steps, not in the {len(want)} of the plan")
    if m.get("late"):
        out.append(f"in steps {m['late'][:4]} they were called back by the update and not by the backward")
    if m.get("missing"):
        out.append(f"in steps {m['missing'][:4]} they did not leave the card, or did not come back")
    if want and (m.get("pieces"), m.get("piece_bytes"), m.get("same_bytes")) != (PIECES, PIECE, True):
        out.append(f"{m.get('pieces')} stand-ins of {m.get('piece_bytes')} bytes, back unchanged: {m.get('same_bytes')}")
    return out


def said(folder):
    """{setting: lane KBR's reading of its gradient checks}"""
    out = {}
    for s in SETTINGS:
        with at(s):
            out[s] = kbr.gradients(folder / s)
    return out


def receipts(folder, end=""):
    return {f"{s}/{t}": r for s in SETTINGS for t, r in kbr.receipts(folder / s, end).items() if f"{s}/{t}" in ORDER}


def unsound(tag, r, checks):
    """Why this draw says nothing, its clock aside. One that ran out of memory at an untimed length is lost too, so the run ends there and no repeat is given for its clock."""
    setting, name = split(tag)
    with at(setting):
        out = kbr.unsound(name, r, checks[setting])
    return out + ([*wrong_moves(tag, r), *(f"out of memory at {x}" for x in kbr.ran_out(r))] if r.get("status") == "ok" else [])


def out_of_memory(found, checks):
    """{tag: (where, why that does not show that its setting lacks room)}, the second empty when it does. It is what lane KBR's ``without_room`` and ``unresolved`` say, asked over
    the draws of all settings, each under its own limit: the first one that runs out ends the run, and then only the other settings' draws tell what this card holds."""
    finished, out = {}, {}
    for t, r in found.items():
        with at(split(t)[0]):
            if not kbr.faults(split(t)[1], r):
                finished[t] = r
    for t, r in found.items():
        (setting, name), claim, untimed = split(t), kml.does_not_fit(r), kbr.ran_out(r) if r.get("status") == "ok" else []
        if claim or untimed:
            with at(setting):
                why = kml.unproven(name, r, checks[setting].get("F") or {}, [o for x, o in finished.items() if x != t]) if claim else ["the longest text had room"]
            out[t] = claim or f"out of memory at {' and '.join(untimed)}", why
    return out


def next_one(checked, draws, checks, found):
    """The next gradient check or draw; no time is looked at. A check that does not pass and a draw that is lost end the run: the pairs would be gone. One draw may
    be repeated, at once, and only for its clock."""
    if GATES[1] in checked and checks["now"]["D"]["verdict"] != "PASS":
        return "STOP"
    gate = next((g for g in GATES if g not in checked), None)
    if gate:
        return gate
    if any(checks[s]["F"]["verdict"] != "PASS" for s in SETTINGS):
        return "STOP"
    if draws:
        last = draws[-1]
        if last not in found or unsound(last, found[last], checks):
            return "STOP"
        if kml.clock_fault(found[last]):
            return last if len(set(draws)) == len(draws) and kbr.failed_clock(found[last]) else "STOP"
    return next((t for t in ORDER if t not in draws), "DONE")


def hand_out(folder):
    """The box script's step: the next check or draw, written down before it starts. The first try of a draw that is repeated stays beside it."""
    checked, draws = kbr.started(folder, "gates"), kbr.started(folder, "draws")
    tag = next_one(checked, draws, said(folder), receipts(folder))
    if tag in draws:
        setting, name = split(tag)
        for old in (folder / setting / f.format(name) for f in (*kml.FILES, "start-{}.json", "{}.log")):
            if old.exists():
                old.rename(old.with_name(f"{old.stem}.first{old.suffix}"))
    if tag not in ("STOP", "DONE"):
        with open(folder / f"{'gates' if tag in GATES else 'draws'}-started.txt", "a", encoding="utf-8") as f:
            f.write(f"{tag}\n")
    return tag


# -- the reading -------------------------------------------------------------------------------------------------------------------------------------
def cost_of_travel(first, second, odd_in_second=True):
    """ms a step that the copies take, from two draws of one setting that ran the same steps and travelled in opposite ones. What one draw is slower as a whole
    falls out, and so does each step's own length."""
    gap = {even: [first[i] - second[i] for i in range(FIRST, UNPROFILED) if ((i + 1) % 2 == 0) == even] for even in (True, False)}
    return (statistics.median(gap[True]) - statistics.median(gap[False])) / 2


def numbers(found):
    """What the six draws read. Lane KBR's step time: the median of steps 11 to 60 on the hook's clock."""
    ms = {t: kbr.own(r)["step_ms"] for t, r in found.items()}
    copies = cost_of_travel(ms["room/F-1"], ms["room/F-2"])
    without = {t: [x - copies * travels(t, i + 1) for i, x in enumerate(ms[t])] for t in ORDER}
    step = {t: statistics.median(without[t][FIRST:]) for t in ORDER}
    long = {s: [ms_ / p for t in ORDER if split(t)[0] == s for b in kml.record(found[t])["micro_batches"][FIRST:UNPROFILED] for p, ms_ in zip(b["positions"], b["card_ms"]) if p > LONG]
            for s in SETTINGS}
    moves = [x for t in ORDER for x in (kml.record(found[t]).get("moves") or {}).get("steps") or []]

    def middle(key):
        return statistics.median(x[key] for x in moves)
    return {"ms_a_step": {t: statistics.median(ms[t][FIRST:]) for t in ORDER}, "ms_a_step_without_the_copies": step, "copies_ms": copies,
            "copies_ms_where_nothing_travels": {s: cost_of_travel(ms[f"{s}/F-1"], ms[f"{s}/F-2"]) for s in ("now", "all")},
            "saved_ms": {s: [step[f"now/F-{n}"] - step[f"{s}/F-{n}"] for n in (1, 2)] for s in ("room", "all")},
            "card_ms_a_position_when_long": {s: statistics.median(x) for s, x in long.items()}, "long_micro_batches": len(long["all"]),
            "out_gb_a_second": PIECES * PIECE / 1e6 / middle("out_ms"), "back_gb_a_second": PIECES * PIECE / 1e6 / middle("back_ms"),
            "update_waited_ms": {"median": middle("waited_ms"), "most": max(x["waited_ms"] for x in moves)}, "host_ms_of_the_calls": middle("host_ms"),
            "peak_allocated_gb": {t: found[t]["peak_vram_gb"] for t in ORDER}, "held_out": {t: found[t]["eval_loss_final"] for t in ORDER}}


def decide(n):
    """The plan's three answers, and what stands beside each. An answer that the host's own speed may have made is none."""
    saved, now = n["saved_ms"]["room"], [n["ms_a_step"][f"now/F-{i}"] for i in (1, 2)]
    says = STOP if min(saved) < STOP_MS else GO if min(saved) >= GO_MS and n["copies_ms"] <= COPIES_MS else SOME
    if says == STOP and min(now) < QUICKEST:
        says = QUICK
    elif says != STOP and max(now) > SLOWEST:
        says = SLOW
    return f"{says}. ALSO {REDO}" if n["card_ms_a_position_when_long"]["all"] > PACE else says


def unlike_kbr(box, n):
    """Why the time saved here is not taken off lane KBR's step, on which the budget of 1.45 s rests; empty when it may be."""
    out, cpu = [], (box or {}).get("cpu") or "unknown"
    if not re.match(KBR_CPU, cpu):
        out.append(f"the processor is of another generation: {cpu}")
    now = [n["ms_a_step"][f"now/F-{i}"] for i in (1, 2)]
    if not all(QUICKEST <= x <= SLOWEST for x in now):
        out.append(f"\"now\" took {now[0]:.0f} and {now[1]:.0f} ms, and lane KBR's step {KBR_MS[0]:.0f} and {KBR_MS[1]:.0f}")
    return out


def unchecked(checks):
    """The verdict of a run whose gradient checks did not all pass; None when they did. D is one reference for all settings, and it is asked first."""
    each = {"D": checks["now"].get("D"), **{f"F in {s}": checks[s].get("F") for s in SETTINGS}}
    each = {name: x or {"verdict": "NOT RUN"} for name, x in each.items()}
    if each["D"]["verdict"] == "DIFFER":
        return NO_REFERENCE
    for what, says in CHECKS.items():
        bad = [f"{name} ({x['why'][0]})" if x.get("why") else name for name, x in each.items() if x["verdict"] == what]
        if bad:
            return f"{says}: {'; '.join(bad)}"
    return None


def verdict(found, checks, box, plan, firsts=None, draws=ORDER):
    firsts, lost = firsts or {}, {}
    for t in ORDER:
        r = found.get(t)
        why = ["not run, or it left no receipt"] if r is None else [*unsound(t, r, checks), *(kml.clock_fault(r) if r.get("status") == "ok" else [])]
        if why:
            lost[t] = why
    whole = [*kbr.wrong_box(box, plan), *kbr.apart([r for t, r in found.items() if t not in lost])]
    unknown = [t for t in ORDER if (t in found or t in firsts) and t not in draws]
    if unknown:
        whole.append(f"receipts of {', '.join(unknown)}, whose start nobody wrote down")
    once = [t for i, t in enumerate(draws) if i == 0 or t != draws[i - 1]]
    if tuple(once) != ORDER[:len(once)] or {t for t in ORDER if list(draws).count(t) > 1} != set(firsts) or len(firsts) > 1:
        whole.append(f"the draws started as {' '.join(draws)}, with first tries kept of {', '.join(firsts) or 'none'}")
    whole += [f"{t} was repeated, and more than its first try's clock had failed" for t, r in firsts.items() if not kbr.failed_clock(r) or unsound(t, r, checks)]
    doc = {"rules": PLAN, "packages": {"experts4bit-qlora": E4B_SHA, "grouped-nf4-gemm": GNF4_SHA, "torch": kbr.TORCH, "triton": kbr.TRITON}, "lost": lost,
           "gradients": checks, "host": {k: (box or {}).get(k) for k in ("card", "driver", "cpu", "physical_cores", "memory_gib", "single_thread_mops", "python")}}
    if whole:
        return {**doc, "verdict": "VOID: " + "; ".join(whole)}
    if unchecked(checks):
        return {**doc, "verdict": unchecked(checks)}
    full = out_of_memory(found, checks)
    doc["out_of_memory"] = {t: {"where": where, "and it is not known why": why} for t, (where, why) in full.items()}
    small = [f"{t} {where}" for t, (where, why) in full.items() if not why]
    if small:
        return {**doc, "verdict": f"{NO_ROOM}: {'; '.join(small)}"}
    lost.update({t: [f"{where}, and it is not known why: {'; '.join(why)}"] for t, (where, why) in full.items()})
    if lost:
        return {**doc, "verdict": f"INCOMPLETE: {'; '.join(f'{t}: {w[0]}' for t, w in lost.items())}"}
    n = numbers(found)
    unlike = unlike_kbr(box, n)
    return {**doc, **n, "not_beside_lane_kbr": unlike, "verdict": decide(n) + (f". NOT TO BE SET AGAINST 1.45 S: {'; '.join(unlike)}" if unlike else "")}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=("score", "next"))
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    if a.what == "next":
        print(hand_out(a.folder))
        return
    doc = verdict(receipts(a.folder), said(a.folder), kml._read(a.folder / "box.json"), hashlib.sha256((HERE / PLAN).read_bytes()).hexdigest(), receipts(a.folder, ".first"),
                  kbr.started(a.folder, "draws"))
    (a.folder / "krm_reading.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1))
    print("VERDICT", doc["verdict"])


if __name__ == "__main__":
    main()

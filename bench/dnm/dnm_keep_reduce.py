#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 13: what does e4b's trainer save when it keeps whole decoder layers instead of recomputing them, beside the four settings that leave the padding out? The arms, the
runs and the reading (DNM-AMENDMENT-13.md). The times are read as in dnm_pad_reduce.py. Standard library only.

    dnm_keep_reduce.py score FOLDER    dnm_keep_reading.json, and the verdict on the last line"""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_bucket_reduce as bucket  # noqa: E402


def _own():
    """dnm_pad_reduce.py once more, under another name, so that what is set below changes nothing for the earlier plans."""
    spec = importlib.util.spec_from_file_location("dnm_pad_reduce_for_kept_layers", HERE / "dnm_pad_reduce.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


own = _own()
loop, red = own.loop, own.red
PLAN, OPEN = "DNM-AMENDMENT-13.md", ()                     # a box is refused while anything is open
KEEP = "E4B_TRAIN_KEEP_LAYERS_GB"
GB = {"P": 26.0, "C": 28.0}                                # what an arm may have allocated
FULL, USUAL = bucket.FULL, bucket.USUAL
BYTES = {USUAL: f"the gradients at {USUAL}", FULL: f"the gradients at {FULL}"}          # at 4,096 some micro-batches have calls that are decoded once; at 2,048 more layers are kept
BUDGET = {FULL: 4096, USUAL: 2048, BYTES[FULL]: 4096, BYTES[USUAL]: 2048}
ORDER = ("ACPQA", "AQCPA", "APQCA")                        # the gradients' steps for one group of rows. The same arm first and last says whether a step repeats itself
SAME, OTHER, OVER = "SAME BYTES", "OTHER BYTES", "OVER ITS LIMIT"
ADAPTERS = 576                                             # tensors with a gradient: four for each layer's experts, two for each of its four projections
four = bucket.pad.ARMS["C"]
own.PLAN, own.OPEN = PLAN, OPEN
own.ARMS = {"A": four, "C": ({**four[0], KEEP: "28"}, *four[1:]), "P": ({**four[0], KEEP: "26"}, *four[1:]), "Q": four}
own.SAID = {"A": "every layer recomputed", "C": "layers kept under 28 GB", "P": "layers kept under 26 GB", "Q": "A once more"}
own.ORDERS = ("AQCP", "QAPC", "CPAQ", "PCQA")              # every arm once at every place. A and Q, which are the same, stand side by side, so that one of them mostly follows the other and no kept layers
own.ONE, own.SHORT = USUAL, {"bytes2048": BYTES[USUAL], "2048": USUAL, "bytes4096": BYTES[FULL], "4096": FULL}
own.GROUPS, own.PASSES, own.PROFILED = {USUAL: 24, FULL: 24, BYTES[USUAL]: 2, BYTES[FULL]: 2}, {USUAL: 2, FULL: 2}, {USUAL: "", FULL: ""}
own.CHANGES = {"layers kept under 28 GB": ("A", "C"), "layers kept under 26 GB": ("A", "P"), "A once more": ("A", "Q")}
own.DECIDES = tuple(own.CHANGES)
own.PAIRED = ("A", "C", "P", "Q")
plan_, times_ = own.plan, own.times


def plan(name):
    if name not in BYTES.values():
        return plan_(name)
    out = [{"phase": "bytes", "group": g, "arm": a, "pass": i} for g in range(own.WARM + own.GROUPS[name]) for i, a in enumerate(ORDER[g % len(ORDER)])]
    return out + [{"phase": "end", "group": 0, "arm": "A", "pass": 0}]


def environment(name, out):
    """The trainer's variables. It is started with the padding left out, with buckets, with the mask and with the setting; every step then has its own arm's."""
    fixed = {"E4B_TRAIN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if name in BYTES.values() else {}
    return {**loop.COMMON, **loop.LOOPS[loop.ONE], "TOKEN_BUDGET": str(BUDGET[name]), "STEPS": str(len(plan(name))), "EVAL_EVERY": "100000", "LR": "0", **own.OUT, **bucket.BUCKETS, KEEP: f"{max(GB.values()):g}", **fixed, "OUT": str(out)}


def runs(step):
    """How often the layers of each micro-batch ran forward: twice, and a kept one once."""
    return [2 * red.LAYERS - n for n in step["kept"]]


def unsound(name, step, group):
    """Why a step is not what its arm says."""
    counts, path, arm, kept = step["counts"], step["path"], step["arm"], step["kept"]
    if len(kept) != len(group) or not all(0 <= n <= red.LAYERS for n in kept) or (arm not in GB and any(kept)):
        return [f"{arm}: it kept {kept} layers in {len(group)} micro-batches"]
    ran, away, why = runs(step), [rows * width - n for rows, width, n in group], []
    if counts["masked"] or counts["unmasked"] != sum(ran):
        why.append(f"{arm}: {sum(ran)} runs of a layer were to be, all without a mask, and its counts are {counts}")
    if counts["kernel"] + counts["decoded_dgrad"] != 2 * red.LAYERS * len(group) or counts["dense"] or counts["loop"]:
        why.append(f"{arm}: its counts {counts} do not show its route")
    if counts["decoded_dgrad"] < (least := own.must_decode(red.LAYERS, [n for *_, n in group])):
        why.append(f"{arm}: at least {least} of its products were to be decoded once, and its counts are {counts}")
    want = {"padded calls": sum(r for r, x in zip(ran, away) if x), "left out": sum(r * x for r, x in zip(ran, away))}
    if {k: counts[k] for k in want} != want:
        why.append(f"{arm}: its experts were to leave out {want}, and its counts are {counts}")
    if path["padded"] or not path["padded_bucketed"] or path["padded_bucketed"] + path["loop"] != 2 * sum(ran):
        why.append(f"{arm}: its adapters' {2 * sum(ran)} calls {path} did not all go in buckets")
    if not (red.number(step.get("loss")) and red.number(step.get("norm")) and step["norm"] > 0):
        why.append(f"{arm}: its loss is {step.get('loss')}, and its gradient's length {step.get('norm')}")
    return why


def cycles(name, doc):
    """[(pass, group, {arm: step})] of the timed steps, in which every arm is there; and why the others do not count. As in dnm_pad_reduce.py, but a kept layer runs once."""
    found, lost, good = {}, [], []
    for i, (what, s) in enumerate(zip(doc["plan"], doc["steps"], strict=False)):
        if what["phase"] == "timed":
            found.setdefault((what["pass"], what["group"]), {})[what["arm"]] = {**s, "arm": what["arm"], "behind": doc["plan"][i - 1]["arm"]}
    for (p, g), arms in found.items():
        if set(arms) != set(own.ARMS):
            lost.append(f"group {g}, pass {p}: only {sorted(arms)}")
        elif statistics.median(s["foreign"] for s in arms.values()) > red.FOREIGN:
            lost.append(f"group {g}, pass {p}: a busy host")
        else:
            good.append((p, g, arms))
    return good, lost


def same(name, doc):
    """{"verdict", "why", "arms": {arm: SAME or OTHER}}: every adapter's gradient, before it is clipped, held against the arm without kept layers on the same rows."""
    def no(*why):
        return {"verdict": red.UNREAD, "why": list(why)[:3], "arms": {}}
    if not doc or doc.get("failed"):
        return no((doc or {}).get("failed") or "no receipt")
    if (doc.get("e4b") or {}).get("of_the_kit") is not False:
        return no("another e4b than the installed one")
    if doc["loop"] != name or doc["plan"] != plan(name) or len(doc["steps"]) < len(doc["plan"]) - 1:
        return no(f"{len(doc['steps'])} steps were made, and the plan has {len(plan(name)) - 1}")
    if doc.get("empty") != []:
        return no(f"its adapters were to begin with values, and these did not: {doc.get('empty')}"[:300])
    of, why = {}, []
    for what, s in zip(doc["plan"], doc["steps"], strict=False):
        if what["phase"] == "bytes":
            why += unsound(name, {**s, "arm": what["arm"]}, doc["groups"][what["group"]])
            got = s["gradients"] or {}
            if got.get("adapters") != ADAPTERS or got.get("without", ADAPTERS) >= ADAPTERS // 2:
                why.append(f"{what['arm']}, group {what['group']}: {got.get('adapters')} adapters with a gradient, {got.get('without')} of them all zero")
            of.setdefault(what["group"], {}).setdefault(what["arm"], []).append((got.get("sha256"), s["loss"]))
    why += [f"group {g}: the same step gave other bytes the second time" for g, arms in of.items() if len(set(arms["A"])) > 1]
    for arm in GB:
        if not any(sum(s["kept"]) for what, s in zip(doc["plan"], doc["steps"], strict=False) if what["phase"] == "bytes" and what["arm"] == arm):
            why.append(f"{arm}: it kept no layer")
    if why:
        return no(*why)
    away = {arm: [g for g, arms in of.items() if arms[arm][0] != arms["A"][0]] for arm in own.PAIRED[1:]}
    return {"verdict": "READ", "why": [f"{own.SAID[a]}: other bytes in the groups {gs}" for a, gs in away.items() if gs], "groups": len(of), "arms": {a: OTHER if gs else SAME for a, gs in away.items()},
            "layers kept": {a: [s["kept"] for what, s in zip(doc["plan"], doc["steps"], strict=False) if what["phase"] == "bytes" and what["arm"] == a] for a in GB}}


def fell(doc):
    """The arm of the step that ran out of memory, or None."""
    return doc["plan"][len(doc["steps"])]["arm"] if doc and "ran out of memory" in str(doc.get("failed")) and len(doc.get("steps") or ()) < len(doc.get("plan") or ()) else None


def after(good):
    """What a step of A or Q takes more when it follows kept layers, in ms a micro-batch: in the cycles in which one of the two does, and the other follows it."""
    more = []
    for *_, arms in good:
        behind = {a: arms[a]["behind"] in GB for a in "AQ"}
        if len(set(behind.values())) == 2:
            dirty = "A" if behind["A"] else "Q"
            more.append(own.ms(arms[dirty]) - own.ms(arms["AQ".replace(dirty, "")]))
    return {"ms": round(statistics.fmean(more), 1), "cycles": len(more)} if more else None


def times(name, doc, bytes_):
    """dnm_pad_reduce.py's reading, with how many layers were kept, and whether an arm stayed under its limit in all its steps, those of a busy host too. Without the same bytes
    there is no yes, and over its limit neither."""
    out, out_of = times_(name, doc, {a: red.NEAR_ENOUGH if v == SAME else v for a, v in bytes_.items()}), fell(doc)
    if out_of:
        said = f"a step of {out_of} ran out of memory"
        out["changes"] = {what: {"verdict": OVER if with_ == out_of else red.UNREAD, "why": [said]} if out_of in (without, with_) or not out["changes"] else out["changes"][what] for what, (without, with_) in own.CHANGES.items()}
    if out["verdict"] != "READ":
        return out
    good, _ = cycles(name, doc)
    out["follows kept layers_ms"] = after(good)
    out["layers kept"] = {a: round(statistics.fmean(n for *_, arms in good for n in arms[a]["kept"]), 1) for a in GB}
    control = out["changes"]["A once more"]
    out["reserved_gb"] = round(max(s["reserved"] for *_, arms in good for s in arms.values()) / 1e9, 2)
    for what, (_, with_) in own.CHANGES.items():
        said = out["changes"][what]
        if with_ in GB and "share" not in control:
            said.update(verdict=red.UNREAD, why=[*said["why"], "A once more isn't read"])
        elif with_ in GB and said["verdict"] == red.PAYS and said["saves_ms"][1] - abs(control["saves_ms"][0]) < red.SHARE * out["ms"]["A"]:
            said.update(verdict=red.LITTLE, why=[*said["why"], "less what A once more differs from A, it isn't enough"])
        if with_ in GB and (peak := max(s["peak"] for w, s in zip(doc["plan"], doc["steps"], strict=False) if w["arm"] == with_)) > GB[with_] * 1e9:
            said.update(verdict=OVER, why=[*said["why"], f"its peak is {peak / 1e9:.2f} GB, and {GB[with_]:g} were allowed"])
    return out


own.plan, own.environment, own.unsound, own.cycles = plan, environment, unsound, cycles


def reading(folder):
    def receipt(short):
        try:
            return json.loads((Path(folder) / f"turns-{short}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    out, log = {"gradients": {}, "times": {}}, Path(folder) / "gpuclk.txt"
    for short, name in own.SHORT.items():
        if name in BYTES.values():
            out["gradients"][name] = same(name, receipt(short))
        else:
            doc = receipt(short)
            out["times"][name] = t = times(name, doc, out["gradients"][BYTES[name]]["arms"])
            if doc and doc.get("span") and log.is_file():
                t["card_mhz"] = red.clock(log.read_text(encoding="utf-8"), [doc["span"]])
    said = [f"{name}: " + (", ".join(f"{own.SAID[a]} {v}" for a, v in got["arms"].items()) or f"{red.UNREAD} ({got['why'][0]})") for name, got in out["gradients"].items()]
    for name, t in out["times"].items():
        said.append(f"{name}: " + (", ".join(f"{what} {t['changes'][what]['verdict']}" + (f" ({t['changes'][what]['saves_ms'][0]} ms, {t['changes'][what]['share']:.0%})" if "share" in t["changes"][what] else "") for what in own.DECIDES) if t["changes"] else f"{t['verdict']} ({t['why'][0]})"))
    return {**out, "verdict": "; ".join(said)}


own.reading = reading


def main(argv):
    folder = Path(argv[1])
    out = reading(folder)
    (folder / "dnm_keep_reading.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"VERDICT {out['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

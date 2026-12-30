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
KEEP, COMPACT = "E4B_TRAIN_KEEP_LAYERS_GB", "NF4_QLORA_COMPACT_DELTA"
GB = {"P": 26.0, "C": 28.0}                                # what an arm may have allocated
FULL, USUAL, BYTES = bucket.FULL, bucket.USUAL, "the gradients"
BUDGET = {FULL: 4096, USUAL: 2048, BYTES: 4096}            # at 4,096 places there are micro-batches with calls that are decoded once, and others
ORDER = ("ACPQA", "AQCPA", "APQCA")                        # the gradients' steps for one group of rows. The same arm first and last says whether a step repeats itself
SAME, OTHER, OVER = "SAME BYTES", "OTHER BYTES", "OVER ITS LIMIT"
ADAPTERS = 576                                             # tensors with a gradient: four for each layer's experts, two for each of its four projections
four = bucket.pad.ARMS["C"]
own.PLAN, own.OPEN = PLAN, OPEN
own.ARMS = {"A": four, "C": ({**four[0], COMPACT: "1", KEEP: "28"}, *four[1:]), "P": ({**four[0], COMPACT: "1", KEEP: "26"}, *four[1:]), "Q": ({**four[0], COMPACT: "1"}, *four[1:])}
own.SAID = {"A": "the four settings", "C": "and layers kept under 28 GB", "P": "and layers kept under 26 GB", "Q": "and the compact form alone"}
own.ONE, own.SHORT = USUAL, {"bytes": BYTES, "2048": USUAL, "4096": FULL}
own.GROUPS, own.PASSES, own.PROFILED = {USUAL: 24, FULL: 24, BYTES: 4}, {USUAL: 2, FULL: 2}, {USUAL: "", FULL: ""}
own.CHANGES = {"layers kept under 28 GB": ("A", "C"), "layers kept under 26 GB": ("A", "P"), "the compact form alone": ("A", "Q"), "28 GB beside the compact form": ("Q", "C")}
own.DECIDES = tuple(own.CHANGES)[:2]
own.PAIRED = ("A", "C", "P", "Q")
plan_, times_ = own.plan, own.times


def plan(name):
    if name != BYTES:
        return plan_(name)
    out = [{"phase": "bytes", "group": g, "arm": a, "pass": i} for g in range(own.WARM + own.GROUPS[BYTES]) for i, a in enumerate(ORDER[g % len(ORDER)])]
    return out + [{"phase": "end", "group": 0, "arm": "A", "pass": 0}]


def environment(name, out):
    """The trainer's variables. It is started with the padding left out, with the mask and with the setting; every step then has its own arm's."""
    fixed = {"E4B_TRAIN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if name == BYTES else {}
    return {**loop.COMMON, **loop.LOOPS[loop.ONE], "TOKEN_BUDGET": str(BUDGET[name]), "STEPS": str(len(plan(name))), "EVAL_EVERY": "100000", "LR": "0", **own.OUT, KEEP: f"{max(GB.values()):g}", **fixed, "OUT": str(out)}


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
    for what, s in zip(doc["plan"], doc["steps"], strict=False):
        if what["phase"] == "timed":
            found.setdefault((what["pass"], what["group"]), {})[what["arm"]] = {**s, "arm": what["arm"]}
    for (p, g), arms in found.items():
        if set(arms) != set(own.ARMS):
            lost.append(f"group {g}, pass {p}: only {sorted(arms)}")
        elif statistics.median(s["foreign"] for s in arms.values()) > red.FOREIGN:
            lost.append(f"group {g}, pass {p}: a busy host")
        else:
            good.append((p, g, arms))
    return good, lost


def same(doc):
    """{"verdict", "why", "arms": {arm: SAME or OTHER}}: every adapter's gradient, before it is clipped, held against the arm without kept layers on the same rows."""
    def no(*why):
        return {"verdict": red.UNREAD, "why": list(why)[:3], "arms": {}}
    if not doc or doc.get("failed"):
        return no((doc or {}).get("failed") or "no receipt")
    if (doc.get("e4b") or {}).get("of_the_kit") is not False:
        return no("another e4b than the installed one")
    if doc["plan"] != plan(BYTES) or len(doc["steps"]) < len(doc["plan"]) - 1:
        return no(f"{len(doc['steps'])} steps were made, and the plan has {len(plan(BYTES))}")
    if doc.get("empty") != []:
        return no(f"its adapters were to begin with values, and these did not: {doc.get('empty')}"[:300])
    of, why = {}, []
    for what, s in zip(doc["plan"], doc["steps"], strict=False):
        if what["phase"] == "bytes":
            why += unsound(BYTES, {**s, "arm": what["arm"]}, doc["groups"][what["group"]])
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


def times(name, doc, bytes_):
    """dnm_pad_reduce.py's reading, with how many layers were kept, and whether an arm stayed under its limit. Without the same bytes there is no yes, and over its limit neither."""
    out = times_(name, doc, {a: red.NEAR_ENOUGH if v == SAME else v for a, v in bytes_.items()})
    if out["verdict"] != "READ":
        return out
    good, _ = cycles(name, doc)
    out["layers kept"] = {a: round(statistics.fmean(n for *_, arms in good for n in arms[a]["kept"]), 1) for a in GB}
    out["reserved_gb"] = round(max(s["reserved"] for *_, arms in good for s in arms.values()) / 1e9, 2)
    for what, (_, with_) in own.CHANGES.items():
        said = out["changes"][what]
        if with_ in GB and "share" in said and (peak := max(arms[with_]["peak"] for *_, arms in good)) > GB[with_] * 1e9:
            said.update(verdict=OVER, why=[*said["why"], f"its peak is {peak / 1e9:.2f} GB, and {GB[with_]:g} were allowed"])
        if with_ in GB and "ran out of memory" in str(doc.get("failed")):          # which of the arms it was, the receipt can't say
            said.update(verdict=OVER, why=[*said["why"], doc["failed"]])
    return out


own.plan, own.environment, own.unsound, own.cycles = plan, environment, unsound, cycles


def reading(folder):
    def receipt(short):
        try:
            return json.loads((Path(folder) / f"turns-{short}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    got = same(receipt("bytes"))
    out, log = {"gradients": got, "times": {}}, Path(folder) / "gpuclk.txt"
    for short, name in own.SHORT.items():
        if name != BYTES:
            doc = receipt(short)
            out["times"][name] = t = times(name, doc, got["arms"])
            if doc and doc.get("span") and log.is_file():
                t["card_mhz"] = red.clock(log.read_text(encoding="utf-8"), [doc["span"]])
    said = ["gradients: " + (", ".join(f"{own.SAID[a]} {v}" for a, v in got["arms"].items()) or f"{red.UNREAD} ({got['why'][0]})")]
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

# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG's reducer (bench/htg/HTG-PREREG.md, #2191): htg-proc/1 receipts -> P1 .. P5 and what they license.

Pure JSON in, JSON out: no torch, so it runs anywhere and is tested on synthetic receipts (tests/test_htg_reduce.py)
before a real one exists. Verdict words: HELD, FALSIFIED, UNTESTED, VOID. A prediction with several cells takes the
worst of them: any FALSIFIED, else any VOID, else any UNTESTED, else HELD.

    python bench/htg/htg_reduce.py <run dir>     # expects captures/ and receipts/ as bench/htg/htg_run.sh writes them

A run directory that holds a staged htg_family.env is one of Amendment 7's families: its module count, placement-B
hash, P4 bar and licence come from htg_family.py's table (beside this file), every receipt must record that family,
and a file the table refuses VOIDs the run. Without the file, the registration's Qwen3-30B-A3B constants below hold.
"""
import importlib.util
import json
import sys
from pathlib import Path

N_MODULES = 48
P3_BAR = 1e-2                    # also the self-pair above which the reference cannot resolve the bar
P4_BAR_BYTES = 58_720_256        # 56 MiB
P5_BAR = 0.01
N_STEPS = 8
PLACEMENT_B_SHA256 = "c2209d1377ac4b9054910e8e7377bd93c2a7eeb5e087a636eb288487f2fcdc9c"   # HTG-PREREG-AMENDMENT-1
ARM_FLAG = {"R": "rows", "T": "tokens"}
ADAPTERS = ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")
ORDER = ("FALSIFIED", "VOID", "UNTESTED", "HELD")


def family_table():
    """htg_family.py beside this file (Amendment 7's table and its parser), loaded only for a run that stages a family."""
    spec = importlib.util.spec_from_file_location("htg_family", Path(__file__).resolve().parent / "htg_family.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def worst(verdicts):
    verdicts = list(verdicts)
    for v in ORDER:
        if v in verdicts:
            return v
    return "VOID"                # no cell at all is a missing measurement


def binding(rec, measured_all=False, n_modules=N_MODULES, placement_b=PLACEMENT_B_SHA256):
    """Reasons this process's receipt VOIDs the run; empty when it binds. A family run passes its own module count
    and placement-B hash (Amendment 7)."""
    why = []
    arm = rec.get("arm")
    if rec.get("flag_at_enable") != ARM_FLAG.get(arm) or rec.get("stats_gather") != [ARM_FLAG.get(arm)]:
        why.append(f"flag {rec.get('flag_at_enable')!r} is not arm {arm}'s")
    if rec.get("enable_count") != n_modules or rec.get("n_layers") != n_modules:
        why.append(f"enable count {rec.get('enable_count')} is not {n_modules}")
    counters = rec.get("counters") or []
    if len(counters) != n_modules:
        why.append(f"{len(counters)} counter rows, not {n_modules}")
    for i, (calls, tok) in enumerate(counters):
        if arm == "T" and calls != tok:
            why.append(f"module {i}: {tok} composed-index calls of {calls}")
            break
        if arm == "R" and tok != 0:
            why.append(f"module {i}: arm R took the composed index {tok} times")
            break
    called = range(len(counters)) if measured_all else rec.get("measured_layers", [])
    for i in called:
        if i >= len(counters) or counters[i][0] == 0:
            why.append(f"module {i} was never called")
            break
    if rec.get("stage") == "standalone" and rec.get("captures_ok") is not True:
        why.append("a captured file's hash did not match")
    if rec.get("placement") == "B" and rec.get("manifest_sha256") != placement_b:
        why.append("placement B is not the amended manifest")
    return why


def fixture_tokens(standalone, steps):
    """The one fixture every receipt records, as tokens per batch; None when they disagree or one is missing."""
    seen = {json.dumps(r.get("fixture"), sort_keys=True) for r in list(standalone.values()) + list(steps.values())}
    if len(seen) != 1:
        return None
    fx = json.loads(seen.pop()) or {}
    try:
        return int(fx["batch"]) * int(fx["seq"])
    except (KeyError, TypeError, ValueError):
        return None


def _family_of(family_text):
    """(name, table row, table module, why) for a run's staged htg_family.env text; (None, None, None, None) without one.
    ``why`` names a file the table refuses."""
    if family_text is None:
        return None, None, None, None
    fam = family_table()
    try:
        name = fam.parse(family_text)
    except ValueError as exc:
        return None, None, fam, f"the staged htg_family.env is refused: {exc}"
    return name, fam.FAMILIES[name], fam, None


def reduce_run(standalone, steps, family_text=None):
    """standalone: {(placement, arm): receipt}; steps: {(arm, draw): receipt}; family_text: the run's staged
    htg_family.env, None when it has none. Returns the verdict document.

    A binding failure VOIDs the measurements of the process it is in (Amendment 1): a standalone process's failure VOIDs
    its placement's cells, an M4 process's failure VOIDs P5. A cell whose own processes bind keeps its verdict. A family
    the table refuses, or a receipt whose family block is not the table's for the staged family, VOIDs every prediction
    (Amendment 7)."""
    family, row, fam, refused = _family_of(family_text)
    n_modules = row["layers"] if row else N_MODULES
    placement_b = row["placement_b_sha256"] if row else PLACEMENT_B_SHA256
    void = {"A": [], "B": [], "M4": []}
    for (pl, arm), rec in sorted(standalone.items()):
        void[pl] += [f"standalone {pl} {arm}: {w}" for w in binding(rec, n_modules=n_modules, placement_b=placement_b)]
    for (arm, draw), rec in sorted(steps.items()):
        void["M4"] += [f"step {arm} {draw}: {w}"
                       for w in binding(rec, measured_all=True, n_modules=n_modules, placement_b=placement_b)]
    cells = {"P1": {}, "P2": {}, "P3": {}, "P4": {}, "P5": {}}
    tokens = fixture_tokens(standalone, steps)
    if tokens is None:
        for key in void:
            void[key].append("the receipts do not record one fixture")
    # Amendment 7: the family every receipt records is the staged one, as the table has it (no block: Qwen3-30B-A3B),
    # and so is the number of layers it loaded. A receipt that disagrees VOIDs what its own process measured, as
    # Amendment 1 reads "run" for every binding check, so a FALSIFIED forward elsewhere stays visible. A staged file the
    # table refuses leaves no family to read any receipt against: every prediction is VOID.
    if refused:
        for key in void:
            void[key].append(refused)
    else:
        want = fam.expected_block(family) if family else None
        staged = f"the staged family {family}" if family else "no staged family (Qwen3-30B-A3B)"
        named = [(pl, f"standalone {pl} {arm}", rec) for (pl, arm), rec in sorted(standalone.items())]
        named += [("M4", f"step {arm} {draw}", rec) for (arm, draw), rec in sorted(steps.items())]
        for key, who, rec in named:
            if rec.get("family") != want or (row and rec.get("n_layers") != row["layers"]):
                void[key].append(f"{who}: its family does not record {staged}")

    for pl in ("A", "B"):
        r, t = standalone.get((pl, "R")), standalone.get((pl, "T"))
        if r is None or t is None:
            void[pl].append(f"standalone {pl}: a receipt is missing")
            for p in ("P1", "P2", "P3") + (("P4",) if pl == "A" else ()):
                cells[p][f"{pl}/missing"] = "VOID"
            continue
        if r["manifest_sha256"] != t["manifest_sha256"]:
            void[pl].append(f"standalone {pl}: the arms ran different manifests")
        if r["scale"].get("scale") != t["scale"].get("scale"):
            void[pl].append(f"standalone {pl}: the arms used different B scales")
        if r.get("versions") != t.get("versions"):
            void[pl].append(f"standalone {pl}: the arms ran different versions")
        for la in sorted(r["cells"]):
            cr, ct = r["cells"][la], t["cells"].get(la)
            if ct is None:
                void[pl].append(f"standalone {pl} L{la}: arm T has no cell")
                continue
            if any(cr[k] != ct[k] for k in ("bus_rows", "b_base_sha256", "a_sha256")):
                void[pl].append(f"standalone {pl} L{la}: the arms saw different bus rows or adapters")
            if pl == "B" and not all(cr["bus_rows"].get(b, 0) > 0 for b in ("hot", "cold", "dram")):
                void[pl].append(f"standalone B L{la}: a bus has no rows")
            if row and tokens and sum(cr["bus_rows"].values()) != tokens * row["top_k"]:
                void[pl].append(f"standalone {pl} L{la}: {sum(cr['bus_rows'].values())} rows, not "
                                f"{tokens} tokens x top-{row['top_k']}")
            # P1: forward bytes, per grad mode
            for mode in ("grad", "no_grad"):
                if cr["m1"][0][mode] != cr["m1"][1][mode]:
                    v = "VOID"
                else:
                    v = "HELD" if ct["m1"][0][mode] == cr["m1"][0][mode] else "FALSIFIED"
                cells["P1"][f"{pl}/L{la}/{mode}"] = v
            # P2: adapter-gradient bytes, per adapter tensor
            for i, name in enumerate(ADAPTERS):
                ref = [e[i] for e in cr["m2_adapter_sha256"]]
                if len(set(ref)) != 1:
                    v = "UNTESTED"
                else:
                    v = "HELD" if ct["m2_adapter_sha256"][0][i] == ref[0] else "FALSIFIED"
                cells["P2"][f"{pl}/L{la}/{name}"] = v
            # P3: the input-gradient ratio
            if not r["scale"]["reached"]:
                v = "VOID"
            elif cr["m2_self_pair"] > P3_BAR:
                v = "UNTESTED"
            else:
                v = "HELD" if ct["m2_ratio"] <= P3_BAR else "FALSIFIED"
            cells["P3"][f"{pl}/L{la}"] = v
        # P4: placement A, layer 0
        if pl == "A" and "0" in r["cells"] and "0" in t["cells"]:
            fall = r["cells"]["0"]["m3_grad_bytes"]["median"] - t["cells"]["0"]["m3_grad_bytes"]["median"]
            # the bar scales with the copy it measures (Amendment 5): 56 MiB at 1,024 tokens; a family's own copy
            # is t x k x H fp32 values (Amendment 7)
            bar = (fam.p4_bar(tokens or 1024, row["top_k"], row["hidden"]) if row
                   else P4_BAR_BYTES * (tokens or 1024) // 1024)
            cells["P4"]["A/L0"] = "HELD" if fall >= bar else "FALSIFIED"
        if void[pl]:                       # this placement's processes did not bind: its cells are VOID
            for p in cells:
                for key in cells[p]:
                    if key.startswith(pl + "/"):
                        cells[p][key] = "VOID"

    # P5: the loss of M4
    draws = {arm: [steps[k]["losses"] for k in sorted(steps) if k[0] == arm] for arm in ("R", "T")}
    if not (len(draws["R"]) == 2 and len(draws["T"]) == 2 and all(len(x) == N_STEPS for x in draws["R"] + draws["T"])):
        void["M4"].append(f"M4: not two draws per arm of {N_STEPS} losses each")
    if len({json.dumps(steps[k].get("versions"), sort_keys=True) for k in steps}) > 1:
        void["M4"].append("M4: the draws ran different versions")
    if void["M4"]:
        cells["P5"]["A"] = "VOID"
    elif any(abs(draws["R"][0][s] - draws["R"][1][s]) > P5_BAR for s in range(N_STEPS)):
        cells["P5"]["A"] = "UNTESTED"
    else:
        ok = all(abs(tl[s] - rl[s]) <= P5_BAR for tl in draws["T"] for rl in draws["R"] for s in range(N_STEPS))
        cells["P5"]["A"] = "HELD" if ok else "FALSIFIED"

    verdicts = {p: worst(c.values()) for p, c in cells.items()}
    vs = list(verdicts.values())
    if verdicts["P1"] == "FALSIFIED":
        licence = "the change is withdrawn"
    elif family is not None:           # Amendment 7's licence, per family and token count
        where = f"{row['model']} at {tokens or 'an unrecorded number of'} tokens"
        if "FALSIFIED" in vs:
            licence = (f"the result is published at full volume; the default flip's scope must name {where} and the "
                       "prediction")
        elif all(v == "HELD" for v in vs):
            licence = f"the default flip may say the reading holds on {where}"
        else:
            licence = f"nothing is licensed for {where}; one re-ask may be registered by amendment"
    elif "FALSIFIED" in vs:
        licence = "the flag stays opt-in at rows; the result is published at full volume"
    elif all(v == "HELD" for v in vs):
        licence = "tokens may be proposed as the default in a separate pull request that cites the receipt"
    else:
        licence = "nothing is licensed; the flag stays opt-in at rows; one re-ask may be registered by amendment"
    doc = {"schema": "htg-verdict/1", "run_void": void["A"] + void["B"] + void["M4"], "verdicts": verdicts,
           "cells": cells, "licence": licence}
    if family_text is not None:
        doc["family"] = family
    return doc


def load_run(run_dir):
    run_dir = Path(run_dir)
    standalone, steps = {}, {}
    for path in sorted((run_dir / "receipts").glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("stage") == "standalone":
            standalone[(rec["placement"], rec["arm"])] = rec
        elif rec.get("stage") == "step":
            steps[(rec["arm"], rec["draw"])] = rec
    return standalone, steps


def staged_family_text(run_dir):
    """The run's staged htg_family.env as text, byte for byte (tc1_drive copies the box's directory back whole), or
    None. Bytes that are not UTF-8, which the box script's reader refuses, read as a line the parser refuses."""
    path = Path(run_dir) / "htg_family.env"
    if not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return "<htg_family.env is not UTF-8>\n"


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    doc = reduce_run(*load_run(argv[1]), family_text=staged_family_text(argv[1]))
    (Path(argv[1]) / "htg_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("HTG_VERDICT " + json.dumps({"verdicts": doc["verdicts"], "licence": doc["licence"], "void": doc["run_void"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

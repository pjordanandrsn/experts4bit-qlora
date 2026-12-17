# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's reducer (bench/mnull/MNULL-PREREG.md): twelve step receipts -> the gates G1 to G4, P1 to P3, the licence.

Pure JSON in, JSON out: the standard library only, plus FRL's reducer (``bench/frl/frl_reduce.py``, staged beside this
file on the box), whose ``step_binding`` every process must pass. Self-tested on synthetic receipts
(tests/test_mnull_reduce.py) before a real one exists. Verdict words: HELD, FALSIFIED, UNTESTED, VOID; P3 is REPORTED or
VOID.

    python bench/mnull/mnull_reduce.py <run dir>     # its receipts/ -> <run dir>/mnull_verdict.json

The receipts are ``receipts/step_<A|B|N>_<seed>_<draw>.json``: for each seed in 1689, 2711 and 3733 the arms A, B and N
(draw 1), then seed 1689's three again (draw 2). ``g_X(s)`` is the largest absolute gap over the 8 steps between arm X's
and arm A's losses at seed ``s``, first draws; ``G_X`` its median over the seeds. The bars written as decimals (0.01,
0.03) are compared as FRL's reducer compares them, in floats; the factors (P1's 1/3 and 1/4, G4's) exactly, in rationals.
"""
import importlib.util
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# the registration's constants
# --------------------------------------------------------------------------- #

SEEDS = (1689, 2711, 3733)
REPEAT_SEED = 1689
ARMS = ("A", "B", "N")
HTG_ARM = {"A": "R", "B": "T", "N": "R"}            # FRL's step binding: arm R's rules for A and N, arm T's for B
FIRST = 1                                           # the gaps read each arm's first draw
PROCS = [(arm, s, 1) for s in SEEDS for arm in ARMS] + [(arm, REPEAT_SEED, 2) for arm in ARMS]
N_STEPS, N_LAYERS, N_ADAPTERS = 8, 32, 128
FAMILY = "mixtral"

REPEAT_BAR = 0.01                                    # an arm repeats its first draw within 0.01 at every step (FRL's rule)
P1_GATE = 0.03                                       # P1 is tested when G_B >= 0.03 (FRL's P5 gate)
P1_HELD = Fraction(1, 3)                             # HELD if G_N >= G_B / 3
P1_FALSIFIED = Fraction(1, 4)                        # FALSIFIED if G_N < G_B / 4; between the two, UNTESTED
P2_BAR = 0.01                                        # HELD if G_N > 0.01 (HTG's P5 bar)
G4_LOW, G4_HIGH, G4_BN_FLOOR = Fraction(1, 3), Fraction(3), Fraction(1, 4)

# arm N's records (mnull_null.py)
SHIPPED_SHA256 = "4f0820b4f8c6981e921f56b683b153ece04abad39db920a6506f5b627e7eaf54"
PATCHED_SHA256 = "c25c028867bf789393e6939f00f85ba8fdeb5c70ae5dd1ab0222ad3823e20b50"
COLUMNS = ["elements", "diff_A_N", "diff_A_B", "diff_B_N", "sq_A_N", "sq_A_B", "sq_B_N", "sq_A", "sq_p", "sq_d"]
OPTIMIZER_STEPS = 9                                  # the warm step and the eight measured ones
SHADOW_ROWS = N_LAYERS * OPTIMIZER_STEPS             # one backward call per MoE layer per optimizer step: 288
ZERO_ROWS = 2 * N_LAYERS                             # rows 0-63: the warm step and step 1, where every B is zero
G4_ROWS = (2 * N_LAYERS, 9 * N_LAYERS)               # rows 64-287: steps 2 to 8, pooled
ELEMENTS = 8 * 128 * 4096                            # [t, K] = 1,024 tokens x Mixtral's hidden 4,096
FORWARD_GRAD_EXPECTED = 2 * SHADOW_ROWS              # non-reentrant checkpointing: forward and recompute (reported)

# G1: FRL's frl-step-mixtral-l40s-1 first-draw losses (bench/frl/receipts/.../receipts/step_{R,T}_b_<seed>_1.json at
# a807294c; their sha256 are in MNULL-PREREG.md). Arm A must equal FRL's arm R; arm B's equality with FRL's arm T is
# reported.
FRL_R = {
    1689: [12.085935592651367, 11.095183372497559, 10.438491821289062, 9.808313369750977, 9.089531898498535,
           8.320274353027344, 7.104947566986084, 5.738276481628418],
    2711: [12.117881774902344, 11.103350639343262, 10.448698043823242, 9.793638229370117, 8.999967575073242,
           8.222233772277832, 6.8693318367004395, 5.474689960479736],
    3733: [12.188213348388672, 11.113960266113281, 10.477416038513184, 9.874112129211426, 9.11030387878418,
           8.059118270874023, 7.031219005584717, 5.323703765869141],
}
FRL_DIGEST = "a4bdfd98656444bed1702ae263cdd61e5ba605374d65b499faf7c921963181a7"   # MNULL-PREREG.md: both tables, canonical
FRL_T = {
    1689: [12.085935592651367, 11.095183372497559, 10.437108039855957, 9.811763763427734, 9.125615119934082,
           8.338716506958008, 7.139449596405029, 5.735391139984131],
    2711: [12.117881774902344, 11.103350639343262, 10.44772720336914, 9.796367645263672, 8.989540100097656,
           8.323381423950195, 6.926125526428223, 5.535055160522461],
    3733: [12.188213348388672, 11.113960266113281, 10.471758842468262, 9.872207641601562, 9.11397933959961,
           8.056386947631836, 7.023368835449219, 5.405604839324951],
}

LICENCE = {
    "P1 HELD": "On Mixtral-8x7B and {card}, over 8 steps on random token ids, a valid rounding change of the gather "
               "order's kind and size, made without the token gather, moves the losses at least a third as far from "
               "expert gather's as the token gather does (about one reading in four would still say this if the token "
               "gather's gaps were truly five times the null's).",
    "P1 HELD G1": "With G1 passing, the gather-order gap HTG and FRL read on Mixtral is no more than three times what "
                  "such a change makes. #2205's Mixtral note may say that the 8-step losses under tokens part from "
                  "those under rows by no more than three times what a different valid rounding of the same gradient "
                  "does, citing G_B and G_N, and that the gap is therefore no evidence of a token-gather defect.",
    "P1 FALSIFIED": "The token gather moves Mixtral's losses more than four times as far as a valid rounding change of "
                    "its own kind and size does, on {card}, over 8 steps: the gather-order gap is not explained by a "
                    "rounding change of that kind alone (about one reading in twenty would say this when the two are "
                    "truly the same size). #2205's Mixtral note may not call the gap rounding sensitivity; it must say "
                    "the token gather's losses part from the expert gather's more than a same-size rounding change "
                    "does, cause not established. Not licensed: a defect claim or any mechanism; other families or "
                    "cards.",
    "P1 not": "Not licensed by P1: that the token gather is correct; that the two gaps are equal; other families, "
              "cards, fixtures or longer training; training quality; any rounding change at another site.",
    "P2 HELD": "On Mixtral-8x7B and {card}, two valid roundings of the same backward sum part in 8-step loss by more "
               "than HTG's 0.01, so a loss gap above that bar on Mixtral cannot by itself tell the token gather from a "
               "valid rounding change. #2205's note may say HTG's 0.01 bar is below Mixtral's own sensitivity to a "
               "valid rounding change of that kind. Not licensed: a new bar for any family; anything about the "
               "families where P5 held.",
    "P2 FALSIFIED": "A valid rounding change of that kind keeps Mixtral within HTG's 0.01 over 8 steps on {card}. Not "
                    "licensed: a new bar for any family; anything about the families where P5 held.",
    "G1 failed": "G1 failed: this box does not compute FRL's arm R, so its verdicts are this box's reading only; G_B is "
                 "a new measurement, and no licence here may say it explains HTG's or FRL's numbers. #2205's note may "
                 "say what a verdict licenses of this lane's reading only.",
    "VOID": "Nothing is licensed by an UNTESTED or VOID verdict. One re-ask may be registered by amendment, naming the "
            "cause.",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _table(name, *subs):
    """``name``.py beside this file (the box), else under each of ``subs`` relative to it (the tree)."""
    for sub in ("",) + subs:
        path = (HERE / sub / f"{name}.py").resolve()
        if path.is_file():
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"{name}.py is not beside {HERE}")


def frl_reduce():
    return _table("frl_reduce", "../frl")


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def gap(a, b):
    """The largest absolute difference over the steps."""
    return max(abs(x - y) for x, y in zip(a, b))


def load(run_dir):
    """{(arm, seed, draw): receipt} from <run dir>/receipts/step_<A|B|N>_<seed>_<draw>.json."""
    procs = {}
    for path in sorted((Path(run_dir) / "receipts").glob("step_*.json")):
        m = re.fullmatch(r"step_([ABN])_(\d+)_([12])\.json", path.name)
        if m:
            procs[(m.group(1), int(m.group(2)), int(m.group(3)))] = json.loads(path.read_text())
    return procs


def family_text(run_dir):
    path = Path(run_dir) / "htg_family.env"
    if not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return "<htg_family.env is not UTF-8>\n"


def _hex64(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


# --------------------------------------------------------------------------- #
# binding: each reason VOIDs what its own process measured
# --------------------------------------------------------------------------- #

def mnull_binding(rec, key):
    """MNULL's own checks of one receipt (FRL's step binding runs beside them)."""
    arm, _seed, _draw = key
    frl = rec.get("frl") or {}
    mn = frl.get("mnull")
    if not isinstance(mn, dict):
        return ["no mnull block"]
    why = []
    if mn.get("arm") != arm or mn.get("MNULL_ARM") != arm:
        why.append(f"the mnull block names arm {mn.get('arm')!r} (MNULL_ARM={mn.get('MNULL_ARM')!r}), not {arm}")
    null = mn.get("null") or {}
    if arm in ("A", "B"):
        if null.get("installed") is not False or null.get("installed_sha256") != SHIPPED_SHA256:
            why.append("arm N is installed, or the installed _train_forward is not the registered source")
    else:
        why += _null_binding(rec, null)
    hashes = mn.get("step_hashes") or {}
    if hashes.get("optimizer_steps") != OPTIMIZER_STEPS:
        why.append(f"the post-hook saw {hashes.get('optimizer_steps')} optimizer steps, not {OPTIMIZER_STEPS}")
    for step in ("1", "2"):
        rec_s = (hashes.get("steps") or {}).get(step) or {}
        for kind in ("grad", "param"):
            rows = rec_s.get(kind)
            if not isinstance(rows, list) or len(rows) != N_ADAPTERS or not all(
                    isinstance(r, list) and len(r) == 2 and _hex64(r[1]) for r in rows):
                why.append(f"no sha256 for every adapter's {kind} after measured step {step}")
    return why


def _null_binding(rec, null):
    why = []
    if not (null.get("installed") is True and null.get("installed_sha256") == SHIPPED_SHA256
            and null.get("patched_sha256") == PATCHED_SHA256 and null.get("train_forward_is_patched") is True
            and null.get("namespace_same") is True):
        why.append("arm N is not the registered patch of the registered source, in force at the receipt")
    counters = rec.get("counters") or []
    calls = sum(c[0] for c in counters if isinstance(c, list) and c and isinstance(c[0], int))
    fwd = null.get("forward_calls") or {}
    if not isinstance(fwd.get("grad"), int) or not isinstance(fwd.get("no_grad"), int) or \
            fwd["grad"] + fwd["no_grad"] != calls or calls == 0:
        why.append(f"arm N's forward calls {fwd} are not the modules' {calls} train_forward calls")
    if null.get("backward_calls") != SHADOW_ROWS or null.get("shadow_skipped") != 0:
        why.append(f"arm N's backward ran {null.get('backward_calls')} times ({null.get('shadow_skipped')} skipped), "
                   f"not {SHADOW_ROWS}")
    rows = null.get("shadow")
    if null.get("columns") != COLUMNS or not isinstance(rows, list) or len(rows) != SHADOW_ROWS or not all(
            isinstance(r, list) and len(r) == len(COLUMNS) and all(isinstance(v, (int, float)) and math.isfinite(v)
                                                                   for v in r) and r[0] == ELEMENTS for r in rows):
        why.append(f"not {SHADOW_ROWS} finite shadow rows of {ELEMENTS} elements each")
    return why


def _kit(rec):
    return ((rec.get("frl") or {}).get("mnull") or {}).get("kit")


def bind_all(procs, family_txt):
    """(binds {key: [reasons]}, run_void [str], block) for the twelve registered processes."""
    fr = frl_reduce()
    fam = fr._table("htg_family", "steps")
    run_void = []
    family = None
    if family_txt is None:
        run_void.append("MNULL's step stage reads Mixtral-8x7B: the run stages no htg_family.env")
    else:
        try:
            family = fam.parse(family_txt)
        except ValueError as exc:
            run_void.append(f"the staged htg_family.env is refused: {exc}")
        if family not in (None, FAMILY):
            run_void.append(f"MNULL's step stage reads Mixtral-8x7B: the run stages {family}")
    block = fam.expected_block(FAMILY)
    binds = {}
    for key in PROCS:
        rec = procs.get(key)
        if rec is None:
            binds[key] = ["the receipt is missing"]
            continue
        arm, seed, draw = key
        binds[key] = fr.step_binding(rec, (HTG_ARM[arm], "b", seed, draw), block, N_LAYERS) + mnull_binding(rec, key)
    first = procs.get(PROCS[0])
    for key, rec in procs.items():
        if key in binds and first is not None and rec.get("versions") != first.get("versions"):
            binds[key].append("its versions block is not the box's")
        if key in binds and first is not None and _kit(rec) != _kit(first):
            binds[key].append("the kit files it ran are not the box's")
    for s in SEEDS:                       # FRL's seed check: one set of adapters and one set of token ids per seed
        keys = [k for k in PROCS if k[1] == s and procs.get(k) is not None]
        hashes = {json.dumps((procs[k].get("frl") or {}).get("adapter_sha256")) for k in keys}
        tokens = {(procs[k].get("frl") or {}).get("token_ids_sha256") for k in keys}
        if len(hashes) > 1 or len(tokens) > 1:
            for k in keys:
                binds[k].append(f"seed {s}'s processes re-initialised different adapters or read different ids")
    if family != FAMILY:
        for k in PROCS:
            binds[k].append("the run's family is not mixtral")
    return binds, run_void, block


# --------------------------------------------------------------------------- #
# the gates
# --------------------------------------------------------------------------- #

def g1(loss, frl_r, frl_t):
    """Arm A's first-draw losses against FRL's arm R, exactly; arm B's against FRL's arm T, reported."""
    per = {str(s): loss.get(("A", s, 1)) == frl_r[s] for s in SEEDS}
    b = {str(s): loss.get(("B", s, 1)) == frl_t[s] for s in SEEDS}
    return all(per.values()), {"A_equals_frl_R": per, "B_equals_frl_T": b}


def g2(loss):
    out = {}
    for arm in ARMS:
        k1, k2 = (arm, REPEAT_SEED, 1), (arm, REPEAT_SEED, 2)
        out[arm] = {"gap": gap(loss[k1], loss[k2]), "repeats": all(
            abs(x - y) <= REPEAT_BAR for x, y in zip(loss[k1], loss[k2]))}
    return all(v["repeats"] for v in out.values()), out


def g3(procs, loss):
    """B's and N's losses at steps 1 and 2 equal A's; their adapter gradients after step 1 are A's bytes."""
    out = {}
    for s in SEEDS:
        a = procs[("A", s, 1)]
        a_grad = a["frl"]["mnull"]["step_hashes"]["steps"]["1"]["grad"]
        for arm in ("B", "N"):
            rec = procs[(arm, s, 1)]
            out[f"{arm}_{s}"] = {
                "losses_steps_1_2": loss[(arm, s, 1)][:2] == loss[("A", s, 1)][:2],
                "grads_step_1": rec["frl"]["mnull"]["step_hashes"]["steps"]["1"]["grad"] == a_grad}
    return all(v["losses_steps_1_2"] and v["grads_step_1"] for v in out.values()), out


def g4(procs):
    """From arm N's first draws: zero counts at rows 0-63; over rows 64-287, pooled, the size and B-N bounds."""
    zero, n = True, {"diff_A_N": 0, "diff_A_B": 0, "diff_B_N": 0}
    ci = {c: COLUMNS.index(c) for c in n}
    for s in SEEDS:
        rows = procs[("N", s, 1)]["frl"]["mnull"]["null"]["shadow"]
        for r in rows[:ZERO_ROWS]:
            zero = zero and all(r[ci[c]] == 0 for c in n)
        for r in rows[G4_ROWS[0]:G4_ROWS[1]]:
            for c in n:
                n[c] += int(r[ci[c]])
    out = {"zero_rows_0_63": zero, "counts_rows_64_287": n}
    ok = zero and n["diff_A_B"] > 0
    if n["diff_A_B"] > 0:
        r_an, r_bn = Fraction(n["diff_A_N"], n["diff_A_B"]), Fraction(n["diff_B_N"], n["diff_A_B"])
        out.update(AN_over_AB=float(r_an), BN_over_AB=float(r_bn))
        ok = ok and G4_LOW <= r_an <= G4_HIGH and r_bn >= G4_BN_FLOOR
    return ok, out


# --------------------------------------------------------------------------- #
# reported
# --------------------------------------------------------------------------- #

def _set_diffs(a_hex, b_hex, k=2):
    n = 0
    for ha, hb in zip(a_hex, b_hex):
        ba, bb = bytes.fromhex(ha), bytes.fromhex(hb)
        n += sum(ba[i:i + k] != bb[i:i + k] for i in range(0, len(ba), k))
    return n


def _shadow_report(procs):
    out = {}
    for s in SEEDS:
        rows = procs[("N", s, 1)]["frl"]["mnull"]["null"]["shadow"]
        per_step = []
        for step in range(OPTIMIZER_STEPS):
            chunk = rows[step * N_LAYERS:(step + 1) * N_LAYERS]
            tot = [sum(r[i] for r in chunk) for i in range(len(COLUMNS))]
            c = dict(zip(COLUMNS, tot))
            per_step.append({
                "step": step, "share_A_N": c["diff_A_N"] / c["elements"], "share_A_B": c["diff_A_B"] / c["elements"],
                "share_B_N": c["diff_B_N"] / c["elements"],
                "rel_l2_A_N": math.sqrt(c["sq_A_N"] / c["sq_A"]) if c["sq_A"] else None,
                "rel_l2_A_B": math.sqrt(c["sq_A_B"] / c["sq_A"]) if c["sq_A"] else None,
                "rms_d_over_p": math.sqrt(c["sq_d"] / c["sq_p"]) if c["sq_p"] else None})
        out[str(s)] = {"per_step": per_step,
                       "per_layer_step_2": [[r[COLUMNS.index("diff_A_N")], r[COLUMNS.index("diff_A_B")],
                                             r[COLUMNS.index("diff_B_N")]] for r in rows[2 * N_LAYERS:3 * N_LAYERS]]}
    return out


def _hash_report(procs):
    out = {}
    for s in SEEDS:
        a = procs[("A", s, 1)]["frl"]["mnull"]["step_hashes"]["steps"]
        for arm in ("B", "N"):
            o = procs[(arm, s, 1)]["frl"]["mnull"]["step_hashes"]["steps"]
            for step in ("1", "2"):
                for kind in ("grad", "param"):
                    same = [x == y for x, y in zip(a[step][kind], o[step][kind])]
                    out[f"{arm}_{s}_step{step}_{kind}_equal_to_A"] = f"{sum(same)} of {len(same)}"
    return out


def _gpu_of(procs):
    names = sorted({rec.get("gpu") for rec in procs.values() if isinstance(rec.get("gpu"), str)})
    return names[0] if len(names) == 1 else None


def descent(loss, g, g_nb):
    """Amendment 1: D(s), arm A's first-draw loss at step 1 minus its loss at step 8, and each gap over it. No bar."""
    d = {s: loss[("A", s, FIRST)][0] - loss[("A", s, FIRST)][-1] for s in SEEDS}
    ratio = {"B": {s: g["B"][s] / d[s] for s in SEEDS}, "N": {s: g["N"][s] / d[s] for s in SEEDS},
             "NB": {s: g_nb[s] / d[s] for s in SEEDS}} if all(d.values()) else None
    out = {"D": {str(s): v for s, v in d.items()}, "median_D": median(d.values())}
    if ratio is not None:
        for x, r in ratio.items():
            out[f"g_{x}_over_D"] = {str(s): v for s, v in r.items()}
            out[f"median_g_{x}_over_D"] = median(r.values())
    return out


# --------------------------------------------------------------------------- #
# the verdicts
# --------------------------------------------------------------------------- #

def p1_verdict(void, tested, G_B, G_N):
    """VOID first, then UNTESTED, then the band: (verdict, why or None)."""
    if void:
        return "VOID", None
    if not tested:
        return "UNTESTED", None
    if Fraction(G_N) >= P1_HELD * Fraction(G_B):
        return "HELD", None
    if Fraction(G_N) < P1_FALSIFIED * Fraction(G_B):
        return "FALSIFIED", None
    return "UNTESTED", "G_N lies between G_B / 4 and G_B / 3: three seeds cannot decide it"


def p2_verdict(void, tested, G_N):
    if void:
        return "VOID"
    if not tested:
        return "UNTESTED"
    return "HELD" if G_N > P2_BAR else "FALSIFIED"


# --------------------------------------------------------------------------- #
# the box
# --------------------------------------------------------------------------- #

def reduce(procs, family_txt, frl_r=None, frl_t=None):
    frl_r = FRL_R if frl_r is None else frl_r
    frl_t = FRL_T if frl_t is None else frl_t
    doc = {"schema": "mnull-verdict/1", "verdicts": {}, "gates": {}, "numbers": {}, "run_void": [], "licence": [],
           "binds": {}}
    binds, run_void, _block = bind_all(procs, family_txt)
    doc["run_void"] = run_void + [f"step {a} seed {s} draw {d}: {w}" for (a, s, d) in PROCS for w in binds[(a, s, d)]]
    doc["binds"] = {f"{a}_{s}_{d}": not binds[(a, s, d)] for (a, s, d) in PROCS}
    doc["gpu"] = _gpu_of(procs)
    card = doc["gpu"] or "this box's card"
    if any(binds.values()):
        doc["verdicts"] = {"P1": p1_verdict(True, False, None, None)[0], "P2": p2_verdict(True, False, None),
                           "P3": "VOID"}
        doc["licence"] = [LICENCE["VOID"]]
        return doc
    loss = {k: procs[k]["losses"] for k in PROCS}
    gates = {}
    for name, (ok, detail) in (("G1", g1(loss, frl_r, frl_t)), ("G2", g2(loss)), ("G3", g3(procs, loss)),
                               ("G4", g4(procs))):
        gates[name] = {"passes": ok, "detail": detail}
    doc["gates"] = gates
    g = {x: {s: gap(loss[(x, s, FIRST)], loss[("A", s, FIRST)]) for s in SEEDS} for x in ("B", "N")}
    g_nb = {s: gap(loss[("N", s, FIRST)], loss[("B", s, FIRST)]) for s in SEEDS}
    G_B, G_N = median(g["B"].values()), median(g["N"].values())
    gated = gates["G2"]["passes"] and gates["G3"]["passes"] and gates["G4"]["passes"]
    p1n = {"g_B": {str(s): v for s, v in g["B"].items()}, "g_N": {str(s): v for s, v in g["N"].items()},
           "G_B": G_B, "G_N": G_N, "tested": bool(gated and G_B >= P1_GATE)}
    p1, why = p1_verdict(False, p1n["tested"], G_B, G_N)
    if why:
        p1n["why"] = why
    p2 = p2_verdict(False, gated, G_N)
    p3 = {"losses": {f"{a}_{s}_{d}": loss[(a, s, d)] for (a, s, d) in PROCS},
          "gaps_per_step": {f"{x}-{y}_{s}": [abs(p - q) for p, q in zip(loss[(x, s, 1)], loss[(y, s, 1)])]
                            for s in SEEDS for x, y in (("B", "A"), ("N", "A"), ("N", "B"))},
          "kit_sha256": _kit(procs[PROCS[0]]),
          "descent": descent(loss, g, g_nb),
          "g_NB": {str(s): v for s, v in g_nb.items()}, "G_NB": median(g_nb.values()),
          "route_diffs_vs_A": {f"{x}_{s}": [_set_diffs(procs[(x, s, 1)]["frl"]["top_k_sets"][i],
                                                       procs[("A", s, 1)]["frl"]["top_k_sets"][i])
                                            for i in range(N_STEPS)] for s in SEEDS for x in ("B", "N")},
          "shadow": _shadow_report(procs), "step_hashes": _hash_report(procs),
          "null_forward_calls": {str(s): procs[("N", s, 1)]["frl"]["mnull"]["null"]["forward_calls"] for s in SEEDS},
          "null_forward_grad_expected": FORWARD_GRAD_EXPECTED}
    doc["verdicts"] = {"P1": p1, "P2": p2, "P3": "REPORTED"}
    doc["numbers"] = {"P1": p1n, "P2": {"G_N": G_N, "bar": 0.01}, "P3": p3}
    g1_ok = gates["G1"]["passes"]
    if p1 == "HELD":
        doc["licence"].append(LICENCE["P1 HELD"].format(card=card))
        doc["licence"].append(LICENCE["P1 HELD G1"] if g1_ok else LICENCE["G1 failed"])
        doc["licence"].append(LICENCE["P1 not"])
    elif p1 == "FALSIFIED":
        doc["licence"].append(LICENCE["P1 FALSIFIED"].format(card=card))
    if p2 in ("HELD", "FALSIFIED"):
        doc["licence"].append(LICENCE[f"P2 {p2}"].format(card=card))
    if not g1_ok and (p1 == "FALSIFIED" or p2 in ("HELD", "FALSIFIED")) and LICENCE["G1 failed"] not in doc["licence"]:
        doc["licence"].append(LICENCE["G1 failed"])
    if "UNTESTED" in (p1, p2):
        doc["licence"].append(LICENCE["VOID"])
    return doc


def reduce_box(run_dir, **kw):
    return reduce(load(run_dir), family_text(run_dir), **kw)


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    doc = reduce_box(argv[1])
    (Path(argv[1]) / "mnull_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("MNULL_VERDICT " + json.dumps({"verdicts": doc["verdicts"],
                                         "gates": {k: v["passes"] for k, v in doc["gates"].items()},
                                         "void": doc["run_void"][:6]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

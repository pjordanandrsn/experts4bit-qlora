# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's reducer (bench/lin/LIN-PREREG.md, "The rule", as Amendments 1 to 3 amend it): the boxes' receipts -> the
verdict.

    python lin_reduce.py --lane-head <sha> --lane-tree <tree id> --out lin_verdict.json <box dir> [<box dir> ...]
    python lin_reduce.py --self-test

Each box directory holds its ``launch.json`` (written by lin_run.sh's tripwire: the lane head, its package tree, the
installed files' sha256, whether the lane head held current ``main`` at launch, the seed and the ranks the box ran) and
``receipts/lin_s<seed>_r<rank>_<draw>.json`` (lin_measure.py). A box runs this over its own directory, so its verdict is
one box's; the reading is this run over every box's directory (three boxes, six when each seed splits into ranks
{2, 4} and {8, 16}, or twelve with one rank per box; Amendment 2, section 2). The pre-flight's receipt (``lin_pre_...``, ``lin-preflight/2``) is never read for a prediction: its
name is not a run's, and under a run's name it is VOID. Standard library only. The verdict is JSON with sorted keys and
floats in Python's shortest round-trip form (non-finite ones as strings), written byte for byte the same from the same
receipts.

Runs:

* **VOID**: its receipt is missing (or is not that arm's: another arm, another configuration, a rehearsal's, a
  pre-flight's, a partial one); its box has no launch record, or did not run that rank; the installed package tree is
  not the lane head's (the receipt's VCS commit, its package tree and its installed files' sha256 against
  ``--lane-head``, ``--lane-tree`` and the box's launch record); the lane head was not current ``main`` merged with this
  branch at launch (the launch record's ``main_merged``); its model revision is not the registration's; its training or
  held-out data digests differ from its box's first process (Amendment 1, section 2); its path block is not
  Amendment 3's fused expert path (section 7: ``fast_train`` true, every ``ExpertsLoRA`` module patched with the dgrad
  backward and none skipped, neither 0.60.0 default -- backward prefetch, the backward index cache -- engaged), or its
  environment does not carry ``FAST_TRAIN=1``.
* **DIVERGED**: a training loss is NaN. A result, not a void.

Predictions (d_in is 2,048 for gate/up and 512 for down, alpha / r is 2), graded per seed x projection x rank:

* P1 / P1u (STRICT): the first backward's ``B``-gradient RMS, ``normal`` over ``fanin_normal`` (``fanin_uniform``),
  within 1 % (5 %) of sqrt(3 d_in) / r.
* P2 / P2u (STRICT): ``B``'s update RMS at the first step with a non-zero learning rate, the same ratio, in [0.99, 1.01]
  ([0.90, 1.10]).
* P3 (STRICT) / P3u (REPORTING): ``||dW||_F`` at that step, the same ratio, within 2 % (25 %) of sqrt(3 d_in) / r.
* P2 and P3 (against ``fanin_normal``; Amendment 1, section 3) are STRICT only in the (seed, rank) cells where the two
  arms' clip-factor ratios ``k = a_1 / a_2`` agree within 0.1 % (the larger over the smaller); every other cell is
  REPORTING with both k shown, and where no cell is gradeable the prediction is UNTESTED. P1, P2u and P3u read every cell.
* P4 (REPORTING): at r = 2, the share of the 200 steps clipped (the mean over seeds) under ``normal`` >= each fan-in draw's.
* P5 (STRICT): per rank and fan-in draw, Delta = mean over seeds of the held-out loss at step 200 (the trainer's in-loop
  evaluation) under the fan-in draw minus under ``normal``; DIFFERENT iff |Delta| > max(0.01, 3 SE), SE = sqrt(s_f^2 / 3
  + s_n^2 / 3) (sample SDs over the three seeds), else NO DIFFERENCE DETECTED. First half: at r = 2 both fan-in draws read
  DIFFERENT with Delta > 0. Second half: for each fan-in draw, |Delta| at r = 16 < |Delta| at r = 2 (tested when both
  cells are). Each half is a conjunction (Amendment 2, section 3): FALSIFIED if any of its tested comparisons fails,
  UNTESTED if none fails and at least one is untested, HELD if every one is tested and passes. P5 is FALSIFIED if either
  half is, else UNTESTED if either half is, else HELD. Every comparison is UNTESTED unless all three seeds' data digests
  are equal (Amendment 1, section 2).
* P6 (STRICT): on each box and rank, the three draws' peak allocated memory within 0.5 % and their median step time
  within 3 % (the largest over the smallest).
* P7 (REPORTING): ``||A_T - A_0|| / ||A_0||``, each fan-in draw over ``normal``, per rank (gate/up and down).

A prediction is UNTESTED where a void leaves an arm it reads with fewer than three seeds. A DIVERGED arm (Amendment 1,
section 4, and Amendment 2, section 4): its P4 entry reads DIVERGED, and so does P4, a single comparison at r = 2; its
P5 entries read DIVERGED and any P5 comparison that includes it is UNTESTED; its P7 entries stay in the REPORTED table,
marked DIVERGED; its finite P1 to P3 values stay graded (a non-finite one reads DIVERGED); P6 is unaffected. REPORTING rows read REPORTED, with whether the bar is
met.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# the registration's constants, as Amendment 1 leaves them
# --------------------------------------------------------------------------- #

DRAWS = ("normal", "fanin_uniform", "fanin_normal")
FANIN = ("fanin_uniform", "fanin_normal")
RANKS = (2, 4, 8, 16)
SEEDS = (0, 1, 2)
PROJ = ("gate_up", "down")
D_IN = {"gate_up": 2048, "down": 512}              # Qwen3.6-35B-A3B: hidden 2048, expert intermediate 512
REVISION = "995ad96eacd98c81ed38be0c5b274b04031597b0"
REGISTERED_ENV = {"LR": "2e-4", "STEPS": "200", "GRAD_ACCUM": "4", "SEQ": "192", "N_TRAIN": "2000", "EVAL_EVERY": "50"}
PATH_ENV = {"FAST_TRAIN": "1"}                     # Amendment 3: every arm on the fused expert path
SCHEMA = "lin-receipt/3"
PREFLIGHT_SCHEMA = "lin-preflight/2"
FIRST_NONZERO_STEP = 2                             # the registration's count; reported, the reading takes the receipt's
MIN_SEEDS = 3

P1_TOL = 0.01                                      # normal / fanin_normal within 1 % of sqrt(3 d_in) / r
P1U_TOL = 0.05                                     # normal / fanin_uniform within 5 %
P2_BAND = (0.99, 1.01)
P2U_BAND = (0.90, 1.10)
P3_TOL = 0.02
P3U_TOL = 0.25
K_TOL = 0.001                                      # Amendment 1: P2 and P3 graded where the two k agree within 0.1 %
P4_RANK = 2
P5_FLOOR = 0.01                                    # nats
P5_SE_MULT = 3
P5_LOW_RANK, P5_HIGH_RANK = 2, 16
P6_MEM_TOL = 0.005
P6_TIME_TOL = 0.03

#: P1 to P3u: what each reads, the draw ``normal`` is divided by, the test, the kind, and whether the k gate applies
TABLE = {
    "P1": ("first_backward", "fanin_normal", ("scale", P1_TOL), "STRICT", False),
    "P1u": ("first_backward", "fanin_uniform", ("scale", P1U_TOL), "STRICT", False),
    "P2": ("b_update", "fanin_normal", ("band", P2_BAND), "STRICT", True),
    "P2u": ("b_update", "fanin_uniform", ("band", P2U_BAND), "STRICT", False),
    "P3": ("delta_w", "fanin_normal", ("scale", P3_TOL), "STRICT", True),
    "P3u": ("delta_w", "fanin_uniform", ("scale", P3U_TOL), "REPORTING", False),
}
KINDS = {**{k: v[3] for k, v in TABLE.items()}, "P4": "REPORTING", "P5": "STRICT", "P6": "STRICT", "P7": "REPORTING"}
ORDER = ("P1", "P1u", "P2", "P2u", "P3", "P3u", "P4", "P5", "P6", "P7")
NAME = re.compile(r"lin_s(\d+)_r(\d+)_([a-z_]+)\.json")


def tag(seed, rank, draw):
    return f"lin_s{seed}_r{rank}_{draw}"


def fused_path_problems(path):
    """Why a receipt's path block is not Amendment 3's fused expert path (empty: it is; section 7's rule, which
    lin_plan.py applies to the pre-flight's receipt too): ``fast_train`` true; every ``ExpertsLoRA`` module patched and
    rebound, with the dgrad backward, none skipped; resident experts and the plain loop; neither 0.60.0 default engaged
    (section 5)."""
    path = path if isinstance(path, dict) else {}
    why = []
    if path.get("fast_train") is not True:
        why.append(f"fast_train is {path.get('fast_train')!r}, not true (Amendment 3: the fused expert path)")
    fused = path.get("fused") if isinstance(path.get("fused"), dict) else {}
    n = path.get("expert_modules")
    if not (isinstance(n, int) and n > 0 and fused.get("patched") == n and fused.get("rebound") == n):
        why.append(f"the fused path patched {fused.get('patched')!r} and rebound {fused.get('rebound')!r} of {n!r} "
                   "ExpertsLoRA modules")
    if fused.get("skipped") != {}:
        why.append(f"the fused path skipped modules: {fused.get('skipped')!r}")
    if fused.get("dgrad") != [True]:
        why.append(f"the fused backward's dgrad reads {fused.get('dgrad')!r}, not [true]")
    if path.get("layer_major") is not False or path.get("offload_experts") is not False:
        why.append("the step is layer-major or the experts are offloaded (Amendment 3, section 2)")
    for flag in ("backward_prefetch", "backward_index_cache"):
        blk = path.get(flag)
        if not isinstance(blk, dict) or blk.get("engaged") is not False:
            why.append(f"{flag} engaged or not recorded: {blk!r} (Amendment 3, section 5)")
    return why


def box_order(seed):
    """A box's process order (Amendment 1, section 4): ranks ascending, the draws rotated by the seed."""
    return [(r, DRAWS[(i + seed) % 3]) for r in RANKS for i in range(3)]


def num(x):
    """A receipt's number: the strings lin_measure writes for non-finite floats read back as floats; None stays None."""
    if isinstance(x, str) and x in ("nan", "inf", "-inf"):
        return float(x)
    if isinstance(x, bool) or x is None:
        return x
    return float(x) if isinstance(x, (int, float)) else None


def finite(x):
    return isinstance(x, float) and math.isfinite(x)


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    return obj


def canonical(doc):
    return json.dumps(clean(doc), indent=1, sort_keys=True, allow_nan=False) + "\n"


def mean(xs):
    return math.fsum(xs) / len(xs)


def sd(xs):
    """The sample standard deviation (n - 1)."""
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def median(xs):
    xs = sorted(xs)
    h = len(xs) // 2
    return xs[h] if len(xs) % 2 else (xs[h - 1] + xs[h]) / 2


def expected_scale(d_in, rank):
    return math.sqrt(3 * d_in) / rank


def digest(rec):
    """The receipt's data digests (training and held-out rows), as one comparable string."""
    return json.dumps((rec or {}).get("data"), sort_keys=True)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def load(dirs):
    """``(receipts, launches, origin, notes)``: ``receipts[(seed, rank, draw)]`` the receipt (a second copy of an arm
    voids it, as ``None``), ``origin[key]`` the box directory it came from, ``launches[box]`` that box's launch record."""
    receipts, launches, origin, notes = {}, {}, {}, []
    for d in dirs:
        d = Path(d)
        box = str(d)
        launches[box] = json.loads((d / "launch.json").read_text()) if (d / "launch.json").is_file() else None
        for p in sorted((d / "receipts").glob("lin_s*_r*_*.json")) if (d / "receipts").is_dir() else []:
            m = NAME.fullmatch(p.name)
            if not m:
                continue
            key = (int(m.group(1)), int(m.group(2)), m.group(3))
            if key in origin:
                notes.append(f"{p.name}: in {origin[key]} and {box}: both copies void")
                receipts[key] = None
                continue
            origin[key] = box
            receipts[key] = json.loads(p.read_text())
    return receipts, launches, origin, notes


# --------------------------------------------------------------------------- #
# runs: VOID, DIVERGED, OK
# --------------------------------------------------------------------------- #

def void_reasons(key, rec, launch, lane_head, lane_tree, rehearsal=False):
    seed, rank, draw = key
    if rec is None:
        return ["receipt missing"]
    why = []
    if rec.get("schema") == PREFLIGHT_SCHEMA or rec.get("preflight"):
        why.append("a pre-flight's receipt: read for no prediction (Amendment 1, section 5)")
    elif rec.get("schema") != SCHEMA:
        why.append(f"not a {SCHEMA}")
    arm = rec.get("arm", {})
    if (arm.get("seed"), arm.get("rank"), arm.get("draw"), arm.get("alpha")) != (seed, rank, draw, 2 * rank):
        why.append(f"not this arm's receipt: {arm}")
    env = rec.get("env", {})
    want = dict(REGISTERED_ENV) if not rehearsal else {k: env.get(k) for k in REGISTERED_ENV}
    want.update(R=str(rank), ALPHA=str(2 * rank), SEED=str(seed), E4B_LORA_INIT=draw, **PATH_ENV)
    got = {k: env.get(k) for k in want}
    if got != want:
        why.append(f"not the registered configuration: {sorted(k for k in want if got[k] != want[k])}")
    if rec.get("rehearsal") and not rehearsal:
        why.append("a rehearsal's receipt")
    if rec.get("error"):
        why.append(f"the process failed: {rec['error'][:120]}")
    why += fused_path_problems(rec.get("path"))
    if rec.get("draw_check", {}).get("lora_init") != [draw]:
        why.append(f"the adapters drew {rec.get('draw_check', {}).get('lora_init')}, not {draw}")
    steps = rec.get("steps") or []
    if len(steps) != int(env.get("STEPS") or 0):
        why.append(f"{len(steps)} optimizer steps recorded, not {env.get('STEPS')}")
    if launch is None:
        why.append("no launch record for its box")
    else:
        if launch.get("preflight"):
            why.append("its box was the pre-flight")
        if launch.get("main_merged") is not True:
            why.append("the lane head was not current main merged with this branch at launch")
        if launch.get("lane_head") != lane_head:
            why.append(f"its box launched {launch.get('lane_head')}, not the lane head {lane_head}")
        if launch.get("seed") != seed:
            why.append(f"its box ran seed {launch.get('seed')}")
        if "ranks" in launch and rank not in launch["ranks"]:
            why.append(f"its box ran ranks {launch['ranks']}, not {rank}")
    pkg = rec.get("package", {})
    if pkg.get("e4b_commit") != lane_head:
        why.append(f"installed package commit {pkg.get('e4b_commit')} is not the lane head")
    if pkg.get("package_tree") != lane_tree:
        why.append(f"installed package tree {pkg.get('package_tree')} is not the lane head's {lane_tree}")
    if launch is not None and pkg.get("package_files_sha256") != launch.get("package_files_sha256"):
        why.append("the installed package's files are not the lane head's (its launch record's sha256)")
    model = rec.get("model", {})
    if not rehearsal and model.get("revision") != REVISION:
        why.append(f"model revision {model.get('revision')} is not {REVISION}")
    if model.get("snapshot") != model.get("revision"):
        why.append(f"the model loaded from {model.get('snapshot')}, not the snapshot of {model.get('revision')}")
    return why


def diverged(rec):
    return any(isinstance(num(s.get("loss")), float) and math.isnan(num(s.get("loss"))) for s in rec.get("steps", []))


def box_of(key, origin):
    return origin[key] if origin is not None and key in origin else key[0]


def statuses(receipts, launches, lane_head, lane_tree, rehearsal=False, origin=None):
    """``{(seed, rank, draw): (status, reasons)}``. ``launches`` is keyed by box: the box directory, or the seed when
    ``origin`` is None (one box per seed)."""
    out = {}
    first = {}                                         # the box's first process, in its order (Amendment 1, section 2)
    for seed in SEEDS:
        for rank, draw in box_order(seed):
            key = (seed, rank, draw)
            if receipts.get(key) is not None:
                first.setdefault(box_of(key, origin), key)
    for seed in SEEDS:
        for rank in RANKS:
            for draw in DRAWS:
                key = (seed, rank, draw)
                rec = receipts.get(key)
                box = box_of(key, origin)
                why = void_reasons(key, rec, launches.get(box), lane_head, lane_tree, rehearsal)
                ref = first.get(box)
                if rec is not None and ref is not None and digest(rec) != digest(receipts[ref]):
                    why.append(f"its data digests differ from its box's first process, {tag(*ref)}")
                if why:
                    out[key] = ("VOID", why)
                elif diverged(rec):
                    out[key] = ("DIVERGED", [])
                else:
                    out[key] = ("OK", [])
    return out


# --------------------------------------------------------------------------- #
# the predictions
# --------------------------------------------------------------------------- #

def seeds_of(status, rank, draw):
    return [s for s in SEEDS if status[(s, rank, draw)][0] != "VOID"]


def short_arms(status, arms):
    return sorted(f"r{r} {d}" for r, d in arms if len(seeds_of(status, r, d)) < MIN_SEEDS)


def any_diverged(status, arms):
    return sorted(f"r{r} {d} s{s}" for r, d in arms for s in SEEDS if status[(s, r, d)][0] == "DIVERGED")


def quantity(rec, which, proj):
    if which == "first_backward":
        v = rec.get("first_backward", {}).get(proj, {}).get("rms")
    elif which == "b_update":
        v = ((rec.get("first_nonzero_lr") or {}).get("b_update") or {}).get(proj, {}).get("rms")
    elif which == "delta_w":
        v = ((rec.get("first_nonzero_lr") or {}).get("delta_w") or {}).get(proj, {}).get("fro")
    else:
        raise KeyError(which)
    return num(v)


def ratio(normal, other):
    """``normal`` over the other draw: the registration's direction for P1 to P3u."""
    return normal / other


def clip_k(rec):
    """``k = a_1 / a_2``: the receipt's clip factors at steps 1 and 2 (Amendment 1, section 3)."""
    clip = rec.get("clip") or {}
    a1, a2 = (num((clip.get(str(s)) or {}).get("a")) for s in (1, 2))
    return a1 / a2 if finite(a1) and finite(a2) and a2 else None


def k_agree(k_normal, k_other):
    """Whether the two arms' k agree within K_TOL, the larger over the smaller."""
    if not (finite(k_normal) and finite(k_other)) or k_normal <= 0 or k_other <= 0:
        return False
    return max(k_normal, k_other) / min(k_normal, k_other) - 1 <= K_TOL


def bar_met(test, r, d_in, rank):
    kind, bar = test
    if kind == "scale":
        e = expected_scale(d_in, rank)
        return abs(r / e - 1) <= bar, e
    lo, hi = bar
    return lo <= r <= hi, None


def scale_prediction(name, receipts, status, d_in):
    which, other, test, kind, gated = TABLE[name]
    arms = [(r, d) for r in RANKS for d in ("normal", other)]
    cells, bad, nonfinite, graded = [], 0, 0, 0
    for rank in RANKS:
        for proj in PROJ:
            for seed in SEEDS:
                a, b = (seed, rank, "normal"), (seed, rank, other)
                if status[a][0] == "VOID" or status[b][0] == "VOID":
                    continue
                va, vb = quantity(receipts[a], which, proj), quantity(receipts[b], which, proj)
                cell = {"rank": rank, "proj": proj, "seed": seed, "normal": va, other: vb, "kind": kind}
                if gated:
                    kn, ko = clip_k(receipts[a]), clip_k(receipts[b])
                    cell.update(k_normal=kn, **{f"k_{other}": ko})
                    if not k_agree(kn, ko):
                        cell["kind"] = "REPORTING"
                if not (finite(va) and finite(vb)) or vb == 0:
                    cell["reading"] = "DIVERGED"
                    nonfinite += cell["kind"] == "STRICT" or not gated
                else:
                    r = ratio(va, vb)
                    ok, e = bar_met(test, r, d_in[proj], rank)
                    cell.update(ratio=r, ok=ok)
                    if e is not None:
                        cell.update(expected=e, deviation=r / e - 1)
                    if cell["kind"] == kind:
                        graded += 1
                        bad += not ok
                cells.append(cell)
    short = short_arms(status, arms)
    numbers = {"cells": cells, "bar": list(test[1]) if test[0] == "band" else test[1], "test": test[0], "other": other,
               "reads": which, "short_arms": short, "graded_cells": graded}
    if gated:
        numbers["k_tol"] = K_TOL
    if short:
        return "UNTESTED", numbers
    if nonfinite:
        return "DIVERGED", numbers
    if gated and graded == 0:
        numbers["why"] = "no (seed, rank) cell where the two arms' k agree"
        return "UNTESTED", numbers
    if kind == "REPORTING":
        numbers["meets_bar"] = bad == 0
        return "REPORTED", numbers
    return ("HELD" if bad == 0 else "FALSIFIED"), numbers


def clip_share(rec):
    flags = [s.get("clipped") for s in rec.get("steps", [])]
    return sum(1 for f in flags if f is True) / len(flags) if flags else None


def p4(receipts, status):
    arms = [(P4_RANK, d) for d in DRAWS]
    shares = {d: {str(s): ("DIVERGED" if status[(s, P4_RANK, d)][0] == "DIVERGED" else clip_share(receipts[(s, P4_RANK, d)]))
                  for s in seeds_of(status, P4_RANK, d)} for d in DRAWS}
    numbers = {"rank": P4_RANK, "shares": shares, "short_arms": short_arms(status, arms),
               "diverged": any_diverged(status, arms)}
    if numbers["short_arms"]:
        return "UNTESTED", numbers
    if numbers["diverged"]:
        return "DIVERGED", numbers
    means = {d: mean(list(v.values())) for d, v in shares.items()}
    numbers.update(mean_share=means, meets_bar=all(means["normal"] >= means[f] for f in FANIN))
    return "REPORTED", numbers


def final_eval(rec, steps):
    return num((rec.get("eval") or {}).get("at", {}).get(str(steps)))


def p5_entries(receipts, status, rank, draw, steps):
    return [("VOID" if status[(s, rank, draw)][0] == "VOID" else "DIVERGED" if status[(s, rank, draw)][0] == "DIVERGED"
             else final_eval(receipts[(s, rank, draw)], steps)) for s in SEEDS]


def p5_cell(receipts, status, rank, draw, steps, data_equal):
    arms = [(rank, "normal"), (rank, draw)]
    lf, ln = p5_entries(receipts, status, rank, draw, steps), p5_entries(receipts, status, rank, "normal", steps)
    out = {"rank": rank, "draw": draw, "fanin": lf, "normal": ln}
    if short_arms(status, arms):
        out.update(reading="UNTESTED", why="a void leaves an arm with fewer than three seeds")
        return out
    if any_diverged(status, arms):
        out.update(reading="UNTESTED", why="the comparison includes a DIVERGED arm")
        return out
    if not data_equal:
        out.update(reading="UNTESTED", why="the three seeds' data digests are not equal")
        return out
    if not all(finite(x) for x in lf + ln):
        out.update(reading="UNTESTED", why="a held-out loss is not finite")
        return out
    delta = mean(lf) - mean(ln)
    se = math.sqrt(sd(lf) ** 2 / MIN_SEEDS + sd(ln) ** 2 / MIN_SEEDS)
    bar = max(P5_FLOOR, P5_SE_MULT * se)
    out.update(delta=delta, se=se, bar=bar, reading="DIFFERENT" if abs(delta) > bar else "NO DIFFERENCE DETECTED")
    return out


def conjunction(results):
    """A half of P5 (Amendment 2, section 3) from its comparisons, each True (tested, passes), False (tested, fails) or
    "UNTESTED": False if any tested one fails, "UNTESTED" if none fails and one is untested, True if all pass."""
    if any(r is False for r in results):
        return False
    if any(r == "UNTESTED" for r in results):
        return "UNTESTED"
    return True


def p5(receipts, status, steps):
    ok = [k for k, v in status.items() if v[0] != "VOID"]
    data_equal = len({digest(receipts[k]) for k in ok}) <= 1
    cells = {f"r{r} {d}": p5_cell(receipts, status, r, d, steps, data_equal) for r in RANKS for d in FANIN}
    low = {d: cells[f"r{P5_LOW_RANK} {d}"] for d in FANIN}
    high = {d: cells[f"r{P5_HIGH_RANK} {d}"] for d in FANIN}
    tested = lambda *cs: all(c["reading"] != "UNTESTED" for c in cs)  # noqa: E731
    firsts = {d: (c["reading"] == "DIFFERENT" and c["delta"] > 0) if tested(c) else "UNTESTED" for d, c in low.items()}
    seconds = {d: (abs(high[d]["delta"]) < abs(low[d]["delta"])) if tested(low[d], high[d]) else "UNTESTED"
               for d in FANIN}
    first, second = conjunction(list(firsts.values())), conjunction(list(seconds.values()))
    numbers = {"cells": cells, "floor": P5_FLOOR, "se_mult": P5_SE_MULT, "eval_step": steps, "data_equal": data_equal,
               "first_half": first, "second_half": second, "comparisons": {"first": firsts, "second": seconds}}
    if first is False or second is False:
        return "FALSIFIED", numbers
    if "UNTESTED" in (first, second):
        return "UNTESTED", numbers
    return "HELD", numbers


def median_step(rec):
    walls = [num(s.get("wall_s")) for s in rec.get("steps", [])]
    walls = [w for w in walls if finite(w)]
    return median(walls) if walls else None


def spread(values):
    return max(values) / min(values) - 1


def p6(receipts, status, origin=None):
    arms = [(r, d) for r in RANKS for d in DRAWS]
    cells, bad, split = [], 0, []
    for seed in SEEDS:
        for rank in RANKS:
            keys = [(seed, rank, d) for d in DRAWS]
            if any(status[k][0] == "VOID" for k in keys):
                continue
            boxes = sorted({str(box_of(k, origin)) for k in keys})
            if len(boxes) > 1:
                split.append(f"s{seed} r{rank}")
            mem = {d: receipts[(seed, rank, d)].get("memory", {}).get("peak_alloc_bytes") for d in DRAWS}
            med = {d: median_step(receipts[(seed, rank, d)]) for d in DRAWS}
            cell = {"seed": seed, "rank": rank, "box": boxes, "peak_alloc_bytes": mem, "median_step_s": med}
            if all(isinstance(v, int) and v > 0 for v in mem.values()) and all(finite(v) and v > 0 for v in med.values()):
                ms, ts = spread(list(mem.values())), spread(list(med.values()))
                cell.update(memory_spread=ms, time_spread=ts, ok=ms <= P6_MEM_TOL and ts <= P6_TIME_TOL)
            else:
                cell["ok"] = False
            bad += not cell["ok"]
            cells.append(cell)
    numbers = {"cells": cells, "memory_tol": P6_MEM_TOL, "time_tol": P6_TIME_TOL, "short_arms": short_arms(status, arms),
               "split_across_boxes": split}
    if numbers["short_arms"] or split:
        return "UNTESTED", numbers
    return ("HELD" if bad == 0 else "FALSIFIED"), numbers


def drift(rec, proj):
    return num(((rec.get("a_drift") or {}).get(proj) or {}).get("rel"))


def p7(receipts, status):
    arms = [(r, d) for r in RANKS for d in DRAWS]
    cells = {}
    for rank in RANKS:
        for proj in PROJ:
            for draw in FANIN:
                ok = [s for s in SEEDS if status[(s, rank, draw)][0] != "VOID" and status[(s, rank, "normal")][0] != "VOID"]
                per, fan, nor = {}, [], []
                for s in ok:
                    if "DIVERGED" in (status[(s, rank, draw)][0], status[(s, rank, "normal")][0]):
                        per[str(s)] = "DIVERGED"
                        continue
                    a, b = drift(receipts[(s, rank, draw)], proj), drift(receipts[(s, rank, "normal")], proj)
                    per[str(s)] = a / b if finite(a) and finite(b) and b else None
                    fan.append(a)
                    nor.append(b)
                means = None
                if fan and len(fan) == len(ok) and all(finite(x) for x in fan + nor) and mean(nor):
                    means = mean(fan) / mean(nor)
                cells[f"r{rank} {proj} {draw}"] = {"per_seed": per, "of_means": means}
    numbers = {"cells": cells, "short_arms": short_arms(status, arms), "diverged": any_diverged(status, arms)}
    if numbers["short_arms"]:
        return "UNTESTED", numbers
    return "REPORTED", numbers


# --------------------------------------------------------------------------- #
# what is reported, not graded
# --------------------------------------------------------------------------- #

def reported(receipts, status):
    present = {k: r for k, r in receipts.items() if r is not None and status.get(k, ("VOID",))[0] != "VOID"}
    # the training path is the same in every arm but for its adapters' size, which the rank sets
    paths = {json.dumps({f: v for f, v in r.get("path", {}).items() if f != "trainable_params"}, sort_keys=True)
             for r in present.values()}
    trainable = {}
    for k, r in present.items():
        trainable.setdefault(str(k[1]), set()).add(r.get("path", {}).get("trainable_params"))
    data = {digest(r) for r in present.values()}
    return {
        "eval": {tag(*k): {"at": r.get("eval", {}).get("at"), "after": r.get("eval", {}).get("after")}
                 for k, r in sorted(present.items())},
        "curves": {tag(*k): [num(s.get("loss")) for s in r.get("steps", [])] for k, r in sorted(present.items())},
        "first_nonzero_lr_step": {tag(*k): (r.get("first_nonzero_lr") or {}).get("step") for k, r in sorted(present.items())},
        "first_nonzero_lr_step_registered": FIRST_NONZERO_STEP,
        "clip_k": {tag(*k): clip_k(r) for k, r in sorted(present.items())},
        "path_identical": len(paths) <= 1,
        "path": json.loads(sorted(paths)[0]) if len(paths) == 1 else None,
        "trainable_params_by_rank": {k: sorted(trainable[k], key=str) for k in sorted(trainable, key=int)},
        "data_identical": len(data) <= 1,
        "cards": {str(s): sorted({(r.get("device") or {}).get("name") or "?" for k, r in present.items() if k[0] == s})
                  for s in SEEDS},
        "oom_backoffs": {tag(*k): len(r.get("oom_backoffs") or []) for k, r in sorted(present.items())},
    }


# --------------------------------------------------------------------------- #
# the verdict
# --------------------------------------------------------------------------- #

def topology(receipts, status, rehearsal):
    """d_in per projection: the registration's, or (a rehearsal) the one its runs that are not VOID read, which must
    agree (the registration's when none is left)."""
    if not rehearsal:
        return dict(D_IN)
    seen = {json.dumps(receipts[k]["draw_check"]["d_in"], sort_keys=True) for k, v in status.items() if v[0] != "VOID"}
    if len(seen) > 1:
        raise SystemExit(f"rehearsal receipts disagree on d_in: {sorted(seen)}")
    return json.loads(seen.pop()) if seen else dict(D_IN)


def reduce(receipts, launches, lane_head, lane_tree, *, rehearsal=False, notes=(), origin=None):
    status = statuses(receipts, launches, lane_head, lane_tree, rehearsal, origin)
    d_in = topology(receipts, status, rehearsal)
    steps = int(REGISTERED_ENV["STEPS"])
    if rehearsal:
        envs = {(r.get("env") or {}).get("STEPS") for r in receipts.values() if r}
        steps = int(sorted(e for e in envs if e)[0]) if any(envs) else steps
    verdicts, numbers = {}, {}
    for name in TABLE:
        verdicts[name], numbers[name] = scale_prediction(name, receipts, status, d_in)
    verdicts["P4"], numbers["P4"] = p4(receipts, status)
    verdicts["P5"], numbers["P5"] = p5(receipts, status, steps)
    verdicts["P6"], numbers["P6"] = p6(receipts, status, origin)
    verdicts["P7"], numbers["P7"] = p7(receipts, status)
    boxes = sorted({str(box_of(k, origin)) for k in status})
    return {
        "schema": "lin-verdict/2",
        "lane_head": lane_head, "lane_tree": lane_tree, "rehearsal": bool(rehearsal),
        "registration": {"revision": REVISION, "env": REGISTERED_ENV, "d_in": d_in, "ranks": list(RANKS),
                         "draws": list(DRAWS), "seeds": list(SEEDS), "amendments": [1, 2], "k_tol": K_TOL},
        "runs": {tag(*k): {"status": v[0], "why": v[1]} for k, v in sorted(status.items())},
        "notes": list(notes),
        "verdicts": verdicts, "kinds": dict(KINDS), "numbers": numbers,
        "reported": reported(receipts, status),
        "launches": {b: launches.get(b if origin is not None else int(b)) for b in boxes},
    }


def reduce_dirs(dirs, lane_head, lane_tree, rehearsal=False):
    receipts, launches, origin, notes = load(dirs)
    # a box is named by its run id (its launch record's), so the verdict does not depend on where the directories sit;
    # a directory without one by its path, and a name given twice gets #2, #3, ... in path order
    names, seen = {}, {}
    for box in sorted(launches):
        name = (launches[box] or {}).get("run_id") or box
        seen[name] = seen.get(name, 0) + 1
        names[box] = name if seen[name] == 1 else f"{name}#{seen[name]}"
    origin = {k: names[v] for k, v in origin.items()}
    launches = {names[b]: rec for b, rec in launches.items()}
    return reduce(receipts, launches, lane_head, lane_tree, rehearsal=rehearsal, notes=notes, origin=origin)


# --------------------------------------------------------------------------- #
# synthetic receipts (the self-test's and tests/test_lin_reduce.py's)
# --------------------------------------------------------------------------- #

HEAD, TREE, FILES = "a" * 40, "b" * 40, "c" * 64


def launch_record(seed, **over):
    rec = {"seed": seed, "lane_head": HEAD, "package_tree": TREE, "package_files_sha256": FILES, "main_merged": True,
           "main_at_launch": "d" * 40, "run_id": f"lin-s{seed}-h100nvl-1", "ranks": list(RANKS), "preflight": False}
    rec.update(over)
    return rec


def synthetic(seed, rank, draw, *, delta=None, clip=None, uniform_dev=0.02, wall=1.0, mem=30_000_000_000, k=None):
    """A receipt that obeys the registration's mechanism exactly (fanin_normal) or nearly (fanin_uniform). ``k`` sets the
    arm's clip-factor ratio a_1 / a_2 (step 1 clipped at norm 2, step 2 at norm 2 k)."""
    c = {proj: rank / math.sqrt(3 * D_IN[proj]) for proj in PROJ}           # fan-in A over normal's
    u = 1 + uniform_dev if draw == "fanin_uniform" else 1.0
    g0 = {"gate_up": 1e-3 * (1 + 0.1 * seed), "down": 2e-3 * (1 + 0.05 * seed)}
    w0 = {"gate_up": 5e-2 * (1 + 0.1 * seed), "down": 3e-2 * (1 + 0.1 * seed)}
    scale = {proj: (1.0 if draw == "normal" else c[proj] * u) for proj in PROJ}
    loss = 1.5 + 0.01 * seed + (0.0 if draw == "normal" else (delta or {}).get(rank, 0.05 * 2 / rank))
    share = clip if clip is not None else (0.5 if draw == "normal" else 0.1)
    n_clip = round(share * 200)
    steps = [{"step": i + 1, "lr": 0.0 if i == 0 else 2e-4 * min(1, i / 20), "loss": 2.0 - i / 400,
              "clipped": i < n_clip, "grad_norm": 2.0 if i < n_clip else 0.5, "max_norm": 1.0,
              "wall_s": wall * (1 + 0.001 * (i % 7))} for i in range(200)]
    if k is not None:
        steps[1]["grad_norm"], steps[1]["clipped"] = 2.0 * k, True
        steps[0]["grad_norm"], steps[0]["clipped"] = 2.0, True
    blk = {str(s): {"norm": steps[s - 1]["grad_norm"], "max_norm": 1.0,
                    "a": min(1.0, 1.0 / steps[s - 1]["grad_norm"])} for s in (1, 2)}
    blk["k"] = blk["1"]["a"] / blk["2"]["a"]
    return {
        "schema": SCHEMA,
        "preflight": False,
        "arm": {"draw": draw, "rank": rank, "seed": seed, "alpha": 2 * rank, "tag": tag(seed, rank, draw)},
        "env": {**REGISTERED_ENV, **PATH_ENV, "R": str(rank), "ALPHA": str(2 * rank), "SEED": str(seed),
                "E4B_LORA_INIT": draw, "MODEL": f"/root/hf/snapshots/{REVISION}"},
        "rehearsal": None,
        "package": {"e4b_commit": HEAD, "package_tree": TREE, "package_files_sha256": FILES},
        "model": {"revision": REVISION, "snapshot": REVISION},
        "path": fused_path_block(),
        "draw_check": {"lora_init": [draw], "d_in": dict(D_IN)},
        "steps": steps,
        "clip": blk,
        "first_backward": {proj: {"rms": g0[proj] * scale[proj]} for proj in PROJ},
        "first_nonzero_lr": {"step": 2, "lr": 1e-5,
                             "b_update": {proj: {"rms": 1e-5 * (1 + 0.01 * seed) * (1.0 if draw != "fanin_uniform"
                                                                                     else 1 + uniform_dev / 4)}
                                          for proj in PROJ},
                             "delta_w": {proj: {"fro": w0[proj] * scale[proj]} for proj in PROJ}},
        "a_drift": {proj: {"rel": 1e-3 / scale[proj] ** 0.5} for proj in PROJ},
        "eval": {"at": {str(s): loss + (200 - s) / 1000 for s in (0, 50, 100, 150, 200)}, "after": loss},
        "memory": {"peak_alloc_bytes": mem},
        "data": {"train[:2000]": {"rows": 2000, "sha256": "e" * 64}, "train[2000:2064]": {"rows": 64, "sha256": "f" * 64}},
        "device": {"name": "NVIDIA H100 NVL"},
        "error": None,
    }


def fused_path_block(n=40):
    """The path block of a receipt on Amendment 3's fused expert path (the shape lin_measure.py writes)."""
    off = {"engaged": False, "env": None, "state": "default", "on_at_first_forward": False, "on_at_first_backward": False}
    return {"fast_train": True, "fast_train_env": "1", "layer_major": False, "offload_experts": False, "expert_modules": n,
            "fused": {"patched": n, "rebound": n, "skipped": {}, "dgrad": [True], "recurrent_fallbacks": []},
            "backward_prefetch": dict(off), "backward_index_cache": dict(off)}


def synthetic_runs(**kw):
    receipts = {(s, r, d): synthetic(s, r, d, **kw) for s in SEEDS for r in RANKS for d in DRAWS}
    launches = {s: launch_record(s) for s in SEEDS}
    return receipts, launches


def self_test():
    receipts, launches = synthetic_runs()
    doc = reduce(receipts, launches, HEAD, TREE)
    want = {"P1": "HELD", "P1u": "HELD", "P2": "HELD", "P2u": "HELD", "P3": "HELD", "P3u": "REPORTED", "P4": "REPORTED",
            "P5": "HELD", "P6": "HELD", "P7": "REPORTED"}
    assert doc["verdicts"] == want, doc["verdicts"]
    assert canonical(doc) == canonical(reduce(receipts, launches, HEAD, TREE)), "not byte-reproducible"
    receipts[(1, 2, "normal")] = None
    assert reduce(receipts, launches, HEAD, TREE)["verdicts"]["P1"] == "UNTESTED"
    receipts, launches = synthetic_runs()
    receipts[(2, 16, "fanin_normal")]["path"]["fast_train"] = False         # Amendment 3: the reference loop is VOID
    assert reduce(receipts, launches, HEAD, TREE)["runs"][tag(2, 16, "fanin_normal")]["status"] == "VOID"
    print("lin_reduce self-test OK: " + json.dumps(doc["verdicts"], sort_keys=True))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--lane-head")
    ap.add_argument("--lane-tree")
    ap.add_argument("--out")
    ap.add_argument("--rehearsal", action="store_true", help="a rehearsal's receipts (never a reading)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not (args.dirs and args.lane_head and args.lane_tree and args.out):
        ap.error("box directories, --lane-head, --lane-tree and --out are required")
    doc = reduce_dirs(args.dirs, args.lane_head, args.lane_tree, args.rehearsal)
    Path(args.out).write_text(canonical(doc))
    runs = doc["runs"]
    print("LIN_VERDICT " + json.dumps({"verdicts": doc["verdicts"],
                                       "runs": {s: sum(1 for v in runs.values() if v["status"] == s)
                                                for s in ("OK", "DIVERGED", "VOID")}}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

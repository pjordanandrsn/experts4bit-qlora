# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""EAD's decision (EAD-PREREG.md): is a much smaller expert adapter as good, on held-out loss? One function plans the next run
and gives the verdict, so the two cannot disagree.

``study`` reads the runs it needs by name and raises ``Need`` at the first one that is not there. The driver runs what it
names; the reducer calls the same function on the finished directory. Every question that lacks a run, or meets a value that
is missing, malformed or not finite, is UNTESTED. Standard library only.
"""

import argparse
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

SCHEMA = "ead/1"
MODULES, EXPERTS, GROUPS, ATTENTION = 40, 256, 16, 430_080      # MoE layers, experts, groups, attention parameters
WIDTHS = {"gate_up": (2048, 1024), "down": (512, 2048)}         # in and out of the two expert matrices
STEPS, EVAL_EVERY, GRAD_ACCUM = 50, 10, 4
N_VAL, N_CHOOSE, N_TEST = 64, 256, 1024
SEEDS = {1: 6, 2: 7, 3: 8}                                      # replicate: seed of the adapters' draw
BLOCKS = {1: "train[:2000]", 2: "train[4000:6000]", 3: "train[6000:8000]"}      # replicate: its training rows
# The expert adapters of each design: (rank, groups or None, frozen A); None: no expert adapter, the attention adapters alone.
DESIGNS = {"own": (2, None, False), "small": (2, GROUPS, False), "fixed": (2, None, True), "none": None}
GRID, BEYOND = (16, 4, 64), {4: 1, 64: 256}                     # step size = scale x rank, in the order run; one more past each end
MARGIN, SES, LEARNED = 0.010, 2.0, 0.1
AGREE = 0.010                                                   # how far apart a design's replicates may read; LIN50's three: 0.0037
RESERVE, FIRST_S, SPARE = 180, 900, 1.15
REHEARSAL = False                                               # a CPU rehearsal says so in its evidence, which is refused
UNREADABLE = "unreadable evidence: "
QUESTIONS = ("small", "fixed")                                  # in the order they are run; the first is the lane's
ANSWERS = ("AS_GOOD", "NOT_SHOWN", "CANNOT_TELL")

#: Filled from the head the maintainer names, before the launch. An empty pin fails every launch.
PINS = {
    "main": "398b62bed9b8f26dc00672b09e94c5ce977a6ba4",
    "tree": "c2847d53f7a0786837421ace1c8e5841955f8578",
    "package_sha256": "317652768014a35c1a70be4b1c49a627bb4dc7311d21eb25f4ed20c93ee05db8",
    "kernel": "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d",
    "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
    "config_sha256": "93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99",
    "versions": {"torch": "2.8.0+cu128", "triton": "3.4.0", "transformers": "5.18.0", "bitsandbytes": "0.50.2",
                 "datasets": "5.2.0"},
}
#: Every list of rows. LIN50's receipt has the first block, validation and the choice rows (its test rows); the others were encoded
#: from the pinned data and tokenizer before the registration.
KNOWN = {
    BLOCKS[1]: "60dbe083bfcdf72b69e790e8aca14b95d33ca7f018d626b862c95eb7d4e1b5ee",
    BLOCKS[2]: "f8d72f7f7b2424ed29a1186977d602f7cfffadd41145a4be809d6adc00f79c51",
    BLOCKS[3]: "28ac27fcbe80094a79d6697c2d0ff1f468363ab85e068bb33af70c2a2c869374",
    "train[2000:2064]": "58db0f5d0bc63720330ce350fe4c9b581aadfc03d2b40a97f9ee17bc54978e32",
    "choose": "7c66717d3be744251a1163f1fc9b8a3aea18bed1eff91633d5ee5a986db905e6",
    "test": "3be75cffe87fc1b5f2be29cc0f2c9dbdbf316f8af330155fa35eea99bf780690",
}


class Need(Exception):
    """The next job, which has not run."""


class Bad(ValueError):
    """Evidence that cannot be read: the question it belongs to is untested."""


def require(ok, why):
    if not ok:
        raise Bad(why)


def number(x, low=0.0):
    return type(x) in (int, float) and math.isfinite(x) and x >= low


# ---- the runs ---------------------------------------------------------------------------------------------------------
def name(design, size, rep):
    return f"{design}-{size}-{rep}"


def parse(job):
    design, size, rep = job.rsplit("-", 2)
    size, rep = int(size), int(rep)
    require(design in DESIGNS and size in (*GRID, *BEYOND.values()) and rep in SEEDS and job == name(design, size, rep), "not a run")
    return design, size, rep


def settings(job):
    """The trainer's environment. The control's step size is its attention adapters'; every other design keeps those at 4."""
    design, size, rep = parse(job)
    out = {"SEED": str(SEEDS[rep]), "R": "2", "ALPHA": "4", "E4B_LORA_INIT": "fanin_normal", "TRAIN_EXPERTS": "1", "LR": "2e-4",
           "STEPS": str(STEPS), "EVAL_EVERY": str(EVAL_EVERY), "SEQ": "192", "N_TRAIN": "2000", "TOKEN_BUDGET": "2048",
           "GRAD_ACCUM": str(GRAD_ACCUM), "FAST_TRAIN": "1", "DO_GEN": "0", "E4B_ABSMAX_DQ": "1"}
    if DESIGNS[design] is None:
        return dict(out, TRAIN_EXPERTS="0", ALPHA=str(size))
    r, groups, frozen = DESIGNS[design]
    return dict(out, E4B_EXPERT_ADAPTER=",".join([f"r={r}", f"scale={size / r!r}"] + ([f"groups={groups}"] if groups else [])
                                                 + (["freeze_a=1"] if frozen else [])))


def held(design, size):
    """What the untrained model must hold."""
    base = {"init": ["fanin_normal"], "attention_r": [2], "zero_b": True, "scaling": [size / 2]}
    if DESIGNS[design] is None:
        return dict(base, r=[0], slots=[], frozen_a=[], attention_scaling=[size / 2])
    r, groups, frozen = DESIGNS[design]
    return dict(base, r=[r], scaling=[size / r], slots=[groups or EXPERTS], frozen_a=[frozen], attention_scaling=[2.0])


def trained_parameters(design):
    if DESIGNS[design] is None:
        return ATTENTION
    r, groups, frozen = DESIGNS[design]
    per = sum((0 if frozen else i) + o for i, o in WIDTHS.values())
    return MODULES * (groups or EXPERTS) * r * per + ATTENTION


# ---- reading one run --------------------------------------------------------------------------------------------------
def read(path):
    require(path.is_file() and not path.is_symlink(), f"missing {path.name}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(doc, dict) and doc.get("schema") == SCHEMA, f"{path.name}: not EAD evidence")
    return doc


def losses(values, n, what):
    require(isinstance(values, list) and len(values) == n and all(number(x) for x in values), f"{what}: a loss is missing or not finite")
    require(len(set(values)) > 1, f"{what}: the same loss for every row")
    return values


def read_run(doc, job):
    """One training run, checked: its rows' losses and what else the decision reads."""
    from bench.lin.lin_reduce import fused_path_problems

    design, size, rep = parse(job)
    require(doc.get("job") == job and doc.get("rehearsal") is REHEARSAL, f"{job}: another run, or a rehearsal")
    require(doc.get("settings") == settings(job), f"{job}: settings")
    path = doc.get("path")
    require(isinstance(path, dict) and not fused_path_problems(path) and path.get("oom_backoffs") == 0
            and path.get("expert_modules") == MODULES and path.get("train_experts") is (DESIGNS[design] is not None), f"{job}: not the fused path on every module")
    require(path.get("trainable_params") == trained_parameters(design), f"{job}: trained parameters")
    require(doc.get("adapters") == held(design, size), f"{job}: the model does not hold this design")
    steps = doc.get("steps")
    require(isinstance(steps, list) and [s.get("step") for s in steps] == list(range(1, STEPS + 1))
            and all(s.get("micro_count") == GRAD_ACCUM and number(s.get("loss")) and number(s.get("grad_norm")) for s in steps), f"{job}: steps")
    curve = doc.get("validation")
    require(isinstance(curve, dict) and set(curve) == {str(k) for k in range(0, STEPS + 1, EVAL_EVERY)}
            and all(number(v) for v in curve.values()), f"{job}: validation")
    best = min((k for k in curve if k != "0"), key=lambda k: (curve[k], int(k)))
    require(doc.get("selected_step") == int(best) and number(doc.get("reload_validation"))
            and abs(doc["reload_validation"] - curve[best]) <= 1e-4, f"{job}: the scored adapter is not the selected one")
    require(doc.get("rows") and isinstance(doc["rows"], dict), f"{job}: rows")
    for k in ("adapter_sha256", "attention_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", str(doc.get(k))), f"{job}: {k}")
    require(number(doc.get("wall_s"), 1e-9) and number(doc.get("peak_bytes"), 1) and number(doc.get("adapter_bytes"), 1), f"{job}: cost")
    # In the sweep a step size that lost to an earlier one is not scored on the test rows; ``tune`` refuses such a winner.
    test = None if rep == 1 and "test" in doc and doc["test"] is None else losses(doc.get("test"), N_TEST, f"{job} test")
    choose = losses(doc.get("choose"), N_CHOOSE, f"{job} choose")
    return {"choose": st.fmean(choose), "test": test, "rows": doc["rows"], "attention": doc["attention_sha256"],
            "unique": [("adapter", doc["adapter_sha256"]), ("choice losses", tuple(choose))] + ([("test losses", tuple(test))] if test else []),
            "learned": curve["0"] - curve[best], "step": int(best), "wall_s": doc["wall_s"],
            "peak_bytes": doc["peak_bytes"], "adapter_bytes": doc["adapter_bytes"]}


# ---- the decision -----------------------------------------------------------------------------------------------------
def against(a, b):
    """Test losses of ``a`` minus ``b`` (one list of rows per replicate): each replicate's mean, the mean of those, and its
    standard error over the rows, which the replicates share."""
    each = [st.fmean(x) - st.fmean(y) for x, y in zip(a, b, strict=True)]
    rows = [st.fmean(p - q for p, q in zip(xs, ys, strict=True)) for xs, ys in zip(zip(*a, strict=True), zip(*b, strict=True), strict=True)]
    return {"each": each, "mean": st.fmean(each), "se": st.stdev(rows) / math.sqrt(len(rows))}


def tune(run, design):
    """The step size a design is read at: the lowest loss on the choice rows, replicate 1, the earlier run on a tie. When an end
    of the grid wins, one more size beyond it is run; ``bracketed`` is False when that one wins too."""
    sizes = {}
    for s in GRID:
        sizes[s] = run(name(design, s, 1))["choose"]
    best = min(sizes, key=sizes.get)
    if best in BEYOND:
        s = BEYOND[best]
        sizes[s] = run(name(design, s, 1))["choose"]
        best = min(sizes, key=sizes.get)
    require(run(name(design, best, 1))["test"] is not None, f"{design}: the chosen step size has no test losses")
    return {"size": best, "bracketed": best not in BEYOND.values(), "choose": {str(s): sizes[s] for s in sorted(sizes)}}


def ask(run, design):
    """Is ``design`` as good as one adapter per expert, on held-out loss? It must be no worse than the margin in every replicate, and its
    mean plus two standard errors below it; the first replicate outside it stops, and replicates that disagree read nothing
    unless none is worse. The
    control, no expert adapter at all, comes first and is run once: less two standard errors it must be worse by more than twice
    the margin, or nothing can be read."""
    out = {}

    def reading(verdict, why):
        return dict(out, verdict=verdict, why=why)

    def gap(d, rep):
        def tests(x):
            return [run(name(x, out[x]["size"], r))["test"] for r in range(1, rep + 1)]
        for r in range(1, rep + 1):
            require(run(name("own", out["own"]["size"], r))["learned"] >= LEARNED, f"one adapter per expert did not learn in replicate {r}")
        out[f"{d}_minus_own"] = against(tests(d), tests("own"))
        return out[f"{d}_minus_own"]

    def missed(why):
        if not out[design]["bracketed"]:
            return reading("UNTESTED", f"{why}, but it was still improving at the last step size tried")
        return reading("NOT_SHOWN", why)

    for d in ("own", "none", design):                               # each design once before any sweep: one that cannot run shows
        run(name(d, GRID[0], 1))
    out["own"] = tune(run, "own")
    require(run(name("own", out["own"]["size"], 1))["learned"] >= LEARNED, "one adapter per expert did not learn")
    if not out["own"]["bracketed"]:
        return reading("UNTESTED", "one adapter per expert was still improving at the last step size tried")
    out["none"] = tune(run, "none")
    control = gap("none", 1)
    if control["mean"] - SES * control["se"] <= 2 * MARGIN:
        return reading("CANNOT_TELL", "no expert adapter at all is not clearly worse")
    if not out["none"]["bracketed"]:                                # a larger step could still have closed the gap
        return reading("UNTESTED", "the control was still improving at the last step size tried")
    out[design] = tune(run, design)
    for rep in SEEDS:
        if gap(design, rep)["each"][-1] > MARGIN:
            return missed(f"worse by more than the margin in replicate {rep}")
    d = out[f"{design}_minus_own"]
    # One odd run of the reference would make a pass easier. A design no worse in any replicate needs no such help.
    if max(d["each"]) > 0 and max(d["each"]) - min(d["each"]) > AGREE:
        return reading("UNTESTED", "its replicates disagree")
    if d["mean"] + SES * d["se"] >= MARGIN:
        return missed("its mean plus two standard errors reaches the margin")
    return reading("AS_GOOD", "no worse than the margin in every replicate, and the control is")


def study(run):
    """Every question's reading, and the first run still needed (None when there is none)."""
    out, todo = {}, None
    for design in QUESTIONS:
        try:
            out[design] = ask(run, design)
        except Need as e:
            out[design] = {"verdict": "UNTESTED", "why": f"not run: {e}"}
            todo = todo or str(e)
        except (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, OSError) as e:
            out[design] = {"verdict": "UNTESTED", "why": f"{UNREADABLE}{type(e).__name__}: {e}"}
    return out, todo


def broken(answers):
    """Why the first question that met evidence it could not read could not read it."""
    return next((a["why"] for a in answers.values() if a["verdict"] == "UNTESTED" and a["why"].startswith(UNREADABLE)), None)


# ---- the evidence directory --------------------------------------------------------------------------------------------
def check_launch(doc):
    """The registered stack on the registered card. The driver asks this before the first run, the reducer again at the end."""
    wrong = [k for k, v in PINS.items() if not v or doc.get(k) != v]
    require(not wrong, f"launch: not the registered {', '.join(wrong)}")
    require(re.fullmatch(r"[0-9a-f]{40}", str(doc.get("head"))) and str(doc.get("gpu")).startswith("NVIDIA H100"), "launch: head or card")
    return doc


def launched(out):
    doc = check_launch(read(out / "launch.json"))
    return {k: doc[k] for k in ("head", "gpu")}


def same_rows(runs):
    """Every run saw the frozen rows and one attention draw per replicate, and none is a copy of another."""
    seen = {}
    for job, r in runs.items():
        rep, rows = parse(job)[2], r["rows"]
        require(set(rows) == {BLOCKS[rep], "train[2000:2064]", "choose", "test"}, f"{job}: its rows")
        require(rows["choose"]["n"] == N_CHOOSE and rows["test"]["n"] == N_TEST and rows["train[2000:2064]"]["n"] == N_VAL, f"{job}: row counts")
        for k, v in rows.items():
            require(re.fullmatch(r"[0-9a-f]{64}", str(v["sha256"])) and KNOWN.get(k, v["sha256"]) == v["sha256"], f"{job}: {k} drifted")
            require(seen.setdefault(k, v) == v, f"{job}: {k} differs between runs")
        require(seen.setdefault(("attention", rep), r["attention"]) == r["attention"], f"{job}: another attention draw")
        for k in r["unique"]:
            require(seen.setdefault(k, job) == job, f"{job}: the same {k[0]} as {seen[k]}")


def evidence(out):
    """A reader for ``study`` over a directory, the runs it has read, and the files it was asked for."""
    runs, asked = {}, set()

    def run(job):
        asked.add(f"{job}.json")
        if job not in runs:
            path = out / "runs" / f"{job}.json"
            if not path.exists() and not path.is_symlink():
                raise Need(job)
            doc, code = read(path), read(out / "launch.json")
            require(all(doc.get(k) and doc[k] == code.get(k) for k in ("head", "package_sha256")), f"{job}: not the launched code")
            got = read_run(doc, job)
            same_rows({**runs, job: got})
            runs[job] = got
        return runs[job]
    return run, runs, asked


def reduce_dir(out):
    """The whole verdict. Anything wrong with the launch, or a file no question asked for, is UNTESTED for every question."""
    out = Path(out)
    doc = {"schema": SCHEMA}
    try:
        doc["launch"] = launched(out)
        run, runs, asked = evidence(out)
        answers, doc["next"] = study(run)
        there = {p.name for p in (out / "runs").iterdir()}
        # Past evidence it cannot read a question asks for nothing more, so what came after is not foreign.
        require(there <= asked or broken(answers), f"files no question asked for: {sorted(there - asked)}")
        doc.update(answers=answers, runs={k: {
            "choose": v["choose"], "test": None if v["test"] is None else st.fmean(v["test"]), "step": v["step"], "wall_s": v["wall_s"],
            "peak_gb": v["peak_bytes"] / 1e9, "adapter_mb": v["adapter_bytes"] / 1e6} for k, v in sorted(runs.items())})
        if (out / "failed.json").exists():
            doc["failed"] = read(out / "failed.json").get("job")
        if (out / "stop.json").exists():
            doc["stop"] = {k: v for k, v in read(out / "stop.json").items() if k != "schema"}
    except (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, OSError) as e:
        doc["answers"] = {q: {"verdict": "UNTESTED", "why": f"{type(e).__name__}: {e}"} for q in QUESTIONS}
    doc["verdict"] = doc["answers"][QUESTIONS[0]]["verdict"]
    return doc


# ---- time -------------------------------------------------------------------------------------------------------------
def price(job, runs):
    """Seconds to set aside before starting ``job``: the slowest run so far with a margin. The second question's first run sets
    aside the average run for all that question takes short of an extra step size (its grid, its two later replicates, and those
    of the per-expert design that have not run), so that it is not started and left unfinished."""
    if not runs:
        return FIRST_S
    walls = [r["wall_s"] for r in runs.values()]
    if job != name(QUESTIONS[1], GRID[0], 1):
        return SPARE * max(walls)
    later = len(SEEDS) - 1
    own = sum(parse(j)[0] == "own" and parse(j)[2] > 1 for j in runs)
    return SPARE * st.fmean(walls) * (len(GRID) + later + later - own)


def patience(runs):
    """The longest a run may take: one that hangs must not use up the time of all the others."""
    return max([FIRST_S, *(3 * r["wall_s"] for r in runs.values())])


def exit_code(doc):
    """0 only when the lane's own question has an answer and no stage failed."""
    return 0 if doc["verdict"] in ANSWERS and "failed" not in doc else 3


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("evidence", type=Path)
    result = reduce_dir(p.parse_args().evidence)
    print(json.dumps(result, indent=1, sort_keys=True, allow_nan=False))
    sys.exit(exit_code(result))

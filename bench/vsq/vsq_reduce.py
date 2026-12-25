# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""VSQ's settings, its two gates and its verdict (VSQ-PREREG.md). Standard library only.

The verdict reads eight differences, one a pair: the test score of the model trained with the speed settings minus that of the model trained without them, in points."""

import json
import math
import random
import statistics
import sys
from pathlib import Path

import vsq_data as D

ARMS = ("plain", "fast")                                 # plain: one expert after another, no speed setting. fast: today's defaults and keep_layers_under_gb
SEEDS, PILOT_SEED = tuple(range(21, 29)), 20
STEPS, READ_AT, ROWS_A_STEP = 100, (50, 100), 8          # the pilot reads both steps; a pair reads the last one only
MARGIN, GAIN = 2.5, 20.0                                 # points
T95 = 1.8945786                                          # Student's t, 95 % one-sided, seven degrees of freedom
DRAWS, DRAW_SEED = 4000, 1                               # of the second interval
KEEP_GB, SLOW_STEP_S = 24.0, 30.0                        # above this many seconds a step of the plain arm the pilot stops
FIRST_PAIR_S, RESERVE_S = 4200, 180                      # a pair whose plain step takes the 30 s that the pilot allows; and what the end of a run needs
FORMS = ("short", "full")                                # the prompt that is trained on, and the one that describes the task
SCHEMA = "vsq/1"


# What the machine installs and reads. None is not decided yet: the kit refuses to be staged while one is.
E4B_SHA = GNF4_SHA = None                                # the two releases that this lane asks about
TORCH, TRITON = "2.14.1+cu130", "3.7.1"
ITEMS_REPO, ITEMS_REVISION = "GEM/viggo", "c851cd5ff2ee92f0137fcf24014e37427a2d30b7"
ITEMS_SHA256 = {"train.csv": "39d4bf7ef5b7b78c1c137d05d461e779884ad08cf53e0ee6cf63c3653c5f8aae",
                "validation.csv": "c4d4b3b5075d84c1645cccd678e665e0d2a40226e3e9a383270a5c666006adbc",
                "test.csv": "020f24199655b4c6f9246123263d2c6d3ea01189046150153dcc6cf8b914037a"}
PLAN = "VSQ-PREREG.md"


def undecided():
    pins = {"E4B_SHA": E4B_SHA, "GNF4_SHA": GNF4_SHA, "ITEMS_REVISION": ITEMS_REVISION, **ITEMS_SHA256}
    return [k for k, v in pins.items() if not v]


class Void(Exception):
    pass


def require(ok, why):
    if not ok:
        raise Void(why)


def setup(arm):
    """The package's own setup of one arm. The two differ in the path of the experts and in the kept layers, and in nothing else."""
    require(arm in ARMS, f"no arm {arm!r}")
    same = dict(r=16, alpha=16, adapter_dtype="bf16", attention_adapter_dtype="fp32", attn_4bit=True, output_kept=False)
    return dict(same, expert_kernel="reference") if arm == "plain" else dict(same, expert_kernel="grouped_nf4", keep_layers_under_gb=KEEP_GB)


TRAINING = {"lr": 2e-4, "weight_decay": 0.001, "optimizer": "adamw_8bit", "warmup": 5, "schedule": "linear to zero", "clip": 1.0}


def order(k):
    """Which arm of pair ``k`` (from 0) trains first."""
    return ARMS if k % 2 == 0 else ARMS[::-1]


def rate(step):
    """The factor on the learning rate of step ``step`` (from 1)."""
    return step / TRAINING["warmup"] if step <= TRAINING["warmup"] else (STEPS - step + 1) / (STEPS - TRAINING["warmup"] + 1)


# ---- one reading ----------------------------------------------------------------------------------------------------
def percent(rows, what="right"):
    return 100.0 * sum(r[what] for r in rows) / len(rows)


def reading(doc, ids):
    """The rows of one reading, which has to hold every item once and in the frozen order."""
    require(doc.get("schema") == SCHEMA, "another schema")
    require([r["id"] for r in doc["rows"]] == list(ids), f"{doc.get('who')}: not the frozen items")
    require(all(isinstance(r[k], bool) for r in doc["rows"] for k in ("right", "strict", "parsed")), f"{doc.get('who')}: a row without its score")
    return doc["rows"]


def trained(doc, arm, seed):
    """Refuses a training that is not the arm's."""
    who = f"{arm}-{seed}"
    require(doc.get("schema") == SCHEMA and doc.get("arm") == arm and doc.get("seed") == seed, f"{who}: another training's record")
    require(doc["setup"] == setup(arm) and doc["training"] == TRAINING, f"{who}: other settings")
    require(len(doc["losses"]) == len(doc["step_s"]) == doc["steps"] == STEPS, f"{who}: not {STEPS} steps")
    require(all(isinstance(x, (int, float)) and math.isfinite(x) for x in doc["losses"]), f"{who}: a loss is not a number")
    require(doc["lr"] == [TRAINING["lr"] * rate(s) for s in range(1, STEPS + 1)], f"{who}: another learning rate")
    path = doc["path"]
    if arm == "plain":
        require(path["fused"] == 0 and path["kept_passes"] == 0, f"{who}: a speed setting was on")
    else:
        require(path["fused"] == path["stacks"] > 0, f"{who}: {path['fused']} of {path['stacks']} expert stacks took the fast path")
        require(path["kept_passes"] > 0, f"{who}: no layer was kept, so the setting was never tried")
    require(path["without_gradient"] == 0, f"{who}: {path['without_gradient']} adapters got no gradient")
    return doc


def a_pair(plain, fast, seed):
    """Refuses two trainings that differ in more than the settings."""
    for arm, doc in zip(ARMS, (plain, fast)):
        trained(doc, arm, seed)
    for what in ("start_sha256", "rows_sha256", "base_sha256", "text_tokens"):
        require(plain[what] == fast[what], f"seed {seed}: the two sides differ in {what}")
    require(plain["end_sha256"] != fast["end_sha256"] and plain["end_sha256"] != plain["start_sha256"] != fast["end_sha256"], f"seed {seed}: a side did not learn, or both are one file")


# ---- the gate before any pair ---------------------------------------------------------------------------------------
def pilot(untrained, plain):
    """Whether this task can answer the question. ``untrained`` and ``plain``: readings of the development items, the latter at the last step."""
    gain = percent(plain) - percent(untrained)
    return {"untrained": percent(untrained), "plain": percent(plain), "gain": gain, "serves": gain >= GAIN}


# ---- the verdict ----------------------------------------------------------------------------------------------------
def interval(diffs):
    """(mean, one-sided 95 % lower bound, upper bound) of the mean difference, over seeds."""
    require(len(diffs) == len(SEEDS), f"{len(diffs)} of {len(SEEDS)} pairs")
    mean, half = statistics.fmean(diffs), T95 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    return mean, mean - half, mean + half


def by_structure(pairs, structures):
    """The same bounds when the sentences are a sample too: pairs and whole structures are drawn again, the same ones on both sides. Printed, never the verdict."""
    groups = {}
    for i, s in enumerate(structures):
        groups.setdefault(s, []).append(i)
    sizes = [len(g) for g in groups.values()]
    moved = [[sum(f[i]["right"] - p[i]["right"] for i in g) for p, f in pairs] for g in groups.values()]
    rng, means = random.Random(DRAW_SEED), []
    for _ in range(DRAWS):
        seeds, picked = rng.choices(range(len(pairs)), k=len(pairs)), rng.choices(range(len(sizes)), k=len(sizes))
        means.append(100.0 * sum(moved[g][s] for g in picked for s in seeds) / len(pairs) / sum(sizes[g] for g in picked))
    means.sort()
    return means[int(0.05 * DRAWS)], means[int(0.95 * DRAWS) - 1]


KINDS = ("without_a_value", "the_rest")                    # the test items whose meaning training may share, and all others


def by_kind(rows, free):
    """The share that is right among the items of each kind. ``free``: for each item, whether its meaning has no value. Printed, never the verdict."""
    return {k: percent([r for r, x in zip(rows, free, strict=True) if x == (k == KINDS[0])]) for k in KINDS if (k == KINDS[0]) in free}


def verdict(diffs):
    mean, low, high = interval(diffs)
    word = "AS GOOD" if low > -MARGIN else "WORSE" if high < -MARGIN else "NOT DECIDED"
    return {"verdict": word, "mean": mean, "low": low, "high": high, "lower_within_the_margin": word == "AS GOOD" and high < 0}


SENTENCE = {
    "AS GOOD": "Trained with every speed setting, the model scores as well as without them, within 2.5 points.",
    "WORSE": "Trained with every speed setting, the model scores worse, by more than 2.5 points.",
    "NOT DECIDED": "These eight pairs do not decide it. That is no sign of a difference and no sign of none.",
    "INCOMPLETE": "The run stopped before its eight pairs, so there is no verdict.",
}


def reduce(pairs, base, structures, ids, free):
    """``pairs``: {seed: {"plain": (training, reading), "fast": (training, reading)}}; ``base``: readings of the untrained model by prompt. The page's numbers.
    ``structures``, ``ids`` and ``free`` (a meaning without a value) say of each test item what it is."""
    require(set(pairs) <= set(SEEDS), "a seed that the plan does not name")
    out, rows = {"schema": SCHEMA, "pairs": {}, "untrained": {k: percent(reading(d, ids)) for k, d in base.items()}}, []
    bases = set()
    for seed in SEEDS:
        if seed not in pairs:
            continue
        side = pairs[seed]
        a_pair(side["plain"][0], side["fast"][0], seed)
        bases.add(side["plain"][0]["base_sha256"])
        for arm in ARMS:
            require(side[arm][1]["adapter_sha256"] == side[arm][0]["end_sha256"], f"{arm}-{seed}: the reading is of another adapter")
        p, f = (reading(side[arm][1], ids) for arm in ARMS)
        rows.append((p, f))
        out["pairs"][seed] = {arm: {k: percent(r, k) for k in ("right", "strict", "parsed")} for arm, r in zip(ARMS, (p, f))}
        out["pairs"][seed]["by_kind"] = {arm: by_kind(r, free) for arm, r in zip(ARMS, (p, f))}
        out["pairs"][seed].update(difference=percent(f) - percent(p), only_plain=sum(a["right"] > b["right"] for a, b in zip(p, f)), only_fast=sum(b["right"] > a["right"] for a, b in zip(p, f)),
                                  step_s={arm: statistics.median(side[arm][0]["step_s"]) for arm in ARMS}, peak_gb={arm: side[arm][0]["peak_gb"] for arm in ARMS})
    require(len(bases) <= 1, "the pairs started from different base models")
    if len(rows) < len(SEEDS):
        return dict(out, verdict="INCOMPLETE", sentence=SENTENCE["INCOMPLETE"], done=len(rows))
    require(set(base) == set(FORMS), "the untrained model's test reading is missing")
    out.update(verdict([d["difference"] for d in out["pairs"].values()]), done=len(rows))
    out["new_sentences"] = by_structure(rows, structures)
    untrained = {form: by_kind(reading(d, ids), free) for form, d in base.items()}
    side = {arm: {k: statistics.fmean(d["by_kind"][arm][k] for d in out["pairs"].values()) for k in untrained[FORMS[0]]} for arm in ARMS}
    out["by_kind"] = {k: {"items": list(free).count(k == KINDS[0]), "untrained": {form: untrained[form][k] for form in FORMS}, "plain": side["plain"][k], "fast": side["fast"][k],
                          "difference": side["fast"][k] - side["plain"][k]} for k in side["plain"]}
    out["sentence"] = SENTENCE[out["verdict"]] + (" It is a little lower, though: the whole interval is below zero." if out["lower_within_the_margin"] else "")
    out["plain_gain"] = statistics.fmean(d["plain"]["right"] for d in out["pairs"].values()) - max(out["untrained"].values())
    return out


# ---- the files of a run ---------------------------------------------------------------------------------------------
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def from_folders(folders, items):
    """The numbers of a run, from the folder of each machine it had. A pair counts when both of its trainings and both of its readings are in one folder.
    Each pair names its machine by its place in ``machines``, from 1; what the door read of a machine stands beside the folder, in draws/box.json."""
    pairs, base, machine, machines = {}, {}, {}, []
    for folder in map(Path, folders):
        door = folder.parent / "draws" / "box.json"
        machines.append(read(door) if door.exists() else None)
        for seed in SEEDS:
            files = {arm: (folder / f"train-{arm}-{seed}.json", folder / f"read-{arm}-{seed}.json") for arm in ARMS}
            if all(f.exists() for two in files.values() for f in two):
                require(seed not in pairs, f"seed {seed} is there twice")
                pairs[seed], machine[seed] = {arm: tuple(read(f) for f in two) for arm, two in files.items()}, len(machines)
        for form in FORMS:
            if (f := folder / f"read-untrained-{form}.json").exists() and form not in base:
                base[form] = read(f)
    out = reduce(pairs, base, [it["structure"] for it in items], [it["id"] for it in items], [D.label(it["meaning"]) for it in items])
    for seed, pair in out["pairs"].items():
        pair["machine"] = machine[seed]
    return dict(out, machines=machines)


def fits(left_s, pairs_s):
    """Whether one more pair fits: a tenth more than the slowest so far, or for the first one what the plan's price assumes."""
    return left_s > RESERVE_S + (1.1 * max(pairs_s) if pairs_s else FIRST_PAIR_S)


if __name__ == "__main__":
    print(json.dumps(from_folders(sys.argv[2:], read(sys.argv[1])["test"]), indent=1))

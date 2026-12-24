# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""RSM's registered constants and its verdict, from the evidence directory alone (RSM-PREREG.md). Standard library only.

Every process of the box writes ``events/<name>.jsonl`` as it goes; ``processes.jsonl`` holds each exit code, ``measure.json`` the
squared distances of the final adapters tensor by tensor, ``pins.json`` what was installed. Every gate fails closed."""
import json
import math
import re
import statistics
import sys
from pathlib import Path

SCHEMA = "rsm/1"
MODEL, REVISION = "allenai/OLMoE-1B-7B-0924", "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
CONFIG_SHA256 = "3643aa880d2f1c9b418156269ae791c73e5612d6b6b6fde0724d927cf89b6335"
DATA, DATA_REVISION = "tatsu-lab/alpaca", "dce01c9b08f87459cf36a430d809084718273017"
DATA_FILE = "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
DATA_SHA256 = "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"
GNF4_SHA = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"
VERSIONS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "datasets": "5.2.0"}
CODE = {"train.py": "ae82a3d01b783a960a908b3a0680a18418c6752f7fe49c687c2aaddc91a72937",       # the change under test
        "resume.py": "f689e620a7c110e0dc9ada72f611dde0f30fc8650823541c09ea3163678060c1"}
DROPOUT, HELD_OUT = 0.1, 8
MIN_CARD_GIB, MIN_CUDA_STATES = 22, 1
MAX_CARD_GIB = 33

STEPS, ACCUM, SAVE_EVERY, N_TRAIN = 24, 2, 4, 160
SETTINGS = {"SEED": "0", "STEPS": str(STEPS), "GRAD_ACCUM": str(ACCUM), "SAVE_EVERY": str(SAVE_EVERY), "N_TRAIN": str(N_TRAIN),
            "SEQ": "192", "TOKEN_BUDGET": "1024", "EVAL_EVERY": "8", "LR": "2e-4", "R": "8", "ALPHA": "16", "DO_GEN": "0"}
PATHS = {"stock": {}, "det": {"FAST_TRAIN": "1", "E4B_TRAIN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}}
REFUSED_LR = "3e-4"

# name: (path, the process whose snapshot it resumes, the snapshot's step, where it is killed). A kill is (step, micro-batch):
# just before that micro-batch is handed out, or (step, "save"): halfway through writing the snapshot of that step.
ARMS = {
    "W1": ("stock", None, 0, None), "W2": ("stock", None, 0, None),
    "A1": ("stock", None, 0, (6, 2)), "REFUSE": ("stock", "A1", 4, None), "A2": ("stock", "A1", 4, None),
    "X": ("stock", "A1", 4, None),
    "B1": ("stock", None, 0, (20, "save")), "B2": ("stock", "B1", 16, None),
    "D1": ("det", None, 0, None), "D2": ("det", None, 0, None), "E1": ("det", None, 0, (14, 2)), "E2": ("det", "E1", 12, None),
}
FINAL = {"stock": ("W1", "W2", "A2", "B2", "X"), "det": ("D1", "D2", "E2")}
CAP, RATIO, LOSS_RATIO = 0.5, 1.5, 3.0

HEX = re.compile(r"[0-9a-f]{64}")
DIGESTS = ("weights", "optimizer", "schedule", "rng_cpu", "rng_cuda")
COUNTS, NUMBERS = ("step", "rows", "budget", "tokens"), ("ema", "best", "eval_before")


class Void(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Void(why)


def number(x, low=None):
    return type(x) in (int, float) and math.isfinite(x) and (low is None or x >= low)


def _pairs(pairs):
    require(len({k for k, _ in pairs}) == len(pairs), "a JSON object repeats a key")
    return dict(pairs)


def _constant(name):
    raise Void(f"{name} in the evidence")


def parse(text):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)


def lines(path):
    text = Path(path).read_text(encoding="utf-8")
    require(text.endswith("\n"), f"{Path(path).name}: cut short")
    return [parse(x) for x in text.splitlines()]


def pairs_of(path):
    """The pairs of finished runs whose final adapters are compared, the two whole runs first."""
    f = FINAL[path]
    return [(a, b) for i, a in enumerate(f) for b in f[i + 1:]]


def state(s, step, who):
    require(isinstance(s, dict) and set(s) == {*DIGESTS, *COUNTS, *NUMBERS}, f"{who}: a state's fields")
    require(all(isinstance(s[k], str) and HEX.fullmatch(s[k]) for k in DIGESTS), f"{who}: a state's digest")
    require(all(type(s[k]) is int and s[k] >= 0 for k in COUNTS) and s["step"] == step, f"{who}: a state's step or counts")
    require(all(number(s[k]) or (s[k] is None and k != "eval_before") for k in NUMBERS), f"{who}: a state's numbers")
    return s


def path_of(s):
    """A state without the held-out losses. They steer nothing, and equal weights need not give equal ones on CUDA."""
    return {k: v for k, v in s.items() if k not in ("best", "eval_before")}


def process(out, name):
    """One process's events, checked against what the registration says it does."""
    path, source, first, kill = ARMS[name]
    ev = lines(out / "events" / f"{name}.jsonl")
    require(ev and all(isinstance(e, dict) for e in ev), f"{name}: no events")
    kinds = [e.get("kind") for e in ev]
    of = {k: [e for e in ev if e.get("kind") == k] for k in ("start", "restore", "begin", "batch", "loss", "save", "kill", "end", "refused")}
    require(sum(map(len, of.values())) == len(ev), f"{name}: an unregistered event {sorted(set(map(str, kinds)) - set(of))}")
    start = of["start"][0] if len(of["start"]) == 1 and kinds[0] == "start" else {}
    want = {**SETTINGS, **PATHS[path], **({"LR": REFUSED_LR} if name == "REFUSE" else {})}
    require(start.get("name") == name and start.get("settings") == want and start.get("resumes") is bool(source)
            and start.get("code") == CODE and isinstance(start.get("token"), str) and re.fullmatch(r"[0-9a-f]{32}", start["token"]),
            f"{name}: its start is not the registered one")
    got = {"token": start["token"], "events": of}
    if name == "REFUSE":
        require(kinds == ["start", "refused"], "REFUSE: events")
        return dict(got, refused=of["refused"][0])
    last = kill[0] if kill else STEPS                                # the step the process was in when it ended
    micros = (last - first) * ACCUM - (0 if not kill or kill[1] == "save" else ACCUM - kill[1] + 1)
    saves = [s for s in range(first + SAVE_EVERY, last + 1, SAVE_EVERY) if not (kill and s == last)]
    body = []
    for i in range(micros):
        body += ["batch", "loss"]
        if (i + 1) % ACCUM == 0 and first + (i + 1) // ACCUM in saves:
            body.append("save")
    require(kinds == ["start"] + ["restore"] * bool(source) + ["begin"] + body + ["kill" if kill else "end"],
            f"{name}: its events are not the registered sequence")
    require(all(e.get("i") == i and isinstance(e.get("sha256"), str) and HEX.fullmatch(e["sha256"]) and type(e.get("rows")) is int
                and e["rows"] > 0 for i, e in enumerate(of["batch"])), f"{name}: a batch")
    require(all(number(e.get("loss")) for e in of["loss"]), f"{name}: a loss")
    b = of["begin"][0]
    require(b.get("dropout") == DROPOUT and type(b.get("tensors")) is int and b["tensors"] > 0 and isinstance(b.get("base"), str)
            and HEX.fullmatch(b["base"]) and type(b.get("cuda_states")) is int and b["cuda_states"] >= MIN_CUDA_STATES
            and type(b.get("train_rows")) is int and 0 < b["train_rows"] <= N_TRAIN, f"{name}: what it began with")
    micro = [e["loss"] for e in of["loss"]]
    got.update(begin=b, live=state(b.get("state"), first, name), batches=[e["sha256"] for e in of["batch"]], first=first,
               loss={first + 1 + k: sum(micro[k * ACCUM:(k + 1) * ACCUM]) / ACCUM for k in range(len(micro) // ACCUM)},
               saves={s: state(e.get("state"), s, name) for s, e in zip(saves, of["save"])})
    require(all(e.get("written") is True and number(e.get("seconds"), 0) and type(e.get("bytes")) is int and e["bytes"] > 0
                and all(type(e.get(k)) is int and e[k] >= 0 for k in ("peak_before", "peak_after")) for e in of["save"]),
            f"{name}: a snapshot was not written, or its record")
    if source:
        got["file"] = state(of["restore"][0].get("state"), first, name)
    if kill:
        require(of["kill"][0].get("at") == list(kill), f"{name}: killed somewhere else")
    else:
        e = of["end"][0]
        require(e.get("adapter") == got["saves"][STEPS]["weights"], f"{name}: the final adapter is not the last step's")
        require(type(e.get("peak")) is int and number(e.get("seconds"), 0), f"{name}: its end")
    return got


def exits(out, names):
    rows = lines(out / "processes.jsonl")
    require(all(isinstance(r, dict) and type(r.get("rc")) is int and number(r.get("seconds"), 0) for r in rows), "processes.jsonl: a row")
    require(all(r.get("name") in ARMS for r in rows), "processes.jsonl: an unregistered process")
    require([r["name"] for r in rows if r["name"] in names] == list(names), "processes.jsonl: a process is missing or repeated")
    for r in rows:
        if r["name"] in names:
            want = 137 if ARMS[r["name"]][3] else 1 if r["name"] == "REFUSE" else 0
            require(r["rc"] == want, f"{r['name']} exited {r['rc']}, not {want}")
    return {r["name"]: r["seconds"] for r in rows if r["name"] in names}


def distances(out, path, runs):
    """Relative L2 distances of the final adapters: over the whole first run's own change since its first step."""
    doc = parse((out / "measure.json").read_text(encoding="utf-8"))
    part = doc["paths"][path]
    require(set(part) == {"adapters", "init", "update", "pairs"} and set(part["adapters"]) == set(FINAL[path]), f"{path}: measure.json")
    first = FINAL[path][0]
    require(part["init"] == runs[first]["live"]["weights"], f"{path}: measured from another start")
    require(all(part["adapters"][a] == runs[a]["saves"][STEPS]["weights"] for a in FINAL[path]), f"{path}: another adapter was measured")
    names = set(part["update"])

    def total(row):
        require(isinstance(row, dict) and set(row) == names and all(number(v, 0) for v in row.values()), f"{path}: a distance")
        return math.fsum(row.values())
    require(len(names) == runs[first]["begin"]["tensors"], f"{path}: not every trained tensor was measured")
    base = total(part["update"])
    require(base > 0, f"{path}: nothing was trained")
    require(set(part["pairs"]) == {f"{a}-{b}" for a, b in pairs_of(path)}, f"{path}: the pairs measured")
    d = {}
    for a, b in pairs_of(path):
        d[a, b] = d[b, a] = math.sqrt(total(part["pairs"][f"{a}-{b}"]) / base)
        require((d[a, b] == 0) == (part["adapters"][a] == part["adapters"][b]), f"{path}: {a}-{b} disagrees with the digests")
    return d


def loss_rms(a, b, after):
    steps = range(after + 1, STEPS + 1)
    return math.sqrt(sum((a["loss"][s] - b["loss"][s]) ** 2 for s in steps) / len(steps))


def lost_step(out, name):
    """A resumed process that went on from another step trains another number of steps, so its events cannot be the registered ones."""
    rows = lines(out / "events" / f"{name}.jsonl")
    require(rows[0]["name"] == name, f"{name}: another process's file")
    states = [(e["kind"], e.get("state")) for e in rows if isinstance(e, dict) and e.get("kind") in ("restore", "begin")]
    return [f"{name}: step of its {kind} is {s['step']}, not {ARMS[name][2]}" for kind, s in states
            if isinstance(s, dict) and type(s.get("step")) is int and s["step"] != ARMS[name][2]]


def refusal(runs):
    r = runs["REFUSE"]["refused"]
    text, before, after = r.get("message"), r.get("before"), r.get("after")
    require(isinstance(text, str) and type(r.get("loaded")) is bool and isinstance(before, dict) and before and isinstance(after, dict), "REFUSE")
    want = ["RESUME_FROM is from a different run:", f"  setting LR: snapshot {float(SETTINGS['LR'])!r}, this run {float(REFUSED_LR)!r}"]
    bad = []
    if text.splitlines() != want:
        bad.append("a changed LR was not refused by name")
    if r["loaded"] or before != after:
        bad.append("the refused run loaded the model or changed a file")
    return bad


def read_path(out, path):
    """One path's reading: its two whole runs, its resumed ones, and what the comparison says."""
    names = [n for n, a in ARMS.items() if a[0] == path]
    seconds = exits(out, names)
    one, two = FINAL[path][:2]
    resumed = [n for n in FINAL[path][2:] if n != "X"]
    fresh = {n: process(out, n) for n in names if ARMS[n][1] is None}      # first: after a snapshot the box could not write, the step
    lost = [why for n in resumed for why in lost_step(out, n)]            # a resume rightly takes is another one, and that is VOID
    if lost:
        return {"read": "BROKEN", "why": lost}
    runs = {n: fresh[n] if n in fresh else process(out, n) for n in names}
    whole = runs[one]
    bad = refusal(runs) if path == "stock" else []
    for n, r in runs.items():
        if n == "REFUSE":
            continue
        require(all(r["begin"][k] == whole["begin"][k] for k in ("train_rows", "tensors", "cuda_states")), f"{n} and {one}: another setup")
        if ARMS[n][1] is None:                                        # started from nothing: the same start, base and rows
            require(path_of(r["live"]) == path_of(whole["live"]) and r["live"]["rows"] == 0, f"{n} and {one} did not start alike")
            require(r["begin"]["base"] == whole["begin"]["base"], f"{n} and {one}: a reload did not give the same frozen base")
            require(r["batches"] == whole["batches"][:len(r["batches"])], f"{n} and {one} were fed different batches")
            rng = [(s["rng_cpu"], s["rng_cuda"]) for s in r["saves"].values()]
            require(len(set(rng)) == len(rng), f"{n}: dropout drew nothing, so the random states were not tested")
    for n in resumed:
        r, src = runs[n], runs[ARMS[n][1]]
        held = src["saves"][r["first"]]
        for what, s in (("the file", r["file"]), ("the resumed run", r["live"])):
            bad += [f"{n}: {k} of {what} is not what was saved" for k in held if s[k] != held[k]]
        if r["begin"]["base"] != src["begin"]["base"]:
            bad.append(f"{n}: trains on another frozen base")
        if r["batches"] != whole["batches"][r["first"] * ACCUM:]:
            bad.append(f"{n}: was not fed the batches the whole run was")
    end = {n: path_of(runs[n]["saves"][STEPS]) for n in FINAL[path]}
    d = distances(out, path, runs)
    doc = {"distance": {f"{a}-{b}": d[a, b] for a, b in pairs_of(path)}, "seconds": seconds,
           "rows_into_the_pass": {n: runs[n]["live"]["rows"] % runs[n]["begin"]["train_rows"] for n in resumed},
           "first_difference": next((s for s in whole["saves"] if path_of(whole["saves"][s]) != path_of(runs[two]["saves"][s])), None)}
    snaps = [e for r in runs.values() for e in r["events"]["save"]]
    doc["snapshot"] = {"median_s": statistics.median(e["seconds"] for e in snaps), "max_s": max(e["seconds"] for e in snaps),
                       "max_bytes": max(e["bytes"] for e in snaps),
                       "max_peak_rise": max(e["peak_after"] - e["peak_before"] for e in snaps)}
    doc["peak_bytes"] = {n: runs[n]["events"]["end"][0]["peak"] for n in FINAL[path]}
    same = end[one] == end[two]
    if same:
        bad += [f"{n}: the two whole runs end bit for bit alike and it does not" for n in resumed if end[n] != end[one]]
    if bad:                                                           # before the control: it resumes too, so a fault in every resume is in it
        return dict(doc, read="BROKEN", why=bad)
    if path == "stock":                                               # the control must be what it is said to be
        x = runs["X"]
        require({**x["live"], "rows": 0} == {**runs["A1"]["saves"][4], "rows": 0} and x["live"]["rows"] == 0
                and x["batches"] == whole["batches"][:len(x["batches"])], "X is not the registered control")
    if same:
        if path == "stock" and end["X"]["weights"] == end[one]["weights"]:
            return dict(doc, read="UNTESTED", why=["the control ends like the whole runs"])
        return dict(doc, read="IDENTICAL")
    if path == "det":
        return dict(doc, read="UNTESTED", why=["two whole runs in the deterministic mode differ"])
    floor = d[one, two]
    noise = {n: loss_rms(whole, runs[two], runs[n]["first"]) for n in resumed}
    doc["ratio"] = {n: max(d[n, one], d[n, two]) / floor if floor else None for n in resumed}
    doc["control_ratio"] = min(d["X", one], d["X", two]) / floor if floor else None
    doc["loss_rms"] = {n: {"whole": noise[n], one: loss_rms(runs[n], whole, runs[n]["first"]),
                           two: loss_rms(runs[n], runs[two], runs[n]["first"])} for n in resumed}
    if not floor or not all(noise.values()):
        return dict(doc, read="UNTESTED", why=["the whole runs differ, but not in their adapters or losses"])
    doc["loss_ratio"] = {n: max(doc["loss_rms"][n][w] for w in (one, two)) / noise[n] for n in resumed}
    if floor > CAP:
        return dict(doc, read="UNTESTED", why=[f"the two whole runs are {floor:.3f} apart, above {CAP}"])
    if doc["control_ratio"] <= RATIO:
        return dict(doc, read="UNTESTED", why=["the control, resumed at the wrong rows, is not seen"])
    far = [n for n in resumed if doc["ratio"][n] > RATIO or doc["loss_ratio"][n] > LOSS_RATIO]
    return dict(doc, read="NOT_CLOSE", why=[f"{n} is further from the whole runs than the bars allow" for n in far]) if far \
        else dict(doc, read="CLOSE")


def pins(out):
    doc = parse((out / "pins.json").read_text(encoding="utf-8"))
    require(doc.get("versions") == VERSIONS and doc.get("gnf4") == GNF4_SHA and doc.get("code") == CODE
            and doc.get("config_sha256") == CONFIG_SHA256 and doc.get("revision") == REVISION and doc.get("data_sha256") == DATA_SHA256,
            "pins.json: a pin differs")
    require(isinstance(doc.get("e4b"), str) and re.fullmatch(r"[0-9a-f]{40}", doc["e4b"]) and doc["e4b"] == doc.get("e4b_asked"),
            "pins.json: the installed commit is not the one asked for")
    require(isinstance(doc.get("card"), str) and number(doc.get("card_gib"), MIN_CARD_GIB) and doc["card_gib"] <= MAX_CARD_GIB,
            "pins.json: the card")
    return {"e4b": doc["e4b"], "card": doc["card"]}


def whose(out):
    """Every evidence file belongs to one registered process, and no two files to the same one. A file of the fused path that cannot be
    read has made that path VOID already, and leaves the verdict to the reference path."""
    files = sorted(out.joinpath("events").iterdir())
    require(all(p.suffix == ".jsonl" and p.stem in ARMS for p in files), "events: an unregistered file")
    tokens = []
    for p in files:
        try:
            tokens.append(lines(p)[0]["token"])
        except (LookupError, TypeError, ValueError):
            require(ARMS[p.stem][0] == "det", f"{p.name}: no token")
    require(len(set(tokens)) == len(tokens), "one process's evidence stands for two")
    return {}


def started(out, names):
    return {n: 1 for n in names if any(isinstance(r, dict) and r.get("name") == n for r in lines(out / "processes.jsonl"))}


def attempt(fn, *args):
    try:
        return fn(*args)
    except (LookupError, TypeError, ValueError, AttributeError, ArithmeticError, OSError) as e:
        return {"read": "VOID", "why": [f"{type(e).__name__}: {e}"]}


def reduce(out):
    out = Path(out)
    doc = {"schema": SCHEMA, "run": attempt(pins, out)}
    if doc["run"].get("read") == "VOID":
        return dict(doc, verdict="VOID")
    doc["stock"] = attempt(read_path, out, "stock")
    det = [n for n, a in ARMS.items() if a[0] == "det"]
    if any((out / "events" / f"{n}.jsonl").exists() for n in det) or attempt(started, out, det):
        doc["det"] = attempt(read_path, out, "det")
    else:
        doc["det"] = {"read": "UNTESTED", "why": ["not run: too little time was left"]}
    reads = {doc["stock"]["read"], doc["det"]["read"]}
    seen = attempt(whose, out)
    if doc["stock"]["read"] == "VOID" or seen.get("read") == "VOID":
        doc["why"] = seen.get("why", doc["stock"].get("why"))
        verdict = "VOID"
    elif "BROKEN" in reads:
        verdict = "BROKEN"
    else:
        verdict = {"CLOSE": "RESUMES", "IDENTICAL": "RESUMES"}.get(doc["stock"]["read"], doc["stock"]["read"])
    return dict(doc, verdict=verdict)


if __name__ == "__main__":
    result = reduce(sys.argv[1])
    print(json.dumps(result, indent=1, sort_keys=True))

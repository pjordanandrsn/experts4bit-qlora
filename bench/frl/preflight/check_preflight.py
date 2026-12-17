# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's GPU pre-flight (FRL-PREREG.md, Stage 0; a shake, never a reading): what the shake's run must show.

    python check_preflight.py PF_DIR     # PF_DIR holds routes-<family>/ and steps-mixtral/ as frl_run_preflight.sh leaves them

Every box directory is read with FRL's own reducer, frl_reduce.py, changed in one place: the family block a receipt must
carry has the stand-in's hidden width (build_tiny.HIDDEN) where the copied family table has the checkpoint's. Nothing
else moves, so every other binding check, the switch's included, is the box's.

Required, per directory: every step exited 0 (rcs.txt: the stand-in's build or the arena's bake, and every process); every
receipt the registration names is written; every receipt binds. Part (a): both router variants read BINDS (or
C_NOT_REPEATING, which makes P1 UNTESTED, not VOID): each of R1, C1, R2 and C2 binds and R2 repeats R1. Part (b): each of
the sixteen processes binds, one set of adapters per seed among them.

Reported, never required: the verdicts on the stand-ins (P1 to P3, P5, P7, P8), the repeats, the lane's P4, P6 and
answers, and each process's time and CUDA peak.

One ``PREFLIGHT <box> OK|FAIL {...}`` line per directory, then ``PREFLIGHT ALL OK|FAIL``; exit 0 only when every directory
is OK. Writes PF_DIR/preflight.json and each directory's frl_verdict_standin.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = ("qwen3", "olmoe", "qwen36", "mixtral")
ROUTE_TAGS = [f"route_{arm}_{draw}_{v}" for v in "bf" for arm, draw in (("R", 1), ("C", 1), ("R", 2), ("C", 2))]
STEP_TAGS = ([f"step_{arm}_{v}_{s}_1" for s in (1689, 2711, 3733) for v in "bf" for arm in "RT"]
             + [f"step_{arm}_{v}_1689_2" for v in "bf" for arm in "RT"])
# The registered box each directory stands in for (the lane reducer reads boxes by these names).
BOX = {"routes-qwen3": "frl-qwen3-5090-1", "routes-olmoe": "frl-olmoe-5090-1", "routes-qwen36": "frl-qwen36-5090-1",
       "routes-mixtral": "frl-mixtral-l40s-1", "steps-mixtral": "frl-step-mixtral-l40s-1"}


def _module(name, *paths):
    path = next(p for p in paths if p.is_file())
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def standin_reducer():
    """frl_reduce.py (beside this file on the box, bench/frl/ in the tree), its family blocks read at the stand-in's
    hidden width."""
    fr = _module("frl_reduce_standin", HERE / "frl_reduce.py", HERE.parent / "frl_reduce.py")
    hidden = _module("build_tiny_standin", HERE / "build_tiny.py").HIDDEN
    real_table = fr._table

    def table(name, sub):
        mod = real_table(name, sub)
        expected = mod.expected_block
        mod.expected_block = lambda family, _expected=expected: dict(_expected(family), hidden=hidden)
        return mod

    fr._table = table
    return fr, hidden


def _pairs(path):
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            tag, _, value = line.partition(" ")
            out[tag] = value.strip()
    return out


def _text(path):
    return path.read_bytes().decode("utf-8") if path.is_file() else None


def check_routes(fr, d, family):
    rcs, times = _pairs(d / "rcs.txt"), _pairs(d / "times.txt")
    doc = fr.reduce_routes(fr.load_routes(d), _text(d / "rfm_family.env"))
    (d / "frl_verdict_standin.json").write_text(json.dumps(doc, indent=1) + "\n")
    written = sorted(p.stem for p in (d / "receipts").glob("route_*.json"))
    status = {v: (doc.get("variants") or {}).get(v, {}).get("status") for v in ("bf16", "fp32")}
    got = {"every step exited 0": all(rcs.get(t) == "0" for t in ["build_tiny"] + ROUTE_TAGS),
           "every receipt written": written == sorted(ROUTE_TAGS),
           "the staged family read": doc.get("family") == (None if family == "qwen3" else family),
           "every receipt binds": all(s in ("BINDS", "C_NOT_REPEATING") for s in status.values())}
    peaks = {}
    for t in ROUTE_TAGS:
        p = d / "receipts" / f"{t}.json"
        if p.is_file():
            mem = json.loads(p.read_text()).get("memory") or {}
            peaks[t] = round(mem["max_allocated_bytes"] / 2 ** 20, 1) if "max_allocated_bytes" in mem else None
    report = {"variants": status, "verdicts": doc.get("verdicts"), "local_flips": (doc.get("numbers") or {}).get(
        "local_flips"), "P1": (doc.get("numbers") or {}).get("P1"), "seconds": times, "cuda_peak_mib": peaks,
              "not_bound": [w for w in doc.get("run_void") or [] if "does not repeat" not in w][:8]}
    return got, report, doc


def check_steps(fr, d):
    rcs, times = _pairs(d / "rcs.txt"), _pairs(d / "times.txt")
    doc = fr.reduce_steps(fr.load_steps(d), _text(d / "htg_family.env"))
    (d / "frl_verdict_standin.json").write_text(json.dumps(doc, indent=1) + "\n")
    written = sorted(p.stem for p in (d / "receipts").glob("step_*.json"))
    binds = doc.get("binds") or {}
    got = {"every step exited 0": all(rcs.get(t) == "0" for t in ["bake"] + STEP_TAGS),
           "every receipt written": written == sorted(STEP_TAGS),
           "every receipt binds": len(binds) == len(STEP_TAGS) and all(binds.values())}
    peaks = {}
    for t in STEP_TAGS:
        p = d / "receipts" / f"{t}.json"
        if p.is_file():
            peaks[t] = round(json.loads(p.read_text()).get("peak_allocated_bytes", 0) / 2 ** 20, 1)
    numbers = doc.get("numbers") or {}
    report = {"verdicts": doc.get("verdicts"), "repeat": numbers.get("repeat"), "P5": numbers.get("P5"),
              "P7": numbers.get("P7"), "seconds": times, "cuda_peak_mib": peaks, "not_bound": (doc.get("run_void") or [])[:8]}
    return got, report, doc


def check(pf):
    pf = Path(pf)
    fr, hidden = standin_reducer()
    out, ok_all, boxes = {"hidden": hidden, "boxes": {}}, True, {}
    for name in [f"routes-{f}" for f in FAMILIES] + ["steps-mixtral"]:
        d = pf / name
        if not d.is_dir():
            got, report = {"the directory exists": False}, {}
        elif name.startswith("routes-"):
            got, report, _doc = check_routes(fr, d, name.split("-", 1)[1])
            boxes[BOX[name]] = d
        else:
            got, report, _doc = check_steps(fr, d)
            boxes[BOX[name]] = d
        ok = all(got.values())
        ok_all = ok_all and ok
        out["boxes"][name] = {"ok": ok, "required": got, "reported": report}
        yield f"PREFLIGHT {name} {'OK' if ok else 'FAIL'} " + json.dumps(
            {"failed": [k for k, v in got.items() if not v], **{k: report.get(k) for k in ("variants", "verdicts")
                                                                  if k in report}})
    lane = fr.reduce_lane(boxes) if boxes else {}
    out["lane"] = lane
    out["ok"] = ok_all
    (pf / "preflight.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    yield "PREFLIGHT lane (reported) " + json.dumps({"P4": (lane.get("P4") or {}).get("verdict"),
                                                     "P6": (lane.get("P6") or {}).get("verdict"),
                                                     "answers": lane.get("answers")})
    yield f"PREFLIGHT ALL {'OK' if ok_all else 'FAIL'}"


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    lines = list(check(argv[1]))
    for line in lines:
        print(line, flush=True)
    return 0 if lines[-1] == "PREFLIGHT ALL OK" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

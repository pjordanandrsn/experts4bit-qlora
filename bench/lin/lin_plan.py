# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's box plan (bench/lin/LIN-PREREG-AMENDMENT-1.md, section 5), from the pre-flight's receipt.

    python lin_plan.py receipts/lin_pre_s0_r16_normal.json [--out lin_plan.json] [--usd-per-hour 3.5] [--download-gb 80]

The pre-flight (``lin-pre-1``: one process at r = 16, ``normal``, ``SEED`` 0, ``STEPS`` 20, ``EVAL_EVERY`` 10) measures a
process's load time, step time and evaluation time (lin_measure.py's ``timing``: ``load_s`` is all of the process that
is neither an optimizer step nor an evaluation; the step and evaluation times are the means over the pre-flight's own).
The projection is T = load + 200 x step + 5 x eval per process, and the plan, fixed by the amendment:

* 12 T <= 5 h: THREE boxes, one per seed (run ids ``lin-s<seed>-h100nvl-<n>``);
* else 6 T <= 5 h: SIX boxes, each seed split by rank into {2, 4} and {8, 16} (``lin-s<seed>-r24-...``,
  ``lin-s<seed>-r816-...``), all three draws of a rank on one box;
* else STOP: a further amendment before any box.

Each box's deadline is 1.3 x its projected time, at most 6 h. A box's projected time is its processes' (12 T or 6 T)
and the pre-flight box's own time before its process (``box_setup_s``: the install, the checkout, both fetches), which
every box repeats. Two checks are printed beside the plan, and change nothing in it: the box's worst case at the given
rate and download (the launcher's rail is 15 USD), and whether the deadline leaves lin_run.sh's pre-install guard fit
room (a box with less refuses with 41). Standard library only; nothing here reads a prediction's number.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS, EVALS = 200, 5                     # T = load + 200 x step + 5 x eval (Amendment 1, section 5)
LIMIT_S = 5 * 3600                        # 12 T (or 6 T) at most 5 h
FACTOR, CAP_S = 1.3, 6 * 3600             # a box's deadline: 1.3 x its projected time, at most 6 h
RAIL_USD = 15.0
USD_PER_HOUR, DOWNLOAD_GB, USD_PER_GB = 3.5, 80, 0.02   # the house H100 NVL rate and the checkpoint's download
CARD = "h100nvl"
SEEDS = (0, 1, 2)
PREFLIGHT = {"schema": "lin-preflight/1", "rank": 16, "draw": "normal", "seed": 0, "STEPS": "20", "EVAL_EVERY": "10"}


def refusals(rec, rehearsal=False):
    """Why ``rec`` is not the pre-flight's receipt (empty: it is)."""
    why = []
    if rec.get("schema") != PREFLIGHT["schema"] or rec.get("preflight") is not True:
        why.append(f"not a {PREFLIGHT['schema']} receipt")
    arm = rec.get("arm", {})
    if (arm.get("rank"), arm.get("draw"), arm.get("seed")) != (PREFLIGHT["rank"], PREFLIGHT["draw"], PREFLIGHT["seed"]):
        why.append(f"not the pre-flight's arm: {arm}")
    env = rec.get("env", {})
    if not rehearsal and (env.get("STEPS"), env.get("EVAL_EVERY")) != (PREFLIGHT["STEPS"], PREFLIGHT["EVAL_EVERY"]):
        why.append(f"STEPS {env.get('STEPS')} and EVAL_EVERY {env.get('EVAL_EVERY')}, not 20 and 10")
    if rec.get("rehearsal") and not rehearsal:
        why.append("a rehearsal's receipt")
    if rec.get("error"):
        why.append(f"the process failed: {rec['error'][:120]}")
    t = rec.get("timing") or {}
    for k in ("load_s", "step_mean_s", "eval_mean_s"):
        v = t.get(k)
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0):
            why.append(f"timing.{k} is {v!r}")
    return why


def guard_fit_s(runner=HERE / "lin_run.sh"):
    """lin_run.sh's pre-install fit: (INSTALL_TO_GATE_S + NEED_PROC + RESERVE) x FIT_HEADROOM_PCT / 100 (None when the
    runner is not beside this file)."""
    if not Path(runner).is_file():
        return None
    text = Path(runner).read_text()
    v = {k: int(re.search(rf"^{k}=(\d+)", text, re.M).group(1))
         for k in ("INSTALL_TO_GATE_S", "NEED_PROC", "RESERVE", "FIT_HEADROOM_PCT")}
    return (v["INSTALL_TO_GATE_S"] + v["NEED_PROC"] + v["RESERVE"]) * v["FIT_HEADROOM_PCT"] // 100


def projection(timing):
    return timing["load_s"] + STEPS * timing["step_mean_s"] + EVALS * timing["eval_mean_s"]


def plan(rec, *, usd_per_hour=USD_PER_HOUR, download_gb=DOWNLOAD_GB, fit_s=None):
    """The amendment's plan from a pre-flight receipt (already checked)."""
    t = rec["timing"]
    T = projection(t)
    setup = t.get("box_setup_s")
    setup = float(setup) if isinstance(setup, (int, float)) and math.isfinite(setup) and setup >= 0 else 0.0
    out = {"T_s": T, "load_s": t["load_s"], "step_s": t["step_mean_s"], "eval_s": t["eval_mean_s"], "setup_s": setup,
           "twelve_T_h": 12 * T / 3600, "six_T_h": 6 * T / 3600, "boxes": []}
    if 12 * T <= LIMIT_S:
        out["outcome"], n, splits = "THREE", 12, [("", [2, 4, 8, 16])]
    elif 6 * T <= LIMIT_S:
        out["outcome"], n, splits = "SIX", 6, [("-r24", [2, 4]), ("-r816", [8, 16])]
    else:
        out["outcome"] = "STOP"
        out["why"] = "6 T > 5 h: a further amendment before any box (Amendment 1, section 5)"
        return out
    projected = setup + n * T
    deadline = min(FACTOR * projected, CAP_S)
    worst = round(deadline / 3600 * usd_per_hour + download_gb * USD_PER_GB, 2)
    for seed in SEEDS:
        for suffix, ranks in splits:
            out["boxes"].append({"run_id": f"lin-s{seed}{suffix}-{CARD}-1", "seed": seed, "ranks": ranks, "processes": n,
                                 "projected_s": projected, "deadline_s": deadline, "wallclock_h": deadline / 3600,
                                 "worst_usd": worst})
    out["rail"] = {"usd_per_hour": usd_per_hour, "download_gb": download_gb, "worst_usd": worst, "rail_usd": RAIL_USD,
                   "ok": worst <= RAIL_USD}
    out["guard_fit"] = {"fit_need_s": fit_s, "ok": None if fit_s is None else deadline >= fit_s}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("receipt")
    ap.add_argument("--out")
    ap.add_argument("--usd-per-hour", type=float, default=USD_PER_HOUR)
    ap.add_argument("--download-gb", type=float, default=DOWNLOAD_GB)
    ap.add_argument("--rehearsal", action="store_true", help="a rehearsal's pre-flight (never a plan for a box)")
    args = ap.parse_args(argv)
    rec = json.loads(Path(args.receipt).read_text())
    why = refusals(rec, args.rehearsal)
    if why:
        print("LIN_PLAN REFUSED: " + "; ".join(why), file=sys.stderr)
        return 2
    doc = plan(rec, usd_per_hour=args.usd_per_hour, download_gb=args.download_gb, fit_s=guard_fit_s())
    doc["rehearsal"] = bool(args.rehearsal)
    text = json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print("LIN_PLAN " + json.dumps({k: doc[k] for k in ("outcome", "T_s", "twelve_T_h", "six_T_h")}
                                   | {"wallclock_h": doc["boxes"][0]["wallclock_h"] if doc["boxes"] else None,
                                      "rail_ok": doc.get("rail", {}).get("ok"),
                                      "fit_ok": doc.get("guard_fit", {}).get("ok")}, sort_keys=True), flush=True)
    for line in ([] if doc["outcome"] == "STOP" or doc["rail"]["ok"] else
                 [f"LIN_PLAN RAIL: a box's worst case {doc['rail']['worst_usd']} USD at {args.usd_per_hour} USD/h is "
                  f"above {RAIL_USD} USD: needs an amendment"]) + \
            ([] if doc["outcome"] == "STOP" or doc["guard_fit"]["ok"] in (True, None) else
             [f"LIN_PLAN FIT: the deadline {doc['boxes'][0]['deadline_s']:.0f} s is below lin_run.sh's guard fit "
              f"{doc['guard_fit']['fit_need_s']} s: the box would refuse (41)"]):
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

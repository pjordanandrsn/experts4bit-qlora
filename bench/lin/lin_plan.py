# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's box plan (bench/lin/LIN-PREREG-AMENDMENT-1.md, section 5, as Amendment 2, section 2, replaces it), from
the pre-flight's receipt (Amendment 3, section 8: ``lin-pre-2``, on the fused expert path).

    python lin_plan.py receipts/lin_pre_s0_r16_normal.json [--out lin_plan.json] [--usd-per-hour 3.5] [--download-gb 80]

The pre-flight (``lin-pre-<n>``: one process at r = 16, ``normal``, ``SEED`` 0, ``STEPS`` 20, ``EVAL_EVERY`` 10) measures,
in lin_measure.py's ``timing``: ``load_s``, the process's time that is neither a training step nor an evaluation; the
mean step and evaluation times; and ``box_setup_s``, the box's time before its first process (install, tripwire,
download). Amendment 2's terms:

* T = load + 200 x step + 6 x eval per process (the trainer evaluates at steps 0, 50, 100, 150 and 200 and once at the
  end);
* a box running n processes has projected time setup + n T;
* a box's deadline is the smallest of 1.3 x its projected time, 6 h, and the time the launcher's 15 USD rail allows
  after the download; C is that cap divided by 1.3.

The plan: THREE boxes (one per seed, n = 12; run ids ``lin-s<seed>-h100nvl-<n>``) if setup + 12 T <= C; else SIX (each
seed split into ranks {2, 4} and {8, 16}, n = 6; ``lin-s<seed>-r24-...``, ``lin-s<seed>-r816-...``) if setup + 6 T <= C;
else TWELVE (one rank per box, n = 3; ``lin-s<seed>-r2-...`` to ``-r16-...``) if setup + 3 T <= C; else STOP, a further
amendment before any box. All three draws of a rank stay on one box in every tier. The lane's total worst case (the sum
of its boxes') is printed with the plan. The test ``setup + n T <= C`` is evaluated as 1.3 (setup + n T) <= min(6 h,
the rail's time), the same inequality without dividing by 1.3. Two checks are printed beside the plan and change nothing
in it: each box's worst case against the 15 USD rail, and whether its deadline leaves lin_run.sh's pre-install guard fit
room (a box with less refuses with 41). A receipt whose path block is not Amendment 3's fused expert path is refused
(section 7; the rule is lin_reduce.py's ``fused_path_problems``, beside this file on the box), rehearsal or not.
Standard library only; nothing here reads a prediction's number.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lin_reduce import fused_path_problems  # noqa: E402  (Amendment 3, section 7: one rule for the plan and the reducer)

STEPS, EVALS = 200, 6                     # T = load + 200 x step + 6 x eval (Amendment 2, section 2)
FACTOR, CAP_S = 1.3, 6 * 3600             # a box's deadline: 1.3 x projected, at most 6 h, at most the rail's time
RAIL_USD = 15.0
USD_PER_HOUR, DOWNLOAD_GB, USD_PER_GB = 3.5, 80, 0.02   # the house H100 NVL rate and the checkpoint's download
CARD = "h100nvl"
SEEDS = (0, 1, 2)
#: the tiers, in order: (outcome, processes per box, the run id's rank-set token and the box's ranks)
TIERS = (
    ("THREE", 12, (("", (2, 4, 8, 16)),)),
    ("SIX", 6, (("-r24", (2, 4)), ("-r816", (8, 16)))),
    ("TWELVE", 3, (("-r2", (2,)), ("-r4", (4,)), ("-r8", (8,)), ("-r16", (16,)))),
)
PREFLIGHT = {"schema": "lin-preflight/2", "rank": 16, "draw": "normal", "seed": 0, "STEPS": "20", "EVAL_EVERY": "10"}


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
    if (rec.get("env") or {}).get("FAST_TRAIN") != "1":
        why.append(f"the process ran with FAST_TRAIN={(rec.get('env') or {}).get('FAST_TRAIN')!r}, not 1 (Amendment 3)")
    why += fused_path_problems(rec.get("path"))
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


def rail_s(usd_per_hour, download_gb):
    """The time the 15 USD rail allows a box after its download, in seconds (0 when the download alone reaches it)."""
    return max(0.0, (RAIL_USD - download_gb * USD_PER_GB) / usd_per_hour * 3600)


def worst_usd(deadline_s, usd_per_hour, download_gb):
    return round(deadline_s / 3600 * usd_per_hour + download_gb * USD_PER_GB, 2)


def plan(rec, *, usd_per_hour=USD_PER_HOUR, download_gb=DOWNLOAD_GB, fit_s=None):
    """Amendment 2's plan from a pre-flight receipt (already checked)."""
    t = rec["timing"]
    T = projection(t)
    setup = t.get("box_setup_s")
    setup = float(setup) if isinstance(setup, (int, float)) and math.isfinite(setup) and setup >= 0 else 0.0
    limit = min(CAP_S, rail_s(usd_per_hour, download_gb))
    out = {"T_s": T, "load_s": t["load_s"], "step_s": t["step_mean_s"], "eval_s": t["eval_mean_s"], "evals": EVALS,
           "setup_s": setup, "C_s": limit / FACTOR, "rail_s": rail_s(usd_per_hour, download_gb), "boxes": [],
           "tiers": {name: setup + n * T for name, n, _ in TIERS}}
    for name, n, splits in TIERS:
        projected = setup + n * T
        if FACTOR * projected <= limit:                    # setup + n T <= C, without dividing by 1.3
            break
    else:
        out.update(outcome="STOP", lane_worst_usd=0.0,
                   why="setup + 3 T > C: a further amendment before any box (Amendment 2, section 2)")
        return out
    deadline = min(FACTOR * projected, CAP_S, rail_s(usd_per_hour, download_gb))
    worst = worst_usd(deadline, usd_per_hour, download_gb)
    for seed in SEEDS:
        for token, ranks in splits:
            out["boxes"].append({"run_id": f"lin-s{seed}{token}-{CARD}-1", "seed": seed, "ranks": list(ranks),
                                 "processes": n, "projected_s": projected, "deadline_s": deadline,
                                 "wallclock_h": deadline / 3600, "worst_usd": worst})
    out.update(outcome=name, lane_worst_usd=round(worst * len(out["boxes"]), 2))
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
    box = doc["boxes"][0] if doc["boxes"] else {}
    print("LIN_PLAN " + json.dumps({"outcome": doc["outcome"], "T_s": doc["T_s"], "C_s": doc["C_s"],
                                    "boxes": len(doc["boxes"]), "wallclock_h": box.get("wallclock_h"),
                                    "lane_worst_usd": doc["lane_worst_usd"], "rail_ok": doc.get("rail", {}).get("ok"),
                                    "fit_ok": doc.get("guard_fit", {}).get("ok")}, sort_keys=True), flush=True)
    print(f"LIN_PLAN TOTAL: the lane's worst case is {doc['lane_worst_usd']} USD over {len(doc['boxes'])} boxes "
          f"at {args.usd_per_hour} USD/h", flush=True)
    if doc["outcome"] != "STOP" and not doc["rail"]["ok"]:
        print(f"LIN_PLAN RAIL: a box's worst case {doc['rail']['worst_usd']} USD at {args.usd_per_hour} USD/h is above "
              f"{RAIL_USD} USD: needs an amendment", flush=True)
    if doc["outcome"] != "STOP" and doc["guard_fit"]["ok"] is False:
        print(f"LIN_PLAN FIT: the deadline {box['deadline_s']:.0f} s is below lin_run.sh's guard fit "
              f"{doc['guard_fit']['fit_need_s']} s: the box would refuse (41)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

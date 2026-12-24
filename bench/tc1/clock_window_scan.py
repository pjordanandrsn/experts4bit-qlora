"""The $0 evidence for bench/common/card_clock_timed.py: TC1's stored RTX 5090 training logs, each judged twice by card_clock.py's own
``clock`` mode at the 2700 MHz floor: over the whole log (TC1 amendment 83's reading) and over its seconds under load.

    python3 clock_window_scan.py STORE_RECEIPTS_DIR ../common/card_clock.py > clock_window_scan.json

- These logs carry no step stamps, so "under load" (nvidia-smi's GPU use >= 50 % in the same second) stands in for the timed steps.
- A log counts with at least 20 busy samples under load. The two readings are compared on the same logs.
- ``one_sided``: the boxes that ran both frameworks where the median over one side's draws clears the floor and the other side's does not.
  ``one_sided_every_draw`` is the stricter count, where a side passes only when every one of its draws does.
- Amendment 79's box is void for every statistic, so it is counted apart, by verdict only.
- It prints counts, clocks, power limits and lane run ids. No provider, machine, address or price is read or written.
"""
import collections
import glob
import importlib.util
import json
import os
import re
import statistics
import sys

ROOT, CC = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("card_clock", CC)
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
FLOOR, MIN_SAMPLES, LOAD_PCT, STOCK_W = 2700, 20, 50, 575
VOID_BOX = "tc1-5090-pos79-r1"


def loaded_seconds(path):
    """{epoch: GPU use %} from the vram log beside the clock log: ``EPOCH MiB, %, W``."""
    out = {}
    if os.path.exists(path):
        with open(path, errors="replace") as fh:
            for m in filter(None, (re.match(r"(\d+) [\d.]+, ([\d.]+), [\d.]+", ln) for ln in fh)):
                out[int(m[1])] = float(m[2])
    return out


def power_limit(run_dir):
    try:
        with open(os.path.join(run_dir, "forensics.txt"), errors="replace") as fh:
            m = re.search(r"([\d.]+) W", fh.read())
    except OSError:
        return None
    return float(m[1]) if m else None


def judged(rows):
    s = cc.summarize([r[1:] for r in rows])
    return s, cc.passes(s, FLOOR, min_busy=MIN_SAMPLES, mode="clock")[0]


logs, no_load, void = [], 0, collections.Counter()
for path in sorted(glob.glob(os.path.join(ROOT, "*", "tc1-5090-*", "tc1", "gpuclk_*.txt"))):
    run, arm, d = path.split(os.sep)[-3], os.path.basename(path)[7:-4], os.path.dirname(path)
    fw = next((f for f in ("e4b", "unsloth") if f"_{f}_" in arm), None)
    if fw is None:
        continue
    with open(path, errors="replace") as fh:
        rows = [r for r in map(cc.parse_gpuclk_line, fh) if r is not None]
    use = loaded_seconds(os.path.join(d, f"vram_{arm}.txt"))
    whole, whole_ok = judged(rows)
    under, under_ok = judged([r for r in rows if use.get(r[0], 0) >= LOAD_PCT])
    if whole["busy_samples"] < MIN_SAMPLES:
        continue
    if run == VOID_BOX:
        void["refused_whole" if not whole_ok else "passed_whole"] += 1
        void["refused_under_load" if not under_ok else "passed_under_load"] += 1
        continue
    if under["busy_samples"] < MIN_SAMPLES:
        no_load += 1
        continue
    logs.append({"run": run, "fw": fw, "whole": whole_ok, "load": under_ok, "whole_mhz": whole["sm_median"], "load_mhz": under["sm_median"],
                 "limit_w": power_limit(d)})

by_box = collections.defaultdict(lambda: collections.defaultdict(list))
for r in logs:
    by_box[r["run"]][r["fw"]].append(r)
both = {k: v for k, v in by_box.items() if v["e4b"] and v["unsloth"]}


def one_sided(key, every=False):
    out = {}
    for box, v in sorted(both.items()):
        mhz = {f: statistics.median(r[f"{key}_mhz"] for r in v[f]) for f in ("e4b", "unsloth")}
        failed = [f for f in mhz if (not all(r[key] for r in v[f]) if every else mhz[f] < FLOOR)]
        if len(failed) == 1:
            out[box] = {"refused": failed[0], **{f"{f}_mhz": round(m) for f, m in mhz.items()}}
    return out


def table(fw):
    r = [x for x in logs if x["fw"] == fw]
    return {"logs": len(r), "refused_whole_log": sum(not x["whole"] for x in r), "refused_under_load": sum(not x["load"] for x in r),
            "refused_whole_only": sum(x["load"] and not x["whole"] for x in r), "refused_under_load_only": sum(x["whole"] and not x["load"] for x in r)}


slow = collections.defaultdict(list)
for r in logs:
    if not r["load"]:
        slow[r["run"]].append(r)
limits = {k: next((r["limit_w"] for f in v.values() for r in f if r["limit_w"] is not None), None) for k, v in by_box.items()}
json.dump({
    "source": "the private receipt store's TC1 RTX 5090 training logs", "floor_mhz": FLOOR, "min_samples": MIN_SAMPLES,
    "under_load": f"GPU use >= {LOAD_PCT} % in the same second (a stand-in: these logs carry no step stamps)",
    "logs": len(logs), "boxes": len(by_box), "logs_with_under_20_loaded_samples": no_load, "e4b": table("e4b"), "unsloth": table("unsloth"),
    "boxes_with_both_frameworks": len(both), "one_sided_whole_log": one_sided("whole"), "one_sided_under_load": one_sided("load"),
    "one_sided_every_draw": {"whole_log": sorted(one_sided("whole", True)), "under_load": sorted(one_sided("load", True))},
    "refused_under_load_by_box": {k: {"logs": len(v), "of": sum(len(x) for x in by_box[k].values()), "limit_w": limits[k],
                                      "mhz": round(statistics.median(r["load_mhz"] for r in v))} for k, v in sorted(slow.items())},
    "boxes_below_stock_limit": {k: w for k, w in sorted(limits.items()) if w is not None and w < STOCK_W},
    "boxes_below_stock_limit_that_passed_every_draw_under_load": sum(w is not None and w < STOCK_W and k not in slow for k, w in limits.items()),
    "boxes_without_a_recorded_limit": sum(w is None for w in limits.values()),
    "amendment_79_box_apart": dict(sorted(void.items())),
}, sys.stdout, indent=1)
print()

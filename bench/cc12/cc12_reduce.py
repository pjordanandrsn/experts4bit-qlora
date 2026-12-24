# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CC12's verdict from one box's evidence folder (CC12-PREREG.md): python cc12_reduce.py DIR > verdict.json. Standard library only.

Each arm is read alone. FITS: it finished at the token budget it was asked for, with no out-of-memory, and never held more than
MAX_ALLOCATED. DOES_NOT_FIT says which of the three it was, and its step times are then not read. VOID: the evidence does not show the
registered run, and nothing is concluded. NOT_RUN: the box had no time for it."""
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]                # flat on the box, in the tree elsewhere
import card_clock_timed  # noqa: E402
import cc12_recipes as R  # noqa: E402


class Void(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Void(why)


def loads(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def pins(w):
    d = loads(w / "pins.json")
    need(d["versions"] == R.VERSIONS and d["gnf4"] == R.GNF4_SHA and d["package_sha256"] == R.PACKAGE_SHA256, "another install")
    need(d["card"] in R.CARDS.values() and R.MIN_CARD_GIB <= d["card_bytes"] / 2**30 <= R.MAX_CARD_GIB, "another card")
    need(loads(w / "plan.json") == loads(HERE / "cc12_steps.json"), "other micro-batches than the registered ones")
    return {k: d[k] for k in ("card", "card_bytes", "idle_mib", "link_gbps", "smi", "e4b", "gnf4", "package_sha256")}


def check_steps(name, steps, plan, whole_run):
    """Every step taken at the requested budget is the registered one, and went through the loop the arm names."""
    env, gate, listed = R.ARMS[name]["env"], R.chunk_from(name), plan["worst"][str(R.chunk_from(name))]
    timed, accum = R.WARM + R.ARMS[name]["timed"], R.settings(name)["GRAD_ACCUM"]
    want = [[i, plan["first"][i]] for i in range(timed)] + [[x["step"], x["micro_batches"]] for x in listed]
    need([s["i"] for s in steps] == list(range(len(steps))), "the steps are not numbered in order")
    need([[s["of"], s["micro_batches"]] for s in steps[:len(want)]] == want[:len(steps)], "a step is not the registered one")
    need(not whole_run or len(steps) == len(want) + R.ARMS[name]["spare"], f"{len(steps)} steps, not {len(want) + R.ARMS[name]['spare']}")
    for s in steps:
        need(math.isfinite(s["loss"]), f"step {s['i']}: the loss is {s['loss']}")
        if not s["i"]:
            continue                                                  # layer_major_step's first call also checks itself against the stock forward
        chunked = sum(r * w >= gate for r, w in s["micro_batches"])
        need(s["losses"] == {"chunked_calls": chunked, "small_calls": accum - chunked, "stock_calls": 0}, f"step {s['i']}: the losses {s['losses']}")
        # A pass brings every layer's experts once forward and once backward, less the one or two that are still there from the pass before.
        passes, n = 1 if env.get("LAYER_MAJOR") == "1" else accum, sum(s["copies"].values())
        need(passes * (2 * R.LAYERS - 2) <= n <= passes * 2 * R.LAYERS, f"step {s['i']}: {n} stagings of an expert layer in {passes} passes")


def clock(w, name, steps):
    """What the card did during the timed steps: recorded, never judged. The samples are the ones card_clock_timed takes for its rule."""
    windows, why = card_clock_timed.step_windows([{"i": k, "t": s["epoch"]} for k, s in enumerate(steps)], [s["wall_s"] * 1e3 for s in steps[:-1]])
    if windows is None:
        return {"read": False, "why": why}
    rows = []
    for line in (w / f"card_{name}.txt").read_text().splitlines():
        epoch, rest = line.split(" ", 1)
        f = [x.strip() for x in rest.split(",")]
        try:
            rows.append((int(epoch), float(f[0]), float(f[1]), float(f[2]), int(f[3], 16), float(f[5])))
        except (ValueError, IndexError):
            continue
    rows = card_clock_timed.timed_samples(rows, windows)
    if len(rows) < card_clock_timed.MIN_SAMPLES:
        return {"read": False, "why": f"{len(rows)} samples inside the timed steps"}
    seen = 0
    for r in rows:
        seen |= r[4]
    return {"read": True, "samples": len(rows), "sm_mhz_median": st.median(r[1] for r in rows), "mem_mhz_median": st.median(r[2] for r in rows),
            "temperature_max": max(r[3] for r in rows), "watts_median": st.median(r[5] for r in rows), "reasons_seen": hex(seen)}


def times(w, name, steps, events, plan):
    """Seconds a step over the timed steps, and the arithmetic of a whole run."""
    cfg = R.ARMS[name]
    timed = steps[R.WARM:R.WARM + cfg["timed"]]
    wall = [s["wall_s"] for s in timed]
    ready = next(e["t"] for e in events if e["kind"] == "ready")
    ev = [e["seconds"] for e in events if e["kind"] == "eval"]
    need(len(ev) == 2 and len(timed) == cfg["timed"], "not two evaluations around all the timed steps")
    scale = max(1.0, plan["padded_a_step"] / R.padded([s["micro_batches"] for s in timed]))      # the run's steps are larger: slower, never faster
    step, a_eval, n = st.mean(wall) * scale, st.mean(ev), plan["steps"]
    later = n // R.EVAL_EVERY + 1                                      # the evaluation before training is inside `ready`
    hours = (ready + n * step + later * a_eval) / 3600
    rows = plan["rows_a_step"] * (R.MAX_HOURS * 3600 - ready - a_eval) / (step + a_eval / R.EVAL_EVERY)
    return {"step_s_median": st.median(wall), "step_s_mean": st.mean(wall), "step_s_range": [min(wall), max(wall)], "timed_steps": len(wall),
            "load_and_setup_s": ready - ev[0], "eval_s": a_eval, "run_steps": n, "scaled_by": scale,
            "run_rows": round(plan["rows_a_step"] * n), "distinct_rows": plan["train_rows"],
            "run_evals": later + 1, "run_hours": hours, "rows_in_8_h": round(rows),
            "tokens_a_s": sum(s["tokens"] for s in timed) / sum(wall), "answer_tokens_a_s": sum(s["answer_tokens"] for s in timed) / sum(wall),
            "host": next((e for e in events if e["kind"] == "host"), None),
            "clock": clock(w, name, steps[R.WARM:R.WARM + cfg["timed"] + 1])}


def arm(w, name, procs, plans):
    env, plan = R.ARMS[name]["env"], plans[R.key(name)]
    need(len(procs) == 1, f"{len(procs)} processes")
    proc = procs[0]
    need(proc["idle_mib"] is not None and proc["idle_mib"] <= R.MAX_USED_MIB, f"{proc['idle_mib']} MiB of the card in use before the start")
    need(proc["rc"] != 124, "cut at its time limit")
    events = lines(w / "events" / f"{name}.jsonl")
    by = {k: [e for e in events if e["kind"] == k] for k in ("start", "fast", "ready", "step", "oom", "died", "end")}
    need(len(by["start"]) == 1, "no single start")
    s = by["start"][0]
    chunk = None if env.get("E4B_CHUNKED_LM_LOSS") == "1" else 1 << 30
    need((s["name"], s["settings"], s["steps"]) == (name, R.settings(name), R.steps_wanted(name, plans)), "other settings than the registered ones")
    need((s["fast"], s["layer_major"], s["offload"], s["attention"], s["experts"], s["allocator"], s["chunk"][1]) == (
        True, env.get("LAYER_MAJOR") == "1", True, True, True, None, chunk), "another recipe than the registered one")
    died = by["died"][0] if by["died"] else None
    memory = died is not None and died["out_of_memory"]
    need(memory or (proc["rc"] == 0 and died is None and len(by["end"]) == 1), "the process did not end by itself (exit "
         f"{proc['rc']}{': ' + died['type'] + ': ' + died['message'][:200] if died else ''})")
    need(not by["fast"] or (by["fast"][0]["patched"], by["fast"][0]["offloaded"]) == (R.LAYERS, R.LAYERS), "not every layer is offloaded and fused")
    need(memory or by["fast"], "the fused path was not installed")
    adapters = by["fast"][0]["adapters"] if by["fast"] else None
    need(adapters is None or list(adapters) == ["torch.bfloat16"], f"the adapters are {adapters}, not bf16")
    steps, budget = by["step"], R.settings(name)["TOKEN_BUDGET"]
    asked = [x for x in steps if x["budget"] == budget]
    check_steps(name, asked, plan, whole_run=not memory and not by["oom"])
    held = [e for e in events if "allocated" in e]
    timed = R.WARM + R.ARMS[name]["timed"]
    peak = {"allocated": max(e["allocated"] for e in held), "reserved": max(e["reserved"] for e in held),
            "requested": max((e["requested"] or 0) for e in held) or None, "device": proc["device_mib"] * 2**20 if proc["device_mib"] else None}
    parts = {"load": [e for e in held if e["kind"] == "reset"], "evaluations": [e for e in held if e["kind"] == "eval"],
             "timed_steps": [x for x in asked if x["i"] < timed], "worst_steps": [x for x in asked if x["i"] >= timed]}
    out = {"peak": peak, "peak_by_part": {k: max((e["allocated"] for e in v), default=None) for k, v in parts.items()},
           "worst": [{"step": x["of"], "micro_batches": x["micro_batches"], "allocated": x["allocated"], "wall_s": x["wall_s"],
                    "padding": x["padding"]}
                     for x in asked if x["i"] >= timed and x["of"] is not None],
           "padding_timed": max((x["padding"] for x in parts["timed_steps"]), default=None),
           "settings": s["settings"], "adapters": adapters, "host_memory": proc["host"], "seconds": proc["seconds"],
           "steps_taken": len(steps), "token_budget": {"asked": budget, "settled": budget}}
    if memory or by["oom"]:
        first = by["oom"][0] if by["oom"] else died
        out["token_budget"]["settled"] = None if memory else steps[-1]["budget"]
        out["ran_out"] = {"times": len(by["oom"]) + memory, "after_steps": sum(x["t"] < first["t"] for x in steps), "of": first.get("of"),
                          "micro_batches": first.get("micro_batches"), "backed_off_to": [x["budget"] for x in by["oom"]],
                          "message": next((e["message"] for e in events if e["kind"] == "allocator"), died and died["message"])}
        return {"verdict": "DOES_NOT_FIT", "how": "ran out of memory and died" if memory else "backed off to a smaller token budget", **out}
    if R.ARMS[name]["timed"]:
        out["time"] = times(w, name, steps, events, plan)
        out["within_8_h"] = out["time"]["run_hours"] <= R.MAX_HOURS
    if peak["allocated"] > R.MAX_ALLOCATED:
        return {"verdict": "DOES_NOT_FIT", "how": "held more than the bar", **out}
    return {"verdict": "FITS", **out}


def reduce(w):
    doc = {"lane": "CC12", "arms": {}}
    try:
        doc["box"] = pins(w)
        procs, plans = lines(w / "processes.jsonl"), loads(HERE / "cc12_steps.json")
    except (Void, OSError, ValueError, KeyError, TypeError) as e:
        return {**doc, "verdict": "VOID", "why": f"{type(e).__name__}: {e}"[:300]}
    for name in R.ARMS:
        mine = [p for p in procs if p["name"] == name]
        try:
            doc["arms"][name] = arm(w, name, mine, plans) if mine else {"verdict": "NOT_RUN"}
        except Void as e:
            doc["arms"][name] = {"verdict": "VOID", "why": str(e)}
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
            doc["arms"][name] = {"verdict": "VOID", "why": f"unreadable evidence: {type(e).__name__}: {e}"[:300]}
    t = {n: a.get("time") for n, a in doc["arms"].items()}
    if t["default"] and t["stock"]:
        doc["stock_over_default"] = t["stock"]["step_s_median"] / t["default"]["step_s_median"]
    read = [doc["arms"][n]["verdict"] in ("FITS", "DOES_NOT_FIT") for n in R.REQUIRED]
    return {**doc, "verdict": "READ" if all(read) else "PART" if any(read) else "VOID"}


if __name__ == "__main__":
    print(json.dumps(reduce(Path(sys.argv[1])), indent=1, allow_nan=False))

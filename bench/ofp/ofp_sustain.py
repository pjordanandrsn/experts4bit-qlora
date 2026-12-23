#!/usr/bin/env python3
"""ofp_sustain.py -- lane OFP question 1: does an offloaded step hold its time over a long run, and where does it go?

``long``: the shipped layer-major step (``lm1``: backward prefetch and index cache at their defaults) with an optimizer
step each, over a cycle of 16 fixed steps repeated to ``--steps``. Every cycle holds the same micro-batches, so late cycles
are compared with early ones at equal content. ``where``: each arm on fixture rows and on packed rows, no optimizer update,
arms in order then reversed; then two profiled presentations an arm, whose device activity splits the wall into kernels,
copies with no kernel running, and an idle device. Writes ``sustain.json``.

    python ofp_sustain.py --model DIR --data data.json --outdir DIR [--steps 480] [--smoke]
"""
import argparse
import json

import ofp_common as C

CYCLE = 16
WHERE_ARMS = ("stock_full", "stock_exact", "lm1")


def split_wall(intervals, wall_s):
    """Seconds of ``wall_s`` with a kernel running, with only copies running, and with the device idle."""
    busy = C.B.union_ns([(s, e) for s, e, _ in intervals]) / 1e9
    kern = C.B.union_ns([(s, e) for s, e, k in intervals if k]) / 1e9
    return {"kernel_s": kern, "copy_only_s": busy - kern, "idle_s": wall_s - busy}


def long_run(model, plan, pad_id, dev, handles, opt, steps, smoke, save):
    """``save`` keeps what is read so far after each cycle, between two walls: a run cut short leaves its steps."""
    out = []
    for s in range(steps):
        batches = [C.P.pad(mb, pad_id, dev) for mb in plan[s % len(plan)]]
        rec = C.step(model, batches, "lm1", handles, opt)
        rec.update({"step": s, "pos": s % len(plan), "cycle": s // len(plan), **C.B.rss_parts()})
        if (s + 1) % len(plan) == 0 and not smoke:
            rec["gpu"] = C.gpu_health()
        out.append(rec)
        if (s + 1) % len(plan) == 0:
            save(out)
        print("OFP_LONG " + json.dumps({k: rec[k] for k in ("step", "wall_s", "loss", "peak_alloc")}), flush=True)
    return out


def where(model, shapes, pad_id, dev, handles, opt, arms, profile_n):
    import torch
    out = []
    for shape, mbs in shapes.items():
        batches = [C.P.pad(mb, pad_id, dev) for mb in mbs]
        meta = {"shape": shape, "tokens": C.tokens_of(mbs)}
        for a in arms:                                  # one untimed step an arm: each arm's first use is not in its reading
            C.step(model, batches, a, handles, opt, update=False)
        for rep, order in enumerate((arms, arms[::-1], arms, arms[::-1])):
            for a in order:
                out.append({**meta, "kind": "timed", "rep": rep, **C.step(model, batches, a, handles, opt, update=False)})
        for rep in range(profile_n if torch.cuda.is_available() else 0):
            from torch.profiler import ProfilerActivity, profile
            for a in arms:
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    rec = C.step(model, batches, a, handles, opt, update=False)
                iv, source = C.B.device_intervals(prof)
                out.append({**meta, "kind": "profiled", "rep": rep, "source": source, "n_records": len(iv), **rec,
                            **split_wall(iv, rec["wall_s"])})
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--data-sha")
    p.add_argument("--outdir", required=True)
    p.add_argument("--revision")
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--cycle", type=int, default=CYCLE)
    p.add_argument("--packed-row", type=int, default=C.P.SEQ)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    bad = C.refuse_levers()
    if bad:
        raise SystemExit(f"OFP REFUSED: levers set: {bad}")
    if a.steps % a.cycle:
        raise SystemExit("OFP REFUSED: --steps must be whole cycles")
    data, sha = C.read_rows(a.data, a.data_sha)
    tok, pad_id, model, handles = C.load_offloaded(a.model, a.smoke)
    dev = "cpu" if a.smoke else "cuda"
    rows = [C.P.encode(tok, ex) for ex in data]
    plan = C.P.micro_batches(rows, a.cycle)
    opt = C.optimizer([q for q in model.parameters() if q.requires_grad], a.smoke)
    arms, missing = C.arms_here(WHERE_ARMS)
    shapes = {"fixture": plan[5 % len(plan)], "packed": C.packed(rows, a.packed_row, C.P.ACCUM)}
    out = {"script": "ofp_sustain", "smoke": a.smoke, "versions": C.versions(a.revision), "data_sha256": sha,
           "cycle": a.cycle, "unavailable": missing}
    out["where"] = where(model, shapes, pad_id, dev, handles, opt, arms, 2)      # first: the adapters are still the load's
    for r in out["where"]:
        r["binding"] = C.binding_error(r, not a.smoke)
    C.dump(a.outdir, "sustain.json", out)

    def save(steps):
        out["long"] = steps
        out["binding"] = [e for e in (C.binding_error(r, not a.smoke) for r in steps) if e]
        C.dump(a.outdir, "sustain.json", out)
    long_run(model, plan, pad_id, dev, handles, opt, a.steps, a.smoke, save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

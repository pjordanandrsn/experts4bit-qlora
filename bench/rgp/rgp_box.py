#!/usr/bin/env python3
"""rgp_box.py -- lane RGP's BOX script (bench/rgp/RGP-PREREG.md, #2333). One process, one load.

RPX's box (bench/rpx/rpx_box.py: P140's fixture, the load, the reset, the counters, the fingerprint, the Williams order)
by import, with two of its arms changed. ``layer_major_step`` on Qwen3-30B-A3B's offloaded NF4 experts, M = 4:

  1off  ``moe_group=1``                                          384 plan builds a step
  1on   ``moe_group=1``, ``E4B_ROUTE_PLAN_REUSE=1``                192
  Ron   ``route_group=4``, ``E4B_ROUTE_PLAN_REUSE=1``              192 plans out of 48 merged builds (arm D)
  4on   ``moe_group=4``, ``E4B_ROUTE_PLAN_REUSE=1``                 48

In order: the load; the warm-up (one step per arm, its guards included); the census of flagged synchronising calls; the
speed run, one training trajectory of 18 steps that presents each step's micro-batches eight times (each arm twice) before
one optimizer step; then, under e4b's deterministic mode, the probe: seven short trainings from the snapshot (A twice, D
twice, D without reuse, B, C) that record losses, gradients, adapters, and every layer's routes against A's.

    python rgp_box.py --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python rgp_box.py --self-test
"""
import argparse
import contextlib
import gc
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "rpx")):
    if os.path.exists(os.path.join(_p, "rpx_box.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
import rpx_box as X  # noqa: E402  (RPX's box, unchanged; it brings P140's fixture)

P = X.P
ARMS = ("1off", "1on", "Ron", "4on")
KW = {"1off": {}, "1on": {}, "Ron": {"route_group": 4}, "4on": {"moe_group": 4}}
WARM, TIMED = 2, 16                                          # two whole Williams-and-draw cycles of eight steps
PROBE = (("A_1", {}, True), ("D_1", {"route_group": 4}, True), ("A_2", {}, True), ("D_2", {"route_group": 4}, True),
         ("N_1", {"route_group": 4}, False), ("B_1", {"moe_group": 4}, True), ("C_1", {"moe_group": 4}, True))
PROBE_STEPS = 4


def reuse_of(arm):
    return arm.endswith("on")


def order(s):
    """RPX's registered order of step ``s`` over this lane's four arms: [(arm, draw)] x 8."""
    return [(ARMS[X.ARMS.index(a)], d) for a, d in X.order(s)]


def counters():
    from experts4bit_qlora.engines import route_plan
    return {**X.rpr_counters(), **{f"shared_{k}": v for k, v in route_plan.SHARED_STATS.items()}, **X.xmb_counters()}


def present(model, batches, arm, handles, opt):
    """One presentation: the wall over ``zero_grad`` and one ``layer_major_step`` with the arm's arguments, CUDA-synchronised
    at both ends; the plan, share and dispatch counters' change; the peak. A raise propagates to the caller."""
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.layer_major import layer_major_step
    X.set_flag(reuse_of(arm))
    off.reset_offload_stats()                                # the load switched them on: their timing events must not pile up
    X._reset_peak()
    w, c0 = P.weights_of(batches), counters()
    X._sync()
    t0 = time.perf_counter()
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    losses = layer_major_step(model, batches, w, handles=handles, **KW[arm])
    X._sync()
    return {"arm": arm, "wall_s": time.perf_counter() - t0, "losses_hex": [float(x).hex() for x in losses],
            "peak_alloc": X._peak(), "counters": X.delta(counters(), c0)}


def warmup_and_census(model, named, snapshot, handles, batches):
    """One step per arm on step 0's micro-batches (each path's guard runs here), then one more per arm under sync debug mode
    "warn", counting the flagged calls. A raise in the warm-up is recorded and ends the run; one in the census costs P5 only."""
    import warnings

    import torch
    out = {"warmup": [], "syncs": {}, "error": None, "census_error": None}
    for flagged in (False, True):
        for arm in ARMS:
            X.reset(model, named, snapshot, handles)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if flagged and X._cuda():
                    torch.cuda.set_sync_debug_mode("warn")
                try:
                    rec = present(model, batches, arm, handles, None)
                except Exception as e:
                    out["census_error" if flagged else "error"] = X._err(e) | {"arm": arm}
                    return out
                finally:
                    if flagged and X._cuda():
                        torch.cuda.set_sync_debug_mode("default")
            if flagged:
                out["syncs"][arm] = sum("synchroniz" in str(c.message).lower() for c in caught)
            else:
                out["warmup"].append(rec)
    print("RGP_WARMUP " + json.dumps({"syncs": out["syncs"], "walls": [round(r["wall_s"], 3) for r in out["warmup"]]}), flush=True)
    return out


def speed_run(model, named, snapshot, handles, plan, opt_cls):
    X.reset(model, named, snapshot, handles)
    out, opt = {"steps": [], "error": None}, opt_cls([p for _, p in named], lr=X.LR)
    for s, batches in enumerate(plan):
        step = {"step": s, "presentations": []}
        out["steps"].append(step)
        for arm, draw in order(s):
            try:
                step["presentations"].append({"draw": draw, **present(model, batches, arm, handles, opt)})
            except Exception as e:
                out["error"] = X._err(e) | {"step": s, "arm": arm, "draw": draw}
                print("RGP_STOP " + json.dumps(out["error"])[:600], flush=True)
                return out
        opt.step()
        X._sync()
        print("RGP_STEP " + json.dumps({"step": s, "walls": {f"{p['arm']}_{p['draw']}": round(p["wall_s"], 4)
                                                            for p in step["presentations"]}}), flush=True)
    return out


class Routes:
    """Every router call of a step's forward (the checkpoint's first run, under ``no_grad``): the routes, and a 64-bit hash
    of each input row's bytes. Integer sums, so the hash does not depend on how many rows share the call."""

    def __init__(self, model):
        import torch
        self.calls, self.hooks, self.mult = [[] for _ in model.model.layers], [], None

        def hook_for(la):
            def hook(mod, args, out):
                if torch.is_grad_enabled():
                    return
                x = args[0].detach().reshape(-1, args[0].shape[-1])
                x = x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).to(torch.int64)
                if self.mult is None:
                    gen = torch.Generator().manual_seed(11)
                    self.mult = (torch.randint(-2 ** 62, 2 ** 62, (x.shape[1],), generator=gen) * 2 + 1).to(x.device)
                self.calls[la].append(((x * self.mult).sum(-1), out[2].detach().sort(-1).values.to(torch.uint8)))
            return hook
        for la, layer in enumerate(model.model.layers):
            self.hooks.append(layer.mlp.gate.register_forward_hook(hook_for(la)))

    def take(self):
        """``[layers, rows]`` hashes and ``[layers, rows, k]`` routes on the host, micro-batches in order; clears the record."""
        import torch
        out = (torch.stack([torch.cat([h for h, _ in c]) for c in self.calls]).cpu(),
               torch.stack([torch.cat([r for _, r in c]) for c in self.calls]).cpu())
        for c in self.calls:
            c.clear()
        return out

    def remove(self):
        for h in self.hooks:
            h.remove()


def flips(ref, got):
    """Against the reference's record: the (layer, token) decisions whose expert SET differs, the slots, how many of those
    decisions read the reference's own row (their own product moved them), and the first layer with one."""
    (ha, ra), (hb, rb) = ref, got
    missing = (~(ra[..., :, None] == rb[..., None, :]).any(-1)).sum(-1)
    dec = missing > 0
    layers = dec.any(1).nonzero().view(-1).tolist()
    return {"decisions": int(dec.sum()), "slots": int(missing.sum()), "own": int((dec & (ha == hb)).sum()),
            "rows_moved": int((ha != hb).sum()), "of": int(dec.numel()), "first_layer": layers[0] if layers else None}


def grad_abs_sum(named):
    """The adapters' summed absolute gradient, or None if any adapter has none: a hash alone cannot tell a gradient from no
    gradient or NaN. ``lora_A``'s is zero at the first step (``lora_B`` starts at zero), so it is one sum over all of them."""
    if any(p.grad is None for _, p in named):
        return None
    return sum(float(p.grad.detach().double().abs().sum()) for _, p in named)


def probe(model, named, snapshot, handles, plan, opt_cls):
    """The deterministic probe (RGP-PREREG.md, P1 and P4)."""
    import mechanism_cpu as mc

    from experts4bit_qlora.engines import layer_major as lm
    from experts4bit_qlora.engines import route_plan
    from experts4bit_qlora.engines import train_determinism as td
    out = {"error": None, "arms": {}}
    try:
        td.enable_training_determinism()
        os.environ["E4B_TRAIN_DETERMINISTIC"] = "1"
    except Exception as e:                       # recorded; P1 and P4 read UNTESTED
        out["error"] = X._err(e)
        return out
    ref, real_unit, routes = [], lm._xmb_unit, Routes(model)
    try:
        for tag, kw, reuse in PROBE:
            X.reset(model, named, snapshot, handles)
            route_plan.reset_route_plan_reuse()
            X.set_flag(reuse)
            lm._xmb_unit = mc.c_unit if tag == "C_1" else real_unit
            rec = {"tag": tag, "start": X.fingerprint(named, "data"), "steps": []}
            opt = opt_cls([p for _, p in named], lr=X.LR)
            try:
                for s, batches in enumerate(plan[:PROBE_STEPS]):
                    guarded = any(model not in v for v in (lm._VERIFIED, lm._XMB_VERIFIED, lm._ROUTE_VERIFIED))
                    routes.take() if any(routes.calls) else None
                    c0 = counters()
                    opt.zero_grad(set_to_none=True)
                    losses = lm.layer_major_step(model, batches, P.weights_of(batches), handles=handles, **kw)
                    X._sync()
                    got = routes.take()
                    if tag == "A_1":
                        ref.append(got)
                    rec["steps"].append({"losses_hex": [float(x).hex() for x in losses], "grad_sha": X.fingerprint(named, "grad"),
                                         "grad_abs_sum": grad_abs_sum(named),
                                         "routes": flips(ref[s], got), "counters": X.delta(counters(), c0), "guarded": guarded})
                    opt.step()
                    X._sync()
                rec["end"] = X.fingerprint(named, "data")
            except Exception as e:
                rec["error"] = X._err(e)
            out["arms"][tag] = rec
            print("RGP_PROBE " + json.dumps({"tag": tag, "error": rec.get("error"), "end": (rec.get("end") or "")[:12],
                                             "flips": [st["routes"]["decisions"] for st in rec["steps"]]}), flush=True)
    finally:
        lm._xmb_unit = real_unit
        routes.remove()
        os.environ.pop("E4B_TRAIN_DETERMINISTIC", None)
    return out


def recipe():
    return {"seq": X.SEQ, "mb_rows": X.MB_ROWS, "accum": X.ACCUM, "warm": WARM, "timed": TIMED, "seed": X.SEED, "lr": X.LR,
            "r": X.R, "alpha": X.ALPHA, "arms": {a: [KW[a], reuse_of(a)] for a in ARMS}, "probe_steps": PROBE_STEPS,
            "probe": [[t, kw, r] for t, kw, r in PROBE]}


def smoke_load(model_dir):
    """The CPU rehearsal's load: the shipped fused training forward and e4b's checkpoint over mechanism_cpu's stand-in frozen
    product, offloaded, bf16. Never a reading."""
    import mechanism_cpu as mc
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.engines.fast import enable_fast_train
    from experts4bit_qlora.loader import load_moe_4bit_streaming
    mc.install_kernel()
    torch.manual_seed(X.SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model, _ = load_moe_4bit_streaming(model_dir, "cpu", torch.bfloat16, r=X.R, alpha=X.ALPHA, offload=True, pin=False,
                                       quant_type="nf4")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    return tok, tok.eos_token_id, model, enable_fast_train(model), off.offload_handles(model)


def run(a):
    import torch
    device = "cuda" if X._cuda() and not a.smoke else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles = smoke_load(a.model) if a.smoke else X.load(a.model, device, False)
    load_s = round(time.perf_counter() - t0, 1)
    print("RGP_LOAD " + json.dumps({"seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}), flush=True)
    with open(a.data) as f:
        data = json.load(f)
    if a.smoke:                                              # short rows: the registered slice's own would be cut before their answer
        data = [{"instruction": ex["instruction"][:3 + i % 8], "output": ex["output"][:4] or "ok"} for i, ex in enumerate(data)]
    rows = [P.encode(tok, ex, seq=48 if a.smoke else X.SEQ) for ex in data]
    n = WARM + TIMED
    plan = [[P.pad(mb, pad_id, device) for mb in mbs] for mbs in P.micro_batches(rows, n)]
    named = X.adapter_params(model)
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    if device == "cuda":
        import bitsandbytes as bnb
        opt_cls = bnb.optim.AdamW8bit
    else:
        opt_cls = torch.optim.AdamW
    rec = {"versions": X._versions(a.revision), "recipe": recipe(), "n_fast": n_fast, "n_offloaded": len(handles),
           "load_s": load_s, "smoke": bool(a.smoke), "speed": None}

    def dump():
        path = os.path.join(a.outdir, "reading.json")
        with open(path + ".part", "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(path + ".part", path)                     # a kill while writing leaves the earlier stages' record whole
    rec["warm"] = warmup_and_census(model, named, snapshot, handles, plan[0])
    dump()
    if rec["warm"]["error"] is None:
        rec["speed"] = speed_run(model, named, snapshot, handles, plan, opt_cls)
        dump()
    gc.collect()
    rec["probe"] = probe(model, named, snapshot, handles, plan, opt_cls)
    dump()
    return 0


def self_test():
    import torch
    assert [a for a, _ in order(0)] == ["1off", "1on", "4on", "Ron", "Ron", "4on", "1on", "1off"]
    seen = {}
    for s in range(WARM, WARM + TIMED):
        assert sorted(order(s)) == sorted((a, d) for a in ARMS for d in "ab")
        for pos, ad in enumerate(order(s)):
            seen[(ad, pos)] = seen.get((ad, pos), 0) + 1
    assert set(seen.values()) == {2} and len(seen) == 64                 # every arm-draw at every position twice
    h, r = torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[[0, 1], [2, 3], [4, 5]]] * 2, dtype=torch.uint8)
    assert flips((h, r), (h, r)) == {"decisions": 0, "slots": 0, "own": 0, "rows_moved": 0, "of": 6, "first_layer": None}
    h2, r2 = h.clone(), r.clone()
    r2[0, 1], r2[1, 0], h2[1, 0] = torch.tensor([2, 7]), torch.tensor([6, 7]), 9       # one own slot; two slots downstream
    assert flips((h, r), (h2, r2)) == {"decisions": 2, "slots": 3, "own": 1, "rows_moved": 1, "of": 6, "first_layer": 0}
    r3 = r.flip(-1).sort(-1).values
    assert flips((h, r), (h, r3))["decisions"] == 0                      # a set, not an order
    with contextlib.redirect_stdout(sys.stderr):
        assert X.self_test() == 0
    print("rgp_box self-test OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--data")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None)
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    a = p.parse_args(argv)
    return self_test() if a.self_test else run(a)


if __name__ == "__main__":
    sys.exit(main())

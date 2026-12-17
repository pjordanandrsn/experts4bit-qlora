#!/usr/bin/env python3
"""xff_box.py -- lane XFF's BOX script (bench/xff/XFF-PREREG.md, #2275). One process per router variant on one family:
XFR's load (FRL's switch between the load and gradient checkpointing), the family's checks, the warm-up at g = 1, 2, 4
with the change's guards, the recorded passes G1a G2 G4 G1b with a hook on every gate, and the replay of each gate alone
on G1a's router inputs (R1 R2 R4). Writes ``xff_<variant>.json``; ``xff_reduce.py`` reads both.

Lane XFR's box script (``bench/xfr/xfr_box.py``) by import, unchanged: ``load``, ``reset``, ``Recorder``, ``canon``,
``compare``, ``hashes``, ``recorded_pass``, ``replay``, ``boundary``, ``warmup``, ``_versions`` and ``_sync``. Its
``run`` is re-typed here as ``run`` with these named substitutions only:
- ``--family`` (a row of ``xff_family.py``; the staged ``xff_family.env`` beside this script, when present, must name the
  same family);
- after XFR's ``load``: the loaded class must be the family's, and on Mixtral ``router_jitter_noise`` must be 0 (lane
  RPF's checks, ``bench/rpf/rpf_box.py`` ``_load``); a refusal exits 3 before anything runs;
- the switch's ``copies`` are re-hashed over every file this process runs (XFR's ``load`` hashes its own three);
- the record carries the family block, is named ``xff_<variant>.json``, and the progress lines say ``XFF_``.
The fixture is P140's by import (``bench/p140/p140_box.py``), called as XFR calls it.

    python xff_box.py --family olmoe|mixtral --router bf16|fp32 --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python xff_box.py --self-test
"""
import argparse
import gc
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _sub, _name in (("xfr", "xfr_box.py"), ("p140", "p140_box.py"), ("frl", "frl_router.py")):
    for _p in (HERE, os.path.join(HERE, "..", _sub)):
        if os.path.exists(os.path.join(_p, _name)) and _p not in sys.path:
            sys.path.insert(0, _p)
            break
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import p140_box as P  # noqa: E402  (P140's fixture functions, unchanged)
import xff_family as FAM  # noqa: E402  (the lane's family table)
import xfr_box as X  # noqa: E402  (XFR's box helpers, unchanged)

VARIANTS = X.VARIANTS
PASSES, REPLAYS, WARMUP_GROUPS = X.PASSES, X.REPLAYS, X.WARMUP_GROUPS
N_STEPS, ACCUM, MB_ROWS, HELD_ROWS = X.N_STEPS, X.ACCUM, X.MB_ROWS, X.HELD_ROWS
REFUSED = 3


def family_checks(model, family):
    """RPF's checks after the load: the class is the family's; Mixtral's router draws no jitter. A refusal message, or None."""
    want = FAM.FAMILIES[family]["cls"]
    got = type(model).__name__
    if got != want:
        return f"the {family} checkpoint loaded as {got}, not {want}"
    if family == "mixtral" and float(getattr(model.config, "router_jitter_noise", 0) or 0) != 0:
        return f"router_jitter_noise is {model.config.router_jitter_noise}, registered 0"
    return None


def family_block(model, family, revision):
    gate = model.model.layers[0].mlp.gate
    return FAM.receipt_block(family, revision=revision, cls=type(model).__name__, layers=len(model.model.layers),
                             experts=int(gate.weight.shape[0]), top_k=int(gate.top_k), hidden=int(gate.weight.shape[1]),
                             router=f"{type(gate).__module__}:{type(gate).__qualname__}")


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload
    from experts4bit_qlora.engines import offload as off

    staged = FAM.staged(HERE)
    if staged is not None and staged != a.family:
        print(f"XFF_REFUSED the staged {FAM.ENV_FILE} names {staged}, the process was asked for {a.family}", flush=True)
        return REFUSED
    if not a.smoke and os.path.basename(os.path.normpath(a.model)) != a.revision:
        # snapshot_download's directory is named for the commit it holds: the recorded revision is the loaded one
        print(f"XFF_REFUSED the model directory {os.path.basename(os.path.normpath(a.model))!r} is not the snapshot of "
              f"revision {a.revision!r}", flush=True)
        return REFUSED
    device = "cuda" if (torch.cuda.is_available() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles, kit = X.load(a.model, device, a.smoke, a.router)
    load_s = round(time.perf_counter() - t0, 1)
    why = family_checks(model, a.family)
    if why is not None:
        print("XFF_REFUSED " + why, flush=True)
        return REFUSED
    import frl_router as FR
    kit.hash_copies([os.path.abspath(__file__), FAM.__file__, X.__file__, FR.__file__, P.__file__])
    print("XFF_LOAD " + json.dumps({"family": a.family, "router": a.router, "seconds": load_s, "n_fast": n_fast,
                                    "n_offloaded": len(handles)}), flush=True)
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    plan = P.micro_batches(rows[: N_STEPS * ACCUM * MB_ROWS + 4 * HELD_ROWS], N_STEPS)      # XFR's (XMB's) call
    batches = [P.pad(mb, pad_id, device) for mb in plan[0]]
    w = P.weights_of(batches)
    widths = [int(b["input_ids"].shape[1]) for b in batches]
    sizes = [MB_ROWS * wd for wd in widths]
    lengths = [[len(ids) for ids, _ in mb] for mb in plan[0]]
    real = int(sum(int(b["attention_mask"].sum()) for b in batches))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    snapshot = [p.detach().to("cpu").clone() for _, p in named]
    snap_hash = P.adapter_hash([p for _, p in named])
    gates = [layer.mlp.gate for layer in model.model.layers]
    k = int(gates[0].top_k)                                 # 8 on OLMoE, 2 on Mixtral
    out = {"family": a.family, "family_block": family_block(model, a.family, a.revision), "router": a.router,
           "model": a.model, "versions": X._versions(a.revision), "smoke": bool(a.smoke), "n_layers": len(gates),
           "top_k": k, "n_fast": n_fast, "n_offloaded": len(handles), "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS),
           "load_s": load_s, "adapter_sha_snapshot": snap_hash,
           "fixture": {"widths": widths, "positions": sizes, "lengths": lengths, "real_tokens": real},
           "frl_switch": kit.record}
    off.reset_offload_stats()
    out["warmup"] = X.warmup(model, named, snapshot, handles, batches, w)
    path = os.path.join(a.outdir, f"xff_{a.router}.json")

    def dump():
        out["receipt"] = kit.receipt({})
        with open(path, "w") as f:
            json.dump(out, f)

    dump()                                                  # the warm-up survives whatever follows
    if out["warmup"]["error"] is not None:
        print("XFF_STOP the warm-up raised " + json.dumps(out["warmup"]["error"])[:400], flush=True)
        return 0
    n_rows = sum(sizes)
    rec = X.Recorder(gates)
    passes, ref, prev = {}, None, None
    out["passes"] = passes
    try:
        rec.attach()
        try:
            for name, g in PASSES:
                start = P.adapter_hash([p for _, p in named])
                recs, losses, counts, xd = X.recorded_pass(model, batches, w, handles, g, rec, n_rows)
                X.reset(model, named, snapshot, handles)
                passes[name] = {"moe_group": g, "losses_hex": X._hexf(losses), "counts": counts, "xmb": xd,
                                "adapter_sha_at_start": start}
                print("XFF_PASS " + json.dumps({"pass": name, "g": g, "losses": losses, "xmb": xd}), flush=True)
                if any(r is None for r in recs):
                    raise RuntimeError(f"pass {name}: a layer's gate kept no call")
                passes[name]["hashes"] = [X.hashes(r) for r in recs]
                passes[name]["logits_dtypes"] = sorted({str(r["logits"].dtype) for r in recs})
                passes[name]["weights_dtypes"] = sorted({str(r["w"].dtype) for r in recs})
                if name == "G1a":
                    ref = recs                              # G1a's inputs stay on the device for the replay
                    passes[name]["boundary_hex"] = [X.boundary(r["logits"], k) for r in ref]
                    continue
                passes[name]["diff_vs_G1a"] = [X.compare(r, ref[la]) for la, r in enumerate(recs)]
                if name == "G4":
                    passes[name]["diff_vs_G2"] = [X.compare(r, prev[la], with_input=False) for la, r in enumerate(recs)]
                for r in recs:
                    r.pop("x")                              # only G1a's inputs are kept past their pass
                prev = recs if name == "G2" else None
                del recs
                gc.collect()
        finally:
            rec.detach()
        prev = None
        rp = X.replay(gates, ref, sizes)
        reps = {}
        for name, recs in rp.items():
            reps[name] = {"hashes": [X.hashes(r) for r in recs]}
            if name == "R1":
                reps[name]["diff_vs_G1a"] = [X.compare(r, ref[la], with_input=False) for la, r in enumerate(recs)]
            else:
                reps[name]["diff_vs_R1"] = [X.compare(r, rp["R1"][la], with_input=False) for la, r in enumerate(recs)]
        out["replay"] = reps
        del rp
        complete = True
    except Exception as e:                                  # recorded; the reducer reads what exists
        out["error"] = {"type": type(e).__name__, "message": str(e)[:600]}
        complete = False
        print("XFF_ERROR " + json.dumps(out["error"]), flush=True)
    dump()
    print("XFF_DONE " + json.dumps({"family": a.family, "router": a.router, "real_tokens": real, "positions": sizes,
                                    "complete": complete}), flush=True)
    return 0


def self_test():
    n = 0
    assert VARIANTS == ("bf16", "fp32") and WARMUP_GROUPS == (1, 2, 4)
    assert PASSES == (("G1a", 1), ("G2", 2), ("G4", 4), ("G1b", 1)) and REPLAYS == (("R1", 1), ("R2", 2), ("R4", 4))
    assert (N_STEPS, ACCUM, MB_ROWS, HELD_ROWS) == (34, 4, 2, 16)
    n += 1
    for fam, pos in (("olmoe", [128, 192, 350, 508]), ("mixtral", [136, 206, 358, 532])):
        assert FAM.positions(fam) == pos
        assert X.groups(pos, 2) == [(0, pos[0] + pos[1]), (pos[0] + pos[1], sum(pos))] and X.groups(pos, 4) == [(0, sum(pos))]
    assert (FAM.decisions("olmoe"), FAM.decisions("mixtral")) == (12_976, 27_552)
    n += 1

    class _Cfg:
        router_jitter_noise = 0.0

    class MixtralForCausalLM:
        config = _Cfg()

    class OlmoeForCausalLM:
        config = _Cfg()

    assert family_checks(MixtralForCausalLM(), "mixtral") is None and family_checks(OlmoeForCausalLM(), "olmoe") is None
    assert "loaded as OlmoeForCausalLM" in family_checks(OlmoeForCausalLM(), "mixtral")
    jit = MixtralForCausalLM()
    jit.config = type("C", (), {"router_jitter_noise": 0.01})()
    assert "router_jitter_noise" in family_checks(jit, "mixtral")
    n += 1
    print(f"xff_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--family", choices=sorted(FAM.FAMILIES))
    p.add_argument("--router", choices=VARIANTS)
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.family and a.router and a.model and a.data and a.outdir):
        p.error("--family, --router, --model, --data and --outdir are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())

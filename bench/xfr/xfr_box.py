#!/usr/bin/env python3
"""xfr_box.py -- lane XFR's BOX script (bench/xfr/XFR-PREREG.md, #2255). One process per router variant: one load, FRL's
switch, the warm-up at g = 1, 2, 4 with the change's guards, the recorded passes G1a G2 G4 G1b with a hook on every gate,
and the replay of each gate alone on G1a's router inputs (R1 R2 R4). Writes ``xfr_<variant>.json``; ``xfr_reduce.py`` reads
both.

Named substitutions (the sources' bytes are not copied by hash; these functions are re-typed here, each from the named
file at the named commit, and changed only as said):
- ``load``, ``reset``, ``_versions``, ``warmup`` are lane XMB's (``bench/xmb/xmb_box.py`` on ``registration/xmb`` at
  ``fe2f67f5``). ``load`` adds FRL's switch between the load and ``gradient_checkpointing_enable``; ``warmup`` drops XMB's
  held-out pass and stock backward, and sets ``XMB_STATS["guard"] = None`` before each call.
- The fixture is P140's by import (``bench/p140/p140_box.py``: ``encode``, ``micro_batches``, ``pad``, ``weights_of``,
  ``adapter_hash``), called as XMB calls it.
- The switch is FRL's by import (``bench/frl/frl_router.py``: ``set_tf32_off``, ``Kit``), unchanged.

    python xfr_box.py --router bf16|fp32 --model DIR --data data.json --outdir DIR [--revision SHA] [--smoke]
    python xfr_box.py --self-test
"""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _sub, _name in (("p140", "p140_box.py"), ("frl", "frl_router.py")):
    for _p in (HERE, os.path.join(HERE, "..", _sub)):
        if os.path.exists(os.path.join(_p, _name)) and _p not in sys.path:
            sys.path.insert(0, _p)
            break
import p140_box as P  # noqa: E402  (P140's fixture functions, unchanged)

ACCUM, MB_ROWS, SEED, R, ALPHA = P.ACCUM, P.MB_ROWS, P.SEED, P.R, P.ALPHA      # 4, 2, 3407, 16, 16
N_STEPS, HELD_ROWS = P.WARM + P.TIMED, P.HELD_ROWS                             # XMB's plan: 34 steps; 16 held rows
VARIANTS = ("bf16", "fp32")
WARMUP_GROUPS = (1, 2, 4)
PASSES = (("G1a", 1), ("G2", 2), ("G4", 4), ("G1b", 1))                        # XFR-PREREG.md: the recorded passes, in order
REPLAYS = (("R1", 1), ("R2", 2), ("R4", 4))
TOP_K = 8


def groups(sizes, g):
    """[(start, end)] row ranges of the dispatches at moe_group ``g`` over micro-batches of ``sizes`` rows (micro-batch
    order, consecutive groups of g, the last possibly smaller), as layer_major's ``_layers`` forms them."""
    out, at = [], 0
    for j in range(0, len(sizes), g):
        n = sum(sizes[j:j + g])
        out.append((at, at + n))
        at += n
    return out


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bits(t):
    """The tensor's bytes as integers of its own width, for byte equality."""
    import torch
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _sha(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def _hexf(x):
    return [float(v).hex() for v in x]


def load(model_dir, device, smoke, variant):
    """P140's ``_load`` (XMB's ``load``) with FRL's switch between the load and gradient checkpointing. ``smoke``: the CPU
    rehearsal (fp32, nothing pinned, no fused path), never a reading."""
    import torch
    from transformers import AutoTokenizer

    import frl_router as FR
    from experts4bit_qlora.engines import offload as off
    from experts4bit_qlora.loader import load_moe_4bit_streaming

    FR.set_tf32_off()
    kit = FR.Kit(variant)                                   # refuses unless TF32 is off at start
    kit.hash_copies([os.path.abspath(__file__), FR.__file__, P.__file__])
    if not smoke:
        os.environ["E4B_OFFLOAD_STATS"] = "1"
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model, _ = load_moe_4bit_streaming(model_dir, device, torch.float32 if smoke else torch.bfloat16, r=R, alpha=ALPHA,
                                       offload=True, pin=not smoke, quant_type="nf4")
    kit.switch(model)                                       # FRL's apply: after the load, before any hook or checkpointing
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    n_fast = 0
    if not smoke:
        from experts4bit_qlora.engines.fast import enable_fast_train
        n_fast = enable_fast_train(model, dgrad=True)
        if n_fast <= 0:
            raise SystemExit(f"XFR REFUSED: enable_fast_train patched {n_fast} modules")
    else:
        from experts4bit_qlora.engines.ckpt_offload import enable_checkpoint_offload
        enable_checkpoint_offload(model, explicit=False, mode="reentrant")
    return tok, pad_id, model, n_fast, off.offload_handles(model), kit


def reset(model, named, snapshot, handles):
    """XMB's ``reset``: adapters back to the snapshot, no grads, every offloaded layer evicted, caches reset, seeds."""
    import numpy as np
    import torch

    from experts4bit_qlora.engines import offload as off

    with torch.no_grad():
        for (_, p), s in zip(named, snapshot):
            p.copy_(s)
            p.grad = None
    for h in handles:
        h.evict()
    off._ExpertOffload._resident = None
    off.reset_offload_stats()
    gc.collect()
    _sync()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


def _xmb():
    from experts4bit_qlora.engines import layer_major as lm
    return {"dispatches": lm.XMB_STATS["dispatches"], "micro_batches": lm.XMB_STATS["micro_batches"]}


class Recorder:
    """A forward hook on every layer's gate. A call under ``no_grad`` is the forward (kept: input rows, logits, weights,
    indices, on the device); a call under grad is the reentrant checkpoint's recompute (counted only)."""

    def __init__(self, gates):
        self.gates, self.handles = gates, []
        self.clear()

    def clear(self):
        n = len(self.gates)
        self.kept = [[] for _ in range(n)]
        self.recompute = [0] * n

    def attach(self):
        for la, g in enumerate(self.gates):
            self.handles.append(g.register_forward_hook(self._hook(la)))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, la):
        def hook(_mod, args, out):
            import torch
            if torch.is_grad_enabled():
                self.recompute[la] += 1
                return
            logits, weights, idx = out
            self.kept[la].append((args[0].detach().reshape(-1, args[0].shape[-1]), logits.detach(), weights.detach(),
                                  idx.detach()))
        return hook


def canon(x, logits, weights, idx):
    """One layer's concatenated record: sorted indices, the weights in index order, and the raw logits and input."""
    import torch
    srt, perm = torch.sort(idx, dim=1)
    return {"x": x, "logits": logits, "w": torch.gather(weights, 1, perm), "idx": srt, "raw": idx}


def compare(a, b, with_input=True):
    """Row-wise byte differences of record ``a`` against ``b`` (the reference): rows (lists) whose sets, logits, weights and
    (if asked) inputs differ, and rows whose top-8 ORDER differs (unsorted indices; the combine sums in slot order)."""
    out = {"sets": torch_rows((a["idx"] != b["idx"]).any(1)), "order": torch_rows((a["raw"] != b["raw"]).any(1)),
           "logits": torch_rows((_bits(a["logits"]) != _bits(b["logits"])).any(1)),
           "weights": torch_rows((_bits(a["w"]) != _bits(b["w"])).any(1))}
    if with_input:
        out["input"] = torch_rows((_bits(a["x"]) != _bits(b["x"])).any(1))
    return out


def torch_rows(mask):
    return [int(i) for i in mask.nonzero().flatten().tolist()]


def hashes(rec):
    return {"logits": _sha(rec["logits"]), "w": _sha(rec["w"]), "idx": _sha(rec["idx"])}


def recorded_pass(model, batches, w, handles, g, rec, n_rows):
    """One ``layer_major_step`` at ``g`` with the recorder on. Returns (per-layer records, losses, counts, xmb delta)."""
    import torch

    from experts4bit_qlora.engines.layer_major import layer_major_step

    rec.clear()
    x0 = _xmb()
    losses = layer_major_step(model, batches, w, handles=handles, moe_group=g)
    _sync()
    x1 = _xmb()
    layers, kept_calls = [], []
    for la, calls in enumerate(rec.kept):
        kept_calls.append(len(calls))
        cat = [torch.cat([c[i] for c in calls]) for i in range(4)] if calls else None
        layers.append(canon(*cat) if cat is not None else None)
    rows = [None if r is None else int(r["idx"].shape[0]) for r in layers]
    counts = {"kept_calls": kept_calls, "recompute_calls": list(rec.recompute), "rows": rows, "rows_expected": n_rows}
    rec.clear()
    return layers, [float(x) for x in losses], counts, {k: x1[k] - x0[k] for k in x1}


def replay(gates, ref_layers, sizes):
    """Each gate alone, under no_grad, on G1a's own router inputs: per micro-batch (R1), the g = 2 groups (R2), the whole
    step (R4), concatenated as the dispatch concatenates them."""
    import torch
    out = {}
    with torch.no_grad():
        for name, g in REPLAYS:
            recs = []
            for la, gate in enumerate(gates):
                x = ref_layers[la]["x"]
                parts = [gate(x[s:e]) for s, e in groups(sizes, g)]
                recs.append(canon(x, *[torch.cat([p[i] for p in parts]) for i in range(3)]))
            out[name] = recs
    _sync()
    return out


def boundary(logits, k=TOP_K):
    """G1a's k-th and (k+1)-th largest logits per row, as float32 hex pairs."""
    import torch
    top = torch.topk(logits.float(), k + 1, dim=1).values[:, k - 1:k + 1].cpu()
    return top.contiguous().view(-1).numpy().tobytes().hex()


def warmup(model, named, snapshot, handles, batches, w):
    """layer_major_step at g = 1, 2, 4 (XMB's order; the model out of the split's verified set before g = 4), the guard
    cleared before each call and copied after it; a reset after each. A raise is recorded and ends the warm-up."""
    from experts4bit_qlora.engines import layer_major as lm
    from experts4bit_qlora.engines import offload as off

    rec = {"calls": [], "error": None}
    for g in WARMUP_GROUPS:
        if g == 4:
            lm._XMB_VERIFIED.discard(model)
        lm.XMB_STATS["guard"] = None
        call = {"moe_group": g}
        try:
            losses = lm.layer_major_step(model, batches, w, handles=handles, moe_group=g)
            _sync()
            call["losses_hex"] = _hexf(losses)
        except Exception as e:                      # recorded for the reducer; nothing after it runs
            call["error"] = {"type": type(e).__name__, "message": str(e)[:600]}
            rec["error"] = call["error"] | {"moe_group": g}
        call["stagings"] = len(off._stats().copies)
        gd = lm.XMB_STATS["guard"]
        call["guard"] = None if gd is None else {**json.loads(json.dumps(gd)), "stock_hex": _hexf(gd["stock"]),
                                                 "grouped_hex": _hexf(gd["grouped"])}
        rec["calls"].append(call)
        reset(model, named, snapshot, handles)
        print("XFR_WARMUP " + json.dumps(call)[:1200], flush=True)
        if "error" in call:
            break
    return rec


def _versions(revision):
    import importlib.metadata as md

    import torch
    import transformers

    def commit(dist):
        try:
            return json.loads(md.distribution(dist).read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
        except Exception:
            return None

    def ver(dist):
        try:
            return md.version(dist)
        except Exception:
            return None

    return {"torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": ver("bitsandbytes"),
            "gnf4": ver("grouped-nf4-gemm"), "gnf4_commit": commit("grouped-nf4-gemm"), "e4b": ver("experts4bit-qlora"),
            "e4b_commit": commit("experts4bit-qlora"), "e4b_sha_env": os.environ.get("E4B_SHA"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "cc": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
            "model_revision": revision}


def run(a):
    import torch

    from experts4bit_qlora.engines import ckpt_offload

    device = "cuda" if (torch.cuda.is_available() and not a.smoke) else "cpu"
    t0 = time.perf_counter()
    tok, pad_id, model, n_fast, handles, kit = load(a.model, device, a.smoke, a.router)
    load_s = round(time.perf_counter() - t0, 1)
    print("XFR_LOAD " + json.dumps({"router": a.router, "seconds": load_s, "n_fast": n_fast, "n_offloaded": len(handles)}),
          flush=True)
    from experts4bit_qlora.engines import offload as off
    rows = [P.encode(tok, ex) for ex in json.load(open(a.data))]
    plan = P.micro_batches(rows[: N_STEPS * ACCUM * MB_ROWS + 4 * HELD_ROWS], N_STEPS)      # XMB's call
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
    k = int(gates[0].top_k)                                 # 8 on Qwen3-30B-A3B; the rehearsal's tiny model routes 2
    out = {"router": a.router, "model": a.model, "versions": _versions(a.revision), "smoke": bool(a.smoke),
           "n_layers": len(gates), "top_k": k, "n_fast": n_fast, "n_offloaded": len(handles),
           "ckpt": dict(ckpt_offload.CKPT_OFFLOAD_STATS), "load_s": load_s, "adapter_sha_snapshot": snap_hash,
           "fixture": {"widths": widths, "positions": sizes, "lengths": lengths, "real_tokens": real},
           "frl_switch": kit.record}
    off.reset_offload_stats()
    out["warmup"] = warmup(model, named, snapshot, handles, batches, w)
    path = os.path.join(a.outdir, f"xfr_{a.router}.json")

    def dump():
        out["receipt"] = kit.receipt({})
        with open(path, "w") as f:
            json.dump(out, f)

    dump()                                                  # the warm-up survives whatever follows
    if out["warmup"]["error"] is not None:
        print("XFR_STOP the warm-up raised " + json.dumps(out["warmup"]["error"])[:400], flush=True)
        return 0
    n_rows = sum(sizes)
    rec = Recorder(gates)
    passes, ref, prev = {}, None, None
    out["passes"] = passes
    try:
        rec.attach()
        try:
            for name, g in PASSES:
                start = P.adapter_hash([p for _, p in named])
                recs, losses, counts, xd = recorded_pass(model, batches, w, handles, g, rec, n_rows)
                reset(model, named, snapshot, handles)
                passes[name] = {"moe_group": g, "losses_hex": _hexf(losses), "counts": counts, "xmb": xd,
                                "adapter_sha_at_start": start}
                print("XFR_PASS " + json.dumps({"pass": name, "g": g, "losses": losses, "xmb": xd}), flush=True)
                if any(r is None for r in recs):
                    raise RuntimeError(f"pass {name}: a layer's gate kept no call")
                passes[name]["hashes"] = [hashes(r) for r in recs]
                passes[name]["logits_dtypes"] = sorted({str(r["logits"].dtype) for r in recs})
                passes[name]["weights_dtypes"] = sorted({str(r["w"].dtype) for r in recs})
                if name == "G1a":
                    ref = recs                              # G1a's inputs stay on the device for the replay
                    passes[name]["boundary_hex"] = [boundary(r["logits"], k) for r in ref]
                    continue
                passes[name]["diff_vs_G1a"] = [compare(r, ref[la]) for la, r in enumerate(recs)]
                if name == "G4":
                    passes[name]["diff_vs_G2"] = [compare(r, prev[la], with_input=False) for la, r in enumerate(recs)]
                for r in recs:
                    r.pop("x")                              # only G1a's inputs are kept past their pass
                prev = recs if name == "G2" else None
                del recs
                gc.collect()
        finally:
            rec.detach()
        prev = None
        rp = replay(gates, ref, sizes)
        reps = {}
        for name, recs in rp.items():
            reps[name] = {"hashes": [hashes(r) for r in recs]}
            if name == "R1":
                reps[name]["diff_vs_G1a"] = [compare(r, ref[la], with_input=False) for la, r in enumerate(recs)]
            else:
                reps[name]["diff_vs_R1"] = [compare(r, rp["R1"][la], with_input=False) for la, r in enumerate(recs)]
        out["replay"] = reps
        del rp
        complete = True
    except Exception as e:                                  # recorded; the reducer reads what exists
        out["error"] = {"type": type(e).__name__, "message": str(e)[:600]}
        complete = False
        print("XFR_ERROR " + json.dumps(out["error"]), flush=True)
    dump()
    print("XFR_DONE " + json.dumps({"router": a.router, "real_tokens": real, "positions": sizes, "complete": complete}),
          flush=True)
    return 0


def self_test():
    n = 0
    assert groups([114, 184, 332, 486], 1) == [(0, 114), (114, 298), (298, 630), (630, 1116)]
    assert groups([114, 184, 332, 486], 2) == [(0, 298), (298, 1116)]
    assert groups([114, 184, 332, 486], 4) == [(0, 1116)]
    assert groups([5, 6, 7], 2) == [(0, 11), (11, 18)]
    n += 1
    assert PASSES == (("G1a", 1), ("G2", 2), ("G4", 4), ("G1b", 1)) and WARMUP_GROUPS == (1, 2, 4)
    assert REPLAYS == (("R1", 1), ("R2", 2), ("R4", 4)) and VARIANTS == ("bf16", "fp32")
    assert (ACCUM, MB_ROWS, SEED, R, ALPHA, N_STEPS, HELD_ROWS) == (4, 2, 3407, 16, 16, 34, 16)
    n += 1
    try:
        import torch
    except ImportError:
        print(f"xfr_box self-test OK ({n} cases; torch absent, the tensor cases skipped)")
        return 0
    lg = torch.tensor([[3.0, 1.0, 2.0, 0.5], [0.0, 1.0, 1.0, 2.0]]).to(torch.bfloat16)
    wt = torch.tensor([[0.6, 0.4], [0.5, 0.5]]).to(torch.bfloat16)
    ix = torch.tensor([[0, 2], [3, 1]])
    a = canon(torch.zeros(2, 3), lg, wt, ix)
    assert a["idx"].tolist() == [[0, 2], [1, 3]] and a["w"].float().tolist() == [[0.6015625, 0.400390625], [0.5, 0.5]]
    n += 1
    b = canon(torch.zeros(2, 3), lg.clone(), wt.clone(), torch.tensor([[2, 0], [1, 3]]))   # the same sets, another order
    c = compare(b, a)
    assert c["sets"] == [] and c["logits"] == [] and c["input"] == [] and c["order"] == [0, 1], c
    assert c["weights"] == [0], c          # row 0's weights in index order are swapped: (0.4, 0.6) against (0.6, 0.4)
    n += 1
    d = canon(torch.ones(2, 3), lg.clone(), wt.clone(), torch.tensor([[0, 1], [3, 1]]))
    lg2 = lg.clone()
    lg2[1, 0] = -0.0                          # -0.0 and 0.0 compare equal but are other bytes
    d["logits"] = lg2
    c = compare(d, a)
    assert c["sets"] == [0] and c["input"] == [0, 1] and c["logits"] == [1], c
    n += 1
    bh = bytes.fromhex(boundary(torch.tensor([[9.0, 8, 7, 6, 5, 4, 3, 2, 1, 0]]), k=8))
    import struct
    assert struct.unpack("<2f", bh) == (2.0, 1.0)
    n += 1
    print(f"xfr_box self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--router", choices=VARIANTS)
    p.add_argument("--model")
    p.add_argument("--data", help="alpaca rows as a JSON list (the staged slice)")
    p.add_argument("--outdir")
    p.add_argument("--revision", default=None, help="the model revision, recorded")
    p.add_argument("--smoke", action="store_true", help="the kit's CPU rehearsal: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.router and a.model and a.data and a.outdir):
        p.error("--router, --model, --data and --outdir are required")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())

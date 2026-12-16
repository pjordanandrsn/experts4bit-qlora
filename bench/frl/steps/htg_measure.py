# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG, Level 2 (bench/htg/HTG-PREREG.md, #2191): ONE process per call.

    capture    --placement A|B                 arm R; saves layer 0's and the last layer's inputs
    standalone --placement A|B --arm R|T       M1, M2, M3 on the captured inputs
    step       --arm R|T --draw N              M4 on placement A: warm step, re-init, eight steps

The arm is E4B_HYBRID_TRAIN_GATHER in the environment, which enable_hybrid_train reads; --arm must agree with it.
Fixture: bench/hybrid-g5/g5_run.py's batch, seeds and adapter re-init, restated here so this file runs alone.
Family (Amendment 7): an htg_family.env in the working directory, read with htg_family.py beside this file; without
one, nothing about the family is read or written and the process is the registration's.
Every process writes one htg-proc/1 receipt. bench/htg/htg_reduce.py reads them; nothing here decides a verdict.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

SEQ, STEPS, LR = 128, 8, 1e-4                    # g5_run.py's fixture
FIXTURE_BATCHES = (8, 32)                        # 8: the registration's 1,024 tokens; 32: Amendment 5's 4,096
BATCH = int(os.environ.get("HTG_BATCH", "8"))
if BATCH not in FIXTURE_BATCHES:
    raise SystemExit(f"HTG_BATCH={BATCH}: registered fixtures are batch {FIXTURE_BATCHES} x {SEQ}")
SEED_A, SEED_B, SEED_UP = 1689, 1690, 1691       # HTG-PREREG: adapters' A, B, and the upstream gradient
SCALES = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)
SHARE_MIN = 0.1
M3_CALLS, M3_DISCARD = 20, 4
ARM_FLAG = {"R": "rows", "T": "tokens"}
FRL = None                       # FRL change: the router switch's hooks, set by bench/frl/frl_measure_steps.py (frl_router.Kit)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_tensor(t) -> str:
    import torch
    t = t.detach().contiguous().cpu()
    as_int = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return _sha_bytes(str(t.dtype).encode() + str(tuple(t.shape)).encode() + t.view(as_int).numpy().tobytes())


def _ratio(a, b) -> float:
    """||a - b|| / ||b|| in fp64."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def _family():
    """Amendment 7: (name, htg_family module) for the htg_family.env in the working directory, as htg_run.sh reads it,
    or (None, None) without one. A file the table refuses stops the process before the model loads."""
    if not Path("htg_family.env").exists():
        return None, None
    spec = importlib.util.spec_from_file_location("htg_family", Path(__file__).resolve().parent / "htg_family.py")
    fam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fam)
    try:
        return fam.staged("."), fam
    except ValueError as exc:
        raise SystemExit(f"htg_family.env: {exc}") from None


def _manifest(placement: str, n_layers: int, n_experts: int, here: Path):
    if placement == "A":
        from experts4bit_qlora.train import placement_manifest
        m = placement_manifest(n_layers, n_experts, 1.0)
        return m, _sha_bytes((json.dumps(m, indent=2, sort_keys=True) + "\n").encode())
    path = here / "placement_b.json"
    return json.loads(path.read_text()), _sha_file(path)


def _load(args):
    """The model on its arena, with the hybrid training seam on. Returns everything a stage needs."""
    import torch
    from transformers import AutoTokenizer
    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.engines import hybrid_train as ht
    from experts4bit_qlora.engines.hot_residency import target_modules
    from experts4bit_qlora.lora import ExpertsLoRA

    want = ARM_FLAG[args.arm]
    got = ht._gather_mode()
    if got != want:
        raise SystemExit(f"--arm {args.arm} needs E4B_HYBRID_TRAIN_GATHER={want}; the environment says {got}")
    family, fam = _family()
    torch.manual_seed(args.seed)                          # FRL change: the seed s sets the global seed
    tok = AutoTokenizer.from_pretrained(args.snap)
    model, cfg = load_moe_4bit_streaming(args.snap, "cuda", torch.bfloat16, r=8, alpha=16, quant_type="nf4",
                                         arena=args.arena, arena_train=True)
    mods = target_modules(model)
    n_layers, n_experts = len(mods), mods[0].num_experts
    manifest, manifest_sha = _manifest(args.placement, n_layers, n_experts, Path(__file__).resolve().parent)
    n = ht.enable_hybrid_train(model, args.arena, manifest, hot_rows=max(n_experts, 128), threads=args.threads)
    lora_of = {id(m.base): m for _, m in model.named_modules() if isinstance(m, ExpertsLoRA)}
    hosts = [lora_of.get(id(m), m) for m in mods]
    g = torch.Generator().manual_seed(args.seed)          # FRL change: the seed s sets the token ids
    ids = torch.randint(0, tok.vocab_size, (BATCH, SEQ), generator=g).to("cuda")        # g5_run._fixed_batch
    ctx = {"torch": torch, "ht": ht, "model": model, "mods": mods, "hosts": hosts, "ids": ids,
           "enable_count": n, "n_layers": n_layers, "n_experts": n_experts, "manifest_sha": manifest_sha,
           "flag": got, "loras": [h for h in hosts if isinstance(h, ExpertsLoRA)]}
    if family is not None:             # what this process loaded, for the reducer to bind to the table: the snapshot's
        text = getattr(cfg, "text_config", None) or cfg     # revision, the experts per module, and the config the
        ctx["family"] = fam.receipt_block(family, revision=Path(args.snap).name, experts=n_experts,   # loader built from
                                          top_k=text.num_experts_per_tok, hidden=text.hidden_size)
    ctx["seed"] = args.seed                               # FRL change: the seed s, for the re-init and the receipt
    FRL.switch(model)                                     # FRL change: the router switch, after the load, before any hook
    return ctx


def _reinit_adapters(ctx):
    """g5_run._reinit_adapters: A normal(std 1/r), B zero, the same seed and module order in every process."""
    torch = ctx["torch"]
    from experts4bit_qlora.lora import ExpertsLoRA
    torch.manual_seed(ctx["seed"])                        # FRL change: the seed s
    gen = torch.Generator().manual_seed(ctx["seed"])      # FRL change: a CPU generator: a CUDA one fills by SM count
    shas = []                                             # FRL change: the sha256 of every adapter tensor, after
    for name, mod in ctx["model"].named_modules():        # FRL change: the module's name, for those hashes
        if isinstance(mod, ExpertsLoRA):
            for p in (mod.gate_up_lora_A, mod.down_lora_A):       # FRL change: A from the CPU generator, in order
                cpu = torch.nn.init.normal_(torch.empty(p.shape, dtype=torch.float64), std=1.0 / mod.r,   # FRL change
                                            generator=gen)                                         # FRL change
                with torch.no_grad():                                                             # FRL change
                    p.copy_(cpu.to(p.dtype))              # FRL change: drawn on the CPU in fp64, copied to the GPU
            torch.nn.init.zeros_(mod.gate_up_lora_B)
            torch.nn.init.zeros_(mod.down_lora_B)
            mod._delegate_ok = None
            shas += [[f"{name}.{t}", _sha_tensor(getattr(mod, t))] for t in (   # FRL change: each adapter tensor
                "gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")]                # FRL change
    ctx["adapter_sha256"] = shas                          # FRL change


def _receipt(args, ctx, extra):
    import importlib.metadata as md
    torch, ht = ctx["torch"], ctx["ht"]
    stats = ht.hybrid_train_stats(ctx["model"])
    rec = {"schema": "htg-proc/1", "stage": args.stage, "arm": args.arm, "placement": args.placement,
           "flag_at_enable": ctx["flag"], "enable_count": ctx["enable_count"], "n_layers": ctx["n_layers"],
           "manifest_sha256": ctx["manifest_sha"],
           "counters": [[s["train_forward_calls"], s["token_gather_calls"]] for s in stats],
           "stats_gather": sorted({s["gather"] for s in stats}),
           "versions": {"torch": torch.__version__, "transformers": md.version("transformers"),
                        "experts4bit-qlora": md.version("experts4bit-qlora"),
                        "grouped-nf4-gemm": md.version("grouped-nf4-gemm"),
                        "e4b_sha": os.environ.get("E4B_SHA", "UNKNOWN"), "gnf4_sha": os.environ.get("GNF4_SHA", "UNKNOWN")},
           "gpu": torch.cuda.get_device_name(),
           "fixture": {"batch": BATCH, "seq": SEQ, "seed": ctx["seed"]}}                         # FRL change: s
    if "family" in ctx:
        rec["family"] = ctx["family"]
    rec.update(extra)
    rec["frl"] = FRL.receipt(ctx)                         # FRL change: the switch's evidence, the probe's dtype, the step's
    Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")
    print("HTG_RECEIPT " + json.dumps({k: rec[k] for k in ("stage", "arm", "placement", "enable_count")}), flush=True)


# --------------------------------------------------------------------------- #
# capture
# --------------------------------------------------------------------------- #

def stage_capture(args):
    ctx = _load(args)
    torch = ctx["torch"]
    _reinit_adapters(ctx)                                  # every B zero
    layers = (0, ctx["n_layers"] - 1)
    got, saved = {}, {}
    for la in layers:
        host = ctx["hosts"][la]
        saved[la] = host.forward

        def cap(hidden, top_k_index, top_k_weights, _la=la, _fwd=host.forward):
            got[_la] = (hidden.detach().clone(), top_k_index.detach().clone(), top_k_weights.detach().clone())
            return _fwd(hidden, top_k_index, top_k_weights)
        host.forward = cap
    ctx["model"].eval()
    with torch.no_grad():
        ctx["model"](input_ids=ctx["ids"])
    files = {}
    for la in layers:
        ctx["hosts"][la].forward = saved[la]
        hidden, idx, wts = got[la]
        path = Path(args.captures) / f"capture_{args.placement}_L{la}.pt"
        torch.save({"hidden": hidden.cpu(), "top_k_index": idx.cpu(), "top_k_weights": wts.cpu()}, path)
        files[str(la)] = {"file": path.name, "sha256": _sha_file(path), "tokens": int(hidden.shape[0]),
                          "k": int(idx.shape[1]), "hidden": int(hidden.shape[1]), "dtype": str(hidden.dtype)}
    _receipt(args, ctx, {"captures": files})


# --------------------------------------------------------------------------- #
# standalone: M1, M2, M3
# --------------------------------------------------------------------------- #

def _bus_rows(ctx, la, idx):
    plan = ctx["ht"]._make_plan(ctx["mods"][la]._hot_residency, idx.reshape(-1).to("cuda"))
    return {b["bus"]: int(b["rr"].numel()) for b in plan.buses}


def _call(ctx, la, cap, requires_grad):
    """One standalone _train_forward on layer la. Returns (output, input leaf or None)."""
    host = ctx["hosts"][la]
    st = ctx["mods"][la]._hot_residency
    stats = getattr(host, "_e4b_hybrid_train_stats")
    x = cap["hidden"].clone().requires_grad_() if requires_grad else cap["hidden"]
    lora = host if host is not ctx["mods"][la] else None
    out = ctx["ht"]._train_forward(st, lora, x, cap["top_k_index"], cap["top_k_weights"], ctx["flag"], stats)
    return out, (x if requires_grad else None)


def _grads(ctx, la, cap, upstream):
    """Input gradient and the four adapter gradients for the fixed upstream gradient."""
    lora = ctx["hosts"][la]
    params = (lora.gate_up_lora_A, lora.gate_up_lora_B, lora.down_lora_A, lora.down_lora_B)
    for p in params:
        p.grad = None
    out, x = _call(ctx, la, cap, True)
    out.backward(upstream)
    return x.grad.detach().clone(), [p.grad.detach().clone() for p in params]


def _set_b(ctx, la, scale):
    """HTG-PREREG M2: manual_seed(1690), gate_up_lora_B then down_lora_B with normal_(std=1.0), times one scale."""
    torch = ctx["torch"]
    lora = ctx["hosts"][la]
    with torch.no_grad():
        torch.manual_seed(SEED_B)
        torch.nn.init.normal_(lora.gate_up_lora_B, std=1.0)
        torch.nn.init.normal_(lora.down_lora_B, std=1.0)
        base = _sha_tensor(lora.gate_up_lora_B) + _sha_tensor(lora.down_lora_B)
        lora.gate_up_lora_B.mul_(scale)
        lora.down_lora_B.mul_(scale)
    lora._delegate_ok = None
    return _sha_bytes(base.encode())


def _share(ctx, la, cap, upstream, scale):
    """The gate_up delta's share of the input gradient at this scale: ||g(B) - g(B')|| / ||g(B)||."""
    torch = ctx["torch"]
    _set_b(ctx, la, scale)
    g_full, _ = _grads(ctx, la, cap, upstream)
    lora = ctx["hosts"][la]
    with torch.no_grad():
        lora.gate_up_lora_B.zero_()
    g_cut, _ = _grads(ctx, la, cap, upstream)
    return _ratio(g_cut, g_full)


def _zero_b(ctx, la):
    torch = ctx["torch"]
    lora = ctx["hosts"][la]
    with torch.no_grad():
        lora.gate_up_lora_B.zero_()
        lora.down_lora_B.zero_()


def stage_standalone(args):
    ctx = _load(args)
    torch = ctx["torch"]
    _reinit_adapters(ctx)
    ctx["model"].train()
    layers = (0, ctx["n_layers"] - 1)
    cap_receipt = json.loads((Path(args.captures) / f"capture_{args.placement}.json").read_text())
    caps, ups, cap_ok = {}, {}, True
    for la in layers:
        meta = cap_receipt["captures"][str(la)]
        path = Path(args.captures) / meta["file"]
        cap_ok = cap_ok and _sha_file(path) == meta["sha256"]
        caps[la] = {k: v.to("cuda") for k, v in torch.load(path).items()}
        g = torch.Generator().manual_seed(SEED_UP)
        ups[la] = torch.randn(caps[la]["hidden"].shape, generator=g).to("cuda", caps[la]["hidden"].dtype)

    # the B scale: found in arm R, read back in arm T
    scale_path = Path(args.captures) / f"scale_{args.placement}.json"
    if args.arm == "R":
        scale, shares, tried = None, {}, []
        for s in SCALES:
            shares = {la: _share(ctx, la, caps[la], ups[la], s) for la in layers}
            for la in layers:
                _zero_b(ctx, la)
            tried.append({"scale": s, "shares": {str(la): shares[la] for la in layers}})
            if all(v >= SHARE_MIN for v in shares.values()):
                scale = s
                break
        scale_rec = {"scale": scale if scale is not None else SCALES[-1], "reached": scale is not None, "tried": tried}
        scale_path.write_text(json.dumps(scale_rec) + "\n")
    else:
        scale_rec = json.loads(scale_path.read_text())
    scale = scale_rec["scale"]

    cells = {}
    for la in layers:
        cap, up = caps[la], ups[la]
        b_sha = _set_b(ctx, la, scale)
        host = ctx["hosts"][la]
        cell = {"bus_rows": _bus_rows(ctx, la, cap["top_k_index"]), "b_base_sha256": b_sha,
                "a_sha256": _sha_bytes((_sha_tensor(host.gate_up_lora_A) + _sha_tensor(host.down_lora_A)).encode())}

        # M1: forward bytes, under grad and no_grad (arm R twice, for its self-pair)
        m1 = []
        for _ in range(2 if args.arm == "R" else 1):
            out, _x = _call(ctx, la, cap, True)
            with torch.no_grad():
                out_ng, _n = _call(ctx, la, cap, False)
            m1.append({"grad": _sha_tensor(out), "no_grad": _sha_tensor(out_ng)})
            del out, out_ng, _x
        cell["m1"] = m1

        # M2: gradients (arm R three evaluations, arm T two)
        evals = [_grads(ctx, la, cap, up) for _ in range(3 if args.arm == "R" else 2)]
        cell["m2_adapter_sha256"] = [[_sha_tensor(a) for a in ad] for _g, ad in evals]
        gins = [g for g, _ad in evals]
        cell["m2_self_pair"] = max(_ratio(gins[i], gins[j]) for i in range(len(gins)) for j in range(len(gins)) if i != j)
        cell["m2_input_grad_norm"] = float(gins[0].double().norm())
        if args.arm == "R":
            for i, g in enumerate(gins):
                torch.save(g.cpu(), Path(args.captures) / f"gin_R_{args.placement}_L{la}_{i}.pt")
        else:
            refs = [torch.load(Path(args.captures) / f"gin_R_{args.placement}_L{la}_{i}.pt").to("cuda") for i in range(3)]
            cell["m2_ratio"] = max(_ratio(g, r) for g in gins for r in refs)     # the largest over every T and R evaluation
        del evals, gins

        # M3: allocation of one layer forward, grad enabled and input requiring grad; no_grad reported beside it
        for mode, key in ((True, "m3_grad_bytes"), (False, "m3_no_grad_bytes")):
            peaks = []
            for _ in range(M3_CALLS + M3_DISCARD):
                x = cap["hidden"].clone().requires_grad_() if mode else None
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                host = ctx["hosts"][la]
                stats = getattr(host, "_e4b_hybrid_train_stats")
                with torch.set_grad_enabled(mode):
                    out = ctx["ht"]._train_forward(ctx["mods"][la]._hot_residency, host, x if mode else cap["hidden"],
                                                   cap["top_k_index"], cap["top_k_weights"], ctx["flag"], stats)
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - base)
                del out, x
            peaks = sorted(peaks[M3_DISCARD:])
            cell[key] = {"median": (peaks[len(peaks) // 2 - 1] + peaks[len(peaks) // 2]) // 2,
                         "min": peaks[0], "max": peaks[-1], "calls": len(peaks)}
        _zero_b(ctx, la)
        cells[str(la)] = cell
    _receipt(args, ctx, {"cells": cells, "scale": scale_rec, "captures_ok": cap_ok,
                         "measured_layers": list(layers)})


# --------------------------------------------------------------------------- #
# step: M4
# --------------------------------------------------------------------------- #

def _gate_hook(ctx):                                      # FRL change: the gate hook (FRL-PREREG.md, part (b))
    """FRL change: a forward hook on every decoder layer's router. It counts the router's calls and the logits' dtypes,
    and keeps each layer's top-k ids from its first call of each step, on the GPU, until the step's synchronize()."""
    n = len(ctx["model"].model.layers)
    gates = {"calls": [0] * n, "logits_dtypes": [[] for _ in range(n)], "step": None, "steps": []}

    def hook(module, inputs, output, _la):
        logits, _weights, idx = output
        gates["calls"][_la] += 1
        if str(logits.dtype) not in gates["logits_dtypes"][_la]:
            gates["logits_dtypes"][_la].append(str(logits.dtype))
        if gates["step"] is not None and _la not in gates["step"]:
            gates["step"][_la] = idx.detach().clone()             # stays on the GPU: no synchronisation in the step

    for la, layer in enumerate(ctx["model"].model.layers):
        layer.mlp.gate.register_forward_hook(lambda m, i, o, _la=la: hook(m, i, o, _la))
    ctx["gates"] = gates


def _gate_sets(ctx):                                      # FRL change: one step's sets, read after its synchronize()
    """FRL change: per layer, each token's top-k ids sorted, one byte each, as hex."""
    torch, gates = ctx["torch"], ctx["gates"]
    step, gates["step"] = gates["step"], None
    missing = [la for la in range(len(gates["calls"])) if la not in step]
    if missing:
        raise RuntimeError(f"the routers of layers {missing} did not run in this step")
    return [step[la].cpu().sort(dim=-1).values.to(torch.uint8).contiguous().numpy().tobytes().hex()
            for la in range(len(gates["calls"]))]


def _train_loop(ctx, steps):
    torch = ctx["torch"]
    params = [p for n, p in ctx["model"].named_parameters() if p.requires_grad and "lora" in n]
    opt = torch.optim.AdamW(params, lr=LR)
    times, losses = [], []
    gates = ctx.get("gates")                              # FRL change: the gate hook's record (the step stage's)
    if gates is not None:                                 # FRL change
        gates["steps"] = []                               # FRL change: this loop's steps only
    for _ in range(steps):
        torch.cuda.synchronize()
        if gates is not None:                             # FRL change: each layer's next router call is this step's first
            gates["step"] = {}                            # FRL change
        t0 = time.perf_counter()
        out = ctx["model"](input_ids=ctx["ids"], labels=ctx["ids"])
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(float(out.loss))
        if gates is not None:                             # FRL change: copied to the CPU after the step's synchronize()
            gates["steps"].append(_gate_sets(ctx))        # FRL change
    return times, losses


def stage_step(args):
    ctx = _load(args)
    torch = ctx["torch"]
    _gate_hook(ctx)                                       # FRL change: after the switch, before gradient checkpointing
    ctx["model"].gradient_checkpointing_enable()
    ctx["model"].train()
    _train_loop(ctx, 1)                                    # warm
    _reinit_adapters(ctx)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, losses = _train_loop(ctx, STEPS)                # a fresh optimizer inside
    ts = sorted(times)
    ctx["frl_step"] = {"seed": ctx["seed"], "token_ids_sha256": _sha_tensor(ctx["ids"]),   # FRL change: the receipt's
                       "adapter_sha256": ctx["adapter_sha256"], "gate_calls": ctx["gates"]["calls"],   # FRL change
                       "gate_logits_dtypes": ctx["gates"]["logits_dtypes"], "top_k_sets": ctx["gates"]["steps"],
                       "env": {k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "E4B_TRAIN_DETERMINISTIC",
                                                              "E4B_HYBRID_TRAIN_GATHER")}}           # FRL change
    _receipt(args, ctx, {"draw": args.draw, "losses": losses, "step_s": times,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "median_step_s": (ts[len(ts) // 2 - 1] + ts[len(ts) // 2]) / 2,
                         "gradient_checkpointing": "gradient_checkpointing_enable() with no arguments"})


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("capture", "standalone", "step"))
    ap.add_argument("--arm", choices=("R", "T"), default="R")
    ap.add_argument("--placement", choices=("A", "B"), default="A")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--snap", required=True)
    ap.add_argument("--arena", required=True)
    ap.add_argument("--captures", required=True, help="directory shared by the processes of one run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED_A)  # FRL change: the step stage's seed s; 1689 is HTG's own
    return ap


def main():
    if FRL is None:                                       # FRL change: run through bench/frl/frl_measure_steps.py
        raise SystemExit("this copy runs under frl_measure_steps.py, which sets the router switch")   # FRL change
    args = _parser().parse_args()
    if args.stage == "capture" and args.arm != "R":
        raise SystemExit("capture runs in arm R")
    if args.stage == "step" and args.placement != "A":
        raise SystemExit("M4 runs on placement A only")
    {"capture": stage_capture, "standalone": stage_standalone, "step": stage_step}[args.stage](args)


if __name__ == "__main__":
    main()

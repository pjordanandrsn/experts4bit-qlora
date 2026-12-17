# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RFM (bench/rfm/RFM-PREREG.md and its Amendments 1 and 4, #2199): ONE process per call.

    route --arm R|C --draw 1|2     one arm's full pass and its two local passes; one rfm-proc/1 receipt

Arm R keeps every expert base's ``compute_dtype`` at the load's bfloat16; arm C sets it to float32 on all 48 bases. R1 (arm R,
draw 1) also writes the 48 decoder-layer inputs and router logits of its full pass to ``--work``; every other process checks
both files against R1's receipt before reading them. Nothing here decides a verdict: bench/rfm/rfm_reduce.py reads the receipts.

Passes, in this order, each ``model.model(input_ids=ids, use_cache=False)`` under ``torch.no_grad()`` in eval mode:
    full     the plain forward
    local0   every even-index decoder layer reads R1's saved input: the routers of layers 1, 3, ..., 47 are local
    local1   every odd-index decoder layer reads R1's saved input: the routers of layers 2, 4, ..., 46 are local

Family (Amendment 4): an rfm_family.env in the working directory, read with rfm_family.py beside this file, names the model
and its layer count (the passes split its layers the same way); the receipt then carries a family block. Without the file,
nothing about a family is read or written and the process is the registration's.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

BATCH, SEQ = 8, 256
FRL_BATCH = {"mixtral": 16}      # FRL change: the batch is per family (FRL-PREREG.md, part (a)): Mixtral 16 x 256, the rest 8
FRL = None                       # FRL change: the router switch's hooks, set by bench/frl/frl_measure_routes.py (frl_router.Kit)
N_LAYERS, N_EXPERTS, TOP_K = 48, 128, 8
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
# bench/tp4/tp4_arm.py lines 144-146 (and bench/tc1/tc1_arm.py), verbatim: the Unsloth notebooks' Alpaca prompt
ALPACA_PROMPT = ("Below is an instruction that describes a task, paired with an input that provides further context. "
                 "Write a response that appropriately completes the request.\n\n"
                 "### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}")
ARM_DTYPE = {"R": "torch.bfloat16", "C": "torch.float32"}
PASSES = ("full", "local0", "local1")
PARITY = {"local0": 0, "local1": 1}                   # the parity of the layers whose input is R1's
R1_FILES = ("inputs_R1.pt", "logits_R1.pt")
DEV = "cuda"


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


def _f32_hex(t) -> str:
    """A 1-D tensor as little-endian float32 bytes, hex: what rfm_reduce.floats_of reads."""
    return t.detach().float().contiguous().cpu().numpy().astype("<f4").tobytes().hex()


def build_fixture(tok, ds_path):
    """The registered fixture: ds_alpaca.json's train rows in stored order, each rendered with ALPACA_PROMPT, tokenized with
    no special tokens and followed by eos; concatenated; the first BATCH * SEQ ids. Returns (ids as a list, the record)."""
    raw = Path(ds_path).read_bytes()
    ds = json.loads(raw)
    eos = tok.eos_token_id
    if eos is None:
        raise SystemExit("the tokenizer has no eos_token_id")
    ids, rows = [], 0
    for r in ds["train"]:
        text = ALPACA_PROMPT.format(r["instruction"], r.get("input", "") or "", r["output"])
        ids.extend(int(i) for i in tok(text, add_special_tokens=False).input_ids)
        ids.append(int(eos))
        rows += 1
        if len(ids) >= BATCH * SEQ:
            break
    if len(ids) < BATCH * SEQ:
        raise SystemExit(f"the text gives {len(ids)} tokens, fewer than {BATCH * SEQ}")
    ids = ids[:BATCH * SEQ]
    packed = b"".join(int(i).to_bytes(8, "little", signed=True) for i in ids)
    return ids, {"ds_sha256": _sha_bytes(raw), "rows_used": rows, "eos_token_id": int(eos), "batch": BATCH, "seq": SEQ,
                 "token_ids_sha256": _sha_bytes(packed), "tokenizer_class": type(tok).__name__}


# --------------------------------------------------------------------------- #
# the load, the arm, the hooks
# --------------------------------------------------------------------------- #

def _family():
    """Amendment 4: (name, rfm_family module) for the rfm_family.env in the working directory, as rfm_run.sh reads it, or
    (None, None) without one. A file the table refuses stops the process before the model loads."""
    if not Path("rfm_family.env").is_file():
        return None, None
    spec = importlib.util.spec_from_file_location("rfm_family", Path(__file__).resolve().parent / "rfm_family.py")
    fam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fam)
    try:
        return fam.staged("."), fam
    except ValueError as exc:
        raise SystemExit(f"rfm_family.env: {exc}") from None


def _environment():
    """The registration's fixed environment, refused before the model loads if it is not in force."""
    import torch
    env = {"E4B_INFER_GEMV": os.environ.get("E4B_INFER_GEMV"),
           "E4B_REFERENCE_EXPERT_ORDER": os.environ.get("E4B_REFERENCE_EXPERT_ORDER")}
    if env["E4B_INFER_GEMV"] != "0":
        raise SystemExit("RFM runs with E4B_INFER_GEMV=0 (no single-row expert takes the GEMV kernel); the environment "
                         f"says {env['E4B_INFER_GEMV']!r}")
    if env["E4B_REFERENCE_EXPERT_ORDER"]:
        raise SystemExit("RFM runs with E4B_REFERENCE_EXPERT_ORDER unset (the shipped ascending expert order)")
    torch.backends.cuda.matmul.allow_tf32 = False         # arm C's GEMMs and the margin recomputation in full fp32
    torch.set_float32_matmul_precision("highest")
    env.update(allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
               float32_matmul_precision=torch.get_float32_matmul_precision(),
               allow_bf16_reduced_precision_reduction=bool(
                   torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
               CUBLAS_WORKSPACE_CONFIG=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    return env


def _load(args):
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.lora import ExpertsLoRA

    env = _environment()
    family, fam = _family()
    global BATCH                                          # FRL change: the batch is per family
    BATCH = FRL_BATCH.get(family, BATCH)                  # FRL change
    n_layers = fam.FAMILIES[family]["layers"] if family else N_LAYERS
    tok = AutoTokenizer.from_pretrained(args.snap)
    ids, fixture = build_fixture(tok, args.ds)
    t0 = time.perf_counter()
    model, cfg = load_moe_4bit_streaming(args.snap, DEV, torch.bfloat16, r=8, alpha=16, quant_type="nf4")
    load_s = time.perf_counter() - t0
    model.eval()
    layers = list(model.model.layers)
    experts = [layer.mlp.experts for layer in layers]
    if len(layers) != n_layers or not all(isinstance(e, ExpertsLoRA) for e in experts):
        raise SystemExit(f"{len(layers)} layers; the experts are {sorted({type(e).__name__ for e in experts})}: "
                         f"RFM needs {n_layers} ExpertsLoRA stacks")
    FRL.switch(model)                                     # FRL change: the router switch, after the load, before any hook
    switched = 0
    if args.arm == "C":                                   # the arm: one documented attribute, set once
        for e in experts:
            e.base.compute_dtype = torch.float32
            switched += 1
    ids_t = torch.tensor(ids, dtype=torch.long).view(BATCH, SEQ).to(DEV)
    ctx = {"torch": torch, "model": model, "layers": layers, "experts": experts, "ids": ids_t, "env": env,
           "fixture": fixture, "load_s": load_s, "switched": switched, "n_layers": n_layers,
           "state": {"pass": None, "inject": None, "capture": None, "rows": {p: [None] * n_layers for p in PASSES},
                     "injected": {p: [] for p in PASSES}, "margins": None, "ref_logits": None, "logits_out": None},
           "project_calls": {p: [dict() for _ in range(n_layers)] for p in PASSES}}
    if family is not None:             # what this process loaded, for the reducer to bind to the table (Amendment 4): the
        gate0 = layers[0].mlp.gate     # snapshot's revision, the stack, the router, and the config the loader built from
        text = getattr(cfg, "text_config", None) or cfg
        ctx["family"] = fam.receipt_block(
            family, revision=Path(args.snap).resolve().name, layers=len(layers), experts=gate0.num_experts,
            top_k=gate0.top_k, hidden=text.hidden_size, router=f"{type(gate0).__module__}:{type(gate0).__qualname__}")
    return ctx


def _count_projects(ctx):
    """A pass-through counter around each expert base's ``_project`` (ExpertsLoRA calls ``self.base._project``, so an
    instance attribute is what it reaches): calls by (compute_dtype, input dtype), per pass and layer."""
    st, counts = ctx["state"], ctx["project_calls"]
    for la, e in enumerate(ctx["experts"]):
        base = e.base
        orig = base._project

        def counted(packed, absmax, shape, expert_idx, x, compute_dtype, _la=la, _orig=orig):
            d = counts[st["pass"]][_la]
            key = f"{compute_dtype}|{x.dtype}"
            d[key] = d.get(key, 0) + 1
            return _orig(packed, absmax, shape, expert_idx, x, compute_dtype)

        base._project = counted


def _hook_layers(ctx):
    """Per decoder layer: a pre-hook that captures (R1's full pass) or replaces (the local passes) the layer's input, and a
    forward hook on its router that records what the router chose."""
    torch = ctx["torch"]
    import torch.nn.functional as F
    st = ctx["state"]

    def pre(module, args, kwargs, _la):
        hs = args[0] if args else kwargs["hidden_states"]
        if st["capture"] is not None:
            st["capture"][_la] = hs.detach().clone()
        inj = st["inject"]
        if inj is None or _la not in inj:
            return None
        new = inj[_la]
        if new.shape != hs.shape or new.dtype != hs.dtype:
            raise RuntimeError(f"layer {_la}: R1's input is {tuple(new.shape)} {new.dtype}, the layer's {tuple(hs.shape)} {hs.dtype}")
        st["injected"][st["pass"]].append(_la)
        if args:
            return (new,) + tuple(args[1:]), kwargs
        return args, dict(kwargs, hidden_states=new)

    def gate(module, inputs, output, _la):
        logits, _scores, idx = output
        p = st["pass"]
        if st["rows"][p][_la] is not None:
            raise RuntimeError(f"pass {p}: layer {_la}'s router ran twice")
        sets = idx.sort(dim=-1).values
        row = {"sets_hex": sets.to(torch.uint8).contiguous().cpu().numpy().tobytes().hex(),
               "logits_sha256": _sha_tensor(logits), "logits_dtype": str(logits.dtype)}
        ref = st["ref_logits"][_la] if st["ref_logits"] is not None else None
        if ref is not None:                               # description only: how far this pass's logits sit from R1's
            d = (logits.float() - ref.float()).abs()
            bits = torch.int32 if logits.element_size() == 4 else torch.int16    # FRL change: 32-bit patterns for fp32
            row["delta"] = {"changed_share": float((logits.view(bits) != ref.view(bits)).float().mean()),  # FRL change
                            "max_abs": float(d.max()), "mean_abs": float(d.mean())}
        if st["logits_out"] is not None:
            st["logits_out"][_la] = logits.detach().clone()
        if st["margins"] is not None:                     # R1's full pass: the margins, per decision
            k = module.top_k
            srt = logits.float().sort(dim=-1, descending=True).values
            probs = F.softmax(logits, dtype=torch.float, dim=-1)              # the router's own call (line 261)
            psrt = probs.sort(dim=-1, descending=True).values
            shadow = F.linear(inputs[0].float(), module.weight.float())       # the same logits in fp32, TF32 off
            ssrt = shadow.sort(dim=-1, descending=True).values
            st["margins"][_la] = {"l8_hex": _f32_hex(srt[:, k - 1]), "l9_hex": _f32_hex(srt[:, k]),
                                  "p8_hex": _f32_hex(psrt[:, k - 1]), "p9_hex": _f32_hex(psrt[:, k]),
                                  "s_margin_hex": _f32_hex(ssrt[:, k - 1] - ssrt[:, k])}
        if FRL.variant == "bf16":                         # FRL change: the fp32 shadow's top-k set, in every bf16 pass
            sp = F.softmax(F.linear(inputs[0].float(), module.weight.float()), dtype=torch.float, dim=-1)  # FRL change
            row["shadow_sets_hex"] = sp.topk(module.top_k, dim=-1).indices.sort(dim=-1).values.to(       # FRL change
                torch.uint8).contiguous().cpu().numpy().tobytes().hex()                                   # FRL change
        st["rows"][p][_la] = row

    for la, layer in enumerate(ctx["layers"]):
        layer.register_forward_pre_hook(lambda m, a, k, _la=la: pre(m, a, k, _la), with_kwargs=True)
        layer.mlp.gate.register_forward_hook(lambda m, i, o, _la=la: gate(m, i, o, _la))


def _run_pass(ctx, name, inject=None, capture=False, margins=False, keep_logits=False):
    torch, st = ctx["torch"], ctx["state"]
    n = ctx["n_layers"]
    st.update({"pass": name, "inject": inject, "capture": {} if capture else None,
               "margins": [None] * n if margins else None,
               "logits_out": [None] * n if keep_logits else None})
    t0 = time.perf_counter()
    with torch.no_grad():
        ctx["model"].model(input_ids=ctx["ids"], use_cache=False)
    torch.cuda.synchronize()
    if any(r is None for r in st["rows"][name]):
        raise RuntimeError(f"pass {name}: a router did not run")
    return time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# route: one arm's three passes
# --------------------------------------------------------------------------- #

def stage_route(args):
    ctx = _load(args)
    torch, st = ctx["torch"], ctx["state"]
    _count_projects(ctx)
    _hook_layers(ctx)
    work = Path(args.work)
    is_r1 = (args.arm, args.draw) == ("R", 1)
    n = ctx["n_layers"]
    timings = {"load_s": ctx["load_s"]}
    if is_r1:
        timings["full_s"] = _run_pass(ctx, "full", capture=True, margins=True, keep_logits=True)
        inputs = torch.stack([st["capture"][la] for la in range(n)])
        ref = torch.stack([st["logits_out"][la] for la in range(n)])
        work.mkdir(parents=True, exist_ok=True)
        torch.save(inputs.cpu(), work / R1_FILES[0])
        torch.save(ref.cpu(), work / R1_FILES[1])
        r1_files = {name: _sha_file(work / name) for name in R1_FILES}
        margins = st["margins"]
        st.update(capture=None, margins=None, logits_out=None)
    else:
        want = json.loads(Path(args.r1).read_text()).get("r1_files") or {}
        r1_files = {name: _sha_file(work / name) for name in R1_FILES}
        if r1_files != want:
            raise SystemExit(f"R1's work files hash to {r1_files}, not R1's receipt's {want}")
        inputs = torch.load(work / R1_FILES[0]).to(DEV)
        ref = torch.load(work / R1_FILES[1]).to(DEV)
        margins = None
    st["ref_logits"] = ref
    if not is_r1:
        timings["full_s"] = _run_pass(ctx, "full")
    for name in ("local0", "local1"):
        inject = {la: inputs[la] for la in range(n) if la % 2 == PARITY[name]}
        timings[f"{name}_s"] = _run_pass(ctx, name, inject=inject)
    _receipt(args, ctx, r1_files, margins, timings)


def _receipt(args, ctx, r1_files, margins, timings):
    import importlib.metadata as md
    torch = ctx["torch"]
    from experts4bit_qlora.lora import reference_order_stats

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "not installed"

    gate0 = ctx["layers"][0].mlp.gate
    env = dict(ctx["env"], allow_tf32_at_receipt=bool(torch.backends.cuda.matmul.allow_tf32),      # still in force at the end
               float32_matmul_precision_at_receipt=torch.get_float32_matmul_precision())
    rec = {"schema": "rfm-proc/1", "stage": "route", "arm": args.arm, "draw": args.draw,
           "env": env, "reference_order_calls": reference_order_stats()["calls"],
           "model": {"id": ctx["family"]["model"] if "family" in ctx else "Qwen/Qwen3-30B-A3B",
                     "snapshot": Path(args.snap).resolve().name, "n_layers": len(ctx["layers"]),
                     "n_experts": int(gate0.num_experts), "top_k": int(gate0.top_k),
                     "router_weight_dtype": str(gate0.weight.dtype),
                     "attn_implementation": getattr(ctx["model"].config, "_attn_implementation", None)},
           "arm_binding": {"compute_dtypes": [str(e.base.compute_dtype) for e in ctx["experts"]],
                           "switched": ctx["switched"]},
           "project_calls": ctx["project_calls"],
           "injected": ctx["state"]["injected"],
           "fixture": ctx["fixture"],
           "r1_files": r1_files,
           "passes": ctx["state"]["rows"],
           "versions": {"torch": torch.__version__, "transformers": version("transformers"),
                        "bitsandbytes": version("bitsandbytes"), "experts4bit-qlora": version("experts4bit-qlora"),
                        "grouped-nf4-gemm": version("grouped-nf4-gemm"), "e4b_sha": os.environ.get("E4B_SHA", "UNKNOWN")},
           "gpu": torch.cuda.get_device_name(),
           "timings": timings}
    if margins is not None:
        rec["margins"] = margins
    if "family" in ctx:                # Amendment 4; the peak is a description (no earlier box recorded one)
        rec["family"] = ctx["family"]
        rec["memory"] = {"max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                         "max_reserved_bytes": int(torch.cuda.max_memory_reserved())}
    rec["frl"] = FRL.receipt(ctx)                         # FRL change: the switch's evidence and the probe's dtype
    Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")
    print("RFM_RECEIPT " + json.dumps({"arm": args.arm, "draw": args.draw, "switched": ctx["switched"],
                                       "tokens": ctx["fixture"]["token_ids_sha256"][:12]}), flush=True)


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("route",))
    ap.add_argument("--arm", choices=("R", "C"), required=True)
    ap.add_argument("--draw", type=int, choices=(1, 2), required=True)
    ap.add_argument("--snap", required=True, help="the model's snapshot directory (its name is the revision)")
    ap.add_argument("--ds", required=True, help="ds_alpaca.json, as bench/tp4/tp4_alpaca.py builds it")
    ap.add_argument("--work", required=True, help="R1's inputs and logits: outside the directory the driver copies")
    ap.add_argument("--r1", required=True, help="R1's receipt, which every other process checks R1's files against")
    ap.add_argument("--out", required=True)
    return ap


def main():
    if FRL is None:                                       # FRL change: run through bench/frl/frl_measure_routes.py
        raise SystemExit("this copy runs under frl_measure_routes.py, which sets the router switch")   # FRL change
    args = _parser().parse_args()
    {"route": stage_route}[args.stage](args)


if __name__ == "__main__":
    main()

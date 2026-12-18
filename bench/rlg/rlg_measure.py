# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG (bench/rlg/RLG-PREREG.md and its Amendments 1 and 4, #2211): ONE process per call.

    capture                                            R0: the unlocked reference step; writes the lock
    step --arm R|C|F|FS --variant A|B --draw N         one locked training step (and, under A, its local replay)
         [--knob-off ROPE|RMSNORM|QKV|CHUNKED]         FS only: the shipped defaults with one fusion turned off
    swaps --arm C|F                                    single-site swaps under Variant A, one per layer (after a FAIL)

One load per process: Qwen3-30B-A3B resident (NF4 experts, bf16 elsewhere), the expert LoRA adapters seeded (A and B, B
non-zero), gradient checkpointing on, every parameter but the expert adapters frozen, ``E4B_TRAIN_DETERMINISTIC=1``. The arm:

    R    the reference (``ExpertsLoRA.forward``, the per-expert loop), bf16 expert compute as loaded
    C    the same with ``base.compute_dtype = torch.float32`` on all 48 expert stacks: the envelope arm
    F    ``enable_fast_train(model)`` with E4B_FUSED_ROPE, E4B_FUSED_RMSNORM, E4B_TRAIN_FUSE_QKV, E4B_CHUNKED_LM_LOSS at 0
    FS   ``enable_fast_train(model)`` with those four at their shipped defaults (reported only)

THE LOCK. R0 runs the reference's own training step and records, per layer, what its router handed the experts: the
indices in the router's top-k order, the bf16 routing weights, and the MoE block's input. Every later step returns R0's
routes from a forward hook on each layer's ``mlp.gate``:

    Variant A (the gate)       indices and weight VALUES from R0; the weights are a fresh bf16 leaf that takes gradients
    Variant B (diagnostic)     indices from R0; weights = the step's own fp32 softmax gathered there, renormalised, bf16

The router's own top-k is computed and logged (the would-be log), never used. Nothing here decides a verdict:
bench/rlg/rlg_reduce.py reads the receipts. The in-process pieces (``prepare``, ``Instrument``, ``run_step``,
``local_replay``, the statistics) are what tests/test_rlg_stage0.py runs on a tiny model with mutants.

Family (Amendment 4): an rlg_family.env in the working directory, read with rlg_family.py beside this file, names OLMoE,
Mixtral or Qwen3.6 instead. The process then checks the family's layer count, probes the stock routers before any hook is
installed (the order of their three outputs and the routing weights' dtype), builds Variant B with the family's own router
arithmetic, and, for a block with a shared expert (Qwen3.6), records the experts' own output and gradients so the local
replay is read at the experts' boundary; its receipt carries a family block. Without the file nothing about a family is read
or written and the process is the registration's.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

BATCH, SEQ = 2, 256                                   # the first 512 ids of RFM's fixture, in RFM's 256-token rows
N_LAYERS, N_EXPERTS, TOP_K = 48, 128, 8
LORA_R, LORA_ALPHA = 8, 16
SEED_A, SEED_B, B_STD = 2211, 77, 1e-2                # adapters: A normal(std 1/r) from SEED_A, B normal(std B_STD) from SEED_B
QWEN_REV = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
# bench/tp4/tp4_arm.py lines 144-146 (and bench/rfm/rfm_measure.py), verbatim: the Unsloth notebooks' Alpaca prompt
ALPACA_PROMPT = ("Below is an instruction that describes a task, paired with an input that provides further context. "
                 "Write a response that appropriately completes the request.\n\n"
                 "### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}")
ARMS = ("R", "C", "F", "FS")
ARM_DTYPE = {"R": "torch.bfloat16", "C": "torch.float32", "F": "torch.bfloat16", "FS": "torch.bfloat16"}
KNOBS = {"ROPE": "E4B_FUSED_ROPE", "RMSNORM": "E4B_FUSED_RMSNORM", "QKV": "E4B_TRAIN_FUSE_QKV",
         "CHUNKED": "E4B_CHUNKED_LM_LOSS"}           # arm F: all four "0"; arm FS: all four unset (--knob-off: that one "0")
FIXED_ENV = {"E4B_TRAIN_DETERMINISTIC": "1", "E4B_ABSMAX_DQ": "0"}
CUBLAS = (":4096:8", ":16:8")
LORA_NAMES = ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B")
LAYER_STATS = ("moe_out", "moe_in_grad", "w_grad") + LORA_NAMES
GLOBAL_STATS = ("loss", "emb_grad")
REPLAY_STATS = ("out", "h_grad", "w_grad") + LORA_NAMES
LOCK_FILE = "lock_R0.pt"
SAVED = {("R", "A", 1): "rec_R1.pt", ("C", "A", 1): "rec_C1.pt", ("R", "B", 1): "rec_RB.pt", ("C", "B", 1): "rec_CB.pt"}
SMALL = {("C", "A", 1): "small_C1.pt", ("F", "A", 1): "small_F1.pt"}   # loss and dL/d(embeddings): the swaps' additivity
REPLAY_SAVED = {("C", "A", 1): "rep_C1.pt"}
DEV = "cuda"
FAMILY_FILE = "rlg_family.env"
REPLAY_NAMES = {"out": "moe_out", "h_grad": "moe_in_grad", "w_grad": "w_grad", **{n: n for n in LORA_NAMES}}
# Amendment 4, a block with a shared expert (Qwen3.6): the replay runs the routed experts alone, so it is read against the
# step's values at the experts' own boundary, not the block's (whose output and input gradient carry the shared expert).
REPLAY_NAMES_SHARED = dict(REPLAY_NAMES, out="experts_out", h_grad="experts_in_grad")
SHARED_EXTRA = ("experts_out", "experts_in_grad", "experts_out_grad")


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
    return _sha_bytes(str(t.dtype).encode() + str(tuple(t.shape)).encode() + t.reshape(-1).view(as_int).numpy().tobytes())


def build_fixture(tok, ds_path):
    """RFM's fixture (bench/rfm/rfm_measure.py ``build_fixture``), its first BATCH * SEQ = 512 ids: ds_alpaca.json's train
    rows in stored order, each rendered with ALPACA_PROMPT, tokenized with no special tokens and followed by eos;
    concatenated. Returns (ids as a list, the record)."""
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
# the model: adapters, arm, checkpointing (in-process; the Stage 0 test calls these on a tiny model)
# --------------------------------------------------------------------------- #

def lora_modules(model):
    """Each decoder layer's ``mlp.experts``, in layer order."""
    return [layer.mlp.experts for layer in model.model.layers]


def seed_adapters(model, seed_a=SEED_A, seed_b=SEED_B, b_std=B_STD):
    """Every expert adapter from fixed generators, the same bytes in every process and arm: A ~ normal(std 1/r) (the
    constructor's law), B ~ normal(std b_std), drawn on the CPU in fp32 and cast to the adapter dtype. B is non-zero because
    at B = 0 every LoRA A gradient is exactly zero. Returns the sha256 over all A and B bytes, layer by layer."""
    import torch
    ga, gb = torch.Generator().manual_seed(seed_a), torch.Generator().manual_seed(seed_b)
    h = hashlib.sha256()
    with torch.no_grad():
        for mod in lora_modules(model):
            for name in LORA_NAMES:
                p = getattr(mod, name)
                g, std = (ga, 1.0 / mod.r) if name.endswith("_A") else (gb, b_std)
                p.copy_((torch.randn(p.shape, generator=g, dtype=torch.float32) * std).to(p.dtype))
                h.update(_sha_tensor(p).encode())
            mod._delegate_ok = None
    return h.hexdigest()


def adapters_sha(model):
    h = hashlib.sha256()
    for mod in lora_modules(model):
        for name in LORA_NAMES:
            h.update(_sha_tensor(getattr(mod, name)).encode())
    return h.hexdigest()


def prepare(model, arm):
    """The arm on a loaded model: trainable set, adapters, compute dtype, checkpointing, the fused path. Returns a record.

    Order: only the expert adapters train; the adapters are seeded; arm C switches every expert base to fp32; Hugging Face's
    non-reentrant checkpoint is enabled (as experts4bit_qlora/train.py does) and the inputs made to require grad; then arm
    F / FS calls ``enable_fast_train(model)``, which routes the checkpointed layers through e4b's reentrant checkpoint
    (engines/ckpt_offload.py) as it does for any user."""
    import torch

    from experts4bit_qlora.engines import fast
    for name, p in model.named_parameters():
        p.requires_grad_("lora" in name and "experts" in name)
    sha = seed_adapters(model)
    switched = 0
    if arm == "C":
        for mod in lora_modules(model):
            mod.base.compute_dtype = torch.float32
            switched += 1
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    patched = 0
    if arm in ("F", "FS"):
        patched = fast.enable_fast_train(model)
    st = fast.FAST_TRAIN_STATS
    return {"adapters_sha256": sha, "switched": switched, "patched_now": patched,
            "fast_train_stats": {"patched": st["patched"], "skipped": dict(st["skipped"]),
                                 "absmax_dq": st.get("absmax_dq"), "det_gather": st.get("det_gather")},
            "compute_dtypes": [str(m.base.compute_dtype) for m in lora_modules(model)]}


def set_site(model, arm, layer, on):
    """A single-site swap: arm C's fp32 compute or arm F's fused forward at ONE layer, the reference elsewhere."""
    import torch

    from experts4bit_qlora.engines import fast
    mod = lora_modules(model)[layer]
    if arm == "C":
        mod.base.compute_dtype = torch.float32 if on else torch.bfloat16
        return 1
    if on:
        return fast.enable_fast_train(mod)          # a bare ExpertsLoRA is a model of one module (test_fused_train_parity.py)
    return fast.disable_fast_train(mod)


# --------------------------------------------------------------------------- #
# the instrument: the lock, the binding counters, the captures
# --------------------------------------------------------------------------- #

class Lock:
    """R0's routes: per layer the indices [T, k] in the router's top-k order, the bf16 weights [T, k], the MoE input [T, H]."""

    def __init__(self, idx, w, h_in):
        self.idx, self.w, self.h_in = idx, w, h_in

    def save(self, path):
        import torch
        torch.save({"idx": self.idx, "w": self.w, "h_in": self.h_in}, path)

    @classmethod
    def load(cls, path):
        import torch
        d = torch.load(path)
        return cls(d["idx"], d["w"], d["h_in"])


class Instrument:
    """Every hook one step needs, installed once on a prepared model.

    Per layer: a forward pre-hook on ``mlp`` (its input; the gradient into it), a forward hook on ``mlp.gate`` (capture, or
    the lock), a forward pre-hook and hook on ``mlp.experts`` (the forced bytes it was handed; the rows it computed per
    expert), a forward hook on ``mlp`` (its output; the gradient into it), a hook on each adapter parameter (one gradient
    per step). Rows per expert are read where each path computes them: the reference's ``base._project`` (gate_up calls),
    the fused path's ``nf4_qlora.fused_grouped_lora`` (its ``sizes`` and ``expert_ids``). And a hook on the embeddings'
    output (dL/d(embeddings))."""

    def __init__(self, model, family=None):
        import torch
        self.torch = torch
        self.model = model
        self.fam = family                               # Amendment 4: the family table's row, or None (the registration)
        self.shared = bool(family and family["shared_expert"])
        self.layers = list(model.model.layers)
        self.loras = lora_modules(model)
        self.n = len(self.layers)
        self.top_k = int(self.layers[0].mlp.gate.top_k)
        self.n_experts = int(self.layers[0].mlp.gate.num_experts)
        self.st = {"mode": None}
        self._install()

    # ---- installation
    def _install(self):
        st = self.st
        for la, layer in enumerate(self.layers):
            layer.mlp.register_forward_pre_hook(lambda m, a, _la=la: self._mlp_in(_la, a[0]))
            layer.mlp.gate.register_forward_hook(lambda m, i, o, _la=la: self._gate(m, _la, o))
            layer.mlp.experts.register_forward_pre_hook(lambda m, a, _la=la: self._experts_in(_la, a))
            layer.mlp.experts.register_forward_hook(lambda m, a, o, _la=la: self._experts_out(_la, o))
            layer.mlp.register_forward_hook(lambda m, a, o, _la=la: self._mlp_out(_la, o))
            mod = self.loras[la]
            for name in ("gate_up_lora_A", "gate_up_lora_B", "down_lora_A", "down_lora_B"):
                getattr(mod, name).register_hook(lambda g, _la=la, _n=name: self._count(("lora", _la, _n)))
            base = mod.base
            orig = base._project

            def counted(packed, absmax, shape, expert_idx, x, compute_dtype, _la=la, _orig=orig, _base=base):
                call = st.get("call")
                if call is not None and call["layer"] == _la:
                    key = f"{compute_dtype}|{x.dtype}"
                    call["project"][key] = call["project"].get(key, 0) + 1
                    if tuple(shape) == tuple(_base._gate_up_shape):
                        e = int(expert_idx)
                        call["rows"][e] = call["rows"].get(e, 0) + int(x.shape[0])
                return _orig(packed, absmax, shape, expert_idx, x, compute_dtype)

            base._project = counted
        self.model.get_input_embeddings().register_forward_hook(lambda m, a, o: self._emb(o))
        _count_kernel()

    # ---- per-step state
    def begin(self, mode, lock=None, variant="A"):
        """mode: "capture" (R0: record what the router hands the experts), "locked" (a step under the lock), "replay"."""
        torch = self.torch
        dev = next(self.model.parameters()).device
        st = self.st
        _ACTIVE["st"] = st
        st.clear()
        st.update(mode=mode, variant=variant, dev=dev, call=None, counts={}, layer_ev=[_new_layer_ev() for _ in range(self.n)],
                  first_out=[None] * self.n, first_in=[None] * self.n, in_grad=[None] * self.n, out_grad=[None] * self.n,
                  w_grad=[None] * self.n, own=[[] for _ in range(self.n)], handed=[None] * self.n, emb_grad=None,
                  cap_idx=[None] * self.n, cap_w=[None] * self.n, lock=lock, leaves=[None] * self.n, expect=[None] * self.n)
        if self.fam is not None:                          # Amendment 4: the weights' dtype the experts were handed
            for ev in st["layer_ev"]:
                ev.update(weights_dtypes=[])
        if self.shared:                                   # and the routed experts' own output and gradients
            st.update(x_out=[None] * self.n, x_in_grad=[None] * self.n, x_out_grad=[None] * self.n)
            for ev in st["layer_ev"]:
                ev.update(experts_out_recompute_equal=True)
        if lock is not None:
            st["idx_dev"] = [t.to(dev) for t in lock.idx]
            st["w_dev"] = [t.to(dev) for t in lock.w]
            for la in range(self.n):
                st["expect"][la] = torch.bincount(lock.idx[la].reshape(-1), minlength=self.n_experts).tolist()
                if mode == "locked" and variant == "A":
                    leaf = st["w_dev"][la].clone().requires_grad_(True)
                    leaf.register_hook(lambda g, _la=la: self._w_grad(_la, g))
                    st["leaves"][la] = leaf

    def _count(self, key):
        c = self.st.get("counts")
        if c is not None:
            c[key] = c.get(key, 0) + 1

    # ---- hooks
    def _emb(self, out):
        st = self.st
        if st.get("mode") not in ("capture", "locked"):
            return
        st["emb_requires_grad"] = bool(out.requires_grad)
        if out.requires_grad:
            def grab(g):
                self._count(("emb",))
                st["emb_grad"] = g.detach().clone()
            out.register_hook(grab)

    def _mlp_in(self, la, h):
        st = self.st
        if st.get("mode") not in ("capture", "locked"):
            return
        if st["first_in"][la] is None:
            st["first_in"][la] = h.detach().reshape(-1, h.shape[-1]).clone()
        if h.requires_grad:
            def grab(g, _la=la):
                self._count(("in", _la))
                st["in_grad"][_la] = g.detach().reshape(-1, g.shape[-1]).clone()
            h.register_hook(grab)

    def _mlp_out(self, la, out):
        st = self.st
        if st.get("mode") not in ("capture", "locked"):
            return
        o = out.detach().reshape(-1, out.shape[-1])
        ev = st["layer_ev"][la]
        if st["first_out"][la] is None:
            st["first_out"][la] = o.clone()
        else:
            ev["out_recompute_equal"] = ev["out_recompute_equal"] and bool(self.torch.equal(o, st["first_out"][la]))
        if out.requires_grad:
            def grab(g, _la=la):
                self._count(("out", _la))
                st["out_grad"][_la] = g.detach().reshape(-1, g.shape[-1]).clone()
            out.register_hook(grab)

    def _gate(self, module, la, output):
        torch = self.torch
        st = self.st
        mode = st.get("mode")
        if mode not in ("capture", "locked"):
            return None
        logits, scores, idx = output
        ev = st["layer_ev"][la]
        ev["router_calls"] += 1
        ev["router_logits_dtype"] = str(logits.dtype)
        if mode == "capture":
            if st["cap_idx"][la] is None:
                st["cap_idx"][la], st["cap_w"][la] = idx.detach().clone(), scores.detach().clone()
                st["expect"][la] = torch.bincount(idx.detach().reshape(-1).cpu(), minlength=self.n_experts).tolist()
            else:
                ev["router_recompute_equal"] = ev["router_recompute_equal"] and bool(
                    torch.equal(idx, st["cap_idx"][la]) and torch.equal(scores, st["cap_w"][la]))
            st["handed"][la] = (idx, scores)
            return None
        forced = st["idx_dev"][la]
        st["own"][la].append(_would_be(torch, logits, idx, forced, module.top_k))
        if st["variant"] == "A":
            w = st["leaves"][la]
        elif self.fam is not None:                        # Variant B, Amendment 4: the family router's own arithmetic
            vb = self.fam["variant_b"]
            if vb["softmax"] == "float":
                probs = torch.nn.functional.softmax(logits.float(), dim=-1)
            else:
                probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
            v = probs.gather(-1, forced)
            if vb["renorm"]:
                v = v / v.sum(dim=-1, keepdim=True)
            w = v.to(logits.dtype) if vb["cast"] else v
            if w.requires_grad:
                w.register_hook(lambda g, _la=la: self._w_grad(_la, g))
        else:                                             # Variant B: the router's arithmetic with its top-k a gather
            probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
            v = probs.gather(-1, forced)
            if module.norm_topk_prob:
                v = v / v.sum(dim=-1, keepdim=True)
            w = v.to(logits.dtype)
            if w.requires_grad:
                w.register_hook(lambda g, _la=la: self._w_grad(_la, g))
        st["handed"][la] = (forced, w)
        return logits, w, forced

    def _w_grad(self, la, g):
        self._count(("w", la))
        self.st["w_grad"][la] = g.detach().clone()

    def _experts_in(self, la, args):
        torch = self.torch
        st = self.st
        if st.get("mode") is None:
            return
        ev = st["layer_ev"][la]
        ev["experts_calls"] += 1
        handed = st["handed"][la]
        if handed is not None and len(args) >= 3:
            ok = bool(torch.equal(args[1], handed[0]) and args[2].dtype == handed[1].dtype
                      and torch.equal(args[2].detach(), handed[1].detach()))
            ev["forced_seen"] += ok
        st["call"] = {"layer": la, "rows": {}, "project": {}, "kernel": []}
        if self.fam is not None and len(args) >= 3 and str(args[2].dtype) not in ev["weights_dtypes"]:
            ev["weights_dtypes"] = sorted(ev["weights_dtypes"] + [str(args[2].dtype)])
        if self.shared and st.get("mode") in ("capture", "locked") and args[0].requires_grad:
            # Amendment 4: a view of the experts' input, so the hook below receives the routed experts' gradient alone (the
            # block's own input also feeds the shared expert, its gate and the router). The view changes no value.
            x = args[0].view_as(args[0])

            def grab(g, _la=la):
                self._count(("xin", _la))
                st["x_in_grad"][_la] = g.detach().reshape(-1, g.shape[-1]).clone()
            x.register_hook(grab)
            return (x,) + tuple(args[1:])
        return None

    def _experts_out(self, la, out=None):
        st = self.st
        if self.shared and st.get("mode") in ("capture", "locked"):
            self._shared_out(la, out)
        call, st["call"] = st.get("call"), None
        if st.get("mode") is None or call is None:
            return
        ev = st["layer_ev"][la]
        ev["experts_done"] += 1                       # a recompute that Hugging Face's checkpoint stops early never gets here
        for k, v in call["project"].items():
            ev["project_calls"][k] = ev["project_calls"].get(k, 0) + v
        ev["kernel_calls"] += len(call["kernel"])
        expect = st["expect"][la]
        if expect is None:
            return
        want_ids = [e for e, c in enumerate(expect) if c]
        want_sizes = [expect[e] for e in want_ids]
        if call["kernel"]:
            ok = len(call["kernel"]) == 2 and all(s == want_sizes and i == want_ids for s, i in call["kernel"])
        else:
            ok = sorted(call["rows"]) == want_ids and all(call["rows"][e] == expect[e] for e in want_ids)
        ev["rows_ok"] += ok
        if not ok and ev["rows_first_bad"] is None:
            got = call["kernel"][0] if call["kernel"] else (sorted(call["rows"]), [call["rows"][e] for e in sorted(call["rows"])])
            ev["rows_first_bad"] = {"want_ids": want_ids[:16], "want_sizes": want_sizes[:16],
                                    "got": [list(x)[:16] for x in got] if not call["kernel"] else [got[0][:16], got[1][:16]]}

    def _shared_out(self, la, out):
        """Amendment 4, a block with a shared expert: the routed experts' own output (the first call's, and whether every
        later call repeats it) and the gradient that reaches it."""
        st = self.st
        o = out.detach().reshape(-1, out.shape[-1])
        ev = st["layer_ev"][la]
        if st["x_out"][la] is None:
            st["x_out"][la] = o.clone()
        else:
            ev["experts_out_recompute_equal"] = ev["experts_out_recompute_equal"] and bool(self.torch.equal(o, st["x_out"][la]))
        if out.requires_grad:
            def grab(g, _la=la):
                self._count(("xout", _la))
                st["x_out_grad"][_la] = g.detach().reshape(-1, g.shape[-1]).clone()
            out.register_hook(grab)

    # ---- the step's record
    def end(self, loss):
        """Everything the step recorded, on the CPU: tensors per layer and the binding evidence."""
        st = self.st
        layers = []
        for la in range(self.n):
            mod = self.loras[la]
            ev = st["layer_ev"][la]
            expect = st["expect"][la]
            row = {"moe_out": _cpu(st["first_out"][la]), "moe_in": _cpu(st["first_in"][la]),
                   "moe_in_grad": _cpu(st["in_grad"][la]), "moe_out_grad": _cpu(st["out_grad"][la]),
                   "w_grad": _cpu(st["w_grad"][la])}
            for name in LORA_NAMES:
                p = getattr(mod, name)
                row[name] = None if p.grad is None else p.grad.detach().cpu().clone()
            ev["fires"] = {k: st["counts"].get((k, la), 0) for k in ("in", "out", "w")}
            ev["fires"].update({n: st["counts"].get(("lora", la, n), 0) for n in LORA_NAMES})
            if self.shared:
                row.update(experts_out=_cpu(st["x_out"][la]), experts_in_grad=_cpu(st["x_in_grad"][la]),
                           experts_out_grad=_cpu(st["x_out_grad"][la]))
                ev["fires"].update({k: st["counts"].get((k, la), 0) for k in ("xin", "xout")})
            if expect is not None:
                unrouted = [e for e, c in enumerate(expect) if c == 0]
                ev["unrouted"] = len(unrouted)
                ev["unrouted_nonzero"] = sum(int(row[n].reshape(row[n].shape[0], -1).ne(0).any(dim=1)[unrouted].sum())
                                             for n in LORA_NAMES if row[n] is not None) if unrouted else 0
            ev["would_be"] = st["own"][la]
            ev["moe_in_sha256"] = None if row["moe_in"] is None else _sha_tensor(row["moe_in"])
            layers.append(row)
        rec = {"loss": loss.detach().float().cpu().clone(), "emb_grad": _cpu(st["emb_grad"]), "layers": layers,
               "evidence": {"layers": [st["layer_ev"][la] for la in range(self.n)],
                            "emb_fires": st["counts"].get(("emb",), 0),
                            "emb_requires_grad": st.get("emb_requires_grad")}}
        if st["mode"] == "capture":
            rec["lock"] = Lock([_cpu(t) for t in st["cap_idx"]], [_cpu(t) for t in st["cap_w"]],
                               [_cpu(t) for t in st["first_in"]])
        return rec


_ACTIVE = {"st": None}                               # the instrument whose step is running: the kernel counter reports to it


def _count_kernel():
    """A pass-through counter around ``nf4_qlora.fused_grouped_lora``, which ``fused_experts_train_forward`` imports at
    every call: the ``sizes`` and ``expert_ids`` the fused path hands the kernel, per experts call. Installed once."""
    try:
        import nf4_qlora
    except ImportError:
        return
    if getattr(nf4_qlora.fused_grouped_lora, "_rlg_counted", False):
        return
    real = nf4_qlora.fused_grouped_lora

    def kernel(a_cat, packed, absmax, sizes, expert_ids, *args, **kwargs):
        st = _ACTIVE["st"]
        call = st.get("call") if st is not None else None
        if call is not None:
            call["kernel"].append(([int(s) for s in sizes], [int(e) for e in expert_ids]))
        return real(a_cat, packed, absmax, sizes, expert_ids, *args, **kwargs)

    kernel._rlg_counted = True
    kernel._rlg_real = real
    nf4_qlora.fused_grouped_lora = kernel


def _new_layer_ev():
    return {"router_calls": 0, "experts_calls": 0, "experts_done": 0, "forced_seen": 0, "rows_ok": 0, "rows_first_bad": None,
            "kernel_calls": 0, "project_calls": {}, "router_recompute_equal": True, "out_recompute_equal": True,
            "router_logits_dtype": None}


def _cpu(t):
    return None if t is None else t.detach().cpu().clone()


def _would_be(torch, logits, own_idx, forced, k):
    """One router call's would-be log: its own top-k set against the forced one, never acted on. Per call: tokens whose own
    set differs, forced experts outside the own top-k, the forced experts' ranks in the own order (0 .. E-1, stable), and
    the own bf16 margin l(k) - l(k+1) of each token whose set differs."""
    with torch.no_grad():
        own_sets = own_idx.sort(dim=-1).values
        forced_sets = forced.sort(dim=-1).values
        flipped = (own_sets != forced_sets).any(dim=-1)
        probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
        order = torch.sort(probs, dim=-1, descending=True, stable=True).indices
        rank = torch.empty_like(order)
        rank.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
        frank = rank.gather(-1, forced)
        srt = logits.float().sort(dim=-1, descending=True).values
        margin = (srt[:, k - 1] - srt[:, k])[flipped]
        hist = [int(((frank >= lo) & (frank < hi)).sum()) for lo, hi in ((0, k), (k, 2 * k), (2 * k, 1 << 30))]
        return {"tokens": int(flipped.numel()), "flipped": int(flipped.sum()), "outside": int((frank >= k).sum()),
                "rank_hist": hist, "own_sets_sha256": _sha_tensor(own_sets.to(torch.int64)),
                "margins_flipped": [float(x) for x in margin.cpu().tolist()]}


def run_step(model, ids, inst, mode, lock=None, variant="A"):
    """One training step: zero grads, forward with labels = ids, ``loss.backward()`` inside ``deterministic_backward()``
    (``E4B_TRAIN_DETERMINISTIC=1``: deterministic algorithms for the backward only). Returns the Instrument's record."""
    from experts4bit_qlora.engines.train_determinism import deterministic_backward
    model.zero_grad(set_to_none=True)
    inst.begin(mode, lock=lock, variant=variant)
    out = model(input_ids=ids, labels=ids, use_cache=False)
    loss = out.loss
    with deterministic_backward():
        loss.backward()
    rec = inst.end(loss)
    inst.st["mode"] = None
    return rec


def local_replay(model, inst, lock, upstream):
    """Localisation step 1 (Variant A): each layer's ``mlp.experts`` alone, on R0's captured (input, indices, weights) with
    ``upstream[L]`` (the reference's dL/d(MoE output) at L) as the gradient. Returns per layer the output, dL/d(input),
    dL/d(weights) and the four adapter gradients, on the CPU."""
    from experts4bit_qlora.engines.train_determinism import deterministic_backward
    dev = next(model.parameters()).device
    out_rows = []
    for la, mod in enumerate(inst.loras):
        inst.begin("replay", lock=lock)
        st = inst.st
        h = lock.h_in[la].to(dev).clone().requires_grad_(True)
        w = lock.w[la].to(dev).clone().requires_grad_(True)
        idx = lock.idx[la].to(dev)
        st["handed"][la] = (idx, w)
        for name in LORA_NAMES:
            getattr(mod, name).grad = None
        out = mod(h, idx, w)
        with deterministic_backward():
            out.backward(upstream[la].to(dev).reshape(out.shape).to(out.dtype))
        ev = st["layer_ev"][la]
        row = {"out": out.detach().cpu().clone(), "h_grad": h.grad.detach().cpu().clone(),
               "w_grad": w.grad.detach().cpu().clone(),
               "evidence": {"experts_calls": ev["experts_calls"], "experts_done": ev["experts_done"],
                            "forced_seen": ev["forced_seen"], "rows_ok": ev["rows_ok"],
                            "kernel_calls": ev["kernel_calls"], "project_calls": ev["project_calls"]}}
        for name in LORA_NAMES:
            p = getattr(mod, name)
            row[name] = None if p.grad is None else p.grad.detach().cpu().clone()
            p.grad = None
        out_rows.append(row)
        st["mode"] = None
    inst.st["mode"] = None
    return out_rows


# --------------------------------------------------------------------------- #
# statistics: distances in fp64, normalised by the reference's norm
# --------------------------------------------------------------------------- #

def distance(x, ref, other=None, rows=False, slices=False):
    """d(X, R) = ||X - R|| / ||R|| and, with ``other`` (arm C), d(X, C) = ||X - C|| / ||R||: one normaliser, so the triangle
    inequality d(X, R) <= d(X, C) + d(C, R) holds exactly and rho = d(X, C) / d(C, R). fp64. ``||R|| = 0`` gives None: a
    comparison of zeros is never agreement. Reported beside it: max |X - R| / max |R|; the worst row (a token) of a
    [tokens, hidden] tensor; the worst expert slice of an adapter gradient (over experts whose reference slice is non-zero)."""
    if x is None or ref is None:
        return {"missing": True}
    x64, r64 = x.double(), ref.double()
    if x64.shape != r64.shape:
        return {"missing": True, "shape": [list(x64.shape), list(r64.shape)]}
    n = float(r64.norm())
    diff = x64 - r64
    out = {"ref_norm": n, "x_norm": float(x64.norm()), "d_R": (float(diff.norm()) / n) if n > 0 else None,
           "diff_norm": float(diff.norm())}
    amax = float(r64.abs().max()) if r64.numel() else 0.0
    out["maxabs_rel"] = (float(diff.abs().max()) / amax) if amax > 0 else None
    if other is not None:
        o64 = other.double()
        out["d_C"] = (float((x64 - o64).norm()) / n) if n > 0 else None
    if rows and x64.dim() == 2:
        rn = r64.norm(dim=1)
        keep = rn > 0
        out["worst_row"] = float(((diff.norm(dim=1)[keep]) / rn[keep]).max()) if bool(keep.any()) else None
    if slices and x64.dim() >= 2:
        flat_r, flat_d = r64.reshape(r64.shape[0], -1), diff.reshape(diff.shape[0], -1)
        rn = flat_r.norm(dim=1)
        keep = rn > 0
        out["max_slice"] = float((flat_d.norm(dim=1)[keep] / rn[keep]).max()) if bool(keep.any()) else None
    return out


def step_stats(rec, ref, other=None):
    """Every registered statistic of one step against the reference step ``ref`` (and arm C's ``other``)."""
    o = other or {"loss": None, "emb_grad": None, "layers": [{} for _ in ref["layers"]]}
    out = {"loss": distance(rec["loss"].reshape(1), ref["loss"].reshape(1), None if o["loss"] is None else o["loss"].reshape(1)),
           "emb_grad": distance(rec["emb_grad"], ref["emb_grad"], o["emb_grad"]), "layers": []}
    for la, (row, rrow) in enumerate(zip(rec["layers"], ref["layers"])):
        orow = o["layers"][la]
        out["layers"].append({s: distance(row.get(s), rrow.get(s), orow.get(s), rows=s in ("moe_out", "moe_in_grad"),
                                          slices=s in LORA_NAMES) for s in LAYER_STATS})
    return out


def replay_stats(rep, ref_rec, other_rep=None, names=None):
    """Each layer's local replay against the reference step's own values at that layer (the reference's replay equals them:
    R1 checks it byte for byte) and against arm C's replay. ``names``: which step value each replay value is read against
    (REPLAY_NAMES, or REPLAY_NAMES_SHARED for a block with a shared expert)."""
    names = names or REPLAY_NAMES
    out = []
    for la, row in enumerate(rep):
        rrow = ref_rec["layers"][la]
        orow = other_rep[la] if other_rep is not None else {}
        out.append({s: distance(row.get(s), rrow.get(names[s]), orow.get(s), slices=s in LORA_NAMES) for s in REPLAY_STATS})
    return out


def replay_equals_step(rep, rec, names=None):
    """The layers at which the reference's local replay is not byte-equal to its own step's values."""
    import torch
    names = names or REPLAY_NAMES
    bad = []
    for la, row in enumerate(rep):
        rrow = rec["layers"][la]
        for s, t in names.items():
            a, b = row.get(s), rrow.get(t)
            if a is None or b is None or a.shape != b.reshape(a.shape).shape or not torch.equal(a, b.reshape(a.shape)):
                bad.append([la, s])
    return bad


def record_hashes(rec):
    """sha256 of every tensor a step recorded: what two draws of one arm are compared by."""
    out = {"loss": _sha_tensor(rec["loss"]), "emb_grad": None if rec["emb_grad"] is None else _sha_tensor(rec["emb_grad"]),
           "layers": []}
    for row in rec["layers"]:
        extra = tuple(s for s in SHARED_EXTRA if s in row)    # Amendment 4: present only for a block with a shared expert
        out["layers"].append({s: (None if row.get(s) is None else _sha_tensor(row[s]))
                              for s in ("moe_out", "moe_in", "moe_in_grad", "moe_out_grad", "w_grad") + LORA_NAMES + extra})
    return out


def tensors_of(rec):
    """The part of a step record that is saved for later processes (no evidence)."""
    return {"loss": rec["loss"], "emb_grad": rec["emb_grad"],
            "layers": [{k: v for k, v in row.items() if k != "moe_in"} for row in rec["layers"]]}


# --------------------------------------------------------------------------- #
# the box: environment, load, processes, receipts
# --------------------------------------------------------------------------- #

def _environment(arm, knob_off):
    """The registration's fixed environment, refused before the model loads if it is not in force; then the deterministic
    mode, before any CUDA work."""
    import torch
    env = {k: os.environ.get(k) for k in list(FIXED_ENV) + list(KNOBS.values())
           + ["CUBLAS_WORKSPACE_CONFIG", "E4B_REFERENCE_EXPERT_ORDER", "E4B_TRAIN_DET_GATHER", "E4B_CKPT_OFFLOAD",
              "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_COMBINE_CHUNK"]}
    for k, v in FIXED_ENV.items():
        if env[k] != v:
            raise SystemExit(f"RLG runs with {k}={v}; the environment says {env[k]!r}")
    if env["CUBLAS_WORKSPACE_CONFIG"] not in CUBLAS:
        raise SystemExit(f"RLG runs with CUBLAS_WORKSPACE_CONFIG in {CUBLAS}; the environment says "
                         f"{env['CUBLAS_WORKSPACE_CONFIG']!r}")
    for k in ("E4B_REFERENCE_EXPERT_ORDER", "E4B_CKPT_OFFLOAD", "E4B_MOE_KEEP_LAYERS", "E4B_GROUPING", "E4B_COMBINE_CHUNK"):
        if env[k]:
            raise SystemExit(f"RLG runs with {k} unset (its shipped default)")
    for short, k in KNOBS.items():
        want = "0" if arm == "F" or (arm == "FS" and knob_off == short) else None
        if env[k] != want:
            raise SystemExit(f"arm {arm}{' --knob-off ' + knob_off if knob_off else ''} runs with "
                             f"{k}={want if want is not None else '<unset>'}; the environment says {env[k]!r}")
    td = _determinism_module()
    env["bitsandbytes_imported_at_enable"] = "bitsandbytes" in sys.modules
    env["cuda_initialized_at_enable"] = bool(torch.cuda.is_initialized())
    td.enable_training_determinism()                      # refuses when CUDA is up already or CUBLAS is not set
    torch.backends.cuda.matmul.allow_tf32 = False         # arm C's GEMMs in full fp32
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    env.update(E4B_TRAIN_DET_GATHER_after=os.environ.get("E4B_TRAIN_DET_GATHER"),
               allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
               float32_matmul_precision=torch.get_float32_matmul_precision())
    return env


TD_MODULE = "experts4bit_qlora.engines.train_determinism"


def _determinism_module():
    """``experts4bit_qlora.engines.train_determinism``, loaded WITHOUT importing the package first (RLG-PREREG-AMENDMENT-1.md).

    On a CUDA host, importing bitsandbytes initialises CUDA: ``bitsandbytes.functional`` imports ``cextension``, whose
    module-level ``get_native_library()`` reads every device's capability (``torch.cuda.get_device_capability``, which runs
    ``torch.cuda._lazy_init``). Every import of experts4bit_qlora imports bitsandbytes (the vendored ``Experts4bit``,
    ``_vendor/experts.py`` line 14), and importing a submodule runs its package's ``__init__`` first, so
    ``enable_training_determinism()`` reached through the package always found CUDA initialised and refused: box rlg-5090-1
    stopped there. The module imports only contextlib, os and torch, so it is loaded from its own file under its own name and
    placed in ``sys.modules`` before anything imports the package; the package's later imports of it reuse this one object,
    its ``STATE`` included. If it is already loaded (the package was imported first), that object is returned, and its
    ``enable_training_determinism()`` refuses on a CUDA host exactly as before."""
    import importlib.util
    mod = sys.modules.get(TD_MODULE)
    if mod is not None:
        return mod
    pkg = importlib.util.find_spec("experts4bit_qlora")           # a top-level spec: the package is not imported
    if pkg is None or not pkg.submodule_search_locations:
        raise SystemExit("experts4bit_qlora is not installed as a package")
    path = Path(list(pkg.submodule_search_locations)[0]) / "engines" / "train_determinism.py"
    spec = importlib.util.spec_from_file_location(TD_MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[TD_MODULE] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[TD_MODULE]
        raise
    return mod


def _family():
    """Amendment 4: (name, rlg_family module) for the rlg_family.env in the working directory, as rlg_run.sh reads it, or
    (None, None) without one. A file the table refuses stops the process before the model loads. rlg_family.py imports
    only the standard library."""
    if not Path(FAMILY_FILE).is_file():
        return None, None
    import importlib.util
    spec = importlib.util.spec_from_file_location("rlg_family", Path(__file__).resolve().parent / "rlg_family.py")
    fam = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fam)
    try:
        return fam.staged("."), fam
    except ValueError as exc:
        raise SystemExit(f"{FAMILY_FILE}: {exc}") from None


def _kind(t, tokens, experts, k):
    """What one router output is, by its dtype and shape: the logits [tokens, experts], the weights [tokens, k] (floating),
    the indices [tokens, k] (integer); "other" otherwise."""
    shape = tuple(t.shape)
    if t.is_floating_point() and shape == (tokens, experts):
        return "logits"
    if t.is_floating_point() and shape == (tokens, k):
        return "weights"
    if not t.is_floating_point() and shape == (tokens, k):
        return "indices"
    return "other"


def probe_routers(model, ids):
    """Amendment 4: every layer's stock router, called once on the embeddings of the fixture's ids before any hook is
    installed, under no_grad. Returns, per layer, the kinds of its three outputs in the order it returns them and the dtype of
    the routing weights it hands the experts: what Variant A's leaf and the lock's order must match, read off the loaded
    router rather than assumed."""
    import torch
    with torch.no_grad():
        x = model.get_input_embeddings()(ids)
        x = x.reshape(-1, x.shape[-1])
        out = []
        for layer in model.model.layers:
            gate = layer.mlp.gate
            res = gate(x)
            kinds = [_kind(t, x.shape[0], int(gate.num_experts), int(gate.top_k)) for t in res]
            wdt = [str(t.dtype) for t, kd in zip(res, kinds) if kd == "weights"]
            out.append({"outputs": kinds, "weights_dtype": wdt[0] if len(wdt) == 1 else None})
    return out


def _family_block(fam, name, args, model, cfg, probe):
    """The family block (rlg_family.receipt_block) from what this process loaded and what the probe read."""
    layers = list(model.model.layers)
    gate0, mlp0 = layers[0].mlp.gate, layers[0].mlp
    text = getattr(cfg, "text_config", None) or cfg
    outputs = probe[0]["outputs"] if all(p["outputs"] == probe[0]["outputs"] for p in probe) else ["mixed"]
    wdts = sorted({str(p["weights_dtype"]) for p in probe})
    return fam.receipt_block(
        name, revision=Path(args.snap).resolve().name, layers=len(layers), experts=gate0.num_experts, top_k=gate0.top_k,
        hidden=text.hidden_size, router=f"{type(gate0).__module__}:{type(gate0).__qualname__}",
        block=f"{type(mlp0).__module__}:{type(mlp0).__qualname__}",
        weights_dtype=wdts[0] if len(wdts) == 1 else "mixed: " + ", ".join(wdts), outputs=outputs,
        norm_topk_prob=getattr(gate0, "norm_topk_prob", None), shared_expert=hasattr(mlp0, "shared_expert"),
        jitter_noise=getattr(mlp0, "jitter_noise", None))


def _load(args, arm, env_arm=None):
    """The model with ``arm`` prepared; the environment checked as ``env_arm``'s (the swaps prepare arm R and run arm F's
    knobs when they swap arm F in). The environment and the deterministic mode come FIRST, before anything here imports
    transformers or experts4bit_qlora (and with it bitsandbytes, which initialises CUDA): RLG-PREREG-AMENDMENT-1.md."""
    env = _environment(env_arm or arm, getattr(args, "knob_off", None))
    family, fam = _family()
    import torch
    from transformers import AutoTokenizer

    from experts4bit_qlora import load_moe_4bit_streaming
    from experts4bit_qlora.engines import train_determinism
    from experts4bit_qlora.lora import ExpertsLoRA

    if train_determinism is not sys.modules[TD_MODULE] or not train_determinism.STATE["enabled"]:
        raise SystemExit("the package's train_determinism is not the module enabled before the import")
    tok = AutoTokenizer.from_pretrained(args.snap)
    ids, fixture = build_fixture(tok, args.ds)
    t0 = time.perf_counter()
    model, _cfg = load_moe_4bit_streaming(args.snap, DEV, torch.bfloat16, r=LORA_R, alpha=LORA_ALPHA, quant_type="nf4")
    load_s = time.perf_counter() - t0
    layers = list(model.model.layers)
    n_layers = fam.FAMILIES[family]["layers"] if family else N_LAYERS
    if len(layers) != n_layers or not all(isinstance(m, ExpertsLoRA) for m in lora_modules(model)):
        raise SystemExit(f"{len(layers)} layers; the experts are {sorted({type(m).__name__ for m in lora_modules(model)})}: "
                         f"RLG needs {n_layers} ExpertsLoRA stacks")
    block = None
    if family is not None:             # Amendment 4: the stock routers, probed before prepare() and before any hook
        probe = probe_routers(model, torch.tensor(ids, dtype=torch.long).view(BATCH, SEQ).to(DEV))
        block = _family_block(fam, family, args, model, _cfg, probe)
    prep = prepare(model, arm)
    inst = Instrument(model, family=fam.row(family) if family else None)
    ids_t = torch.tensor(ids, dtype=torch.long).view(BATCH, SEQ).to(DEV)
    ctx = {"torch": torch, "model": model, "inst": inst, "ids": ids_t, "env": env, "fixture": fixture,
           "load_s": load_s, "prep": prep}
    if block is not None:
        ctx["family"] = block
    return ctx


def _versions(torch):
    import importlib.metadata as md

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "not installed"

    return {"torch": torch.__version__, "transformers": version("transformers"), "bitsandbytes": version("bitsandbytes"),
            "experts4bit-qlora": version("experts4bit-qlora"), "grouped-nf4-gemm": version("grouped-nf4-gemm"),
            "e4b_sha": os.environ.get("E4B_SHA", "UNKNOWN"), "gnf4_sha": os.environ.get("GNF4_SHA", "UNKNOWN")}


def _base_receipt(args, ctx, stage, arm, variant=None, draw=None):
    torch = ctx["torch"]
    from experts4bit_qlora.engines.ckpt_offload import CKPT_OFFLOAD_STATS
    from experts4bit_qlora.lora import reference_order_stats
    model = ctx["model"]
    gate0 = model.model.layers[0].mlp.gate
    fam = ctx.get("family")
    env = dict(ctx["env"], allow_tf32_at_receipt=bool(torch.backends.cuda.matmul.allow_tf32),
               float32_matmul_precision_at_receipt=torch.get_float32_matmul_precision())
    out = {"schema": "rlg-proc/1", "stage": stage, "arm": arm, "variant": variant, "draw": draw,
           "knob_off": getattr(args, "knob_off", None), "env": env,
           "reference_order_calls": reference_order_stats()["calls"],
           "model": {"id": fam["model"] if fam else "Qwen/Qwen3-30B-A3B", "snapshot": Path(args.snap).resolve().name,
                     "n_layers": len(model.model.layers), "n_experts": int(gate0.num_experts), "top_k": int(gate0.top_k),
                     "norm_topk_prob": fam["norm_topk_prob"] if fam else bool(gate0.norm_topk_prob),
                     "output_router_logits": bool(getattr(model.config, "output_router_logits", False)),
                     "router_weight_dtype": str(gate0.weight.dtype), "training": bool(model.training),
                     "gradient_checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
                     "trainable": sorted({n.split(".")[-1] for n, p in model.named_parameters() if p.requires_grad}),
                     "attn_implementation": getattr(model.config, "_attn_implementation", None)},
           "prep": ctx["prep"], "adapters_sha256_now": adapters_sha(model),
           "ckpt_offload": {"layers": CKPT_OFFLOAD_STATS.get("layers"), "mode": CKPT_OFFLOAD_STATS.get("mode")},
           "fixture": ctx["fixture"], "versions": _versions(torch),
           "gpu": torch.cuda.get_device_name(), "timings": {"load_s": ctx["load_s"]}}
    if fam:                            # Amendment 4: the family block; the allocator's reserve beside peak_bytes (a description)
        out["family"] = fam
        out["memory"] = {"max_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None}
    return out


def _fusion_stats(family=False):
    """What the fused paths counted (description only): the kernel package's routes, and the shipped non-MoE fusions. For
    a family (Amendment 4) the rotary fusion's counter too: P6 then describes the fusions that engaged on that family."""
    import importlib
    out = {}
    extra = (("experts4bit_qlora.engines.rope_train", ("ROPE_TRAIN_STATS",)),) if family else ()
    for mod, names in (("nf4_qlora", ("DGRAD_STATS", "LORA_PATH_STATS")),
                       ("experts4bit_qlora.engines.rmsnorm_train", ("RMSNORM_TRAIN_STATS",)),
                       ("experts4bit_qlora.engines.train_qkv_fuse", ("TRAIN_QKV_STATS",)),
                       ("experts4bit_qlora.engines.chunked_lm_loss", ("CHUNKED_LM_LOSS_STATS",)),
                       ("experts4bit_qlora.engines.fast", ("FAST_TRAIN_STATS", "COMBINE_STATS"))) + extra:
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        for n in names:
            if hasattr(m, n):
                out[n] = json.loads(json.dumps(getattr(m, n), default=str))
    return out


def _write(path, rec, tag):
    Path(path).write_text(json.dumps(rec, indent=1) + "\n")
    print("RLG_RECEIPT " + json.dumps(tag), flush=True)


def _peak(torch):
    return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None


def _step_evidence(rec):
    return rec["evidence"]


def stage_capture(args):
    ctx = _load(args, "R")
    torch = ctx["torch"]
    t0 = time.perf_counter()
    rec = run_step(ctx["model"], ctx["ids"], ctx["inst"], "capture")
    step_s = time.perf_counter() - t0
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rec["lock"].save(work / LOCK_FILE)
    out = _base_receipt(args, ctx, "capture", "R")
    out.update(lock_file={LOCK_FILE: _sha_file(work / LOCK_FILE)}, evidence=_step_evidence(rec),
               hashes=record_hashes(rec), loss=float(rec["loss"]),
               lock_sets_sha256=[_sha_tensor(t.sort(dim=-1).values) for t in rec["lock"].idx], peak_bytes=_peak(torch))
    if "family" in ctx:                # Amendment 4: the dtype of the weights each router handed the experts in R0's step
        out["lock_weights_dtypes"] = [str(t.dtype) for t in rec["lock"].w]
    out["timings"]["step_s"] = step_s
    _write(args.out, out, {"stage": "capture", "loss": out["loss"]})


def _read_lock(args):
    want = (json.loads(Path(args.r0).read_text()).get("lock_file") or {})
    path = Path(args.work) / LOCK_FILE
    got = {LOCK_FILE: _sha_file(path)}
    if got != want:
        raise SystemExit(f"R0's lock file hashes to {got}, not R0's receipt's {want}")
    return Lock.load(path), got


def _load_saved(work, name, want_sha):
    import torch
    path = Path(work) / name
    got = _sha_file(path)
    if got != want_sha:
        raise SystemExit(f"{name} hashes to {got}, not the receipt's {want_sha}")
    return torch.load(path)


def _ref_receipt(args):
    """The saved files a process compares against, from the receipts of the processes that wrote them."""
    rdir = Path(args.out).parent
    out = {}
    for key, fname in list(SAVED.items()) + list(SMALL.items()) + list(REPLAY_SAVED.items()):
        p = rdir / f"step_{key[0]}_{key[1]}_{key[2]}.json"
        if p.exists():
            saved = json.loads(p.read_text()).get("saved") or {}
            if fname in saved:
                out[fname] = saved[fname]
    return out


def stage_step(args):
    arm, variant, draw = args.arm, args.variant, args.draw
    if args.knob_off and arm != "FS":
        raise SystemExit("--knob-off is arm FS's only")
    if arm == "FS" and variant != "A":
        raise SystemExit("arm FS runs under Variant A only")
    ctx = _load(args, arm)
    torch = ctx["torch"]
    lock, lock_files = _read_lock(args)
    t0 = time.perf_counter()
    rec = run_step(ctx["model"], ctx["ids"], ctx["inst"], "locked", lock=lock, variant=variant)
    timings = {"step_s": time.perf_counter() - t0}
    work = Path(args.work)
    saved = {}
    key = (arm, variant, draw)
    if key in SAVED:
        torch.save(tensors_of(rec), work / SAVED[key])
        saved[SAVED[key]] = _sha_file(work / SAVED[key])
    if key in SMALL:
        torch.save({"loss": rec["loss"], "emb_grad": rec["emb_grad"]}, work / SMALL[key])
        saved[SMALL[key]] = _sha_file(work / SMALL[key])
    known = _ref_receipt(args)
    ref_name, other_name = (("rec_R1.pt", "rec_C1.pt") if variant == "A" else ("rec_RB.pt", "rec_CB.pt"))
    stats, ref = None, None
    if key not in (("R", "A", 1), ("R", "B", 1)):
        ref = _load_saved(work, ref_name, known.get(ref_name))
        other = _load_saved(work, other_name, known.get(other_name)) if arm in ("F", "FS") else None
        stats = step_stats(rec, ref, other)
    replay = None
    # Amendment 4: a block with a shared expert is replayed at the experts' own boundary (REPLAY_NAMES_SHARED), with the
    # gradient that reached the routed experts' output as the upstream
    shared = ctx["inst"].shared
    up, names = ("experts_out_grad", REPLAY_NAMES_SHARED) if shared else ("moe_out_grad", None)
    if variant == "A":
        t1 = time.perf_counter()
        if key == ("R", "A", 1):
            rep = local_replay(ctx["model"], ctx["inst"], lock, [row[up] for row in rec["layers"]])
            replay = {"equals_step": replay_equals_step(rep, rec, names), "evidence": [r["evidence"] for r in rep]}
        else:
            ref = ref if ref is not None else _load_saved(work, "rec_R1.pt", known.get("rec_R1.pt"))
            rep = local_replay(ctx["model"], ctx["inst"], lock, [row[up] for row in ref["layers"]])
            other_rep = None
            if arm in ("F", "FS"):
                other_rep = _load_saved(work, "rep_C1.pt", known.get("rep_C1.pt"))
            replay = {"stats": replay_stats(rep, ref, other_rep, names), "evidence": [r["evidence"] for r in rep]}
            if key in REPLAY_SAVED:
                torch.save([{k: v for k, v in r.items() if k != "evidence"} for r in rep], work / REPLAY_SAVED[key])
                saved[REPLAY_SAVED[key]] = _sha_file(work / REPLAY_SAVED[key])
        timings["replay_s"] = time.perf_counter() - t1
    out = _base_receipt(args, ctx, "step", arm, variant, draw)
    out["timings"].update(timings)
    if arm in ("F", "FS"):
        out["kernel_stats"] = _fusion_stats(family="family" in ctx)
    out.update(lock_file=lock_files, evidence=_step_evidence(rec), hashes=record_hashes(rec), loss=float(rec["loss"]),
               stats=stats, replay=replay, saved=saved, peak_bytes=_peak(torch))
    _write(args.out, out, {"stage": "step", "arm": arm, "variant": variant, "draw": draw, "knob_off": args.knob_off,
                           "loss": out["loss"]})


def stage_swaps(args):
    """Localisation step 2, under Variant A: arm X at ONE layer, the reference elsewhere, every layer in turn. Each site's
    statistics against R1; then the additivity residual of the loss and of dL/d(embeddings) against X at every layer."""
    arm = args.arm
    ctx = _load(args, "R", env_arm="F" if arm == "F" else "R")
    torch = ctx["torch"]
    lock, lock_files = _read_lock(args)
    work = Path(args.work)
    known = _ref_receipt(args)
    ref = _load_saved(work, "rec_R1.pt", known.get("rec_R1.pt"))
    whole = _load_saved(work, SMALL[(arm, "A", 1)], known.get(SMALL[(arm, "A", 1)]))
    sites, sum_loss, sum_emb = [], 0.0, None
    t0 = time.perf_counter()
    for la in range(len(ctx["inst"].loras)):
        n_on = set_site(ctx["model"], arm, la, True)
        rec = run_step(ctx["model"], ctx["ids"], ctx["inst"], "locked", lock=lock, variant="A")
        n_off = set_site(ctx["model"], arm, la, False)
        d_loss = float(rec["loss"].double() - ref["loss"].double())
        d_emb = rec["emb_grad"].double() - ref["emb_grad"].double()
        sum_loss += d_loss
        sum_emb = d_emb if sum_emb is None else sum_emb + d_emb
        sites.append({"layer": la, "switched_on": n_on, "switched_off": n_off, "stats": step_stats(rec, ref),
                      "evidence": _step_evidence(rec), "loss": float(rec["loss"])})
    all_loss = float(whole["loss"].double() - ref["loss"].double())
    all_emb = whole["emb_grad"].double() - ref["emb_grad"].double()
    additivity = {"loss": {"sum_sites": sum_loss, "all": all_loss,
                           "residual": (abs(sum_loss - all_loss) / abs(all_loss)) if all_loss else None},
                  "emb_grad": {"residual": (float((sum_emb - all_emb).norm()) / float(all_emb.norm()))
                               if float(all_emb.norm()) else None}}
    out = _base_receipt(args, ctx, "swaps", arm, "A", None)
    out["timings"]["swaps_s"] = time.perf_counter() - t0
    out.update(lock_file=lock_files, sites=sites, additivity=additivity, peak_bytes=_peak(torch))
    _write(args.out, out, {"stage": "swaps", "arm": arm, "sites": len(sites)})


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("capture", "step", "swaps"))
    ap.add_argument("--arm", choices=ARMS, default="R")
    ap.add_argument("--variant", choices=("A", "B"), default="A")
    ap.add_argument("--draw", type=int, choices=(1, 2), default=1)
    ap.add_argument("--knob-off", dest="knob_off", choices=tuple(KNOBS), default=None)
    ap.add_argument("--snap", required=True, help="the model's snapshot directory (its name is the revision)")
    ap.add_argument("--ds", required=True, help="ds_alpaca.json, as bench/tp4/tp4_alpaca.py builds it")
    ap.add_argument("--work", required=True, help="the lock and the saved steps: outside the directory the driver copies")
    ap.add_argument("--r0", required=True, help="R0's receipt, which every later process checks the lock against")
    ap.add_argument("--out", required=True)
    return ap


def main():
    args = _parser().parse_args()
    if args.stage == "capture" and (args.arm, args.variant, args.draw, args.knob_off) != ("R", "A", 1, None):
        raise SystemExit("capture is arm R's unlocked step and takes no arm, variant, draw or knob")
    if args.stage == "swaps" and args.arm not in ("C", "F"):
        raise SystemExit("swaps run arm C or arm F at one layer at a time")
    {"capture": stage_capture, "step": stage_step, "swaps": stage_swaps}[args.stage](args)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TPEAK (bench/tpeak/TPEAK-PREREG.md, #2213): ONE process per call.

    prepare --ds data/ds_alpaca.json --snap S --out tokens.json
        the packed 128-token rows: TC1's pinned Alpaca text through train.py's own ``encode_alpaca``
    arm --arm NAME --snap S --tokens tokens.json --out receipts/NAME.json --work /root/tpeak-out/NAME
        ``experts4bit_qlora.train.main()`` in this process, as ``python -m experts4bit_qlora.train`` runs it

The arm process runs the SHIPPED trainer, its loop and its model setup, with four things attached:
- the data: ``train.encode_alpaca`` returns the packed rows (the one input this file supplies);
- the census: ``census.PhaseClock`` -- the bracket hook train.py already calls under ``TR1_CENSUS=1`` (train.py 611-612) --
  is :class:`BracketClock`, a subclass that keeps its timing and adds the memory brackets; module and tensor hooks split the
  backward into each layer's recompute, MoE backward and attention backward;
- an observe-only wrapper on grouped-nf4-gemm's ``nf4_qlora.lora_delta_grouped`` that records each delta call's padded rows;
- the fp32-adapter arm only: the adapters cast to fp32 as ``recipe.prepare_qlora_training`` casts them (recipe.py 661-666).

Each bracket's peak is the allocator's own (``torch.cuda.memory_stats``, allocated / requested / reserved, reset at every bracket
edge), and its live set comes from the allocator's history (``torch.cuda.memory._record_memory_history``, TC1 amendment 23's
recorder: bench/tc1/tc1_arm.py ``mem_history_kwargs`` / ``_mem_history_api``, reused), split at a sentinel allocation that every
bracket edge makes. Nothing here decides a verdict: bench/tpeak/tpeak_reduce.py reads the receipts.
"""
import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SEQ, ACCUM, STEPS = 128, 2, 8
TRAIN_ROWS = 32 * ACCUM * STEPS                     # the 32-row arms consume every one; the 8-row arms the first 128
EVAL_ROWS = 2
N_LAYERS = 48
DS_SHA256 = "5324987afa4042556953026289e8dbdbe8a936b32832ed9e603b9192b706a2fb"     # bench/tp4/tp4_alpaca.py's ds_alpaca.json
GNF4_POST = ("b4c44dbf2a4847ab64850830263bc6c26242347c", "82376e30deb73c6bd9011b002d41692b7f0c6120")   # commit, nf4_qlora.py blob
GNF4_PRE = ("f0f78573e8a8fee5ee3dcced55f00af9b65c24ac", "c516041191500c532a7a63e99412576875f3183f")
GNF4 = {"post": GNF4_POST, "pre": GNF4_PRE}

#: The registered arms (TPEAK-PREREG.md "Arms"): micro-batch rows, the grouped-nf4-gemm build, and what differs from the defaults.
ARMS = {
    "fd8": {"rows": 8, "side": "post", "env": {}},
    "pre8": {"rows": 8, "side": "pre", "env": {}},
    "fd32": {"rows": 32, "side": "post", "env": {}},
    "pre32": {"rows": 32, "side": "pre", "env": {}},
    "cd8": {"rows": 8, "side": "post", "env": {"NF4_QLORA_COMPACT_DELTA": "1"}},
    "cl8": {"rows": 8, "side": "post", "env": {"E4B_CHUNKED_LM_LOSS": "1"}},
    "f32a8": {"rows": 8, "side": "post", "env": {}, "adapters": "fp32"},
    "keep8": {"rows": 8, "side": "post", "env": {"E4B_MOE_KEEP_LAYERS": "all", "NF4_QLORA_COMPACT_DELTA": "1"}},
    "ref8": {"rows": 8, "side": "post", "env": {}, "fast": "0"},
}
ORDER = ("fd8", "pre8", "fd32", "pre32", "cd8", "cl8", "f32a8", "keep8", "ref8")
#: Every variable of these prefixes is removed before train.py is imported; the arm's own are then set. The receipt lists the set.
CLEARED_PREFIXES = ("E4B_", "NF4_QLORA_", "GNF4_", "TR1_", "TRAIN_")

SENTINEL = "_tpeak_sentinel"
MEM_MAX_ENTRIES = 1_000_000                          # TC1 amendment 23's ring (tc1_arm.py MEM_CENSUS_MAX_ENTRIES)
TOP_GROUPS = 20
#: The bracket kinds, in the order a micro-batch meets them (TPEAK-PREREG.md "Brackets").
KINDS = ("gap", "zero_grad", "data", "fwd", "loss_fwd", "loss_sync", "loss_bwd", "rc", "gl", "moe", "attn", "optimizer", "end")
CLOCK_KIND = {"data": "data", "forward": "fwd", "backward": "loss_bwd", "loss_sync": "loss_sync", "layer_major": "layer_major"}
CALL_KEYS = ("b", "step", "mb", "path", "total", "G", "widest", "P", "K", "N", "r", "s_ad", "s_act", "grad", "h")
#: A live block counts as a delta buffer only if it was allocated in a bracket where delta calls run or are backpropagated: a
#: block from before the window, or from another bracket, that merely has a delta buffer's size is not one.
DELTA_KINDS = ("fwd", "rc", "gl", "moe")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_blob_sha(b: bytes) -> str:
    """git's object id of a file with these bytes (``git hash-object``)."""
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


# --------------------------------------------------------------------------- #
# prepare: the packed rows
# --------------------------------------------------------------------------- #

class _Rows:
    """The part of a ``datasets.Dataset`` that ``train.encode_alpaca`` calls (``map(fn, remove_columns=...)``, ``filter(fn)``,
    ``column_names``, iteration), over a list of dicts. It stands in for ``load_dataset("tatsu-lab/alpaca", split=...)`` so the
    shipped encoder runs on TC1's pinned rows instead of an unpinned download."""

    def __init__(self, rows):
        self.rows = list(rows)

    @property
    def column_names(self):
        return sorted({k for r in self.rows for k in r})

    def map(self, fn, remove_columns=()):
        out = []
        for r in self.rows:
            new = fn(dict(r))
            out.append({**{k: v for k, v in r.items() if k not in set(remove_columns)}, **new})
        return _Rows(out)

    def filter(self, fn):
        return _Rows([r for r in self.rows if fn(r)])

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)


def _split(ds, split):
    """``"train[:n]"`` / ``"eval[a:b]"`` / ``"train"`` over the pinned file's two lists."""
    name, _, rng = split.partition("[")
    rows = ds[name]
    if rng:
        a, _, b = rng.rstrip("]").partition(":")
        rows = rows[int(a) if a else None:int(b) if b else None]
    return rows


def pack(examples, seq=SEQ):
    """Concatenate the encoded examples' ``input_ids`` and ``labels`` in order and cut them into rows of exactly ``seq``
    tokens; the tail is dropped. Pure."""
    ids, lab = [], []
    for ex in examples:
        assert len(ex["input_ids"]) == len(ex["labels"])
        ids += list(ex["input_ids"])
        lab += list(ex["labels"])
    n = len(ids) // seq
    return [{"input_ids": ids[i * seq:(i + 1) * seq], "labels": lab[i * seq:(i + 1) * seq]} for i in range(n)]


def tokens_sha(doc) -> str:
    return sha256_bytes(json.dumps({"train": doc["train"], "eval": doc["eval"]}, separators=(",", ":")).encode())


def stage_prepare(args):
    import types
    body = Path(args.ds).read_bytes()
    if sha256_bytes(body) != DS_SHA256:
        raise SystemExit(f"{args.ds} is not the registered ds_alpaca.json ({sha256_bytes(body)} != {DS_SHA256})")
    ds = json.loads(body)
    os.environ["SEQ"] = str(10 ** 9)                 # encode_alpaca truncates each example at train.SEQ: no cut here, packing cuts
    shim = types.ModuleType("datasets")

    def load_dataset(name, split):
        assert name == "tatsu-lab/alpaca", name     # what train.encode_alpaca asks for; the pinned rows answer
        return _Rows(_split(ds, split))
    shim.load_dataset = load_dataset
    sys.modules["datasets"] = shim
    from transformers import AutoTokenizer
    import experts4bit_qlora.train as train
    assert train.SEQ == 10 ** 9, "train.py was imported before SEQ was set"
    tok = AutoTokenizer.from_pretrained(args.snap)
    tr = list(train.encode_alpaca(tok, "train"))
    ev = list(train.encode_alpaca(tok, "eval"))
    rows, erows = pack(tr), pack(ev)
    if len(rows) < TRAIN_ROWS or len(erows) < EVAL_ROWS:
        raise SystemExit(f"packing gave {len(rows)} train / {len(erows)} eval rows; the arms need {TRAIN_ROWS} / {EVAL_ROWS}")
    doc = {"schema": "tpeak-tokens/1", "seq": SEQ, "train": rows[:TRAIN_ROWS], "eval": erows[:EVAL_ROWS],
           "source": {"ds_sha256": DS_SHA256, "train_examples": len(tr), "eval_examples": len(ev),
                      "train_rows_available": len(rows), "eval_rows_available": len(erows),
                      "encode_alpaca": "experts4bit_qlora.train.encode_alpaca", "tokenizer": getattr(tok, "name_or_path", None),
                      "supervised_fraction": round(sum(t != -100 for r in rows[:TRAIN_ROWS] for t in r["labels"])
                                                   / (TRAIN_ROWS * SEQ), 4)}}
    doc["sha256"] = tokens_sha(doc)
    Path(args.out).write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print("TPEAK_TOKENS " + json.dumps({"sha256": doc["sha256"], **doc["source"]}), flush=True)


# --------------------------------------------------------------------------- #
# the per-bracket reduction of one allocator snapshot (pure: dicts in, dicts out)
# --------------------------------------------------------------------------- #

def delta_classes(calls):
    """{requested bytes: the set of roles that size can have} for the padded LoRA delta's buffers of these calls: ``PN`` [P, N],
    ``PK`` [P, K], ``Pr`` [P, r] in the adapters' dtype, and ``cast`` (the activations copied into an adapter dtype that differs,
    [rows, K]). Sizes collide: at Qwen3's widths gate_up's [P, K = 2,048] and down's [P, N = 2,048] are the same bytes (one
    layer's two calls share P). :func:`delta_role` settles a collided size from the allocation's frames."""
    out = {}
    for c in calls:
        P, K, N, r, s = c["P"], c["K"], c["N"], c["r"], c["s_ad"]
        if not P:
            continue
        for cls, n in (("PN", P * N * s), ("PK", P * K * s), ("Pr", P * r * s)):
            out.setdefault(n, set()).add(cls)
        if c["s_ad"] != c["s_act"]:
            out.setdefault(c["total"] * K * s, set()).add("cast")
    return out


#: The statements of grouped-nf4-gemm's delta code that allocate a padded buffer, by the name they bind (b4c44dbf and f0f78573:
#: _GatherRows.backward's gs, the single block's x and d, the compact nodes' x, h, d, gd, gh, gx).
LHS_ROLE = {"d": "PN", "gd": "PN", "gs": "PN", "x": "PK", "gx": "PK", "h": "Pr", "gh": "Pr"}
_STATEMENT = {}


def _statement_role(filename, line):
    """The role the statement at ``filename:line`` allocates, from the name it binds (a statement continued over lines is read
    from its first line), or ``cast`` for the activations' copy into the adapters' dtype; None for anything else."""
    key = (filename, line)
    if key not in _STATEMENT:
        import linecache
        import re
        role = None
        for ln in range(int(line or 0), max(int(line or 0) - 4, 0), -1):
            text = linecache.getline(str(filename), ln).split("#")[0].strip()
            if not text:
                break
            if ln == int(line) and ".to(A.dtype)" in text:
                role = "cast"
                break
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", text)
            if m:
                role = LHS_ROLE.get(m.group(1))
                break
            if text.endswith(":"):
                break
        _STATEMENT[key] = role
    return _STATEMENT[key]


def delta_role(size, frames, classes):
    """The delta role of one allocation of ``size`` requested bytes, or None (not a delta buffer).

    With a grouped-nf4-gemm frame (the innermost frame in ``nf4_qlora.py``): the role its statement binds, if the size allows it;
    a statement that binds a role the size does not allow (the inner product of ``d = torch.bmm(torch.bmm(...), ...)``, [P, r])
    takes the size's only role; a statement that binds no listed name allocates no padded buffer (an output gathered back to the
    caller's rows, say), whatever its size. Without one: the allocation is autograd's C++ backward of the single block, which
    allocates only the block's input grad [P, K] and the r-wide grads -- so ``PK`` or ``Pr`` if the size allows, never ``PN`` or
    ``cast``."""
    roles = classes.get(size)
    if not roles:
        return None
    nf = next((f for f in (frames or []) if str(f.get("filename") or "").endswith("nf4_qlora.py")), None)
    if nf is None:
        cand = roles & {"PK", "Pr"}
        return ("PK" if "PK" in cand else "Pr") if cand else None
    role = _statement_role(nf.get("filename"), nf.get("line"))
    if role in roles:
        return role
    return next(iter(roles)) if role is not None and len(roles) == 1 else None


def _is_sentinel(e):
    """The sentinel's allocation: its innermost Python frame is SENTINEL (torch.empty is not a Python frame)."""
    return e.get("action") == "alloc" and any(f.get("name") == SENTINEL for f in (e.get("frames") or [])[:2])


def reduce_brackets(snap, last_id, classes, targets=None, static_ranges=None, kinds=None, site_of=None, device=0,
                    top=TOP_GROUPS):
    """One allocator snapshot -> per bracket: the requested-bytes peak the trace shows inside it and the delta bytes (by class) live
    at that peak; for each id in ``targets``, the top ``top`` groups of what is live there.

    Every bracket edge allocates one sentinel (frames naming ``SENTINEL``); the snapshot is taken right after the edge that opened
    bracket ``last_id``, so the k-th sentinel from the end opened bracket ``last_id - k + 1``. Bracket b spans the trace from its
    sentinel to the next. A bracket whose sentinel the ring has already dropped is not reported. Requested sizes throughout (the
    trace records requested bytes). ``kinds`` maps a bracket id to its kind, for the allocated-in tag of a live block;
    ``site_of(frames)`` labels a block outside the delta classes (tc1_arm.census_site_of on the box). A block is a delta buffer
    only if it was allocated in a bracket of :data:`DELTA_KINDS` and :func:`delta_role` gives it a role."""
    targets = set(targets or ())
    kinds = kinds or {}
    segs = [s for s in (snap.get("segments") or []) if s.get("device", device) == device]
    traces = snap.get("device_traces") or []
    trace = traces[device] if 0 <= device < len(traces) else []

    def start_state(keep_frames):
        """The live set at the window's start: the end state with every event undone, {addr: [size, frames, bracket]}."""
        live = {}
        for s in segs:
            for b in s.get("blocks") or []:
                if b.get("state") == "active_allocated":
                    live[int(b["address"])] = [int(b.get("requested_size") or b.get("size") or 0),
                                               b.get("frames") if keep_frames else None, None]
        for e in reversed(trace):
            act = e.get("action")
            if act == "alloc":
                live.pop(int(e.get("addr", -1)), None)
            elif act == "free_requested":
                live[int(e.get("addr", -1))] = [int(e.get("size") or 0), e.get("frames") if keep_frames else None, None]
        return live

    sent = [i for i, e in enumerate(trace) if _is_sentinel(e)]
    first_id = last_id - len(sent) + 1
    open_at = {i: first_id + k for k, i in enumerate(sent)}
    live = start_state(False)
    cur = sum(v[0] for v in live.values())
    by_cls = {}

    def role_of(size, frames, b):
        return delta_role(size, frames, classes) if b is not None and kinds.get(b) in DELTA_KINDS and size in classes else None
    out, peaks, bid = {}, {}, None
    for i, e in enumerate(trace):
        act = e.get("action")
        if i in open_at:
            bid = open_at[i]
            out[bid] = {"trace_peak_req": -1, "delta": {}}
        if act == "alloc":
            size = int(e.get("size") or 0)
            c = role_of(size, e.get("frames"), bid)
            live[int(e.get("addr", -1))] = [size, c, bid]
            cur += size
            if c:
                by_cls[c] = by_cls.get(c, 0) + size
        elif act == "free_requested":
            v = live.pop(int(e.get("addr", -1)), None)
            if v is None:
                continue
            cur -= v[0]
            if v[1]:
                by_cls[v[1]] -= v[0]
        else:
            continue
        if bid is not None and cur > out[bid]["trace_peak_req"]:
            out[bid]["trace_peak_req"], out[bid]["delta"] = cur, dict(by_cls)
            peaks[bid] = i
    groups = {}
    want = {peaks[b]: b for b in targets if b in peaks}
    if want:
        live2, bid2 = start_state(True), None
        for i, e in enumerate(trace):
            act = e.get("action")
            if i in open_at:
                bid2 = open_at[i]
            if act == "alloc":
                live2[int(e.get("addr", -1))] = [int(e.get("size") or 0), e.get("frames"), bid2]
            elif act == "free_requested":
                live2.pop(int(e.get("addr", -1)), None)
            if i in want:
                groups[want[i]] = _group_live(live2, classes, static_ranges, kinds, site_of, top)
    for b, r in out.items():
        r["delta_bytes"] = sum(r["delta"].values())
        if b in groups:
            r["top"] = groups[b]
    return out


def _group_live(live, classes, static_ranges, kinds, site_of, top):
    import bisect
    sr = sorted(static_ranges or [])
    starts = [r[0] for r in sr]

    def static_cls(addr, size):
        """The class of the largest static tensor that starts inside this block (tc1_arm.reduce_memory_snapshot's rule)."""
        j, hit = bisect.bisect_left(starts, addr), None
        while j < len(sr) and sr[j][0] < addr + max(size, 1):
            if hit is None or sr[j][1] > hit[1]:
                hit = sr[j]
            j += 1
        return hit[2] if hit else None

    g = {}
    for a, (size, frames, b) in live.items():
        tag = "before-window" if b is None else kinds.get(b, "?")
        st = static_cls(a, size)
        c = delta_role(size, frames, classes) if tag in DELTA_KINDS else None
        if st:
            label, tag = "static:" + st, "static"
        elif c:
            label = "delta:" + c
        else:
            s = site_of(frames) if site_of else None
            label = ("site:" + s) if s else ("unattributed:" + ("python frames" if frames else "no Python frame"))
        k = f"{label} | alloc:{tag}"
        v = g.setdefault(k, [0, 0])
        v[0] += size
        v[1] += 1
    ranked = sorted(g.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return [{"group": k, "bytes": v[0], "count": v[1]} for k, v in ranked[:top]]


# --------------------------------------------------------------------------- #
# the census: brackets, hooks, the delta-call record
# --------------------------------------------------------------------------- #

def _tpeak_sentinel(dev):
    """One 1-byte allocation, freed at once: the bracket edge in the allocator's history (its frames name this function)."""
    import torch
    t = torch.empty(1, dtype=torch.uint8, device=dev)
    del t


class Census:
    """The arm process's census state. One instance, :data:`CENSUS`, shared by the clock, the hooks and the delta wrapper."""

    def __init__(self, dev="cuda"):
        self.dev = dev
        self.armed = False
        self.rows, self.calls, self.shapes, self.losses, self.reductions = [], [], [], [], []
        self.targets = {}
        self.step = self.mb = 0
        self.phase = None
        self.moe_seen = set()
        self.model = self.opt = None
        self.handles = []
        self.facts, self.static_after_setup, self.static_after_train = {}, None, None
        self.record = None
        self.reset_ok = None
        self.snap_seconds = 0.0
        self.errors = []
        self.meta = None
        self.window_start = 0

    # ---- the allocator ----------------------------------------------------
    def start_recording(self):
        import torch
        import tc1_arm
        rec, snap, names = tc1_arm._mem_history_api()
        if rec is None or snap is None:
            raise RuntimeError(f"torch {torch.__version__} has no _record_memory_history / _snapshot")
        style, enabled, kw = tc1_arm.mem_history_kwargs(names, MEM_MAX_ENTRIES)
        rec(enabled, **kw)
        self.record = {"style": style, "enabled": enabled, **kw}

    def stop_recording(self):
        import tc1_arm
        if self.record is not None:
            rec, _s, names = tc1_arm._mem_history_api()
            rec(False if self.record["style"] == "legacy" else None)

    def mark(self, kind, layer=None):
        """Close the open bracket at the allocator's peaks since the last edge, reset them, and open bracket ``kind``. Never
        raises: a failure is kept in ``errors`` (the reducer VOIDs an arm whose brackets failed) and training goes on."""
        if not self.armed:
            return
        try:
            self._mark(kind, layer)
        except Exception as e:
            self.errors.append(f"mark {kind}: {type(e).__name__}: {str(e)[:200]}")

    def _mark(self, kind, layer):
        import torch
        torch.cuda.synchronize()
        st = torch.cuda.memory_stats()
        if self.rows:
            r = self.rows[-1]
            r["peak_alloc"] = int(st["allocated_bytes.all.peak"])
            r["peak_req"] = int(st.get("requested_bytes.all.peak", -1))
            r["peak_res"] = int(st["reserved_bytes.all.peak"])
        torch.cuda.reset_peak_memory_stats()
        if self.reset_ok is None:                     # the requested peak resets with the others (TPEAK-PREREG.md "Bases")
            s2 = torch.cuda.memory_stats()
            self.reset_ok = ("requested_bytes.all.peak" in s2
                             and s2["requested_bytes.all.peak"] == s2["requested_bytes.all.current"]
                             and s2["allocated_bytes.all.peak"] == s2["allocated_bytes.all.current"])
        _tpeak_sentinel(self.dev)
        self.rows.append({"id": len(self.rows), "step": self.step, "mb": self.mb, "kind": kind, "layer": layer,
                          "open_alloc": int(st["allocated_bytes.all.current"]),
                          "open_req": int(st.get("requested_bytes.all.current", -1))})

    # ---- the clock's events -----------------------------------------------
    def on_step_start(self):
        if not self.armed:
            self.arm()
        self.step += 1
        self.mb = 0
        self.mark("gap")

    def on_start(self, phase):
        if phase == "optim":
            kind = "zero_grad" if self.mb == 0 else "optimizer"
        else:
            kind = CLOCK_KIND.get(phase, phase)
        if phase == "data":
            self.mb += 1
        if phase == "backward":
            self.moe_seen = set()
        self.phase = phase
        self.mark(kind)

    def on_stop(self, phase):
        self.phase = None
        self.mark("gap")
        if phase == "backward" or (phase == "optim" and self.mb > 0):
            self.reduce_window(f"s{self.step}.mb{self.mb}" if phase == "backward" else f"s{self.step}.optimizer")

    def on_step_end(self, extra):
        self.losses.append(float((extra or {}).get("loss", float("nan"))))

    def on_write(self, meta):
        self.meta = dict(meta)
        if self.armed:
            self.mark("end")
            self.armed = False
            try:
                import tc1_arm
                self.static_after_train, _ = tc1_arm.static_mem_census(self.model, self.opt, self.dev)
                for h in self.handles:
                    h.remove()
                self.handles = []
            except Exception as e:                    # the brackets are complete; only the closing census is lost
                self.errors.append(f"write: {type(e).__name__}: {str(e)[:200]}")

    # ---- setup: hooks, facts ----------------------------------------------
    def arm(self):
        """Hooks, the static census after setup and the setup's facts, at the first step. A failure is kept in ``errors`` and
        the census stays unarmed (the arm then has no brackets and the reducer VOIDs it); training goes on."""
        try:
            import tc1_arm
            model = self.model
            self.dev = next(model.parameters()).device.type          # where the model lives: the device the census reads
            self.install_hooks(model)
            self.static_after_setup, _ = tc1_arm.static_mem_census(model, self.opt, self.dev)
            self.facts = setup_facts(model)
            self.armed = True
        except Exception as e:
            self.errors.append(f"arm: {type(e).__name__}: {str(e)[:200]}")
            for h in self.handles:
                h.remove()
            self.handles = []

    def install_hooks(self, model):
        dec = model.get_decoder()
        self.handles.append(dec.register_forward_hook(self._decoder_done))
        self.handles.append(model.register_forward_pre_hook(self._model_in, with_kwargs=True))
        for i, layer in enumerate(dec.layers):
            self.handles.append(layer.register_forward_pre_hook(functools.partial(self._layer_pre, i)))
            self.handles.append(layer.register_forward_hook(functools.partial(self._layer_post, i)))
            moe = moe_child(layer)
            if moe is not None:
                self.handles.append(moe.register_forward_pre_hook(functools.partial(self._moe_pre, i)))
                self.handles.append(moe.register_forward_hook(functools.partial(self._moe_post, i)))

    def _model_in(self, mod, args, kwargs):
        if self.armed and self.phase == "forward":
            ids = kwargs.get("input_ids", args[0] if args else None)
            self.shapes.append([self.step, self.mb] + [int(v) for v in getattr(ids, "shape", ())])

    def _decoder_done(self, mod, args, out):
        if self.phase == "forward":
            self.mark("loss_fwd")

    def _layer_pre(self, i, mod, args):
        if self.phase == "backward":
            self.mark("rc", i)

    def _layer_post(self, i, mod, args, out):
        if self.phase == "backward":
            self.mark("moe" if i in self.moe_seen else "gl", i)

    def _moe_pre(self, i, mod, args):
        import torch
        x = args[0] if args else None
        try:
            if self.armed and torch.is_grad_enabled() and getattr(x, "requires_grad", False):
                x.register_hook(functools.partial(self._moe_in_grad, i))
        except Exception as e:
            self.errors.append(f"hook moe_pre: {type(e).__name__}: {str(e)[:200]}")

    def _moe_post(self, i, mod, args, out):
        import torch
        try:
            if self.armed and torch.is_grad_enabled() and getattr(out, "requires_grad", False):
                out.register_hook(functools.partial(self._moe_out_grad, i))
        except Exception as e:
            self.errors.append(f"hook moe_post: {type(e).__name__}: {str(e)[:200]}")

    def _moe_out_grad(self, i, g):
        self.moe_seen.add(i)
        self.mark("moe", i)

    def _moe_in_grad(self, i, g):
        self.mark("attn", i)

    # ---- the delta calls --------------------------------------------------
    def wrap_delta(self, nq):
        real = nq.lora_delta_grouped
        census = self

        @functools.wraps(real)
        def lora_delta_grouped(a_cat, lora_A, lora_B, sizes, expert_ids, scaling=1.0):
            if not census.armed:
                return real(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
            p0 = dict(nq.LORA_PATH_STATS)
            l0 = getattr(nq, "SINGLE_LADDER_STATS", {}).get("rows_laddered", 0)
            c0 = getattr(nq, "COMPACT_BUCKETS_STATS", {}).get("calls", 0)
            out = real(a_cat, lora_A, lora_B, sizes, expert_ids, scaling)
            try:
                census.record_call(nq, p0, l0, c0, a_cat, lora_A, lora_B, sizes, expert_ids)
            except Exception as e:                   # the record never changes the call
                census.errors.append(f"delta record: {type(e).__name__}: {str(e)[:200]}")
            return out
        nq.lora_delta_grouped = lora_delta_grouped

    def record_call(self, nq, p0, l0, c0, a_cat, lora_A, lora_B, sizes, expert_ids):
        import torch
        dp = {k: nq.LORA_PATH_STATS[k] - p0.get(k, 0) for k in nq.LORA_PATH_STATS}
        path = next((k for k, v in dp.items() if v), "none")
        rows = [int(s) for s in sizes if int(s) > 0]
        G, widest, total = len(rows), max(rows) if rows else 0, sum(rows)
        if path == "padded_bucketed":
            P = int(nq.LORA_PAD_WASTE.get("last_rows_bucketed") or 0)
            if getattr(nq, "COMPACT_BUCKETS_STATS", {}).get("calls", 0) - c0 == 1:
                path = "compact_bucketed"
        elif path == "padded":
            dl = getattr(nq, "SINGLE_LADDER_STATS", {}).get("rows_laddered", 0) - l0
            P = int(dl) if dl else G * widest
        else:
            P = 0
        ids = expert_ids.tolist() if torch.is_tensor(expert_ids) else list(expert_ids)
        h = sha256_bytes(json.dumps([[int(s) for s in sizes], [int(e) for e in ids]]).encode())[:16]
        self.calls.append([self.rows[-1]["id"] if self.rows else -1, self.step, self.mb, path, total, G, widest, P,
                           int(a_cat.shape[1]), int(lora_B.shape[1]), int(lora_A.shape[1]), int(lora_A.element_size()),
                           int(a_cat.element_size()), bool(torch.is_grad_enabled()), h])

    # ---- the reduction ----------------------------------------------------
    def reduce_window(self, label):
        """Snapshot the allocator's history and reduce it per bracket, for the brackets opened since the last reduction (the
        bracket still open is reduced again next time, with its whole span); the raw snapshot never leaves this call
        (TPEAK-PREREG.md "Live sets"). Targets: this window's three highest brackets and its highest of each kind."""
        import torch
        import tc1_arm
        t0 = time.perf_counter()
        window = self.rows[self.window_start:]
        try:
            snap = torch.cuda.memory._snapshot()
            static, ranges = tc1_arm.static_mem_census(self.model, self.opt, self.dev)
            done = [r for r in window if "peak_alloc" in r]
            per_kind = {}
            for r in done:
                if r["kind"] not in per_kind or r["peak_alloc"] > per_kind[r["kind"]]["peak_alloc"]:
                    per_kind[r["kind"]] = r
            targets = {r["id"] for r in sorted(done, key=lambda r: -r["peak_alloc"])[:3]} | {r["id"] for r in per_kind.values()}
            ids = {r["id"] for r in window}
            calls = [dict(zip(CALL_KEYS, c)) for c in self.calls if c[0] in ids]
            dev = torch.cuda.current_device() if self.dev == "cuda" else 0
            red = reduce_brackets(snap, last_id=self.rows[-1]["id"], classes=delta_classes(calls), targets=targets,
                                  static_ranges=ranges, kinds={r["id"]: r["kind"] for r in self.rows},
                                  site_of=tc1_arm.census_site_of, device=dev)
            n_events = len((snap.get("device_traces") or [[]])[dev])
            del snap
            for b, v in red.items():
                if b in ids:
                    self.rows[b]["trace_peak_req"], self.rows[b]["delta"] = v["trace_peak_req"], v["delta"]
                    if "top" in v:
                        self.targets[str(b)] = v["top"]
            self.reductions.append({"label": label, "events": n_events, "ring_full": n_events >= MEM_MAX_ENTRIES,
                                    "first_bracket": window[0]["id"] if window else None, "brackets_seen": len(red),
                                    "brackets_in_window": len(window), "static_classified": static.get("classified_bytes"),
                                    "seconds": round(time.perf_counter() - t0, 2)})
        except Exception as e:                        # the census never stops the arm; the receipt says what failed
            self.errors.append(f"reduce {label}: {type(e).__name__}: {str(e)[:300]}")
        self.window_start = self.rows[-1]["id"]
        self.snap_seconds += time.perf_counter() - t0


CENSUS = None


def moe_child(layer):
    """The direct child of a decoder layer that holds the layer's ExpertsLoRA (by structure, as engines/moe_keep.py matches it)."""
    from experts4bit_qlora.lora import ExpertsLoRA
    for _n, ch in layer.named_children():
        if any(isinstance(m, ExpertsLoRA) for m in ch.modules()):
            return ch
    return None


def setup_facts(model):
    """What the setup engaged, read from the library's own records after train.main() built the model (before step 1)."""
    import torch
    from experts4bit_qlora.lora import ExpertsLoRA
    head = model.get_output_embeddings()
    f = {"n_layers": len(model.get_decoder().layers), "vocab": int(getattr(head, "out_features", 0) or 0),
         "experts_lora_modules": sum(isinstance(m, ExpertsLoRA) for m in model.modules()),
         "moe_children": sum(moe_child(la) is not None for la in model.get_decoder().layers)}
    tr = {}
    for p in model.parameters():
        if p.requires_grad:
            tr[str(p.dtype).replace("torch.", "")] = tr.get(str(p.dtype).replace("torch.", ""), 0) + p.numel()
    f["trainable_by_dtype"] = tr
    f["ckpt_funcs"] = sorted({getattr(getattr(la, "_gradient_checkpointing_func", None), "__name__", None) or
                              type(getattr(la, "_gradient_checkpointing_func", None)).__name__
                              for la in model.get_decoder().layers if getattr(la, "gradient_checkpointing", False)} - {None})
    f["ckpt_layers"] = sum(bool(getattr(la, "gradient_checkpointing", False)) for la in model.get_decoder().layers)
    for mod, name in (("experts4bit_qlora.engines.fast", "FAST_TRAIN_STATS"), ("experts4bit_qlora.engines.ckpt_offload", "CKPT_OFFLOAD_STATS"),
                      ("experts4bit_qlora.engines.moe_keep", "MOE_KEEP_STATS"), ("experts4bit_qlora.engines.train_qkv_fuse", "TRAIN_QKV_STATS")):
        try:
            import importlib
            f[name] = json.loads(json.dumps(getattr(importlib.import_module(mod), name), default=str))
        except Exception as e:
            f[name] = f"unreadable: {type(e).__name__}"
    try:
        import nf4_qlora as nq
        f["nf4_flags"] = {"compact_delta": nq._compact_delta_enabled(), "compact_buckets": nq._compact_buckets_enabled(),
                          "pad_buckets": nq._pad_buckets_mode(), "lora_path": nq._lora_path(), "lean": nq._lean_delta_enabled(),
                          "pad_bytes_limit": nq._pad_bytes_limit(), "buckets_min_rows": nq._pad_buckets_min_rows()}
    except Exception as e:
        f["nf4_flags"] = f"unreadable: {type(e).__name__}"
    f["torch_cuda"] = bool(torch.cuda.is_available())
    return f


def code_identity():
    """The installed experts4bit-qlora and grouped-nf4-gemm: pip's commit record and the bytes of the nf4_qlora.py imported."""
    import importlib.metadata as md
    import importlib.util
    out = {}
    for dist in ("experts4bit-qlora", "grouped-nf4-gemm"):
        try:
            du = json.loads(md.distribution(dist).read_text("direct_url.json") or "null") or {}
            out[dist] = {"commit": (du.get("vcs_info") or {}).get("commit_id"), "version": md.version(dist)}
        except Exception as e:
            out[dist] = {"commit": None, "error": type(e).__name__}
    spec = importlib.util.find_spec("nf4_qlora")
    if spec is not None and spec.origin:
        b = Path(spec.origin).read_bytes()
        out["nf4_qlora"] = {"path": spec.origin, "git_blob": git_blob_sha(b), "sha256": sha256_bytes(b)}
    return out


def versions():
    import importlib.metadata as md
    out = {}
    for pkg in ("torch", "transformers", "bitsandbytes", "triton", "experts4bit-qlora", "grouped-nf4-gemm", "accelerate"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def arm_env(name, snap, work):
    """The process environment for arm ``name``: train.py's knobs set to the registered fixture, every other E4B_ / NF4_QLORA_ /
    GNF4_ / TR1_ / TRAIN_ variable removed, then the arm's own. Returns what it set."""
    a = ARMS[name]
    for k in list(os.environ):
        if k.startswith(CLEARED_PREFIXES):
            del os.environ[k]
    env = {"MODEL": snap, "SEQ": str(SEQ), "GRAD_ACCUM": str(ACCUM), "STEPS": str(STEPS), "TOKEN_BUDGET": str(a["rows"] * SEQ),
           "FAST_TRAIN": a.get("fast", "1"), "LAYER_MAJOR": "0", "OFFLOAD_EXPERTS": "0", "R": "8", "ALPHA": "16", "LR": "2e-4",
           "SEED": "0", "DO_GEN": "0", "EVAL_EVERY": "1000", "N_TRAIN": "2000", "QUANT_TYPE": "nf4", "TRAIN_EXPERTS": "1",
           "TRAIN_ATTENTION": "1", "TRAIN_ROUTER": "0", "TRAIN_ATTN_4BIT": "0", "OUT": work, "TR1_CENSUS": "1",
           "TR1_CENSUS_OUT": os.path.join(work, "tr1_census.json")}
    env.update(a["env"])
    os.environ.update(env)
    return env


def estimate_for(name, snap):
    """recipe.estimate_qlora_footprint for the arm's setup, in this process (its environment), or the error."""
    try:
        from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint
        a = ARMS[name]
        setup = QLoRASetup(adapter_dtype=a.get("adapters", "bf16"),
                           expert_kernel="reference" if a.get("fast") == "0" else "grouped_nf4",
                           keep_moe_layers=N_LAYERS if a["env"].get("E4B_MOE_KEEP_LAYERS") == "all" else 0)
        fp = estimate_qlora_footprint(describe_moe(snap), setup, tokens_per_microbatch=a["rows"] * SEQ, optimizer="adamw")
        return {"device_bytes": fp.device_bytes, "items": {i.name: i.bytes for i in fp.items if i.where == "device"}}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def _install(name, tokens):
    """Everything attached to train.py for arm ``name`` (see the module docstring)."""
    import torch
    import experts4bit_qlora.census as census_mod
    import experts4bit_qlora.train as train
    a = ARMS[name]
    real_load = train.load_moe_4bit_streaming

    @functools.wraps(real_load)
    def load(*args, **kwargs):
        model, cfg = real_load(*args, **kwargs)
        CENSUS.model = model
        if a.get("adapters") == "fp32":              # recipe.prepare_qlora_training's cast (recipe.py 661-666), expert adapters
            from experts4bit_qlora.lora import ExpertsLoRA
            for mod in model.modules():
                if isinstance(mod, ExpertsLoRA):
                    for n, p in mod.named_parameters(recurse=False):
                        if "lora" in n:
                            p.data = p.data.to(torch.float32)
        return model, cfg
    train.load_moe_4bit_streaming = load
    if a.get("adapters") == "fp32":                  # ... and the attention adapters built in fp32 (recipe.py 659-660)
        real_attn = train.add_attention_lora

        @functools.wraps(real_attn)
        def add_attention_lora(model, r, alpha, dtype):
            return real_attn(model, r, alpha, torch.float32)
        train.add_attention_lora = add_attention_lora

    def encode_alpaca(tok, split):
        return [dict(r) for r in (tokens["train"] if split.startswith("train[:") else tokens["eval"])]
    train.encode_alpaca = encode_alpaca

    class BracketClock(census_mod.PhaseClock):
        """train.py's own phase clock (census.PhaseClock: its CUDA-event timing is kept) plus the memory brackets."""

        def step_start(self):
            super().step_start()
            CENSUS.on_step_start()

        def start(self, phase):
            super().start(phase)
            CENSUS.on_start(phase)

        def stop(self):
            phase = self._open
            super().stop()
            CENSUS.on_stop(phase)

        def step_end(self, extra=None):
            super().step_end(extra)
            CENSUS.on_step_end(extra)

        def write(self, path, meta):
            CENSUS.on_write(meta)
            return super().write(path, meta)
    census_mod.PhaseClock = BracketClock

    def capture_opt(opt, args, kwargs):
        if CENSUS.opt is None:
            CENSUS.opt = opt
    from torch.optim.optimizer import register_optimizer_step_pre_hook
    register_optimizer_step_pre_hook(capture_opt)
    try:
        import nf4_qlora
        CENSUS.wrap_delta(nf4_qlora)
    except ImportError:
        pass
    return train


def stage_arm(args):
    global CENSUS
    if args.arm not in ARMS:
        raise SystemExit(f"unknown arm {args.arm!r}")
    tokens = json.loads(Path(args.tokens).read_text())
    if tokens.get("sha256") != tokens_sha(tokens) or len(tokens["train"]) != TRAIN_ROWS:
        raise SystemExit(f"{args.tokens} does not hash to its own sha256 or has the wrong row count")
    Path(args.work).mkdir(parents=True, exist_ok=True)
    env = arm_env(args.arm, args.snap, args.work)
    t0 = time.time()
    rec = {"schema": "tpeak-arm/1", "arm": args.arm, "registered": ARMS[args.arm], "env": env,
           "env_final": {k: v for k, v in os.environ.items() if k.startswith(CLEARED_PREFIXES + ("FAST_TRAIN", "LAYER_MAJOR",
                                                                                                    "OFFLOAD_", "TOKEN_BUDGET",
                                                                                                    "GRAD_ACCUM", "STEPS", "SEQ"))},
           "allocator_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
           "tokens_sha256": tokens["sha256"], "status": "error", "why": None}
    import tc1_arm  # noqa: F401  (bench/tc1/tc1_arm.py, staged beside this file: the recorder and the static census)
    import experts4bit_qlora.train as train
    CENSUS = Census(dev=train.DEVICE)
    try:
        _install(args.arm, tokens)
        rec["code"] = code_identity()
        rec["versions"] = versions()
        if CENSUS.dev == "cuda":
            import torch
            rec["gpu"] = {"name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability())}
        CENSUS.start_recording()
        old_argv = sys.argv
        sys.argv = ["experts4bit_qlora.train"]
        try:
            train.main()
        finally:
            sys.argv = old_argv
        rec["status"] = "ok"
    except BaseException as e:                       # an OOM or a refusal is a row, never a missing receipt
        import traceback
        name = type(e).__name__
        rec["status"] = "oom" if "OutOfMemory" in name else ("refused" if isinstance(e, SystemExit) else "error")
        rec["why"] = f"{name}: {str(e)[:600]}"
        rec["traceback_tail"] = traceback.format_exc()[-1500:]
    finally:
        try:
            CENSUS.stop_recording()
        except Exception as e:
            CENSUS.errors.append(f"stop: {type(e).__name__}")
    rec.update({"rows": CENSUS.rows, "call_keys": list(CALL_KEYS), "calls": CENSUS.calls, "shapes": CENSUS.shapes,
                "losses": CENSUS.losses, "targets": CENSUS.targets, "facts": CENSUS.facts,
                "static_after_setup": CENSUS.static_after_setup, "static_after_train": CENSUS.static_after_train,
                "census": {"record": CENSUS.record, "requested_peak_resets": CENSUS.reset_ok, "reductions": CENSUS.reductions,
                           "snapshot_seconds": round(CENSUS.snap_seconds, 1), "errors": CENSUS.errors, "kinds": list(KINDS)},
                "train_meta": CENSUS.meta, "estimate": estimate_for(args.arm, args.snap), "wall_s": round(time.time() - t0, 1)})
    try:
        import experts4bit_qlora.engines.chunked_lm_loss as cl
        rec["chunked_lm_loss"] = json.loads(json.dumps(cl.CHUNKED_LM_LOSS_STATS, default=str))
    except Exception:
        rec["chunked_lm_loss"] = None
    Path(args.out).write_text(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
    print("TPEAK_RECEIPT " + json.dumps({"arm": args.arm, "status": rec["status"], "brackets": len(CENSUS.rows),
                                         "calls": len(CENSUS.calls), "why": rec["why"]}), flush=True)
    return 0 if rec["status"] == "ok" else 1


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "arm"))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--snap", required=True)
    ap.add_argument("--ds", default=None, help="prepare: ds_alpaca.json as bench/tp4/tp4_alpaca.py builds it")
    ap.add_argument("--tokens", default=None, help="arm: the tokens file prepare wrote")
    ap.add_argument("--work", default=None, help="arm: train.py's OUT (adapters); outside the directory the driver copies")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.stage == "prepare":
        if not args.ds:
            raise SystemExit("prepare needs --ds")
        stage_prepare(args)
        return 0
    if not (args.arm and args.tokens and args.work):
        raise SystemExit("arm needs --arm, --tokens and --work")
    return stage_arm(args)


if __name__ == "__main__":
    sys.exit(main())

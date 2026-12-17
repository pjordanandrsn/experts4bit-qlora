# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane MNULL's null arm N (bench/mnull/MNULL-PREREG.md): expert gather, with the MoE input gradient's fold rounded ONCE.

Arm A (``E4B_HYBRID_TRAIN_GATHER=rows``, the shipped default) builds ``x_rows``, an fp32 copy of the layer input with one
row per (token, slot), and folds the ``k`` rows' gradients back to the token in the compute dtype: each row's fp32
gradient (the projection's plus the delta's) is cast to bf16, then the ``k`` bf16 rows are added. Arm N runs the same
code with two lines changed: one autograd function makes the same two copies (``x_rows`` in fp32 and its compute-dtype
twin for the delta, the same values as arm A's), and its backward adds each row's two gradients in fp32 exactly as
autograd does in arm A, folds the ``k`` rows in fp32 and casts ONCE. For Mixtral's top-2 that is the correctly rounded
bf16 value of the four-term sum arm A rounds twice. No token index, no ``_fold_rows``, no ``_HybridProjTokFn``, no
``_GatherTokenRows``: the composed index of the token gather (arm B) is nowhere on N's path.

The change is made by text, not by a copied file: :func:`install` reads the INSTALLED ``hybrid_train._train_forward``,
refuses unless its source hashes to :data:`SHIPPED_SHA256`, applies :data:`SUBSTITUTIONS` (each must occur exactly once),
compiles the result in a copy of the module's namespace and sets it as ``hybrid_train._train_forward``, which the
training seam looks up at every call. Everything else in the function is the installed bytes.

The shadow (``k == 2``, bf16 only): in each backward call the function also computes the two other roundings of the same
per-row gradients, arm A's (cast each row, add the two rows) and the token gather's fold of the expert path (the
projection's rows added in fp32 and cast once, plus the delta's rows added in bf16), and counts on the device, without a
synchronisation, how many elements of the ``[t, K]`` result differ in value between each pair (signed zeros compare
equal), with fp64 sums of squares beside them. One row per backward call; the reducer cuts the rows into steps of one
call per MoE layer. Nothing the shadow computes reaches the gradient.

    install()            # arm N, once per process, before the model trains
    evidence()           # the ``null`` part of the receipt's ``mnull`` block, in every arm (``installed`` False in A, B)
"""
import hashlib
import inspect

import torch

#: sha256 of ``inspect.getsource(experts4bit_qlora.engines.hybrid_train._train_forward)`` at the registration's commit
#: (hybrid_train.py blob ``ce918a13a4edd7d627d706fd3bfc0ba0d12753ea``, lines 351-395).
SHIPPED_SHA256 = "4f0820b4f8c6981e921f56b683b153ece04abad39db920a6506f5b627e7eaf54"

#: The two lines arm N changes, as (installed text, arm N's text). Each installed text occurs exactly once.
SUBSTITUTIONS = (
    ("        x_rows = x.index_select(0, row_token).to(torch.float32)\n",
     "        x_rows, x_rows_cd = _mnull_rows(x, row_token, k)\n"),
    ("            y_gu = y_gu + _lora_delta(x_rows.to(cd), flat, lora.gate_up_lora_A,\n",
     "            y_gu = y_gu + _lora_delta(x_rows_cd, flat, lora.gate_up_lora_A,\n"),
)

#: The shadow's columns, one row per backward call (float64 on the device; counts are exact up to 2**53).
COLUMNS = ("elements", "diff_A_N", "diff_A_B", "diff_B_N", "sq_A_N", "sq_A_B", "sq_B_N", "sq_A", "sq_p", "sq_d")
MAX_CALLS = 512


class NullError(RuntimeError):
    """Arm N cannot be installed as the registration says."""


class _State:
    def __init__(self):
        self.installed = False
        self.fn = None
        self.patched_sha256 = None
        self.installed_sha256 = None
        self.namespace = None
        self.forward_grad = 0
        self.forward_no_grad = 0
        self.backward = 0
        self.shadow_skipped = 0
        self.rows = None                       # [MAX_CALLS, len(COLUMNS)] float64, on the gradient's device


STATE = _State()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def patched_source(src):
    """The installed source with :data:`SUBSTITUTIONS` applied; refuses a source that is not the registered one."""
    if _sha(src) != SHIPPED_SHA256:
        raise NullError(f"hybrid_train._train_forward is not the registered source (sha256 {_sha(src)}, "
                        f"registered {SHIPPED_SHA256})")
    for old, new in SUBSTITUTIONS:
        if src.count(old) != 1:
            raise NullError(f"the line to change occurs {src.count(old)} times, not once: {old.strip()!r}")
        src = src.replace(old, new)
    return src


def _record(row_index, values):
    if STATE.rows is None or STATE.rows.device != values.device:
        STATE.rows = torch.zeros(MAX_CALLS, len(COLUMNS), dtype=torch.float64, device=values.device)
    STATE.rows[row_index] = values


def twins(x, row_token):
    """Arm A's two copies of the layer input, one row per (token, slot): fp32 for the projection, ``x``'s dtype for the
    delta. The same values as arm A's ``x_rows`` and ``x_rows.to(cd)``."""
    rows = x.index_select(0, row_token)
    rows32 = rows.to(torch.float32)
    if rows32 is rows:                           # an fp32 compute dtype: two distinct outputs
        rows = rows.clone()
    return rows32, rows


def fold_once(g_proj, g_delta, t, k, dtype):
    """Arm N's rounding: each row's two gradients added in fp32 (the add autograd makes in arm A), the ``k`` rows of a
    token added in fp32 along a fixed axis, one cast. Returns (the per-row fp32 sum, the folded result)."""
    g = g_proj + g_delta.to(torch.float32)
    return g, g.view(t, k, g.shape[-1]).sum(dim=1).to(dtype)


def roundings(g_proj, g_delta, g, t, k, dtype):
    """The two other roundings of the same rows' gradients: arm A's (each row cast, the ``k`` rows added) and the token
    gather's fold of the expert path (the projection's rows added in fp32 and cast once, plus the delta's rows' sum)."""
    K = g.shape[-1]
    e_a = g.to(dtype).view(t, k, K).sum(dim=1)
    e_b = g_proj.view(t, k, K).sum(dim=1).to(dtype) + g_delta.view(t, k, K).sum(dim=1)
    return e_a, e_b


def _shadow(i, g_proj, g_delta, g, out, t, k):
    """Row ``i``: the three roundings of the same rows' gradients, compared in value (signed zeros compare equal)."""
    e_n = out
    e_a, e_b = roundings(g_proj, g_delta, g, t, k, out.dtype)
    d = torch.float64

    def sq(a, b):
        return ((a.to(d) - b.to(d)) ** 2).sum()

    values = torch.stack([e_n.new_full((), float(e_n.numel()), dtype=d),
                          (e_a != e_n).sum().to(d), (e_a != e_b).sum().to(d), (e_b != e_n).sum().to(d),
                          sq(e_a, e_n), sq(e_a, e_b), sq(e_b, e_n), (e_a.to(d) ** 2).sum(),
                          (g_proj.to(d) ** 2).sum(), (g_delta.to(d) ** 2).sum()])
    _record(i, values)


class _RowsRoundOnce(torch.autograd.Function):
    """``x [t, K]`` -> :func:`twins`. Backward: :func:`fold_once`, the shadow beside it."""

    @staticmethod
    def forward(ctx, x, row_token, k):
        ctx.t, ctx.k = x.shape[0], k
        ctx.dtype = x.dtype
        return twins(x, row_token)

    @staticmethod
    def backward(ctx, g_proj, g_delta):
        t, k = ctx.t, ctx.k
        if g_proj is None:
            g_proj = torch.zeros(t * k, g_delta.shape[-1], dtype=torch.float32, device=g_delta.device)
        if g_delta is None:
            g_delta = torch.zeros(g_proj.shape, dtype=ctx.dtype, device=g_proj.device)
        g, out = fold_once(g_proj, g_delta, t, k, ctx.dtype)
        i = STATE.backward
        STATE.backward += 1
        if k == 2 and ctx.dtype == torch.bfloat16 and i < MAX_CALLS:
            _shadow(i, g_proj, g_delta, g, out, t, k)
        else:
            STATE.shadow_skipped += 1
        return out, None, None


def _mnull_rows(x, row_token, k):
    if torch.is_grad_enabled():
        STATE.forward_grad += 1
    else:
        STATE.forward_no_grad += 1
    return _RowsRoundOnce.apply(x, row_token, k)


def install():
    """Arm N: set ``hybrid_train._train_forward`` to the installed function with the two lines changed. Once."""
    from experts4bit_qlora.engines import hybrid_train as ht
    if STATE.installed:
        raise NullError("arm N is installed once per process")
    shipped = inspect.getsource(ht._train_forward)
    STATE.installed_sha256 = _sha(shipped)
    src = patched_source(shipped)
    namespace = dict(vars(ht))
    namespace["_mnull_rows"] = _mnull_rows
    exec(compile(src, "<MNULL arm N: hybrid_train._train_forward, two lines changed>", "exec"), namespace)
    STATE.fn = namespace["_train_forward"]
    STATE.namespace = namespace
    STATE.patched_sha256 = _sha(src)
    ht._train_forward = STATE.fn
    STATE.installed = True
    return STATE.fn


def evidence():
    """What is installed, and arm N's counters and shadow rows."""
    from experts4bit_qlora.engines import hybrid_train as ht
    current = ht._train_forward
    rec = {"installed": STATE.installed, "shipped_sha256_registered": SHIPPED_SHA256,
           "installed_sha256": STATE.installed_sha256,
           "train_forward_is_patched": STATE.fn is not None and current is STATE.fn,
           "patched_sha256": STATE.patched_sha256,
           "forward_calls": {"grad": STATE.forward_grad, "no_grad": STATE.forward_no_grad},
           "backward_calls": STATE.backward, "shadow_skipped": STATE.shadow_skipped, "columns": list(COLUMNS)}
    if STATE.installed:                          # the names the patched function reads are still the module's objects
        names = STATE.fn.__code__.co_names
        rec["namespace_same"] = all(STATE.namespace.get(n) is vars(ht).get(n) for n in names
                                    if n in vars(ht) and n != "_train_forward")
    else:
        try:
            rec["installed_sha256"] = _sha(inspect.getsource(current))
        except (OSError, TypeError):
            rec["installed_sha256"] = None
    n = min(STATE.backward, MAX_CALLS)
    rec["shadow"] = [] if STATE.rows is None else STATE.rows[:n].cpu().tolist()
    return rec

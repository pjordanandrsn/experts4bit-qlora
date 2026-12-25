"""The grouped_nf4 MoE-backward branch of the training estimate (experts4bit-qlora#1526).

In sample: the four RTX A2000 probe receipts under bench/issue1526/receipts are the points this branch was set against,
so the test pins estimate >= measured on exactly those points, not a held-out claim."""
import json
import os

import pytest

from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint
from experts4bit_qlora import recipe

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "issue1526")
RECEIPTS = sorted(f for f in os.listdir(os.path.join(HERE, "receipts")) if f.endswith(".json"))


def _device(fp):
    return sum(i.bytes for i in fp.items if i.where == "device")


def test_mirrored_rules_match_the_installed_kernel():
    q = pytest.importorskip("nf4_qlora")
    assert recipe.GNF4_PAD_BYTES_LIMIT == q._PAD_BYTES_LIMIT
    assert recipe.GNF4_PAD_BUCKETS_MIN_ROWS == q._PAD_BUCKETS_AUTO_MIN_ROWS
    assert recipe.GNF4_PAD_BUCKET_RATIO == q._PAD_BUCKET_RATIO
    ladder = getattr(q, "_ladder_up", None)
    if ladder is not None:
        assert all(recipe._ladder_up(n) == ladder(n) for n in range(0, 5000))


@pytest.mark.parametrize("name", RECEIPTS)
def test_estimate_covers_the_in_sample_probe(name):
    r = json.load(open(os.path.join(HERE, "receipts", name)))
    topo = describe_moe(os.path.join(HERE, "q3red-L4"))
    setup = QLoRASetup(adapter_dtype="fp32" if r["adapters"] == "fp32" else "bf16", attn_4bit=True,
                       expert_kernel="grouped_nf4", r=16, alpha=16)
    est = _device(estimate_qlora_footprint(topo, setup, tokens_per_microbatch=r["tokens_per_microbatch"],
                                           optimizer="adamw_8bit"))
    measured = max(r["peak_allocated_bytes_per_step"][1:])          # steady steps, after the optimizer's first step
    assert est >= measured, (name, est, measured)


def test_the_branch_is_the_grouped_kernels_only():
    topo = describe_moe(os.path.join(HERE, "q3red-L4"))
    for kernel in ("reference", "grouped_nf4"):
        for train_experts in (True, False):
            s = QLoRASetup(expert_kernel=kernel, train_experts=train_experts, adapter_dtype="fp32")
            b, how = recipe._grouped_nf4_backward(topo, s, 4096, layer=1)
            assert (b > 0) == (kernel == "grouped_nf4" and train_experts), (kernel, train_experts)


def test_bucket_rule_switches_at_the_kernels_threshold():
    kw = dict(n_experts=128, top_k=8, hidden=2048, first_out=1536, intermediate=768, adapter_dtype="bf16")
    rows, how = recipe.grouped_nf4_padded_rows_bound(tokens=2048, **kw)       # 16,384 routed rows: buckets
    assert rows == 2 * 2048 * 8 and how.startswith("bucketed")
    rows, how = recipe.grouped_nf4_padded_rows_bound(tokens=1024, **kw)       # 8,192: one padded block
    assert how.startswith("single block") and rows <= 128 * 1024


R29 = os.path.join(HERE, "receipts-29370aaa")
STATIC_CENSUS = ("frozen expert stacks", "attention projections (NF4)", "fused q/k/v training projection",
                 "dense weights (bf16)", "expert LoRA adapters", "attention LoRA adapters", "optimizer state")


def test_held_logits_close_the_native_t1024_row():
    """Derived, not fitted: at T=1024 (stock loss, under the chunked-loss gate) the native probe's measured loss branch is the
    stock workspace, T x V x LOGITS_LOSS_BYTES, plus the bf16 logits the probe holds on `out` through the backward
    (probe_census.py: `out = model(...); (out.loss / accum).backward()`). The census, not the estimate, gives the held bytes."""
    r = json.load(open(os.path.join(R29, "L4-T1024-native.json")))
    topo = describe_moe(os.path.join(HERE, "q3red-L4"))
    T, V, H = r["tokens_per_microbatch"], topo.vocab_size, topo.hidden_size
    assert (T, V) == (1024, 151936)
    fp = estimate_qlora_footprint(topo, QLoRASetup(adapter_dtype="bf16", attn_4bit=True, expert_kernel="grouped_nf4",
                                                   r=16, alpha=16), tokens_per_microbatch=T, optimizer="adamw_8bit")
    items = {i.name: i.bytes for i in fp.items if i.where == "device"}
    assert items["logits held by the caller"] == T * V * 2
    c = r["census"]
    held = sum(c["items_bytes"].get(k, 0) for k in STATIC_CENSUS) + c["grad_bytes_from_params"] + c["unclassified_allocated"]
    peak = max(r["peak_allocated_bytes_per_step"][1:])
    branch = peak - held - topo.n_layers * T * H * 2              # minus the saved layer inputs
    derived = T * V * recipe.LOGITS_LOSS_BYTES + items["logits held by the caller"]
    assert abs(branch - derived) <= 0.005 * peak, (branch, derived)  # 7.75 MiB of 4,852.7 recorded (0.16 %)
    assert branch - T * V * recipe.LOGITS_LOSS_BYTES > 0.9 * T * V * 2  # without the term the row is short by ~one logits copy


def test_held_logits_only_on_the_stock_loss():
    topo = describe_moe(os.path.join(HERE, "q3red-L4"))
    s = QLoRASetup(adapter_dtype="bf16", attn_4bit=True, expert_kernel="grouped_nf4", r=16, alpha=16)
    names = {T: {i.name for i in estimate_qlora_footprint(topo, s, tokens_per_microbatch=T, optimizer="adamw_8bit").items}
             for T in (1024, 4096)}
    assert "logits held by the caller" in names[1024]          # T x V x 4 under the 1 GiB gate: stock loss
    assert "logits held by the caller" not in names[4096]      # chunked: no logits are returned


# --- the padded block's columns and the routed copies, measured on the installed kernel (#2213) -----------------------------
# One MoE layer's two delta calls as fused_experts_train_forward makes them (gate_up on the routed rows, the epilogue, down on its
# output; grad on, as the checkpoint's recompute runs) and their backward, through the installed nf4_qlora on CPU. Every storage
# the ops allocate is followed by a StorageWeakRef, so a block an autograd node saves, or a view pins, stays counted until it is
# freed. Padded blocks are told apart by size: no other tensor here has P x (a width) elements, which each case asserts.

def _layer_pair(q, *, H, inter, gated, adapter_dtype, sizes):
    import torch
    import torch.nn.functional as F
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[adapter_dtype]
    ab, fo, r, Tk = recipe._ADAPTER_BYTES[adapter_dtype], (2 * inter if gated else inter), 4, sum(sizes)
    rows = [s for s in sizes if s]
    if Tk >= q._PAD_BUCKETS_AUTO_MIN_ROWS:
        P = sum(g * w for g, w in q._pad_buckets(rows)[1])
    elif adapter_dtype == "fp32":
        P = q._ladder_up(len(rows)) * q._ladder_up(max(rows))
    else:
        P = len(rows) * max(rows)
    widths = {H, inter, fo}
    assert not {P * w for w in widths} & {Tk * w for w in widths | {r, 1}}, "a padded size collides with a routed one"

    class Live(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.refs, self.hw = {"padded": {}, "cast": {}}, 0

        def live(self, kind):
            return sum(n for ref, n in self.refs[kind].values() if not ref.expired())

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            held = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
            for t in tree_leaves(out):
                if not isinstance(t, torch.Tensor) or not t.untyped_storage().nbytes() or t.untyped_storage().data_ptr() in held:
                    continue
                if t.dtype == dt and t.numel() in {P * w for w in widths}:
                    kind = "padded"
                elif (func is torch.ops.aten._to_copy.default and dt != torch.bfloat16 and t.dtype == dt
                      and args[0].dtype == torch.bfloat16 and tuple(t.shape) in {(Tk, H), (Tk, inter)}):
                    kind = "cast"                          # a routed bf16 activation copied into the adapters' dtype
                else:
                    continue
                s = t.untyped_storage()
                self.refs[kind][s.data_ptr()] = (StorageWeakRef(s), s.nbytes())
            self.hw = max(self.hw, self.live("padded"))
            return out

    g = torch.Generator().manual_seed(2213)
    a = torch.randn(Tk, H, generator=g).to(torch.bfloat16).requires_grad_(True)
    A1, B1, A2, B2 = ((torch.randn(len(sizes), *shape, generator=g) * 0.02).to(dt).requires_grad_(True)
                      for shape in ((r, H), (fo, r), (r, inter), (H, r)))
    ids = list(range(len(sizes)))
    p0 = dict(q.LORA_PATH_STATS)
    census = Live()
    with census:
        proj = q.lora_delta_grouped(a, A1, B1, sizes, ids, 2.0).to(torch.bfloat16)   # out + delta.to(out.dtype)
        h = F.silu(proj[:, :inter]) * proj[:, inter:] if gated else F.relu(proj)
        down = q.lora_delta_grouped(h.contiguous(), A2, B2, sizes, ids, 2.0).to(torch.bfloat16)
        held_casts = census.live("cast")                   # what the forward leaves for the backward
        down.sum().backward()
    paths = {k for k in p0 if q.LORA_PATH_STATS[k] != p0[k]}
    if paths == {"padded_bucketed"}:
        assert q.LORA_PAD_WASTE["last_rows_bucketed"] == P
    return paths, P, ab, census.hw, held_casts


def _routing(tokens, top_k, hot):
    """64 groups: one at ``hot`` rows, 62 alternating x and 1.5 x (one bucket), and the remainder: the bucketed node's plan pads
    them as three buckets, the single block as 64 x ``hot``."""
    small = (tokens * top_k - hot) // 80
    sizes = [hot] + [small if i % 2 else small * 3 // 2 for i in range(62)]
    sizes.append(tokens * top_k - sum(sizes))
    assert min(sizes) > 0 and max(sizes) == hot
    return sizes


PAIRS = [(64, 24, True), (32, 48, True), (32, 48, False)]   # 2H + I binds; H + first_out binds; the backward's H + 2I binds


@pytest.mark.parametrize("H,inter,gated", PAIRS)
@pytest.mark.parametrize("adapter_dtype", ["bf16", "fp32"])
@pytest.mark.parametrize("route", ["single", "bucketed"])
def test_padded_columns_and_routed_copies_are_what_the_installed_kernel_holds(monkeypatch, H, inter, gated, adapter_dtype, route):
    """The estimate's padded columns (grouped_nf4_padded_width) are the high-water of the padded blocks the installed kernel keeps
    live over a layer's two calls and their backward, byte for byte at its own P, on both routes; and its routed copies
    (grouped_nf4_routed_cast_bytes) are what the forward leaves live for the backward: fp32 adapters on the single block only."""
    q = pytest.importorskip("nf4_qlora")
    for name in [n for n in os.environ if n.startswith("NF4_QLORA_")]:
        monkeypatch.delenv(name)                           # the kernel's defaults, which the estimate prices
    tokens, top_k = (96, 2) if route == "single" else (8192, 2)
    sizes = _routing(tokens, top_k, hot=tokens)
    paths, P, ab, hw, held_casts = _layer_pair(q, H=H, inter=inter, gated=gated, adapter_dtype=adapter_dtype, sizes=sizes)
    assert paths == {"padded" if route == "single" else "padded_bucketed"}
    assert recipe.grouped_nf4_bucketed(top_k=top_k, tokens=tokens) == (route == "bucketed")
    fo = 2 * inter if gated else inter
    width, _ = recipe.grouped_nf4_padded_width(hidden=H, first_out=fo, intermediate=inter, bucketed=route == "bucketed")
    assert hw == P * width * ab, (hw / (P * ab), width)
    assert held_casts == recipe.grouped_nf4_routed_cast_bytes(top_k=top_k, tokens=tokens, hidden=H, intermediate=inter,
                                                              adapter_dtype=adapter_dtype)
    assert (held_casts > 0) == (adapter_dtype == "fp32" and route == "single")


@pytest.mark.parametrize("H,inter,gated", PAIRS)
@pytest.mark.parametrize("adapter_dtype", ["bf16", "fp32"])
def test_the_compact_form_stays_under_the_same_price(monkeypatch, H, inter, gated, adapter_dtype):
    """keep_layers_under_gb switches NF4_QLORA_COMPACT_DELTA on for the recomputed layers too. The estimate does not read it and prices the default."""
    q = pytest.importorskip("nf4_qlora")
    for name in [n for n in os.environ if n.startswith("NF4_QLORA_")]:
        monkeypatch.delenv(name)
    sizes, fo = _routing(96, 2, hot=96), 2 * inter if gated else inter
    _, P, ab, plain, casts = _layer_pair(q, H=H, inter=inter, gated=gated, adapter_dtype=adapter_dtype, sizes=sizes)
    monkeypatch.setenv("NF4_QLORA_COMPACT_DELTA", "1")
    _, _, _, compact, compact_casts = _layer_pair(q, H=H, inter=inter, gated=gated, adapter_dtype=adapter_dtype, sizes=sizes)
    print(H, inter, gated, adapter_dtype, plain, compact, casts, compact_casts)
    width, _ = recipe.grouped_nf4_padded_width(hidden=H, first_out=fo, intermediate=inter, bucketed=False)
    assert 0 < compact <= plain == P * width * ab and compact_casts <= casts


def test_the_branch_prices_the_columns_and_the_copies(monkeypatch):
    """The MoE-backward branch is rows x columns x itemsize + the routed copies + the fused workspaces + one layer's recompute,
    with the rows bound and both terms from their own functions (Qwen3-30B-A3B's widths, the TPEAK shapes)."""
    topo = describe_moe(os.path.join(HERE, "qwen3-30b-a3b"))
    st, k = topo.expert_stacks[0], topo.top_k
    H, inter, fo = st.hidden, st.intermediate, recipe._first_out(st)
    monkeypatch.delenv("NF4_QLORA_COMPACT_BUCKETS", raising=False)
    monkeypatch.delenv("NF4_QLORA_PAD_BUCKETS_LADDER", raising=False)
    # Qwen3's H dominates both projections. If the output gradient has
    # already been released, the rebuilt block and its gradient are the peak.
    bucket_width = 2 * H if recipe._compact_grad_released() else fo + 2 * H
    for adapter_dtype, T in (("bf16", 1024), ("fp32", 1024), ("bf16", 4096), ("fp32", 4096)):
        s = QLoRASetup(adapter_dtype=adapter_dtype)
        rows, _ = recipe.grouped_nf4_padded_rows_bound(n_experts=st.n_experts, top_k=k, tokens=T, hidden=H, first_out=fo,
                                                       intermediate=inter, adapter_dtype=adapter_dtype)
        bucketed = T * k >= recipe.GNF4_PAD_BUCKETS_MIN_ROWS
        width, _ = recipe.grouped_nf4_padded_width(hidden=H, first_out=fo, intermediate=inter, bucketed=bucketed)
        assert width == (bucket_width if bucketed else (2 * H + inter))
        cast = recipe.grouped_nf4_routed_cast_bytes(top_k=k, tokens=T, hidden=H, intermediate=inter, adapter_dtype=adapter_dtype)
        assert cast == (T * k * (H + inter) * 4 if (adapter_dtype, bucketed) == ("fp32", False) else 0)
        ab = recipe._ADAPTER_BYTES[adapter_dtype]
        b, how = recipe._grouped_nf4_backward(topo, s, T, layer=1)
        assert b == rows * width * ab + cast + recipe.GNF4_FUSED_WORKSPACES * T * k * fo * 2 + 1, (adapter_dtype, T)
        assert f"{rows} rows x {width} columns x {ab} B" in how and ("copies" in how) == bool(cast)

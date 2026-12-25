# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane TPEAK's USD 0 stage (bench/tpeak/TPEAK-PREREG.md "Level 1", #2213): a node census of every padded LoRA delta path of
grouped-nf4-gemm, before and after grouped-nf4-gemm#594, at Qwen3-30B-A3B's widths, on recorded routing; and the recipe's own
estimate, which the registration quotes as P0's bar.

The kernel code under test is grouped-nf4-gemm's ``kernel/nf4_qlora.py`` itself: at b4c44dbf (#594's merge) as vendored in
``bench/tpeak/gnf4/``, and at f0f78573 (its parent) rebuilt from it by undoing #594's two hunks. Both are pinned by git blob id,
so a byte that is not the two commits' fails here. Only ``nf4_grouped``'s four host helpers the delta path imports are stood in
for (the delta paths call no kernel). The census is #594's own test's: a ``TorchDispatchMode`` that follows every buffer the
delta allocates by ``StorageWeakRef``, so a view that pins a storage keeps it live here as it keeps its memory.

Routing: every distinct gate_up call of ``bench/tc1/routecalls-qwen3.json`` (a real Qwen3-30B-A3B router on TC1's Alpaca rows,
1,072 to 7,264 routed rows: the single block), and each recorded layer's eight micro-batches summed (27,200 rows: past the
16,384-row bucket gate), which is what a 32 x 128 micro-batch's calls look like.
"""
import hashlib
import importlib.util
import json
import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

REPO = Path(__file__).resolve().parents[1]
TPEAK = REPO / "bench" / "tpeak"
POST_BLOB = "82376e30deb73c6bd9011b002d41692b7f0c6120"       # grouped-nf4-gemm b4c44dbf:kernel/nf4_qlora.py
PRE_BLOB = "c516041191500c532a7a63e99412576875f3183f"        # grouped-nf4-gemm f0f78573:kernel/nf4_qlora.py
HUNKS = (  # grouped-nf4-gemm#594 (b4c44dbf), the whole of its kernel/nf4_qlora.py diff: (post, pre)
    ("        # The loop variable is a view of `gd` and pins its storage: drop both, or the padded [P, N] grad stays live while the\n"
     "        # block `x` and its grad `gx` are built below (`del gd` alone frees nothing).\n"
     "        del gd, gdb, B\n", "        del gd, B\n"),
    ("        del x, gh, ghb, A                                                  # `ghb` is a view of `gh`: the same pin\n",
     "        del x, gh, A\n"),
)
WIDTHS = {"gate_up": (2048, 1536), "down": (768, 2048)}            # (K, N): Qwen3-30B-A3B, hidden 2048, moe_intermediate 768
R, E = 8, 128


def _blob(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def _sources():
    post = (TPEAK / "gnf4" / "nf4_qlora.b4c44dbf.py.txt").read_bytes()
    pre = post.decode()
    for new, old in HUNKS:
        assert pre.count(new) == 1, new
        pre = pre.replace(new, old)
    return post, pre.encode()


def test_the_two_builds_are_the_two_commits_byte_for_byte():
    post, pre = _sources()
    assert _blob(post) == POST_BLOB and _blob(pre) == PRE_BLOB
    import importlib
    spec = importlib.util.spec_from_file_location("tpeak_census", TPEAK / "tpeak_census.py")
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)
    assert tc.GNF4 == {"post": ("b4c44dbf2a4847ab64850830263bc6c26242347c", POST_BLOB),
                       "pre": ("f0f78573e8a8fee5ee3dcced55f00af9b65c24ac", PRE_BLOB)}
    assert tc.git_blob_sha(post) == POST_BLOB


def _grouped_stub():
    m = types.ModuleType("nf4_grouped")
    m.HOST_REUSE_STATS = {"plan_hits": 0, "plan_misses": 0}
    m._host_reuse_enabled = lambda: False
    m._stream_key = lambda dev: None
    m.to_device_i32 = lambda lists, dev: tuple(torch.tensor([int(v) for v in x], dtype=torch.int32, device=dev) for x in lists)
    return m


@pytest.fixture(scope="module")
def builds():
    """{"post", "pre"}: grouped-nf4-gemm's nf4_qlora at the two commits, loaded as modules (their own frames in tracebacks)."""
    saved = sys.modules.get("nf4_grouped")
    sys.modules["nf4_grouped"] = _grouped_stub()
    post, pre = _sources()
    out = {}
    for name, src in (("post", post), ("pre", pre)):
        mod = types.ModuleType(f"nf4_qlora_{name}")
        mod.__file__ = f"nf4_qlora_{name}.py"
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        out[name] = mod
    yield out
    if saved is None:
        sys.modules.pop("nf4_grouped", None)
    else:
        sys.modules["nf4_grouped"] = saved


class _Census(TorchDispatchMode):
    """Every buffer an op allocates (an output whose storage none of its inputs holds), followed by a StorageWeakRef; after each
    op, the bytes of those still live. ``trace`` is that number op by op; ``hw`` its maximum and ``hw_shapes`` what was live."""

    def __init__(self):
        super().__init__()
        self.refs, self.trace, self.hw, self.hw_shapes = [], [], 0, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        held = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage().nbytes() and t.untyped_storage().data_ptr() not in held:
                self.refs.append((StorageWeakRef(t.untyped_storage()), t.untyped_storage().nbytes(), tuple(t.shape)))
        live = [(n, s) for r, n, s in self.refs if not r.expired()]
        tot = sum(n for n, _ in live)
        self.trace.append(tot)
        if tot > self.hw:
            self.hw, self.hw_shapes = tot, sorted(live, reverse=True)
        return out


def _run(mod, monkeypatch, sizes, eids, proj, ad_dtype, env=None):
    """One delta call (forward and backward) through ``mod``'s lora_delta_grouped: (forward census, backward census, path,
    padded rows P, the output and the three grads)."""
    for k in ("NF4_QLORA_PAD_BUCKETS", "NF4_QLORA_COMPACT_DELTA", "NF4_QLORA_COMPACT_BUCKETS", "NF4_QLORA_SINGLE_LADDER",
              "NF4_QLORA_LORA_PATH", "NF4_QLORA_LEAN_DELTA", "NF4_QLORA_PAD_BUCKETS_LADDER", "NF4_QLORA_PAD_BYTES_LIMIT"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    K, N = WIDTHS[proj]
    g = torch.Generator().manual_seed(1594)
    a = torch.randn(sum(sizes), K, generator=g).to(torch.bfloat16).requires_grad_(True)
    A = (torch.randn(E, R, K, generator=g) * 0.02).to(ad_dtype).requires_grad_(True)
    B = (torch.randn(E, N, R, generator=g) * 0.02).to(ad_dtype).requires_grad_(True)
    p0, l0 = dict(mod.LORA_PATH_STATS), mod.SINGLE_LADDER_STATS["rows_laddered"]
    fwd = _Census()
    with fwd:
        out = mod.lora_delta_grouped(a, A, B, sizes, eids, 2.0)
    path = next(k for k in mod.LORA_PATH_STATS if mod.LORA_PATH_STATS[k] != p0[k])
    gout = torch.randn(out.shape, generator=g).to(out.dtype)
    bwd = _Census()
    with bwd:
        out.backward(gout)
    rows = [s for s in sizes if s]
    if path == "padded_bucketed":
        P = mod.LORA_PAD_WASTE["last_rows_bucketed"]
    else:
        P = (mod.SINGLE_LADDER_STATS["rows_laddered"] - l0) or len(rows) * max(rows)
    return fwd, bwd, path, P, [out.detach(), a.grad, A.grad, B.grad]


def _recorded():
    calls = json.loads((REPO / "bench" / "tc1" / "routecalls-qwen3.json").read_text())["calls"]
    seen, single = set(), []
    for c in calls:
        if c["op"] == "fwd" and c["N"] == 1536:
            k = (tuple(c["sizes"]), tuple(c["eids"]))
            if k not in seen:
                seen.add(k)
                single.append(([int(s) for s in c["sizes"]], [int(e) for e in c["eids"]]))
    layers = [Counter() for _ in range(4)]
    for i, (sizes, eids) in enumerate(single):                    # mb-major order: four layers per micro-batch
        for e, s in zip(eids, sizes):
            layers[i % 4][e] += s
    bucketed = [([lay[e] for e in sorted(lay)], sorted(lay)) for lay in layers]
    return single, bucketed


SINGLE, BUCKETED = _recorded()


def test_the_recorded_routing_spans_both_regimes():
    assert len(SINGLE) == 32 and all(sum(s) < 16384 for s, _ in SINGLE)
    assert [sum(s) for s, _ in BUCKETED] == [27200] * 4
    # the bucketed call fits the single block's 2 GiB rule, which nf4_qlora checks BEFORE its bucket gate (b4c44dbf 513-526)
    assert all(len(s) * max(s) * (2048 + 1536) * 2 <= 2 * 2 ** 30 for s, _ in BUCKETED)


@pytest.mark.parametrize("case", [0, 15, 31])
@pytest.mark.parametrize("proj", ["gate_up", "down"])
@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
def test_the_single_block_is_the_same_bytes_and_memory_before_and_after_594(builds, monkeypatch, case, proj, ad_dtype):
    """8 x 128 calls take the single block (fewer than 16,384 routed rows), which #594 does not touch: the census sees the same
    live bytes after every op, forward and backward, and the output and grads are the same bytes. This is why the 8 x 128 pair of
    builds is the registration's null control (P4)."""
    sizes, eids = SINGLE[case]
    a = _run(builds["post"], monkeypatch, sizes, eids, proj, ad_dtype)
    b = _run(builds["pre"], monkeypatch, sizes, eids, proj, ad_dtype)
    assert a[2] == b[2] == "padded"
    assert a[0].trace == b[0].trace and a[1].trace == b[1].trace
    for x, y in zip(a[4], b[4]):
        assert torch.equal(x, y)
    if ad_dtype == torch.float32:      # fp32 adapters take the single-block ladder (grouped-nf4-gemm's auto): P on its rungs
        assert a[3] >= len([s for s in sizes if s]) * max(sizes)


@pytest.mark.parametrize("layer", [0, 2])
@pytest.mark.parametrize("proj", ["gate_up", "down"])
@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
def test_594_lowers_the_compact_bucket_backward_by_its_padded_grad_and_nothing_else(builds, monkeypatch, layer, proj, ad_dtype):
    """32 x 128 calls take the compact bucketed node. #594 frees its padded output grad gd [P, N] before the block x and its grad
    gx [P, K] are rebuilt. Its backward high-water then falls by exactly min(gd, x + gx + gAt - B) -- gd = P*N*s on gate_up
    (N < 2K), and x + gx plus the gathered adapter grads less the gathered B on down (N > 2K) -- the forward is unchanged, and
    every output and grad is the same bytes."""
    sizes, eids = BUCKETED[layer]
    a = _run(builds["post"], monkeypatch, sizes, eids, proj, ad_dtype)
    b = _run(builds["pre"], monkeypatch, sizes, eids, proj, ad_dtype)
    assert a[2] == b[2] == "padded_bucketed" and a[3] == b[3]
    P, (K, N), s, G = a[3], WIDTHS[proj], torch.empty(0, dtype=ad_dtype).element_size(), len(sizes)
    assert a[0].trace == b[0].trace, "the forward is #594-free"
    want = min(P * N * s, 2 * P * K * s + G * K * R * s - G * N * R * s)
    assert b[1].hw - a[1].hw == want
    assert 0 < want <= P * (N + R) * s, "inside the reducer's P5 bound (gd and gh freed early)"
    assert abs(want - P * min(N, 2 * K) * s) <= G * R * abs(N - K) * s, "the design note's P x 1536 x s, up to the adapter terms"
    for x, y in zip(a[4], b[4]):
        assert torch.equal(x, y)
    # the census sees what #594 changed: gd [P, N] live at the pre build's high-water, gone from the post build's (gate_up)
    if proj == "gate_up":
        assert (P * N * s, (P, N)) in b[1].hw_shapes and (P * N * s, (P, N)) not in a[1].hw_shapes


@pytest.mark.parametrize("ad_dtype", [torch.bfloat16, torch.float32])
def test_compact_delta_is_inert_on_bucketed_calls(builds, monkeypatch, ad_dtype):
    """NF4_QLORA_COMPACT_DELTA=1 governs the single block only: with buckets, buckets win (b4c44dbf 726-727). At 32 x 128 the
    compact-delta arm would read the defaults' bytes, which is why the lane runs it at 8 x 128 only."""
    sizes, eids = BUCKETED[1]
    for name in ("post", "pre"):
        a = _run(builds[name], monkeypatch, sizes, eids, "gate_up", ad_dtype)
        b = _run(builds[name], monkeypatch, sizes, eids, "gate_up", ad_dtype, {"NF4_QLORA_COMPACT_DELTA": "1"})
        assert a[0].trace == b[0].trace and a[1].trace == b[1].trace and a[2] == b[2] == "padded_bucketed"


def test_compact_delta_changes_the_single_block_and_594_does_not(builds, monkeypatch):
    """At 8 x 128 the compact-delta arm runs another node (_CompactPaddedDelta: the block rebuilt in backward), so its census
    differs from the defaults'; #594 leaves that node alone too."""
    sizes, eids = SINGLE[31]
    d = _run(builds["post"], monkeypatch, sizes, eids, "gate_up", torch.bfloat16)
    c = _run(builds["post"], monkeypatch, sizes, eids, "gate_up", torch.bfloat16, {"NF4_QLORA_COMPACT_DELTA": "1"})
    p = _run(builds["pre"], monkeypatch, sizes, eids, "gate_up", torch.bfloat16, {"NF4_QLORA_COMPACT_DELTA": "1"})
    assert d[2] == c[2] == "padded" and d[1].trace != c[1].trace and c[1].trace == p[1].trace
    for x, y in zip(d[4], c[4]):
        assert torch.equal(x, y)


def test_a_32_by_128_call_whose_single_block_passes_2_gib_takes_the_loop_not_buckets(builds, monkeypatch):
    """The design note says 32 x 128 is bucketed. Only where its single block fits: lora_delta_grouped prices the single block
    first and sends a call past NF4_QLORA_PAD_BYTES_LIMIT (2 GiB) to the per-expert loop before its bucket gate is read
    (b4c44dbf 513-526). 32,768 routed rows over 128 experts with the hottest at 2,400 rows is such a call."""
    sizes = [2400] + [(32768 - 2400) // 127] * 127
    sizes[1] += 32768 - sum(sizes)
    assert sum(sizes) == 32768 and len(sizes) * max(sizes) * (2048 + 1536) * 2 > 2 * 2 ** 30
    mod = builds["post"]
    p0 = dict(mod.LORA_PATH_STATS)
    for k in ("NF4_QLORA_PAD_BUCKETS", "NF4_QLORA_LORA_PATH", "NF4_QLORA_PAD_BYTES_LIMIT"):
        monkeypatch.delenv(k, raising=False)
    a = torch.zeros(32768, 2048, dtype=torch.bfloat16)
    mod.lora_delta_grouped(a, torch.zeros(E, R, 2048, dtype=torch.bfloat16), torch.zeros(E, 1536, R, dtype=torch.bfloat16),
                           sizes, list(range(E)), 2.0)
    assert {k: mod.LORA_PATH_STATS[k] - p0[k] for k in p0} == {"loop": 1, "padded": 0, "grouped_mm": 0, "padded_bucketed": 0}


#: P0's bars as registered (TPEAK-PREREG.md, "Predictions"): frozen, whatever the estimate prices later.
REGISTERED_BARS = {"fd8": 22_991_601_024, "fd32": 22_820_420_992, "f32a8": 26_184_514_944}
#: What the estimate prices since b765fe43, per barred arm, each spelled as its terms (#2213's fix, after the read named them): the
#: cuBLAS workspaces' bound on every arm (2 x (32 + 1) MiB), and where the MoE-backward branch binds -- fd32 (bucketed, 65,536 rows
#: bound) and f32a8 (the single block at fp32, 131,072 rows) -- the padded block at its own columns instead of H + first_out + I
#: = 4,352, and on f32a8 the fp32 copies of the 8,192 routed rows (H + I). fd8's loss branch binds before and after.
ADDED_SINCE_THE_BARS = {
    "fd8": 2 * (32 + 1) * 2 ** 20,
    "fd32": 2 * (32 + 1) * 2 ** 20 + 65_536 * (5_632 - 4_352) * 2,
    "f32a8": 2 * (32 + 1) * 2 ** 20 + 131_072 * (4_864 - 4_352) * 4 + 8_192 * (2_048 + 768) * 4,
}


def test_the_reducers_estimate_bars_are_the_recipes_own(monkeypatch):
    """P0's bars are recipe.estimate_qlora_footprint for each barred arm's setup on Qwen3-30B-A3B's config, as the code priced it
    at b765fe43 (the enable_fast_train absmax default on: the suite's conftest pins it off for other tests). The bars stay frozen
    in the reducer; the estimate has since priced what TPEAK's read named, so the shipped estimate is each bar plus exactly
    ADDED_SINCE_THE_BARS and neither number moves unseen. The verdict on the committed receipts reads the frozen bars."""
    import transformers
    from experts4bit_qlora import QLoRASetup, describe_moe, estimate_qlora_footprint, recipe
    from experts4bit_qlora.engines import fast
    monkeypatch.setattr(fast, "ABSMAX_DQ_DEFAULT", True)
    monkeypatch.setattr(recipe, "_compact_grad_released", lambda: False)       # as the kernel TPEAK ran (0.51.0); newer ones need less
    for k in ("E4B_CHUNKED_LM_LOSS", "E4B_ABSMAX_DQ", "E4B_CHUNKED_EVAL_LOSS", "E4B_TRAIN_FUSE_QKV", "OFFLOAD_EXPERTS", "TRAIN_ARENA"):
        monkeypatch.delenv(k, raising=False)
    spec = importlib.util.spec_from_file_location("tpeak_reduce", TPEAK / "tpeak_reduce.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    assert tr.ESTIMATE == REGISTERED_BARS
    cfg = transformers.AutoConfig.from_pretrained(REPO / "tests" / "fixtures" / "topology_controls" / "qwen3-30b-a3b")
    topo = describe_moe(cfg)
    for arm, setup, T in (("fd8", QLoRASetup(), 1024), ("fd32", QLoRASetup(), 4096), ("f32a8", QLoRASetup(adapter_dtype="fp32"), 1024)):
        fp = estimate_qlora_footprint(topo, setup, tokens_per_microbatch=T, fixed_length=True, optimizer="adamw")
        assert fp.device_bytes == tr.ESTIMATE[arm] + ADDED_SINCE_THE_BARS[arm], arm
